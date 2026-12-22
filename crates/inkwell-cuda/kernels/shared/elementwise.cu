#include <cstdint>
#include <cstdlib>
// Foundational shared kernels (DESIGN §5, group 4).
//
// f32 math throughout; no fast-math flags are in force (-ffp-contract=fast
// only), so NaN/Inf propagate exactly like host f32.

#include "inkwell_cuda.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>

namespace {

// One block per row: 256 threads stride the row, block-reduce the sum of
// squares in shared memory, then scale. Matches the f64 refop within the
// parity gates: the reduction accumulates in f32 over at most ~8k squares,
// which the suite's SQNR gate covers.
constexpr int RMSNORM_THREADS = 256;

__global__ void rmsnorm_f32_kernel(const float* __restrict__ x,
                                   const float* __restrict__ w,
                                   float* __restrict__ y, int n, float eps) {
    __shared__ float sh[RMSNORM_THREADS / 32];
    const int row = blockIdx.x;
    const float* xr = x + (size_t)row * n;
    float* yr = y + (size_t)row * n;

    float acc = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i];
        acc += v * v;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if ((threadIdx.x & 31) == 0) {
        sh[threadIdx.x >> 5] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int i = 0; i < blockDim.x / 32; ++i) {
            total += sh[i];
        }
        sh[0] = rsqrtf(total / (float)n + eps);
    }
    __syncthreads();
    const float inv = sh[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        yr[i] = xr[i] * inv * w[i];
    }
}

__global__ void add_f32_kernel(const float* __restrict__ x,
                               const float* __restrict__ y,
                               float* __restrict__ z, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        z[i] = x[i] + y[i];
    }
}

__global__ void silu_mul_f32_kernel(const float* __restrict__ x,
                                    const float* __restrict__ y,
                                    float* __restrict__ z, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = x[i];
        // expf saturates like IEEE f32 exp at the extremes; no fast-math.
        z[i] = g / (1.0f + expf(-g)) * y[i];
    }
}

// One thread per rotary pair. Positions come from pos_offset + row (decode
// and prefill both address a contiguous position window).
__global__ void rope_partial_f32_kernel(float* __restrict__ x, int dim,
                                        int n_rot, float log2_base,
                                        int pos_offset) {
    const int row = blockIdx.x;
    const int pair = threadIdx.x;
    if (pair >= n_rot) {
        return;
    }
    // theta = pos * base^(-2*pair/n_rot); exp2f/log2f keep ~1-ulp accuracy
    // without any fast-math approximation (__powf is deliberately avoided).
    const float inv_freq =
        exp2f(-(2.0f * (float)pair / (float)n_rot) * log2_base);
    const float theta = (float)(pos_offset + row) * inv_freq;
    const float c = cosf(theta);
    const float s = sinf(theta);
    float* r = x + (size_t)row * dim;
    const float a = r[2 * pair];
    const float b = r[2 * pair + 1];
    r[2 * pair] = a * c - b * s;
    r[2 * pair + 1] = a * s + b * c;
}

// ---- argmax over vocab logits (decode / MTP-3 verify) ----
//
// Contract (tested exactly in tests/shared_parity.rs):
//   - the strictly greatest element wins; ties go to the LOWEST index;
//   - NaN never wins (any comparable value beats it, like `f32::max`);
//   - a row with no comparable element yields id 0xffffffff, val -inf.
//
// One launch handles all `rows` (M = 1..4): grid (g, rows), g blocks per row.
// Each block reduces its strided chunk to (val, idx), posts it to a device
// scratch slot, and the last block of the row (ticket pattern, like the CUDA
// sample's threadFenceReduction) merges the g partials and writes the output.
// Same-stream ordering makes the scratch safe to reuse on the next launch.
constexpr int ARGMAX_MAX_BLOCKS = 1024;
constexpr int ARGMAX_MAX_ROWS = 5;

__device__ float ink_argmax_part_val[ARGMAX_MAX_BLOCKS * ARGMAX_MAX_ROWS];
__device__ unsigned int ink_argmax_part_idx[ARGMAX_MAX_BLOCKS * ARGMAX_MAX_ROWS];
__device__ unsigned int ink_argmax_ticket[ARGMAX_MAX_ROWS];

// (val desc, idx asc) merge with the NaN/sentinel rules above: a NaN never
// wins (`v != v` skips it) even against the empty sentinel.
__device__ __forceinline__ void argmax_merge(float& bv, unsigned int& bi,
                                             float v, unsigned int i) {
    if (i == 0xffffffffu || v != v) {
        return;
    }
    if (bi == 0xffffffffu || v > bv || (v == bv && i < bi)) {
        bv = v;
        bi = i;
    }
}

__global__ void argmax_f32_kernel(const float* __restrict__ x,
                                  unsigned int* __restrict__ out_id,
                                  float* __restrict__ out_val, int n) {
    const int row = blockIdx.y;
    const int g = gridDim.x;
    const size_t base = (size_t)row * n;
    float bv = -INFINITY;
    unsigned int bi = 0xffffffffu;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += g * (int)blockDim.x) {
        argmax_merge(bv, bi, __ldg(&x[base + i]), (unsigned int)i);
    }
    __shared__ float s_v[8];
    __shared__ unsigned int s_i[8];
    __shared__ unsigned int s_ticket;
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, m);
        const unsigned int oi = __shfl_down_sync(0xffffffffu, bi, m);
        argmax_merge(bv, bi, ov, oi);
    }
    if ((threadIdx.x & 31) == 0) {
        s_v[threadIdx.x >> 5] = bv;
        s_i[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    float v = s_v[0];
    unsigned int i = s_i[0];
    for (int w = 1; w < (int)(blockDim.x / 32); ++w) {
        argmax_merge(v, i, s_v[w], s_i[w]);
    }
    if (threadIdx.x == 0) {
        const int slot = row * ARGMAX_MAX_BLOCKS + (int)blockIdx.x;
        ink_argmax_part_val[slot] = v;
        ink_argmax_part_idx[slot] = i;
        // Only thread 0 published the partial, so only it fences before the
        // ticket atomic (the canonical threadFenceReduction pattern).
        __threadfence();
        s_ticket = atomicAdd(&ink_argmax_ticket[row], 1u);
    }
    __syncthreads();
    if (s_ticket != (unsigned int)g - 1) {
        return;
    }
    // Last block of the row: merge all g partials with the whole CTA (a
    // serial single-thread merge over global scratch would cost ~200 ns per
    // partial and dominate the launch at large g).
    float fv = -INFINITY;
    unsigned int fi = 0xffffffffu;
    const int rbase = row * ARGMAX_MAX_BLOCKS;
    for (int j = threadIdx.x; j < g; j += blockDim.x) {
        argmax_merge(fv, fi, ink_argmax_part_val[rbase + j],
                     ink_argmax_part_idx[rbase + j]);
    }
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, fv, m);
        const unsigned int oi = __shfl_down_sync(0xffffffffu, fi, m);
        argmax_merge(fv, fi, ov, oi);
    }
    if ((threadIdx.x & 31) == 0) {
        s_v[threadIdx.x >> 5] = fv;
        s_i[threadIdx.x >> 5] = fi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float v2 = s_v[0];
        unsigned int i2 = s_i[0];
        for (int w = 1; w < (int)(blockDim.x / 32); ++w) {
            argmax_merge(v2, i2, s_v[w], s_i[w]);
        }
        out_id[row] = i2;
        out_val[row] = v2;
        ink_argmax_ticket[row] = 0u;
    }
}

// ---- per-block radix top-k over vocab logits (sampled MTP draft/verify) ----
__device__ __forceinline__ unsigned int topk_order_key(float f) {
    if (!isfinite(f)) {
        return 0u;
    }
    const unsigned int u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void topk_f32_kernel(const float* __restrict__ x,
                                unsigned int* __restrict__ out_id,
                                float* __restrict__ out_val,
                                int n, int k) {
    const int row = blockIdx.y;
    const int g = gridDim.x;
    const int tid = threadIdx.x;
    const int chunk = (n + g - 1) / g;
    const int lo = blockIdx.x * chunk;
    const int hi = lo + chunk < n ? lo + chunk : n;
    const float* rx = x + (size_t)row * n;

    __shared__ int hist[256];
    __shared__ unsigned int s_prefix;
    __shared__ int s_rem;
    __shared__ int s_gt;
    __shared__ unsigned int s_id[64];
    __shared__ float s_val[64];
    __shared__ int warp_cnt[8];

    if (tid == 0) {
        s_prefix = 0u;
        s_rem = k;
        s_gt = 0;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (s_rem > 0) {
            hist[tid] = 0;
            __syncthreads();
            const unsigned int mask = shift == 24 ? 0u : ~((1u << (shift + 8)) - 1u);
            const unsigned int want = s_prefix;
            for (int i = lo + tid; i < hi; i += 256) {
                const unsigned int key = topk_order_key(__ldg(&rx[i]));
                if (key != 0u && (key & mask) == want) {
                    atomicAdd(&hist[(key >> shift) & 0xFFu], 1);
                }
            }
            __syncthreads();
            if (tid == 0) {
                int cum = 0;
                int chosen = -1;
                for (int b = 255; b >= 0; --b) {
                    const int c = hist[b];
                    if (cum + c >= s_rem) {
                        chosen = b;
                        break;
                    }
                    cum += c;
                }
                if (chosen >= 0) {
                    s_prefix |= ((unsigned int)chosen << shift);
                    s_rem -= cum;
                } else {
                    s_prefix = 0u;
                    s_rem = 0;
                }
            }
        }
        __syncthreads();
    }

    const unsigned int thresh = s_prefix;
    for (int i = lo + tid; i < hi; i += 256) {
        const float v = __ldg(&rx[i]);
        const unsigned int key = topk_order_key(v);
        if (key != 0u && key > thresh) {
            const int pos = atomicAdd(&s_gt, 1);
            if (pos < k) {
                s_id[pos] = (unsigned int)i;
                s_val[pos] = v;
            }
        }
    }
    __syncthreads();

    if (thresh != 0u) {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        for (int base = lo; base < hi && s_gt < k; base += 256) {
            const int idx = base + tid;
            const float v = idx < hi ? __ldg(&rx[idx]) : 0.0f;
            const bool eq = idx < hi && topk_order_key(v) == thresh;
            const unsigned int mask = __ballot_sync(0xffffffffu, eq);
            if (lane == 0) {
                warp_cnt[warp] = __popc(mask);
            }
            __syncthreads();
            if (eq) {
                int w_off = 0;
                for (int w = 0; w < warp; ++w) {
                    w_off += warp_cnt[w];
                }
                const int rank = w_off + __popc(mask & ((1u << lane) - 1u));
                const int pos = s_gt + rank;
                if (pos < k) {
                    s_id[pos] = (unsigned int)idx;
                    s_val[pos] = v;
                }
            }
            __syncthreads();
            if (tid == 0) {
                int tot = 0;
                for (int w = 0; w < 8; ++w) {
                    tot += warp_cnt[w];
                }
                s_gt += tot;
            }
            __syncthreads();
        }
    }

    if (tid < k) {
        const size_t out_at = ((size_t)row * g + blockIdx.x) * k + tid;
        out_id[out_at] = tid < s_gt ? s_id[tid] : 0xffffffffu;
        out_val[out_at] = tid < s_gt ? s_val[tid] : -INFINITY;
    }
}

// ---- token embedding gather (M = 1..4 rows, MTP verify) ----
//
// Rows `tokens[r]` of a [vocab][n_embd] bf16 or fp16 table are written to
// `out` as f32 (out_f16 == 0) or fp16 (out_f16 != 0) rows, removing the host
// round-trip when the table is resident in VRAM.
template <bool BF16>
__global__ void embed_gather_kernel(const unsigned short* __restrict__ table,
                                    const int* __restrict__ tokens,
                                    unsigned short* __restrict__ out,
                                    int n_embd, int out_f16) {
    const int r = blockIdx.y;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_embd) {
        return;
    }
    const unsigned short bits =
        table[(size_t)tokens[r] * n_embd + e];
    const float v = BF16 ? __uint_as_float((unsigned int)bits << 16)
                         : __half2float(__ushort_as_half(bits));
    if (out_f16) {
        out[(size_t)r * n_embd + e] = __half_as_ushort(__float2half_rn(v));
    } else {
        reinterpret_cast<float*>(out)[(size_t)r * n_embd + e] = v;
    }
}

// ---- batched F16-weight / F32-acc GEMV (Qwen4 unquantized projections) ----
//
// y[m][n] = w[n][k] (IEEE fp16) @ x[m][k] (f32), accumulated in f32. One warp
// per output element; ALL m rows are dotted inside the warp so the weight
// row streams once for the whole batch (the verify group's 4 rows read w
// 4x when m owns a grid dimension). Half2 loads pair the k iterations;
// per-row accumulation keeps the lane-strided order, so every row's result
// is independent of m (rows beyond 4 run in the next blockIdx.y group).
// n == 1 leaves 7 of 8 warps idle instead of faulting, and non-multiple
// tails fall out of the lane-strided loop and the guard.
template <int ROWS = 4, int COLS = 8>
__global__ void gemv_f16_kernel(const unsigned short* __restrict__ w,
                                const float* __restrict__ x,
                                float* __restrict__ y, int m, int n, int k) {
    const int warp = threadIdx.x >> 5;
    const int col = blockIdx.x * COLS + warp % COLS;
    const int rbase = (blockIdx.y * (8 / COLS) + warp / COLS) * ROWS;
    const int lane = threadIdx.x & 31;
    if (col >= n) {
        return;
    }
    const __half2* wr = reinterpret_cast<const __half2*>(w + (size_t)col * k);
    float acc[ROWS] = {};
    if (k & 1) {
        // odd k: half2/float2 loads would misalign; scalar lane-strided dot
        for (int c = lane; c < k; c += 32) {
            const float wv =
                __half2float(__ushort_as_half(__ldg(&w[(size_t)col * k + c])));
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                if (rbase + r >= m) break;
                acc[r] = fmaf(wv, x[(size_t)(rbase + r) * k + c], acc[r]);
            }
        }
    } else {
        const int k2 = k >> 1;
        for (int c = lane; c < k2; c += 32) {
            const float2 wv = __half22float2(__ldg(&wr[c]));
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                if (rbase + r >= m) break;
                const float2 xv =
                    *reinterpret_cast<const float2*>(&x[(size_t)(rbase + r) * k + 2 * c]);
                acc[r] = fmaf(wv.x, xv.x, acc[r]);
                acc[r] = fmaf(wv.y, xv.y, acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        if (rbase + r >= m) break;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], off);
        }
        if (lane == 0) {
            y[(size_t)(rbase + r) * n + col] = acc[r];
        }
    }
}

template <int ROWS, bool HC_ACT = false, int OUT = 1, int FIXED_K = 0>
__global__ void gemv_f16_vec_kernel(const unsigned short* __restrict__ w,
                                   const float* __restrict__ x,
                                   float* __restrict__ y, int n, int k) {
    const int col = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * OUT;
    const int lane = threadIdx.x & 31;
    if (col >= n) return;
    const int kk = FIXED_K ? FIXED_K : k;
    const auto* weights = reinterpret_cast<const uint4*>(w + static_cast<size_t>(col) * kk);
    float acc[OUT][ROWS] = {};
    const auto dot = [&](int c) {
        float2 wv[OUT][4];
#pragma unroll
        for (int o = 0; o < OUT; ++o) {
            const uint4 pack = __ldg(weights + o * (kk / 8) + c / 8);
            const uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
#pragma unroll
            for (int j = 0; j < 4; ++j)
                wv[o][j] = __half22float2(__halves2half2(__ushort_as_half(words[j] & 65535u),
                                                       __ushort_as_half(words[j] >> 16)));
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const auto* at = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * kk + c);
            const float4 a = __ldg(at), b = __ldg(at + 1);
#pragma unroll
            for (int o = 0; o < OUT; ++o) {
                acc[o][r] = fmaf(wv[o][0].x, a.x, acc[o][r]);
                acc[o][r] = fmaf(wv[o][0].y, a.y, acc[o][r]);
                acc[o][r] = fmaf(wv[o][1].x, a.z, acc[o][r]);
                acc[o][r] = fmaf(wv[o][1].y, a.w, acc[o][r]);
                acc[o][r] = fmaf(wv[o][2].x, b.x, acc[o][r]);
                acc[o][r] = fmaf(wv[o][2].y, b.y, acc[o][r]);
                acc[o][r] = fmaf(wv[o][3].x, b.z, acc[o][r]);
                acc[o][r] = fmaf(wv[o][3].y, b.w, acc[o][r]);
            }
        }
    };
    const int full = kk & ~255;
    if (kk == 256) {
        dot(lane * 8);
    } else {
        for (int base = 0; base < full; base += 256) dot(base + lane * 8);
        if (full + lane * 8 < kk) dot(full + lane * 8);
    }
    if constexpr (FIXED_K == 0) {
#pragma unroll
        for (int o = 0; o < OUT; ++o) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    acc[o][r] += __shfl_xor_sync(0xffffffffu, acc[o][r], off);
                if (lane == 0) {
                    float v = acc[o][r];
                    if constexpr (HC_ACT) {
                        v *= 0.25f;
                        v = v / (1.0f + expf(-v));
                    }
                    y[static_cast<size_t>(r) * n + col + o] = v;
                }
            }
        }
        return;
    }
#pragma unroll
    for (int o = 0; o < OUT; ++o)
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                acc[o][r] += __shfl_xor_sync(0xffffffffu, acc[o][r], off);
            // Preserve the serial epilogue's lane-zero result even for NaNs.
            acc[o][r] = __shfl_sync(0xffffffffu, acc[o][r], 0);
        }
    float v = 0.0f;
#pragma unroll
    for (int o = 0; o < OUT; ++o)
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
            v = (lane == o * ROWS + r) ? acc[o][r] : v;
    if (lane < OUT * ROWS) {
        const int o = lane / ROWS;
        const int r = lane - o * ROWS;
        if constexpr (HC_ACT) {
            v *= 0.25f;
            v = v / (1.0f + expf(-v));
        }
        y[static_cast<size_t>(r) * n + col + o] = v;
    }
}

// Narrow launches need more CTAs without changing the per-lane sum or xor tree.
template <int ROWS, int K>
__global__ void gemv_f16_rowsplit(const unsigned short* __restrict__ w,
                                  const float* __restrict__ x,
                                  float* __restrict__ y, int n, int k) {
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int col = idx / ROWS;
    const int row = idx - col * ROWS;
    if (col >= n) return;
    const auto* weights = reinterpret_cast<const uint4*>(w + static_cast<size_t>(col) * K);
    const auto* xr = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * K);
    float acc = 0.0f;
#pragma unroll
    for (int it = 0; it < K / 256; ++it) {
        const uint4 pack = __ldg(weights + it * 32 + lane);
        const uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
        float2 wv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            wv[j] = __half22float2(__halves2half2(__ushort_as_half(words[j] & 65535u),
                                                 __ushort_as_half(words[j] >> 16)));
        const int q = it * 64 + lane * 2;
        const float4 a = __ldg(xr + q);
        const float4 b = __ldg(xr + q + 1);
        acc = fmaf(wv[0].x, a.x, acc);
        acc = fmaf(wv[0].y, a.y, acc);
        acc = fmaf(wv[1].x, a.z, acc);
        acc = fmaf(wv[1].y, a.w, acc);
        acc = fmaf(wv[2].x, b.x, acc);
        acc = fmaf(wv[2].y, b.y, acc);
        acc = fmaf(wv[3].x, b.z, acc);
        acc = fmaf(wv[3].y, b.w, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) y[static_cast<size_t>(row) * n + col] = acc;
}

__device__ __forceinline__ void hc_up_unpack_w(const uint4& pack, float2 wt[4]) {
    const uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
#pragma unroll
    for (int j = 0; j < 4; ++j)
        wt[j] = __half22float2(__halves2half2(__ushort_as_half(words[j] & 65535u),
                                             __ushort_as_half(words[j] >> 16)));
}

__device__ __forceinline__ float hc_up_dot8(const float2 wt[4], const float4& a, const float4& b) {
    float v = fmaf(wt[0].x, a.x, 0.0f);
    v = fmaf(wt[0].y, a.y, v);
    v = fmaf(wt[1].x, a.z, v);
    v = fmaf(wt[1].y, a.w, v);
    v = fmaf(wt[2].x, b.x, v);
    v = fmaf(wt[2].y, b.y, v);
    v = fmaf(wt[3].x, b.z, v);
    v = fmaf(wt[3].y, b.w, v);
    return v;
}

// Shared staging slots are padded from 2 to 3 float4 per lane so the 8 lanes
// of a reduction group hit disjoint banks.
template<int M>
__device__ __forceinline__ void hc_up_stage(float4* staged, const float* __restrict__ lo) {
    for (int j = threadIdx.x; j < M * 64; j += blockDim.x) {
        const int r = j >> 6;
        const int rem = j & 63;
        staged[r * 96 + (rem >> 1) * 3 + (rem & 1)] = reinterpret_cast<const float4*>(lo)[j];
    }
}

// Each column is owned by 8 lanes, one per bit-3..4 reduction group. Lanes
// g..g+24 form the same xor tree as the 32-lane reduction, then the last
// three shuffles combine lanes g = 0..7.
template<int M>
__global__ void q4_hc_up_pre_fused(const unsigned short* __restrict__ w,
    const float* __restrict__ lo, const float* __restrict__ xn, float* __restrict__ mixed) {
    __shared__ float4 staged[M * 96];
    hc_up_stage<M>(staged, lo);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
    // The 256-thread launch owns 32 consecutive columns per CTA.
    __shared__ float4 xn_sh[M * 32];
    for (int k = threadIdx.x; k < M * 32; k += blockDim.x) {
        const int seg = k >> 3;
        const int chunk = k & 7;
        const size_t off = (size_t)(seg >> 2) * 8192 + (size_t)(seg & 3) * 2048
            + (size_t)blockIdx.x * 32 + chunk * 4;
        xn_sh[k] = __ldg(reinterpret_cast<const float4*>(xn + off));
    }
    const float* xns = reinterpret_cast<const float*>(xn_sh);
#endif
    __syncthreads();
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int g = lane & 7;
    const int warp = tid >> 5;
    const int wib = blockDim.x >> 5;
    const int i = ((blockIdx.x * wib + warp) << 2) + (lane >> 3);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
    const int ilocal = i - blockIdx.x * 32;
#endif
    const auto* colbase = reinterpret_cast<const uint4*>(w) + static_cast<size_t>(i) * 32;
    float acc = 0.0f;
#pragma unroll
    for (int sp = 0; sp < 2; ++sp) {
        const int s0 = 2 * sp;
        const int s1 = s0 + 1;
        float a0[M], b0[M], a1[M], b1[M];
        {
            const uint4 p0 = __ldg(colbase + g + s0 * 65536);
            const uint4 p1 = __ldg(colbase + g + s1 * 65536);
            float2 w0[4], w1[4];
            hc_up_unpack_w(p0, w0);
            hc_up_unpack_w(p1, w1);
#pragma unroll
            for (int r = 0; r < M; ++r) {
                const float4 x = staged[r * 96 + g * 3];
                const float4 y = staged[r * 96 + g * 3 + 1];
                a0[r] = hc_up_dot8(w0, x, y);
                b0[r] = hc_up_dot8(w1, x, y);
            }
        }
        {
            const int l = g + 16;
            const uint4 p0 = __ldg(colbase + l + s0 * 65536);
            const uint4 p1 = __ldg(colbase + l + s1 * 65536);
            float2 w0[4], w1[4];
            hc_up_unpack_w(p0, w0);
            hc_up_unpack_w(p1, w1);
#pragma unroll
            for (int r = 0; r < M; ++r) {
                const float4 x = staged[r * 96 + l * 3];
                const float4 y = staged[r * 96 + l * 3 + 1];
                a0[r] = a0[r] + hc_up_dot8(w0, x, y);
                b0[r] = b0[r] + hc_up_dot8(w1, x, y);
            }
        }
        {
            const int l = g + 8;
            const uint4 p0 = __ldg(colbase + l + s0 * 65536);
            const uint4 p1 = __ldg(colbase + l + s1 * 65536);
            float2 w0[4], w1[4];
            hc_up_unpack_w(p0, w0);
            hc_up_unpack_w(p1, w1);
#pragma unroll
            for (int r = 0; r < M; ++r) {
                const float4 x = staged[r * 96 + l * 3];
                const float4 y = staged[r * 96 + l * 3 + 1];
                a1[r] = hc_up_dot8(w0, x, y);
                b1[r] = hc_up_dot8(w1, x, y);
            }
        }
        {
            const int l = g + 24;
            const uint4 p0 = __ldg(colbase + l + s0 * 65536);
            const uint4 p1 = __ldg(colbase + l + s1 * 65536);
            float2 w0[4], w1[4];
            hc_up_unpack_w(p0, w0);
            hc_up_unpack_w(p1, w1);
#pragma unroll
            for (int r = 0; r < M; ++r) {
                const float4 x = staged[r * 96 + l * 3];
                const float4 y = staged[r * 96 + l * 3 + 1];
                a1[r] = a1[r] + hc_up_dot8(w0, x, y);
                b1[r] = b1[r] + hc_up_dot8(w1, x, y);
            }
        }
#pragma unroll
        for (int r = 0; r < M; ++r) {
            float v = a0[r] + a1[r];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            a0[r] = v;
        }
        float logit0 = a0[0];
#pragma unroll
        for (int r = 1; r < M; ++r) logit0 = (g == r) ? a0[r] : logit0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
        {
            const float gate = 1.0f / (1.0f + expf(-logit0));
            if (g < M) acc += xns[(g * 4 + s0) * 32 + ilocal] * gate;
        }
#else
        if (g < M) {
            const float gate = 1.0f / (1.0f + expf(-logit0));
            acc += xn[g * 8192 + s0 * 2048 + i] * gate;
        }
#endif
#pragma unroll
        for (int r = 0; r < M; ++r) {
            float v = b0[r] + b1[r];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            b0[r] = v;
        }
        float logit1 = b0[0];
#pragma unroll
        for (int r = 1; r < M; ++r) logit1 = (g == r) ? b0[r] : logit1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
        {
            const float gate = 1.0f / (1.0f + expf(-logit1));
            if (g < M) acc += xns[(g * 4 + s1) * 32 + ilocal] * gate;
        }
#else
        if (g < M) {
            const float gate = 1.0f / (1.0f + expf(-logit1));
            acc += xn[g * 8192 + s1 * 2048 + i] * gate;
        }
#endif
    }
    if (g < M) mixed[g * 2048 + i] = acc * 0.25f;
}

__device__ __forceinline__ float4 f16_dp4a_load(const float* p) {
    return *reinterpret_cast<const float4*>(p);
}

__device__ __forceinline__ float4 f16_dp4a_load(const unsigned short* p) {
    const auto* h = reinterpret_cast<const __half2*>(p);
    const float2 a = __half22float2(__ldg(h)), b = __half22float2(__ldg(h + 1));
    return make_float4(a.x, a.y, b.x, b.y);
}

template <class T>
__global__ void quant_to_q8_panel_kernel(const T* src, uint32_t* q, float* d, int rows, int k) {
    const int panel = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int b = panel / rows, r = panel % rows;
    if (b >= k / 32) return;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (lane < 8) v = f16_dp4a_load(src + (size_t)r * k + b * 32 + lane * 4);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int off = 4; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane < 8) {
        const float scale = amax / 127.f;
        const float inv = scale > 0.f ? 1.f / scale : 0.f;
        const float values[4] = {v.x, v.y, v.z, v.w};
        uint32_t packed = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int byte = __float2int_rn(fminf(127.f, fmaxf(-127.f, values[i] * inv)));
            packed |= (static_cast<uint32_t>(byte) & 255u) << (8 * i);
        }
        q[(size_t)panel * 8 + lane] = packed;
        if (lane == 0) d[panel] = scale;
    }
}

template <int BM, int NTHR>
__launch_bounds__(NTHR, 2) __global__ void gemm_q8_dp4a_f16_kernel(
    const uint4* __restrict__ w, const uint4* __restrict__ x,
    const float* __restrict__ dx, const float* __restrict__ dw, float* __restrict__ out, int n, int k, int m) {
#if __CUDA_ARCH__ >= 610
    if constexpr (BM == 64 || __CUDA_ARCH__ != 610) {
        constexpr int BN = 64, RM = 4, RN = 8;
        constexpr int SW = BN + 4, SX = BM + 4;
        __shared__ __align__(16) uint32_t sw[2][8][SW];
        __shared__ __align__(16) uint32_t sx[2][8][SX];
        __shared__ float sdx[2][BM], sdw[2][BN];

        const int tid = threadIdx.x;
        const int ty = tid >> 3;
        const int tx = tid & 7;
        const int c0 = blockIdx.x * BN;
        const int r0 = blockIdx.y * BM;
        const int nblk = k >> 5;

        float acc[RM][RN];
        int iacc[RM][RN];
#pragma unroll
        for (int i = 0; i < RM; ++i) {
#pragma unroll
            for (int j = 0; j < RN; ++j) {
                acc[i][j] = 0.0f;
                iacc[i][j] = 0;
            }
        }

        // Staging registers: one `uint4` per thread per row half (the split quants plane is
        // contiguous, so a 32-value block is two LDG.E.128). `PW` counts `uint4`s; the smem
        // store scatters each one's four words to the same slots the old scalar-`u32` staging
        // filled, so the compute-side panels (and their conflict-free LDS.128 reads) are
        // unchanged.
        constexpr int PW = (BN * 2 + NTHR - 1) / NTHR;
        constexpr int PX = 2 * BM / NTHR;
        uint4 pw[PW];
        uint4 px[PX];
        auto stage = [&](int b) {
#pragma unroll
            for (int i = 0; i < PW; ++i) {
                const int t = tid + i * NTHR;
                if (t < BN * 2) {
                    const int gc = c0 + (t >> 1);
                    const int src = gc < n ? gc : c0;
                    pw[i] = w[(static_cast<size_t>(b) * n + src) * 2 + (t & 1)];
                }
            }
            // One uint4 per thread: thread tid stages half (tid&1) of row (tid>>1).
#pragma unroll
            for (int i = 0; i < PX; ++i) {
                const int t = tid + i * NTHR;
                const int gr = r0 + (t >> 1);
                const int src = gr < m ? gr : r0;
                px[i] = x[
                    (static_cast<size_t>(b) * m + src) * 2 + (t & 1)];
            }
        };
        auto store = [&](int b) {
            const int slot = b & 1;
#pragma unroll
            for (int i = 0; i < PW; ++i) {
                const int t = tid + i * NTHR;
                if (t < BN * 2) {
                    const int col = t >> 1;
                    const uint32_t v[4] = {pw[i].x, pw[i].y, pw[i].z, pw[i].w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int wcol = (col & 7) + (col >> 3) * 4 + ((col & 4) ? 28 : 0);
                        sw[slot][(t & 1) * 4 + q][wcol] = v[q];
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < PX; ++i) {
                const int t = tid + i * NTHR;
                const uint32_t v[4] = {px[i].x, px[i].y, px[i].z, px[i].w};
#pragma unroll
                for (int q = 0; q < 4; ++q) sx[slot][4 * (t & 1) + q][t >> 1] = v[q];
            }
            if (tid < BN) {
                const int gc = c0 + tid;
                sdw[slot][tid] = gc < n ? __ldg(dw + (size_t)b * n + gc) : 0.f;
            }
            if (tid < BM) {
                const int gr = r0 + tid;
                sdx[slot][tid] = gr < m ? __ldg(dx + (size_t)b * m + gr) : 0.f;
            }
        };

        stage(0);
        store(0);
        __syncthreads();

        for (int b = 0; b < nblk; ++b) {
            const int cur = b & 1;
            const bool more = b + 1 < nblk;
            if (more) stage(b + 1);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int4 xv4 = *(const int4*)&sx[cur][q][ty * RM];
                const int xv[RM] = {xv4.x, xv4.y, xv4.z, xv4.w};
                const int4 wa4 = *(const int4*)&sw[cur][q][tx * 4];
                const int4 wb4 = *(const int4*)&sw[cur][q][32 + tx * 4];
                const uint32_t wv[RN] = {(uint32_t)wa4.x, (uint32_t)wa4.y, (uint32_t)wa4.z,
                                         (uint32_t)wa4.w, (uint32_t)wb4.x, (uint32_t)wb4.y,
                                         (uint32_t)wb4.z, (uint32_t)wb4.w};
#pragma unroll
                for (int i = 0; i < RM; ++i) {
#pragma unroll
                    for (int j = 0; j < RN; ++j) {
                        iacc[i][j] = __dp4a(static_cast<int>(wv[j]), xv[i], iacc[i][j]);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < RM; ++i) {
                const float dxv = sdx[cur][ty * RM + i];
#pragma unroll
                for (int j = 0; j < RN; ++j) {
                    acc[i][j] = fmaf(static_cast<float>(iacc[i][j]), dxv * sdw[cur][tx * RN + j], acc[i][j]);
                    iacc[i][j] = 0;
                }
            }
            if (more) store(b + 1);
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < RM; ++i) {
            const int gr = r0 + ty * RM + i;
            if (gr >= m) continue;
#pragma unroll
            for (int j = 0; j < RN; ++j) {
                const int gc = c0 + tx * RN + j;
                if (gc < n) out[(size_t)gr * n + gc] = acc[i][j];
            }
        }
    } else {
        constexpr int BN = 64, RM = 4, RN = 8;
        constexpr int SW = BN + 4, SX = BM + 4;
        __shared__ __align__(16) uint32_t sw[2][8][SW];
        __shared__ __align__(16) uint32_t sx[2][8][SX];
        __shared__ float sdx[2][BM], sdw[2][BN];

        const int tid = threadIdx.x;
        const int ty = tid >> 3;
        const int tx = tid & 7;
        const int c0 = blockIdx.x * BN;
        const int r0 = blockIdx.y * BM;
        const int nblk = k >> 5;
        const int m_local = m - r0;
        const int warp = tid >> 5;
        const bool warp_active = (warp * (4 * RM)) < m_local;

        float acc[RM][RN];
        int iacc[RM][RN];

#pragma unroll
        for (int i = 0; i < RM; ++i) {
#pragma unroll
            for (int j = 0; j < RN; ++j) {
                acc[i][j] = 0.0f;
                iacc[i][j] = 0;
            }
        }

        const int w_col = tid >> 1;
        const int w_half = tid & 1;
        const bool w_load = tid < BN * 2;
        const int w_gc = c0 + w_col;
        const int w_src = w_gc < n ? w_gc : c0;
        size_t windex = static_cast<size_t>(w_src) * 2 + w_half;
        const ptrdiff_t wstride = static_cast<ptrdiff_t>(n) * 2;
        const int w_wcol = (w_col & 7) + (w_col >> 3) * 4 + ((w_col & 4) ? 28 : 0);

        const int x_row = tid >> 1;
        const bool x_load = warp_active;
        const int x_gr = r0 + x_row;
        const int x_src = x_gr < m ? x_gr : r0;
        size_t xindex = static_cast<size_t>(x_src) * 2 + (tid & 1);
        const ptrdiff_t xstride = static_cast<ptrdiff_t>(m) * 2;

        const bool dw_load = tid < BN;
        const int dw_gc = c0 + tid;
        const bool dw_valid = dw_gc < n;
        size_t dwindex = dw_valid ? dw_gc : c0;
        const ptrdiff_t dwstride = n;

        const bool dx_load = tid < BM;
        const int dx_gr = r0 + tid;
        const bool dx_valid = dx_gr < m;
        size_t dxindex = dx_valid ? dx_gr : 0;
        const ptrdiff_t dxstride = m;

        uint4 pw = make_uint4(0, 0, 0, 0), px = make_uint4(0, 0, 0, 0);
        float dwv = 0.0f, dxv = 0.0f;
        auto load_panel = [&]() {
            if (w_load) pw = w[windex];
            if (x_load) px = x[xindex];
            if (dw_load) dwv = dw_valid ? __ldg(dw+dwindex) : 0.0f;
            if (dx_load) dxv = dx_valid ? __ldg(dx+dxindex) : 0.0f;
            windex += wstride;
            xindex += xstride;
            dwindex += dwstride;
            dxindex += dxstride;
        };
        auto store_panel = [&](int slot) {
            if (w_load) {
                const uint32_t v[4] = {pw.x, pw.y, pw.z, pw.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) sw[slot][w_half*4+q][w_wcol] = v[q];
            }
            if (x_load) {
                const uint32_t v[4] = {px.x, px.y, px.z, px.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) sx[slot][(tid & 1)*4+q][x_row] = v[q];
            }
            if (dw_load) sdw[slot][tid] = dwv;
            if (dx_load) sdx[slot][tid] = dxv;
        };

        load_panel();
        store_panel(0);
        __syncthreads();

        for (int b = 0; b < nblk; ++b) {
            const int cur = b & 1;
            const bool more = b + 1 < nblk;
            if (more) load_panel();
            if (warp_active) {
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int4 xv4 = *(const int4*)&sx[cur][q][ty * RM];
                    const int xv[RM] = {xv4.x, xv4.y, xv4.z, xv4.w};
                    const int4 wa4 = *(const int4*)&sw[cur][q][tx * 4];
                    const int4 wb4 = *(const int4*)&sw[cur][q][32 + tx * 4];
                    const uint32_t wv[RN] = {(uint32_t)wa4.x, (uint32_t)wa4.y, (uint32_t)wa4.z,
                                             (uint32_t)wa4.w, (uint32_t)wb4.x, (uint32_t)wb4.y,
                                             (uint32_t)wb4.z, (uint32_t)wb4.w};
#pragma unroll
                    for (int i = 0; i < RM; ++i) {
#pragma unroll
                        for (int j = 0; j < RN; ++j) {
                            iacc[i][j] = __dp4a(static_cast<int>(wv[j]), xv[i], iacc[i][j]);
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < RM; ++i) {
                    const float dxv = sdx[cur][ty * RM + i];
#pragma unroll
                    for (int j = 0; j < RN; ++j) {
                        acc[i][j] = fmaf(static_cast<float>(iacc[i][j]), dxv * sdw[cur][tx * RN + j], acc[i][j]);
                        iacc[i][j] = 0;
                    }
                }
            }
            if (more) store_panel(cur ^ 1);
            __syncthreads();
        }

        if (warp_active) {
            const bool fast_store = (c0 + BN <= n) && ((n & 3) == 0)
                && (((uintptr_t)out & 15u) == 0);
            if (fast_store) {
#pragma unroll
                for (int i = 0; i < RM; ++i) {
                    const int gr = r0 + ty * RM + i;
                    if (gr >= m) continue;
                    float* o = out + static_cast<size_t>(gr) * n + c0 + tx * RN;
                    *reinterpret_cast<float4*>(o) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                    *reinterpret_cast<float4*>(o + 4) = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < RM; ++i) {
                    const int gr = r0 + ty * RM + i;
                    if (gr >= m) continue;
#pragma unroll
                    for (int j = 0; j < RN; ++j) {
                        const int gc = c0 + tx * RN + j;
                        if (gc < n) out[static_cast<size_t>(gr) * n + gc] = acc[i][j];
                    }
                }
            }
        }
    }
#endif
}

// Linear FP32 accumulation is deterministic but not bit-equivalent to GEMV.
template<int BN, bool K32, int BM = 64>
__global__ void gemm_f16_register_tile(const unsigned short* __restrict__ w,
                                       const float* __restrict__ x,
                                       float* __restrict__ y, int m, int n, int k) {
    constexpr int BK = 32, NT = BM * BN / 16;
    __shared__ float xs[BM][BK + 4];
    __shared__ float ws[BN][BK + 4];
    const int r0 = blockIdx.y * BM, c0 = blockIdx.x * BN;
    const int tr = (threadIdx.x / (BN / 4)) * 4;
    const int tc = (threadIdx.x % (BN / 4)) * 4;
    float acc[4][4] = {};
    for (int base = 0; base < (K32 ? 32 : k); base += BK) {
        for (int i = threadIdx.x; i < BM * BK / 4; i += NT) {
            const int r = i / 8, q = (i % 8) * 4;
            const float* src = x + static_cast<size_t>(r0 + r) * k;
            if (r0 + r < m && k % 4 == 0 && base + q + 3 < k) {
                const float4 v = *reinterpret_cast<const float4*>(src + base + q);
                xs[r][q] = v.x; xs[r][q+1] = v.y;
                xs[r][q+2] = v.z; xs[r][q+3] = v.w;
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    xs[r][q+j] = r0+r < m && base+q+j < k ? src[base+q+j] : 0.0f;
            }
        }
        for (int i = threadIdx.x; i < BN * BK / 2; i += NT) {
            const int c = i / 16, q = (i % 16) * 2;
            const unsigned short* src = w + static_cast<size_t>(c0 + c) * k;
            if (c0 + c < n && k % 2 == 0 && base + q + 1 < k) {
                const float2 v = __half22float2(__ldg(reinterpret_cast<const __half2*>(src + base + q)));
                ws[c][q] = v.x; ws[c][q+1] = v.y;
            } else {
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    ws[c][q+j] = c0+c < n && base+q+j < k
                        ? __half2float(__ushort_as_half(src[base+q+j])) : 0.0f;
            }
        }
        __syncthreads();
#pragma unroll 4
        for (int q = 0; q < BK; ++q) {
            if (!K32) {
                if (base + q >= k) break;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    acc[r][c] = fmaf(xs[tr+r][q], ws[tc+c][q], acc[r][c]);
            }
        }
        if (!K32) __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int c = 0; c < 4; ++c)
            if (r0+tr+r < m && c0+tc+c < n)
                y[static_cast<size_t>(r0+tr+r)*n+c0+tc+c] = acc[r][c];
    }
}

// ---- FP16 KV pack: pitched f32 K/V planes -> interleaved fp16 cells ----
//
// Cell `c` lands at dst + c * (2*n_kvh*dh) halves: all K heads, then all V
// heads. `k_stride`/`v_stride` are f32 per cell; stride == n_kvh*dh is the
// packed layout and needs no special case.
__global__ void kv_pack_f16_kernel(const float* __restrict__ k,
                                   const float* __restrict__ v,
                                   unsigned short* __restrict__ dst,
                                   int n_kvh_dh, int cells, int k_stride,
                                   int v_stride) {
    const int c = blockIdx.x;
    const float* kr = k + (size_t)c * k_stride;
    const float* vr = v + (size_t)c * v_stride;
    unsigned short* dr = dst + (size_t)c * 2 * n_kvh_dh;
    for (int i = threadIdx.x; i < 2 * n_kvh_dh; i += blockDim.x) {
        const float src = i < n_kvh_dh ? kr[i] : vr[i - n_kvh_dh];
        dr[i] = __half_as_ushort(__float2half_rn(src));
    }
}

// z = fp16(x) elementwise (post-prefill compaction, MTP ring staging).
__global__ void f32_to_f16_kernel(const float* __restrict__ src,
                                  unsigned short* __restrict__ dst,
                                  long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long j = i; j < n; j += stride) {
        dst[j] = __half_as_ushort(__float2half_rn(src[j]));
    }
}

// Qwen4 shared-expert gate: dst[r][c] = src[r][c] * sigmoid(gates[r]).
__global__ void gate_mul_f32_kernel(const float* __restrict__ gates,
                                    const float* __restrict__ src,
                                    float* __restrict__ dst, int n) {
    const int r = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) {
        return;
    }
    const float g = gates[r];
    dst[(size_t)r * n + c] = src[(size_t)r * n + c] / (1.0f + expf(-g));
}

}  // namespace

extern "C" {

void inkwell_rmsnorm_f32(const float* x, const float* w, float* y, int rows,
                         int n, float eps, void* stream) {
    const dim3 grid(rows);
    rmsnorm_f32_kernel<<<grid, RMSNORM_THREADS, 0, (cudaStream_t)stream>>>(
        x, w, y, n, eps);
}

void inkwell_add_f32(const float* x, const float* y, float* z, int n,
                     void* stream) {
    const int block = 256;
    const int grid = (n + block - 1) / block;
    add_f32_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(x, y, z, n);
}

void inkwell_silu_mul_f32(const float* x, const float* y, float* z, int n,
                          void* stream) {
    const int block = 256;
    const int grid = (n + block - 1) / block;
    silu_mul_f32_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(x, y, z, n);
}

void inkwell_rope_partial_f32(float* x, int rows, int n_rot, float base,
                              int pos_offset, void* stream) {
    const dim3 grid(rows);
    const int block = 32 * ((n_rot + 31) / 32);
    const float log2_base = log2f(base);
    rope_partial_f32_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        x, 2 * n_rot, n_rot, log2_base, pos_offset);
}

void inkwell_argmax_f32(const float* x, unsigned int* out_id, float* out_val,
                        int n, int rows, void* stream) {
    if (rows <= 0 || rows > ARGMAX_MAX_ROWS) return;
    // ~4096 elements (16 KB) per block measured fastest for the 248k vocab
    // on the GTX 1060; smaller rows-per-block counts keep the tail merge short.
    int g = (n + 4095) / 4096;
    if (g > ARGMAX_MAX_BLOCKS) g = ARGMAX_MAX_BLOCKS;
    if (g < 1) g = 1;
    const dim3 grid((unsigned)g, (unsigned)rows);
    argmax_f32_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(x, out_id, out_val, n);
}

void inkwell_topk_f32(const float* x, unsigned int* out_id, float* out_val,
                      int n, int rows, int k, void* stream) {
    if (rows <= 0 || rows > ARGMAX_MAX_ROWS || n <= 0 || k <= 0 || k > 64) return;
    int g = (n + 2047) / 2048;
    if (g > 32) g = 32;
    if (g < 1) g = 1;
    const dim3 grid((unsigned)g, (unsigned)rows);
    topk_f32_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(x, out_id, out_val, n, k);
}

void inkwell_embed_gather_bf16(const void* table, const int* tokens, void* out,
                               int n_embd, int rows, int out_f16, void* stream) {
    const dim3 grid((n_embd + 255) / 256, rows);
    embed_gather_kernel<true>
        <<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const unsigned short*)table, tokens, (unsigned short*)out,
            n_embd, out_f16);
}

void inkwell_embed_gather_f16(const void* table, const int* tokens, void* out,
                              int n_embd, int rows, int out_f16, void* stream) {
    const dim3 grid((n_embd + 255) / 256, rows);
    embed_gather_kernel<false>
        <<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const unsigned short*)table, tokens, (unsigned short*)out,
            n_embd, out_f16);
}

void inkwell_gemv_f16(const void* w, const float* x, float* y, int n, int k,
                      void* stream) {
    inkwell_gemv_f16_b(w, x, y, 1, n, k, stream);
}

int inkwell_try_gemm_f16_dp4a(const void* w, const float* x, float* y, void* scratch,
                               size_t scratch_bytes, int m, int n, int k, void* stream) {
    if (!scratch || m < 16 || m > 512 || n < 64 || n > 8192 ||
        k < 256 || k > 8192 || k % 32 != 0) return 0;
    if ((reinterpret_cast<size_t>(scratch) & 15) || (reinterpret_cast<size_t>(x) & 15)
        || (reinterpret_cast<size_t>(w) & 3)) return 0;
    const size_t wb = (size_t)n * k, xb = (size_t)m * k;
    if (scratch_bytes < wb + xb + (wb + xb) / 8) return 0;
    static thread_local int cached_device = -1, supported = 0;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return 0;
    if (device != cached_device) {
        int major = 0, minor = 0;
        supported = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess
            && cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess
            && (major > 6 || (major == 6 && minor >= 1));
        cached_device = device;
    }
    if (!supported) return 0;
    auto* base = static_cast<unsigned char*>(scratch);
    auto* wq = reinterpret_cast<uint32_t*>(base);
    auto* xq = reinterpret_cast<uint32_t*>(base + wb);
    auto* wd = reinterpret_cast<float*>(base + wb + xb);
    auto* xd = wd + wb / 32;
    const auto st = static_cast<cudaStream_t>(stream);
    quant_to_q8_panel_kernel<<<(n * (k / 32) + 3) / 4, 128, 0, st>>>(
        static_cast<const unsigned short*>(w), wq, wd, n, k);
    if (cudaPeekAtLastError() != cudaSuccess) return 1;
    quant_to_q8_panel_kernel<<<(m * (k / 32) + 3) / 4, 128, 0, st>>>(x, xq, xd, m, k);
    if (cudaPeekAtLastError() != cudaSuccess) return 1;
    if (m <= 64) {
        gemm_q8_dp4a_f16_kernel<64, 128><<<dim3((n + 63) / 64, 1), 128, 0, st>>>(
            reinterpret_cast<const uint4*>(wq), reinterpret_cast<const uint4*>(xq), xd, wd, y, n, k, m);
    } else {
        gemm_q8_dp4a_f16_kernel<128, 256><<<dim3((n + 63) / 64, (m + 127) / 128), 256, 0, st>>>(
            reinterpret_cast<const uint4*>(wq), reinterpret_cast<const uint4*>(xq), xd, wd, y, n, k, m);
    }
    return 1;
}

void inkwell_qwen4_hc_up_pre_fused(const void* w, const float* lo, const float* xn,
                                   float* mixed, int m, void* stream) {
    const auto* wt = static_cast<const unsigned short*>(w);
    const auto st = static_cast<cudaStream_t>(stream);
    switch (m) {
        case 1: q4_hc_up_pre_fused<1><<<64, 256, 0, st>>>(wt, lo, xn, mixed); break;
        case 2: q4_hc_up_pre_fused<2><<<64, 256, 0, st>>>(wt, lo, xn, mixed); break;
        case 3: q4_hc_up_pre_fused<3><<<64, 256, 0, st>>>(wt, lo, xn, mixed); break;
        case 4: q4_hc_up_pre_fused<4><<<64, 256, 0, st>>>(wt, lo, xn, mixed); break;
        case 5: q4_hc_up_pre_fused<5><<<64, 256, 0, st>>>(wt, lo, xn, mixed); break;
    }
}

void inkwell_qwen4_hc_down_m5(const void* w, const float* x, float* y, void* stream) {
    gemv_f16_vec_kernel<5, true, 2, 8192><<<128, 32, 0, (cudaStream_t)stream>>>(
        static_cast<const unsigned short*>(w), x, y, 256, 8192);
}

void inkwell_gemv_f16_b(const void* w, const float* x, float* y, int m, int n,
                        int k, void* stream) {
    static int cache = -1;
    int tiled = __atomic_load_n(&cache, __ATOMIC_RELAXED);
    if (tiled < 0) {
        const char* value = std::getenv("INKWELL_Q4_HC_F16_GEMM");
        tiled = !(value && value[0] == '0' && value[1] == '\0');
        __atomic_store_n(&cache, tiled, __ATOMIC_RELAXED);
    }
    if (m >= 16 && tiled) {
        if (k == 32 && n >= 16) {
            gemm_f16_register_tile<64, true><<<dim3((n+63)/64, (m+63)/64), 256, 0, (cudaStream_t)stream>>>(
                (const unsigned short*)w, x, y, m, n, k);
            return;
        }
        if (n >= 128 && k >= 64) {
            gemm_f16_register_tile<32, false><<<dim3((n+31)/32, (m+63)/64), 128, 0, (cudaStream_t)stream>>>(
                (const unsigned short*)w, x, y, m, n, k);
            return;
        }
        if (n == 64 && k == 2048) {
            gemm_f16_register_tile<32, false, 32><<<dim3(2, (m+31)/32), 64, 0, (cudaStream_t)stream>>>(
                (const unsigned short*)w, x, y, m, n, k);
            return;
        }
        if (n == 4 && k == 8192) {
            gemv_f16_kernel<2, 4><<<dim3(1, (m+3)/4), 256, 0, (cudaStream_t)stream>>>(
                (const unsigned short*)w, x, y, m, n, k);
            return;
        }
        if (n == 1 && k == 2048) {
            gemv_f16_kernel<1, 1><<<dim3(1, (m+7)/8), 256, 0, (cudaStream_t)stream>>>(
                (const unsigned short*)w, x, y, m, n, k);
            return;
        }
    }
    if (m >= 1 && m <= 5 && k > 0 && (k & 7) == 0
        && (reinterpret_cast<uintptr_t>(w) & 15) == 0
        && (reinterpret_cast<uintptr_t>(x) & 15) == 0) {
        const dim3 g((n + 7) / 8);
        const auto st = (cudaStream_t)stream;
        const auto* weights = static_cast<const unsigned short*>(w);
        if (m == 5 && n == 4 && k == 8192) {
            gemv_f16_rowsplit<5, 8192><<<20, 32, 0, st>>>(weights, x, y, n, k);
            return;
        }
        if (m == 5 && n == 1 && k == 2048) {
            gemv_f16_rowsplit<5, 2048><<<5, 32, 0, st>>>(weights, x, y, n, k);
            return;
        }
        switch (m) {
        case 1: gemv_f16_vec_kernel<1><<<g, 256, 0, st>>>(weights, x, y, n, k); break;
        case 2: gemv_f16_vec_kernel<2><<<g, 256, 0, st>>>(weights, x, y, n, k); break;
        case 3: gemv_f16_vec_kernel<3><<<g, 256, 0, st>>>(weights, x, y, n, k); break;
        case 4: gemv_f16_vec_kernel<4><<<g, 256, 0, st>>>(weights, x, y, n, k); break;
        case 5: gemv_f16_vec_kernel<5><<<g, 256, 0, st>>>(weights, x, y, n, k); break;
        }
        return;
    }
    const dim3 grid((unsigned)((n + 7) / 8), (unsigned)((m + 3) / 4));
    gemv_f16_kernel<><<<grid, 256, 0, (cudaStream_t)stream>>>(
        (const unsigned short*)w, x, y, m, n, k);
}

void inkwell_kv_pack_f16(void* dst, const float* k, const float* v,
                         int n_kvh, int dh, int cells, int k_stride,
                         int v_stride, void* stream) {
    kv_pack_f16_kernel<<<cells, 256, 0, (cudaStream_t)stream>>>(
        k, v, (unsigned short*)dst, n_kvh * dh, cells, k_stride, v_stride);
}

void inkwell_f32_to_f16(void* dst, const float* src, long long n, void* stream) {
    int blocks = (int)((n + 255) / 256);
    if (blocks < 1) blocks = 1;
    if (blocks > 65535) blocks = 65535;
    f32_to_f16_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        src, (unsigned short*)dst, n);
}

void inkwell_gate_mul_f32(const float* gates, const float* src, float* dst,
                          int m, int n, void* stream) {
    const dim3 grid((unsigned)((n + 255) / 256), (unsigned)m);
    gate_mul_f32_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(gates, src, dst, n);
}

}  // extern "C"
