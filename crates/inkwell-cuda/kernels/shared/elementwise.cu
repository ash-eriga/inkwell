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
constexpr int ARGMAX_MAX_ROWS = 4;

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
__global__ void gemv_f16_kernel(const unsigned short* __restrict__ w,
                                const float* __restrict__ x,
                                float* __restrict__ y, int m, int n, int k) {
    const int col = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int rbase = blockIdx.y * 4;
    const int lane = threadIdx.x & 31;
    if (col >= n) {
        return;
    }
    const __half2* wr = reinterpret_cast<const __half2*>(w + (size_t)col * k);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (k & 1) {
        // odd k: half2/float2 loads would misalign; scalar lane-strided dot
        for (int c = lane; c < k; c += 32) {
            const float wv =
                __half2float(__ushort_as_half(__ldg(&w[(size_t)col * k + c])));
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (rbase + r >= m) break;
                acc[r] = fmaf(wv, x[(size_t)(rbase + r) * k + c], acc[r]);
            }
        }
    } else {
        const int k2 = k >> 1;
        for (int c = lane; c < k2; c += 32) {
            const float2 wv = __half22float2(__ldg(&wr[c]));
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (rbase + r >= m) break;
                const float2 xv =
                    *reinterpret_cast<const float2*>(&x[(size_t)(rbase + r) * k + 2 * c]);
                acc[r] = fmaf(wv.x, xv.x, acc[r]);
                acc[r] = fmaf(wv.y, xv.y, acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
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
    // ~4096 elements (16 KB) per block measured fastest for the 248k vocab
    // on the GTX 1060; smaller rows-per-block counts keep the tail merge short.
    int g = (n + 4095) / 4096;
    if (g > ARGMAX_MAX_BLOCKS) g = ARGMAX_MAX_BLOCKS;
    if (g < 1) g = 1;
    const dim3 grid((unsigned)g, (unsigned)rows);
    argmax_f32_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(x, out_id, out_val, n);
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

void inkwell_gemv_f16_b(const void* w, const float* x, float* y, int m, int n,
                        int k, void* stream) {
    const dim3 grid((unsigned)((n + 7) / 8), (unsigned)((m + 3) / 4));
    gemv_f16_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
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
