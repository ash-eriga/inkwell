// Qwen4 native lightning indexer (QSA): rectified head-sum scores and the top-k
// cell selection, both on the device. Ported from Prometheus
// kernels/cuda/qwen4_qsa.cu.
//
// Full attention layers use compress_ratio 4: four consecutive cells form one
// pool block scored by one pooled, RMSNormed, rotated key. The token attends to
// the top `indexer_top_k / compress_ratio` blocks expanded back to cells, plus
// the incomplete tail of the window. There is no host fallback: the scores, the
// selection and the resident-slab scatter are three launches.
//
//   score[p] = (1/sqrt(128)) * sum_h relu(q_h . k_pool[p][h]),  h < 4

#include "qwen4.h"
#include "qwen4_common.cuh"

// ---------------------------------------------------------------------------
// Score every pool straight off the Q8_0 index store.
//
// The host scores a pool with eight lane accumulators per head: lane `l` sums
// `q[h*128 + 8k + l] * (cvt(i8) * d)` for `k` ascending, one multiply and one
// separate add per value, the eight lanes summed ascending, the four rectified
// heads summed ascending, and only then the scale. Keeping that order as
// registers here makes the scores the host's scores to the bit, so the selection
// fed identical scores makes identical decisions.
//
// One pooled key row is 128 values as `4 * 34` bytes, a multiple of eight, so a
// block of 32 rows stages with 4-byte loads and no alignment case.
// ---------------------------------------------------------------------------
template <int NH, int NB>
__global__ void q4_qsa_score_q8_kernel(const unsigned char* __restrict__ idx,
                                       const float* __restrict__ q,
                                       float* __restrict__ score, int n_pool, float scale, const int* pools = nullptr, int rows = 1) {
    constexpr int DH = NB * 32;
    constexpr int ROW = NB * 34;
    constexpr int POOLS = 32;

    __align__(16) __shared__ unsigned char srow[POOLS * ROW];
    __shared__ float sq[NH * DH];
    __shared__ float shead[POOLS * NH];

    const int base_pool = blockIdx.x * POOLS;
    if (base_pool >= n_pool) return;
    const int live = min(POOLS, n_pool - base_pool);
    const int nbytes = live * ROW;
    const unsigned char* src = idx + (long long)base_pool * ROW;
    for (int i = threadIdx.x * 4; i < nbytes; i += blockDim.x * 4) {
        *reinterpret_cast<unsigned int*>(&srow[i]) =
            *reinterpret_cast<const unsigned int*>(&src[i]);
    }
    for (int r = 0; r < rows; ++r) {
        const int visible = pools ? pools[r] : n_pool;
        if (base_pool >= visible) continue;
        for (int i = threadIdx.x; i < NH * DH; i += blockDim.x) {
            sq[i] = q[(long long)r * NH * DH + i];
        }
        __syncthreads();

        const int head = threadIdx.x & (NH - 1);
        const int slot = threadIdx.x / NH;
        const int p = base_pool + slot;
        if (p < visible) {
            const unsigned char* row = &srow[slot * ROW];
            const float* qh = &sq[head * DH];
            float acc[8];
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                acc[l] = 0.0f;
            }
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                const unsigned char* blk = row + b * 34;
                const float d = __half2float(*reinterpret_cast<const __half*>(blk));
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int off = b * 32 + g * 8;
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        const float kv =
                            __fmul_rn((float)*(const signed char*)(blk + 2 + g * 8 + l), d);
                        acc[l] = __fadd_rn(acc[l], __fmul_rn(qh[off + l], kv));
                    }
                }
            }
            float s = 0.0f;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                s = __fadd_rn(s, acc[l]);
            }
            shead[slot * NH + head] = s;
        }
        __syncthreads();  // every thread reaches it: the rectified head sum reads all four
        if (p < visible && head == 0) {
            const float* h = &shead[slot * NH];
            float total = 0.0f;
#pragma unroll
            for (int i = 0; i < NH; ++i) {
                total = __fadd_rn(total, fmaxf(h[i], 0.0f));
            }
            score[(long long)r * n_pool + p] = __fmul_rn(total, scale);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Deterministic top-k over `n_pool` scores.
//
// Order-preserving float -> u32 map, then a bitwise radix select of the n_top-th
// largest key (one byte a sweep: four passes over the array with a 256-bin
// histogram in shared, not the 32 a bit-at-a-time select needs), then an
// index-ordered fill of the keys that tie at the threshold. Ties always resolve
// to the lowest pool indices, so the selection does not depend on scheduling.
// ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned int q4_order_key(float f) {
    if (!isfinite(f)) {
        return 0u;  // masked pools rank below every real score
    }
    unsigned int u;
    memcpy(&u, &f, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void q4_qsa_topk_kernel(const float* __restrict__ scores, int n, int n_top,
                                   int* __restrict__ out, const int* pools = nullptr) {
    if (pools) {
        scores += (long long)blockIdx.x * n;
        out += (long long)blockIdx.x * n_top;
        n = pools[blockIdx.x];
    }
    __shared__ int hist[256];
    __shared__ int warp_gt[32], warp_eq[32];
    __shared__ int total_gt, total_eq;
    __shared__ unsigned int prefix;
    __shared__ int remaining;

    if (threadIdx.x == 0) {
        prefix = 0u;
        remaining = n_top;
        total_gt = total_eq = 0;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = threadIdx.x; b < 256; b += blockDim.x) {
            hist[b] = 0;
        }
        __syncthreads();
        const unsigned int mask = shift == 24 ? 0u : ~((1u << (shift + 8)) - 1u);
        const unsigned int want = prefix;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const unsigned int key = q4_order_key(scores[i]);
            if ((key & mask) == want) {
                atomicAdd(&hist[(key >> shift) & 0xFF], 1);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int cum = 0;
            int chosen = 0;
            for (int b = 255; b >= 0; --b) {
                const int c = hist[b];
                if (cum + c >= remaining) {
                    chosen = b;
                    break;
                }
                cum += c;
            }
            prefix |= (unsigned int)chosen << shift;
            remaining -= cum;
        }
        __syncthreads();
    }

    // Radix leaves the tie allowance in remaining. Scan both predicates in
    // index order, clipping only the equal-key prefix at that allowance.
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const unsigned lower = (1u << lane) - 1;
    const int quota = remaining;
    for (int chunk = 0; chunk < n; chunk += 1024) {
        const int idx = chunk + threadIdx.x;
        const unsigned key = idx < n ? q4_order_key(scores[idx]) : 0;
        const bool gt = idx < n && key > prefix;
        const bool eq = idx < n && key == prefix;
        const unsigned g = __ballot_sync(0xffffffffu, gt);
        const unsigned e = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) {
            warp_gt[warp] = __popc(g);
            warp_eq[warp] = __popc(e);
        }
        __syncthreads();
        if (warp == 0) {
            const int gc = warp_gt[lane], ec = warp_eq[lane];
            const int gbase = total_gt, ebase = total_eq;
            __syncwarp();
            int gs = gc, es = ec;
            for (int delta = 1; delta < 32; delta <<= 1) {
                const int pg = __shfl_up_sync(0xffffffffu, gs, delta);
                const int pe = __shfl_up_sync(0xffffffffu, es, delta);
                if (lane >= delta) { gs += pg; es += pe; }
            }
            warp_gt[lane] = gbase + gs - gc;
            warp_eq[lane] = ebase + es - ec;
            if (lane == 31) { total_gt = gbase + gs; total_eq = ebase + es; }
        }
        __syncthreads();
        const int g_i = warp_gt[warp] + __popc(g & lower);
        const int e_i = warp_eq[warp] + __popc(e & lower);
        if (gt || (eq && e_i < quota)) out[g_i + min(e_i, quota)] = idx;
        const bool done = total_gt + min(total_eq, quota) == n_top;
        __syncthreads();
        if (done) break;
    }
}

// Copy `n` compact cells into the resident slab at `slots[i]`. The slab holds
// the selected Q8_0 cells and only the handful that entered the selection since
// the previous token are uploaded, compact; one 16-byte copy a thread puts a
// whole 1088-byte cell down in one round.
__global__ void q4_qsa_scatter_kernel(unsigned char* __restrict__ dst,
                                      const unsigned char* __restrict__ src,
                                      const int* __restrict__ slots, int n, int cell_bytes) {
    const int i = blockIdx.x;
    if (i >= n) {
        return;
    }
    const unsigned char* s = src + (long long)i * cell_bytes;
    unsigned char* d = dst + (long long)__ldg(slots + i) * cell_bytes;
    for (int off = threadIdx.x * 16; off < cell_bytes; off += blockDim.x * 16) {
        *reinterpret_cast<int4*>(d + off) = *reinterpret_cast<const int4*>(s + off);
    }
}

__global__ void q4_qsa_expand_rows_kernel(const int* top, const int* pools,
                                          const int* ends, int* ids, int* counts) {
    const int t = threadIdx.x;
    const int row = blockIdx.x;
    int* dst = ids + (long long)row * 2056;
    const int cell = top[(long long)row * 512 + t] * 4;
    // Top-k emits unique IDs below pools[row], so their four-cell spans
    // are disjoint and precede the incomplete tail.
    reinterpret_cast<int4*>(dst)[t] = make_int4(cell, cell + 1, cell + 2, cell + 3);
    if (t == 0) {
        const int first = pools[row] * 4;
        const int tail = ends[row] - first;
        for (int c = 0; c < tail; ++c) {
            dst[2048 + c] = first + c;
        }
        counts[row] = 2048 + tail;
    }
}

template<bool FP32>
__global__ void q4_qsa_indexer_prep_rows_kernel(float* idx, const float* qn,
                                                const float* kn, float* q) {
    const int row = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    float* x = idx + row * 640 + h * 128;
    __shared__ double inv;
    __shared__ float sums[128];
    // The reference uses a sequential FP64 reciprocal, not RMS rsqrt.
    if constexpr (FP32) {
        sums[t] = __fmul_rn(x[t], x[t]);
        __syncthreads();
        for (int width = 64; width > 0; width >>= 1) {
            if (t < width) sums[t] = __fadd_rn(sums[t], sums[t + width]);
            __syncthreads();
        }
        if (t == 0) sums[0] = __fdiv_rn(1.0f, __fadd_rn(sums[0] / 128.0f, 1e-6f));
    } else if (t == 0) {
        double ss = 0.0;
        for (int i = 0; i < 128; ++i) {
            const double v = x[i];
            ss = __dadd_rn(ss, __dmul_rn(v, v));
        }
        inv = __ddiv_rn(1.0, __dadd_rn(ss / 128.0, 1e-6));
    }
    __syncthreads();
    const float norm = FP32 ? __fmul_rn(x[t], sums[0]) : __double2float_rn(__dmul_rn(x[t], inv));
    if (h == 4) {
        x[t] = __fmul_rn(norm, kn[t]);
    } else {
        q[row * 512 + h * 128 + t] = __fmul_rn(norm, qn[t]);
    }
}

__device__ unsigned short q4_qsa_scale_bits(float d) {
    const unsigned bits = __float_as_uint(d);
    const int e = static_cast<int>((bits >> 23) & 255) - 112;
    // The host packer truncates half subnormals rather than rounding them.
    if (e <= 0) {
        const unsigned sign = (bits >> 16) & 0x8000;
        return sign | (e < -10 ? 0 : ((bits & 0x7fffff) | 0x800000) >> (14 - e));
    }
    return isnan(d) ? 0x7e00 : __half_as_ushort(__float2half_rn(d));
}

__global__ void q4_qsa_pool_flush_rows_kernel(const float* idx, float* acc,
                                              unsigned char* qsa, int rows, int carry) {
    const int t = threadIdx.x, pool = blockIdx.x;
    const int complete = (carry + rows) / 4;
    if (pool < complete) {
        __shared__ float mean[128];
        const int start = pool * 4 - carry;
        float sum = start < 0 ? acc[t] : 0.0f;
        for (int r = max(0, start); r < start + 4; ++r) {
            sum = __fadd_rn(sum, idx[r * 640 + 512 + t]);
        }
        mean[t] = __fmul_rn(sum, 0.25f);
        __syncthreads();
        __shared__ float inv[4];
        const int group = t / 32, lane = t % 32;
        unsigned char* dst = qsa + pool * 136 + group * 34;
        if (lane == 0) {
            float peak = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float v = mean[group * 32 + i];
                if (fabsf(v) > fabsf(peak)) peak = v;
            }
            const float d = __fdiv_rn(peak, 127.0f);
            const unsigned short bits = q4_qsa_scale_bits(d);
            dst[0] = bits & 255;
            dst[1] = bits >> 8;
            inv[group] = d == 0.0f ? 0.0f : __fdiv_rn(1.0f, d);
        }
        __syncthreads();
        const float v = __fmul_rn(mean[t], inv[group]);
        const float rounded = __fadd_rn(v, v >= 0.0f ? 0.5f : -0.5f);
        const int z = isnan(rounded) ? 0 : __float2int_rz(fminf(127.0f, fmaxf(-127.0f, rounded)));
        dst[2 + lane] = static_cast<unsigned char>(z);
    }
    // Only CTA 0 reads the carry, so it can update the residual in place.
    if (pool == 0) {
        const int start = complete * 4 - carry;
        float sum = start < 0 ? acc[t] : 0.0f;
        for (int r = max(0, start); r < rows; ++r) {
            sum = __fadd_rn(sum, idx[r * 640 + 512 + t]);
        }
        acc[t] = sum;
    }
}

__global__ void q4_qsa_rows_metadata_kernel(int* pools, int* ends, int end0, int rows) {
    const int r = threadIdx.x;
    if (r < rows) {
        const int end = end0 + r;
        pools[r] = end / 4;
        ends[r] = end;
    }
}

static int q4_blocks(int n, int threads) { return (n + threads - 1) / threads; }

extern "C" {

void inkwell_qwen4_qsa_indexer_prep(float* idx, const float* qn, const float* kn,
                                    float* q, float* acc, void* qsa, int rows,
                                    int carry, int fp32, void* stream) {
    const auto s = (cudaStream_t)stream;
    if (fp32) {
        q4_qsa_indexer_prep_rows_kernel<true><<<dim3(rows, 5), 128, 0, s>>>(idx, qn, kn, q);
    } else {
        q4_qsa_indexer_prep_rows_kernel<false><<<dim3(rows, 5), 128, 0, s>>>(idx, qn, kn, q);
    }
    const int complete = (carry + rows) / 4;
    q4_qsa_pool_flush_rows_kernel<<<complete > 0 ? complete : 1, 128, 0, s>>>(
        idx, acc, static_cast<unsigned char*>(qsa), rows, carry);
}

void inkwell_qwen4_qsa_rows_metadata(int* pools, int* ends, int end0, int rows, void* stream) {
    q4_qsa_rows_metadata_kernel<<<1, 32, 0, (cudaStream_t)stream>>>(pools, ends, end0, rows);
}

void inkwell_qwen4_qsa_score_q8(const void* idx, const float* q, float* score, int n_pool,
                                float scale, void* stream) {
    if (idx == nullptr || q == nullptr || score == nullptr || n_pool <= 0) {
        return;
    }
    constexpr int POOLS = 32;
    q4_qsa_score_q8_kernel<4, 4><<<q4_blocks(n_pool, POOLS), POOLS * 4, 0,
                                  (cudaStream_t)stream>>>((const unsigned char*)idx, q, score,
                                                          n_pool, scale);
}

void inkwell_qwen4_qsa_topk(const float* scores, int n_pool, int n_top, int* out, void* stream) {
    if (scores == nullptr || out == nullptr || n_pool <= 0 || n_top <= 0 || n_top > n_pool) {
        return;
    }
    q4_qsa_topk_kernel<<<1, 1024, 0, (cudaStream_t)stream>>>(scores, n_pool, n_top, out);
}

void inkwell_qwen4_qsa_rows(const void* idx, const float* q, const int* pools,
                             float* scores, int* top, int rows, int stride, float scale,
                             void* stream) {
    const auto s = (cudaStream_t)stream;
    q4_qsa_score_q8_kernel<4, 4><<<q4_blocks(stride, 32), 128, 0, s>>>(
        (const unsigned char*)idx, q, scores, stride, scale, pools, rows);
    q4_qsa_topk_kernel<<<rows, 1024, 0, s>>>(scores, stride, 512, top, pools);
}

void inkwell_qwen4_qsa_expand_rows(const int* top, const int* pools, const int* ends,
                                   int* ids, int* counts, int rows, void* stream) {
    q4_qsa_expand_rows_kernel<<<rows, 512, 0, (cudaStream_t)stream>>>(
        top, pools, ends, ids, counts);
}

void inkwell_qwen4_qsa_scatter(void* dst, const void* src, const int* slots, int n, int cell_bytes,
                               void* stream) {
    if (dst == nullptr || src == nullptr || slots == nullptr || n <= 0 || cell_bytes <= 0 ||
        cell_bytes % 16 != 0) {
        return;
    }
    q4_qsa_scatter_kernel<<<n, 128, 0, (cudaStream_t)stream>>>(
        (unsigned char*)dst, (const unsigned char*)src, slots, n, cell_bytes);
}

}  // extern "C"
