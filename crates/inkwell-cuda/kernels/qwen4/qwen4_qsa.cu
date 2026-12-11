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
                                       float* __restrict__ score, int n_pool, float scale) {
    constexpr int DH = NB * 32;
    constexpr int ROW = NB * 34;
    constexpr int POOLS = 32;

    __align__(16) __shared__ unsigned char srow[POOLS * ROW];
    __shared__ float sq[NH * DH];
    __shared__ float shead[POOLS * NH];

    const int base_pool = blockIdx.x * POOLS;
    const int live = min(POOLS, n_pool - base_pool);
    const int nbytes = live * ROW;
    const unsigned char* src = idx + (long long)base_pool * ROW;
    for (int i = threadIdx.x * 4; i < nbytes; i += blockDim.x * 4) {
        *reinterpret_cast<unsigned int*>(&srow[i]) =
            *reinterpret_cast<const unsigned int*>(&src[i]);
    }
    for (int i = threadIdx.x; i < NH * DH; i += blockDim.x) {
        sq[i] = q[i];
    }
    __syncthreads();

    const int head = threadIdx.x & (NH - 1);
    const int slot = threadIdx.x / NH;
    const int p = base_pool + slot;
    if (p < n_pool) {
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
    if (p < n_pool && head == 0) {
        const float* h = &shead[slot * NH];
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < NH; ++i) {
            total = __fadd_rn(total, fmaxf(h[i], 0.0f));
        }
        score[p] = __fmul_rn(total, scale);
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
                                   int* __restrict__ out) {
    __shared__ int hist[256];
    __shared__ int base;
    __shared__ int warp_cnt[32];
    __shared__ int chunk_base;
    __shared__ unsigned int prefix;
    __shared__ int remaining;

    if (threadIdx.x == 0) {
        prefix = 0u;
        remaining = n_top;
        base = 0;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = threadIdx.x; b < 256; b += blockDim.x) {
            hist[b] = 0;
        }
        __syncthreads();
        const unsigned int mask = ~((1u << (shift + 8)) - 1u);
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

    // `prefix` is now the n_top-th largest key: emit everything above it, then
    // fill the rest from the tied keys in ascending index order.
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (q4_order_key(scores[i]) > prefix) {
            out[atomicAdd(&base, 1)] = i;
        }
    }
    __syncthreads();

    const int limit = n_top;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = (int)((blockDim.x + 31) >> 5);

    for (int chunk = 0; chunk < n; chunk += blockDim.x) {
        const int i = chunk + threadIdx.x;
        const bool eq = (i < n) && (base < limit) && (q4_order_key(scores[i]) == prefix);
        const unsigned int bitmask = __ballot_sync(0xffffffffu, eq);
        const int rank = __popc(bitmask & ((1u << lane) - 1u));
        if (lane == 0) {
            warp_cnt[warp] = __popc(bitmask);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int sum = 0;
            for (int w = 0; w < n_warps; ++w) {
                const int c = warp_cnt[w];
                warp_cnt[w] = sum;
                sum += c;
            }
            chunk_base = sum;
        }
        __syncthreads();
        if (eq) {
            const int pos = base + warp_cnt[warp] + rank;
            if (pos < limit) {
                out[pos] = i;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            base += chunk_base;
        }
        __syncthreads();
        if (base >= limit) {
            break;
        }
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

static int q4_blocks(int n, int threads) { return (n + threads - 1) / threads; }

extern "C" {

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
