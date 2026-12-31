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
__global__ void q4_qsa_score_q8_kernel(const unsigned char* __restrict__ idx,
                                     const float* __restrict__ q,
                                     float* __restrict__ score, int n_pool, float scale,
                                     const int* pools, int rows) {
    constexpr int DH = 128, ROW = 136, LANES = 8, POOLS = 16;
    __align__(16) __shared__ unsigned char srow[POOLS * ROW];
    __shared__ float sq[4 * DH];
    const int base = blockIdx.x * POOLS;
    const int bytes = min(POOLS, n_pool - base) * ROW;
    const unsigned char* src = idx + (long long)base * ROW;
    const int t = threadIdx.x, lane = t & (LANES - 1), slot = t / LANES;
    const int p = base + slot;
    for (int i = t * 4; i < bytes; i += POOLS * LANES * 4) {
        *reinterpret_cast<unsigned int*>(&srow[i]) =
            __ldg(reinterpret_cast<const unsigned int*>(&src[i]));
    }
    for (int r = 0; r < rows; ++r) {
        const int visible = pools ? pools[r] : n_pool;
        if (base >= visible) continue;
        for (int i = t; i < 4 * DH; i += POOLS * LANES) {
            sq[i] = q[(long long)r * 4 * DH + i];
        }
        __syncthreads();
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        if (p < visible) {
            const unsigned char* row = &srow[slot * ROW];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const unsigned char* blk = row + b * 34;
                const float d = __half2float(*reinterpret_cast<const __half*>(blk));
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int i = b * 32 + g * 8 + lane;
                    const float kv = __fmul_rn((float)*(const signed char*)(blk + 2 + g * 8 + lane), d);
                    a0 = __fadd_rn(a0, __fmul_rn(sq[0 * DH + i], kv));
                    a1 = __fadd_rn(a1, __fmul_rn(sq[1 * DH + i], kv));
                    a2 = __fadd_rn(a2, __fmul_rn(sq[2 * DH + i], kv));
                    a3 = __fadd_rn(a3, __fmul_rn(sq[3 * DH + i], kv));
                }
            }
        }
        float h0 = 0.f, h1 = 0.f, h2 = 0.f, h3 = 0.f;
#pragma unroll
        for (int i = 0; i < LANES; ++i) {
            h0 = __fadd_rn(h0, __shfl_sync(0xffffffffu, a0, i, LANES));
            h1 = __fadd_rn(h1, __shfl_sync(0xffffffffu, a1, i, LANES));
            h2 = __fadd_rn(h2, __shfl_sync(0xffffffffu, a2, i, LANES));
            h3 = __fadd_rn(h3, __shfl_sync(0xffffffffu, a3, i, LANES));
        }
        if (p < visible && lane == 0) {
            float sum = __fadd_rn(0.f, fmaxf(h0, 0.f));
            sum = __fadd_rn(sum, fmaxf(h1, 0.f));
            sum = __fadd_rn(sum, fmaxf(h2, 0.f));
            sum = __fadd_rn(sum, fmaxf(h3, 0.f));
            score[(long long)r * n_pool + p] = __fmul_rn(sum, scale);
        }
        __syncthreads();
    }
}

// Specialized 2-row QSA scorer: unpacks each Q8_0 pool key once for both rows,
// preserving exact per-lane/per-head __fadd_rn/__fmul_rn rounding order.
__global__ void q4_qsa_score_q8_m2_kernel(const unsigned char* __restrict__ idx,
                                          const float* __restrict__ q,
                                          float* __restrict__ score, int n_pool, float scale,
                                          const int* pools) {
    constexpr int DH = 128, ROW = 136, LANES = 8, POOLS = 16;
    __align__(16) __shared__ unsigned char srow[POOLS * ROW];
    __shared__ float sq0[4 * DH];
    __shared__ float sq1[4 * DH];
    const int base = blockIdx.x * POOLS;
    const int v0 = pools[0], v1 = pools[1];
    const int vmax = max(v0, v1);
    if (base >= vmax) return;
    const int bytes = min(POOLS, n_pool - base) * ROW;
    const unsigned char* src = idx + (long long)base * ROW;
    const int t = threadIdx.x, lane = t & (LANES - 1), slot = t / LANES;
    const int p = base + slot;
    for (int i = t * 4; i < bytes; i += POOLS * LANES * 4) {
        *reinterpret_cast<unsigned int*>(&srow[i]) =
            __ldg(reinterpret_cast<const unsigned int*>(&src[i]));
    }
    for (int i = t; i < 4 * DH; i += POOLS * LANES) {
        sq0[i] = q[i];
        sq1[i] = q[4 * DH + i];
    }
    __syncthreads();
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
    if (p < vmax) {
        const unsigned char* row = &srow[slot * ROW];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const unsigned char* blk = row + b * 34;
            const float d = __half2float(*reinterpret_cast<const __half*>(blk));
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int i = b * 32 + g * 8 + lane;
                const float kv = __fmul_rn((float)*(const signed char*)(blk + 2 + g * 8 + lane), d);
                a0 = __fadd_rn(a0, __fmul_rn(sq0[0 * DH + i], kv));
                a1 = __fadd_rn(a1, __fmul_rn(sq0[1 * DH + i], kv));
                a2 = __fadd_rn(a2, __fmul_rn(sq0[2 * DH + i], kv));
                a3 = __fadd_rn(a3, __fmul_rn(sq0[3 * DH + i], kv));
                b0 = __fadd_rn(b0, __fmul_rn(sq1[0 * DH + i], kv));
                b1 = __fadd_rn(b1, __fmul_rn(sq1[1 * DH + i], kv));
                b2 = __fadd_rn(b2, __fmul_rn(sq1[2 * DH + i], kv));
                b3 = __fadd_rn(b3, __fmul_rn(sq1[3 * DH + i], kv));
            }
        }
    }
    float h0 = 0.f, h1 = 0.f, h2 = 0.f, h3 = 0.f;
    float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
#pragma unroll
    for (int i = 0; i < LANES; ++i) {
        h0 = __fadd_rn(h0, __shfl_sync(0xffffffffu, a0, i, LANES));
        h1 = __fadd_rn(h1, __shfl_sync(0xffffffffu, a1, i, LANES));
        h2 = __fadd_rn(h2, __shfl_sync(0xffffffffu, a2, i, LANES));
        h3 = __fadd_rn(h3, __shfl_sync(0xffffffffu, a3, i, LANES));
        g0 = __fadd_rn(g0, __shfl_sync(0xffffffffu, b0, i, LANES));
        g1 = __fadd_rn(g1, __shfl_sync(0xffffffffu, b1, i, LANES));
        g2 = __fadd_rn(g2, __shfl_sync(0xffffffffu, b2, i, LANES));
        g3 = __fadd_rn(g3, __shfl_sync(0xffffffffu, b3, i, LANES));
    }
    if (lane == 0) {
        if (p < v0) {
            float sum = __fadd_rn(0.f, fmaxf(h0, 0.f));
            sum = __fadd_rn(sum, fmaxf(h1, 0.f));
            sum = __fadd_rn(sum, fmaxf(h2, 0.f));
            sum = __fadd_rn(sum, fmaxf(h3, 0.f));
            score[p] = __fmul_rn(sum, scale);
        }
        if (p < v1) {
            float sum = __fadd_rn(0.f, fmaxf(g0, 0.f));
            sum = __fadd_rn(sum, fmaxf(g1, 0.f));
            sum = __fadd_rn(sum, fmaxf(g2, 0.f));
            sum = __fadd_rn(sum, fmaxf(g3, 0.f));
            score[(long long)n_pool + p] = __fmul_rn(sum, scale);
        }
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
    constexpr int MAX_CAND = 2048;
    __shared__ int hist[256];
    __shared__ int warp_sum[8];
    __shared__ int warp_gt[32], warp_eq[32];
    __shared__ int total_gt, total_eq;
    __shared__ unsigned int prefix;
    __shared__ int remaining;
    __shared__ int cand_total;
    __shared__ int cand_n;
    __shared__ unsigned int s_cand[MAX_CAND];

    if (threadIdx.x == 0) {
        prefix = 0u;
        remaining = n_top;
        total_gt = total_eq = 0;
        cand_total = 0;
        cand_n = 0;
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int limit = (n + 1023) & ~1023;
    bool use_shared = false;

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (threadIdx.x < 256) {
            hist[threadIdx.x] = 0;
        }
        __syncthreads();
        const unsigned int mask = shift == 24 ? 0u : ~((1u << (shift + 8)) - 1u);
        const unsigned int want = prefix;
        if (shift == 24) {
            // Warp-aggregate top-byte histogram updates: exponent clustering on
            // Pascal sm_61 serializes 32-lane shared atomics onto 1-2 bins.
            for (int i = threadIdx.x; i < limit; i += blockDim.x) {
                const bool valid = i < n;
                const unsigned int key = valid ? q4_order_key(__ldg(&scores[i])) : 0u;
                const unsigned int bin = (key >> 24) & 0xFFu;
                unsigned int m = __ballot_sync(0xffffffffu, valid);
                while (m) {
                    const int leader = __ffs(m) - 1;
                    const unsigned int leader_bin = __shfl_sync(0xffffffffu, bin, leader);
                    const unsigned int same =
                        __ballot_sync(0xffffffffu, (m & (1u << lane)) && bin == leader_bin);
                    if (lane == leader) {
                        atomicAdd(&hist[leader_bin], __popc(same));
                    }
                    m &= ~same;
                }
            }
        } else if (shift == 8 && cand_total <= MAX_CAND) {
            // Fuse pass-3 histogram with compacting surviving keys into shared
            // memory so pass 4 (shift == 0) performs zero global reads.
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                const unsigned int key = q4_order_key(__ldg(&scores[i]));
                if ((key & mask) == want) {
                    const int pos = atomicAdd(&cand_n, 1);
                    if (pos < MAX_CAND) s_cand[pos] = key;
                    atomicAdd(&hist[(key >> 8) & 0xFFu], 1);
                }
            }
            use_shared = true;
        } else if (shift == 0 && use_shared) {
            const int cn = cand_n;
            for (int i = threadIdx.x; i < cn; i += blockDim.x) {
                const unsigned int key = s_cand[i];
                if ((key & mask) == want) {
                    atomicAdd(&hist[key & 0xFFu], 1);
                }
            }
        } else {
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                const unsigned int key = q4_order_key(__ldg(&scores[i]));
                if ((key & mask) == want) {
                    atomicAdd(&hist[(key >> shift) & 0xFFu], 1);
                }
            }
        }
        __syncthreads();

        // Parallel 256-bin descending prefix scan (t = 0 is bin 255).
        const int rem = remaining;
        int b = 0, c = 0, s = 0;
        if (threadIdx.x < 256) {
            b = 255 - threadIdx.x;
            c = hist[b];
            s = c;
#pragma unroll
            for (int delta = 1; delta < 32; delta <<= 1) {
                const int p = __shfl_up_sync(0xffffffffu, s, delta);
                if (lane >= delta) s += p;
            }
            if (lane == 31) warp_sum[warp] = s;
        }
        __syncthreads();
        if (warp == 0) {
            int ws = lane < 8 ? warp_sum[lane] : 0;
#pragma unroll
            for (int delta = 1; delta < 8; delta <<= 1) {
                const int p = __shfl_up_sync(0xffffffffu, ws, delta);
                if (lane >= delta) ws += p;
            }
            if (lane < 8) warp_sum[lane] = ws;
        }
        __syncthreads();
        if (threadIdx.x < 256) {
            const int base_w = warp > 0 ? warp_sum[warp - 1] : 0;
            const int incl = base_w + s;
            const int excl = incl - c;
            if (excl < rem && incl >= rem) {
                prefix |= (unsigned int)b << shift;
                remaining = rem - excl;
                cand_total = c;
            }
        }
        __syncthreads();
    }

    // Radix leaves the tie allowance in remaining. Scan both predicates in
    // index order, clipping only the equal-key prefix at that allowance.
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
    __shared__ double dsq[128];
    __shared__ float sums[128];
    const float xv = x[t];
    // The reference uses a sequential FP64 reciprocal, not RMS rsqrt.
    if constexpr (FP32) {
        sums[t] = __fmul_rn(xv, xv);
        __syncthreads();
        for (int width = 64; width > 0; width >>= 1) {
            if (t < width) sums[t] = __fadd_rn(sums[t], sums[t + width]);
            __syncthreads();
        }
        if (t == 0) sums[0] = __fdiv_rn(1.0f, __fadd_rn(sums[0] / 128.0f, 1e-6f));
    } else {
        // Compute all 128 FP64 squares in parallel, then sum in exact ascending order.
        const double vd = (double)xv;
        dsq[t] = __dmul_rn(vd, vd);
        __syncthreads();
        if (t == 0) {
            double ss = 0.0;
            for (int i = 0; i < 128; ++i) {
                ss = __dadd_rn(ss, dsq[i]);
            }
            inv = __ddiv_rn(1.0, __dadd_rn(ss / 128.0, 1e-6));
        }
    }
    __syncthreads();
    const float norm = FP32 ? __fmul_rn(xv, sums[0]) : __double2float_rn(__dmul_rn(xv, inv));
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

struct Q4QsaSnaps { float* ptr[5]; };

template <bool SNAP = false>
__global__ void q4_qsa_pool_flush_rows_kernel(const float* idx, float* acc,
                                              unsigned char* qsa, int rows, int carry,
                                              Q4QsaSnaps snaps) {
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
                const float raw = mean[group * 32 + i];
                const float v = isfinite(raw) ? raw : 0.0f;
                if (fabsf(v) > fabsf(peak)) peak = v;
            }
            const float d = __fdiv_rn(peak, 127.0f);
            const unsigned short bits = q4_qsa_scale_bits(d);
            dst[0] = bits & 255;
            dst[1] = bits >> 8;
            inv[group] = d == 0.0f ? 0.0f : __fdiv_rn(1.0f, d);
        }
        __syncthreads();
        const float raw_v = mean[t];
        const float v = isfinite(raw_v) ? __fmul_rn(raw_v, inv[group]) : 0.0f;
        const float rounded = __fadd_rn(v, v >= 0.0f ? 0.5f : -0.5f);
        const int z = isnan(rounded) ? 0 : __float2int_rz(fminf(127.0f, fmaxf(-127.0f, rounded)));
        dst[2 + lane] = static_cast<unsigned char>(z);
    }
    // Only CTA 0 reads the carry, so it can update the residual (and emit
    // exact per-row rollback snapshots) in place.
    if (pool == 0) {
        if constexpr (SNAP) {
            float cur = acc[t];
            int c = carry;
            for (int r = 0; r < rows; ++r) {
                cur = __fadd_rn(cur, idx[r * 640 + 512 + t]);
                c += 1;
                if (c == 4) {
                    cur = 0.0f;
                    c = 0;
                }
                snaps.ptr[r][t] = cur;
            }
            acc[t] = cur;
        } else {
            const int start = complete * 4 - carry;
            float sum = start < 0 ? acc[t] : 0.0f;
            for (int r = max(0, start); r < rows; ++r) {
                sum = __fadd_rn(sum, idx[r * 640 + 512 + t]);
            }
            acc[t] = sum;
        }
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
    q4_qsa_pool_flush_rows_kernel<false><<<complete > 0 ? complete : 1, 128, 0, s>>>(
        idx, acc, static_cast<unsigned char*>(qsa), rows, carry, Q4QsaSnaps{});
}

void inkwell_qwen4_qsa_indexer_prep_snaps(float* idx, const float* qn, const float* kn,
                                          float* q, float* acc, void* qsa,
                                          float* const* snap_ptrs, int rows,
                                          int carry, int fp32, void* stream) {
    const auto s = (cudaStream_t)stream;
    Q4QsaSnaps snaps{};
    for (int r = 0; r < rows && r < 5; ++r) snaps.ptr[r] = snap_ptrs[r];
    if (fp32) {
        q4_qsa_indexer_prep_rows_kernel<true><<<dim3(rows, 5), 128, 0, s>>>(idx, qn, kn, q);
    } else {
        q4_qsa_indexer_prep_rows_kernel<false><<<dim3(rows, 5), 128, 0, s>>>(idx, qn, kn, q);
    }
    const int complete = (carry + rows) / 4;
    q4_qsa_pool_flush_rows_kernel<true><<<complete > 0 ? complete : 1, 128, 0, s>>>(
        idx, acc, static_cast<unsigned char*>(qsa), rows, carry, snaps);
}

void inkwell_qwen4_qsa_rows_metadata(int* pools, int* ends, int end0, int rows, void* stream) {
    q4_qsa_rows_metadata_kernel<<<1, 32, 0, (cudaStream_t)stream>>>(pools, ends, end0, rows);
}

void inkwell_qwen4_qsa_score_q8(const void* idx, const float* q, float* score, int n_pool,
                                float scale, void* stream) {
    if (idx == nullptr || q == nullptr || score == nullptr || n_pool <= 0) {
        return;
    }
    q4_qsa_score_q8_kernel<<<q4_blocks(n_pool, 16), 128, 0, (cudaStream_t)stream>>>(
        (const unsigned char*)idx, q, score, n_pool, scale, nullptr, 1);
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
    if (rows == 2) {
        q4_qsa_score_q8_m2_kernel<<<q4_blocks(stride, 16), 128, 0, s>>>(
            (const unsigned char*)idx, q, scores, stride, scale, pools);
    } else {
        q4_qsa_score_q8_kernel<<<q4_blocks(stride, 16), 128, 0, s>>>(
            (const unsigned char*)idx, q, scores, stride, scale, pools, rows);
    }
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
