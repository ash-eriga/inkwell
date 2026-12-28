// Qwen4 full-attention kernels: 10 of the 40 layers. Ported from Prometheus
// kernels/cuda/qwen4_attn.cu and prefill_attn.cu.
//
//   q, gate = W_q @ x, rmsnorm_256(q), partial RoPE      inkwell_qwen4_attn_qk_prep
//   k       = W_k @ x, rmsnorm_256(k), same RoPE
//   out     = softmax(q.k^T / 16) @ v, 16 q heads : 2 kv heads
//   out    *= sigmoid(gate)          fp16 (default) or paged Q8_0 (opt-in)
//
// The cells a token attends to arrive as a list of logical positions: the QSA
// top-k expansion for an indexed layer, `0..n_kv-1` for a dense one. Positions
// map to physical pages through the block table, so the kernels read exactly the
// paged layout the KV manager writes. `PAGE1` (page_tokens == 1) is the engine's
// case and folds the table and the divide away.
//
// Shared-KV GQA: one block owns a kv head and the `n_qh / n_kvh` q heads that
// read it; a cell's K and V are staged into shared once and read by all of them,
// so each KV byte crosses DRAM once per block instead of once per head. Warp `h`
// owns q head `h`, each lane holds eight q values 32 apart (conflict-free shared
// reads), and each head keeps its own online softmax state in registers.
// Split-K flash decoding slices the cell list across blocks; `attn_combine`
// merges the partials in split order.

#include "qwen4.h"
#include "qwen4_nvfp4.cuh"
#include "qwen4_common.cuh"

// ---------------------------------------------------------------------------
// Fused q/k preparation for `rows` chunk rows at positions `pos0 + row`.
//
// `qfull`'s row layout is `[q head 0 (dh) | gate head 0 (dh) | q head 1 | ...]`,
// which is what the q projection produces. The rmsnorm sum is kept in double and
// accumulated in ascending index order by one thread, and the rotation angle is
// `pos * freq[j]` with the host's double table, so the result matches the host
// reference bit for bit.
// ---------------------------------------------------------------------------
template<bool FP32>
__global__ void q4_attn_qk_prep_rows_kernel(const float* __restrict__ qfull,
                                            const float* __restrict__ qn,
                                            const float* __restrict__ kraw,
                                            const float* __restrict__ kn, float* __restrict__ q,
                                            float* __restrict__ k, float* __restrict__ gate_sig,
                                            const double* __restrict__ freq, long long pos0,
                                            int n_qh, int dh, int n_rot, float eps,
                                            long long q_full_pitch, long long k_raw_pitch,
                                            long long q_pitch, long long k_pitch,
                                            long long g_pitch) {
    const int row = blockIdx.x;
    const long long row_i = blockIdx.y;
    const bool is_q = row < n_qh;
    const int head = is_q ? row : row - n_qh;
    const int stride = 2 * dh;
    const float* src = is_q ? qfull + row_i * q_full_pitch + (long long)head * stride
                            : kraw + row_i * k_raw_pitch + (long long)head * dh;
    const float* w = is_q ? qn : kn;
    float* dst = is_q ? q + row_i * q_pitch + (long long)head * dh
                      : k + row_i * k_pitch + (long long)head * dh;

    if (dh <= 256 && blockDim.x == 256) {
        // Fast path for Qwen4 (dh = 256, blockDim.x = 256): read src once into
        // a register, stage only rotated elements in shared memory, and write
        // each dst element exactly once.
        __shared__ float sh[256];
        __shared__ float red[33];
        __shared__ double ss;

        const int tid = (int)threadIdx.x;
        const bool in_dh = tid < dh;
        const float sv = in_dh ? src[tid] : 0.0f;
        float inv_f = 0.0f;
        double inv_d = 0.0;
        if (FP32) {
            const float total = q4_block_sum(sv * sv, red);
            inv_f = __fdiv_rn(1.0f, sqrtf(total / (float)dh + eps));
        } else {
            if (in_dh) {
                sh[tid] = sv;
            }
            __syncthreads();
            if (tid == 0) {
                double acc = 0.0;
                for (int i = 0; i < dh; ++i) {
                    const double v = (double)sh[i];
                    acc += v * v;
                }
                ss = acc;
            }
            __syncthreads();
            inv_d = 1.0 / sqrt(ss / (double)dh + (double)eps);
        }

        if (in_dh) {
            const float nv = (FP32 ? sv * inv_f : (float)((double)sv * inv_d)) * w[tid];
            if (tid < n_rot) {
                sh[tid] = nv;
            } else {
                dst[tid] = nv;
            }
            if (is_q) {
                gate_sig[row_i * g_pitch + (long long)head * dh + tid] = q4_sigmoid(src[dh + tid]);
            }
        }
        __syncthreads();

        const int pairs = n_rot >> 1;
        const long long pos = pos0 + row_i;
        if (tid < pairs) {
            const double angle = (double)pos * freq[tid];
            double s;
            double c;
            sincos(angle, &s, &c);
            const float x0 = sh[2 * tid];
            const float x1 = sh[2 * tid + 1];
            dst[2 * tid] = (float)((double)x0 * c - (double)x1 * s);
            dst[2 * tid + 1] = (float)((double)x0 * s + (double)x1 * c);
        }
        return;
    }

    __shared__ double ss;
    __shared__ float inv32;
    if (threadIdx.x == 0) {
        if constexpr (FP32) {
            float acc = 0.0f;
            for (int i = 0; i < dh; ++i) acc = fmaf(src[i], src[i], acc);
            inv32 = __fdiv_rn(1.0f, sqrtf(acc / dh + eps));
        } else {
            double acc = 0.0;
            for (int i = 0; i < dh; ++i) {
                const double v = (double)src[i];
                acc += v * v;
            }
            ss = acc;
        }
    }
    __syncthreads();
    const double inv = FP32 ? 0.0 : 1.0 / sqrt(ss / (double)dh + (double)eps);
    for (int i = threadIdx.x; i < dh; i += blockDim.x) {
        dst[i] = (FP32 ? src[i] * inv32 : (float)((double)src[i] * inv)) * w[i];
    }
    if (is_q) {
        const float* g = src + dh;
        for (int i = threadIdx.x; i < dh; i += blockDim.x) {
            gate_sig[row_i * g_pitch + (long long)head * dh + i] = q4_sigmoid(g[i]);
        }
    }
    __syncthreads();

    const int pairs = n_rot >> 1;
    const long long pos = pos0 + row_i;
    for (int j = threadIdx.x; j < pairs; j += blockDim.x) {
        const double angle = (double)pos * freq[j];
        double s;
        double c;
        sincos(angle, &s, &c);
        const float x0 = dst[2 * j];
        const float x1 = dst[2 * j + 1];
        dst[2 * j] = (float)((double)x0 * c - (double)x1 * s);
        dst[2 * j + 1] = (float)((double)x0 * s + (double)x1 * c);
    }
}

// ---------------------------------------------------------------------------
// The fp16 / NVFP4 KV decode pass.
//
// Zero local stack frame: each staging warp (u_stage = warp >> 1, is_v = warp & 1)
// resolves its own cell index directly in registers (no runtime-indexed pos_u[]
// or live[] arrays) and publishes liveness via shared live_s[TILE]. NVFP4 uses
// STR = 34 so every lane writes 4x float2 (STS.64) with zero dot bank conflicts;
// FP16 stages via 128-bit uint4 LDG.128 + __half22float2 + float2 STS.64.
// ---------------------------------------------------------------------------
template <int NB, int PAGE1, int TILE, bool NVFP4 = false>
__global__ void q4_attn_fp16_kernel(const __half* __restrict__ kv,
                                    const int* __restrict__ block_table, int page_tokens,
                                    const int* __restrict__ ids, int n_ids, int n_kv,
                                    const float* __restrict__ q, float* __restrict__ partial,
                                    int n_kvh, int ratio, int n_splits, float scale,
                                    const int* counts = nullptr, int pos0 = 0) {
    constexpr int DH = NB * 32;
    constexpr int STR = NVFP4 ? 34 : 32;

    __shared__ __align__(16) float sk[TILE][NB * STR];
    __shared__ __align__(16) float sv[TILE][NB * STR];
    __shared__ __align__(16) int live_s[TILE];

    const int bx = NVFP4 ? blockIdx.y : blockIdx.x;
    if (counts) {
        const int r = NVFP4 ? blockIdx.x : blockIdx.y;
        const int count = counts[r];
        if (!NVFP4) n_kv = pos0 + r + 1;
        else if (count < 0) n_kv = -count;
        n_ids = count < 0
            ? (NVFP4 ? -count : n_kv)
            : (NVFP4 ? max(0, min(count, q4_nvfp4::id_stride)) : count);
        ids = count < 0 ? nullptr : ids + (long long)r * 2056;
        q += (long long)r * n_kvh * ratio * DH;
        partial += (long long)r * n_kvh * ratio * n_splits * (DH + 2);
        n_splits = min(n_splits, (n_ids + 31) / 32);
        if (bx >= n_kvh * n_splits) return;
    }
    const int kvh = bx / n_splits;
    const int split = bx % n_splits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int u_stage = warp >> 1;
    const bool is_v = (warp & 1) != 0;

    const long long vec_elems = (long long)n_kvh * DH;
    const long long page_elems = 2 * (long long)page_tokens * vec_elems;
    const long long k_off = (long long)kvh * DH;
    const long long v_off = k_off + (long long)page_tokens * vec_elems;

    const int qh = kvh * ratio + warp;
    const bool active = warp < ratio;
    float qreg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qreg[i] = active ? q[(long long)qh * DH + i * 32 + lane] : 0.0f;
    }
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;

    const int nv_codes_off = (is_v ? 256 : 0) + kvh * 128 + lane * 4;
    const int nv_scale_off = (is_v ? 544 : 512) + kvh * 16 + (lane >> 1);
    const int nv_base_slot = (lane >> 2) * STR + (lane & 3) * 8;

    for (int j = 0;; j += TILE) {
        if (split + j * n_splits >= n_ids) {
            break;
        }
        // Each pair of warps stages one tile slot directly from its own t/pos:
        // no runtime-indexed local arrays, so zero stack frame on sm_61.
        const int t_stage = split + (j + u_stage) * n_splits;
        const int pos_stage = t_stage < n_ids ? (ids ? __ldg(ids + t_stage) : t_stage) : -1;
        const bool live_stage = pos_stage >= 0 && pos_stage < n_kv;
        if (!is_v && lane == 0) {
            live_s[u_stage] = live_stage ? 1 : 0;
        }
        if (live_stage) {
            if constexpr (NVFP4) {
                const auto* cell = reinterpret_cast<const unsigned char*>(kv)
                    + (long long)pos_stage * q4_nvfp4::cell_bytes;
                const unsigned packed = __ldg(reinterpret_cast<const unsigned*>(cell + nv_codes_off));
                const unsigned sc_idx = __ldg(cell + nv_scale_off);
                const float hsc = 0.5f * q4_nvfp4::scale(sc_idx);
                float2* dst2 = reinterpret_cast<float2*>((is_v ? sv[u_stage] : sk[u_stage]) + nv_base_slot);
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const unsigned n0 = (packed >> (8 * b)) & 15u;
                    const unsigned n1 = (packed >> (8 * b + 4)) & 15u;
                    const float a0 = float((0xc8643210u >> ((n0 & 7u) * 4)) & 15u) * hsc;
                    const float a1 = float((0xc8643210u >> ((n1 & 7u) * 4)) & 15u) * hsc;
                    dst2[b] = make_float2(((n0 & 8u) && a0 != 0.0f) ? -a0 : a0,
                                          ((n1 & 8u) && a1 != 0.0f) ? -a1 : a1);
                }
            } else {
                const __half* cell;
                if (PAGE1) {
                    cell = kv + (long long)pos_stage * (2 * vec_elems);
                } else {
                    const int page = __ldg(block_table + pos_stage / page_tokens);
                    const int slot = pos_stage - (pos_stage / page_tokens) * page_tokens;
                    cell = kv + (long long)page * page_elems + (long long)slot * vec_elems;
                }
                const __half* src = cell + (is_v ? v_off : k_off);
                const uint4 packed = __ldg(reinterpret_cast<const uint4*>(src) + lane);
                float2* dst2 = reinterpret_cast<float2*>((is_v ? sv[u_stage] : sk[u_stage]) + lane * 8);
                __half2_raw p0, p1, p2, p3;
                p0.x = static_cast<unsigned short>(packed.x);
                p0.y = static_cast<unsigned short>(packed.x >> 16);
                p1.x = static_cast<unsigned short>(packed.y);
                p1.y = static_cast<unsigned short>(packed.y >> 16);
                p2.x = static_cast<unsigned short>(packed.z);
                p2.y = static_cast<unsigned short>(packed.z >> 16);
                p3.x = static_cast<unsigned short>(packed.w);
                p3.y = static_cast<unsigned short>(packed.w >> 16);
                dst2[0] = __half22float2(__half2(p0));
                dst2[1] = __half22float2(__half2(p1));
                dst2[2] = __half22float2(__half2(p2));
                dst2[3] = __half22float2(__half2(p3));
            }
        }
        __syncthreads();  // the tile and live_s are published
        const int4 lv = *reinterpret_cast<const int4*>(live_s);
        if ((lv.x | lv.y | lv.z | lv.w) != 0 && active) {
            if constexpr (NVFP4) {
                // Evaluate all 4 cells and interleave the 4 warp reductions.
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int idx = i * STR + lane;
                    const float qv = qreg[i];
                    a0 = fmaf(qv, sk[0][idx], a0);
                    a1 = fmaf(qv, sk[1][idx], a1);
                    a2 = fmaf(qv, sk[2][idx], a2);
                    a3 = fmaf(qv, sk[3][idx], a3);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float t0 = __shfl_xor_sync(0xffffffffu, a0, off);
                    const float t1 = __shfl_xor_sync(0xffffffffu, a1, off);
                    const float t2 = __shfl_xor_sync(0xffffffffu, a2, off);
                    const float t3 = __shfl_xor_sync(0xffffffffu, a3, off);
                    a0 += t0;
                    a1 += t1;
                    a2 += t2;
                    a3 += t3;
                }
                float l0 = a0 * scale;
                float l1 = a1 * scale;
                float l2 = a2 * scale;
                float l3 = a3 * scale;
                if (!lv.x || !isfinite(l0)) l0 = -INFINITY;
                if (!lv.y || !isfinite(l1)) l1 = -INFINITY;
                if (!lv.z || !isfinite(l2)) l2 = -INFINITY;
                if (!lv.w || !isfinite(l3)) l3 = -INFINITY;
                const float tile_m = fmaxf(fmaxf(fmaxf(fmaxf(m, l0), l1), l2), l3);
                if (tile_m != -INFINITY) {
                    if (tile_m != m) {
                        const float corr = expf(m - tile_m);
                        l *= corr;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc[i] *= corr;
                        }
                        m = tile_m;
                    }
                    if (l0 != -INFINITY) {
                        const float w = expf(l0 - m);
                        l += w;
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[i] = fmaf(w, sv[0][i * STR + lane], acc[i]);
                    }
                    if (l1 != -INFINITY) {
                        const float w = expf(l1 - m);
                        l += w;
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[i] = fmaf(w, sv[1][i * STR + lane], acc[i]);
                    }
                    if (l2 != -INFINITY) {
                        const float w = expf(l2 - m);
                        l += w;
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[i] = fmaf(w, sv[2][i * STR + lane], acc[i]);
                    }
                    if (l3 != -INFINITY) {
                        const float w = expf(l3 - m);
                        l += w;
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[i] = fmaf(w, sv[3][i * STR + lane], acc[i]);
                    }
                }
            } else {
                const int lv_arr[4] = {lv.x, lv.y, lv.z, lv.w};
#pragma unroll
                for (int u = 0; u < TILE; ++u) {
                    if (!lv_arr[u]) {
                        continue;
                    }
                    float logit = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        logit = fmaf(qreg[i], sk[u][i * STR + lane], logit);
                    }
                    logit = q4_warp_sum(logit) * scale;
                    if (!isfinite(logit)) {
                        logit = -INFINITY;  // a masked cell must not poison the running max
                    }
                    if (logit != -INFINITY) {
                        if (logit <= m) {
                            const float w = expf(logit - m);
                            l += w;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                acc[i] = fmaf(w, sv[u][i * STR + lane], acc[i]);
                            }
                        } else {
                            const float corr = expf(m - logit);
                            m = logit;
                            l = l * corr + 1.0f;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                acc[i] = fmaf(acc[i], corr, sv[u][i * STR + lane]);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();  // separates this tile's reads from the next writes
    }

    if (!active) {
        return;
    }
    float* p = partial + (long long)(qh * n_splits + split) * (DH + 2);
    if (lane == 0) {
        p[0] = m;
        p[1] = l;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[2 + i * 32 + lane] = acc[i];
    }
}

// ---------------------------------------------------------------------------
// The same pass over a paged Q8_0 cache: a cell's K and V are 34-byte ggml
// blocks, dequantized into shared once per cell and read by all heads.
// ---------------------------------------------------------------------------
template <int NB, int PAGE1, int TILE>
__global__ void q4_attn_paged_q8_kernel(const q4_kv_q8_block* __restrict__ kv,
                                        const int* __restrict__ block_table, int page_tokens,
                                        const int* __restrict__ ids, int n_ids, int n_kv,
                                        const float* __restrict__ q, float* __restrict__ partial,
                                        int n_kvh, int ratio, int n_splits, float scale) {
    constexpr int DH = NB * 32;
    constexpr int WARPS = 8;

    __shared__ float sk[TILE][DH];
    __shared__ float sv[TILE][DH];

    const int kvh = blockIdx.x / n_splits;
    const int split = blockIdx.x % n_splits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int nb_tensor = n_kvh * NB;
    const long long page_bytes = (long long)2 * page_tokens * nb_tensor * 34;
    const long long vec_bytes = (long long)nb_tensor * 34;
    const long long k_off = (long long)kvh * NB;
    const long long v_off = k_off + (long long)page_tokens * nb_tensor;

    const int qh = kvh * ratio + warp;
    const bool active = warp < ratio;
    float qreg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qreg[i] = active ? q[(long long)qh * DH + i * 32 + lane] : 0.0f;
    }
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;

    auto stage = [&](int t, int buf) -> bool {
        if (t >= n_ids) {
            return false;
        }
        const int pos = __ldg(ids + t);
        if (pos < 0 || pos >= n_kv) {
            return false;
        }
        const q4_kv_q8_block* cell;
        if (PAGE1) {
            cell = kv + (long long)pos * (2 * nb_tensor);
        } else {
            const int page = __ldg(block_table + pos / page_tokens);
            const int slot = pos - (pos / page_tokens) * page_tokens;
            cell = kv + ((long long)page * page_bytes + (long long)slot * vec_bytes) / 34;
        }
        if (warp < NB) {
            const q4_kv_q8_block* kb = cell + k_off + warp;
            const q4_kv_q8_block* vb = cell + v_off + warp;
            sk[buf][32 * warp + lane] = __half2float(__ldg((const __half*)kb)) *
                                        (float)__ldg((const signed char*)kb + 2 + lane);
            sv[buf][32 * warp + lane] = __half2float(__ldg((const __half*)vb)) *
                                        (float)__ldg((const signed char*)vb + 2 + lane);
        }
        return true;
    };

    for (int j = 0;; j += TILE) {
        bool live[TILE];
        int nst = 0;
#pragma unroll
        for (int u = 0; u < TILE; ++u) {
            live[u] = stage(split + (j + u) * n_splits, u);
            nst += live[u] ? 1 : 0;
        }
        __syncthreads();
        if (nst == 0) {
            break;
        }
#pragma unroll
        for (int u = 0; u < TILE; ++u) {
            if (!live[u] || !active) {
                continue;
            }
            float logit = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                logit = fmaf(qreg[i], sk[u][i * 32 + lane], logit);
            }
            logit = q4_warp_sum(logit) * scale;
            if (!isfinite(logit)) {
                logit = -INFINITY;
            }
            if (logit != -INFINITY) {
                const float m_new = fmaxf(m, logit);
                const float corr = expf(m - m_new);
                const float w = expf(logit - m_new);
                m = m_new;
                l = l * corr + w;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] = fmaf(acc[i], corr, w * sv[u][i * 32 + lane]);
                }
            }
        }
        __syncthreads();
    }

    if (!active) {
        return;
    }
    float* p = partial + (long long)(qh * n_splits + split) * (DH + 2);
    if (lane == 0) {
        p[0] = m;
        p[1] = l;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[2 + i * 32 + lane] = acc[i];
    }
}

// Combine the split partials: softmax normalisation across slices, then the
// output gate. One block per q head, so every head's normalisation is one
// split-order sum and identical between the fp16 and Q8_0 paths.
__global__ void q4_attn_combine_kernel(const float* __restrict__ partial,
                                       const float* __restrict__ gate, float* __restrict__ out,
                                       int n_qh, int n_splits, int dh,
                                       const int* counts = nullptr, int pos0 = 0, bool nvfp4 = false) {
    if (counts) {
        const int r = blockIdx.y;
        const int count = counts[r] < 0
            ? (nvfp4 ? -counts[r] : pos0 + r + 1)
            : (nvfp4 ? max(0, min(counts[r], q4_nvfp4::id_stride)) : counts[r]);
        partial += (long long)r * n_qh * n_splits * (dh + 2);
        n_splits = min(n_splits, (count + 31) / 32);
        gate += (long long)r * n_qh * dh;
        out += (long long)r * n_qh * dh;
    }
    const int qh = blockIdx.x;
    const float* base = partial + (long long)qh * n_splits * (dh + 2);

    if (n_splits <= 32) {
        // Compute split softmax weights once in warp 0 (1 expf per split instead
        // of 2 * dh expf per split) and broadcast via shared memory.
        __shared__ float c_s[32];
        __shared__ float inv_l_s;
        if (threadIdx.x < 32) {
            const int s = (int)threadIdx.x;
            const bool valid = s < n_splits;
            const float* p = valid ? base + (long long)s * (dh + 2) : nullptr;
            const float ms = valid ? p[0] : -INFINITY;
            const float ls = valid ? p[1] : 0.0f;
            const float m_all = q4_warp_max(ms);
            const float c = (valid && ms != -INFINITY) ? expf(ms - m_all) : 0.0f;
            c_s[s] = c;
            const float l_all = q4_warp_sum(ls * c);
            if (s == 0) {
                inv_l_s = l_all > 0.0f ? (1.0f / l_all) : 0.0f;
            }
        }
        __syncthreads();
        const float inv_l = inv_l_s;
        for (int d = threadIdx.x; d < dh; d += blockDim.x) {
            float tot = 0.0f;
            for (int s = 0; s < n_splits; ++s) {
                tot = fmaf(base[(long long)s * (dh + 2) + 2 + d], c_s[s], tot);
            }
            // `gate` arrives already sigmoided by `qk_prep`.
            out[(long long)qh * dh + d] = (tot * inv_l) * gate[(long long)qh * dh + d];
        }
        return;
    }

    float m_all = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        m_all = fmaxf(m_all, base[(long long)s * (dh + 2) + 0]);
    }
    float l_all = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float* p = base + (long long)s * (dh + 2);
        l_all += p[1] * (p[0] == -INFINITY ? 0.0f : expf(p[0] - m_all));
    }

    for (int d = threadIdx.x; d < dh; d += blockDim.x) {
        float tot = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const float* p = base + (long long)s * (dh + 2);
            const float c = (p[0] == -INFINITY) ? 0.0f : expf(p[0] - m_all);
            tot += p[2 + d] * c;
        }
        const float res = l_all > 0.0f ? tot / l_all : 0.0f;
        // `gate` arrives already sigmoided by `qk_prep`; sigmoiding again was
        // the double-gate that flattened every full-attention layer.
        out[(long long)qh * dh + d] = res * gate[(long long)qh * dh + d];
    }
}

// ---------------------------------------------------------------------------
// Exact f32-softmax prefill attention over the flat f32 KV planes: one block per
// (row, kv head), warp `w` owning q head `kh*ratio + w` with the paged kernel's
// register layout. No packed score frame, no host round trip.
//
// Dense mode (`ids == nullptr`) walks the causal cells `0 .. pos0+row`; selected
// mode (QSA) walks the per-row list, which the caller builds causal-safe. Ascending
// cell order per output element, f32 running denominator.
// ---------------------------------------------------------------------------
template <int DH, int TILE>
__global__ void q4_attn_online_rows_kernel(const float* __restrict__ q,
                                           const float* __restrict__ kc,
                                           const float* __restrict__ vc,
                                           const float* __restrict__ gate,
                                           float* __restrict__ out, const int* __restrict__ ids,
                                           int ids_stride, const int* __restrict__ n_ids_per_row,
                                           int pos0, int n_kv, int n_qh, int ratio, float scale,
                                           long long q_pitch, long long kv_pitch,
                                           long long g_pitch, long long o_pitch) {
    __shared__ float sk[TILE][DH];
    __shared__ float sv[TILE][DH];
    const int row = blockIdx.x;
    const int kh = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    constexpr int ELEMS = DH / 32;
    const int h = kh * ratio + warp;
    const bool active = warp < ratio;
    const bool dense = (ids == nullptr);
    const int T = dense ? (pos0 + row + 1) : n_ids_per_row[row];

    float qreg[ELEMS];
#pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        qreg[i] = active ? q[(long long)row * q_pitch + (long long)h * DH + i * 32 + lane] : 0.0f;
    }
    float acc[ELEMS];
#pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        acc[i] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;

    auto stage = [&](int j, int buf) -> bool {
        if (j >= T) {
            return false;
        }
        int t;
        if (dense) {
            t = j;
        } else {
            t = __ldg(ids + (long long)row * ids_stride + j);
            if (t < 0 || t >= n_kv) {
                return false;
            }
        }
        if (warp < DH / 32) {
            // One float4 per lane: 8 lanes cover the warp's 32-float slice.
            const float4* kb = reinterpret_cast<const float4*>(kc + (long long)t * kv_pitch +
                                                               (long long)kh * DH);
            const float4* vb = reinterpret_cast<const float4*>(vc + (long long)t * kv_pitch +
                                                               (long long)kh * DH);
            float4* sk4 = reinterpret_cast<float4*>(sk[buf]);
            float4* sv4 = reinterpret_cast<float4*>(sv[buf]);
            const int q4 = warp * 8 + (lane >> 2);
            sk4[q4] = __ldg(kb + q4);
            sv4[q4] = __ldg(vb + q4);
        }
        return true;
    };

    for (int j0 = 0; j0 < T; j0 += TILE) {
        bool live[TILE];
        int nst = 0;
#pragma unroll
        for (int u = 0; u < TILE; ++u) {
            live[u] = stage(j0 + u, u);
            nst += live[u] ? 1 : 0;
        }
        __syncthreads();
        if (nst == 0) {
            break;
        }
#pragma unroll
        for (int u = 0; u < TILE; ++u) {
            if (!live[u] || !active) {
                continue;
            }
            float logit = 0.0f;
#pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                logit = __fadd_rn(logit, __fmul_rn(qreg[i], sk[u][i * 32 + lane]));
            }
            // Broadcast warp sum: every lane needs the same logit, or each lane
            // runs its own softmax state.
            logit = q4_warp_sum(logit);
            logit *= scale;
            if (!isfinite(logit)) {
                logit = -INFINITY;
            }
            if (logit != -INFINITY) {
                if (logit <= m) {
                    const float w = __shfl_sync(0xffffffffu, lane == 0 ? expf(logit - m) : 0.0f, 0);
                    l += w;
#pragma unroll
                    for (int i = 0; i < ELEMS; ++i) {
                        acc[i] = fmaf(w, sv[u][i * 32 + lane], acc[i]);
                    }
                } else {
                    const float corr = __shfl_sync(0xffffffffu, lane == 0 ? expf(m - logit) : 0.0f, 0);
                    m = logit;
                    l = l * corr + 1.0f;
#pragma unroll
                    for (int i = 0; i < ELEMS; ++i) {
                        acc[i] = fmaf(acc[i], corr, sv[u][i * 32 + lane]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active) {
        return;
    }
#pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        const int idx = i * 32 + lane;
        // `gate` already holds sigmoid(gate): qk_prep wrote it.
        const float g = gate[(long long)row * g_pitch + (long long)h * DH + idx];
        out[(long long)row * o_pitch + (long long)h * DH + idx] =
            (l > 0.0f ? acc[i] / l : 0.0f) * g;
    }
}

template <int DH, int TILE>
__global__ void q4_attn_online_fp16_rows_kernel(
    const __half* __restrict__ kv, const int* __restrict__ ids,
    const int* __restrict__ counts, const float* __restrict__ q,
    const float* __restrict__ gate, float* __restrict__ out,
    int pos0, int n_qh, int n_kvh, float scale) {
    static_assert(DH == 256 && TILE == 4, "FP16 staging geometry");
    const int ratio = n_qh / n_kvh;
    __shared__ float sk[TILE][DH];
    __shared__ float sv[TILE][DH];
    const int row = blockIdx.x;
    const int kh = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    constexpr int ELEMS = DH / 32;
    const int h = kh * ratio + warp;
    const bool active = warp < ratio;
    const int count = counts[row];
    const int end = pos0 + row + 1;
    const bool dense = count < 0;
    const int T = dense ? end : min(count, 2056);
    const long long q_pitch = (long long)n_qh * DH;

    float qreg[ELEMS];
#pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        qreg[i] = active ? q[(long long)row * q_pitch + (long long)h * DH + i * 32 + lane] : 0.0f;
    }
    float acc[ELEMS];
#pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        acc[i] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;

    auto stage = [&](int j, int buf) -> bool {
        if (j >= T) {
            return false;
        }
        int t;
        if (dense) {
            t = j;
        } else {
            t = __ldg(ids + (long long)row * 2056 + j);
            if (t < 0 || t >= end) {
                return false;
            }
        }
        // Two warps per tile cell, one 16-byte load per lane in each warp.
        if ((warp >> 1) == buf) {
            const __half* cell = kv + ((long long)t * 2 * n_kvh + kh) * DH;
            const bool value = (warp & 1) != 0;
            const __half* src = cell + (value ? n_kvh * DH : 0);
            float* dst = value ? sv[buf] : sk[buf];
            const uint4 packed = __ldg(reinterpret_cast<const uint4*>(src) + lane);
            const unsigned words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                __half2_raw pair;
                pair.x = static_cast<unsigned short>(words[i]);
                pair.y = static_cast<unsigned short>(words[i] >> 16);
                const float2 converted = __half22float2(__half2(pair));
                dst[lane * 8 + i * 2] = converted.x;
                dst[lane * 8 + i * 2 + 1] = converted.y;
            }
        }
        return true;
    };

    for (int j0 = 0; j0 < T; j0 += TILE) {
        bool live[TILE];
        int nst = 0;
#pragma unroll
        for (int u = 0; u < TILE; ++u) {
            live[u] = stage(j0 + u, u);
            nst += live[u] ? 1 : 0;
        }
        __syncthreads();
        if (nst == 0) {
            break;
        }
#pragma unroll
        for (int u = 0; u < TILE; ++u) {
            if (!live[u] || !active) {
                continue;
            }
            float logit = 0.0f;
#pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                logit = __fadd_rn(logit, __fmul_rn(qreg[i], sk[u][i * 32 + lane]));
            }
            // Broadcast warp sum: every lane needs the same logit, or each lane
            // runs its own softmax state.
            logit = q4_warp_sum(logit);
            logit *= scale;
            if (!isfinite(logit)) {
                logit = -INFINITY;
            }
            if (logit != -INFINITY) {
                if (logit <= m) {
                    const float w = __shfl_sync(0xffffffffu, lane == 0 ? expf(logit - m) : 0.0f, 0);
                    l += w;
#pragma unroll
                    for (int i = 0; i < ELEMS; ++i) {
                        acc[i] = fmaf(w, sv[u][i * 32 + lane], acc[i]);
                    }
                } else {
                    const float corr = __shfl_sync(0xffffffffu, lane == 0 ? expf(m - logit) : 0.0f, 0);
                    m = logit;
                    l = l * corr + 1.0f;
#pragma unroll
                    for (int i = 0; i < ELEMS; ++i) {
                        acc[i] = fmaf(acc[i], corr, sv[u][i * 32 + lane]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active) {
        return;
    }
#pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        const int idx = i * 32 + lane;
        // `gate` already holds sigmoid(gate): qk_prep wrote it.
        const float g = gate[(long long)row * q_pitch + (long long)h * DH + idx];
        out[(long long)row * q_pitch + (long long)h * DH + idx] =
            (l > 0.0f ? acc[i] / l : 0.0f) * g;
    }
}

template <int DH, int TILE, bool NVFP4 = false>
__global__ void __launch_bounds__(256, 5) q4_attn_online_fp16_pp_kernel(
    const __half* __restrict__ kv, const int* __restrict__ ids,
    const int* __restrict__ counts, const float* __restrict__ q,
    const float* __restrict__ gate, float* __restrict__ out,
    int pos0, int n_qh, int n_kvh, float scale, bool sparse_only) {
    static_assert(DH == 256 && TILE == 4, "FP16 staging geometry");
    const int ratio = n_qh / n_kvh;
    const int row = blockIdx.x;
    const int kh = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    constexpr int ELEMS = DH / 32;
    const int h = kh * ratio + warp;
    const bool active = warp < ratio;
    const int count = counts[row];
    if (sparse_only && count < 0) {
        return;  // q4_attn_dense_tile_kernel owns this row
    }
    const long long q_pitch = (long long)n_qh * DH;

    float qreg[ELEMS];
#pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        qreg[i] = active ? q[(long long)row * q_pitch + (long long)h * DH + i * 32 + lane] : 0.0f;
    }
    float acc[ELEMS];
#pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        acc[i] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;

    if constexpr (NVFP4) {
        static_assert(TILE == 4);
        constexpr int PAD = 34;
        __shared__ __align__(16) float sk[2][TILE][8 * PAD];
        __shared__ __align__(16) float sv[2][TILE][8 * PAD];
        __shared__ __align__(16) int valid[2][TILE];

        const int end = pos0;
        const bool dense = count < 0;
        const int T = dense ? min(-count, end) : max(0, min(count, 2056));
        const int buf = warp >> 1;
        const bool is_value = (warp & 1) != 0;
        const int base_slot = (lane >> 2) * PAD + (lane & 3) * 8;
        const unsigned char* kv_u8 = reinterpret_cast<const unsigned char*>(kv);
        const int codes_off = (is_value ? 256 : 0) + kh * 128 + lane * 4;
        const int scale_off = (is_value ? 544 : 512) + kh * 16 + lane / 2;
        const int* ids_row = ids + (long long)row * 2056;

        const auto fetch_id = [&](int start) -> int {
            const int j = start + buf;
            return j >= T ? -1 : (dense ? j : __ldg(ids_row + j));
        };
        const auto load_cell = [&](int t, unsigned& packed, unsigned& scale_byte) {
            const unsigned char* cell = kv_u8 + static_cast<unsigned>(t) * q4_nvfp4::cell_bytes;
            packed = __ldg(reinterpret_cast<const unsigned*>(cell + codes_off));
            scale_byte = __ldg(cell + scale_off);
        };
        const auto publish_valid = [&](int bank, bool live) {
            if ((warp & 1) == 0 && lane == 0) {
                valid[bank][buf] = live;
            }
        };
        const auto store_cell = [&](int bank, unsigned packed, unsigned scale_byte) {
            const float sc = q4_nvfp4::scales[min(scale_byte, 127u)];
            float* dst = is_value ? sv[bank][buf] : sk[bank][buf];
            float2* dst2 = reinterpret_cast<float2*>(dst + base_slot);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0 = q4_nvfp4::decode((packed >> (8 * j)) & 15u, sc);
                const float v1 = q4_nvfp4::decode((packed >> (8 * j + 4)) & 15u, sc);
                dst2[j] = make_float2(v0, v1);
            }
        };

        int pending_id = -1;
        if (T > 0) {
            pending_id = fetch_id(TILE);
            const int t0 = fetch_id(0);
            const bool live0 = t0 >= 0 && t0 < end;
            unsigned packed0 = 0;
            unsigned sc0 = 0;
            if (live0) load_cell(t0, packed0, sc0);
            publish_valid(0, live0);
            if (live0) store_cell(0, packed0, sc0);
            __syncthreads();
        }

        for (int j0 = 0; j0 < T; j0 += TILE) {
            const int bank = (j0 / TILE) & 1;
            const bool has_next = (j0 + TILE < T);
            int next_live = 0;
            unsigned next_packed = 0;
            unsigned next_sc = 0;
            int next2_id = -1;
            if (has_next) {
                const int t = pending_id;
                next_live = t >= 0 && t < end;
                if (next_live) load_cell(t, next_packed, next_sc);
                next2_id = fetch_id(j0 + 2 * TILE);
            }
            // All four cells are evaluated unconditionally; invalid cells are
            // masked to -inf below, matching the per-cell skip exactly.
            const int4 vv = *reinterpret_cast<const int4*>(&valid[bank][0]);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                const int idx = i * PAD + lane;
                a0 = fmaf(qreg[i], sk[bank][0][idx], a0);
                a1 = fmaf(qreg[i], sk[bank][1][idx], a1);
                a2 = fmaf(qreg[i], sk[bank][2][idx], a2);
                a3 = fmaf(qreg[i], sk[bank][3][idx], a3);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float t0 = __shfl_xor_sync(0xffffffffu, a0, off);
                const float t1 = __shfl_xor_sync(0xffffffffu, a1, off);
                const float t2 = __shfl_xor_sync(0xffffffffu, a2, off);
                const float t3 = __shfl_xor_sync(0xffffffffu, a3, off);
                a0 += t0;
                a1 += t1;
                a2 += t2;
                a3 += t3;
            }
            float l0 = a0 * scale;
            float l1 = a1 * scale;
            float l2 = a2 * scale;
            float l3 = a3 * scale;
            if (!isfinite(l0)) l0 = -INFINITY;
            if (!isfinite(l1)) l1 = -INFINITY;
            if (!isfinite(l2)) l2 = -INFINITY;
            if (!isfinite(l3)) l3 = -INFINITY;
            if (!vv.x) l0 = -INFINITY;
            if (!vv.y) l1 = -INFINITY;
            if (!vv.z) l2 = -INFINITY;
            if (!vv.w) l3 = -INFINITY;
            const float tile_m = fmaxf(fmaxf(fmaxf(fmaxf(m, l0), l1), l2), l3);
            if (tile_m != -INFINITY) {
                if (tile_m != m) {
                    float corr = expf(m - tile_m);
                    asm volatile("" : "+f"(corr));
                    l *= corr;
#pragma unroll
                    for (int i = 0; i < ELEMS; ++i) acc[i] *= corr;
                    m = tile_m;
                }
                const auto accumulate = [&](int u, float logit) {
                    if (logit == -INFINITY) return;
                    float w = expf(logit - m);
                    asm volatile("" : "+f"(w));
                    l += w;
#pragma unroll
                    for (int i = 0; i < ELEMS; ++i) {
                        acc[i] = fmaf(w, sv[bank][u][i * PAD + lane], acc[i]);
                    }
                };
                if (l0 != -INFINITY && l1 != -INFINITY && l2 != -INFINITY && l3 != -INFINITY) {
                    const auto accum_all = [&](int u, float logit) {
                        float w = expf(logit - m);
                        asm volatile("" : "+f"(w));
                        l += w;
#pragma unroll
                        for (int i = 0; i < ELEMS; ++i) {
                            acc[i] = fmaf(w, sv[bank][u][i * PAD + lane], acc[i]);
                        }
                    };
                    accum_all(0, l0);
                    accum_all(1, l1);
                    accum_all(2, l2);
                    accum_all(3, l3);
                } else {
                    accumulate(0, l0);
                    accumulate(1, l1);
                    accumulate(2, l2);
                    accumulate(3, l3);
                }
            }
            if (has_next) {
                publish_valid(bank ^ 1, next_live != 0);
                if (next_live) store_cell(bank ^ 1, next_packed, next_sc);
                __syncthreads();
            }
            pending_id = next2_id;
        }
    } else {
        __shared__ float sk[2][TILE][DH];
        __shared__ float sv[2][TILE][DH];
        __shared__ int valid[2][TILE];
        const int end = pos0 + row + 1;
        const bool dense = count < 0;
        const int T = dense ? end : max(0, min(count, 2056));
        const auto stage = [&](int start, int bank) {
            const int buf = warp >> 1;
            const int j = start + buf;
            const int t = j >= T ? -1 : dense ? j : __ldg(ids + (long long)row * 2056 + j);
            const bool live = t >= 0 && t < end;
            if ((warp & 1) == 0 && lane == 0) {
                valid[bank][buf] = live;
            }
            if (live) {
                const __half* cell = kv + ((long long)t * 2 * n_kvh + kh) * DH;
                const bool value = (warp & 1) != 0;
                const __half* src = cell + (value ? n_kvh * DH : 0);
                float* dst = value ? sv[bank][buf] : sk[bank][buf];
                const uint4 packed = __ldg(reinterpret_cast<const uint4*>(src) + lane);
                const unsigned words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    __half2_raw pair;
                    pair.x = static_cast<unsigned short>(words[i]);
                    pair.y = static_cast<unsigned short>(words[i] >> 16);
                    const float2 converted = __half22float2(__half2(pair));
                    dst[lane * 8 + i * 2] = converted.x;
                    dst[lane * 8 + i * 2 + 1] = converted.y;
                }
            }
        };

        if (T > 0) {
            stage(0, 0);
            __syncthreads();
        }
        for (int j0 = 0; j0 < T; j0 += TILE) {
            const int bank = (j0 / TILE) & 1;
            if (!(valid[bank][0] | valid[bank][1] | valid[bank][2] | valid[bank][3])) {
                break;
            }
            if (j0 + TILE < T) {
                stage(j0 + TILE, bank ^ 1);
            }
            for (int u = 0; u < TILE; ++u) {
                if (!valid[bank][u] || !active) {
                    continue;
                }
                float logit = 0.0f;
#pragma unroll
                for (int i = 0; i < ELEMS; ++i) {
                    logit = __fadd_rn(logit, __fmul_rn(qreg[i], sk[bank][u][i * 32 + lane]));
                }
                logit = q4_warp_sum(logit);
                logit *= scale;
                if (!isfinite(logit)) {
                    logit = -INFINITY;
                }
                if (logit != -INFINITY) {
                    if (logit <= m) {
                        const float w = __shfl_sync(0xffffffffu, lane == 0 ? expf(logit - m) : 0.0f, 0);
                        l += w;
#pragma unroll
                        for (int i = 0; i < ELEMS; ++i) {
                            acc[i] = fmaf(w, sv[bank][u][i * 32 + lane], acc[i]);
                        }
                    } else {
                        const float corr = __shfl_sync(0xffffffffu, lane == 0 ? expf(m - logit) : 0.0f, 0);
                        m = logit;
                        l = l * corr + 1.0f;
#pragma unroll
                        for (int i = 0; i < ELEMS; ++i) {
                            acc[i] = fmaf(acc[i], corr, sv[bank][u][i * 32 + lane]);
                        }
                    }
                }
            }
            if (j0 + TILE < T) {
                // Publish the next bank and retire all reads of the current bank.
                __syncthreads();
            }
        }
    }

    if (!active) {
        return;
    }
#pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        const int idx = i * 32 + lane;
        // `gate` already holds sigmoid(gate): qk_prep wrote it.
        const float g = gate[(long long)row * q_pitch + (long long)h * DH + idx];
        out[(long long)row * q_pitch + (long long)h * DH + idx] =
            (l > 0.0f ? acc[i] / l : 0.0f) * g;
    }
}

// One step of a transposing warp reduction: 2N partial sums per lane become N,
// and lane bit OFF selects which half the lane keeps.
template <int N, int OFF>
__device__ __forceinline__ void q4_fold_half(float (&s)[16], int lane) {
    const bool upper = (lane & OFF) != 0;
#pragma unroll
    for (int k = 0; k < N; ++k) {
        const float a = s[k];
        const float b = s[k + N];
        const float keep = upper ? b : a;
        const float send = upper ? a : b;
        s[k] = keep + __shfl_xor_sync(0xffffffffu, send, OFF);
    }
}

// ---------------------------------------------------------------------------
// Dense prefill rows, eight per block, at 8 q heads per kv head. Every dense row
// attends to a prefix of the same cells, so a cell is read and decoded once for
// 64 query vectors. Rows with `counts[row] >= 0` are left untouched here; the
// caller launches the per-row kernel with `sparse_only` for those, so the split
// is decided on the device and the pair can be captured in a CUDA graph.
//
// Warp `w` owns q head `w & 7` for the four rows of half `w >> 3`. A lane keeps
// eight channels of q and of the accumulator per row, so each shared load feeds
// four FMAs. The tile's 8 cells x 4 rows give 32 logits, which the transposing
// reduction leaves one per lane; the exponentials are evaluated once each and
// the weights broadcast by shuffle.
//
// The arithmetic is f32 on exactly decoded cells. An int8 q misses the 60 dB
// parity gate, and an int16 q split over two dp4a costs as much as the FMAs once
// NVFP4's scale per 16 channels is applied.
// ---------------------------------------------------------------------------
constexpr int Q4_DENSE_ROWS = 8;

template <bool NVFP4>
__global__ void __launch_bounds__(512, 1) q4_attn_dense_tile_kernel(
    const void* __restrict__ kv, const int* __restrict__ counts,
    const float* __restrict__ q, const float* __restrict__ gate,
    float* __restrict__ out, int pos0, int rows, int n_kvh, float scale) {
    constexpr int DH = 256;
    constexpr int RATIO = 8;
    constexpr int CELLS = 8;
    constexpr int R = 4;
    constexpr int ELEMS = DH / 32;
    // 33 keeps the staging stores and the compute loads both conflict-free.
    constexpr int STR = 33;
    __shared__ float sk[2][CELLS][ELEMS * STR];
    __shared__ float sv[2][CELLS][ELEMS * STR];

    const int kh = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile_row = blockIdx.x * Q4_DENSE_ROWS;
    const int row0 = tile_row + (warp >> 3) * R;
    const int lane_r = (lane >> 1) & 3;                   // the logit this lane ends up with
    const int lane_c = (lane >> 3) + ((lane & 1) << 2);

    int n_cells = 0;   // longest prefix in the block
    int lane_cells = 0;  // prefix of row `row0 + lane_r`
    unsigned dense = 0;  // block rows owned by this kernel
#pragma unroll
    for (int i = 0; i < Q4_DENSE_ROWS; ++i) {
        const int row = tile_row + i;
        const int count = row < rows ? counts[row] : 0;
        if (count < 0) {
            const int t = NVFP4 ? min(-count, pos0) : pos0 + row + 1;
            dense |= 1u << i;
            n_cells = max(n_cells, t);
            if (row == row0 + lane_r) {
                lane_cells = t;
            }
        }
    }
    if (dense == 0) {
        return;
    }
    dense >>= (warp >> 3) * R;

    const long long q_pitch = (long long)n_kvh * RATIO * DH;
    const long long plane0 = (long long)row0 * q_pitch +
                             (long long)(kh * RATIO + (warp & 7)) * DH + lane;
    float qreg[R][ELEMS];
    float acc[R][ELEMS];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const bool mine = ((dense >> r) & 1u) != 0;
#pragma unroll
        for (int i = 0; i < ELEMS; ++i) {
            qreg[r][i] = mine ? q[plane0 + r * q_pitch + i * 32] : 0.0f;
            acc[r][i] = 0.0f;
        }
    }
    float m = -INFINITY;  // running max and denominator of row `row0 + lane_r`
    float l = 0.0f;

    // Sixteen warps stage eight cells: one plane (K or V) of one cell each, eight
    // channels per lane.
    const int stage_c = warp >> 1;
    const bool is_v = (warp & 1) != 0;
    const auto fetch = [&](int j) -> uint4 {
        uint4 raw;
        if constexpr (NVFP4) {
            const unsigned char* cell = static_cast<const unsigned char*>(kv) +
                                        (long long)j * q4_nvfp4::cell_bytes;
            raw.x = __ldg(reinterpret_cast<const unsigned*>(
                              cell + (is_v ? 256 : 0) + kh * 128) + lane);
            raw.y = __ldg(cell + (is_v ? 544 : 512) + kh * 16 + (lane >> 1));
            raw.z = 0;
            raw.w = 0;
        } else {
            const __half* src = static_cast<const __half*>(kv) +
                                ((long long)j * 2 * n_kvh + kh + (is_v ? n_kvh : 0)) * DH;
            raw = __ldg(reinterpret_cast<const uint4*>(src) + lane);
        }
        return raw;
    };
    const auto store = [&](int bank, const uint4& raw) {
        float* dst = (is_v ? sv[bank][stage_c] : sk[bank][stage_c]) +
                     (lane >> 2) * STR + (lane & 3) * 8;
        if constexpr (NVFP4) {
            const float sc = q4_nvfp4::scale(raw.y);
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                dst[b] = q4_nvfp4::decode((raw.x >> (4 * b)) & 15u, sc);
            }
        } else {
            const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                __half2_raw pair;
                pair.x = static_cast<unsigned short>(words[b]);
                pair.y = static_cast<unsigned short>(words[b] >> 16);
                const float2 converted = __half22float2(__half2(pair));
                dst[2 * b] = converted.x;
                dst[2 * b + 1] = converted.y;
            }
        }
    };

    if (stage_c < n_cells) {
        store(0, fetch(stage_c));
    }
    __syncthreads();

    for (int j0 = 0; j0 < n_cells; j0 += CELLS) {
        const int bank = (j0 / CELLS) & 1;
        const int next_j = j0 + CELLS + stage_c;
        const bool has_next = next_j < n_cells;
        uint4 next = make_uint4(0, 0, 0, 0);
        if (has_next) {
            next = fetch(next_j);
        }

        // Q x K^T, four cells at a time to bound the live partial sums. Cells past
        // `n_cells` hold stale data; their logits are masked below.
        float part[2];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float s[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                s[i] = 0.0f;
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#pragma unroll
                for (int i = 0; i < ELEMS; ++i) {
                    const float key = sk[bank][half * 4 + c][i * STR + lane];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        s[c * R + r] = fmaf(qreg[r][i], key, s[c * R + r]);
                    }
                }
            }
            q4_fold_half<8, 16>(s, lane);
            q4_fold_half<4, 8>(s, lane);
            q4_fold_half<2, 4>(s, lane);
            q4_fold_half<1, 2>(s, lane);
            part[half] = s[0];  // cell `half * 4 + (lane >> 3)`, row `lane_r`
        }
        const float p0 = part[0];
        const float p1 = part[1];
        const float keep = (lane & 1) ? p1 : p0;
        const float send = (lane & 1) ? p0 : p1;
        const float logit = (keep + __shfl_xor_sync(0xffffffffu, send, 1)) * scale;
        const bool live = isfinite(logit) && j0 + lane_c < lane_cells;

        // The eight lanes of one row differ in lane bits 0, 3 and 4.
        float top = live ? logit : -INFINITY;
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 8));
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 16));
        const float m_new = fmaxf(m, top);
        const float corr = m_new == m ? 1.0f : expf(m - m_new);
        // A masked cell is -1, not 0: 0 * v would let a nonfinite v from a later
        // position into this row.
        const float w = live ? expf(logit - m_new) : -1.0f;
        float sum = live ? w : 0.0f;
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 16);
        l = l * corr + sum;
        m = m_new;

        // P x V.
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float cr = __shfl_sync(0xffffffffu, corr, 2 * r);
            if (cr != 1.0f) {
#pragma unroll
                for (int i = 0; i < ELEMS; ++i) {
                    acc[r][i] *= cr;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < CELLS; ++c) {
            float val[ELEMS];
#pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                val[i] = sv[bank][c][i * STR + lane];
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                // Inverse of (lane_c, lane_r).
                const float wr = __shfl_sync(0xffffffffu, w, (c & 3) * 8 + r * 2 + (c >> 2));
                if (wr >= 0.0f) {
#pragma unroll
                    for (int i = 0; i < ELEMS; ++i) {
                        acc[r][i] = fmaf(wr, val[i], acc[r][i]);
                    }
                }
            }
        }

        // The other bank was last read before the previous barrier.
        if (has_next) {
            store(bank ^ 1, next);
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float lr = __shfl_sync(0xffffffffu, l, 2 * r);
        if ((dense >> r) & 1u) {
#pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                // `gate` already holds sigmoid(gate): qk_prep wrote it.
                const long long at = plane0 + r * q_pitch + i * 32;
                out[at] = (lr > 0.0f ? acc[r][i] / lr : 0.0f) * gate[at];
            }
        }
    }
}

// Online attention over `rows` prefill rows. The host cannot see which rows are
// dense, so both kernels are launched and each row is written by exactly one.
template <bool NVFP4>
static void q4_attn_online_launch(const void* kv, const int* ids, const int* counts,
                                  const float* q, const float* gate, float* out, int pos0,
                                  int rows, int heads, int kv_heads, float scale,
                                  cudaStream_t stream) {
    const bool tiled = rows >= 16 && heads == 8 * kv_heads;
    if (tiled) {
        const dim3 grid((rows + Q4_DENSE_ROWS - 1) / Q4_DENSE_ROWS, kv_heads);
        q4_attn_dense_tile_kernel<NVFP4><<<grid, 512, 0, stream>>>(
            kv, counts, q, gate, out, pos0, rows, kv_heads, scale);
    }
    q4_attn_online_fp16_pp_kernel<256, 4, NVFP4><<<dim3(rows, kv_heads), 256, 0, stream>>>(
        static_cast<const __half*>(kv), ids, counts, q, gate, out, pos0, heads, kv_heads,
        scale, tiled);
}

static int q4_blocks(int n, int threads) { return (n + threads - 1) / threads; }

// Splits and scratch/geometry checks shared by both decode paths.
static bool q4_attn_ok(int n_qh, int n_kvh, int dh, int n_ids, float* scratch,
                       long long scratch_bytes, int& ratio, int& n_splits) {
    if (n_qh <= 0 || n_kvh <= 0 || n_qh % n_kvh != 0 || n_ids < 0 || dh != 256) {
        return false;
    }
    ratio = n_qh / n_kvh;
    if (ratio > 8) {
        return false;  // shared-KV kernel: 8 warps of 256 pooled dims
    }
    // One slice per 32 cells: two blocks per kv head would leave 18 SMs idle on a
    // 4K window, and the cell loop is latency bound on the staged KV load.
    n_splits = n_ids == 0 ? 1 : (n_ids + 31) / 32;
    if (n_splits > 32) {
        n_splits = 32;
    }
    const long long need = (long long)n_qh * n_splits * (dh + 2) * 4;
    return scratch != nullptr && scratch_bytes >= need;
}

extern "C" {

void inkwell_qwen4_attn_qk_prep_rows(const float*, const float*, const float*, const float*,
    float*, float*, float*, const double*, long long, int, int, int, int, int, float,
    long long, long long, long long, long long, long long, int, void*);

void inkwell_qwen4_attn_qk_prep(const float* qfull, const float* qn, const float* kraw,
                                const float* kn, float* q, float* k, float* gate_sig,
                                const double* freq, long long pos, int n_qh, int n_kvh, int dh,
                                int n_rot, float eps, int fp32, void* stream) {
    if (qfull == nullptr || qn == nullptr || kraw == nullptr || kn == nullptr || q == nullptr ||
        k == nullptr || gate_sig == nullptr || freq == nullptr || n_qh <= 0 || n_kvh <= 0 ||
        dh <= 0 || n_rot <= 0 || (n_rot & 1) != 0 || n_rot > dh) {
        return;
    }
    const dim3 grid((unsigned)(n_qh + n_kvh), 1, 1);
    inkwell_qwen4_attn_qk_prep_rows(qfull, qn, kraw, kn, q, k, gate_sig, freq,
        pos, 1, n_qh, n_kvh, dh, n_rot, eps, 2LL * dh, dh, dh, dh, dh, fp32, stream);
}

void inkwell_qwen4_attn_qk_prep_rows(const float* qfull, const float* qn, const float* kraw,
                                     const float* kn, float* q, float* k, float* gate_sig,
                                     const double* freq, long long pos0, int rows, int n_qh,
                                     int n_kvh, int dh, int n_rot, float eps,
                                     long long q_full_pitch, long long k_raw_pitch,
                                     long long q_pitch, long long k_pitch, long long g_pitch,
                                     int fp32, void* stream) {
    if (qfull == nullptr || qn == nullptr || kraw == nullptr || kn == nullptr || q == nullptr ||
        k == nullptr || gate_sig == nullptr || freq == nullptr || n_qh <= 0 || n_kvh <= 0 ||
        dh <= 0 || n_rot <= 0 || (n_rot & 1) != 0 || n_rot > dh || rows <= 0) {
        return;
    }
    const dim3 grid((unsigned)(n_qh + n_kvh), (unsigned)rows, 1);
    if (fp32) {
        q4_attn_qk_prep_rows_kernel<true><<<grid, 256, 0, (cudaStream_t)stream>>>(
            qfull, qn, kraw, kn, q, k, gate_sig, freq, pos0, n_qh, dh, n_rot, eps,
            q_full_pitch, k_raw_pitch, q_pitch, k_pitch, g_pitch);
        return;
    }
    q4_attn_qk_prep_rows_kernel<false><<<grid, 256, 0, (cudaStream_t)stream>>>(
        qfull, qn, kraw, kn, q, k, gate_sig, freq, pos0, n_qh, dh, n_rot, eps, q_full_pitch,
        k_raw_pitch, q_pitch, k_pitch, g_pitch);
}

void inkwell_qwen4_attn_nvfp4_rows(
    const void* slab, const int* ids, const int* counts, const float* q, const float* gate,
    float* out, float* partial, int slots, int rows, int split_cap, void* stream) {
    const auto st = (cudaStream_t)stream;
    q4_attn_fp16_kernel<8, 1, 4, true><<<dim3(rows, 2 * split_cap), 256, 0, st>>>(
        static_cast<const __half*>(slab), nullptr, 1, ids, 0, slots, q, partial,
        2, 8, split_cap, .0625f, counts);
    q4_attn_combine_kernel<<<dim3(16, rows), 256, 0, st>>>(
        partial, gate, out, 16, split_cap, 256, counts, 0, true);
}

void inkwell_qwen4_attn_online_nvfp4_rows(
    const void* slab, const int* ids, const int* counts, const float* q,
    const float* gate, float* out, int slots, int rows, void* stream) {
    q4_attn_online_launch<true>(slab, ids, counts, q, gate, out, slots, rows, 16, 2, .0625f,
                                (cudaStream_t)stream);
}

void inkwell_qwen4_attn_online_fp16_rows(
    const void* kv, const int* ids, const int* counts, const float* q,
    const float* gate, float* out, int pos0, int rows, int heads,
    int kv_heads, float scale, int pingpong, void* stream) {
    if (pingpong != 0) {
        q4_attn_online_launch<false>(kv, ids, counts, q, gate, out, pos0, rows, heads,
                                     kv_heads, scale, (cudaStream_t)stream);
        return;
    }
    q4_attn_online_fp16_rows_kernel<256, 4><<<dim3(rows, kv_heads), 256, 0,
        (cudaStream_t)stream>>>(static_cast<const __half*>(kv), ids, counts, q,
        gate, out, pos0, heads, kv_heads, scale);
}

void inkwell_qwen4_attn_fp16_rows(const void* kv, const int* ids, const int* counts,
                                  const float* q, const float* gate, float* out,
                                  float* partial, int pos0, int rows, int heads,
                                  int kv_heads, int split_cap, float scale, void* stream) {
    const cudaStream_t s = (cudaStream_t)stream;
    q4_attn_fp16_kernel<8, 1, 4><<<dim3(kv_heads * split_cap, rows), 256, 0, s>>>(
        (const __half*)kv, nullptr, 1, ids, 0, 0, q, partial, kv_heads,
        heads / kv_heads, split_cap, scale, counts, pos0);
    q4_attn_combine_kernel<<<dim3(heads, rows), 256, 0, s>>>(
        partial, gate, out, heads, split_cap, 256, counts, pos0);
}

void inkwell_qwen4_attn_fp16(const void* kv, const int* block_table, int page_tokens,
                             const int* ids, int n_ids, int n_kv, const float* q,
                             const float* gate, float* out, int n_qh, int n_kvh, int dh,
                             float scale, float* scratch, long long scratch_bytes, void* stream) {
    int ratio = 0;
    int n_splits = 0;
    if (kv == nullptr || block_table == nullptr || page_tokens <= 0 || ids == nullptr ||
        q == nullptr || gate == nullptr || out == nullptr || n_kv <= 0 ||
        !q4_attn_ok(n_qh, n_kvh, dh, n_ids, scratch, scratch_bytes, ratio, n_splits)) {
        return;
    }
    const int grid = n_kvh * n_splits;
    const cudaStream_t s = (cudaStream_t)stream;
    if (page_tokens == 1) {
        q4_attn_fp16_kernel<8, 1, 4><<<grid, 256, 0, s>>>(
            (const __half*)kv, block_table, page_tokens, ids, n_ids, n_kv, q, scratch, n_kvh,
            ratio, n_splits, scale);
    } else {
        q4_attn_fp16_kernel<8, 0, 4><<<grid, 256, 0, s>>>(
            (const __half*)kv, block_table, page_tokens, ids, n_ids, n_kv, q, scratch, n_kvh,
            ratio, n_splits, scale);
    }
    q4_attn_combine_kernel<<<n_qh, 256, 0, s>>>(scratch, gate, out, n_qh, n_splits, dh);
}

void inkwell_qwen4_attn_paged_q8(const void* kv, const int* block_table, int page_tokens,
                                 const int* ids, int n_ids, int n_kv, const float* q,
                                 const float* gate, float* out, int n_qh, int n_kvh, int dh,
                                 float scale, float* scratch, long long scratch_bytes,
                                 void* stream) {
    int ratio = 0;
    int n_splits = 0;
    if (kv == nullptr || block_table == nullptr || page_tokens <= 0 || ids == nullptr ||
        q == nullptr || gate == nullptr || out == nullptr || n_kv <= 0 ||
        !q4_attn_ok(n_qh, n_kvh, dh, n_ids, scratch, scratch_bytes, ratio, n_splits)) {
        return;
    }
    const int grid = n_kvh * n_splits;
    const cudaStream_t s = (cudaStream_t)stream;
    if (page_tokens == 1) {
        q4_attn_paged_q8_kernel<8, 1, 4><<<grid, 256, 0, s>>>(
            (const q4_kv_q8_block*)kv, block_table, page_tokens, ids, n_ids, n_kv, q, scratch,
            n_kvh, ratio, n_splits, scale);
    } else {
        q4_attn_paged_q8_kernel<8, 0, 4><<<grid, 256, 0, s>>>(
            (const q4_kv_q8_block*)kv, block_table, page_tokens, ids, n_ids, n_kv, q, scratch,
            n_kvh, ratio, n_splits, scale);
    }
    q4_attn_combine_kernel<<<n_qh, 256, 0, s>>>(scratch, gate, out, n_qh, n_splits, dh);
}

void inkwell_qwen4_attn_online_rows(const float* q, const float* kc, const float* vc,
                                    const float* gate, float* out, const int* ids, int ids_stride,
                                    const int* n_ids_per_row, int rows, int pos0, int n_kv,
                                    int n_kh, int n_qh, int dh, float scale, long long q_pitch,
                                    long long kv_pitch, long long g_pitch, long long o_pitch,
                                    void* stream) {
    if (q == nullptr || kc == nullptr || vc == nullptr || gate == nullptr || out == nullptr ||
        rows <= 0 || n_kh <= 0 || n_qh <= 0 || n_qh % n_kh != 0 || dh != 256 || pos0 < 0 ||
        n_kv <= 0) {
        return;
    }
    if (ids != nullptr && (ids_stride <= 0 || n_ids_per_row == nullptr)) {
        return;
    }
    const int ratio = n_qh / n_kh;
    const dim3 grid((unsigned)rows, (unsigned)n_kh, 1);
    q4_attn_online_rows_kernel<256, 4><<<grid, 256, 0, (cudaStream_t)stream>>>(
        q, kc, vc, gate, out, ids, ids_stride, n_ids_per_row, pos0, n_kv, n_qh, ratio, scale,
        q_pitch, kv_pitch, g_pitch, o_pitch);
}

}  // extern "C"
