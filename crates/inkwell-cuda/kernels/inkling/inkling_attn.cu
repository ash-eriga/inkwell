// Exact decode attention for Inkling's GQA3 shape (24 query heads over 8 KV
// heads, head_dim 128).
//
// Two paths, both ported from Inkwell HEAD kernels.cu:
//   * ink_attn_gqa3_exact  - one CTA per KV head computes the whole window
//     (kernels.cu:1587 `inkwell_attn_decode_gqa3_exact`). Scores live in
//     dynamic shared memory; the f32 softmax is exact over every position.
//   * ink_attn_splitw + ink_attn_reduce - one block per (chunk, KV head,
//     head-group) with a per-warp online softmax, then a merge
//     (kernels.cu:1758 `inkwell_attn_decode_splitw` / `_reduce`).
//
// `d_nkv` is a device scalar that overrides the host length, which is what
// lets a captured graph run any KV length in a fixed grid: chunks past the
// live length return before touching partials, and the reduce recomputes the
// live chunk count from the same scalar.
//
// Formats: the split path reads FP16 or E4M3 KV rows (template bool), the
// single-block path FP16 only. INT8/E5M2 are not ported.

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "inkling.h"
#include "inkling_common.cuh"

namespace {

constexpr int kVTile = 128;      // KV rows staged per tile in the exact path
constexpr int kMaxQg = 3;        // GQA query heads sharing one KV head
constexpr int kMaxSplit = 512;   // fixed partials table bound
constexpr int kGqaHd = 128;      // head_dim is structural in both paths

// ---------------------------------------------------------------- exact path

__global__ void ink_attn_gqa3_exact(const void* __restrict__ K,
                                    const void* __restrict__ V,
                                    const float* __restrict__ Q,
                                    const float* __restrict__ bias,
                                    const float* __restrict__ mask,
                                    float* __restrict__ out, int n_kv,
                                    const int* __restrict__ d_nkv,
                                    const int* __restrict__ d_row0, int k_s1,
                                    int k_s2, int v_s1, int v_s2, int q_s2,
                                    int b_s2, float scale) {
    if (d_nkv != nullptr) n_kv = d_nkv[0];
    const int row0 = (d_row0 != nullptr) ? d_row0[0] : 0;
    extern __shared__ float smg[];
    float* scores = smg;              // 3 * n_kv
    float* qs = smg + 3 * n_kv;       // 3 * 128
    __shared__ float red[3][32];
    __shared__ uint2 kvbuf[kVTile][32];
    const int hk = blockIdx.x;
    const int h0 = hk * 3;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;

    if ((((uintptr_t)Q) & 15) == 0 && (q_s2 & 3) == 0) {
        for (int i = tid; i < 96; i += 256) {
            const int g = i >> 5;
            const int f = (i & 31) * 4;
            const float4 qv = __ldg((const float4*)(Q + (size_t)(h0 + g) * q_s2 + f));
            qs[g * kGqaHd + f] = qv.x;
            qs[g * kGqaHd + f + 1] = qv.y;
            qs[g * kGqaHd + f + 2] = qv.z;
            qs[g * kGqaHd + f + 3] = qv.w;
        }
    } else {
        for (int i = tid; i < 384; i += 256) {
            qs[i] = Q[(size_t)(h0 + (i >> 7)) * q_s2 + (i & 127)];
        }
    }
    __syncthreads();

    // QK: stage 128 K rows, then one warp-dot per row for the three heads.
    const char* Kh = (const char*)K + (size_t)hk * k_s2 + (size_t)row0 * k_s1;
    const size_t kstep = (size_t)8 * k_s1;
    for (int base = 0; base < n_kv; base += kVTile) {
        const int cnt = min(kVTile, n_kv - base);
        const char* kj = Kh + (size_t)(base + w) * k_s1;
        for (int r = w; r < cnt; r += 8, kj += kstep) {
            kvbuf[r][lane] = __ldcs((const uint2*)(kj + lane * 8));
        }
        __syncthreads();
        for (int r = w; r < cnt; r += 8) {
            const int j = base + r;
            const __half* kh = (const __half*)kvbuf[r];
            float a0 = 0.f, a1 = 0.f, a2 = 0.f;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int d = lane + 32 * t;
                const float kv = __half2float(kh[d]);
                a0 += qs[d] * kv;
                a1 += qs[kGqaHd + d] * kv;
                a2 += qs[2 * kGqaHd + d] * kv;
            }
            for (int o = 16; o > 0; o >>= 1) {
                a0 += __shfl_down_sync(0xffffffffu, a0, o);
                a1 += __shfl_down_sync(0xffffffffu, a1, o);
                a2 += __shfl_down_sync(0xffffffffu, a2, o);
            }
            if (lane == 0) {
                scores[j] = a0;
                scores[n_kv + j] = a1;
                scores[2 * n_kv + j] = a2;
            }
        }
        __syncthreads();
    }

    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f;
    for (int j = tid; j < n_kv; j += 256) {
        const float mk = __ldg(&mask[j]);
        const float s0 = scores[j] * scale + __ldg(&bias[j + h0 * b_s2]) + mk;
        const float s1 = scores[n_kv + j] * scale + __ldg(&bias[j + (h0 + 1) * b_s2]) + mk;
        const float s2 = scores[2 * n_kv + j] * scale + __ldg(&bias[j + (h0 + 2) * b_s2]) + mk;
        scores[j] = s0;
        scores[n_kv + j] = s1;
        scores[2 * n_kv + j] = s2;
        m0 = fmaxf(m0, s0);
        m1 = fmaxf(m1, s1);
        m2 = fmaxf(m2, s2);
    }
    // The zero-logit sink never wins the max but it does add exp(mask - max)
    // to the denominator: that is what keeps a fully masked window finite.
    const float msink = mask[n_kv];
    m0 = fmaxf(m0, msink);
    m1 = fmaxf(m1, msink);
    m2 = fmaxf(m2, msink);
    for (int o = 16; o > 0; o >>= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
        m2 = fmaxf(m2, __shfl_xor_sync(0xffffffffu, m2, o));
    }
    if (lane == 0) {
        red[0][w] = m0;
        red[1][w] = m1;
        red[2][w] = m2;
    }
    __syncthreads();
    if (w == 0) {
        float mm0 = -1e30f, mm1 = -1e30f, mm2 = -1e30f;
        for (int i = lane; i < 8; i += 32) {
            mm0 = fmaxf(mm0, red[0][i]);
            mm1 = fmaxf(mm1, red[1][i]);
            mm2 = fmaxf(mm2, red[2][i]);
        }
        for (int o = 16; o > 0; o >>= 1) {
            mm0 = fmaxf(mm0, __shfl_xor_sync(0xffffffffu, mm0, o));
            mm1 = fmaxf(mm1, __shfl_xor_sync(0xffffffffu, mm1, o));
            mm2 = fmaxf(mm2, __shfl_xor_sync(0xffffffffu, mm2, o));
        }
        if (lane == 0) {
            red[0][0] = mm0;
            red[1][0] = mm1;
            red[2][0] = mm2;
        }
    }
    __syncthreads();
    const float mx0 = red[0][0], mx1 = red[1][0], mx2 = red[2][0];

    float den0 = 0.f, den1 = 0.f, den2 = 0.f;
    for (int j = tid; j < n_kv; j += 256) {
        // expf, not __expf: DESIGN §6 fixes exact f32 softmax semantics and
        // forbids fast-math approximations outside the format rounding.
        const float e0 = expf(scores[j] - mx0);
        const float e1 = expf(scores[n_kv + j] - mx1);
        const float e2 = expf(scores[2 * n_kv + j] - mx2);
        scores[j] = e0;
        scores[n_kv + j] = e1;
        scores[2 * n_kv + j] = e2;
        den0 += e0;
        den1 += e1;
        den2 += e2;
    }
    if (tid == 0) {
        den0 += expf(msink - mx0);
        den1 += expf(msink - mx1);
        den2 += expf(msink - mx2);
    }
    for (int o = 16; o > 0; o >>= 1) {
        den0 += __shfl_xor_sync(0xffffffffu, den0, o);
        den1 += __shfl_xor_sync(0xffffffffu, den1, o);
        den2 += __shfl_xor_sync(0xffffffffu, den2, o);
    }
    if (lane == 0) {
        red[0][w] = den0;
        red[1][w] = den1;
        red[2][w] = den2;
    }
    __syncthreads();
    if (w == 0) {
        float dd0 = 0.f, dd1 = 0.f, dd2 = 0.f;
        for (int i = lane; i < 8; i += 32) {
            dd0 += red[0][i];
            dd1 += red[1][i];
            dd2 += red[2][i];
        }
        for (int o = 16; o > 0; o >>= 1) {
            dd0 += __shfl_xor_sync(0xffffffffu, dd0, o);
            dd1 += __shfl_xor_sync(0xffffffffu, dd1, o);
            dd2 += __shfl_xor_sync(0xffffffffu, dd2, o);
        }
        if (lane == 0) {
            red[0][0] = dd0;
            red[1][0] = dd1;
            red[2][0] = dd2;
        }
    }
    __syncthreads();
    const float inv0 = 1.f / red[0][0];
    const float inv1 = 1.f / red[1][0];
    const float inv2 = 1.f / red[2][0];

    // PV: restage the same 128-row tile with V; threads 0..127 own the 128
    // output dimensions for all three heads.
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;
    const char* Vh = (const char*)V + (size_t)hk * v_s2 + (size_t)row0 * v_s1;
    const size_t vstep = (size_t)8 * v_s1;
    for (int base = 0; base < n_kv; base += kVTile) {
        const int cnt = min(kVTile, n_kv - base);
        const char* vj = Vh + (size_t)(base + w) * v_s1;
        for (int r = w; r < cnt; r += 8, vj += vstep) {
            kvbuf[r][lane] = __ldcs((const uint2*)(vj + lane * 8));
        }
        __syncthreads();
        if (tid < kGqaHd) {
            for (int r = 0; r < cnt; ++r) {
                const int j = base + r;
                const float vv = __half2float(((const __half*)kvbuf[r])[tid]);
                acc0 += scores[j] * vv;
                acc1 += scores[n_kv + j] * vv;
                acc2 += scores[2 * n_kv + j] * vv;
            }
        }
        __syncthreads();
    }
    if (tid < kGqaHd) {
        out[h0 * kGqaHd + tid] = acc0 * inv0;
        out[(h0 + 1) * kGqaHd + tid] = acc1 * inv1;
        out[(h0 + 2) * kGqaHd + tid] = acc2 * inv2;
    }
}

// ---------------------------------------------------------------- split path

// Four warps (128 threads, matching Pascal's 4 warp schedulers/SM), each lane
// owning four V columns: K and V are each read once per chunk with no tile
// staging and no block-wide barrier inside the token loop. The 3 GQA heads'
// exact IEEE expf() calls run in parallel across lanes 0..gc-1 (1 MUFU op per
// KV row instead of 3 full-warp MUFU ops) and broadcast via warp shuffle.
template <bool Q8>
__global__ void __launch_bounds__(128) ink_attn_splitw(
                                const void* __restrict__ K,
                                const void* __restrict__ V,
                                const float* __restrict__ Q,
                                const float* __restrict__ bias,
                                const float* __restrict__ mask,
                                float* __restrict__ part, int nh, int hkv,
                                int n_kv, const int* __restrict__ d_nkv,
                                const int* __restrict__ d_row0,
                                int k_s1, int k_s2, int v_s1, int v_s2,
                                int q_s2, int b_s2, float scale, int chunk_len,
                                int qper, int nsub) {
    extern __shared__ float sw[];
    float* sacc = sw;                               // 3 * kMaxQg * 128 (warps 1..3)
    float* smm = sacc + 3 * kMaxQg * kGqaHd;        // 4 * kMaxQg
    float* sml = smm + 4 * kMaxQg;                  // 4 * kMaxQg
    if (d_nkv != nullptr) n_kv = d_nkv[0];
    // graph-safe SWA window: the physical first row rides in a device scalar
    const int row0 = d_row0 ? d_row0[0] : 0;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int nw = blockDim.x >> 5;
    const int chunk = blockIdx.x;
    const int hk = blockIdx.y / nsub;
    const int sg = blockIdx.y - hk * nsub;
    const int ratio = nh / hkv;
    const int qrel0 = sg * qper;
    const int gc = min(qper, ratio - qrel0);
    const int qbase = hk * ratio + qrel0;
    const int j0 = chunk * chunk_len;
    if (j0 >= n_kv) return;
    const int j1 = min(n_kv, j0 + chunk_len);
    const int d0 = lane * 4;
    const char* Kh = (const char*)K + (size_t)hk * k_s2 + (size_t)row0 * k_s1;
    const char* Vh = (const char*)V + (size_t)hk * v_s2 + (size_t)row0 * v_s1;

    constexpr int kFmt = Q8 ? ink::kE4M3 : ink::kF16;
    float qr[kMaxQg][4] = {};
    float acc[kMaxQg][4] = {};
    float mst[kMaxQg], lst[kMaxQg];
#pragma unroll
    for (int g = 0; g < kMaxQg; ++g) {
        mst[g] = -1e30f;
        lst[g] = 0.f;
    }
    for (int g = 0; g < gc; ++g) {
        const float* qp = Q + (size_t)(qbase + g) * q_s2 + d0;
#pragma unroll
        for (int f = 0; f < 4; ++f) qr[g][f] = qp[f];
    }

    // Software pipeline: the next row's K/V is in flight while the current
    // row updates the accumulators.
    float kval[4] = {}, vval[4] = {};
    float knxt[4] = {}, vnxt[4] = {};
    if (j0 + w < j1) {
        ink::load4<kFmt>(Kh + (size_t)(j0 + w) * k_s1, lane, kval);
        ink::load4<kFmt>(Vh + (size_t)(j0 + w) * v_s1, lane, vval);
    }
    for (int j = j0 + w; j < j1; j += nw) {
        const int jn = j + nw;
        if (jn < j1) {
            ink::load4<kFmt>(Kh + (size_t)jn * k_s1, lane, knxt);
            ink::load4<kFmt>(Vh + (size_t)jn * v_s1, lane, vnxt);
        }
        float a[kMaxQg] = {};
#pragma unroll
        for (int g = 0; g < kMaxQg; ++g) {
            if (g < gc) {
                a[g] = qr[g][0] * kval[0] + qr[g][1] * kval[1] + qr[g][2] * kval[2] +
                       qr[g][3] * kval[3];
            }
        }
        for (int g = 0; g < gc; ++g) {
            for (int o = 16; o > 0; o >>= 1) a[g] += __shfl_xor_sync(0xffffffffu, a[g], o);
        }
        const float mk = __ldg(&mask[j]);
        float sc[kMaxQg];
        bool live_g[kMaxQg];
        bool gt_g[kMaxQg];
#pragma unroll
        for (int g = 0; g < kMaxQg; ++g) {
            if (g < gc) {
                sc[g] = a[g] * scale + __ldg(&bias[j + (qbase + g) * b_s2]) + mk;
                live_g[g] = sc[g] > -1e29f;
                gt_g[g] = sc[g] > mst[g];
            } else {
                sc[g] = -1e30f;
                live_g[g] = false;
                gt_g[g] = false;
            }
        }
        // Exact IEEE expf() for all 3 GQA heads in 1 warp-parallel call
        // (lanes 0..gc-1), then shuffle-broadcast (bit-exact across lanes).
        float ev = 0.f;
        if (lane < gc) {
            const float sc_l = (lane == 0) ? sc[0] : ((lane == 1) ? sc[1] : sc[2]);
            const float m_l = (lane == 0) ? mst[0] : ((lane == 1) ? mst[1] : mst[2]);
            if (sc_l > -1e29f) {
                ev = expf(sc_l > m_l ? (m_l - sc_l) : (sc_l - m_l));
            }
        }
#pragma unroll
        for (int g = 0; g < kMaxQg; ++g) {
            const float e = __shfl_sync(0xffffffffu, ev, g);
            if (!live_g[g]) continue;
            if (gt_g[g]) {
                mst[g] = sc[g];
                lst[g] = lst[g] * e + 1.f;
#pragma unroll
                for (int f = 0; f < 4; ++f) acc[g][f] = acc[g][f] * e + vval[f];
            } else {
                lst[g] += e;
#pragma unroll
                for (int f = 0; f < 4; ++f) acc[g][f] += e * vval[f];
            }
        }
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            kval[f] = knxt[f];
            vval[f] = vnxt[f];
        }
    }

    // All 4 warps publish their max/den; warps 1..3 park their accumulators
    // in shared memory; warp 0 merges all 4 warps and writes the chunk partial.
    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < kMaxQg; ++g) {
            if (g < gc) {
                smm[w * kMaxQg + g] = mst[g];
                sml[w * kMaxQg + g] = lst[g];
            }
        }
    }
    if (w > 0) {
#pragma unroll
        for (int g = 0; g < kMaxQg; ++g) {
            if (g < gc) {
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    sacc[((w - 1) * kMaxQg + g) * kGqaHd + d0 + f] = acc[g][f];
                }
            }
        }
    }
    __syncthreads();

    if (w == 0) {
#pragma unroll
        for (int g = 0; g < kMaxQg; ++g) {
            if (g >= gc) continue;
            const float mx = fmaxf(fmaxf(mst[g], smm[kMaxQg + g]),
                                   fmaxf(smm[2 * kMaxQg + g], smm[3 * kMaxQg + g]));
            float w_lane = 0.f;
            if (lane < 4) {
                w_lane = expf(smm[lane * kMaxQg + g] - mx);
            }
            const float w0 = __shfl_sync(0xffffffffu, w_lane, 0);
            const float w1 = __shfl_sync(0xffffffffu, w_lane, 1);
            const float w2 = __shfl_sync(0xffffffffu, w_lane, 2);
            const float w3 = __shfl_sync(0xffffffffu, w_lane, 3);
            float* pb = part + ((size_t)chunk * nh + qbase + g) * (kGqaHd + 2);
            if (lane == 0) {
                pb[0] = mx;
                pb[1] = lst[g] * w0 + sml[kMaxQg + g] * w1
                      + sml[2 * kMaxQg + g] * w2 + sml[3 * kMaxQg + g] * w3;
            }
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                pb[2 + d0 + f] = acc[g][f] * w0
                    + sacc[(0 * kMaxQg + g) * kGqaHd + d0 + f] * w1
                    + sacc[(1 * kMaxQg + g) * kGqaHd + d0 + f] * w2
                    + sacc[(2 * kMaxQg + g) * kGqaHd + d0 + f] * w3;
            }
        }
    }
}

__global__ void ink_attn_reduce(const float* __restrict__ part,
                                const float* __restrict__ mask,
                                float* __restrict__ out, int nh, int n_kv,
                                const int* __restrict__ d_nkv, int nchunks,
                                int chunk_len) {
    if (d_nkv != nullptr) n_kv = d_nkv[0];
    const int live = min(nchunks, (n_kv + chunk_len - 1) / chunk_len);
    __shared__ float ws[kMaxSplit];
    __shared__ float red[128];
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    float mc = -1e30f;
    for (int c = tid; c < live; c += 128) {
        mc = fmaxf(mc, part[((size_t)c * nh + h) * (kGqaHd + 2)]);
    }
    red[tid] = mc;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
        __syncthreads();
    }
    const float mx = fmaxf(red[0], mask[n_kv]);
    __syncthreads();

    float den = 0.f;
    for (int c = tid; c < live; c += 128) {
        const float* pb = part + ((size_t)c * nh + h) * (kGqaHd + 2);
        const float wc = expf(pb[0] - mx);
        ws[c] = wc;
        den += pb[1] * wc;
    }
    red[tid] = den;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const float inv = 1.f / (red[0] + expf(mask[n_kv] - mx));
    for (int d = tid; d < kGqaHd; d += blockDim.x) {
        float o = 0.f;
        for (int c = 0; c < live; ++c) {
            o += part[((size_t)c * nh + h) * (kGqaHd + 2) + 2 + d] * ws[c];
        }
        out[h * kGqaHd + d] = o * inv;
    }
}

}  // namespace

extern "C" {

void inkwell_attn_decode_gqa3_exact(const void* k, const void* v, const float* q,
                                    const float* bias, const float* mask,
                                    float* out, int n_kv_head, int n_kv,
                                    const int* d_nkv, const int* d_row0,
                                    int k_s1, int k_s2, int v_s1, int v_s2,
                                    int q_s2, int b_s2, float scale,
                                    void* stream) {
    const size_t sm = (size_t)(3 * n_kv + 384) * sizeof(float);
    ink_attn_gqa3_exact<<<dim3((unsigned)n_kv_head), 256, sm,
                          (cudaStream_t)stream>>>(k, v, q, bias, mask, out, n_kv,
                                                  d_nkv, d_row0, k_s1, k_s2,
                                                  v_s1, v_s2, q_s2, b_s2,
                                                  scale);
}

void inkwell_attn_decode_splitw(const void* k, const void* v, const float* q,
                                const float* bias, const float* mask, float* part,
                                int nh, int n_kv_head, int n_kv,
                                const int* d_nkv, const int* d_row0, int k_s1,
                                int k_s2, int v_s1, int v_s2, int q_s2,
                                int b_s2, float scale, int chunk_len, int fmt,
                                void* stream) {
    const int ratio = nh / n_kv_head;
    // `n_kv` is the grid capacity when `d_nkv` is supplied: the launched
    // chunk grid must cover the longest length the graph can see.
    const int nchunks = (n_kv + chunk_len - 1) / chunk_len;
    const int qper = (kMaxQg < ratio) ? kMaxQg : ratio;
    const int nsub = (ratio + qper - 1) / qper;
    const dim3 gp((unsigned)nchunks, (unsigned)(n_kv_head * nsub));
    const size_t smw = (size_t)(3 * kMaxQg * kGqaHd + 8 * kMaxQg) * sizeof(float);
    if (fmt == INK_KV_E4M3) {
        ink_attn_splitw<true><<<gp, dim3(128), smw, (cudaStream_t)stream>>>(
            k, v, q, bias, mask, part, nh, n_kv_head, n_kv, d_nkv, d_row0,
            k_s1, k_s2, v_s1, v_s2, q_s2, b_s2, scale, chunk_len, qper, nsub);
    } else {
        ink_attn_splitw<false><<<gp, dim3(128), smw, (cudaStream_t)stream>>>(
            k, v, q, bias, mask, part, nh, n_kv_head, n_kv, d_nkv, d_row0,
            k_s1, k_s2, v_s1, v_s2, q_s2, b_s2, scale, chunk_len, qper, nsub);
    }
}

void inkwell_attn_decode_reduce(const float* part, const float* mask, float* out,
                                int nh, int n_kv, const int* d_nkv, int nchunks,
                                int chunk_len, void* stream) {
    ink_attn_reduce<<<dim3((unsigned)nh), 128, 0, (cudaStream_t)stream>>>(
        part, mask, out, nh, n_kv, d_nkv, nchunks, chunk_len);
}

}  // extern "C"
