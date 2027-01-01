// Chunked prefill kernels for Inkling-2-Mini: batched residual-stack mix,
// batched loop controllers, causal 4-tap FIR conv over a token chunk, batched
// Q/R clip + sink/relative-bias gather, exact-softmax causal attention with
// sink logit and relative bias, batched router, SiTU, MoE gather/scatter and
// weighted sum. Every kernel mirrors the decode math order (strict expf /
// tanhf, fp32 accumulation) so a chunked prefill matches the serial token
// path within the parity gates.

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "inkling.h"
#include "inkling_common.cuh"
#include "inkling_k8v4.cuh"
#include "inkling_k8v4_flash.cuh"
#include "../exl3/exl3_common.cuh"
#include "../exl3/exl3_sgemv.cuh"
#include "../exl3/exl3_ch2.cuh"

namespace {

constexpr int kEmbd = 2304;
constexpr int kHd = 128;
constexpr int kRelExtent = 1024;
constexpr int kBiasStride = 1025;

__device__ __forceinline__ float pf_bf16_lo(unsigned int u) {
    return __uint_as_float(u << 16);
}
__device__ __forceinline__ float pf_bf16_hi(unsigned int u) {
    return __uint_as_float(u & 0xffff0000u);
}

// ---- batched depth-stack mix ------------------------------------------------

struct PFMixSlots {
    int slot[8];
};

// bank layout: [8][C][embd]; cur [C][embd]; bout [C][embd]; q [qcols][embd];
// out{0..3} each [C][out_tstride] with token t at out + t*out_tstride.
__global__ void __launch_bounds__(256) pf_mix_kernel(
        const float* __restrict__ bank, const float* __restrict__ cur,
        const float* __restrict__ bout, PFMixSlots sl, int nslots, int extra_kind,
        const float* __restrict__ q, int qcols,
        float* out0, float* out1, float* out2, float* out3, int out_tstride,
        int C, int embd, float scale) {
    extern __shared__ float sm[];
    float* s_q = sm;
    const size_t qelems = (size_t)qcols * embd;
    float* s_rms = s_q + qelems;
    float* s_p = s_rms + 9;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int nw = blockDim.x >> 5;
    const int nrows = nslots + (extra_kind < 2 ? 1 : 0);
    const float* rp[9];
    for (int j = 0; j < nslots; ++j) {
        rp[j] = bank + ((size_t)sl.slot[j] * C + t) * embd;
    }
    if (extra_kind == 0) rp[nslots] = cur + (size_t)t * embd;
    else if (extra_kind == 1) rp[nslots] = bout + (size_t)t * embd;

    for (int qc = 0; qc < qcols; ++qc) {
        const float* qp = q + (size_t)qc * embd;
        for (int i = tid; i < embd; i += 256) s_q[(size_t)qc * embd + i] = qp[i];
    }
    __syncthreads();

    for (int j = w; j < nrows; j += nw) {
        const float* col = rp[j];
        float ss = 0.f;
        for (int i = lane; i < embd; i += 32) {
            const float c = col[i];
            ss += c * c;
        }
        for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(~0u, ss, m);
        const float rms = sqrtf(ss / (float)embd + 1e-6f);
        float dp0 = 0.f, dp1 = 0.f, dp2 = 0.f, dp3 = 0.f;
        for (int i = lane; i < embd; i += 32) {
            const float c = col[i];
            dp0 += c / rms * s_q[i];
            if (qcols > 1) dp1 += c / rms * s_q[embd + i];
            if (qcols > 2) dp2 += c / rms * s_q[2 * embd + i];
            if (qcols > 3) dp3 += c / rms * s_q[3 * embd + i];
        }
        for (int m = 16; m; m >>= 1) {
            dp0 += __shfl_xor_sync(~0u, dp0, m);
            if (qcols > 1) dp1 += __shfl_xor_sync(~0u, dp1, m);
            if (qcols > 2) dp2 += __shfl_xor_sync(~0u, dp2, m);
            if (qcols > 3) dp3 += __shfl_xor_sync(~0u, dp3, m);
        }
        if (lane == 0) {
            s_rms[j] = rms;
            s_p[j * 4 + 0] = dp0;
            if (qcols > 1) s_p[j * 4 + 1] = dp1;
            if (qcols > 2) s_p[j * 4 + 2] = dp2;
            if (qcols > 3) s_p[j * 4 + 3] = dp3;
        }
    }
    __syncthreads();
    if (tid < qcols) {
        const int qc = tid;
        float mx = -INFINITY;
        for (int j = 0; j < nrows; ++j) {
            const float v = s_p[j * 4 + qc] * scale;
            s_p[j * 4 + qc] = v;
            mx = fmaxf(mx, v);
        }
        float d = 0.f;
        for (int j = 0; j < nrows; ++j) {
            const float p = expf(s_p[j * 4 + qc] - mx);
            s_p[j * 4 + qc] = p;
            d += p;
        }
        for (int j = 0; j < nrows; ++j) s_p[j * 4 + qc] /= d;
    }
    __syncthreads();
    if (qcols == 1) {
        for (int e = tid; e < embd; e += 256) {
            float a0 = 0.f;
            for (int j = 0; j < nrows; ++j) a0 += rp[j][e] / s_rms[j] * s_p[j * 4];
            out0[(size_t)t * out_tstride + e] = a0;
        }
    } else if (qcols == 3) {
        for (int e = tid; e < embd; e += 256) {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f;
            for (int j = 0; j < nrows; ++j) {
                const float r = rp[j][e] / s_rms[j];
                a0 += r * s_p[j * 4 + 0];
                a1 += r * s_p[j * 4 + 1];
                a2 += r * s_p[j * 4 + 2];
            }
            out0[(size_t)t * out_tstride + e] = a0;
            out1[(size_t)t * out_tstride + e] = a1;
            out2[(size_t)t * out_tstride + e] = a2;
        }
    } else {
        for (int e = tid; e < embd; e += 256) {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            for (int j = 0; j < nrows; ++j) {
                const float r = rp[j][e] / s_rms[j];
                a0 += r * s_p[j * 4 + 0];
                if (qcols > 1) a1 += r * s_p[j * 4 + 1];
                if (qcols > 2) a2 += r * s_p[j * 4 + 2];
                if (qcols > 3) a3 += r * s_p[j * 4 + 3];
            }
            out0[(size_t)t * out_tstride + e] = a0;
            if (qcols > 1) out1[(size_t)t * out_tstride + e] = a1;
            if (qcols > 2) out2[(size_t)t * out_tstride + e] = a2;
            if (qcols > 3) out3[(size_t)t * out_tstride + e] = a3;
        }
    }
}

// ---- batched RMS norm + multiply (mirrors ink_rmsnorm_mul3_h2304) ----------

struct PFRms3 {
    const float* x[3];
    const float* w[3];
    float* o[3];
};

__global__ void __launch_bounds__(1024) pf_rmsnorm_mul_kernel(
        PFRms3 p, int rows_per_token, int n, float eps) {
    __shared__ float s_sum[32];
    const int row = blockIdx.x;
    const int t = row / rows_per_token;
    const int j = row - t * rows_per_token;
    const float* xrow = p.x[j] + (size_t)t * n;
    const float* wrow = p.w[j];
    float* orow = p.o[j] + (size_t)t * n;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, wid = tid >> 5;
    const int n4 = n >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xrow);
    const float4* w4 = reinterpret_cast<const float4*>(wrow);
    float4 xs = make_float4(0.f, 0.f, 0.f, 0.f);
    float tmp = 0.f;
    if (tid < n4) {
        xs = x4[tid];
        tmp += xs.x * xs.x + xs.y * xs.y + xs.z * xs.z + xs.w * xs.w;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) tmp += __shfl_xor_sync(~0u, tmp, off);
    if (lane == 0) s_sum[wid] = tmp;
    __syncthreads();
    tmp = 0.f;
    if (lane < 32) tmp = s_sum[lane];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) tmp += __shfl_xor_sync(~0u, tmp, off);
    const float scale = rsqrtf(tmp / static_cast<float>(n) + eps);
    if (tid < n4) {
        float4 r = make_float4(scale * xs.x, scale * xs.y, scale * xs.z, scale * xs.w);
        const float4 m = w4[tid];
        r.x *= m.x;
        r.y *= m.y;
        r.z *= m.z;
        r.w *= m.w;
        float4* o4 = reinterpret_cast<float4*>(orow);
        o4[tid] = r;
    }
}

// ---- K/V short-conv dynamic projection batch -------------------------------

__global__ void pf_kv_sconv_kernel(const unsigned short* __restrict__ wk,
                                   const unsigned short* __restrict__ wv,
                                   const float* __restrict__ xk,
                                   const float* __restrict__ xv,
                                   float* __restrict__ dyn, int nrows, int ncols2) {
    const int t = blockIdx.z;
    const unsigned short* wrow = blockIdx.y ? wv : wk;
    const float* y = (blockIdx.y ? xv : xk) + (size_t)t * 2304;
    float* dst = dyn + (size_t)t * 64 + blockIdx.y * 32;
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    __shared__ float buf[32];
    if (tid < 32) buf[tid] = 0.f;
    __syncthreads();
    const float2* y2 = (const float2*)y;
    const unsigned int* w2 = (const unsigned int*)wrow;
    float sum = 0.f;
    if (r < nrows) {
        const size_t base = (size_t)r * ncols2;
        for (int col2 = tid; col2 < ncols2; col2 += 256) {
            const float2 xy = __ldg(&y2[col2]);
            const unsigned int tw = __ldg(&w2[base + col2]);
            sum += ink::bf16_to_float((unsigned short)(tw & 0xffffu)) * xy.x;
            sum += ink::bf16_to_float((unsigned short)(tw >> 16)) * xy.y;
        }
    }
    for (int m = 16; m > 0; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
    if (lane == 0) buf[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = buf[lane];
        for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
        if (lane == 0 && r < nrows) dst[r] = v;
    }
}

// ---- online PatternKV-V4 K-means mining on post-conv RMS-normed V ----------

__device__ __forceinline__ float pf_pkv_v_tok(
        const float* __restrict__ vproj, const float* __restrict__ dynkv,
        const float* __restrict__ vw, const float* __restrict__ st,
        int t, int h, int d, int ch, int hkv, float conv_scale,
        float* s_red, int hd) {
    const int c = h * hd + d;
    const float x0 = (t >= 3) ? vproj[(size_t)(t - 3) * 1024 + c] : st[3 * c + t];
    const float x1 = (t >= 2) ? vproj[(size_t)(t - 2) * 1024 + c] : st[3 * c + t + 1];
    const float x2 = (t >= 1) ? vproj[(size_t)(t - 1) * 1024 + c] : st[3 * c + t + 2];
    const float x3 = vproj[(size_t)t * 1024 + c];
    float acc = vw[4 * c] * x0 + vw[4 * c + 1] * x1
              + vw[4 * c + 2] * x2 + vw[4 * c + 3] * x3;
    if (dynkv) {
        const int hh = c / (ch / hkv);
        const float* dyn = dynkv + (size_t)t * 64 + 32;
        acc += dyn[4 * hh] * x3 + dyn[4 * hh + 1] * x2
             + dyn[4 * hh + 2] * x1 + dyn[4 * hh + 3] * x0;
    }
    const float v = (x3 + acc) * conv_scale;
    float sq = v * v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    const float sum_sq = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float scale = rsqrtf(sum_sq / (float)hd + 1e-6f);
    __syncthreads();
    return v * scale;
}

__global__ void __launch_bounds__(128) pf_k8v4_pkv_mine_kernel(
        const float* __restrict__ vproj, const float* __restrict__ dynkv,
        const float* __restrict__ vw, const float* __restrict__ state,
        float* __restrict__ pkv_pat, int* __restrict__ pkv_npat,
        int C, float conv_scale, int hd, int hkv) {
    if (C < INK_PKV_MAX_PAT || hd != 128) return;
    __shared__ float cent[INK_PKV_MAX_PAT][128];
    __shared__ float acc[INK_PKV_MAX_PAT][128];
    __shared__ int cnt[INK_PKV_MAX_PAT];
    __shared__ float s_red[4];
    __shared__ float s_d2[INK_PKV_MAX_PAT][4];
    __shared__ int s_best;

    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const int ch = hd * hkv;
    const float* st = state + 3 * (size_t)1024;
    const int S = (C < 256) ? C : 256;

    for (int p = 0; p < INK_PKV_MAX_PAT; ++p) {
        const int t = (p * C) / INK_PKV_MAX_PAT;
        cent[p][d] = pf_pkv_v_tok(
            vproj, dynkv, vw, st, t, h, d, ch, hkv, conv_scale, s_red, hd);
    }
    __syncthreads();

    for (int it = 0; it < 4; ++it) {
        for (int p = 0; p < INK_PKV_MAX_PAT; ++p) acc[p][d] = 0.f;
        if (d < INK_PKV_MAX_PAT) cnt[d] = 0;
        __syncthreads();

        for (int s = 0; s < S; ++s) {
            const int t = (s * C) / S;
            const float v = pf_pkv_v_tok(
                vproj, dynkv, vw, st, t, h, d, ch, hkv, conv_scale, s_red, hd);
            for (int p = 0; p < INK_PKV_MAX_PAT; ++p) {
                const float diff = v - cent[p][d];
                float d2 = diff * diff;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    d2 += __shfl_xor_sync(0xffffffffu, d2, o);
                }
                if ((d & 31) == 0) s_d2[p][d >> 5] = d2;
            }
            __syncthreads();
            if (d == 0) {
                float best_d2 = 0.f;
                int best_p = 0;
                for (int p = 0; p < INK_PKV_MAX_PAT; ++p) {
                    const float tot = s_d2[p][0] + s_d2[p][1] + s_d2[p][2] + s_d2[p][3];
                    if (p == 0 || tot < best_d2) {
                        best_d2 = tot;
                        best_p = p;
                    }
                }
                s_best = best_p;
                cnt[best_p] += 1;
            }
            __syncthreads();
            acc[s_best][d] += v;
            __syncthreads();
        }

        for (int p = 0; p < INK_PKV_MAX_PAT; ++p) {
            if (cnt[p] > 0) {
                cent[p][d] = acc[p][d] / (float)cnt[p];
            }
        }
        __syncthreads();
    }

    float* dst = pkv_pat + (size_t)h * INK_PKV_MAX_PAT * 128;
    for (int p = 0; p < INK_PKV_MAX_PAT; ++p) {
        dst[p * 128 + d] = cent[p][d];
    }
    if (d == 0) pkv_npat[h] = INK_PKV_MAX_PAT;
}

// ---- causal 4-tap K/V conv over a chunk + clip/rms + cache append ----------

// ---- causal 4-tap conv helpers ---------------------------------------------

// The convs keep only their last three inputs as state, so a chunk splits into
// time segments that run as independent blocks: a later segment reads its
// history from the chunk's own rows. Must be at least 3.
constexpr int kConvSeg = 16;

__host__ __device__ __forceinline__ int pf_conv_segs(int C) {
    return (C + kConvSeg - 1) / kConvSeg;
}

// The three inputs before row `t0` of one channel. `x` points at the channel in
// row 0, `st` at its carried state. Segment 0 is the only reader and the only
// writer of the state, so it also stores the state the next chunk starts from.
__device__ __forceinline__ void pf_conv_history(
        const float* __restrict__ x, float* __restrict__ st, int t0, int C, int stride,
        float& s0, float& s1, float& s2) {
    if (t0 > 0) {
        s0 = x[(size_t)(t0 - 3) * stride];
        s1 = x[(size_t)(t0 - 2) * stride];
        s2 = x[(size_t)(t0 - 1) * stride];
        return;
    }
    s0 = st[0];
    s1 = st[1];
    s2 = st[2];
    if (C >= 3) {
        st[0] = x[(size_t)(C - 3) * stride];
        st[1] = x[(size_t)(C - 2) * stride];
        st[2] = x[(size_t)(C - 1) * stride];
    } else if (C == 2) {
        st[0] = s2;
        st[1] = x[0];
        st[2] = x[stride];
    } else if (C == 1) {
        st[0] = s1;
        st[1] = s2;
        st[2] = x[0];
    }
}

// ---- causal 4-tap K/V conv over a chunk + clip/rms + FP16 cache append -----

__global__ void __launch_bounds__(256) pf_kv_conv_kernel(
        const float* __restrict__ kproj, const float* __restrict__ vproj,
        const float* __restrict__ dynkv,
        const float* __restrict__ kw, const float* __restrict__ vw,
        float* __restrict__ state, void* __restrict__ kdst, void* __restrict__ vdst,
        __half* __restrict__ mdst,
        int cap, int pos0, int C, int wrap, float conv_scale, float qk_thr, int hd, int hkv,
        int hk_rot, int hv_rot, const float* __restrict__ pkv_pat,
        unsigned char* __restrict__ pkv_idx, const int* __restrict__ pkv_npat) {
    __shared__ float s_red[8];
    __shared__ __align__(16) float s_out[128];
    __shared__ float s_f;
    const int h = blockIdx.x;
    const int is_v = blockIdx.y;
    const int i = threadIdx.x;
    const int ch = hd * hkv;
    const int region = is_v ? 1024 : 0;
    const float* w = is_v ? vw : kw;
    float* st = state + 3 * (size_t)region;
    const int c = h * hd + i;
    const int t0 = static_cast<int>(blockIdx.z) * kConvSeg;
    const int t1 = min(t0 + kConvSeg, C);
    float s0 = 0.f, s1 = 0.f, s2 = 0.f;
    if (i < hd) {
        pf_conv_history((is_v ? vproj : kproj) + c, st + 3 * c, t0, C, 1024, s0, s1, s2);
    }
    for (int t = t0; t < t1; ++t) {
        if (i < hd) {
            const float x3 = (is_v ? vproj : kproj)[(size_t)t * 1024 + c];
            const float x0 = s0, x1 = s1, x2 = s2;
            float acc = w[4 * c] * x0 + w[4 * c + 1] * x1 + w[4 * c + 2] * x2
                      + w[4 * c + 3] * x3;
            if (dynkv) {
                const int hh = c / (ch / hkv);
                const float* dyn = dynkv + (size_t)t * 64 + (is_v ? 32 : 0);
                acc += dyn[4 * hh] * x3 + dyn[4 * hh + 1] * x2
                     + dyn[4 * hh + 2] * x1 + dyn[4 * hh + 3] * x0;
            }
            s0 = x1; s1 = x2; s2 = x3;
            s_out[i] = (x3 + acc) * conv_scale;
        }
        __syncthreads();
        if (!is_v) {
            const float cc = (i < hd) ? s_out[i] : 0.f;
            float v = cc * cc;
            for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if ((i & 31) == 0) s_red[i >> 5] = v;
            __syncthreads();
            if (i == 0) {
                float n = s_red[0];
                for (int j = 1; j < 8; ++j) n += s_red[j];
                s_f = fminf(1.f, qk_thr / (sqrtf(n) + 1e-6f));
            }
            __syncthreads();
            const int pos = pos0 + t;
            const int row = (wrap != 0 && cap > 0) ? (pos % cap) : pos;
            if (mdst) {
                if (i < hd) s_out[i] *= s_f;
                __syncthreads();
                if (pos >= 0 && row < cap) {
                    ink_k8v4_quantize_k(
                        s_out, i,
                        (signed char*)kdst + ((size_t)h * cap + row) * hd,
                        mdst + ((size_t)h * cap + row) * 6,
                        hk_rot);
                }
            } else if (i < hd) {
                const float y = s_out[i] * s_f;
                if (pos >= 0 && row < cap) {
                    ((__half*)kdst)[((size_t)h * cap + row) * hd + i] = __float2half(y);
                }
            }
        } else {
            if (i < 32) {
                const float4 xs = *(const float4*)(s_out + 4 * i);
                float tmp = xs.x * xs.x + xs.y * xs.y + xs.z * xs.z + xs.w * xs.w;
                for (int o = 16; o; o >>= 1) tmp += __shfl_xor_sync(0xffffffffu, tmp, o);
                const float scale = rsqrtf(tmp / (float)hd + 1e-6f);
                const float4 r = make_float4(scale * xs.x, scale * xs.y, scale * xs.z, scale * xs.w);
                if (mdst) {
                    *(float4*)(s_out + 4 * i) = r;
                } else {
                    const int pos = pos0 + t;
                    const int row = (wrap != 0 && cap > 0) ? (pos % cap) : pos;
                    if (pos >= 0 && row < cap) {
                        __half* d = (__half*)vdst + ((size_t)h * cap + row) * hd + 4 * i;
                        d[0] = __float2half(r.x);
                        d[1] = __float2half(r.y);
                        d[2] = __float2half(r.z);
                        d[3] = __float2half(r.w);
                    }
                }
            }
            if (mdst) {
                __syncthreads();
                const int pos = pos0 + t;
                const int row = (wrap != 0 && cap > 0) ? (pos % cap) : pos;
                if (pos >= 0 && row < cap) {
                    ink_k8v4_quantize_v(
                        s_out, i,
                        (unsigned char*)vdst + ((size_t)h * cap + row) * 64,
                        mdst + ((size_t)h * cap + row) * 6,
                        hv_rot,
                        pkv_pat ? (pkv_pat + (size_t)h * INK_PKV_MAX_PAT * 128) : nullptr,
                        pkv_idx ? (pkv_idx + (size_t)h * cap + row) : nullptr,
                        pkv_npat ? (pkv_npat + h) : nullptr);
                }
            }
        }
        __syncthreads();
    }
}

// ---- batched Q/R clip + sink/rel bias table --------------------------------

__device__ __forceinline__ float pf_clip_factor(float c, float thr, float* red, float* fshr) {
    float v = c * c;
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float n = red[0];
        for (int j = 1; j < 8; ++j) n += red[j];
        *fshr = fminf(1.f, thr / (sqrtf(n) + 1e-6f));
    }
    __syncthreads();
    return *fshr;
}

__global__ void __launch_bounds__(256) pf_qrbias_kernel(
        float* __restrict__ qproj, const float* __restrict__ rproj,
        const float* __restrict__ in0, const float* __restrict__ q_clip,
        const float* __restrict__ r_clip, const unsigned short* __restrict__ sink_w,
        const unsigned short* __restrict__ rel_bias, const float* __restrict__ tau,
        int full, float* __restrict__ bias, float qk_thr, float rel_thr) {
    __shared__ float s_red[8];
    __shared__ float s_f;
    __shared__ __align__(16) float s_sr[16];
    __shared__ float s_sinkbuf[32];
    __shared__ float s_sink;
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int i = threadIdx.x;
    const int nh = 24;
    // Q head h: scale, L2 clip, tau, write in place.
    float* qrow = qproj + (size_t)t * 3072 + h * 128;
    float cq = 0.f;
    if (i < 128) cq = qrow[i] * q_clip[h * 128 + i];
    const float fq = pf_clip_factor(cq, qk_thr, s_red, &s_f);
    if (i < 128) {
        float y = cq * fq;
        if (full && tau) y *= tau[t];
        qrow[i] = y;
    }
    // R head h: scale, L2 clip (16 values), tau; keep in shared.
    float cr = 0.f;
    if (i < 16) cr = rproj[(size_t)t * 384 + h * 16 + i] * r_clip[h * 16 + i];
    const float fr = pf_clip_factor(cr, rel_thr, s_red, &s_f);
    __syncthreads();
    if (i < 32) s_sinkbuf[i] = 0.f;
    if (i < 16) {
        float y = cr * fr;
        if (full && tau) y *= tau[t];
        s_sr[i] = y;
    }
    __syncthreads();
    // Sink projection dot (mirrors ink_attn_qkvr_prep reduction order).
    const unsigned int* x2 = (const unsigned int*)(sink_w + (size_t)h * (1152 * 2));
    const float2* y2 = (const float2*)(in0 + (size_t)t * 2304);
    float sumf = 0.f;
    for (int col2 = i; col2 < 1152; col2 += 256) {
        const unsigned int tw = __ldg(&x2[col2]);
        const float2 tmpy = __ldg(&y2[col2]);
        sumf += pf_bf16_lo(tw) * tmpy.x;
        sumf += pf_bf16_hi(tw) * tmpy.y;
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) sumf += __shfl_xor_sync(0xffffffffu, sumf, m);
    s_sinkbuf[i >> 5] = sumf;
    __syncthreads();
    if (i < 32) {
        sumf = s_sinkbuf[i];
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) sumf += __shfl_xor_sync(0xffffffffu, sumf, m);
        if (i == 0) s_sink = sumf;
    }
    __syncthreads();
    const float sk = s_sink;
    const float4 r0 = ((const float4*)s_sr)[0];
    const float4 r1 = ((const float4*)s_sr)[1];
    const float4 r2 = ((const float4*)s_sr)[2];
    const float4 r3 = ((const float4*)s_sr)[3];
    float* bptr = bias + ((size_t)t * nh + h) * kBiasStride;
    for (int d = i; d < kBiasStride; d += 256) {
        const int rp2 = min(d, kRelExtent);
        const uint4* rb = (const uint4*)(rel_bias + (size_t)rp2 * 16);
        const uint4 q0 = __ldg(&rb[0]);
        const uint4 q1 = __ldg(&rb[1]);
        float acc = 0.0f;
        acc = fmaf(pf_bf16_lo(q0.x), r0.x, acc);
        acc = fmaf(pf_bf16_hi(q0.x), r0.y, acc);
        acc = fmaf(pf_bf16_lo(q0.y), r0.z, acc);
        acc = fmaf(pf_bf16_hi(q0.y), r0.w, acc);
        acc = fmaf(pf_bf16_lo(q0.z), r1.x, acc);
        acc = fmaf(pf_bf16_hi(q0.z), r1.y, acc);
        acc = fmaf(pf_bf16_lo(q0.w), r1.z, acc);
        acc = fmaf(pf_bf16_hi(q0.w), r1.w, acc);
        acc = fmaf(pf_bf16_lo(q1.x), r2.x, acc);
        acc = fmaf(pf_bf16_hi(q1.x), r2.y, acc);
        acc = fmaf(pf_bf16_lo(q1.y), r2.z, acc);
        acc = fmaf(pf_bf16_hi(q1.y), r2.w, acc);
        acc = fmaf(pf_bf16_lo(q1.z), r3.x, acc);
        acc = fmaf(pf_bf16_hi(q1.z), r3.y, acc);
        acc = fmaf(pf_bf16_lo(q1.w), r3.z, acc);
        acc = fmaf(pf_bf16_hi(q1.w), r3.w, acc);
        bptr[d] = __fsub_rn(acc, sk);
    }
}

// ---- chunked exact causal attention (GQA3, sink logit, rel bias) -----------

constexpr int kBq = 32;
constexpr int kBk = 32;
constexpr int kPad = 36;
constexpr float kMasked = -1e30f;

__global__ void __launch_bounds__(128) pf_attn_kernel(
        const void* __restrict__ K, const void* __restrict__ V,
        const __half* __restrict__ meta,
        const float* __restrict__ Q, const float* __restrict__ bias,
        float* __restrict__ out, int C, int pos0, int nh, int kv_cap,
        int swa_win, float scale, int hk_rot, int hv_rot,
        const float* __restrict__ pkv_pat, const unsigned char* __restrict__ pkv_idx) {
    const int q0 = (gridDim.y - 1 - blockIdx.y) * kBq;
    const int hk = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float Qs[kHd][kPad];
    __shared__ __half KVh[kHd][kPad];
    __shared__ float S[kBq][kBk + 1];
    __shared__ float Mstate[kBq], Lstate[kBq], Alpha[kBq];
    __shared__ float s_had[kHd];

    const __half* Kh = (const __half*)K + (size_t)hk * kv_cap * kHd;
    const __half* Vh = (const __half*)V + (size_t)hk * kv_cap * kHd;
    const signed char* Kh8 = (const signed char*)K + (size_t)hk * kv_cap * kHd;
    const unsigned char* Vh4 = (const unsigned char*)V + (size_t)hk * kv_cap * 64;
    const __half* Mh = meta ? (meta + (size_t)hk * kv_cap * 6) : nullptr;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int max_qpos = pos0 + min(q0 + kBq - 1, C - 1);
    const int min_kpos = (swa_win > 0) ? max(0, pos0 + q0 - swa_win + 1) : 0;
    const int k_start = (min_kpos / kBk) * kBk;
    const int k_end = max_qpos + 1;

    for (int hh = 0; hh < 3; ++hh) {
        const int h = hk * 3 + hh;
        for (int idx = tid; idx < kBq * kHd; idx += 128) {
            const int qr = idx >> 7;
            const int d = idx & 127;
            const int gq = q0 + qr;
            Qs[d][qr] = (gq < C) ? Q[((size_t)gq * nh + h) * kHd + d] : 0.f;
        }
        if (tid < kBq) {
            // The sink is a zero logit in the denominator: start the online
            // softmax at max 0, sum 1.
            Mstate[tid] = 0.f;
            Lstate[tid] = 1.f;
        }
        __syncthreads();
        if (Mh && hk_rot != 0) {
            for (int qr = 0; qr < kBq; ++qr) {
                const int gq = q0 + qr;
                if (gq >= C) break;
                s_had[tid] = Qs[tid][qr];
                __syncthreads();
                ink_had128_smem(s_had, tid, true);
                Qs[tid][qr] = s_had[tid];
            }
            __syncthreads();
        }

        float acc[4][8];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;

        for (int k0 = k_start; k0 < k_end; k0 += kBk) {
            const int kcnt = min(kBk, k_end - k0);
            if (Mh) {
                for (int idx = tid; idx < kcnt * 32; idx += 128) {
                    const int kr = idx >> 5;
                    const int d = (idx & 31) * 4;
                    const int grp = d >> 6;
                    const int gk = k0 + kr;
                    const int kslot = (swa_win > 0) ? (gk % kv_cap) : gk;
                    const unsigned int kb = *(const unsigned int*)(Kh8 + (size_t)kslot * kHd + d);
                    const float ksc = __half2float(__ldg(Mh + (size_t)kslot * 6 + grp));
                    KVh[d][kr]     = __float2half_rn((float)(signed char)(kb & 0xffu) * ksc);
                    KVh[d + 1][kr] = __float2half_rn((float)(signed char)((kb >> 8) & 0xffu) * ksc);
                    KVh[d + 2][kr] = __float2half_rn((float)(signed char)((kb >> 16) & 0xffu) * ksc);
                    KVh[d + 3][kr] = __float2half_rn((float)(signed char)((kb >> 24) & 0xffu) * ksc);
                }
            } else {
                for (int idx = tid; idx < kcnt * 32; idx += 128) {
                    const int kr = idx >> 5;
                    const int d = (idx & 31) * 4;
                    const int gk = k0 + kr;
                    const int kslot = (swa_win > 0) ? (gk % kv_cap) : gk;
                    const uint2 packed = *(const uint2*)(Kh + (size_t)kslot * kHd + d);
                    KVh[d][kr] = __ushort_as_half((unsigned short)(packed.x & 0xffffu));
                    KVh[d + 1][kr] = __ushort_as_half((unsigned short)(packed.x >> 16));
                    KVh[d + 2][kr] = __ushort_as_half((unsigned short)(packed.y & 0xffffu));
                    KVh[d + 3][kr] = __ushort_as_half((unsigned short)(packed.y >> 16));
                }
            }
            __syncthreads();

            float aqk[4][2];
            {
                const int qtx = tid & 15;
                const int qty = tid >> 4;
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j) aqk[i][j] = 0.f;
#pragma unroll 4
                for (int d = 0; d < kHd; ++d) {
                    const float4 q4 = *(const float4*)&Qs[d][qty * 4];
                    const unsigned int kh = *(const unsigned int*)&KVh[d][qtx * 2];
                    const __half2 k01 = *(__half2*)&kh;
                    const float qv[4] = {q4.x, q4.y, q4.z, q4.w};
                    const float kv[2] = {__low2float(k01), __high2float(k01)};
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 2; ++j)
                            aqk[i][j] = fmaf(qv[i], kv[j], aqk[i][j]);
                }
                const int qr = tid >> 2;
                const int kb = (tid & 3) * 8;
                const int gq = q0 + qr;
                const int qp = pos0 + gq;
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    const int kc = kb + jj;
                    const int gk = k0 + kc;
                    const bool live = gq < C && kc < kcnt && gk <= qp
                                      && (swa_win <= 0 || qp - gk < swa_win);
                    S[qr][kc] = live ? 0.f : kMasked;
                }
            }
            __syncthreads();
            {
                const int qtx = tid & 15;
                const int qty = tid >> 4;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int qr = qty * 4 + i;
                    const int gq = q0 + qr;
                    const int qp = pos0 + gq;
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int kc = qtx * 2 + j;
                        const float b = S[qr][kc];
                        if (b > -1e29f) {
                            int dist = qp - (k0 + kc);
                            if (dist > kRelExtent) dist = kRelExtent;
                            const float bv = __ldg(&bias[((size_t)gq * nh + h) * kBiasStride + dist]);
                            S[qr][kc] = fmaf(aqk[i][j], scale, bv);
                        } else {
                            S[qr][kc] = b;
                        }
                    }
                }
            }
            __syncthreads();

            if (Mh) {
                const float* pkv_pat_h = pkv_pat
                    ? (pkv_pat + (size_t)hk * INK_PKV_MAX_PAT * 128) : nullptr;
                const unsigned char* pkv_idx_h = pkv_idx
                    ? (pkv_idx + (size_t)hk * kv_cap) : nullptr;
                for (int idx = tid; idx < kcnt * 32; idx += 128) {
                    const int kr = idx >> 5;
                    const int lane4 = idx & 31;
                    const int d = lane4 * 4;
                    const int grp = d >> 6;
                    const int gk = k0 + kr;
                    const int kslot = (swa_win > 0) ? (gk % kv_cap) : gk;
                    const unsigned short vb = *(const unsigned short*)(Vh4 + (size_t)kslot * 64 + lane4 * 2);
                    const float vsc = __half2float(__ldg(Mh + (size_t)kslot * 6 + 2 + 2 * grp));
                    const float vmn = __half2float(__ldg(Mh + (size_t)kslot * 6 + 3 + 2 * grp));
                    float v0 = (float)(vb & 0xfu) * vsc + vmn;
                    float v1 = (float)((vb >> 4) & 0xfu) * vsc + vmn;
                    float v2 = (float)((vb >> 8) & 0xfu) * vsc + vmn;
                    float v3 = (float)((vb >> 12) & 0xfu) * vsc + vmn;
                    if (pkv_pat_h != nullptr && pkv_idx_h != nullptr) {
                        const unsigned int pid = (unsigned int)__ldg(pkv_idx_h + kslot);
                        if (pid < (unsigned int)INK_PKV_MAX_PAT) {
                            const float* pp = pkv_pat_h + (size_t)pid * 128 + d;
                            v0 += __ldg(pp + 0);
                            v1 += __ldg(pp + 1);
                            v2 += __ldg(pp + 2);
                            v3 += __ldg(pp + 3);
                        }
                    }
                    KVh[d][kr]     = __float2half_rn(v0);
                    KVh[d + 1][kr] = __float2half_rn(v1);
                    KVh[d + 2][kr] = __float2half_rn(v2);
                    KVh[d + 3][kr] = __float2half_rn(v3);
                }
            } else {
                for (int idx = tid; idx < kcnt * 32; idx += 128) {
                    const int kr = idx >> 5;
                    const int d = (idx & 31) * 4;
                    const int gk = k0 + kr;
                    const int kslot = (swa_win > 0) ? (gk % kv_cap) : gk;
                    const uint2 packed = *(const uint2*)(Vh + (size_t)kslot * kHd + d);
                    KVh[d][kr] = __ushort_as_half((unsigned short)(packed.x & 0xffffu));
                    KVh[d + 1][kr] = __ushort_as_half((unsigned short)(packed.x >> 16));
                    KVh[d + 2][kr] = __ushort_as_half((unsigned short)(packed.y & 0xffffu));
                    KVh[d + 3][kr] = __ushort_as_half((unsigned short)(packed.y >> 16));
                }
            }
            __syncthreads();

            if (tid < kBq) {
                const int qr = tid;
                float mx = kMasked;
                for (int kk = 0; kk < kcnt; ++kk) mx = fmaxf(mx, S[qr][kk]);
                const float mn = fmaxf(Mstate[qr], mx);
                const float alpha = expf(Mstate[qr] - mn);
                float sum = 0.f;
                for (int kk = 0; kk < kcnt; ++kk) {
                    const float sc = S[qr][kk];
                    const float p = (sc > -1e29f) ? expf(sc - mn) : 0.f;
                    S[qr][kk] = p;
                    sum += p;
                }
                Lstate[qr] = Lstate[qr] * alpha + sum;
                Mstate[qr] = mn;
                Alpha[qr] = alpha;
            }
            __syncthreads();

#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float al = Alpha[ty * 4 + i];
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] *= al;
            }
            if (kcnt == kBk) {
#pragma unroll
                for (int kr = 0; kr < kBk; kr += 4) {
                    float pv[4][4];
#pragma unroll
                    for (int z = 0; z < 4; ++z)
#pragma unroll
                        for (int i = 0; i < 4; ++i) pv[z][i] = S[ty * 4 + i][kr + z];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int dcol = tx + 16 * j;
                        const uint2 packed = *(const uint2*)&KVh[dcol][kr];
                        const __half2 v01 = *(__half2*)&packed.x;
                        const __half2 v23 = *(__half2*)&packed.y;
                        const float vv[4] = {__low2float(v01), __high2float(v01),
                                             __low2float(v23), __high2float(v23)};
#pragma unroll
                        for (int z = 0; z < 4; ++z)
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                                acc[i][j] = fmaf(pv[z][i], vv[z], acc[i][j]);
                    }
                }
            } else {
                for (int kr = 0; kr < kcnt; ++kr) {
                    float pv[4], vv[8];
#pragma unroll
                    for (int i = 0; i < 4; ++i) pv[i] = S[ty * 4 + i][kr];
#pragma unroll
                    for (int j = 0; j < 8; ++j) vv[j] = __half2float(KVh[tx + 16 * j][kr]);
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            acc[i][j] = fmaf(pv[i], vv[j], acc[i][j]);
                }
            }
            __syncthreads();
        }

        if (Mh && hv_rot != 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int qr = ty * 4 + i;
                const int gq = q0 + qr;
                if (gq < C) {
                    const float inv = 1.f / Lstate[qr];
#pragma unroll
                    for (int j = 0; j < 8; ++j) Qs[tx + 16 * j][qr] = acc[i][j] * inv;
                }
            }
            __syncthreads();
            for (int qr = 0; qr < kBq; ++qr) {
                const int gq = q0 + qr;
                if (gq >= C) break;
                s_had[tid] = Qs[tid][qr];
                __syncthreads();
                ink_had128_smem(s_had, tid, true);
                out[((size_t)gq * nh + h) * kHd + tid] = s_had[tid];
            }
            __syncthreads();
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int qr = ty * 4 + i;
                const int gq = q0 + qr;
                if (gq < C) {
                    const float inv = 1.f / Lstate[qr];
                    float* dst = out + ((size_t)gq * nh + h) * kHd;
#pragma unroll
                    for (int j = 0; j < 8; ++j) dst[tx + 16 * j] = acc[i][j] * inv;
                }
            }
            __syncthreads();
        }
    }
}

// ---- gated attention output (pre-Hadamard) ---------------------------------

__global__ void pf_gate_mul_kernel(const float* __restrict__ a,
                                   const float* __restrict__ gate,
                                   float* __restrict__ out, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float sig = 1.f / (1.f + expf(-gate[i]));
    out[i] = __fmul_rn(a[i], sig);
}

// ---- post-conv over a token chunk (one block per channel group x segment) --

// `out` may alias `res` but not `x_in`: other segments still read `x_in`.
__global__ void pf_conv_post_kernel(const float* __restrict__ x_in,
                                    float* __restrict__ state,
                                    const float* __restrict__ w,
                                    const float* __restrict__ res, float scale,
                                    float* __restrict__ out, int C, int n) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const int t0 = static_cast<int>(blockIdx.y) * kConvSeg;
    const int t1 = min(t0 + kConvSeg, C);
    float x0, x1, x2;
    pf_conv_history(x_in + c, state + 3 * (size_t)c, t0, C, n, x0, x1, x2);
    for (int t = t0; t < t1; ++t) {
        const size_t at = (size_t)t * n + c;
        const float x3 = x_in[at];
        const float acc = w[4 * c] * x0 + w[4 * c + 1] * x1 + w[4 * c + 2] * x2
                        + w[4 * c + 3] * x3;
        float v = (x3 + acc) * scale;
        if (res) v = __fadd_rn(v, res[at]);
        out[at] = v;
        x0 = x1; x1 = x2; x2 = x3;
    }
}

// ---- batched loop controllers ----------------------------------------------

struct PFCtrlDown {
    const float* x0[3];
    const float* x1[3];
    const __nv_bfloat16* w[3];
    float* gate[3];
};

template <typename T>
__device__ __forceinline__ T pf_sel3(T const (&a)[3], int b) {
    return b == 0 ? a[0] : (b == 1 ? a[1] : a[2]);
}

// 4-token tiled controller down projection: loads the 590 KB BF16 weight
// matrix ONCE per 4 tokens (4x less VRAM traffic) while preserving exact
// per-token RMS norm and reduction order.
__global__ void __launch_bounds__(256) pf_ctrl_down_kernel(
        PFCtrlDown ps, int x0_ts, int x1_ts, int gate_ts, int C, int n, float eps) {
    __shared__ float s_sum[32];
    __shared__ float s_buf[4][32];
    const int b = blockIdx.y;
    const int tok0 = blockIdx.z * 4;
    const int ntok = min(4, C - tok0);
    const float* __restrict__ x0_base = pf_sel3(ps.x0, b);
    const float* __restrict__ x1_base = pf_sel3(ps.x1, b);
    const __nv_bfloat16* __restrict__ w = pf_sel3(ps.w, b);
    float* __restrict__ dst_base = pf_sel3(ps.gate, b);
    const int tid = (int)threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int n4 = n >> 2;
    if (tid >= 24 && tid < 32) s_sum[tid] = 0.0f;
    float scales[4][2];
    for (int dt = 0; dt < ntok; ++dt) {
        const float* x0 = x0_base + (size_t)(tok0 + dt) * x0_ts;
        const float* x1 = x1_base + (size_t)(tok0 + dt) * x1_ts;
#pragma unroll
        for (int bx = 0; bx < 2; ++bx) {
            const float* x = bx ? x1 : x0;
            float p[3];
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int vt = tid + k * 256;
                if (vt < n4) {
                    const float4 q = __ldg(&reinterpret_cast<const float4*>(x)[vt]);
                    p[k] = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
                } else {
                    p[k] = 0.0f;
                }
            }
            __syncthreads();
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                float v = p[k];
#pragma unroll
                for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
                if (lane == 0) s_sum[wid + 8 * k] = v;
            }
            __syncthreads();
            float t = s_sum[lane];
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) t += __shfl_xor_sync(0xffffffffu, t, m);
            scales[dt][bx] = rsqrtf(__fdiv_rn(t, static_cast<float>(n)) + eps);
        }
    }
    const int r0 = blockIdx.x * 4;
    const size_t stride2 = static_cast<size_t>(n);
    const __nv_bfloat162* wbase =
        reinterpret_cast<const __nv_bfloat162*>(w) + static_cast<size_t>(r0) * stride2;
    const int half2 = n >> 1;
    float acc[4][4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[dt][r] = 0.0f;
    for (int c = tid; c < n; c += 256) {
        const bool in0 = (c < half2);
        const int c_off = in0 ? c : (c - half2);
        float wx[4], wy[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const __nv_bfloat162 tw = wbase[static_cast<size_t>(r) * stride2 + c];
            wx[r] = __bfloat162float(tw.x);
            wy[r] = __bfloat162float(tw.y);
        }
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            if (dt >= ntok) break;
            const float* src = in0 ? (x0_base + (size_t)(tok0 + dt) * x0_ts)
                                   : (x1_base + (size_t)(tok0 + dt) * x1_ts);
            const float2 raw = __ldg(&reinterpret_cast<const float2*>(src)[c_off]);
            const float sc = scales[dt][in0 ? 0 : 1];
            const float tx = __fmul_rn(sc, raw.x);
            const float ty = __fmul_rn(sc, raw.y);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[dt][r] += wx[r] * tx;
                acc[dt][r] += wy[r] * ty;
            }
        }
    }
    for (int dt = 0; dt < ntok; ++dt) {
        if (tid < 32) {
#pragma unroll
            for (int r = 0; r < 4; ++r) s_buf[r][tid] = 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float v = acc[dt][r];
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
            if (lane == 0) s_buf[r][wid] = v;
        }
        __syncthreads();
        if (wid < 4) {
            const int r = wid;
            float v = s_buf[r][lane];
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
            if (lane == 0) dst_base[(size_t)(tok0 + dt) * gate_ts + r0 + r] = v;
        }
        __syncthreads();
    }
}

struct PFCtrlGf {
    const __nv_bfloat16* wg[3];
    const __nv_bfloat16* wf[3];
    const float* y[3];
    const float* cur[3];
    const float* msg[3];
    float* dst[3];
};

// 32-token tiled gain/forget apply: buffers 32 tokens x 8 channels in shared
// memory so all 256 threads execute tanhf() in parallel (32x MUFU throughput)
// and read/write cur/msg/dst with 8-wide coalesced accesses.
__global__ void __launch_bounds__(256) pf_ctrl_gf_kernel(
        PFCtrlGf ps, int cur_ts, int msg_ts, int y_ts, int dst_ts, int n, int C) {
    __shared__ float s_g[32][8];
    __shared__ float s_f[32][8];
    const int b = blockIdx.y;
    const int w = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    const int i = blockIdx.x * 8 + w;
    const __nv_bfloat16* __restrict__ wg = pf_sel3(ps.wg, b);
    const __nv_bfloat16* __restrict__ wf = pf_sel3(ps.wf, b);
    const float* __restrict__ y = pf_sel3(ps.y, b);
    const float* __restrict__ cur = pf_sel3(ps.cur, b);
    const float* __restrict__ msg = pf_sel3(ps.msg, b);
    float* __restrict__ dst = pf_sel3(ps.dst, b);
    float wgx = 0.f, wgy = 0.f, wfx = 0.f, wfy = 0.f;
    if (i < n) {
        const __nv_bfloat162 vg = reinterpret_cast<const __nv_bfloat162*>(wg + (size_t)i * 64)[lane];
        const __nv_bfloat162 vf = reinterpret_cast<const __nv_bfloat162*>(wf + (size_t)i * 64)[lane];
        wgx = __bfloat162float(vg.x); wgy = __bfloat162float(vg.y);
        wfx = __bfloat162float(vf.x); wfy = __bfloat162float(vf.y);
    }
    const int dt_out = (int)threadIdx.x >> 3;
    const int cw = (int)threadIdx.x & 7;
    const int ci = blockIdx.x * 8 + cw;
    for (int t0 = 0; t0 < C; t0 += 32) {
        const int tcnt = min(32, C - t0);
        if (i < n) {
            for (int dt = 0; dt < tcnt; ++dt) {
                const float2 tg = __ldg(&reinterpret_cast<const float2*>(y + (size_t)(t0 + dt) * y_ts)[lane]);
                float g = wgx * tg.x + wgy * tg.y;
                float f = wfx * tg.x + wfy * tg.y;
#pragma unroll
                for (int m = 16; m > 0; m >>= 1) {
                    g += __shfl_xor_sync(0xffffffffu, g, m);
                    f += __shfl_xor_sync(0xffffffffu, f, m);
                }
                if (lane == 0) {
                    s_g[dt][w] = g;
                    s_f[dt][w] = f;
                }
            }
        }
        __syncthreads();
        if (dt_out < tcnt && ci < n) {
            const float gn = tanhf(s_g[dt_out][cw]);
            const float fg = tanhf(s_f[dt_out][cw]);
            const int t = t0 + dt_out;
            const size_t at = (size_t)t * cur_ts + ci;
            const float c = cur[at];
            const float r = __fsub_rn(c, __fmul_rn(fg, c));
            dst[(size_t)t * dst_ts + ci] = __fadd_rn(r, __fmul_rn(gn, msg[(size_t)t * msg_ts + ci]));
        }
        __syncthreads();
    }
}

// ---- batched router logits + top-k -----------------------------------------

__global__ void __launch_bounds__(256) pf_router_logits_kernel(
        const unsigned short* __restrict__ w, const float* __restrict__ x,
        float* __restrict__ logits, int nrows, int ncols2) {
    constexpr int R = 4;
    const int r0 = blockIdx.x * R;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    __shared__ float buf[R][32];
    if (tid < 32) {
#pragma unroll
        for (int r = 0; r < R; ++r) buf[r][tid] = 0.0f;
    }
    __syncthreads();
    const float2* y2 = (const float2*)(x + (size_t)t * (size_t)ncols2 * 2);
    float sum[R];
#pragma unroll
    for (int r = 0; r < R; ++r) sum[r] = 0.0f;
    const size_t stride2 = (size_t)ncols2;
    const unsigned int* base = (const unsigned int*)w + (size_t)r0 * stride2;
    for (int col2 = tid; col2 < ncols2; col2 += 256) {
        const float2 tmpy = __ldg(&y2[col2]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r0 + r < nrows) {
                const unsigned int tw = base[(size_t)r * stride2 + col2];
                sum[r] += pf_bf16_lo(tw) * tmpy.x;
                sum[r] += pf_bf16_hi(tw) * tmpy.y;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], m);
        if (lane == 0) buf[r][wid] = sum[r];
    }
    __syncthreads();
    if (wid < R) {
        const int r = wid;
        float v = buf[r][lane];
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
        if (lane == 0 && r0 + r < nrows) logits[(size_t)t * nrows + r0 + r] = v;
    }
}

__global__ void __launch_bounds__(256) pf_router_topk_kernel(
        const float* __restrict__ logits, const float* __restrict__ bias,
        float* __restrict__ out, int nrows, int k, float wscale, float wfloor) {
    __shared__ float s_prb[128];
    __shared__ float s_wv[4];
    __shared__ int s_wi[4];
    __shared__ int s_best;
    __shared__ int s_ids[16];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    if (nrows <= 0 || nrows > 128 || k <= 0 || k > 8) return;
    float sel = -INFINITY;
    if (tid < 128) {
        float p = 0.0f;
        if (tid < nrows) {
            const float l = logits[(size_t)t * nrows + tid];
            p = 1.0f / (1.0f + expf(-l));
            sel = p + bias[tid];
        }
        s_prb[tid] = p;
    }
    __syncthreads();
    for (int j = 0; j < k; ++j) {
        if (tid < 128) {
            float bv = sel;
            int bi = tid;
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, m);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; }
        }
        __syncthreads();
        if (tid == 0) {
            float bv = s_wv[0];
            int bi = s_wi[0];
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (s_wv[w] > bv || (s_wv[w] == bv && s_wi[w] < bi)) {
                    bv = s_wv[w]; bi = s_wi[w];
                }
            }
            s_best = bi;
            s_ids[j] = bi;
        }
        __syncthreads();
        if (tid == s_best) sel = -INFINITY;
    }
    if (tid == 0) {
        float wsum = 0.0f;
        for (int j = 0; j < k; ++j) wsum += s_prb[s_ids[j]];
        if (wsum < wfloor) wsum = wfloor;
        const float inv = wscale / wsum;
        float* o = out + (size_t)t * 16;
        for (int j = 0; j < k; ++j) {
            o[j] = s_prb[s_ids[j]] * inv;
            o[k + j] = __int_as_float(s_ids[j]);
        }
    }
}

// ---- MoE prefill helpers ---------------------------------------------------

__global__ void pf_gather_kernel(const float* __restrict__ src,
                                 const int* __restrict__ pair_map,
                                 float* __restrict__ dst, int rows, int n) {
    const int row = blockIdx.y;
    if (row >= rows) return;
    const int p = pair_map[row];
    const int n4 = n >> 2;
    if (p < 0) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
            reinterpret_cast<float4*>(dst + (size_t)row * n)[i] =
                make_float4(0.f, 0.f, 0.f, 0.f);
        }
        return;
    }
    const int tok = p >> 3;
    const float4* s4 = reinterpret_cast<const float4*>(src + (size_t)tok * n);
    float4* d4 = reinterpret_cast<float4*>(dst + (size_t)row * n);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        d4[i] = s4[i];
    }
}

constexpr float PF_INV_SQRT128 = 0.08838834764831845f;

__device__ __forceinline__ void pf_had128_warp(float* __restrict__ v, int ebase) {
#pragma unroll
    for (int s = 1; s < 4; s <<= 1) {
        float u[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            u[i] = (i & s) ? __fsub_rn(v[i ^ s], v[i]) : __fadd_rn(v[i], v[i ^ s]);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = u[i];
    }
#pragma unroll
    for (int s = 4; s < 128; s <<= 1) {
        const int mask = s >> 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = ((ebase + i) & s) ? __fsub_rn(o, v[i]) : __fadd_rn(v[i], o);
        }
    }
}

__global__ void pf_wsum_kernel(const float* __restrict__ dn,
                               const float* __restrict__ route,
                               float* __restrict__ out, int ncols) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncols) return;
    // Accumulate the 8 routed experts in ascending expert id order so a chunk
    // produces the same bits as macro-block prefill, which visits one expert
    // at a time in that order.
    const float* r = route + (size_t)t * 16;
    int ord[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) ord[s] = s;
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        const int key = ord[i];
        const int kid = __float_as_int(r[8 + key]);
        int j = i;
        while (j > 0 && __float_as_int(r[8 + ord[j - 1]]) > kid) {
            ord[j] = ord[j - 1];
            --j;
        }
        ord[j] = key;
    }
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int s = ord[i];
        acc += r[s] * dn[((size_t)t * 8 + s) * ncols + c];
    }
    out[(size_t)t * ncols + c] = acc;
}

// ---- grouped exact-FP32 chunk MoE ------------------------------------------

__global__ void __launch_bounds__(128) pf_had_in_rows_kernel(
        const float* __restrict__ x, float* __restrict__ xh,
        const unsigned long long* __restrict__ suh_rows, int k) {
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int seg = blockIdx.x * 4 + (int)(threadIdx.x >> 5);
    if (seg * 128 >= k) return;
    const unsigned short* __restrict__ suh =
        (const unsigned short*)suh_rows[row];
    const int e = seg * 128 + lane * 4;
    const size_t at = (size_t)row * k + e;
    const float4 in = *reinterpret_cast<const float4*>(x + at);
    const uint2 w = *reinterpret_cast<const uint2*>(suh + e);
    float v[4] = {
        __fmul_rn(in.x, __half2float(__ushort_as_half(w.x & 0xffffu))),
        __fmul_rn(in.y, __half2float(__ushort_as_half(w.x >> 16))),
        __fmul_rn(in.z, __half2float(__ushort_as_half(w.y & 0xffffu))),
        __fmul_rn(in.w, __half2float(__ushort_as_half(w.y >> 16))),
    };
    pf_had128_warp(v, lane * 4);
    *reinterpret_cast<float4*>(xh + at) = make_float4(
        __fmul_rn(v[0], PF_INV_SQRT128), __fmul_rn(v[1], PF_INV_SQRT128),
        __fmul_rn(v[2], PF_INV_SQRT128), __fmul_rn(v[3], PF_INV_SQRT128));
}

__global__ void __launch_bounds__(128) pf_epilogue_gu_kernel(
        const float* __restrict__ tg, const float* __restrict__ tu,
        float* __restrict__ hid, const unsigned long long* __restrict__ svhg_rows,
        const unsigned long long* __restrict__ svhu_rows, int n, float beta,
        float lin_beta) {
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int seg = blockIdx.x * 4 + wid;
    if (seg >= n / 128) return;
    const int e0 = seg * 128 + lane * 4;
    const size_t at = (size_t)row * n + e0;
    const float4 gv = *reinterpret_cast<const float4*>(tg + at);
    const float4 uv = *reinterpret_cast<const float4*>(tu + at);
    float g[4] = {gv.x, gv.y, gv.z, gv.w};
    float u[4] = {uv.x, uv.y, uv.z, uv.w};
    pf_had128_warp(g, lane * 4);
    pf_had128_warp(u, lane * 4);
    const unsigned short* sg = (const unsigned short*)svhg_rows[row];
    const unsigned short* su = (const unsigned short*)svhu_rows[row];
    const uint2 wg = *reinterpret_cast<const uint2*>(sg + e0);
    const uint2 wu = *reinterpret_cast<const uint2*>(su + e0);
    const float gs[4] = {
        __half2float(__ushort_as_half((unsigned short)(wg.x & 0xffffu))),
        __half2float(__ushort_as_half((unsigned short)(wg.x >> 16))),
        __half2float(__ushort_as_half((unsigned short)(wg.y & 0xffffu))),
        __half2float(__ushort_as_half((unsigned short)(wg.y >> 16))),
    };
    const float us[4] = {
        __half2float(__ushort_as_half((unsigned short)(wu.x & 0xffffu))),
        __half2float(__ushort_as_half((unsigned short)(wu.x >> 16))),
        __half2float(__ushort_as_half((unsigned short)(wu.y & 0xffffu))),
        __half2float(__ushort_as_half((unsigned short)(wu.y >> 16))),
    };
    float out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gate = __fmul_rn(__fmul_rn(g[i], PF_INV_SQRT128), gs[i]);
        const float up = __fmul_rn(__fmul_rn(u[i], PF_INV_SQRT128), us[i]);
        const float a = (beta * tanhf(gate / beta)) / (1.f + expf(-gate));
        const float b = lin_beta * tanhf(up / lin_beta);
        out[i] = a * b;
    }
    *reinterpret_cast<float4*>(hid + at) = make_float4(out[0], out[1], out[2], out[3]);
}

// Fused gate_mul + had_in_pf for wo prefill projection: eliminates the
// intermediate q_proj global buffer write/read (144 MB/chunk) and 48 launches.
__global__ void __launch_bounds__(128) pf_had_in_gated_kernel(
        const float* __restrict__ a, const float* __restrict__ gate,
        const uint16_t* __restrict__ suh, float* __restrict__ xh, int m, int k) {
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int seg = blockIdx.x * 4 + (int)(threadIdx.x >> 5);
    if (row >= m || seg * 128 >= k) return;
    const int e = seg * 128 + lane * 4;
    const size_t at = (size_t)row * k + e;
    const float4 av = *reinterpret_cast<const float4*>(a + at);
    const float4 gv = *reinterpret_cast<const float4*>(gate + at);
    const uint2 w = *reinterpret_cast<const uint2*>(suh + e);
    const float ga[4] = {
        __fmul_rn(av.x, 1.f / (1.f + expf(-gv.x))),
        __fmul_rn(av.y, 1.f / (1.f + expf(-gv.y))),
        __fmul_rn(av.z, 1.f / (1.f + expf(-gv.z))),
        __fmul_rn(av.w, 1.f / (1.f + expf(-gv.w))),
    };
    float v[4] = {
        __fmul_rn(ga[0], __half2float(__ushort_as_half(static_cast<uint16_t>(w.x & 0xffffu)))),
        __fmul_rn(ga[1], __half2float(__ushort_as_half(static_cast<uint16_t>(w.x >> 16)))),
        __fmul_rn(ga[2], __half2float(__ushort_as_half(static_cast<uint16_t>(w.y & 0xffffu)))),
        __fmul_rn(ga[3], __half2float(__ushort_as_half(static_cast<uint16_t>(w.y >> 16)))),
    };
    pf_had128_warp(v, lane * 4);
    *reinterpret_cast<float4*>(xh + at) = make_float4(
        __fmul_rn(v[0], PF_INV_SQRT128), __fmul_rn(v[1], PF_INV_SQRT128),
        __fmul_rn(v[2], PF_INV_SQRT128), __fmul_rn(v[3], PF_INV_SQRT128));
}

// Fused gate/up had_out + SiTU + down had_in for chunked MoE waves: eliminates
// ch.hid_rows global R/W (~200 MB/chunk) and ~336 launches/chunk.
__global__ void __launch_bounds__(128) pf_epilogue_gu_had_in_kernel(
        const float* __restrict__ tg, const float* __restrict__ tu,
        float* __restrict__ xh, const unsigned long long* __restrict__ svhg_rows,
        const unsigned long long* __restrict__ svhu_rows,
        const unsigned long long* __restrict__ suhd_rows, int n, float beta,
        float lin_beta) {
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int seg = blockIdx.x * 4 + wid;
    if (seg >= n / 128) return;
    const int e0 = seg * 128 + lane * 4;
    const size_t at = (size_t)row * n + e0;
    const float4 gv = *reinterpret_cast<const float4*>(tg + at);
    const float4 uv = *reinterpret_cast<const float4*>(tu + at);
    float g[4] = {gv.x, gv.y, gv.z, gv.w};
    float u[4] = {uv.x, uv.y, uv.z, uv.w};
    pf_had128_warp(g, lane * 4);
    pf_had128_warp(u, lane * 4);
    const unsigned short* sg = (const unsigned short*)svhg_rows[row];
    const unsigned short* su = (const unsigned short*)svhu_rows[row];
    const unsigned short* sd = (const unsigned short*)suhd_rows[row];
    const uint2 wg = *reinterpret_cast<const uint2*>(sg + e0);
    const uint2 wu = *reinterpret_cast<const uint2*>(su + e0);
    const uint2 wd = *reinterpret_cast<const uint2*>(sd + e0);
    const float gs[4] = {
        __half2float(__ushort_as_half((unsigned short)(wg.x & 0xffffu))),
        __half2float(__ushort_as_half((unsigned short)(wg.x >> 16))),
        __half2float(__ushort_as_half((unsigned short)(wg.y & 0xffffu))),
        __half2float(__ushort_as_half((unsigned short)(wg.y >> 16))),
    };
    const float us[4] = {
        __half2float(__ushort_as_half((unsigned short)(wu.x & 0xffffu))),
        __half2float(__ushort_as_half((unsigned short)(wu.x >> 16))),
        __half2float(__ushort_as_half((unsigned short)(wu.y & 0xffffu))),
        __half2float(__ushort_as_half((unsigned short)(wu.y >> 16))),
    };
    const float ds[4] = {
        __half2float(__ushort_as_half((unsigned short)(wd.x & 0xffffu))),
        __half2float(__ushort_as_half((unsigned short)(wd.x >> 16))),
        __half2float(__ushort_as_half((unsigned short)(wd.y & 0xffffu))),
        __half2float(__ushort_as_half((unsigned short)(wd.y >> 16))),
    };
    float out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gate = __fmul_rn(__fmul_rn(g[i], PF_INV_SQRT128), gs[i]);
        const float up = __fmul_rn(__fmul_rn(u[i], PF_INV_SQRT128), us[i]);
        const float a = (beta * tanhf(gate / beta)) / (1.f + expf(-gate));
        const float b = lin_beta * tanhf(up / lin_beta);
        out[i] = __fmul_rn(a * b, ds[i]);
    }
    pf_had128_warp(out, lane * 4);
    *reinterpret_cast<float4*>(xh + at) = make_float4(
        __fmul_rn(out[0], PF_INV_SQRT128), __fmul_rn(out[1], PF_INV_SQRT128),
        __fmul_rn(out[2], PF_INV_SQRT128), __fmul_rn(out[3], PF_INV_SQRT128));
}

__global__ void __launch_bounds__(128) pf_had_out_scatter_rows_kernel(
        const float* __restrict__ tmat,
        const unsigned long long* __restrict__ svh_rows,
        const int* __restrict__ pair_map, float* __restrict__ y, int n) {
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int seg = blockIdx.x * 4 + wid;
    if (seg >= n / 128) return;
    const int pair = pair_map[row];
    if (pair < 0) return;
    const int e0 = seg * 128 + lane * 4;
    const float4 tv = *reinterpret_cast<const float4*>(tmat + (size_t)row * n + e0);
    float v[4] = {tv.x, tv.y, tv.z, tv.w};
    pf_had128_warp(v, lane * 4);
    const unsigned short* svh = (const unsigned short*)svh_rows[row];
    const uint2 sv = *reinterpret_cast<const uint2*>(svh + e0);
    *reinterpret_cast<float4*>(y + (size_t)pair * n + e0) = make_float4(
        __fmul_rn(__fmul_rn(v[0], PF_INV_SQRT128),
                  __half2float(__ushort_as_half(static_cast<uint16_t>(sv.x & 0xffffu)))),
        __fmul_rn(__fmul_rn(v[1], PF_INV_SQRT128),
                  __half2float(__ushort_as_half(static_cast<uint16_t>(sv.x >> 16)))),
        __fmul_rn(__fmul_rn(v[2], PF_INV_SQRT128),
                  __half2float(__ushort_as_half(static_cast<uint16_t>(sv.y & 0xffffu)))),
        __fmul_rn(__fmul_rn(v[3], PF_INV_SQRT128),
                  __half2float(__ushort_as_half(static_cast<uint16_t>(sv.y >> 16)))));
}
// Grouped stream-decode GEMV: one launch covers every (expert, NC-row)
// group in the wave via grid.z, with a rate-specialized kernel so the decode
// core keeps its accumulators in registers (no dynamic-rate stack frame).
struct PFGemvGroup {
    unsigned long long trel;
    unsigned long long xh;
    unsigned long long t;
    unsigned int ka;
    unsigned int halfk;
};

template <int NC, int CH, int KA, int H>
__global__ void __launch_bounds__(256, NC == 4 ? 4 : 2) pf_group_gemv_rate(
        const PFGemvGroup* __restrict__ groups, int tk, int tn) {
    const PFGemvGroup grp = groups[blockIdx.z];
    exl3::sgemv::gemv_s_body<NC, KA, H>(
        (const uint32_t*)grp.trel, (const float*)grp.xh, (float*)grp.t, tk, tn,
        KA, H);
}

// NC-token CH2 stream-decode core: decodes each lane's 8 windows once per
// k-row with the tuned CH2 schedule (compile-time TN stride, shfl W1 on the
// paired paths) and accumulates NC token rows from shared x staging.
template <int KA, int H, int NC, int CH, int TN>
__device__ __forceinline__ void pf_ch2_chunk(
        const uint32_t* __restrict__ tb, int tn_i, int c, int rows,
        const float* __restrict__ xs, float (&a0)[NC], float (&a1)[NC]) {
    constexpr int NW = 8 * KA + 4 * H;
    const int t = static_cast<int>(threadIdx.x) & 31;
    constexpr int R = 32 * NW;
    int B = (H ? (8 * t + 1) * KA + ((8 * t + 1) >> 1) : (8 * t + 1) * KA) - 16;
    if (B < 0) B += R;
    const int w0 = B >> 5, o = B & 31;
    const int w1 = (w0 + 1 == NW) ? 0 : w0 + 1;
    const int w2 = (w1 + 1 == NW) ? 0 : w1 + 1;
    const size_t stride = static_cast<size_t>(TN) * NW;
    const uint32_t* p = tb + static_cast<size_t>(tn_i) * NW;
#define PF_SG_D(j) ((j) * KA + H * (((j) + 1) >> 1))
#define PF_CH2_ACCUM() do { \
        float f[8]; \
        _Pragma("unroll") \
        for (int j = 0; j < 8; ++j) f[j] = exl3ch2::ch2_bs_f32(pp[j]); \
        _Pragma("unroll") \
        for (int tt = 0; tt < NC; ++tt) { \
            const float4 xv = *reinterpret_cast<const float4*>(&xs[tt * CH * 16 + kb]); \
            a0[tt] = fmaf(xv.x, f[0], a0[tt]); a0[tt] = fmaf(xv.y, f[1], a0[tt]); \
            a0[tt] = fmaf(xv.z, f[2], a0[tt]); a0[tt] = fmaf(xv.w, f[3], a0[tt]); \
            a1[tt] = fmaf(xv.x, f[4], a1[tt]); a1[tt] = fmaf(xv.y, f[5], a1[tt]); \
            a1[tt] = fmaf(xv.z, f[6], a1[tt]); a1[tt] = fmaf(xv.w, f[7], a1[tt]); \
        } \
    } while (0)
    constexpr bool TOP32 = (7 * KA + 4 * H) < 16;
    const int tk_lo = c;
    const int tk_hi = c + rows;
    if constexpr (TOP32) {
        if constexpr (KA == 2 && H == 0) {
            const int shfl_w1 = (t + 2) & 31;
            const uint32_t sel37 = (o == 2) ? 0x2110u : 0x0776u;
            const uint32_t* rp0 = p + static_cast<size_t>(tk_lo) * stride + w0;
            const uint32_t* rp1 = p + static_cast<size_t>(tk_lo) * stride + w1;
#pragma unroll 4
            for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride, rp1 += stride) {
                const int kb = (a - tk_lo) * 16 + (t & 3) * 4;
                const uint32_t W0 = __ldg(rp0);
                const uint32_t W1 = __shfl_sync(0xffffffffu, W0, shfl_w1);
                const uint32_t hi = __funnelshift_l(W1, W0, o);
                uint32_t pp[8];
                const uint32_t p37 = __byte_perm(W0, W1, sel37);
                pp[0] = exl3ch2::ch2_mul16_hi(hi);
                pp[1] = exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, PF_SG_D(1)));
                pp[2] = exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, PF_SG_D(2)));
                pp[3] = exl3ch2::ch2_mul16_hi(p37);
                pp[4] = exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, PF_SG_D(4)));
                pp[5] = exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, PF_SG_D(5)));
                pp[6] = exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, PF_SG_D(6)));
                pp[7] = exl3ch2::ch2_mul16_lo(p37);
                PF_CH2_ACCUM();
            }
        } else {
            const int shfl_w1 = ((t & 7) == 1 ? t + 1 : t + 3) & 31;
            const uint32_t* rp0 = p + static_cast<size_t>(tk_lo) * stride + w0;
            const uint32_t* rp1 = p + static_cast<size_t>(tk_lo) * stride + w1;
#pragma unroll 4
            for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride, rp1 += stride) {
                const int kb = (a - tk_lo) * 16 + (t & 3) * 4;
                const uint32_t W0 = __ldg(rp0);
                const uint32_t W1 = __shfl_sync(0xffffffffu, W0, shfl_w1);
                const uint32_t hi = __funnelshift_l(W1, W0, o);
                uint32_t pp[8];
                pp[0] = exl3ch2::ch2_mul16_hi(hi);
                pp[1] = exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, PF_SG_D(1)));
                pp[2] = exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, PF_SG_D(2)));
                pp[3] = exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, PF_SG_D(3)));
                pp[4] = exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, PF_SG_D(4)));
                pp[5] = exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, PF_SG_D(5)));
                pp[6] = exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, PF_SG_D(6)));
                pp[7] = exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, PF_SG_D(7)));
                PF_CH2_ACCUM();
            }
        }
    } else if constexpr (KA == 4 && H == 0) {
        const uint32_t* rp0 = p + static_cast<size_t>(tk_lo) * stride + w0;
        const uint32_t* rp1 = p + static_cast<size_t>(tk_lo) * stride + w1;
#pragma unroll 4
        for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride, rp1 += stride) {
            const int kb = (a - tk_lo) * 16 + (t & 3) * 4;
            const uint32_t W0 = __ldg(rp0);
            const uint32_t W1 = __shfl_sync(0xffffffffu, W0, (t + 1) & 31);
            const uint32_t u04 = __funnelshift_l(W1, W0, 20);
            const uint32_t u26 = __funnelshift_l(W1, W0, 28);
            const uint32_t p15 = __byte_perm(W0, W1, 0x0765u);
            uint32_t pp[8];
            pp[0] = exl3ch2::ch2_mul16_hi(u04);
            pp[1] = exl3ch2::ch2_mul16_hi(p15);
            pp[2] = exl3ch2::ch2_mul16_hi(u26);
            pp[3] = exl3ch2::ch2_mul16_hi(W1);
            pp[4] = exl3ch2::ch2_mul16_lo(u04);
            pp[5] = exl3ch2::ch2_mul16_lo(p15);
            pp[6] = exl3ch2::ch2_mul16_lo(u26);
            pp[7] = exl3ch2::ch2_mul16_lo(W1);
            PF_CH2_ACCUM();
        }
    } else {
        constexpr bool NEEDS_W2 = (KA == 3 && H == 1);
        const uint32_t* rp0 = p + static_cast<size_t>(tk_lo) * stride + w0;
        const uint32_t* rp1 = p + static_cast<size_t>(tk_lo) * stride + w1;
        const uint32_t* rp2 = p + static_cast<size_t>(tk_lo) * stride + w2;
#pragma unroll 4
        for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride, rp1 += stride, rp2 += stride) {
            const int kb = (a - tk_lo) * 16 + (t & 3) * 4;
            const uint32_t W0 = __ldg(rp0);
            const uint32_t W1 = __shfl_sync(0xffffffffu, W0, exl3ch2::ch2_generic_donor<KA, H>(t, 1));
            const uint32_t W2 = NEEDS_W2
                ? __shfl_sync(0xffffffffu, W0, exl3ch2::ch2_generic_donor<KA, H>(t, 2))
                : W1;
            (void)rp2;
            const uint32_t hi = __funnelshift_l(W1, W0, o), lo = __funnelshift_l(W2, W1, o);
            uint32_t pp[8];
            pp[0] = exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<PF_SG_D(0)>(hi, lo));
            pp[1] = exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<PF_SG_D(1)>(hi, lo));
            pp[2] = exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<PF_SG_D(2)>(hi, lo));
            pp[3] = exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<PF_SG_D(3)>(hi, lo));
            pp[4] = exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<PF_SG_D(4)>(hi, lo));
            pp[5] = exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<PF_SG_D(5)>(hi, lo));
            pp[6] = exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<PF_SG_D(6)>(hi, lo));
            pp[7] = exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<PF_SG_D(7)>(hi, lo));
            PF_CH2_ACCUM();
        }
    }
#undef PF_CH2_ACCUM
#undef PF_SG_D
}

template <int NC, int KA, int H, int TN>
__device__ __forceinline__ void pf_group_ch2_body(
        const PFGemvGroup* __restrict__ groups, int tk, int tn) {
    // NC=8 stages half the k-chunk so three blocks fit each SM's shared
    // memory alongside the register-capped launch_bounds target, leaving the
    // rest of the unified 96 KiB L1/shared pool as cache.
    constexpr int CH = (NC == 8 ? 32 : 64);
    const PFGemvGroup grp = groups[blockIdx.z];
    const uint32_t* __restrict__ trel = (const uint32_t*)grp.trel;
    const float* __restrict__ xh = (const float*)grp.xh;
    float* __restrict__ t = (float*)grp.t;
    extern __shared__ __align__(16) float xs[];
    __shared__ float red[8 * NC];
    const int tid = threadIdx.x;
    const int n = TN * 16;
    const int tn_i = blockIdx.x * 8 + (tid >> 5);
    const bool live = tn_i < tn;
    float sx[NC];
    float a0[NC];
    float a1[NC];
#pragma unroll
    for (int tt = 0; tt < NC; ++tt) {
        sx[tt] = 0.f;
        a0[tt] = 0.f;
        a1[tt] = 0.f;
    }
    for (int c = 0; c < tk; c += CH) {
        const int rows = min(CH, tk - c);
        const int span = rows * 16;
#pragma unroll
        for (int tt = 0; tt < NC; ++tt) {
            const float* xrow = xh + static_cast<size_t>(tt) * tk * 16 + static_cast<size_t>(c) * 16;
            for (int e = tid; e < span; e += 256) {
                const float v = xrow[e];
                sx[tt] += v;
                const int r = e & 15;
                const int slot = ((r & 7) >> 1) * 4 + (r & 1) + ((r & 8) ? 2 : 0);
                xs[tt * CH * 16 + (e & ~15) + slot] = v;
            }
        }
        const bool last = c + CH >= tk;
        if (last) {
#pragma unroll
            for (int tt = 0; tt < NC; ++tt) {
                float s = sx[tt];
#pragma unroll
                for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                if ((tid & 31) == 0) red[(tid >> 5) * NC + tt] = s;
            }
        }
        __syncthreads();
        if (live) pf_ch2_chunk<KA, H, NC, CH, TN>(trel, tn_i, c, rows, xs, a0, a1);
        if (!last) __syncthreads();
    }
#pragma unroll
    for (int tt = 0; tt < NC; ++tt) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += red[i * NC + tt];
        sx[tt] = s;
    }
    const int lane = tid & 31;
#pragma unroll
    for (int tt = 0; tt < NC; ++tt) {
        a0[tt] += __shfl_xor_sync(0xffffffffu, a0[tt], 1);
        a1[tt] += __shfl_xor_sync(0xffffffffu, a1[tt], 1);
        a0[tt] += __shfl_xor_sync(0xffffffffu, a0[tt], 2);
        a1[tt] += __shfl_xor_sync(0xffffffffu, a1[tt], 2);
    }
    if (live && (lane & 3) == 0) {
        float kinv, koff;
        exl3::affine_consts(kinv, koff);
        float* dst = t + static_cast<size_t>(tn_i) * 16 + static_cast<size_t>(lane >> 2);
#pragma unroll
        for (int tt = 0; tt < NC; ++tt) {
            dst[static_cast<size_t>(tt) * n] = fmaf(kinv, a0[tt], koff * sx[tt]);
            dst[static_cast<size_t>(tt) * n + 8] = fmaf(kinv, a1[tt], koff * sx[tt]);
        }
    }
}

template <int NC, int KA, int H, int TN>
__global__ void __launch_bounds__(256, NC == 4 ? 4 : (NC == 8 ? 3 : 2)) pf_group_ch2_kernel(
        const PFGemvGroup* __restrict__ groups, int tk, int tn) {
    pf_group_ch2_body<NC, KA, H, TN>(groups, tk, tn);
}

template <int NC, int CH>
static void launch_group_rate(const PFGemvGroup* g, int n_groups, int tk, int tn,
                              int kk, cudaStream_t st) {
    const dim3 grid((unsigned)((tn + 7) / 8), 1u, (unsigned)n_groups);
    // gemv_s_body chunks NC >= 3 at 32 k-rows regardless of the CH label.
    constexpr int eff_ch = (NC >= 3) ? 32 : CH;
    constexpr int smem = eff_ch * 16 * exl3::sgemv::sgemv_xpad(NC);
    switch (kk) {
        case 3: pf_group_gemv_rate<NC, CH, 1, 1><<<grid, 256, smem, st>>>(g, tk, tn); break;
        case 4: pf_group_gemv_rate<NC, CH, 2, 0><<<grid, 256, smem, st>>>(g, tk, tn); break;
        case 5: pf_group_gemv_rate<NC, CH, 2, 1><<<grid, 256, smem, st>>>(g, tk, tn); break;
        case 6: pf_group_gemv_rate<NC, CH, 3, 0><<<grid, 256, smem, st>>>(g, tk, tn); break;
        case 7: pf_group_gemv_rate<NC, CH, 3, 1><<<grid, 256, smem, st>>>(g, tk, tn); break;
        case 8: pf_group_gemv_rate<NC, CH, 4, 0><<<grid, 256, smem, st>>>(g, tk, tn); break;
        default: break;
    }
}
template <int NC>
static void launch_group_ch2_tn(const PFGemvGroup* g, int n_groups, int tk, int tn,
                                int kk, cudaStream_t st) {
    const dim3 grid((unsigned)((tn + 7) / 8), 1u, (unsigned)n_groups);
    constexpr int smem = NC * (NC == 8 ? 32 : 64) * 16 * 4;
    const bool tn72 = tn == 72;
    if (tn72) {
        switch (kk) {
            case 3: pf_group_ch2_kernel<NC, 1, 1, 72><<<grid, 256, smem, st>>>(g, tk, tn); break;
            case 4: pf_group_ch2_kernel<NC, 2, 0, 72><<<grid, 256, smem, st>>>(g, tk, tn); break;
            case 5: pf_group_ch2_kernel<NC, 2, 1, 72><<<grid, 256, smem, st>>>(g, tk, tn); break;
            case 6: pf_group_ch2_kernel<NC, 3, 0, 72><<<grid, 256, smem, st>>>(g, tk, tn); break;
            case 7: pf_group_ch2_kernel<NC, 3, 1, 72><<<grid, 256, smem, st>>>(g, tk, tn); break;
            case 8: pf_group_ch2_kernel<NC, 4, 0, 72><<<grid, 256, smem, st>>>(g, tk, tn); break;
            default: break;
        }
    } else {
        switch (kk) {
            case 3: pf_group_ch2_kernel<NC, 1, 1, 144><<<grid, 256, smem, st>>>(g, tk, tn); break;
            case 4: pf_group_ch2_kernel<NC, 2, 0, 144><<<grid, 256, smem, st>>>(g, tk, tn); break;
            case 5: pf_group_ch2_kernel<NC, 2, 1, 144><<<grid, 256, smem, st>>>(g, tk, tn); break;
            case 6: pf_group_ch2_kernel<NC, 3, 0, 144><<<grid, 256, smem, st>>>(g, tk, tn); break;
            case 7: pf_group_ch2_kernel<NC, 3, 1, 144><<<grid, 256, smem, st>>>(g, tk, tn); break;
            case 8: pf_group_ch2_kernel<NC, 4, 0, 144><<<grid, 256, smem, st>>>(g, tk, tn); break;
            default: break;
        }
    }
}
}  // namespace

extern "C" {

void inkwell_prefill_mix(const float* bank, const float* cur, const float* bout,
                         const int* slots, int nslots, int extra_kind,
                         const float* q, int qcols,
                         float* out0, float* out1, float* out2, float* out3,
                         int out_tstride, int C, int embd, float scale, void* stream) {
    PFMixSlots sl{};
    for (int i = 0; i < nslots && i < 8; ++i) sl.slot[i] = slots[i];
    const size_t smem = ((size_t)qcols * embd + 9 + 36) * sizeof(float);
    pf_mix_kernel<<<dim3((unsigned)C), 256, smem, (cudaStream_t)stream>>>(
        bank, cur, bout, sl, nslots, extra_kind, q, qcols,
        out0, out1, out2, out3, out_tstride, C, embd, scale);
}

void inkwell_prefill_rmsnorm_mul(const float* x0, const float* x1, const float* x2,
                                 const float* w0, const float* w1, const float* w2,
                                 float* o0, float* o1, float* o2,
                                 int rows_per_token, int C, int n, float eps, void* stream) {
    PFRms3 p{};
    const float* xs[3] = {x0, x1, x2};
    const float* ws[3] = {w0, w1, w2};
    float* os[3] = {o0, o1, o2};
    for (int i = 0; i < 3; ++i) { p.x[i] = xs[i]; p.w[i] = ws[i]; p.o[i] = os[i]; }
    const int rows = rows_per_token * C;
    pf_rmsnorm_mul_kernel<<<dim3((unsigned)rows), 1024, 0, (cudaStream_t)stream>>>(
        p, rows_per_token, n, eps);
}

void inkwell_prefill_kv_sconv(const void* wk, const void* wv,
                              const float* xk, const float* xv,
                              float* dyn, int C, int nrows, int ncols2, void* stream) {
    pf_kv_sconv_kernel<<<dim3((unsigned)nrows, 2, (unsigned)C), 256, 0,
                         (cudaStream_t)stream>>>(
        (const unsigned short*)wk, (const unsigned short*)wv, xk, xv, dyn, nrows, ncols2);
}

void inkwell_pf_k8v4_pkv_mine(const float* vproj, const float* dynkv,
                              const float* vw, const float* state,
                              float* pkv_pat, int* pkv_npat,
                              int C, float conv_scale, int hd, int hkv,
                              void* stream) {
    if (C < INK_PKV_MAX_PAT || hd != 128 || hkv <= 0) return;
    pf_k8v4_pkv_mine_kernel<<<dim3((unsigned)hkv), 128, 0, (cudaStream_t)stream>>>(
        vproj, dynkv, vw, state, pkv_pat, pkv_npat, C, conv_scale, hd, hkv);
}

void inkwell_prefill_kv_conv(const float* kproj, const float* vproj,
                             const float* dynkv, const float* kw, const float* vw,
                             float* state, void* kdst, void* vdst, void* mdst, int cap, int pos0,
                             int C, int wrap, float conv_scale, float qk_thr, int hd, int hkv,
                             int hk_rot, int hv_rot, const float* pkv_pat,
                             unsigned char* pkv_idx, const int* pkv_npat,
                             void* stream) {
    pf_kv_conv_kernel<<<dim3((unsigned)hkv, 2, (unsigned)pf_conv_segs(C)), 256, 0,
                        (cudaStream_t)stream>>>(
        kproj, vproj, dynkv, kw, vw, state, kdst, vdst, (__half*)mdst,
        cap, pos0, C, wrap, conv_scale, qk_thr, hd, hkv,
        hk_rot, hv_rot, pkv_pat, pkv_idx, pkv_npat);
}

void inkwell_prefill_qrbias(float* qproj, const float* rproj, const float* in0,
                            const float* q_clip, const float* r_clip,
                            const void* sink_w, const void* rel_bias,
                            const float* tau, int full, float* bias,
                            float qk_thr, float rel_thr, int C, void* stream) {
    pf_qrbias_kernel<<<dim3((unsigned)C, 24), 256, 0, (cudaStream_t)stream>>>(
        qproj, rproj, in0, q_clip, r_clip, (const unsigned short*)sink_w,
        (const unsigned short*)rel_bias, tau, full, bias, qk_thr, rel_thr);
}

// 64x64-tiled variant and v8 dp4a cubin launcher for wide chunks.
int inkwell_attn_v8_launch(const void* k, const void* v, const float* q,
                           const float* bias, float* out, int C, int pos0,
                           int nh, int kv_cap, int swa_win, float scale,
                           void* stream);
void inkwell_prefill_attn_wide_fp32(const void* k, const void* v, const float* q,
                                    const float* bias, float* out, int C, int pos0,
                                    int nh, int kv_cap, int swa_win, float scale,
                                    void* stream);

void inkwell_prefill_attn(const void* k, const void* v, const void* meta, const float* q,
                          const float* bias, float* out, int C, int pos0,
                          int nh, int n_kv_head, int kv_cap, int swa_win,
                          float scale, int hk_rot, int hv_rot,
                          const float* pkv_pat, const unsigned char* pkv_idx,
                          void* stream) {
    if (C <= 0 || n_kv_head <= 0) return;
    if (meta != nullptr && nh == n_kv_head * 3) {
        ink_k8v4_flash::launch(
            k, v, (const __half*)meta, q, bias, out, C, pos0, nh, n_kv_head,
            kv_cap, swa_win, scale, hk_rot, hv_rot, pkv_pat, pkv_idx,
            (cudaStream_t)stream);
        return;
    }
    if (C >= 16) {
        if (inkwell_attn_v8_launch(k, v, q, bias, out, C, pos0, nh, kv_cap, swa_win, scale, stream)) {
            return;
        }
        if (swa_win <= 0 || pos0 + C <= kv_cap) {
            inkwell_prefill_attn_wide_fp32(k, v, q, bias, out, C, pos0, nh, kv_cap, swa_win, scale, stream);
            return;
        }
    }
    const dim3 g((unsigned)n_kv_head, (unsigned)((C + kBq - 1) / kBq));
    pf_attn_kernel<<<g, 128, 0, (cudaStream_t)stream>>>(
        k, v, (const __half*)meta, q, bias, out, C, pos0, nh, kv_cap,
        swa_win, scale, hk_rot, hv_rot, pkv_pat, pkv_idx);
}

void inkwell_prefill_had_in_gated(const float* a, const float* gate,
                                  const void* suh, float* xh, int m, int k,
                                  void* stream) {
    const dim3 grid((unsigned)((k + 511) / 512), (unsigned)m);
    pf_had_in_gated_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        a, gate, (const uint16_t*)suh, xh, m, k);
}

void inkwell_prefill_gate_mul(const float* a, const float* gate, float* out,
                              long long n, void* stream) {
    const long long grid = (n + 255) / 256;
    pf_gate_mul_kernel<<<dim3((unsigned)grid), 256, 0, (cudaStream_t)stream>>>(a, gate, out, n);
}

void inkwell_prefill_conv_post(const float* x_in, float* state, const float* w,
                               const float* res, float scale, float* out,
                               int C, int n, void* stream) {
    const dim3 grid((unsigned)((n + 255) / 256), (unsigned)pf_conv_segs(C));
    pf_conv_post_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        x_in, state, w, res, scale, out, C, n);
}

void inkwell_prefill_ctrl_down(const void* x0a, const void* x1a, const void* wa, void* ga,
                               const void* x0b, const void* x1b, const void* wb, void* gb,
                               const void* x0c, const void* x1c, const void* wc, void* gc,
                               int x0_ts, int x1_ts, int gate_ts, int B,
                               int C, int n, float eps, void* stream) {
    PFCtrlDown p{};
    const void* x0s[3] = {x0a, x0b, x0c};
    const void* x1s[3] = {x1a, x1b, x1c};
    const void* ws[3] = {wa, wb, wc};
    void* gs[3] = {ga, gb, gc};
    for (int i = 0; i < 3; ++i) {
        p.x0[i] = (const float*)x0s[i];
        p.x1[i] = (const float*)x1s[i];
        p.w[i] = (const __nv_bfloat16*)ws[i];
        p.gate[i] = (float*)gs[i];
    }
    pf_ctrl_down_kernel<<<dim3(16, (unsigned)B, (unsigned)((C + 3) / 4)), 256, 0,
                          (cudaStream_t)stream>>>(
        p, x0_ts, x1_ts, gate_ts, C, n, eps);
}

void inkwell_prefill_ctrl_gf(const void* wga, const void* wfa, const float* ya,
                             const float* cura, const float* msga, float* dsta,
                             const void* wgb, const void* wfb, const float* yb,
                             const float* curb, const float* msgb, float* dstb,
                             const void* wgc, const void* wfc, const float* yc,
                             const float* curc, const float* msgc, float* dstc,
                             int cur_ts, int msg_ts, int y_ts, int dst_ts, int B,
                             int C, int n, void* stream) {
    PFCtrlGf p{};
    const void* wgs[3] = {wga, wgb, wgc};
    const void* wfs[3] = {wfa, wfb, wfc};
    const float* ys[3] = {ya, yb, yc};
    const float* curs[3] = {cura, curb, curc};
    const float* msgs[3] = {msga, msgb, msgc};
    float* dsts[3] = {dsta, dstb, dstc};
    for (int i = 0; i < 3; ++i) {
        p.wg[i] = (const __nv_bfloat16*)wgs[i];
        p.wf[i] = (const __nv_bfloat16*)wfs[i];
        p.y[i] = ys[i];
        p.cur[i] = curs[i];
        p.msg[i] = msgs[i];
        p.dst[i] = dsts[i];
    }
    const unsigned gx = (unsigned)((n + 7) / 8);
    pf_ctrl_gf_kernel<<<dim3(gx, (unsigned)B), 256, 0, (cudaStream_t)stream>>>(
        p, cur_ts, msg_ts, y_ts, dst_ts, n, C);
}

void inkwell_prefill_router_logits(const void* w, const float* x, float* logits,
                                   int C, int nrows, int ncols2, void* stream) {
    pf_router_logits_kernel<<<dim3((unsigned)((nrows + 3) / 4), (unsigned)C), 256, 0,
                              (cudaStream_t)stream>>>(
        (const unsigned short*)w, x, logits, nrows, ncols2);
}

void inkwell_prefill_router_topk(const float* logits, const float* bias, float* out,
                                 int C, int nrows, int k, float wscale, float wfloor,
                                 void* stream) {
    pf_router_topk_kernel<<<dim3((unsigned)C), 256, 0, (cudaStream_t)stream>>>(
        logits, bias, out, nrows, k, wscale, wfloor);
}

void inkwell_prefill_gather(const float* src, const int* pair_map, float* dst,
                            int rows, int n, void* stream) {
    const int n4 = n >> 2;
    const unsigned gx = (unsigned)((n4 + 255) / 256);
    pf_gather_kernel<<<dim3(gx, (unsigned)rows), 256, 0, (cudaStream_t)stream>>>(
        src, pair_map, dst, rows, n);
}

void inkwell_prefill_wsum(const float* dn, const float* route, float* out,
                          int C, int ncols, void* stream) {
    const unsigned gx = (unsigned)((ncols + 255) / 256);
    pf_wsum_kernel<<<dim3(gx, (unsigned)C), 256, 0, (cudaStream_t)stream>>>(
        dn, route, out, ncols);
}

void inkwell_prefill_had_in_rows(const float* x, float* xh,
                                        const unsigned long long* suh_rows,
                                        int rows, int k, void* stream) {
    const dim3 grid((unsigned)((k + 511) / 512), (unsigned)rows);
    pf_had_in_rows_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        x, xh, suh_rows, k);
}

void inkwell_prefill_epilogue_gu(const float* tg, const float* tu, float* hid,
                                 const unsigned long long* svhg_rows,
                                 const unsigned long long* svhu_rows, int rows,
                                 int n, float beta, float lin_beta, void* stream) {
    const dim3 grid((unsigned)((n / 128 + 3) / 4), (unsigned)rows);
    pf_epilogue_gu_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        tg, tu, hid, svhg_rows, svhu_rows, n, beta, lin_beta);
}

void inkwell_prefill_epilogue_gu_had_in(
        const float* tg, const float* tu, float* xh,
        const unsigned long long* svhg_rows, const unsigned long long* svhu_rows,
        const unsigned long long* suhd_rows, int rows, int n, float beta,
        float lin_beta, void* stream) {
    const dim3 grid((unsigned)((n / 128 + 3) / 4), (unsigned)rows);
    pf_epilogue_gu_had_in_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        tg, tu, xh, svhg_rows, svhu_rows, suhd_rows, n, beta, lin_beta);
}

void inkwell_prefill_had_out_scatter_rows(const float* t,
                                          const unsigned long long* svh_rows,
                                          const int* pair_map, float* y,
                                          int rows, int n, void* stream) {
    const dim3 grid((unsigned)((n / 128 + 3) / 4), (unsigned)rows);
    pf_had_out_scatter_rows_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        t, svh_rows, pair_map, y, n);
}





int inkwell_aux_pf_group_ch2(const void* groups, int n_groups, int tk,
                             int tn, int nc, int kk, void* stream);

void inkwell_prefill_group_gemv(const void* groups, int n_groups, int tk,
                                 int tn, int nc, int kk, void* stream) {
    const PFGemvGroup* g = (const PFGemvGroup*)groups;
    const cudaStream_t st = (cudaStream_t)stream;
    if (tn == 72 || tn == 144) {
        if (inkwell_aux_pf_group_ch2(groups, n_groups, tk, tn, nc, kk, stream)) return;
        if (nc == 8) launch_group_ch2_tn<8>(g, n_groups, tk, tn, kk, st);
        else if (nc == 4) launch_group_ch2_tn<4>(g, n_groups, tk, tn, kk, st);
        else launch_group_ch2_tn<2>(g, n_groups, tk, tn, kk, st);
        return;
    }
    if (nc == 8) {
        launch_group_rate<8, 64>(g, n_groups, tk, tn, kk, st);
    } else if (nc == 4) {
        launch_group_rate<4, 64>(g, n_groups, tk, tn, kk, st);
    } else {
        launch_group_rate<2, 64>(g, n_groups, tk, tn, kk, st);
    }
}

}  // extern "C"
