// Inkling loop glue that is not already in kernels/shared/elementwise.cu:
// the logit softcap, the two clip variants, the short-conv K/V projection,
// and the fused decode-path kernels (depth-stack mix, Q/K/V/R pre-projection
// with sink/rel-bias gather, loop controllers, fused gate GEMV + router).
//
// Ported from Inkwell HEAD kernels.cu `inkwell_softcap` (:77), `inkwell_clip`
// (:42), `inkwell_clip_l2` (:8555), `inkwell_kv_sconv_batched` (:8706),
// `inkwell_mix_fused_ptrs` (decode_fuse.cuh :11), `inkwell_attn_qkvr_prep`
// (decode_fuse.cuh :261), `inkwell_ctrl_apply` (:9174), `inkwell_gf_apply`
// (:9504) and `inkwell_gate_router_fused_exact` (:8889).
//
// Deviation from the donor: `expf` everywhere instead of the donor's `__expf`
// (the SFU approximation is what `--use_fast_math` would inject; V0.2 keeps
// IEEE semantics, and these launches are latency-bound so the SFU saves
// nothing measurable). rmsnorm / add / silu_mul / rope_partial live in the
// shared group; the MoE expert epilogues (situ_pair / swiglu_pair /
// expert_wsum) live in the EXL3 group (src/exl3.rs) and are not duplicated.

#include <cstdint>
#include <cuda_runtime.h>

#include "inkling.h"
#include "inkling_common.cuh"
#include "inkling_k8v4.cuh"

__global__ void loopcd_margin(const float* z, int n, float omega, float* weight) {
    __shared__ float a[256], b[256], sum[256];
    int t = threadIdx.x;
    float x = -INFINITY, y = -INFINITY;
    for (int i = t; i < n; i += 256) {
        if (z[i] > x) { y = x; x = z[i]; }
        else { y = fmaxf(y, z[i]); }
    }
    a[t] = x; b[t] = y;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (t < s) {
            b[t] = fmaxf(fminf(a[t], a[t+s]), fmaxf(b[t], b[t+s]));
            a[t] = fmaxf(a[t], a[t+s]);
        }
        __syncthreads();
    }
    float total = 0;
    for (int i = t; i < n; i += 256) total += expf(z[i] - a[0]);
    sum[t] = total;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (t < s) sum[t] += sum[t+s];
        __syncthreads();
    }
    if (t == 0) {
        if (!isfinite(a[0]) || !isfinite(sum[0]) || sum[0] <= 0.0f) {
            *weight = 0.0f;
            return;
        }
        const float gap = (1.0f - expf(b[0] - a[0])) / sum[0];
        *weight = omega * (1.0f - fminf(1.0f, fmaxf(0.0f, gap)));
    }
}

__global__ void loopcd_apply(float* z, const float* ref, const unsigned* mask,
                             const float* weight, int n, float omega, int hidden) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || (mask && (mask[i/32] & (1u << (i%32))))) return;
    const float w = weight ? *weight : omega;
    if (w != 0.0f) {
        z[i] = hidden ? (1.0f + w) * z[i] - w * ref[i]
                      : z[i] + w * (z[i] - ref[i]);
    }
}

extern "C" void inkwell_loopcd(float* z, const float* ref, const unsigned* mask,
                                float* weight, int n, float omega, int hidden,
                                cudaStream_t stream) {
    if (weight) loopcd_margin<<<1, 256, 0, stream>>>(z, n, omega, weight);
    loopcd_apply<<<(n + 255)/256, 256, 0, stream>>>(z, ref, mask, weight, n, omega, hidden);
}

namespace {

constexpr int kReduce = 256;

// y = cap * tanh(x / cap), in place. tanhf has no fast-math sibling in play
// here (-ffp-contract=fast only), so +-inf maps to +-cap and NaN stays NaN.
__global__ void ink_softcap(float* __restrict__ x, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

// Row clip: optional per-channel scale, then scale the whole row down to the
// threshold L2 norm. The 1e-6 keeps an all-zero row from dividing by zero.
__global__ void ink_clip(float* __restrict__ x, const float* __restrict__ scale,
                         int dim, int n_rows, float threshold) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    float* row = x + (size_t)r * dim;
    const int t = threadIdx.x;
    __shared__ float sm[kReduce];
    if (scale != nullptr) {
        for (int i = t; i < dim; i += blockDim.x) row[i] *= scale[i];
    }
    __syncthreads();
    float acc = 0.f;
    for (int i = t; i < dim; i += blockDim.x) acc += row[i] * row[i];
    sm[t] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) sm[t] += sm[t + s];
        __syncthreads();
    }
    const float norm = sqrtf(sm[0]);
    const float f = fminf(threshold / (norm + 1e-6f), 1.f);
    for (int i = t; i < dim; i += blockDim.x) row[i] *= f;
}

// Per-column clip: y = (x * w) * min(1, thr / (|x * w|[col] + 1e-6)).
// The donor kernel gave each thread one element, so it silently dropped
// columns longer than the block; the strided loop here covers any `d` while
// keeping the same reduction order for `d <= blockDim.x`.
__global__ void ink_clip_l2(const float* __restrict__ x,
                            const float* __restrict__ w, float* __restrict__ y,
                            int d, float thr) {
    const int h = blockIdx.x;
    const int i = threadIdx.x;
    const float* xr = x + (size_t)h * d;
    __shared__ float red[kReduce / 32];
    __shared__ float fshr;
    float v = 0.f;
    for (int k = i; k < d; k += blockDim.x) {
        float c = xr[k];
        if (w != nullptr) c *= w[(size_t)h * d + k];
        v += c * c;
    }
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if ((i & 31) == 0) red[i >> 5] = v;
    __syncthreads();
    if (i == 0) {
        float n = red[0];
        for (int j = 1; j < int(kReduce / 32); ++j) n += red[j];
        fshr = fminf(1.f, thr / (sqrtf(n) + 1e-6f));
    }
    __syncthreads();
    const float f = fshr;
    for (int k = i; k < d; k += blockDim.x) {
        float c = xr[k];
        if (w != nullptr) c *= w[(size_t)h * d + k];
        y[(size_t)h * d + k] = c * f;
    }
}

// Short-conv projection: dst[r] = sum_c bf16(w[r][c]) * input[c] over the
// 2 * ncols2 interleaved columns, one block per row, one launch for K and V
// (blockIdx.y). Reduction order is the donor's: 256 strided lanes, then a
// warp shuffle tree, then one cross-warp pass.
__global__ void ink_kv_sconv(const unsigned short* __restrict__ wk,
                             const unsigned short* __restrict__ wv,
                             const float* __restrict__ xk,
                             const float* __restrict__ xv,
                             float* __restrict__ dk, float* __restrict__ dv,
                             int nrows, int ncols2) {
    const unsigned short* wrow = blockIdx.y ? wv : wk;
    const float* y = blockIdx.y ? xv : xk;
    float* dst = blockIdx.y ? dv : dk;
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
        for (int col2 = tid; col2 < ncols2; col2 += kReduce) {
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

// ---- fused decode-path kernels (donor decode_fuse.cuh / kernels.cu) ----

constexpr int kMixNpl = 72;       // embd / 32 at the Inkling geometry (2304)
constexpr int kMixMaxRows = 9;    // depth-stack rows the decode loop mixes

struct InkMixPtrs {
    const float* p[kMixMaxRows + 1];
};

// Residual-stack softmax mix, multi-query:
// out[:,qc] = sum_j normed(rows[j]) * softmax(scale * normed(rows[j]) . q[:,qc])[j]
// rows are pointer-tabled column vectors (embd each); q is [qcols][embd].
// The generic kernel keeps the whole row and query strips in per-thread
// arrays (2 * kMixNpl floats), which spills to local memory on sm_61 above
// the Inkling geometry.
// Inkling H=2304 variant: the query strip lives in shared memory and the row
// strip streams twice, so nothing spills on sm_61. Accumulation order and
// xor-shuffle trees match the generic kernel. Requires embd == 32 * kMixNpl.
__global__ void __launch_bounds__(256) ink_mix_fused_ptrs_h2304(InkMixPtrs rows,
        const float* __restrict__ q, float* __restrict__ out,
        int embd, int nrows, float scale) {
    __shared__ float s_q[2304];
    __shared__ float s_rms[64];
    __shared__ float s_p[64];
    const int qc = blockIdx.y;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int i = threadIdx.x; i < embd; i += (int)blockDim.x)
        s_q[i] = q[(size_t)qc * embd + i];
    __syncthreads();
    for (int j = w; j < nrows; j += nw) {
        const float* col = rows.p[j];
        float c[kMixNpl];
#pragma unroll
        for (int t = 0; t < kMixNpl; ++t) c[t] = col[lane + 32 * t];
        float ss = 0.f;
#pragma unroll
        for (int t = 0; t < kMixNpl; ++t) ss += c[t] * c[t];
        for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(~0u, ss, m);
        const float rms = sqrtf(ss / (float)embd + 1e-6f);
        float dp = 0.f;
#pragma unroll
        for (int t = 0; t < kMixNpl; ++t) dp += c[t] / rms * s_q[lane + 32 * t];
        for (int m = 16; m; m >>= 1) dp += __shfl_xor_sync(~0u, dp, m);
        if (lane == 0) { s_rms[j] = rms; s_p[j] = dp; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = -INFINITY;
        for (int j = 0; j < nrows; ++j) { s_p[j] *= scale; mx = fmaxf(mx, s_p[j]); }
        float d = 0.f;
        for (int j = 0; j < nrows; ++j) { s_p[j] = expf(s_p[j] - mx); d += s_p[j]; }
        for (int j = 0; j < nrows; ++j) s_p[j] /= d;
    }
    __syncthreads();
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < embd; e += (int)gridDim.x * (int)blockDim.x) {
        float a = 0.f;
        for (int j0 = 0; j0 < nrows; j0 += 8) {
            float v[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) v[u] = (j0 + u < nrows) ? rows.p[j0 + u][e] : 0.f;
#pragma unroll
            for (int u = 0; u < 8; ++u) if (j0 + u < nrows) a += v[u] / s_rms[j0 + u] * s_p[j0 + u];
        }
        out[(size_t)qc * embd + e] = a;
    }
}

// Device-table variant of the h2304 mix for graph capture: the row pointer
// table and the live row count live in device memory the host refreshes
// per visit, so a captured launch replays with fresh rows instead of the
// kernel-parameter snapshot taken at capture time.
__global__ void __launch_bounds__(256) ink_mix_fused_ptrs_h2304_dev(
        const float* const* __restrict__ rows_dev, const int* __restrict__ nrows_dev,
        const float* __restrict__ q, float* __restrict__ out,
        int embd, float scale) {
    __shared__ float s_q[2304];
    __shared__ float s_rms[64];
    __shared__ float s_p[64];
    // stage the row pointer table once per block: the output loop below
    // touches every row pointer per element, and repeated global
    // indirections dominate the launch otherwise
    __shared__ const float* s_rows[kMixMaxRows];
    for (int j = threadIdx.x; j < kMixMaxRows; j += (int)blockDim.x)
        s_rows[j] = rows_dev[j];
    __syncthreads();
    const int nrows = min(*nrows_dev, kMixMaxRows);
    const int qc = blockIdx.y;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int i = threadIdx.x; i < embd; i += (int)blockDim.x)
        s_q[i] = q[(size_t)qc * embd + i];
    __syncthreads();
    for (int j = w; j < nrows; j += nw) {
        const float* col = s_rows[j];
        float c[kMixNpl];
#pragma unroll
        for (int t = 0; t < kMixNpl; ++t) c[t] = col[lane + 32 * t];
        float ss = 0.f;
#pragma unroll
        for (int t = 0; t < kMixNpl; ++t) ss += c[t] * c[t];
        for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(~0u, ss, m);
        const float rms = sqrtf(ss / (float)embd + 1e-6f);
        float dp = 0.f;
#pragma unroll
        for (int t = 0; t < kMixNpl; ++t) dp += c[t] / rms * s_q[lane + 32 * t];
        for (int m = 16; m; m >>= 1) dp += __shfl_xor_sync(~0u, dp, m);
        if (lane == 0) { s_rms[j] = rms; s_p[j] = dp; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = -INFINITY;
        for (int j = 0; j < nrows; ++j) { s_p[j] *= scale; mx = fmaxf(mx, s_p[j]); }
        float d = 0.f;
        for (int j = 0; j < nrows; ++j) { s_p[j] = expf(s_p[j] - mx); d += s_p[j]; }
        for (int j = 0; j < nrows; ++j) s_p[j] /= d;
    }
    __syncthreads();
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < embd; e += (int)gridDim.x * (int)blockDim.x) {
        float a = 0.f;
        for (int j0 = 0; j0 < nrows; j0 += 8) {
            float v[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) v[u] = (j0 + u < nrows) ? s_rows[j0 + u][e] : 0.f;
#pragma unroll
            for (int u = 0; u < 8; ++u) if (j0 + u < nrows) a += v[u] / s_rms[j0 + u] * s_p[j0 + u];
        }
        out[(size_t)qc * embd + e] = a;
    }
}

// Any-embedding fallback (donor `inkwell_mix`): fully dynamic loops, no
// per-thread strips. Slower than the 2304 kernel but correct for every
// embd <= 64 rows * any width; the decode loop only ever hits 2304.
__global__ void __launch_bounds__(256) ink_mix_fused_ptrs_generic(InkMixPtrs rows,
        const float* __restrict__ q, float* __restrict__ out,
        int embd, int nrows, int qcols, float scale) {
    __shared__ float s_rms[64];
    __shared__ float s_p[64 * 8];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int j = w; j < nrows; j += nw) {
        const float* col = rows.p[j];
        float ss = 0.f;
        for (int i = lane; i < embd; i += 32) ss += col[i] * col[i];
        for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(~0u, ss, m);
        const float rms = sqrtf(ss / (float)embd + 1e-6f);
        if (lane == 0) s_rms[j] = rms;
        for (int qc = 0; qc < qcols; ++qc) {
            float dp = 0.f;
            const float* qv = q + (size_t)qc * embd;
            for (int i = lane; i < embd; i += 32) dp += col[i] / rms * qv[i];
            for (int m = 16; m; m >>= 1) dp += __shfl_xor_sync(~0u, dp, m);
            if (lane == 0) s_p[j * 8 + qc] = dp;
        }
    }
    __syncthreads();
    if (threadIdx.x < (unsigned)qcols) {
        const int qc = threadIdx.x;
        float mx = -INFINITY;
        for (int j = 0; j < nrows; ++j) {
            s_p[j * 8 + qc] *= scale;
            mx = fmaxf(mx, s_p[j * 8 + qc]);
        }
        float d = 0.f;
        for (int j = 0; j < nrows; ++j) { s_p[j * 8 + qc] = expf(s_p[j * 8 + qc] - mx); d += s_p[j * 8 + qc]; }
        for (int j = 0; j < nrows; ++j) s_p[j * 8 + qc] /= d;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < embd * qcols; i += (int)blockDim.x) {
        const int qc = i / embd, e = i - qc * embd;
        float a = 0.f;
        for (int j = 0; j < nrows; ++j) a += rows.p[j][e] / s_rms[j] * s_p[j * 8 + qc];
        out[(size_t)qc * embd + e] = a;
    }
}

// Block-wide L2-norm clip factor for 256 threads: min(1, thr / (|x| + 1e-6)).
__device__ __forceinline__ float ink_glue_clip_factor(float c, float thr) {
    __shared__ float red[8];
    __shared__ float fshr;
    float v = c * c;
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float n = red[0];
        for (int j = 1; j < 8; ++j) n += red[j];
        fshr = fminf(1.f, thr / (sqrtf(n) + 1e-6f));
    }
    __syncthreads();
    return fshr;
}

// One 4-tap short-conv channel step: shift the state ring, accumulate the
// static + dynamic taps, return (x3 + acc) * scale.
__device__ __forceinline__ float ink_glue_conv_channel(
        const float* __restrict__ x_in, float* __restrict__ state, int region_off,
        const float* __restrict__ w, const float* __restrict__ dyn,
        int ch, int n_heads, float scale, int c) {
    float* st = state + 3 * (size_t)region_off;
    const float x0 = st[3 * c], x1 = st[3 * c + 1], x2 = st[3 * c + 2];
    const float x3 = x_in[c];
    st[3 * c] = x1; st[3 * c + 1] = x2; st[3 * c + 2] = x3;
    float acc = w[4 * c] * x0 + w[4 * c + 1] * x1 + w[4 * c + 2] * x2 + w[4 * c + 3] * x3;
    if (dyn) {
        const int h = c / (ch / n_heads);
        acc += dyn[4 * h] * x3 + dyn[4 * h + 1] * x2
             + dyn[4 * h + 2] * x1 + dyn[4 * h + 3] * x0;
    }
    return (x3 + acc) * scale;
}

__device__ __forceinline__ float ink_glue_bf16_lo(unsigned int u) {
    return __uint_as_float(u << 16);
}
__device__ __forceinline__ float ink_glue_bf16_hi(unsigned int u) {
    return __uint_as_float(u & 0xffff0000u);
}

// Q/K/V/R pre-projection for one decode token: per Q head a scaled clip, per
// K head a 4-tap conv step + clip + FP16 KV append, per V head a conv step +
// per-head RMS into the FP16 ring, per R head a scaled clip, plus an optional
// fused sink-projection dot and relative-bias gather into the score buffer.
// One block per (Q, K, V, R) head: grid 2*nh + 2*hkv, 256 threads.
__global__ void __launch_bounds__(256) ink_attn_qkvr_prep(
        const float* __restrict__ proj, int nmax,
        const float* __restrict__ dynkv,
        const float* __restrict__ kw, const float* __restrict__ vw,
        const float* __restrict__ qw, const float* __restrict__ rw,
        const float* __restrict__ tau,
        float* __restrict__ state, int k_region_off, int v_region_off,
        float* __restrict__ out,
        const int* __restrict__ kvpos,
        void* __restrict__ kdst, void* __restrict__ vdst, __half* __restrict__ mdst,
        int kvcap, int hd, int nh, int hkv, int nrel,
        float conv_scale, float qk_thr, float rel_thr,
        const unsigned short* __restrict__ sink_w,
        const float* __restrict__ sink_inp,
        const unsigned short* __restrict__ sink_rel_bias,
        const int* __restrict__ sink_pos,
        const int* __restrict__ sink_dnkv,
        int sink_bias_off, int sink_ystride, int sink_nkv_static, int sink_ncols2,
        int sink_mode, int sink_swa, int sink_rel_extent,
        int hk_rot, int hv_rot, const float* __restrict__ pkv_pat,
        unsigned char* __restrict__ pkv_idx, const int* __restrict__ pkv_npat) {
    __shared__ __align__(16) float s_conv[128];
    __shared__ float s_sr[16];
    __shared__ float s_sinkbuf[32];
    __shared__ float s_sink;
    const int b = blockIdx.x;
    const int i = threadIdx.x;
    if (b < nh) {
        const int h = b;
        float c = 0.f;
        if (i < hd) {
            c = proj[(size_t)h * hd + i];
            if (qw) c *= qw[(size_t)h * hd + i];
        }
        const float f = ink_glue_clip_factor(c, qk_thr);
        if (i < hd) {
            float y = c * f;
            if (tau) y *= tau[0];
            out[(size_t)h * hd + i] = y;
        }
        return;
    }
    if (b < nh + hkv) {
        const int h = b - nh;
        const int ch = hd * hkv;
        if (i < hd) {
            const int c = h * hd + i;
            s_conv[i] = ink_glue_conv_channel(proj + 3 * (size_t)nmax, state, k_region_off,
                kw, dynkv, ch, hkv, conv_scale, c);
        }
        __syncthreads();
        const float c = i < hd ? s_conv[i] : 0.f;
        const float f = ink_glue_clip_factor(c, qk_thr);
        if (kdst && mdst) {
            if (i < hd) {
                const float y = c * f;
                out[(size_t)nh * hd + (size_t)h * hd + i] = y;
                s_conv[i] = y;
            }
            __syncthreads();
            const int pos = kvpos[0];
            const int row = (sink_mode == 2 && kvcap > 0) ? (pos % kvcap) : pos;
            if (pos >= 0 && row < kvcap) {
                ink_k8v4_quantize_k(
                    s_conv, i,
                    (signed char*)kdst + ((size_t)h * kvcap + row) * hd,
                    mdst + ((size_t)h * kvcap + row) * 6,
                    hk_rot);
            }
        } else if (i < hd) {
            const float y = c * f;
            out[(size_t)nh * hd + (size_t)h * hd + i] = y;
            if (kdst) {
                const int pos = kvpos[0];
                const int row = (sink_mode == 2 && kvcap > 0) ? (pos % kvcap) : pos;
                if (pos >= 0 && row < kvcap) ((__half*)kdst)[((size_t)h * kvcap + row) * hd + i] = __float2half(y);
            }
        }
        return;
    }
    if (b < nh + 2 * hkv) {
        const int h = b - nh - hkv;
        const int ch = hd * hkv;
        if (i < hd) {
            const int c = h * hd + i;
            s_conv[i] = ink_glue_conv_channel(proj + 4 * (size_t)nmax, state, v_region_off,
                vw, dynkv ? dynkv + 32 : nullptr, ch, hkv, conv_scale, c);
        }
        __syncthreads();
        if (i < 32) {
            const float4 xs = *(const float4*)(s_conv + 4 * i);
            float tmp = xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
            for (int o = 16; o; o >>= 1) tmp += __shfl_xor_sync(0xffffffffu, tmp, o);
            const float scale = rsqrtf(tmp / (float)hd + 1e-6f);
            const float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
            *(float4*)(out + (size_t)(nh + hkv) * hd + (size_t)h * hd + 4 * i) = r;
            if (vdst && mdst) {
                *(float4*)(s_conv + 4 * i) = r;
            } else if (vdst) {
                const int pos = kvpos[0];
                const int row = (sink_mode == 2 && kvcap > 0) ? (pos % kvcap) : pos;
                if (pos >= 0 && row < kvcap) {
                    __half* d = (__half*)vdst + ((size_t)h * kvcap + row) * hd + 4 * i;
                    d[0] = __float2half(r.x); d[1] = __float2half(r.y);
                    d[2] = __float2half(r.z); d[3] = __float2half(r.w);
                }
            }
        }
        if (vdst && mdst) {
            __syncthreads();
            const int pos = kvpos[0];
            const int row = (sink_mode == 2 && kvcap > 0) ? (pos % kvcap) : pos;
            if (pos >= 0 && row < kvcap) {
                ink_k8v4_quantize_v(
                    s_conv, i,
                    (unsigned char*)vdst + ((size_t)h * kvcap + row) * 64,
                    mdst + ((size_t)h * kvcap + row) * 6,
                    hv_rot,
                    pkv_pat ? (pkv_pat + (size_t)h * INK_PKV_MAX_PAT * 128) : nullptr,
                    pkv_idx ? (pkv_idx + (size_t)h * kvcap + row) : nullptr,
                    pkv_npat ? (pkv_npat + h) : nullptr);
            }
        }
        return;
    }
    const int h = b - nh - 2 * hkv;
    if (h < nh) {
        const float* rp = proj + 2 * (size_t)nmax;
        float c = 0.f;
        if (i < nrel) {
            c = rp[(size_t)h * nrel + i];
            if (rw) c *= rw[(size_t)h * nrel + i];
        }
        const float f = ink_glue_clip_factor(c, rel_thr);
        float y = 0.f;
        if (i < nrel) {
            y = c * f;
            if (tau) y *= tau[0];
            out[(size_t)(nh + 2 * hkv) * hd + (size_t)h * nrel + i] = y;
        }
        if (!sink_w) return;

        // Optional fused attn_sink_proj + relative-bias gather. The rel block
        // for each head already owns exactly the 16 clipped r values consumed
        // by the standalone sink kernel; the reduction and fmaf chains below
        // replicate that kernel operation-for-operation.
        if (i < 32) s_sinkbuf[i] = 0.0f;
        if (i < 16) s_sr[i] = y;
        __syncthreads();

        const unsigned int* x2 = (const unsigned int*)(sink_w + (size_t)h * (sink_ncols2 * 2));
        const float2* y2 = (const float2*)sink_inp;
        float sumf = 0.0f;
        for (int col2 = i; col2 < sink_ncols2; col2 += 256) {
            const unsigned int tw = __ldg(&x2[col2]);
            const float2 tmpy = __ldg(&y2[col2]);
            sumf += ink_glue_bf16_lo(tw) * tmpy.x;
            sumf += ink_glue_bf16_hi(tw) * tmpy.y;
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
        const int nkv = sink_dnkv ? *sink_dnkv : sink_nkv_static;
        const int pos = (sink_mode >= 0) ? *sink_pos : 0;
        float* kq_b = out + sink_bias_off;
        for (int j = i; j < nkv; j += 256) {
            int rp2;
            if (sink_mode < 0) {
                rp2 = __ldg(&sink_pos[j]);
            } else if (sink_mode == 1) {
                const int dpos = pos - j;
                if (pos < sink_swa) {
                    rp2 = dpos;
                } else if ((sink_swa & (sink_swa - 1)) == 0) {
                    rp2 = dpos & (sink_swa - 1);
                } else {
                    rp2 = dpos % sink_swa;
                    if (rp2 < 0) rp2 += sink_swa;
                }
            } else if (sink_mode == 2) {
                rp2 = nkv - 1 - j;
            } else {
                rp2 = pos - j;
            }
            if (sink_mode >= 0) rp2 = min(rp2, sink_rel_extent);
            const uint4* rb = (const uint4*)(sink_rel_bias + (size_t)rp2 * 16);
            const uint4 q0 = __ldg(&rb[0]);
            const uint4 q1 = __ldg(&rb[1]);
            float acc = 0.0f;
            acc = fmaf(ink_glue_bf16_lo(q0.x), r0.x, acc);
            acc = fmaf(ink_glue_bf16_hi(q0.x), r0.y, acc);
            acc = fmaf(ink_glue_bf16_lo(q0.y), r0.z, acc);
            acc = fmaf(ink_glue_bf16_hi(q0.y), r0.w, acc);
            acc = fmaf(ink_glue_bf16_lo(q0.z), r1.x, acc);
            acc = fmaf(ink_glue_bf16_hi(q0.z), r1.y, acc);
            acc = fmaf(ink_glue_bf16_lo(q0.w), r1.z, acc);
            acc = fmaf(ink_glue_bf16_hi(q0.w), r1.w, acc);
            acc = fmaf(ink_glue_bf16_lo(q1.x), r2.x, acc);
            acc = fmaf(ink_glue_bf16_hi(q1.x), r2.y, acc);
            acc = fmaf(ink_glue_bf16_lo(q1.y), r2.z, acc);
            acc = fmaf(ink_glue_bf16_hi(q1.y), r2.w, acc);
            acc = fmaf(ink_glue_bf16_lo(q1.z), r3.x, acc);
            acc = fmaf(ink_glue_bf16_hi(q1.z), r3.y, acc);
            acc = fmaf(ink_glue_bf16_lo(q1.w), r3.z, acc);
            acc = fmaf(ink_glue_bf16_hi(q1.w), r3.w, acc);
            kq_b[(size_t)h * sink_ystride + j] = __fsub_rn(acc, sk);
        }
    }
}

// Loop controller: y = (cur - tanh(g3[ng+i]) * cur) + tanh(g3[i]) * msg, with
// the __f*_rn intrinsics pinning the op order the unfused chain had (a
// compiler contraction could otherwise turn the adds into fma).
__global__ void ink_ctrl_apply(const float* __restrict__ g3,
        const float* __restrict__ cur, const float* __restrict__ msg,
        float* __restrict__ y, int n, int ng) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gn = tanhf(g3[i]);
    const float fg = tanhf(g3[ng + i]);
    const float t = __fsub_rn(cur[i], __fmul_rn(fg, cur[i]));
    y[i] = __fadd_rn(t, __fmul_rn(gn, msg[i]));
}

// Loop controller with a 64-wide gate GEMV folded in: gain = dot(row i, gate),
// forget = dot(row fo+i, gate), then the ctrl_apply tail. One warp per
// output element; the lane -> one-pair dot with xor-shuffle 16..1 mirrors the
// donor's mmvf warp-per-row reduction order.
template <typename T>
__device__ __forceinline__ float2 ink_glue_wload(const T* p, int i) {
    return ((const float2*)p)[i];
}
template <>
__device__ __forceinline__ float2 ink_glue_wload<unsigned short>(const unsigned short* p, int i) {
    const unsigned int v = ((const unsigned int*)p)[i];
    return make_float2(ink_glue_bf16_lo(v), ink_glue_bf16_hi(v));
}

template <typename T>
__global__ void ink_gf_apply(const T* __restrict__ x,
        const float* __restrict__ y, const float* __restrict__ cur,
        const float* __restrict__ msg, float* __restrict__ dst, int n, int fo) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int i = blockIdx.x * 8 + w;
    if (i >= n) return;
    float g = 0.f, f = 0.f;
    const float2 t = ((const float2*)y)[lane];
    const float2 tg = ink_glue_wload(x + (size_t)i * 64, lane);
    const float2 tf = ink_glue_wload(x + (size_t)(fo + i) * 64, lane);
    g += tg.x * t.x; g += tg.y * t.y;
    f += tf.x * t.x; f += tf.y * t.y;
    for (int m = 16; m; m >>= 1) {
        g += __shfl_xor_sync(0xffffffffu, g, m);
        f += __shfl_xor_sync(0xffffffffu, f, m);
    }
    if (lane == 0) {
        const float gn = tanhf(g), fg = tanhf(f);
        const float r = __fsub_rn(cur[i], __fmul_rn(fg, cur[i]));
        dst[i] = __fadd_rn(r, __fmul_rn(gn, msg[i]));
    }
}

// ---- fused mlp.gate BF16 GEMV + 128-expert router ----

// Parallel 4-warp router for the fixed 128-expert decode gate: sigmoid
// probability + additive bias, k serial argmax rounds (first-lowest-index tie
// break), then weight normalization with the floor. out[0..k) holds the
// normalized weights, out[k..2k) the selected ids as i32 bit patterns.
__device__ __forceinline__ void ink_router_par_128_body(
        const float* __restrict__ logits, const float* __restrict__ bias,
        float* __restrict__ out, int k, float wscale, float wfloor) {
    __shared__ float s_prb[128];
    __shared__ float s_wv[4];
    __shared__ int s_wi[4];
    __shared__ int s_best;
    __shared__ int s_ids[16];

    const int t = threadIdx.x;
    const int wid = t >> 5, lane = t & 31;
    float sel = -INFINITY;
    if (t < 128) {
        const float l = logits[t];
        const float p = 1.0f / (1.0f + expf(-l));
        s_prb[t] = p;
        sel = p + bias[t];
    }
    __syncthreads();

    for (int j = 0; j < k; ++j) {
        if (t < 128) {
            float bv = sel;
            int bi = t;
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, m);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; }
        }
        __syncthreads();
        if (t == 0) {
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
        if (t == s_best) sel = -INFINITY;
    }
    if (t == 0) {
        float wsum = 0.0f;
        for (int j = 0; j < k; ++j) wsum += s_prb[s_ids[j]];
        if (wsum < wfloor) wsum = wfloor;
        const float inv = wscale / wsum;
        for (int j = 0; j < k; ++j) {
            out[j] = s_prb[s_ids[j]] * inv;
            out[k + j] = __int_as_float(s_ids[j]);
        }
    }
}

// Router logits cross the GEMV blocks in device globals: every block writes
// its 4 rows, and the last block to take the ticket runs the router. Same
// stream ordering makes the globals safe to reuse on the next launch.
__device__ float ink_gate_router_logits[128];
__device__ unsigned int ink_gate_router_ticket;

// One launch for the whole mlp.gate: 128 bf16 rows dotted against the f32
// gate vector (4 rows per block, exact mmvf-256 accumulation order), then the
// parallel router in the finishing block.
__global__ void __launch_bounds__(256) ink_gate_router_fused(
        const unsigned short* __restrict__ w,
        const float* __restrict__ x,
        const float* __restrict__ bias,
        float* __restrict__ out,
        int ncols2, int k, float wscale, float wfloor) {
    constexpr int R = 4;
    const int r0 = blockIdx.x * R;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    __shared__ float buf[R][32];
    __shared__ unsigned int ticket;
    if (tid < 32) {
#pragma unroll
        for (int r = 0; r < R; ++r) buf[r][tid] = 0.0f;
    }
    __syncthreads();

    const float2* y2 = (const float2*)x;
    float sum[R];
#pragma unroll
    for (int r = 0; r < R; ++r) sum[r] = 0.0f;

    const size_t stride2 = (size_t)ncols2;
    const unsigned int* base = (const unsigned int*)w + (size_t)r0 * stride2;

    for (int col2 = tid; col2 < ncols2; col2 += 256) {
        const float2 tmpy = __ldg(&y2[col2]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const unsigned int tw = base[(size_t)r * stride2 + col2];
            sum[r] += ink_glue_bf16_lo(tw) * tmpy.x;
            sum[r] += ink_glue_bf16_hi(tw) * tmpy.y;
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
        if (lane == 0) ink_gate_router_logits[r0 + r] = v;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) ticket = atomicAdd(&ink_gate_router_ticket, 1u);
    __syncthreads();
    if (ticket != gridDim.x - 1) return;
    __threadfence();
    if (tid == 0) ink_gate_router_ticket = 0u;

    __shared__ float s_log[128];
    if (tid < 128) s_log[tid] = __ldcg(&ink_gate_router_logits[tid]);
    __syncthreads();
    ink_router_par_128_body(s_log, bias, out, k, wscale, wfloor);
}

// Three independent RMS-norm+multiply rows in one launch (port of master's
// inkwell_rmsnorm_mul3_h2304, decode_fuse.cuh): mirrors the float4 /
// 1024-thread rms_norm_f32 reduction exactly for n=2304, one 1024-thread
// block per row.
struct InkRms3Ptrs {
    const float* x[3];
    const float* w[3];
    float* out[3];
};

__global__ void __launch_bounds__(1024) ink_rmsnorm_mul3_h2304(InkRms3Ptrs p,
                                                               int n, float eps) {
    __shared__ float s_sum[32];
    const int row = blockIdx.x;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, wid = tid >> 5;
    const int n4 = n >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(p.x[row]);
    const float4* w4 = reinterpret_cast<const float4*>(p.w[row]);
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
        float4* o4 = reinterpret_cast<float4*>(p.out[row]);
        o4[tid] = r;
    }
}

extern "C" void inkwell_rmsnorm_mul3(const float* const* xs, const float* const* ws,
                                     float* const* outs, int rows, int n, float eps, void* stream) {
    InkRms3Ptrs p{};
    for (int i = 0; i < rows; ++i) {
        p.x[i] = xs[i];
        p.w[i] = ws[i];
        p.out[i] = outs[i];
    }
    ink_rmsnorm_mul3_h2304<<<rows, 1024, 0, static_cast<cudaStream_t>(stream)>>>(p, n, eps);
}

// Pack builder for the loop controllers: pack[row] = rmsnorm(row) for the
// 2*npairs pointered rows (x_j then m_j per pair), one 256-thread block per
// output row. Same rsqrtf form as the shared rmsnorm kernel.
struct InkRms2CatRows {
    const float* p[8];
};

__global__ void ink_rms2cat(InkRms2CatRows rows,
                            float* __restrict__ pack, int n) {
    __shared__ float sh[8];
    const int row = blockIdx.x;
    const float* xr = rows.p[row];
    float* yr = pack + static_cast<size_t>(row) * n;
    float acc = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) acc += xr[i] * xr[i];
    for (int off = 16; off; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.f;
        for (int j = 0; j < blockDim.x / 32; ++j) total += sh[j];
        sh[0] = rsqrtf(total / static_cast<float>(n) + 1e-6f);
    }
    __syncthreads();
    const float inv = sh[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * inv;
}

// Post-projection 4-tap short-conv step for the attn-post / ffn-post regions:
// per channel shift the device state triplets, convolve, scale, add the
// optional residual (res == out is supported: elementwise, read before
// write). One block per 256 channels.
__global__ void ink_conv_post(const float* __restrict__ x_in,
                              float* __restrict__ state, const float* __restrict__ w,
                              const float* __restrict__ res, float scale,
                              float* __restrict__ out, int n) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    float* st = state + 3 * static_cast<size_t>(c);
    const float x0 = st[0], x1 = st[1], x2 = st[2];
    const float x3 = x_in[c];
    st[0] = x1;
    st[1] = x2;
    st[2] = x3;
    const float acc = w[4 * c] * x0 + w[4 * c + 1] * x1 + w[4 * c + 2] * x2
                    + w[4 * c + 3] * x3;
    float v = (x3 + acc) * scale;
    if (res) v = __fadd_rn(v, res[c]);
    out[c] = v;
}

}  // namespace

extern "C" {

void inkwell_softcap(float* x, int n, float cap, void* stream) {
    const int block = 256;
    const int grid = (n + block - 1) / block;
    ink_softcap<<<grid, block, 0, (cudaStream_t)stream>>>(x, n, cap);
}

void inkwell_clip(float* x, const float* scale, int dim, int n_rows,
                  float threshold, void* stream) {
    ink_clip<<<dim3((unsigned)n_rows), kReduce, 0, (cudaStream_t)stream>>>(
        x, scale, dim, n_rows, threshold);
}

void inkwell_clip_l2(const float* x, const float* w, float* y, int d, int h,
                     float threshold, void* stream) {
    ink_clip_l2<<<dim3((unsigned)h), kReduce, 0, (cudaStream_t)stream>>>(x, w, y, d,
                                                                        threshold);
}

void inkwell_mix_ptrs_dev(const float* const* rows_dev, const int* nrows_dev,
                          const float* q, float* out, int embd, int qcols,
                          float scale, void* stream) {
    // graph-capture variant: one query column, Inkling geometry, the row
    // table and count read from device memory at kernel run time
    ink_mix_fused_ptrs_h2304_dev<<<dim3(9, (unsigned)qcols), 256, 0,
                                   (cudaStream_t)stream>>>(
        rows_dev, nrows_dev, q, out, embd, scale);
}

void inkwell_kv_sconv(const void* wk, const void* wv, const float* xk,
                      const float* xv, float* dk, float* dv, int nrows,
                      int ncols2, void* stream) {
    const dim3 g((unsigned)nrows, 2);
    ink_kv_sconv<<<g, kReduce, 0, (cudaStream_t)stream>>>(
        (const unsigned short*)wk, (const unsigned short*)wv, xk, xv, dk, dv, nrows,
        ncols2);
}

void inkwell_mix_ptrs(const float* const* rowptr, const float* q, float* out,
                      int embd, int rows, int qcols, float scale, void* stream) {
    InkMixPtrs p;
    for (int i = 0; i < kMixMaxRows + 1; ++i) p.p[i] = nullptr;
    for (int i = 0; i < rows && i < kMixMaxRows; ++i) p.p[i] = rowptr[i];
    if (embd == 2304) {
        // The register variant spills at the Inkling geometry on sm_61; the
        // shared-memory variant is bit-identical and spill-free. Grid x keeps
        // one block per 256 outputs at qcols == 1 (latency) and a thinner
        // slice once several query columns share the pass.
        const int xb = qcols == 1 ? 9 : 3;
        ink_mix_fused_ptrs_h2304<<<dim3((unsigned)xb, qcols), 256, 0,
                                   (cudaStream_t)stream>>>(
            p, q, out, embd, rows, scale);
    } else {
        ink_mix_fused_ptrs_generic<<<dim3((embd + 255) / 256, qcols), 256, 0,
                                     (cudaStream_t)stream>>>(
            p, q, out, embd, rows, qcols, scale);
    }
}

void inkwell_attn_qkvr_prep(
        const float* proj, int nmax, const float* dynkv,
        const float* kw, const float* vw, const float* qw, const float* rw,
        const float* tau, float* state, int k_region_off, int v_region_off,
        float* out, const int* kvpos, void* kdst, void* vdst, void* mdst, int kvcap,
        int hd, int nh, int hkv, int nrel,
        float conv_scale, float qk_thr, float rel_thr,
        const void* sink_w, const float* sink_inp, const void* sink_rel_bias,
        const void* sink_pos, const int* sink_dnkv,
        int sink_bias_off, int sink_ystride, int sink_nkv_static, int sink_ncols2,
        int sink_mode, int sink_swa, int sink_rel_extent,
        int hk_rot, int hv_rot, const float* pkv_pat,
        unsigned char* pkv_idx, const int* pkv_npat, void* stream) {
    ink_attn_qkvr_prep<<<2 * nh + 2 * hkv, 256, 0, (cudaStream_t)stream>>>(
        proj, nmax, dynkv, kw, vw, qw, rw, tau, state, k_region_off, v_region_off,
        out, kvpos, kdst, vdst, (__half*)mdst, kvcap, hd, nh, hkv, nrel,
        conv_scale, qk_thr, rel_thr,
        (const unsigned short*)sink_w, sink_inp, (const unsigned short*)sink_rel_bias,
        (const int*)sink_pos, sink_dnkv,
        sink_bias_off, sink_ystride, sink_nkv_static, sink_ncols2,
        sink_mode, sink_swa, sink_rel_extent,
        hk_rot, hv_rot, pkv_pat, pkv_idx, pkv_npat);
}

void inkwell_ctrl_apply(const float* g3, const float* cur, const float* msg,
                        float* y, int n, int ng, void* stream) {
    ink_ctrl_apply<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        g3, cur, msg, y, n, ng);
}

void inkwell_gf_apply(const void* x, int x_is_bf16, const float* y,
                      const float* cur, const float* msg, float* dst, int n,
                      int fo, void* stream) {
    const unsigned g = (unsigned)(n + 7) / 8;
    if (x_is_bf16)
        ink_gf_apply<unsigned short><<<g, 256, 0, (cudaStream_t)stream>>>(
            (const unsigned short*)x, y, cur, msg, dst, n, fo);
    else
        ink_gf_apply<float><<<g, 256, 0, (cudaStream_t)stream>>>(
            (const float*)x, y, cur, msg, dst, n, fo);
}

void inkwell_gate_router_fused(const void* w, const float* x, const void* bias,
                               void* out, int nrows, int ncols2, int k,
                               float wscale, float wfloor, void* stream) {
    if (nrows == 128) {
        ink_gate_router_fused<<<nrows / 4, 256, 0, (cudaStream_t)stream>>>(
            (const unsigned short*)w, x, (const float*)bias, (float*)out,
            ncols2, k, wscale, wfloor);
    }
}

void inkwell_rms2cat(const float* const* rows, float* pack, int npairs2,
                     int n, void* stream) {
    InkRms2CatRows p;
    for (int i = 0; i < 8; ++i) p.p[i] = nullptr;
    for (int i = 0; i < npairs2 && i < 8; ++i) p.p[i] = rows[i];
    ink_rms2cat<<<dim3(static_cast<unsigned>(npairs2)), 256, 0,
                  (cudaStream_t)stream>>>(p, pack, n);
}

void inkwell_conv_post(const float* x_in, float* state, const float* w,
                       const float* res, float scale, float* out, int n,
                       void* stream) {
    ink_conv_post<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        x_in, state, w, res, scale, out, n);
}

}  // extern "C"
