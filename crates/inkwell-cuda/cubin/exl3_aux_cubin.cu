// V0.2 auxiliary nvcc module: decode mix + rmsnorm_mul3 kernels whose nvcc
// codegen runs ~2x faster than the clang-built runtime-linked copies on
// sm_61. Kept separate from the CH2 nopless patched module because the
// patcher's CuAssembler cannot parse the enlarged cubin; this module is
// loaded unpatched and is fail-closed (callers fall back to the
// runtime-linked kernels when it is absent).
//
// Entry points: inkwell_aux_init, inkwell_mix_launch,
// inkwell_mix_dev_launch, inkwell_rmsnorm_mul3_launch.

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#include "exl3/exl3_ch2.cuh"

#define DF_MIX_NPL 72
#define DF_MIX_MAX_ROWS 9

struct InkMixPtrs {
    const float* p[DF_MIX_MAX_ROWS + 1];
};

// Inkling-2-Mini H=2304 variant, query strip in shared memory. Single-pass
// float4 __ldg read computes ss and raw dot together (2x fewer row reads, 4x
// fewer load ops); precomputing p[j] / rms[j] eliminates ~20K IEEE divisions
// per launch in the output loop.
__device__ __forceinline__ void ink_mix_h2304_body_qc(
        const float* const* __restrict__ s_rows, int nrows,
        const float* __restrict__ q, float* __restrict__ out,
        int embd, float scale, int qc_q, int qc_out,
        float* s_q, float* s_rms, float* s_p) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int embd4 = embd >> 2;
    const float4* q4 = reinterpret_cast<const float4*>(q + (size_t)qc_q * embd);
    float4* sq4 = reinterpret_cast<float4*>(s_q);
    for (int i = threadIdx.x; i < embd4; i += (int)blockDim.x)
        sq4[i] = __ldg(&q4[i]);
    __syncthreads();
    constexpr int kN4 = DF_MIX_NPL / 4; // 18 float4s per lane (2304 / 128)
    for (int j = w; j < nrows; j += nw) {
        const float4* col4 = reinterpret_cast<const float4*>(s_rows[j]);
        float ss = 0.f;
        float dp = 0.f;
#pragma unroll 6
        for (int t = 0; t < kN4; ++t) {
            const int idx = lane + 32 * t;
            const float4 c = __ldg(&col4[idx]);
            const float4 qv = sq4[idx];
            ss += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
            dp += c.x * qv.x + c.y * qv.y + c.z * qv.z + c.w * qv.w;
        }
        for (int m = 16; m; m >>= 1) {
            ss += __shfl_xor_sync(~0u, ss, m);
            dp += __shfl_xor_sync(~0u, dp, m);
        }
        if (lane == 0) {
            const float rms = sqrtf(ss / (float)embd + 1e-6f);
            s_rms[j] = rms;
            s_p[j] = dp / rms;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = -INFINITY;
        for (int j = 0; j < nrows; ++j) { s_p[j] *= scale; mx = fmaxf(mx, s_p[j]); }
        float d = 0.f;
        for (int j = 0; j < nrows; ++j) { s_p[j] = expf(s_p[j] - mx); d += s_p[j]; }
        const float inv_d = 1.f / d;
        for (int j = 0; j < nrows; ++j) s_p[j] = (s_p[j] * inv_d) / s_rms[j];
    }
    __syncthreads();
    float4* out4 = reinterpret_cast<float4*>(out + (size_t)qc_out * embd);
    for (int e4 = blockIdx.x * blockDim.x + threadIdx.x; e4 < embd4; e4 += (int)gridDim.x * (int)blockDim.x) {
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int j = 0; j < nrows; ++j) {
            const float wt = s_p[j];
            const float4 v = __ldg(reinterpret_cast<const float4*>(s_rows[j]) + e4);
            a.x += v.x * wt;
            a.y += v.y * wt;
            a.z += v.z * wt;
            a.w += v.w * wt;
        }
        out4[e4] = a;
    }
}

__device__ __forceinline__ void ink_mix_h2304_body(
        const float* const* __restrict__ s_rows, int nrows,
        const float* __restrict__ q, float* __restrict__ out,
        int embd, float scale, float* s_q, float* s_rms, float* s_p) {
    ink_mix_h2304_body_qc(s_rows, nrows, q, out, embd, scale,
                          (int)blockIdx.y, (int)blockIdx.y, s_q, s_rms, s_p);
}

__global__ void __launch_bounds__(256, 4) inkwell_mix_fused_ptrs_h2304(InkMixPtrs rows,
        const float* __restrict__ q, float* __restrict__ out,
        int embd, int nrows, float scale) {
    __shared__ __align__(16) float s_q[2304];
    __shared__ float s_rms[64];
    __shared__ float s_p[64];
    __shared__ const float* s_rows[DF_MIX_MAX_ROWS];
    if (threadIdx.x < DF_MIX_MAX_ROWS) s_rows[threadIdx.x] = rows.p[threadIdx.x];
    __syncthreads();
    ink_mix_h2304_body(s_rows, min(nrows, DF_MIX_MAX_ROWS), q, out, embd, scale, s_q, s_rms, s_p);
}

// Graph-capture variant: row pointer table + live row count come from
// device memory the host refreshes per visit.
__global__ void __launch_bounds__(256, 4) inkwell_mix_fused_ptrs_h2304_dev(
        const float* const* __restrict__ rows_dev, const int* __restrict__ nrows_dev,
        const float* __restrict__ q, float* __restrict__ out,
        int embd, float scale) {
    __shared__ __align__(16) float s_q[2304];
    __shared__ float s_rms[64];
    __shared__ float s_p[64];
    __shared__ const float* s_rows[DF_MIX_MAX_ROWS];
    for (int j = threadIdx.x; j < DF_MIX_MAX_ROWS; j += (int)blockDim.x)
        s_rows[j] = rows_dev[j];
    __syncthreads();
    const int nrows = min(*nrows_dev, DF_MIX_MAX_ROWS);
    ink_mix_h2304_body(s_rows, nrows, q, out, embd, scale, s_q, s_rms, s_p);
}

// Batched exact variant for speculative verify (B=2..4): grid.y = b * qcols + qc.
// Calls `ink_mix_h2304_body_qc` verbatim with each row pointer shifted by
// `b * embd`, so every output is 0-bit-diff identical to B=1.
extern "C" __global__ void __launch_bounds__(256, 4) inkwell_mix_fused_ptrs_h2304_b_dev(
        const float* const* __restrict__ rows_dev, const int* __restrict__ nrows_dev,
        const float* __restrict__ q, float* __restrict__ out,
        int embd, int qcols, float scale) {
    __shared__ __align__(16) float s_q[2304];
    __shared__ float s_rms[64];
    __shared__ float s_p[64];
    __shared__ const float* s_rows[DF_MIX_MAX_ROWS];
    const int b = (int)blockIdx.y / qcols;
    const int qc = (int)blockIdx.y - b * qcols;
    for (int j = threadIdx.x; j < DF_MIX_MAX_ROWS; j += (int)blockDim.x) {
        const float* base = rows_dev[j];
        s_rows[j] = base ? (base + (size_t)b * embd) : nullptr;
    }
    __syncthreads();
    const int nrows = min(*nrows_dev, DF_MIX_MAX_ROWS);
    ink_mix_h2304_body_qc(s_rows, nrows, q, out, embd, scale,
                          qc, (int)blockIdx.y, s_q, s_rms, s_p);
}

extern "C" __global__ void __launch_bounds__(256, 4) inkwell_mix_fused_ptrs_h2304_b(
        InkMixPtrs rows, const float* __restrict__ q, float* __restrict__ out,
        int embd, int nrows, int qcols, float scale) {
    __shared__ __align__(16) float s_q[2304];
    __shared__ float s_rms[64];
    __shared__ float s_p[64];
    __shared__ const float* s_rows[DF_MIX_MAX_ROWS];
    const int b = (int)blockIdx.y / qcols;
    const int qc = (int)blockIdx.y - b * qcols;
    if (threadIdx.x < DF_MIX_MAX_ROWS) {
        const float* base = rows.p[threadIdx.x];
        s_rows[threadIdx.x] = base ? (base + (size_t)b * embd) : nullptr;
    }
    __syncthreads();
    ink_mix_h2304_body_qc(s_rows, min(nrows, DF_MIX_MAX_ROWS), q, out, embd, scale,
                          qc, (int)blockIdx.y, s_q, s_rms, s_p);
}

struct InkRms3Ptrs {
    const float* x[3];
    const float* w[3];
    float* o[3];
};

// master verbatim (decode_fuse.cuh): three RMS-norm+multiply rows, n=2304.
__global__ void __launch_bounds__(1024) inkwell_rmsnorm_mul3_h2304(InkRms3Ptrs p,
        int n, float eps) {
    __shared__ float s_sum[32];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const int n4 = n >> 2;
    const float4* x4 = (const float4*)p.x[row];
    const float4* w4 = (const float4*)p.w[row];
    float4 xs = make_float4(0.f, 0.f, 0.f, 0.f);
    float tmp = 0.f;
    if (tid < n4) {
        xs = x4[tid];
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) tmp += __shfl_xor_sync(~0u, tmp, off);
    if (lane == 0) s_sum[wid] = tmp;
    __syncthreads();
    tmp = 0.f;
    if (lane < 32) tmp = s_sum[lane];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) tmp += __shfl_xor_sync(~0u, tmp, off);
    const float scale = rsqrtf(tmp / (float)n + eps);
    if (tid < n4) {
        float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
        const float4 m = w4[tid];
        r.x *= m.x;
        r.y *= m.y;
        r.z *= m.z;
        r.w *= m.w;
        ((float4*)p.o[row])[tid] = r;
    }
}

// Batched exact RMS-norm+multiply for speculative verify (B=1..4): mirrors
// `inkwell_rmsnorm_mul3_h2304` verbatim per block so NVCC codegen matches B=1
// bit-for-bit.
extern "C" __global__ void __launch_bounds__(1024) inkwell_rmsnorm_mul_b_h2304(
        InkRms3Ptrs p, int n, int x_bs, int o_bs, float eps) {
    __shared__ float s_sum[32];
    const int row = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const int n4 = n >> 2;
    const float4* x4 = (const float4*)(p.x[row] + (size_t)b * x_bs);
    const float4* w4 = (const float4*)p.w[row];
    float4 xs = make_float4(0.f, 0.f, 0.f, 0.f);
    float tmp = 0.f;
    if (tid < n4) {
        xs = x4[tid];
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) tmp += __shfl_xor_sync(~0u, tmp, off);
    if (lane == 0) s_sum[wid] = tmp;
    __syncthreads();
    tmp = 0.f;
    if (lane < 32) tmp = s_sum[lane];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) tmp += __shfl_xor_sync(~0u, tmp, off);
    const float scale = rsqrtf(tmp / (float)n + eps);
    if (tid < n4) {
        float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
        const float4 m = w4[tid];
        r.x *= m.x;
        r.y *= m.y;
        r.z *= m.z;
        r.w *= m.w;
        ((float4*)(p.o[row] + (size_t)b * o_bs))[tid] = r;
    }
}

// ---- NVCC-compiled grouped prefill CH2 kernels (exact FP32, sm_61) ---------

struct AuxPfGemvGroup {
    unsigned long long trel;
    unsigned long long xh;
    unsigned long long t;
    unsigned int ka;
    unsigned int halfk;
};

template <int KA, int H, int NC, int CH, int TN, int UNROLL = 4>
__device__ __forceinline__ void aux_pf_ch2_chunk(
        const uint32_t* __restrict__ tb, int tn_i, int c, int rows,
        const float* __restrict__ xs, float (&a0)[NC], float (&a1)[NC]) {
    constexpr int NW = 8 * KA + 4 * H;
    const int t = static_cast<int>(threadIdx.x) & 31;
    constexpr int R = 32 * NW;
    int B = (H ? (8 * t + 1) * KA + ((8 * t + 1) >> 1) : (8 * t + 1) * KA) - 16;
    if (B < 0) B += R;
    const int w0 = B >> 5, o = B & 31;
    const size_t stride = static_cast<size_t>(TN) * NW;
    const uint32_t* p = tb + static_cast<size_t>(tn_i) * NW;
#define AUX_PF_SG_D(j) ((j) * KA + H * (((j) + 1) >> 1))
#define AUX_PF_CH2_ACCUM() do { \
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
    const uint32_t* rp0 = p + static_cast<size_t>(tk_lo) * stride + w0;
    if constexpr (TOP32) {
        if constexpr (KA == 2 && H == 0) {
            const int shfl_w1 = (t + 2) & 31;
            const uint32_t sel37 = (o == 2) ? 0x2110u : 0x0776u;
#pragma unroll UNROLL
            for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride) {
                const int kb = (a - tk_lo) * 16 + (t & 3) * 4;
                const uint32_t W0 = __ldg(rp0);
                const uint32_t W1 = __shfl_sync(0xffffffffu, W0, shfl_w1);
                const uint32_t hi = __funnelshift_l(W1, W0, o);
                const uint32_t p37 = __byte_perm(W0, W1, sel37);
                const float f[8] = {
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(hi)),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, AUX_PF_SG_D(1)))),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, AUX_PF_SG_D(2)))),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(p37)),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, AUX_PF_SG_D(4)))),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, AUX_PF_SG_D(5)))),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, AUX_PF_SG_D(6)))),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_lo(p37)),
                };
                AUX_PF_CH2_ACCUM();
            }
        } else {
            const int shfl_w1 = ((t & 7) == 1 ? t + 1 : t + 3) & 31;
#pragma unroll UNROLL
            for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride) {
                const int kb = (a - tk_lo) * 16 + (t & 3) * 4;
                const uint32_t W0 = __ldg(rp0);
                const uint32_t W1 = __shfl_sync(0xffffffffu, W0, shfl_w1);
                const uint32_t hi = __funnelshift_l(W1, W0, o);
                const float f[8] = {
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(hi)),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, AUX_PF_SG_D(1)))),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, AUX_PF_SG_D(2)))),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, AUX_PF_SG_D(3)))),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, AUX_PF_SG_D(4)))),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, AUX_PF_SG_D(5)))),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, AUX_PF_SG_D(6)))),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, AUX_PF_SG_D(7)))),
                };
                AUX_PF_CH2_ACCUM();
            }
        }
    } else if constexpr (KA == 4 && H == 0) {
#pragma unroll UNROLL
        for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride) {
            const int kb = (a - tk_lo) * 16 + (t & 3) * 4;
            const uint32_t W0 = __ldg(rp0);
            const uint32_t W1 = __shfl_sync(0xffffffffu, W0, (t + 1) & 31);
            const uint32_t u04 = __funnelshift_l(W1, W0, 20);
            const uint32_t u26 = __funnelshift_l(W1, W0, 28);
            const uint32_t p15 = __byte_perm(W0, W1, 0x0765u);
            const float f[8] = {
                exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(u04)),
                exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(p15)),
                exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(u26)),
                exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(W1)),
                exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_lo(u04)),
                exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_lo(p15)),
                exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_lo(u26)),
                exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_lo(W1)),
            };
            AUX_PF_CH2_ACCUM();
        }
    } else {
        constexpr bool NEEDS_W2 = (KA == 3 && H == 1);
#pragma unroll UNROLL
        for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride) {
            const int kb = (a - tk_lo) * 16 + (t & 3) * 4;
            const uint32_t W0 = __ldg(rp0);
            const uint32_t W1 = __shfl_sync(0xffffffffu, W0, exl3ch2::ch2_generic_donor<KA, H>(t, 1));
            const uint32_t W2 = NEEDS_W2
                ? __shfl_sync(0xffffffffu, W0, exl3ch2::ch2_generic_donor<KA, H>(t, 2))
                : W1;
            const uint32_t hi = __funnelshift_l(W1, W0, o), lo = __funnelshift_l(W2, W1, o);
            const float f[8] = {
                exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<AUX_PF_SG_D(0)>(hi, lo))),
                exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<AUX_PF_SG_D(1)>(hi, lo))),
                exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<AUX_PF_SG_D(2)>(hi, lo))),
                exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<AUX_PF_SG_D(3)>(hi, lo))),
                exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<AUX_PF_SG_D(4)>(hi, lo))),
                exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<AUX_PF_SG_D(5)>(hi, lo))),
                exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<AUX_PF_SG_D(6)>(hi, lo))),
                exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<AUX_PF_SG_D(7)>(hi, lo))),
            };
            AUX_PF_CH2_ACCUM();
        }
    }
#undef AUX_PF_CH2_ACCUM
#undef AUX_PF_SG_D
}

template <int NC, int KA, int H, int TN>
__device__ __forceinline__ void aux_pf_group_ch2_body(
        const AuxPfGemvGroup* __restrict__ groups, int tk, int tn) {
    constexpr int CH = (NC == 8 ? 32 : 64);
    const AuxPfGemvGroup grp = groups[blockIdx.z];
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
        if (live) aux_pf_ch2_chunk<KA, H, NC, CH, TN>(trel, tn_i, c, rows, xs, a0, a1);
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

#define AUX_PF_CH2_DEF(NC, KA, H, KK, TN) \
    extern "C" __global__ void __launch_bounds__(256, (NC) == 4 ? 4 : ((NC) == 8 ? 3 : 2)) \
    pf_ch2_n##NC##_k##KK##_t##TN(const AuxPfGemvGroup* __restrict__ groups, int tk, int tn) { \
        aux_pf_group_ch2_body<NC, KA, H, TN>(groups, tk, tn); \
    }

#define AUX_PF_CH2_ALL_K(NC, TN) \
    AUX_PF_CH2_DEF(NC, 1, 1, 3, TN) \
    AUX_PF_CH2_DEF(NC, 2, 0, 4, TN) \
    AUX_PF_CH2_DEF(NC, 2, 1, 5, TN) \
    AUX_PF_CH2_DEF(NC, 3, 0, 6, TN) \
    AUX_PF_CH2_DEF(NC, 3, 1, 7, TN) \
    AUX_PF_CH2_DEF(NC, 4, 0, 8, TN)

AUX_PF_CH2_ALL_K(2, 72)
AUX_PF_CH2_ALL_K(2, 144)
AUX_PF_CH2_ALL_K(4, 72)
AUX_PF_CH2_ALL_K(4, 144)
AUX_PF_CH2_ALL_K(8, 72)
AUX_PF_CH2_ALL_K(8, 144)

#undef AUX_PF_CH2_ALL_K
#undef AUX_PF_CH2_DEF

// ---- module runtime ----

extern "C" {
extern const unsigned char ink_ch2aux_cubin_start[];
extern const unsigned char ink_ch2aux_cubin_end[];
}

struct AuxState {
    CUmodule mod = nullptr;
    CUfunction mix = nullptr;
    CUfunction mix_dev = nullptr;
    CUfunction mix_b = nullptr;
    CUfunction mix_b_dev = nullptr;
    CUfunction rms3 = nullptr;
    CUfunction rms_b = nullptr;
    CUfunction pf_ch2[3][6][2] = {};
    bool pf_ch2_ok = false;
    int state = 0;   // 0 uninitialised, 1 enabled, 2 unavailable
};
static AuxState g_aux;

extern "C" int inkwell_aux_init() {
    if (g_aux.state) return g_aux.state == 1;
    g_aux.state = 2;
    if (getenv("INKWELL_NO_AUX_CUBIN")) return 0;
    const size_t bytes = (size_t)(ink_ch2aux_cubin_end - ink_ch2aux_cubin_start);
    if (bytes == 0) return 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess
        || prop.major < 6 || (prop.major == 6 && prop.minor < 1)) return 0;
    cudaFree(0);
    cuInit(0);
    CUresult r = cuModuleLoadData(&g_aux.mod, (const void*)ink_ch2aux_cubin_start);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "ch2aux: disabled: cuModuleLoadData error %d\n", (int)r);
        return 0;
    }
    bool ok = true;
    ok &= cuModuleGetFunction(&g_aux.mix, g_aux.mod,
        "_Z28inkwell_mix_fused_ptrs_h230410InkMixPtrsPKfPfiif") == CUDA_SUCCESS;
    ok &= cuModuleGetFunction(&g_aux.mix_dev, g_aux.mod,
        "_Z32inkwell_mix_fused_ptrs_h2304_devPKPKfPKiS0_Pfif") == CUDA_SUCCESS;
    (void)cuModuleGetFunction(&g_aux.mix_b, g_aux.mod,
        "inkwell_mix_fused_ptrs_h2304_b");
    (void)cuModuleGetFunction(&g_aux.mix_b_dev, g_aux.mod,
        "inkwell_mix_fused_ptrs_h2304_b_dev");
    (void)cuModuleGetFunction(&g_aux.rms_b, g_aux.mod,
        "inkwell_rmsnorm_mul_b_h2304");
    ok &= cuModuleGetFunction(&g_aux.rms3, g_aux.mod,
        "_Z26inkwell_rmsnorm_mul3_h230411InkRms3Ptrsif") == CUDA_SUCCESS;
    if (!ok) {
        fprintf(stderr, "ch2aux: disabled: cuModuleGetFunction failed\n");
        cuModuleUnload(g_aux.mod);
        g_aux.mod = nullptr;
        return 0;
    }
    static const int kNcs[3] = {2, 4, 8};
    static const int kTns[2] = {72, 144};
    bool pf_ok = true;
    for (int nb = 0; nb < 3; ++nb) {
        for (int kb = 0; kb < 6; ++kb) {
            for (int ti = 0; ti < 2; ++ti) {
                char sym[48];
                snprintf(sym, sizeof(sym), "pf_ch2_n%d_k%d_t%d", kNcs[nb], kb + 3, kTns[ti]);
                if (cuModuleGetFunction(&g_aux.pf_ch2[nb][kb][ti], g_aux.mod, sym) != CUDA_SUCCESS) {
                    g_aux.pf_ch2[nb][kb][ti] = nullptr;
                    pf_ok = false;
                }
            }
        }
    }
    g_aux.pf_ch2_ok = pf_ok;
    g_aux.state = 1;
    fprintf(stderr, "ch2aux: enabled cubin=%zu bytes pf_ch2=%d\n",
            bytes, pf_ok ? 1 : 0);
    return 1;
}

// Decode mix through the module. `rows` points at the caller's InkMixPtrs
// value (the kernel takes it by value). Returns 1 when launched, 0 to fall
// back to the runtime-linked kernel.
extern "C" int inkwell_mix_launch(const void* rows, const float* q, float* out,
                                  int embd, int nrows, float scale,
                                  unsigned int xb, unsigned int qcols, void* stream) {
    if (g_aux.state != 1 || g_aux.mix == nullptr) return 0;
    // rows already points at the caller's InkMixPtrs value; the driver
    // copies the struct bytes from it (kernelParams[0] must be the value
    // address, not the address of this pointer variable)
    void* kp[6] = {const_cast<void*>(rows), &q, &out, &embd, &nrows, &scale};
    const CUresult r = cuLaunchKernel(g_aux.mix, xb, qcols, 1, 256, 1, 1,
                                      0, (CUstream)stream, kp, nullptr);
    return r == CUDA_SUCCESS ? 1 : 0;
}

// Decode mix, device row-table variant (graph capture). Returns 1/0.
extern "C" int inkwell_mix_dev_launch(const float* const* rows_dev, const int* nrows_dev,
                                      const float* q, float* out,
                                      int embd, float scale,
                                      unsigned int xb, unsigned int qcols, void* stream) {
    if (g_aux.state != 1 || g_aux.mix_dev == nullptr) return 0;
    void* kp[6] = {&rows_dev, &nrows_dev, &q, &out, &embd, &scale};
    const CUresult r = cuLaunchKernel(g_aux.mix_dev, xb, qcols, 1, 256, 1, 1,
                                      0, (CUstream)stream, kp, nullptr);
    return r == CUDA_SUCCESS ? 1 : 0;
}

// Batched exact decode mix (B=2..4).
extern "C" int inkwell_mix_b_launch(const void* rows, const float* q, float* out,
                                    int embd, int nrows, int qcols, int bsz, float scale,
                                    void* stream) {
    if (g_aux.state != 1 || g_aux.mix_b == nullptr) return 0;
    void* kp[7] = {const_cast<void*>(rows), &q, &out, &embd, &nrows, &qcols, &scale};
    const CUresult r = cuLaunchKernel(g_aux.mix_b, 1, (unsigned int)(bsz * qcols), 1, 256, 1, 1,
                                      0, (CUstream)stream, kp, nullptr);
    return r == CUDA_SUCCESS ? 1 : 0;
}

extern "C" int inkwell_mix_b_dev_launch(const float* const* rows_dev, const int* nrows_dev,
                                        const float* q, float* out,
                                        int embd, int qcols, int bsz, float scale,
                                        void* stream) {
    if (g_aux.state != 1 || g_aux.mix_b_dev == nullptr) return 0;
    void* kp[7] = {&rows_dev, &nrows_dev, &q, &out, &embd, &qcols, &scale};
    const CUresult r = cuLaunchKernel(g_aux.mix_b_dev, 1, (unsigned int)(bsz * qcols), 1, 256, 1, 1,
                                      0, (CUstream)stream, kp, nullptr);
    return r == CUDA_SUCCESS ? 1 : 0;
}

// Three-row RMS-norm+multiply through the module. Returns 1/0.
extern "C" int inkwell_rmsnorm_mul3_launch(const float* const* xs, const float* const* ws,
                                           float* const* outs, int rows, int n, float eps, void* stream) {
    if (g_aux.state != 1 || g_aux.rms3 == nullptr) return 0;
    InkRms3Ptrs p{};
    for (int i = 0; i < rows; ++i) { p.x[i] = xs[i]; p.w[i] = ws[i]; p.o[i] = outs[i]; }
    void* kp[3] = {&p, &n, &eps};
    const CUresult r = cuLaunchKernel(g_aux.rms3, rows, 1, 1, 1024, 1, 1,
                                      0, (CUstream)stream, kp, nullptr);
    return r == CUDA_SUCCESS ? 1 : 0;
}

extern "C" int inkwell_rmsnorm_mul_b_launch(const float* const* xs, const float* const* ws,
                                            float* const* outs, int rows, int n,
                                            int x_bs, int o_bs, float eps, int bsz, void* stream) {
    if (g_aux.state != 1 || g_aux.rms_b == nullptr) return 0;
    InkRms3Ptrs p{};
    for (int i = 0; i < rows; ++i) { p.x[i] = xs[i]; p.w[i] = ws[i]; p.o[i] = outs[i]; }
    void* kp[5] = {&p, &n, &x_bs, &o_bs, &eps};
    const CUresult r = cuLaunchKernel(g_aux.rms_b, rows, (unsigned int)bsz, 1, 1024, 1, 1,
                                      0, (CUstream)stream, kp, nullptr);
    return r == CUDA_SUCCESS ? 1 : 0;
}

// Grouped prefill CH2 GEMV through the NVCC module. Returns 1 when launched,
// 0 to fall back to the runtime-linked clang kernel.
extern "C" int inkwell_aux_pf_group_ch2(const void* groups, int n_groups, int tk,
                                        int tn, int nc, int kk, void* stream) {
    if (g_aux.state != 1 || !g_aux.pf_ch2_ok || n_groups <= 0) return 0;
    if ((tn != 72 && tn != 144) || kk < 3 || kk > 8) return 0;
    const int nb = (nc == 8) ? 2 : ((nc == 4) ? 1 : ((nc == 2) ? 0 : -1));
    if (nb < 0) return 0;
    CUfunction fn = g_aux.pf_ch2[nb][kk - 3][tn == 144 ? 1 : 0];
    if (fn == nullptr) return 0;
    const unsigned int gx = static_cast<unsigned int>((tn + 7) / 8);
    const unsigned int smem = static_cast<unsigned int>(nc * (nc == 8 ? 32 : 64) * 16 * 4);
    const AuxPfGemvGroup* g = static_cast<const AuxPfGemvGroup*>(groups);
    void* kp[3] = {&g, &tk, &tn};
    const CUresult r = cuLaunchKernel(fn, gx, 1, static_cast<unsigned int>(n_groups),
                                      256, 1, 1, smem, static_cast<CUstream>(stream), kp, nullptr);
    return r == CUDA_SUCCESS ? 1 : 0;
}
