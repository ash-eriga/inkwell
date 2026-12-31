// Dedicated NVCC SM_61 cubin module for Inkling-2-Mini speculative decode
// (B = 2..=4). Kept completely separate from `exl3_moe_cubin.cu` so
// `ch2/compact_sm61.py` and the B=1 fast path remain 100% untouched.
//
// Compiled with NVCC `-O3 -std=c++17 -DCH2_UNPATCHED_NVCC` (2-XMAD + LEA.HI
// exact decode, strict IEEE FP32, NO --use_fast_math).
//
// Contains:
//   * `spec_dense_sf_ch2_b<B, KK>`  — rate-specialized, 0 dead branches
//   * `spec_dense_batchf_b<B>`      — batched Q/K/V/R/G, exact per-proj nky
//   * `spec_dense_dual_ka4_b<B>`    — batched KA=4 LoopCD unembed pairs
//   * `spec_moe_m<TN, M>`           — ragged MoE split by multiplicity M=1..4
//                                     so M=1 (76% of union at B=2) runs at full
//                                     lean occupancy with zero register spills!

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "exl3/exl3_ch2.cuh"

extern "C" {
extern const unsigned char ink_exl3spec_cubin_start[];
extern const unsigned char ink_exl3spec_cubin_end[];
}

namespace {

constexpr float SPEC_INV_SQRT128 = 0.08838834764831845f;

__device__ __forceinline__ void spec_cubin_had128_warp(float* __restrict__ v, int ebase) {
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

__device__ __forceinline__ int spec_cubin_perm_slot(int tid) {
    const int r = tid & 15;
    return (tid & ~15) + (((r & 7) >> 1) * 4) + (r & 1) + ((r & 8) ? 2 : 0);
}

// Patchable sm_61 CH2 16-bit products mirroring `exl3_moe_cubin.cu`:
//   * Default (without CH2_UNPATCHED_NVCC): emits the patchable XMAD form that
//     `ch2/compact_spec_sm61.py` rewrites to 2 instructions/window and compacts
//     out of every hot loop.
//   * `-DCH2_UNPATCHED_NVCC` fallback: exact 2-XMAD + LEA.HI (3 insn/window).
__device__ __forceinline__ uint32_t spec_ch2_mul16_lo(uint32_t U) {
#ifdef CH2_UNPATCHED_NVCC
    return exl3ch2::ch2_mul16_lo(U);
#else
    uint32_t r;
    asm("{\n\t.reg .u16 lo, hi;\n\t.reg .u32 t, p;\n\tmov.b32 {lo, hi}, %1;\n\tmul.wide.u16 t, lo, 0xd12d;\n\tmul.wide.u16 p, lo, 0x83dc;\n\tmov.b32 p, {0, p};\n\tadd.u32 %0, p, t;\n\t}"
        : "=r"(r) : "r"(U));
    return r;
#endif
}

__device__ __forceinline__ uint32_t spec_ch2_mul16_hi(uint32_t U) {
#ifdef CH2_UNPATCHED_NVCC
    return exl3ch2::ch2_mul16_hi(U);
#else
    uint32_t t;
    asm("{\n\t.reg .u16 lo, hi;\n\tmov.b32 {lo, hi}, %1;\n\tmul.wide.u16 %0, hi, 0xd12d;\n\t}"
        : "=r"(t) : "r"(U));
    return U * 0x83dcu + t;
#endif
}

// Exact bit-identical 16-tile chunk decode shared across M rows.
template <int KA, int H, int TN, int M, bool USE_CH2, int UNROLL>
__device__ __forceinline__ void spec_cubin_exl3_chunk_m(
        const uint32_t* __restrict__ tb, int tn, int tn_i,
        int tk_lo, int tk_hi, const float xs[M][256],
        float (&a0)[M], float (&a1)[M]) {
    constexpr int NW = 8 * KA + 4 * H;
    const int t = static_cast<int>(threadIdx.x) & 31;
    constexpr int R = 32 * NW;
    int B = (H ? (8 * t + 1) * KA + ((8 * t + 1) >> 1) : (8 * t + 1) * KA) - 16;
    if (B < 0) B += R;
    const int w0 = B >> 5, o = B & 31;
    const size_t stride = static_cast<size_t>(TN ? TN : tn) * NW;
    const uint32_t* p = tb + static_cast<size_t>(tn_i) * NW;

#define SC_SG_D(j) ((j) * KA + H * (((j) + 1) >> 1))
#define SC_CH2_FMA() do { \
        const int kb_loc = (a - tk_lo) * 16 + (t & 3) * 4; \
        _Pragma("unroll") \
        for (int m = 0; m < M; ++m) { \
            const float4 xv = *reinterpret_cast<const float4*>(&xs[m][kb_loc]); \
            a0[m] = fmaf(xv.x, f[0], a0[m]); \
            a0[m] = fmaf(xv.y, f[1], a0[m]); \
            a0[m] = fmaf(xv.z, f[2], a0[m]); \
            a0[m] = fmaf(xv.w, f[3], a0[m]); \
            a1[m] = fmaf(xv.x, f[4], a1[m]); \
            a1[m] = fmaf(xv.y, f[5], a1[m]); \
            a1[m] = fmaf(xv.z, f[6], a1[m]); \
            a1[m] = fmaf(xv.w, f[7], a1[m]); \
        } \
    } while (0)

    if constexpr (USE_CH2) {
        constexpr bool TOP32 = (7 * KA + 4 * H) < 16;
        const uint32_t* rp0 = p + static_cast<size_t>(tk_lo) * stride + w0;
        if constexpr (TOP32) {
            if constexpr (KA == 2 && H == 0) {
                const int shfl_w1 = (t + 2) & 31;
                const uint32_t sel37 = (o == 2) ? 0x2110u : 0x0776u;
#pragma unroll UNROLL
                for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride) {
                    const uint32_t W0 = __ldg(rp0);
                    const uint32_t W1 = __shfl_sync(0xffffffffu, W0, shfl_w1);
                    const uint32_t hi = __funnelshift_l(W1, W0, o);
                    const uint32_t p37 = __byte_perm(W0, W1, sel37);
                    const float f[8] = {
                        exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(hi)),
                        exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(__funnelshift_l(hi, hi, SC_SG_D(1)))),
                        exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(__funnelshift_l(hi, hi, SC_SG_D(2)))),
                        exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(p37)),
                        exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(__funnelshift_l(hi, hi, SC_SG_D(4)))),
                        exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(__funnelshift_l(hi, hi, SC_SG_D(5)))),
                        exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(__funnelshift_l(hi, hi, SC_SG_D(6)))),
                        exl3ch2::ch2_bs_f32(spec_ch2_mul16_lo(p37)),
                    };
                    SC_CH2_FMA();
                }
            } else {
                const int shfl_w1 = ((t & 7) == 1 ? t + 1 : t + 3) & 31;
#pragma unroll UNROLL
                for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride) {
                    const uint32_t W0 = __ldg(rp0);
                    const uint32_t W1 = __shfl_sync(0xffffffffu, W0, shfl_w1);
                    const uint32_t hi = __funnelshift_l(W1, W0, o);
                    const float f[8] = {
                        exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(hi)),
                        exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(__funnelshift_l(hi, hi, SC_SG_D(1)))),
                        exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(__funnelshift_l(hi, hi, SC_SG_D(2)))),
                        exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(__funnelshift_l(hi, hi, SC_SG_D(3)))),
                        exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(__funnelshift_l(hi, hi, SC_SG_D(4)))),
                        exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(__funnelshift_l(hi, hi, SC_SG_D(5)))),
                        exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(__funnelshift_l(hi, hi, SC_SG_D(6)))),
                        exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(__funnelshift_l(hi, hi, SC_SG_D(7)))),
                    };
                    SC_CH2_FMA();
                }
            }
        } else if constexpr (KA == 4 && H == 0) {
#pragma unroll UNROLL
            for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride) {
                const uint32_t W0 = __ldg(rp0);
                const uint32_t W1 = __shfl_sync(0xffffffffu, W0, (t + 1) & 31);
                const uint32_t u04 = __funnelshift_l(W1, W0, 20);
                const uint32_t u26 = __funnelshift_l(W1, W0, 28);
                const uint32_t p15 = __byte_perm(W0, W1, 0x0765u);
                const float f[8] = {
                    exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(u04)),
                    exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(p15)),
                    exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(u26)),
                    exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(W1)),
                    exl3ch2::ch2_bs_f32(spec_ch2_mul16_lo(u04)),
                    exl3ch2::ch2_bs_f32(spec_ch2_mul16_lo(p15)),
                    exl3ch2::ch2_bs_f32(spec_ch2_mul16_lo(u26)),
                    exl3ch2::ch2_bs_f32(spec_ch2_mul16_lo(W1)),
                };
                SC_CH2_FMA();
            }
        } else {
            constexpr bool NEEDS_W2 = (KA == 3 && H == 1);
#pragma unroll UNROLL
            for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride) {
                const uint32_t W0 = __ldg(rp0);
                const uint32_t W1 = __shfl_sync(0xffffffffu, W0, exl3ch2::ch2_generic_donor<KA, H>(t, 1));
                const uint32_t W2 = NEEDS_W2
                    ? __shfl_sync(0xffffffffu, W0, exl3ch2::ch2_generic_donor<KA, H>(t, 2))
                    : W1;
                const uint32_t hi = __funnelshift_l(W1, W0, o);
                const uint32_t lo = __funnelshift_l(W2, W1, o);
                const float f[8] = {
                    exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(exl3ch2::ch2_view<SC_SG_D(0)>(hi, lo))),
                    exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(exl3ch2::ch2_view<SC_SG_D(1)>(hi, lo))),
                    exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(exl3ch2::ch2_view<SC_SG_D(2)>(hi, lo))),
                    exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(exl3ch2::ch2_view<SC_SG_D(3)>(hi, lo))),
                    exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(exl3ch2::ch2_view<SC_SG_D(4)>(hi, lo))),
                    exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(exl3ch2::ch2_view<SC_SG_D(5)>(hi, lo))),
                    exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(exl3ch2::ch2_view<SC_SG_D(6)>(hi, lo))),
                    exl3ch2::ch2_bs_f32(spec_ch2_mul16_hi(exl3ch2::ch2_view<SC_SG_D(7)>(hi, lo))),
                };
                SC_CH2_FMA();
            }
        }
    } else {
        const int w1 = (w0 + 1 == NW) ? 0 : w0 + 1;
        const int w2 = (w1 + 1 == NW) ? 0 : w1 + 1;
        const int r0 = 2 * (t & 3);
        const uint32_t* q = p + static_cast<size_t>(tk_lo) * stride;
#pragma unroll UNROLL
        for (int a = tk_lo; a < tk_hi; ++a, q += stride) {
            const int kb_loc = (a - tk_lo) * 16 + r0;
            const uint32_t W0 = __ldg(q + w0);
            const uint32_t W1 = __ldg(q + w1);
            const uint32_t W2 = __ldg(q + w2);
            const uint32_t hi = __funnelshift_l(W1, W0, o);
            const uint32_t lo = __funnelshift_l(W2, W1, o);
            uint32_t pp[8];
            pp[0] = spec_ch2_mul16_lo(exl3ch2::sgemv_win<SC_SG_D(0)>(hi, lo));
            pp[1] = spec_ch2_mul16_lo(exl3ch2::sgemv_win<SC_SG_D(1)>(hi, lo));
            pp[2] = spec_ch2_mul16_lo(exl3ch2::sgemv_win<SC_SG_D(2)>(hi, lo));
            pp[3] = spec_ch2_mul16_lo(exl3ch2::sgemv_win<SC_SG_D(3)>(hi, lo));
            pp[4] = spec_ch2_mul16_lo(exl3ch2::sgemv_win<SC_SG_D(4)>(hi, lo));
            pp[5] = spec_ch2_mul16_lo(exl3ch2::sgemv_win<SC_SG_D(5)>(hi, lo));
            pp[6] = spec_ch2_mul16_lo(exl3ch2::sgemv_win<SC_SG_D(6)>(hi, lo));
            pp[7] = spec_ch2_mul16_lo(exl3ch2::sgemv_win<SC_SG_D(7)>(hi, lo));
            float f[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                f[j] = static_cast<float>(static_cast<int>(exl3::bytesum_u32(pp[j], 0u)));
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float2 xa = *reinterpret_cast<const float2*>(&xs[m][kb_loc]);
                const float2 xc = *reinterpret_cast<const float2*>(&xs[m][kb_loc + 8]);
                a0[m] = fmaf(xa.x, f[0], a0[m]);
                a0[m] = fmaf(xa.y, f[1], a0[m]);
                a0[m] = fmaf(xc.x, f[2], a0[m]);
                a0[m] = fmaf(xc.y, f[3], a0[m]);
                a1[m] = fmaf(xa.x, f[4], a1[m]);
                a1[m] = fmaf(xa.y, f[5], a1[m]);
                a1[m] = fmaf(xc.x, f[6], a1[m]);
                a1[m] = fmaf(xc.y, f[7], a1[m]);
            }
        }
    }
#undef SC_CH2_FMA
#undef SC_SG_D
}

// ---------------------------------------------------------------------------
// 1. Dense batched EXL3 (rate-specialized sf_ch2, batchf, dual_ka4)
// ---------------------------------------------------------------------------

template <int B, int KK>
__device__ __forceinline__ void spec_cubin_dense_k_body(
        const uint32_t* __restrict__ trel,
        const float* __restrict__ xh,
        const uint16_t* __restrict__ svh,
        float* __restrict__ y,
        float* __restrict__ t,
        int* __restrict__ ctr,
        int tk, int tn, int bx, int ky, int nky) {
    constexpr int UNR = (B <= 2) ? 4 : 2;
    constexpr bool USE_CH2 = (KK >= 6 && KK != 10);
    const int n = tn * 16;
    const int k_stride = tk * 16;
    const int tkc = (tk + nky - 1) / nky;
    const int tk_lo = ky * tkc;
    const int tk_hi = min(tk_lo + tkc, tk);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ __align__(16) float xs[B][256];
    __shared__ float red[B][8];
    __shared__ unsigned int ticket;
    __shared__ __align__(16) float strip[B][128];

    float sxl[B];
    float a0[B];
    float a1[B];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        sxl[b] = 0.f;
        a0[b] = 0.f;
        a1[b] = 0.f;
    }

    const int tn_i = bx * 8 + warp;
    const bool live = tn_i < tn;
    const int slot = USE_CH2 ? spec_cubin_perm_slot(tid) : tid;

    for (int c = tk_lo; c < tk_hi; c += 16) {
        const int rows = min(16, tk_hi - c);
        if (tid < rows * 16) {
            const int e = c * 16 + tid;
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float v = xh[static_cast<size_t>(b) * k_stride + e];
                sxl[b] += v;
                xs[b][slot] = v;
            }
        }
        __syncthreads();
        if (live) {
            if constexpr (KK == 3) spec_cubin_exl3_chunk_m<1, 1, 0, B, false, UNR>(trel, tn, tn_i, c, c + rows, xs, a0, a1);
            else if constexpr (KK == 4) spec_cubin_exl3_chunk_m<2, 0, 0, B, false, UNR>(trel, tn, tn_i, c, c + rows, xs, a0, a1);
            else if constexpr (KK == 5) spec_cubin_exl3_chunk_m<2, 1, 0, B, false, UNR>(trel, tn, tn_i, c, c + rows, xs, a0, a1);
            else if constexpr (KK == 6) spec_cubin_exl3_chunk_m<3, 0, 0, B, true, UNR>(trel, tn, tn_i, c, c + rows, xs, a0, a1);
            else if constexpr (KK == 7) spec_cubin_exl3_chunk_m<3, 1, 0, B, true, UNR>(trel, tn, tn_i, c, c + rows, xs, a0, a1);
            else if constexpr (KK == 8) spec_cubin_exl3_chunk_m<4, 0, 0, B, true, UNR>(trel, tn, tn_i, c, c + rows, xs, a0, a1);
            else if constexpr (KK == 10) spec_cubin_exl3_chunk_m<5, 0, 0, B, false, UNR>(trel, tn, tn_i, c, c + rows, xs, a0, a1);
        }
        __syncthreads();
    }

#pragma unroll
    for (int b = 0; b < B; ++b) {
        float s = sxl[b];
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) red[b][warp] = s;
    }
    __syncthreads();

    float sx[B];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += red[b][i];
        sx[b] = s;
        a0[b] += __shfl_xor_sync(0xffffffffu, a0[b], 1);
        a1[b] += __shfl_xor_sync(0xffffffffu, a1[b], 1);
        a0[b] += __shfl_xor_sync(0xffffffffu, a0[b], 2);
        a1[b] += __shfl_xor_sync(0xffffffffu, a1[b], 2);
    }

    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    const bool wr = live && ((lane & 3) == 0);
    const int scol = warp * 16 + (lane >> 2);

    if (nky == 1) {
        if (tid < 128) {
#pragma unroll
            for (int b = 0; b < B; ++b) strip[b][tid] = 0.f;
        }
        __syncthreads();
        if (wr) {
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float off = koff * sx[b];
                strip[b][scol] = fmaf(kinv, a0[b], off);
                strip[b][scol + 8] = fmaf(kinv, a1[b], off);
            }
        }
        __syncthreads();
    } else {
        if (wr) {
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float off = koff * sx[b];
                float* dst = &t[(static_cast<size_t>(b) * nky + ky) * n + bx * 128 + scol];
                dst[0] = fmaf(kinv, a0[b], off);
                dst[8] = fmaf(kinv, a1[b], off);
            }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) ticket = atomicAdd(&ctr[bx], 1u);
        __syncthreads();
        if (ticket != static_cast<unsigned>(nky) - 1) return;
        __threadfence();
        if (tid == 0) ctr[bx] = 0;
        const int c = bx * 128 + tid;
        if (tid < 128) {
#pragma unroll
            for (int b = 0; b < B; ++b) {
                float v = 0.f;
                if (c < n) {
                    const float* tb = t + static_cast<size_t>(b) * nky * n + c;
                    for (int z = 0; z < nky; ++z) v += __ldcg(&tb[static_cast<size_t>(z) * n]);
                }
                strip[b][tid] = v;
            }
        }
        __syncthreads();
    }

    if (warp < B) {
        const float4 sv = *reinterpret_cast<const float4*>(&strip[warp][lane * 4]);
        float v[4] = {sv.x, sv.y, sv.z, sv.w};
        spec_cubin_had128_warp(v, lane * 4);
        const int c0 = bx * 128 + lane * 4;
        float* yrow = y + static_cast<size_t>(warp) * n;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = c0 + i;
            if (c < n) {
                yrow[c] = v[i] * SPEC_INV_SQRT128 * __half2float(__ushort_as_half(svh[c]));
            }
        }
    }
}

template <int B>
__device__ __forceinline__ void spec_cubin_dense_dyn_body(
        const uint32_t* __restrict__ trel,
        const float* __restrict__ xh,
        const uint16_t* __restrict__ svh,
        float* __restrict__ y,
        int y_bstride,
        float* __restrict__ t,
        int* __restrict__ ctr,
        int tk, int tn, int kk, int bx, int ky, int nky) {
    // Single shared-memory slab & outer loop lifted out of switch(kk) so NVCC
    // allocates 1x smem (~3-6 KB instead of 7x = 33-44 KB!) and keeps register
    // pressure low (~48-56 regs instead of 96-100 regs!).
    constexpr int UNR = (B <= 2) ? 4 : 2;
    const bool use_ch2 = (kk >= 6 && kk != 10);
    const int n = tn * 16;
    const int y_bs = (y_bstride > 0) ? y_bstride : n;
    const int k_stride = tk * 16;
    const int tkc = (tk + nky - 1) / nky;
    const int tk_lo = ky * tkc;
    const int tk_hi = min(tk_lo + tkc, tk);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ __align__(16) float xs[B][256];
    __shared__ float red[B][8];
    __shared__ unsigned int ticket;
    __shared__ __align__(16) float strip[B][128];

    float sxl[B];
    float a0[B];
    float a1[B];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        sxl[b] = 0.f;
        a0[b] = 0.f;
        a1[b] = 0.f;
    }

    const int tn_i = bx * 8 + warp;
    const bool live = tn_i < tn;
    const int slot = use_ch2 ? spec_cubin_perm_slot(tid) : tid;

    for (int c = tk_lo; c < tk_hi; c += 16) {
        const int rows = min(16, tk_hi - c);
        if (tid < rows * 16) {
            const int e = c * 16 + tid;
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float v = xh[static_cast<size_t>(b) * k_stride + e];
                sxl[b] += v;
                xs[b][slot] = v;
            }
        }
        __syncthreads();
        if (live) {
            switch (kk) {
                case 3:  spec_cubin_exl3_chunk_m<1, 1, 0, B, false, UNR>(trel, tn, tn_i, c, c + rows, xs, a0, a1); break;
                case 4:  spec_cubin_exl3_chunk_m<2, 0, 0, B, false, UNR>(trel, tn, tn_i, c, c + rows, xs, a0, a1); break;
                case 5:  spec_cubin_exl3_chunk_m<2, 1, 0, B, false, UNR>(trel, tn, tn_i, c, c + rows, xs, a0, a1); break;
                case 6:  spec_cubin_exl3_chunk_m<3, 0, 0, B, true,  UNR>(trel, tn, tn_i, c, c + rows, xs, a0, a1); break;
                case 7:  spec_cubin_exl3_chunk_m<3, 1, 0, B, true,  UNR>(trel, tn, tn_i, c, c + rows, xs, a0, a1); break;
                case 8:  spec_cubin_exl3_chunk_m<4, 0, 0, B, true,  UNR>(trel, tn, tn_i, c, c + rows, xs, a0, a1); break;
                case 10: spec_cubin_exl3_chunk_m<5, 0, 0, B, false, UNR>(trel, tn, tn_i, c, c + rows, xs, a0, a1); break;
                default: break;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int b = 0; b < B; ++b) {
        float s = sxl[b];
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) red[b][warp] = s;
    }
    __syncthreads();

    float sx[B];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += red[b][i];
        sx[b] = s;
        a0[b] += __shfl_xor_sync(0xffffffffu, a0[b], 1);
        a1[b] += __shfl_xor_sync(0xffffffffu, a1[b], 1);
        a0[b] += __shfl_xor_sync(0xffffffffu, a0[b], 2);
        a1[b] += __shfl_xor_sync(0xffffffffu, a1[b], 2);
    }

    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    const bool wr = live && ((lane & 3) == 0);
    const int scol = warp * 16 + (lane >> 2);

    if (nky == 1) {
        if (tid < 128) {
#pragma unroll
            for (int b = 0; b < B; ++b) strip[b][tid] = 0.f;
        }
        __syncthreads();
        if (wr) {
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float off = koff * sx[b];
                strip[b][scol] = fmaf(kinv, a0[b], off);
                strip[b][scol + 8] = fmaf(kinv, a1[b], off);
            }
        }
        __syncthreads();
    } else {
        if (wr) {
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float off = koff * sx[b];
                float* dst = &t[(static_cast<size_t>(b) * nky + ky) * n + bx * 128 + scol];
                dst[0] = fmaf(kinv, a0[b], off);
                dst[8] = fmaf(kinv, a1[b], off);
            }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) ticket = atomicAdd(&ctr[bx], 1u);
        __syncthreads();
        if (ticket != static_cast<unsigned>(nky) - 1) return;
        __threadfence();
        if (tid == 0) ctr[bx] = 0;
        const int c = bx * 128 + tid;
        if (tid < 128) {
#pragma unroll
            for (int b = 0; b < B; ++b) {
                float v = 0.f;
                if (c < n) {
                    const float* tb = t + static_cast<size_t>(b) * nky * n + c;
                    for (int z = 0; z < nky; ++z) v += __ldcg(&tb[static_cast<size_t>(z) * n]);
                }
                strip[b][tid] = v;
            }
        }
        __syncthreads();
    }

    if (warp < B) {
        const float4 sv = *reinterpret_cast<const float4*>(&strip[warp][lane * 4]);
        float v[4] = {sv.x, sv.y, sv.z, sv.w};
        spec_cubin_had128_warp(v, lane * 4);
        const int c0 = bx * 128 + lane * 4;
        float* yrow = y + static_cast<size_t>(warp) * y_bs;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = c0 + i;
            if (c < n) {
                yrow[c] = v[i] * SPEC_INV_SQRT128 * __half2float(__ushort_as_half(svh[c]));
            }
        }
    }
}

struct SpecBatchYStrides {
    int s[8];
};

struct SpecCubinBatchProj {
    const uint32_t* trel;
    const float* xh;
    const uint16_t* svh;
    float* y;
    float* t;
    int* ctr;
    int tk, tn, ka, halfk, nky, nb;
};

struct SpecCubinBatchArgs {
    SpecCubinBatchProj p[8];
    unsigned int map[512];
    int np, total;
};
static_assert(sizeof(SpecCubinBatchProj) == 72, "SpecCubinBatchProj ABI mismatch");
static_assert(sizeof(SpecCubinBatchArgs) == 2632, "SpecCubinBatchArgs ABI mismatch");

// ---------------------------------------------------------------------------
// 2. Multiplicity-specialized ragged MoE kernels (M = 1, 2, 3, 4)
// ---------------------------------------------------------------------------

template <int TN, int M>
__device__ __forceinline__ void spec_cubin_moe_run_m(
        const uint32_t* __restrict__ trel,
        const float* __restrict__ xh_base,
        float* __restrict__ t_base,
        int tk, int kk, int tn_i, bool live) {
    constexpr int n = TN * 16;
    constexpr int UNR = (M <= 2) ? 4 : 2;
    const int k_stride = tk * 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int slot = spec_cubin_perm_slot(tid);

    __shared__ __align__(16) float xs[M][256];
    __shared__ float red[M][8];

    float sxl[M];
    float a0[M];
    float a1[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        sxl[m] = 0.f;
        a0[m] = 0.f;
        a1[m] = 0.f;
    }
    for (int c = 0; c < tk; c += 16) {
        const int rows = min(16, tk - c);
        if (tid < rows * 16) {
            const int e = c * 16 + tid;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float v = xh_base[static_cast<size_t>(m) * k_stride + e];
                sxl[m] += v;
                xs[m][slot] = v;
            }
        }
        __syncthreads();
        if (live) {
            // Inkling MoE rates are strictly K1.5..K4.0 (kk = 3..8).
            switch (kk) {
                case 3:  spec_cubin_exl3_chunk_m<1, 1, TN, M, true,  UNR>(trel, TN, tn_i, c, c + rows, xs, a0, a1); break;
                case 4:  spec_cubin_exl3_chunk_m<2, 0, TN, M, true,  UNR>(trel, TN, tn_i, c, c + rows, xs, a0, a1); break;
                case 5:  spec_cubin_exl3_chunk_m<2, 1, TN, M, true,  UNR>(trel, TN, tn_i, c, c + rows, xs, a0, a1); break;
                case 6:  spec_cubin_exl3_chunk_m<3, 0, TN, M, true,  UNR>(trel, TN, tn_i, c, c + rows, xs, a0, a1); break;
                case 7:  spec_cubin_exl3_chunk_m<3, 1, TN, M, true,  UNR>(trel, TN, tn_i, c, c + rows, xs, a0, a1); break;
                case 8:  spec_cubin_exl3_chunk_m<4, 0, TN, M, true,  UNR>(trel, TN, tn_i, c, c + rows, xs, a0, a1); break;
                default: spec_cubin_exl3_chunk_m<4, 0, TN, M, true,  UNR>(trel, TN, tn_i, c, c + rows, xs, a0, a1); break;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float s = sxl[m];
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) red[m][warp] = s;
    }
    __syncthreads();
    float sx[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += red[m][i];
        sx[m] = s;
        a0[m] += __shfl_xor_sync(0xffffffffu, a0[m], 1);
        a1[m] += __shfl_xor_sync(0xffffffffu, a1[m], 1);
        a0[m] += __shfl_xor_sync(0xffffffffu, a0[m], 2);
        a1[m] += __shfl_xor_sync(0xffffffffu, a1[m], 2);
    }
    if (live && (lane & 3) == 0) {
        float kinv, koff;
        exl3::affine_consts(kinv, koff);
        const int col = tn_i * 16 + (lane >> 2);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float off = koff * sx[m];
            float* dst = t_base + static_cast<size_t>(m) * n + col;
            dst[0] = fmaf(kinv, a0[m], off);
            dst[8] = fmaf(kinv, a1[m], off);
        }
    }
}

template <int TN, int M>
__device__ __forceinline__ void spec_cubin_moe_entry(
        const int* __restrict__ d_n_union,
        const int* __restrict__ u_off,
        const unsigned long long* __restrict__ u_rows,
        const unsigned char* __restrict__ u_rates,
        const float* __restrict__ xh_a,
        const float* __restrict__ xh_b,
        float* __restrict__ t_a,
        float* __restrict__ t_b,
        const int* __restrict__ d_m_cnt,
        const int* __restrict__ u_m_list,
        int max_u, int tk, int is_gu) {
    int u;
    if (u_m_list != nullptr && d_m_cnt != nullptr) {
        const int idx = static_cast<int>(blockIdx.y);
        if (idx >= d_m_cnt[M - 1]) return;
        u = u_m_list[(M - 1) * max_u + idx];
    } else {
        u = static_cast<int>(blockIdx.y);
        if (u >= *d_n_union) return;
        if ((u_off[u + 1] - u_off[u]) != M) return;
    }
    const int c0 = u_off[u];
    const int zsel = static_cast<int>(blockIdx.z);
    const int row_idx = is_gu ? (zsel ? 3 : 0) : 6;
    const int rate_idx = is_gu ? (zsel ? 2 : 0) : 4;
    const auto* trel = reinterpret_cast<const uint32_t*>(
        static_cast<uintptr_t>(u_rows[static_cast<size_t>(u) * 9 + row_idx]));
    const unsigned char* rp = u_rates + static_cast<size_t>(u) * 6 + rate_idx;
    const int kk = rp[0] * 2 + rp[1];
    const float* xh_base = (zsel ? xh_b : xh_a) + static_cast<size_t>(c0) * tk * 16;
    float* t_base = (zsel ? t_b : t_a) + static_cast<size_t>(c0) * TN * 16;
    const int tn_i = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    spec_cubin_moe_run_m<TN, M>(trel, xh_base, t_base, tk, kk, tn_i, tn_i < TN);
}

template <int B>
__device__ __forceinline__ void spec_cubin_dual_ka4_body(
        const uint32_t* __restrict__ trel,
        const float* __restrict__ xh_fin,
        const float* __restrict__ xh_ref,
        const uint16_t* __restrict__ svh,
        float* __restrict__ y_fin,
        float* __restrict__ y_ref,
        int tk, int tn) {
    constexpr int R2 = 2 * B;
    const int n = tn * 16;
    const int k_stride = tk * 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bx = static_cast<int>(blockIdx.x);
    const int tn_i = bx * 8 + warp;
    const bool live = tn_i < tn;

    __shared__ __align__(16) float xs[R2][256];
    __shared__ float red[R2][8];
    __shared__ __align__(16) float strip[R2][128];

    float sxl[R2];
    float a0[R2];
    float a1[R2];
#pragma unroll
    for (int r = 0; r < R2; ++r) {
        sxl[r] = 0.f;
        a0[r] = 0.f;
        a1[r] = 0.f;
    }

    const int slot = spec_cubin_perm_slot(tid);
    for (int c = 0; c < tk; c += 16) {
        const int rows = min(16, tk - c);
        if (tid < rows * 16) {
            const int e = c * 16 + tid;
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float vf = xh_fin[static_cast<size_t>(b) * k_stride + e];
                const float vr = xh_ref[static_cast<size_t>(b) * k_stride + e];
                sxl[b] += vf;
                xs[b][slot] = vf;
                sxl[B + b] += vr;
                xs[B + b][slot] = vr;
            }
        }
        __syncthreads();
        if (live) {
            spec_cubin_exl3_chunk_m<4, 0, 0, R2, true, 2>(trel, tn, tn_i, c, c + rows, xs, a0, a1);
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < R2; ++r) {
        float s = sxl[r];
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) red[r][warp] = s;
    }
    __syncthreads();

    float sx[R2];
#pragma unroll
    for (int r = 0; r < R2; ++r) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += red[r][i];
        sx[r] = s;
        a0[r] += __shfl_xor_sync(0xffffffffu, a0[r], 1);
        a1[r] += __shfl_xor_sync(0xffffffffu, a1[r], 1);
        a0[r] += __shfl_xor_sync(0xffffffffu, a0[r], 2);
        a1[r] += __shfl_xor_sync(0xffffffffu, a1[r], 2);
    }

    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    const bool wr = live && ((lane & 3) == 0);
    const int scol = warp * 16 + (lane >> 2);
    if (tid < 128) {
#pragma unroll
        for (int r = 0; r < R2; ++r) strip[r][tid] = 0.f;
    }
    __syncthreads();
    if (wr) {
#pragma unroll
        for (int r = 0; r < R2; ++r) {
            const float off = koff * sx[r];
            strip[r][scol] = fmaf(kinv, a0[r], off);
            strip[r][scol + 8] = fmaf(kinv, a1[r], off);
        }
    }
    __syncthreads();
    if (warp < R2) {
        const float4 sv = *reinterpret_cast<const float4*>(&strip[warp][lane * 4]);
        float v[4] = {sv.x, sv.y, sv.z, sv.w};
        spec_cubin_had128_warp(v, lane * 4);
        float* dst = (warp < B)
            ? (y_fin + static_cast<size_t>(warp) * n)
            : (y_ref + static_cast<size_t>(warp - B) * n);
        const int c0 = bx * 128 + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = c0 + i;
            if (c < n) {
                dst[c] = v[i] * SPEC_INV_SQRT128 * __half2float(__ushort_as_half(svh[c]));
            }
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// extern "C" __global__ entry points (unmangled for cuModuleGetFunction)
// ---------------------------------------------------------------------------

#define DEF_SF_CH2(B, KK) \
    extern "C" __global__ void __launch_bounds__(256) sc_sf_b##B##_k##KK( \
            const uint32_t* __restrict__ trel, const float* __restrict__ xh, \
            const uint16_t* __restrict__ svh, float* __restrict__ y, \
            float* __restrict__ t, int* __restrict__ ctr, int tk, int tn) { \
        spec_cubin_dense_k_body<B, KK>(trel, xh, svh, y, t, ctr, tk, tn, \
                                       static_cast<int>(blockIdx.x), \
                                       static_cast<int>(blockIdx.y), \
                                       static_cast<int>(gridDim.y)); \
    }

#define DEF_SF_CH2_B(B) \
    DEF_SF_CH2(B, 3) DEF_SF_CH2(B, 4) DEF_SF_CH2(B, 5) \
    DEF_SF_CH2(B, 6) DEF_SF_CH2(B, 7) DEF_SF_CH2(B, 8) DEF_SF_CH2(B, 10)

DEF_SF_CH2_B(2)
DEF_SF_CH2_B(3)
DEF_SF_CH2_B(4)

#define DEF_BATCHF(B, MINB) \
    extern "C" __global__ void __launch_bounds__(256, MINB) sc_batchf_b##B( \
            const SpecCubinBatchArgs a, const SpecBatchYStrides ys) { \
        if (blockIdx.x >= static_cast<unsigned>(a.total)) return; \
        const unsigned int m = a.map[blockIdx.x]; \
        const int pi = static_cast<int>(m >> 20); \
        const int ky = static_cast<int>((m >> 16) & 15); \
        const int bx = static_cast<int>(m & 0xffffu); \
        const SpecCubinBatchProj pr = a.p[pi]; \
        spec_cubin_dense_dyn_body<B>(pr.trel, pr.xh, pr.svh, pr.y, ys.s[pi], pr.t, pr.ctr, \
                                     pr.tk, pr.tn, pr.ka * 2 + pr.halfk, bx, ky, pr.nky); \
    }

#define DEF_BATCHF_UB(B) \
    extern "C" __global__ void __launch_bounds__(256) sc_batchf_b##B( \
            const SpecCubinBatchArgs a, const SpecBatchYStrides ys) { \
        if (blockIdx.x >= static_cast<unsigned>(a.total)) return; \
        const unsigned int m = a.map[blockIdx.x]; \
        const int pi = static_cast<int>(m >> 20); \
        const int ky = static_cast<int>((m >> 16) & 15); \
        const int bx = static_cast<int>(m & 0xffffu); \
        const SpecCubinBatchProj pr = a.p[pi]; \
        spec_cubin_dense_dyn_body<B>(pr.trel, pr.xh, pr.svh, pr.y, ys.s[pi], pr.t, pr.ctr, \
                                     pr.tk, pr.tn, pr.ka * 2 + pr.halfk, bx, ky, pr.nky); \
    }

DEF_BATCHF(2, 4)
DEF_BATCHF_UB(3)
DEF_BATCHF_UB(4)

#define DEF_DUAL(B) \
    extern "C" __global__ void __launch_bounds__(256) sc_dual_b##B( \
            const uint32_t* __restrict__ trel, const float* __restrict__ xh_fin, \
            const float* __restrict__ xh_ref, const uint16_t* __restrict__ svh, \
            float* __restrict__ y_fin, float* __restrict__ y_ref, int tk, int tn) { \
        spec_cubin_dual_ka4_body<B>(trel, xh_fin, xh_ref, svh, y_fin, y_ref, tk, tn); \
    }

DEF_DUAL(2)
DEF_DUAL(3)
DEF_DUAL(4)

#define DEF_MOE(TN, M, MINB) \
    extern "C" __global__ void __launch_bounds__(256, MINB) sc_moe_t##TN##_m##M( \
            const int* __restrict__ d_n_union, const int* __restrict__ u_off, \
            const unsigned long long* __restrict__ u_rows, \
            const unsigned char* __restrict__ u_rates, \
            const float* __restrict__ xh_a, const float* __restrict__ xh_b, \
            float* __restrict__ t_a, float* __restrict__ t_b, \
            const int* __restrict__ d_m_cnt, const int* __restrict__ u_m_list, \
            int max_u, int tk, int is_gu) { \
        spec_cubin_moe_entry<TN, M>(d_n_union, u_off, u_rows, u_rates, xh_a, xh_b, \
                                    t_a, t_b, d_m_cnt, u_m_list, max_u, tk, is_gu); \
    }

DEF_MOE(72, 1, 5)  DEF_MOE(72, 2, 4)  DEF_MOE(72, 3, 4)  DEF_MOE(72, 4, 4)
DEF_MOE(144, 1, 5) DEF_MOE(144, 2, 4) DEF_MOE(144, 3, 4) DEF_MOE(144, 4, 4)

// ---------------------------------------------------------------------------
// Driver module loader & host launchers
// ---------------------------------------------------------------------------

namespace {

constexpr int kSpecKks[7] = {3, 4, 5, 6, 7, 8, 10};

static int kk_idx(int kk) {
    switch (kk) {
        case 3:  return 0;
        case 4:  return 1;
        case 5:  return 2;
        case 6:  return 3;
        case 7:  return 4;
        case 8:  return 5;
        case 10: return 6;
        default: return -1;
    }
}

struct SpecCubinState {
    CUmodule mod = nullptr;
    CUfunction sf[3][7] = {};
    CUfunction batchf[3] = {};
    CUfunction dual[3] = {};
    CUfunction moe[2][4] = {};  // [tn == 144][m - 1]
    int state = 0;  // 0 uninit, 1 ok, 2 disabled
};
static SpecCubinState g_spec;

}  // namespace

extern "C" int inkwell_spec_cubin_init() {
    if (g_spec.state) return g_spec.state == 1;
    g_spec.state = 2;
    if (getenv("INKWELL_NO_SPEC_CUBIN")) return 0;
    const size_t bytes = static_cast<size_t>(ink_exl3spec_cubin_end - ink_exl3spec_cubin_start);
    if (bytes == 0) return 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || prop.major != 6) return 0;
    cudaFree(0);
    cuInit(0);
    const CUresult r = cuModuleLoadData(&g_spec.mod, static_cast<const void*>(ink_exl3spec_cubin_start));
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "exl3spec: disabled: cuModuleLoadData error %d\n", static_cast<int>(r));
        return 0;
    }
    bool ok = true;
    char sym[64];
    for (int bi = 0; bi < 3; ++bi) {
        const int b = bi + 2;
        for (int ki = 0; ki < 7; ++ki) {
            snprintf(sym, sizeof(sym), "sc_sf_b%d_k%d", b, kSpecKks[ki]);
            ok &= cuModuleGetFunction(&g_spec.sf[bi][ki], g_spec.mod, sym) == CUDA_SUCCESS;
        }
        snprintf(sym, sizeof(sym), "sc_batchf_b%d", b);
        ok &= cuModuleGetFunction(&g_spec.batchf[bi], g_spec.mod, sym) == CUDA_SUCCESS;
        snprintf(sym, sizeof(sym), "sc_dual_b%d", b);
        ok &= cuModuleGetFunction(&g_spec.dual[bi], g_spec.mod, sym) == CUDA_SUCCESS;
    }
    for (int ti = 0; ti < 2; ++ti) {
        const int tn = ti ? 144 : 72;
        for (int m = 1; m <= 4; ++m) {
            snprintf(sym, sizeof(sym), "sc_moe_t%d_m%d", tn, m);
            ok &= cuModuleGetFunction(&g_spec.moe[ti][m - 1], g_spec.mod, sym) == CUDA_SUCCESS;
        }
    }
    if (!ok) {
        fprintf(stderr, "exl3spec: disabled: cuModuleGetFunction failed\n");
        cuModuleUnload(g_spec.mod);
        g_spec.mod = nullptr;
        return 0;
    }
    g_spec.state = 1;
    fprintf(stderr, "exl3spec: enabled fatbin=%zu bytes\n", bytes);
    return 1;
}

extern "C" int inkwell_spec_cubin_dense_sf_ch2_b(
        const uint32_t* trel, const float* xh, const uint16_t* svh,
        float* y, float* t, int* ctr,
        int tk, int tn, int ka, int halfk, int nky, int bsz, void* stream) {
    if (g_spec.state != 1 || bsz < 2 || bsz > 4) return 0;
    const int ki = kk_idx(ka * 2 + halfk);
    if (ki < 0) return 0;
    CUfunction fn = g_spec.sf[bsz - 2][ki];
    void* kp[8] = {&trel, &xh, &svh, &y, &t, &ctr, &tk, &tn};
    const CUresult r = cuLaunchKernel(fn, static_cast<unsigned>((tn + 7) / 8),
                                      static_cast<unsigned>(nky), 1,
                                      256, 1, 1, 0, static_cast<CUstream>(stream), kp, nullptr);
    return r == CUDA_SUCCESS ? 1 : 0;
}

extern "C" int inkwell_spec_cubin_dense_batchf_b(
        const void* args, const int* y_bstrides, int bsz, void* stream) {
    if (g_spec.state != 1 || bsz < 2 || bsz > 4) return 0;
    const auto* ba = static_cast<const SpecCubinBatchArgs*>(args);
    SpecBatchYStrides ys = {};
    if (y_bstrides) {
        for (int i = 0; i < 8; ++i) ys.s[i] = y_bstrides[i];
    }
    CUfunction fn = g_spec.batchf[bsz - 2];
    void* kp[2] = {const_cast<void*>(args), &ys};
    const CUresult r = cuLaunchKernel(fn, static_cast<unsigned>(ba->total), 1, 1,
                                      256, 1, 1, 0, static_cast<CUstream>(stream), kp, nullptr);
    return r == CUDA_SUCCESS ? 1 : 0;
}

extern "C" int inkwell_spec_cubin_dense_dual_ka4_b(
        const uint32_t* trel, const float* xh_fin, const float* xh_ref,
        const uint16_t* svh, float* y_fin, float* y_ref,
        int tk, int tn, int bsz, void* stream) {
    if (g_spec.state != 1 || bsz < 2 || bsz > 4) return 0;
    CUfunction fn = g_spec.dual[bsz - 2];
    void* kp[8] = {&trel, &xh_fin, &xh_ref, &svh, &y_fin, &y_ref, &tk, &tn};
    const CUresult r = cuLaunchKernel(fn, static_cast<unsigned>((tn + 7) / 8), 1, 1,
                                      256, 1, 1, 0, static_cast<CUstream>(stream), kp, nullptr);
    return r == CUDA_SUCCESS ? 1 : 0;
}

extern "C" int inkwell_spec_cubin_moe_ragged_gemv_s_range(
        const int* d_n_union, const int* u_off,
        const unsigned long long* u_rows, const unsigned char* u_rates,
        const float* xh_a, const float* xh_b, float* t_a, float* t_b,
        const int* d_m_cnt, const int* u_m_list, const int* h_m_cnt,
        int tk, int tn, int is_gu, int max_u, int m_lo, int m_hi, void* stream) {
    if (g_spec.state != 1 || (tn != 72 && tn != 144) || m_lo < 1 || m_hi > 4 || m_lo > m_hi) return 0;
    const int ti = (tn == 144) ? 1 : 0;
    const unsigned gx = static_cast<unsigned>((tn + 7) / 8);
    const unsigned gz = static_cast<unsigned>(is_gu ? 2 : 1);
    void* kp[13] = {&d_n_union, &u_off, &u_rows, &u_rates, &xh_a, &xh_b, &t_a, &t_b,
                    &d_m_cnt, &u_m_list, &max_u, &tk, &is_gu};
    for (int m = m_lo; m <= m_hi; ++m) {
        unsigned gy = static_cast<unsigned>(max_u);
        if (h_m_cnt != nullptr && u_m_list != nullptr && d_m_cnt != nullptr) {
            const int cnt = h_m_cnt[m - 1];
            if (cnt <= 0) continue;
            gy = static_cast<unsigned>(cnt);
        }
        const CUresult r = cuLaunchKernel(g_spec.moe[ti][m - 1], gx, gy, gz,
                                          256, 1, 1, 0, static_cast<CUstream>(stream), kp, nullptr);
        if (r != CUDA_SUCCESS) return 0;
    }
    return 1;
}

extern "C" int inkwell_spec_cubin_moe_ragged_gemv_s(
        const int* d_n_union, const int* u_off,
        const unsigned long long* u_rows, const unsigned char* u_rates,
        const float* xh_a, const float* xh_b, float* t_a, float* t_b,
        const int* d_m_cnt, const int* u_m_list, const int* h_m_cnt,
        int tk, int tn, int is_gu, int max_u, int max_m, void* stream) {
    return inkwell_spec_cubin_moe_ragged_gemv_s_range(
        d_n_union, u_off, u_rows, u_rates, xh_a, xh_b, t_a, t_b,
        d_m_cnt, u_m_list, h_m_cnt, tk, tn, is_gu, max_u, 1, max_m, stream);
}
