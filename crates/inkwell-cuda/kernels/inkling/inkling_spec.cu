// Bit-exact batched (B=2..4) and ragged MoE kernels for Inkling-2-Mini
// speculative verification on sm_61 (GTX 1060 6 GB).
//
// Correctness contract:
//   * EVERY kernel reproduces serial B=1 decode bit-for-bit (0 ULP, identical
//     `to_bits()` f32 outputs and identical router expert IDs).
//   * Rolling 16-tile (256-float) shared-memory slabs preserve the exact
//     stride-256 `sx[b]` summation order of B=1 `gemv_sf_ch2`, `gemv_batchf`,
//     and `gemv_moe_s_ch2_kernel`.
//   * Exact per-projection split-K `nky` is preserved on dense GEMVs using
//     deterministic `for (z = 0; z < nky; ++z)` reduction (NO `atomicAdd`).
//   * Ragged MoE GEMV runs `nky = 1` over deduplicated union experts with
//     exact consumer count `nc = u_off[u+1] - u_off[u]` in 1..B.
//   * `exl3_moe_cubin.cu` and `ch2/compact_sm61.py` remain completely untouched.

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../exl3/exl3_ch2.cuh"
#include "inkling.h"
#include "inkling_common.cuh"
#include "inkling_k8v4.cuh"

namespace {

constexpr float INV_SQRT128 = 0.08838834764831845f;
constexpr int SPEC_MAX_B = 4;
constexpr int SPEC_DP_NS_MAX = 2048;
constexpr int SPEC_V_TILE = 128;
constexpr int SPEC_MAX_QG = 3;
constexpr int SPEC_MAX_SPLIT = 512;
constexpr int SPEC_GQA_HD = 128;
constexpr int SPEC_MIX_MAX_ROWS = 9;
constexpr int SPEC_MIX_NPL = 72;

// Physical row in a bounded sliding-window KV ring. `cap == 0` keeps the
// linear full-attention layout unchanged.
__device__ __forceinline__ int spec_ring_row(int row, int cap) {
    if (cap <= 0) return row;
    const int r = row % cap;
    return r < 0 ? r + cap : r;
}

// ---------------------------------------------------------------------------
// Shared Hadamard & bit-exact EXL3 decode helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ void spec_had128_warp(float* __restrict__ v, int ebase) {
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

__device__ __forceinline__ int spec_perm_slot(int tid) {
    const int r = tid & 15;
    return (tid & ~15) + (((r & 7) >> 1) * 4) + (r & 1) + ((r & 8) ? 2 : 0);
}

// One 16-tile chunk of CH2 decode (kk in 6..8 for dense, 3..8 for MoE) shared
// across M rows. Decodes f[0..7] once per tile row and executes the exact
// same 8 fmaf instructions in identical order per row m in 0..M-1.
template <int KA, int H, int TN, int M, bool USE_CH2>
__device__ __forceinline__ void spec_exl3_chunk_m(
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

#define SPEC_SG_D(j) ((j) * KA + H * (((j) + 1) >> 1))
#define SPEC_CH2_FMA() do { \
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

    if (USE_CH2) {
        constexpr bool TOP32 = (7 * KA + 4 * H) < 16;
        const uint32_t* rp0 = p + static_cast<size_t>(tk_lo) * stride + w0;
        if (TOP32) {
            if (KA == 2 && H == 0) {
                const int shfl_w1 = (t + 2) & 31;
                const uint32_t sel37 = (o == 2) ? 0x2110u : 0x0776u;
#pragma unroll 2
                for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride) {
                    const uint32_t W0 = __ldg(rp0);
                    const uint32_t W1 = __shfl_sync(0xffffffffu, W0, shfl_w1);
                    const uint32_t hi = __funnelshift_l(W1, W0, o);
                    const uint32_t p37 = __byte_perm(W0, W1, sel37);
                    const float f[8] = {
                        exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(hi)),
                        exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, SPEC_SG_D(1)))),
                        exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, SPEC_SG_D(2)))),
                        exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(p37)),
                        exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, SPEC_SG_D(4)))),
                        exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, SPEC_SG_D(5)))),
                        exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, SPEC_SG_D(6)))),
                        exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_lo(p37)),
                    };
                    SPEC_CH2_FMA();
                }
            } else {
                const int shfl_w1 = ((t & 7) == 1 ? t + 1 : t + 3) & 31;
#pragma unroll 2
                for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride) {
                    const uint32_t W0 = __ldg(rp0);
                    const uint32_t W1 = __shfl_sync(0xffffffffu, W0, shfl_w1);
                    const uint32_t hi = __funnelshift_l(W1, W0, o);
                    const float f[8] = {
                        exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(hi)),
                        exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, SPEC_SG_D(1)))),
                        exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, SPEC_SG_D(2)))),
                        exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, SPEC_SG_D(3)))),
                        exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, SPEC_SG_D(4)))),
                        exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, SPEC_SG_D(5)))),
                        exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, SPEC_SG_D(6)))),
                        exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(__funnelshift_l(hi, hi, SPEC_SG_D(7)))),
                    };
                    SPEC_CH2_FMA();
                }
            }
        } else if (KA == 4 && H == 0) {
#pragma unroll 2
            for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride) {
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
                SPEC_CH2_FMA();
            }
        } else {
            const bool needs_w2 = (KA == 3 && H == 1);
#pragma unroll 2
            for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride) {
                const uint32_t W0 = __ldg(rp0);
                const uint32_t W1 = __shfl_sync(0xffffffffu, W0, exl3ch2::ch2_generic_donor<KA, H>(t, 1));
                const uint32_t W2 = needs_w2
                    ? __shfl_sync(0xffffffffu, W0, exl3ch2::ch2_generic_donor<KA, H>(t, 2))
                    : W1;
                const uint32_t hi = __funnelshift_l(W1, W0, o);
                const uint32_t lo = __funnelshift_l(W2, W1, o);
                const float f[8] = {
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<SPEC_SG_D(0)>(hi, lo))),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<SPEC_SG_D(1)>(hi, lo))),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<SPEC_SG_D(2)>(hi, lo))),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<SPEC_SG_D(3)>(hi, lo))),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<SPEC_SG_D(4)>(hi, lo))),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<SPEC_SG_D(5)>(hi, lo))),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<SPEC_SG_D(6)>(hi, lo))),
                    exl3ch2::ch2_bs_f32(exl3ch2::ch2_mul16_hi(exl3ch2::ch2_view<SPEC_SG_D(7)>(hi, lo))),
                };
                SPEC_CH2_FMA();
            }
        }
    } else {
        // sgemv_run path (dense kk = 3, 4, 5, 10; unpermuted xs)
        const int w1 = (w0 + 1 == NW) ? 0 : w0 + 1;
        const int w2 = (w1 + 1 == NW) ? 0 : w1 + 1;
        const int r0 = 2 * (t & 3);
        const uint32_t* q = p + static_cast<size_t>(tk_lo) * stride;
#pragma unroll 2
        for (int a = tk_lo; a < tk_hi; ++a, q += stride) {
            const int kb_loc = (a - tk_lo) * 16 + r0;
            const uint32_t W0 = __ldg(q + w0);
            const uint32_t W1 = __ldg(q + w1);
            const uint32_t W2 = __ldg(q + w2);
            const uint32_t hi = __funnelshift_l(W1, W0, o);
            const uint32_t lo = __funnelshift_l(W2, W1, o);
            uint32_t pp[8];
            pp[0] = exl3ch2::sgemv_mul16(exl3ch2::sgemv_win<SPEC_SG_D(0)>(hi, lo));
            pp[1] = exl3ch2::sgemv_mul16(exl3ch2::sgemv_win<SPEC_SG_D(1)>(hi, lo));
            pp[2] = exl3ch2::sgemv_mul16(exl3ch2::sgemv_win<SPEC_SG_D(2)>(hi, lo));
            pp[3] = exl3ch2::sgemv_mul16(exl3ch2::sgemv_win<SPEC_SG_D(3)>(hi, lo));
            pp[4] = exl3ch2::sgemv_mul16(exl3ch2::sgemv_win<SPEC_SG_D(4)>(hi, lo));
            pp[5] = exl3ch2::sgemv_mul16(exl3ch2::sgemv_win<SPEC_SG_D(5)>(hi, lo));
            pp[6] = exl3ch2::sgemv_mul16(exl3ch2::sgemv_win<SPEC_SG_D(6)>(hi, lo));
            pp[7] = exl3ch2::sgemv_mul16(exl3ch2::sgemv_win<SPEC_SG_D(7)>(hi, lo));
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
#undef SPEC_CH2_FMA
#undef SPEC_SG_D
}

// ---------------------------------------------------------------------------
// 1. Batched exact dense EXL3: gemv_sf_ch2_b<B>, gemv_batchf_b<B>, dual_ka4_b<B>
// ---------------------------------------------------------------------------

template <int B>
__device__ __forceinline__ void spec_dense_sf_ch2_body(
        const uint32_t* __restrict__ trel,
        const float* __restrict__ xh,
        const uint16_t* __restrict__ svh,
        float* __restrict__ y,
        float* __restrict__ t,
        int* __restrict__ ctr,
        int tk, int tn, int ka, int halfk,
        int bx, int ky, int nky) {
    const int n = tn * 16;
    const int k_stride = tk * 16;
    const int tkc = (tk + nky - 1) / nky;
    const int tk_lo = ky * tkc;
    const int tk_hi = min(tk_lo + tkc, tk);
    const int kk = ka * 2 + halfk;
    const bool use_ch2 = (kk >= 6 && kk != 10);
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
    const int slot = use_ch2 ? spec_perm_slot(tid) : tid;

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
                case 3:  spec_exl3_chunk_m<1, 1, 0, B, false>(trel, tn, tn_i, c, c + rows, xs, a0, a1); break;
                case 4:  spec_exl3_chunk_m<2, 0, 0, B, false>(trel, tn, tn_i, c, c + rows, xs, a0, a1); break;
                case 5:  spec_exl3_chunk_m<2, 1, 0, B, false>(trel, tn, tn_i, c, c + rows, xs, a0, a1); break;
                case 6:  spec_exl3_chunk_m<3, 0, 0, B, true >(trel, tn, tn_i, c, c + rows, xs, a0, a1); break;
                case 7:  spec_exl3_chunk_m<3, 1, 0, B, true >(trel, tn, tn_i, c, c + rows, xs, a0, a1); break;
                case 8:  spec_exl3_chunk_m<4, 0, 0, B, true >(trel, tn, tn_i, c, c + rows, xs, a0, a1); break;
                case 10: spec_exl3_chunk_m<5, 0, 0, B, false>(trel, tn, tn_i, c, c + rows, xs, a0, a1); break;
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
        spec_had128_warp(v, lane * 4);
        const int c0 = bx * 128 + lane * 4;
        float* yrow = y + static_cast<size_t>(warp) * n;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = c0 + i;
            if (c < n) {
                yrow[c] = v[i] * INV_SQRT128 * __half2float(__ushort_as_half(svh[c]));
            }
        }
    }
}

template <int B>
__global__ void __launch_bounds__(256) spec_dense_gemv_sf_ch2_b(
        const uint32_t* __restrict__ trel,
        const float* __restrict__ xh,
        const uint16_t* __restrict__ svh,
        float* __restrict__ y,
        float* __restrict__ t,
        int* __restrict__ ctr,
        int tk, int tn, int ka, int halfk) {
    spec_dense_sf_ch2_body<B>(trel, xh, svh, y, t, ctr, tk, tn, ka, halfk,
                              static_cast<int>(blockIdx.x),
                              static_cast<int>(blockIdx.y),
                              static_cast<int>(gridDim.y));
}

struct SpecDenseBatchProj {
    const uint32_t* trel;
    const float* xh;
    const uint16_t* svh;
    float* y;
    float* t;
    int* ctr;
    int tk, tn, ka, halfk, nky, nb;
};

struct SpecDenseBatchArgs {
    SpecDenseBatchProj p[8];
    unsigned int map[512];
    int np, total;
};

template <int B>
__global__ void __launch_bounds__(256) spec_dense_gemv_batchf_b(const SpecDenseBatchArgs a) {
    if (blockIdx.x >= static_cast<unsigned>(a.total)) return;
    const unsigned int m = a.map[blockIdx.x];
    const int pi = static_cast<int>(m >> 20);
    const int ky = static_cast<int>((m >> 16) & 15);
    const int bx = static_cast<int>(m & 0xffffu);
    const SpecDenseBatchProj pr = a.p[pi];
    spec_dense_sf_ch2_body<B>(pr.trel, pr.xh, pr.svh, pr.y, pr.t, pr.ctr,
                              pr.tk, pr.tn, pr.ka, pr.halfk, bx, ky, pr.nky);
}

// Dual-row KA=4 (4-bit) unembed for LoopCD across B tokens (2*B inputs sharing
// one trellis pass, nky=1). Bit-exact with B serial dual_ka4 launches.
template <int B>
__global__ void __launch_bounds__(256) spec_dense_gemv_sf_ch2_dual_ka4_b(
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

    const int slot = spec_perm_slot(tid);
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
            spec_exl3_chunk_m<4, 0, 0, R2, true>(trel, tn, tn_i, c, c + rows, xs, a0, a1);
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
        spec_had128_warp(v, lane * 4);
        float* dst = (warp < B)
            ? (y_fin + static_cast<size_t>(warp) * n)
            : (y_ref + static_cast<size_t>(warp - B) * n);
        const int c0 = bx * 128 + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = c0 + i;
            if (c < n) {
                dst[c] = v[i] * INV_SQRT128 * __half2float(__ushort_as_half(svh[c]));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Ragged MoE EXL3 (B=2..4, deduplicated union, exact B=1 math, nky=1)
// ---------------------------------------------------------------------------

__device__ __forceinline__ unsigned long long spec_dp_slot_off(
        int local_slot, int n_small,
        unsigned long long small_stride, unsigned long long large_stride) {
    if (local_slot < n_small)
        return static_cast<unsigned long long>(local_slot) * small_stride;
    return static_cast<unsigned long long>(n_small) * small_stride
         + static_cast<unsigned long long>(local_slot - n_small) * large_stride;
}

// Builds the deduplicated union of up to B*8 routed experts on GPU (1 warp).
// When `tag != nullptr`, also resolves each unique expert in the device pager
// and marks misses pending so `spec_moe_ragged_dp_fill` stages each unique
// missing expert exactly once.
__global__ void __launch_bounds__(32) spec_moe_ragged_build(
        const int* __restrict__ ids,       // [B][8]
        int bsz,
        const unsigned long long* __restrict__ rtab,
        const unsigned char* __restrict__ ttab,
        int* __restrict__ d_n_union,
        int* __restrict__ u_ids,           // [max_u]
        int* __restrict__ u_off,           // [max_u + 1]
        int* __restrict__ u_tok,           // [B * 8]
        int* __restrict__ u_slot,          // [B * 8]
        int* __restrict__ u_of_c,          // [B * 8]
        int* __restrict__ bs_to_c,         // [B * 8]
        int* __restrict__ bs_to_u,         // [B * 8]
        int* __restrict__ d_m_cnt,         // [4] optional multiplicity counts
        int* __restrict__ u_m_list,        // [4 * max_u] optional compact u indices
        unsigned long long* __restrict__ u_rows,  // [max_u * 9]
        unsigned char* __restrict__ u_rates,      // [max_u * 6]
        int* __restrict__ tag,
        int* __restrict__ cnt,
        int* __restrict__ mm_u,            // [128][2 * max_u]
        unsigned char* __restrict__ cache,
        unsigned long long region_off,
        unsigned long long small_stride,
        unsigned long long slot_stride,
        int n_small, int nslots, int slot_base, int key_base, int ring,
        int max_u,
        int* __restrict__ pctl,
        unsigned long long* __restrict__ hm,
        const unsigned long long* __restrict__ bytes_tab,
        unsigned long long miss_lo,        // experts 0..63 awaiting H2D
        unsigned long long miss_hi,        // experts 64..127 awaiting H2D
        int* __restrict__ d_hit_cnt,       // [4] optional; enables the split
        int* __restrict__ u_hit_list,      // [4 * max_u]
        int* __restrict__ d_miss_cnt,      // [4]
        int* __restrict__ u_miss_list,     // [4 * max_u]
        unsigned char* __restrict__ u_is_miss) {  // [max_u]
    const int lane = static_cast<int>(threadIdx.x) & 31;
    __shared__ int s_uid[32];
    __shared__ int s_map[32];
    __shared__ int s_miss[32];
    __shared__ int s_e[32];
    __shared__ int s_first_to_u[32];
    __shared__ int s_u_of_idx[32];
    __shared__ int s_cnt[32];
    __shared__ int s_off[33];
    __shared__ int s_tag[SPEC_DP_NS_MAX];
    __shared__ unsigned s_claim[SPEC_DP_NS_MAX / 32];

    // Warp-parallel deduplication and CSR packing (total = bsz * 8 <= 32).
    // Preserves exact first-appearance union order and ascending (b, s)
    // consumer order identically to the serial reference.
    const int total = bsz * 8;
    const int e_lane = (lane < total) ? ids[lane] : -1;
    if (lane < total) s_e[lane] = e_lane;
    __syncwarp();
    int first = lane;
    if (lane < total) {
        for (int j = 0; j < lane; ++j) {
            if (s_e[j] == e_lane) { first = j; break; }
        }
    }
    const bool is_first = (lane < total) && (first == lane);
    const unsigned first_mask = __ballot_sync(0xffffffffu, is_first);
    const int nu = __popc(first_mask);
    const int u_of_first = __popc(first_mask & ((1u << lane) - 1u));
    if (is_first) {
        s_uid[u_of_first] = e_lane;
        u_ids[u_of_first] = e_lane;
        s_first_to_u[lane] = u_of_first;
    }
    __syncwarp();
    const int u_lane = (lane < total) ? s_first_to_u[first] : -1;
    if (lane < total) s_u_of_idx[lane] = u_lane;
    __syncwarp();
    int rank_in_u = 0;
    int cnt_of_u = 0;
    if (lane < total) {
        for (int j = 0; j < total; ++j) {
            if (s_u_of_idx[j] == u_lane) {
                if (j < lane) ++rank_in_u;
                ++cnt_of_u;
            }
        }
    }
    if (is_first) s_cnt[u_of_first] = cnt_of_u;
    __syncwarp();
    if (d_m_cnt != nullptr && u_m_list != nullptr) {
#pragma unroll
        for (int m = 1; m <= 4; ++m) {
            const bool is_m = (lane < nu) && ((m < 4) ? (s_cnt[lane] == m) : (s_cnt[lane] >= 4));
            const unsigned mask_m = __ballot_sync(0xffffffffu, is_m);
            const int cnt_m = __popc(mask_m);
            if (is_m) {
                const int idx = __popc(mask_m & ((1u << lane) - 1u));
                u_m_list[(m - 1) * max_u + idx] = lane;
            }
            if (lane == 0) d_m_cnt[m - 1] = cnt_m;
        }
        __syncwarp();
    }
    // Same buckets split by residency, so hits can launch before misses land.
    if (d_hit_cnt != nullptr) {
        bool miss = false;
        if (lane < nu) {
            const int e = s_uid[lane];
            miss = (((e < 64 ? miss_lo : miss_hi) >> (e & 63)) & 1ull) != 0ull;
            u_is_miss[lane] = miss ? 1 : 0;
        }
        const unsigned below = (1u << lane) - 1u;
#pragma unroll
        for (int m = 1; m <= 4; ++m) {
            const bool is_m = (lane < nu) && ((m < 4) ? (s_cnt[lane] == m) : (s_cnt[lane] >= 4));
            const unsigned hit_m = __ballot_sync(0xffffffffu, is_m && !miss);
            const unsigned miss_m = __ballot_sync(0xffffffffu, is_m && miss);
            if (is_m && miss) u_miss_list[(m - 1) * max_u + __popc(miss_m & below)] = lane;
            if (is_m && !miss) u_hit_list[(m - 1) * max_u + __popc(hit_m & below)] = lane;
            if (lane == 0) {
                d_hit_cnt[m - 1] = __popc(hit_m);
                d_miss_cnt[m - 1] = __popc(miss_m);
            }
        }
        __syncwarp();
    }
    int cval = (lane < nu) ? s_cnt[lane] : 0;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int add = __shfl_up_sync(0xffffffffu, cval, off);
        if (lane >= off) cval += add;
    }
    if (lane == 0) {
        s_off[0] = 0;
        u_off[0] = 0;
        *d_n_union = nu;
    }
    if (lane < nu) {
        s_off[lane + 1] = cval;
        u_off[lane + 1] = cval;
    }
    __syncwarp();
    if (lane < total) {
        const int c = s_off[u_lane] + rank_in_u;
        u_tok[c] = lane >> 3;
        u_slot[c] = lane & 7;
        u_of_c[c] = u_lane;
        bs_to_c[lane] = c;
        bs_to_u[lane] = u_lane;
    }
    __syncwarp();

    if (tag == nullptr) {
        // Union-only mode (parity tests supply pre-resolved pointers).
        for (int u = lane; u < nu; u += 32) {
            const int e = s_uid[u];
            const unsigned long long* t = rtab + static_cast<size_t>(e) * 9;
            const unsigned char* r = ttab + static_cast<size_t>(e) * 8;
            for (int k = 0; k < 9; ++k) u_rows[static_cast<size_t>(u) * 9 + k] = t[k];
            for (int k = 0; k < 6; ++k) u_rates[static_cast<size_t>(u) * 6 + k] = r[k];
        }
        return;
    }

    for (int j = lane; j < nslots; j += 32) s_tag[j] = tag[j];
    for (int j = lane; j < (nslots + 31) / 32; j += 32) s_claim[j] = 0u;
    __syncwarp();

    int nhits = 0;
    for (int u = 0; u < nu; ++u) {
        const int e = s_uid[u] + key_base;
        int v = -1;
        for (int c = 0; c < nslots && v < 0; c += 32) {
            const int j = c + lane;
            const unsigned m = __ballot_sync(0xffffffffu, j < nslots && s_tag[j] == e);
            if (m) v = c + __ffs(m) - 1;
        }
        if (lane == 0) cnt[e] += 1;
        if (v >= 0) {
            if (lane == 0) { s_map[u] = slot_base + v; s_miss[u] = 0; nhits += 1; }
            atomicOr(&s_claim[v >> 5], 1u << (v & 31));
        } else if (lane == 0) {
            s_map[u] = -1;
            s_miss[u] = 1;
        }
    }
    __syncwarp();

    for (int u = 0; u < nu; ++u) {
        if (!s_miss[u]) continue;
        const int e = s_uid[u] + key_base;
        int pv = -1;
        for (int c = 0; c < nslots && pv < 0; c += 32) {
            const int j = c + lane;
            const unsigned m = __ballot_sync(0xffffffffu, j < nslots && s_tag[j] == -e - 2);
            if (m) pv = c + __ffs(m) - 1;
        }
        if (pv >= 0) {
            if (lane == 0) s_map[u] = -1;
            continue;
        }
        const bool is_large = bytes_tab[e] > small_stride;
        const int lo = is_large ? n_small : 0;
        const int hi = is_large ? nslots : (n_small > 0 ? n_small : nslots);
        int v = -1;
        for (int c = lo; c < hi && v < 0; c += 32) {
            const int j = c + lane;
            const bool freej = j < hi && s_tag[j] == -1
                && !(s_claim[j >> 5] & (1u << (j & 31)));
            const unsigned m = __ballot_sync(0xffffffffu, freej);
            if (m) v = c + __ffs(m) - 1;
        }
        if (v < 0) {
            int best = -1;
            int bestc = 0x7fffffff;
            for (int c = lo; c < hi; c += 32) {
                const int j = c + lane;
                int jc = 0x7fffffff;
                int jj = -1;
                if (j < hi && !(s_claim[j >> 5] & (1u << (j & 31)))) {
                    const int t2 = s_tag[j];
                    if (t2 >= 0) { jj = j; jc = cnt[t2]; }
                }
                for (int off = 16; off > 0; off >>= 1) {
                    const int oc = __shfl_xor_sync(0xffffffffu, jc, off);
                    const int oj = __shfl_xor_sync(0xffffffffu, jj, off);
                    if (oc < jc || (oc == jc && oj < jj)) { jc = oc; jj = oj; }
                }
                if (jj >= 0 && jc < bestc) { bestc = jc; best = jj; }
            }
            if (best >= 0) { s_tag[best] = -1; v = best; }
        }
        if (v < 0) {
            if (lane == 0) s_map[u] = -1;
            continue;
        }
        s_tag[v] = -e - 2;
        pctl[slot_base + v] = 0;
        if (lane == 0) { s_map[u] = slot_base + v; s_miss[u] = 1; }
        s_claim[v >> 5] |= 1u << (v & 31);
        __syncwarp();
    }
    __syncwarp();
    for (int j = lane; j < nslots; j += 32) tag[j] = s_tag[j];
    if (lane == 0) {
        atomicAdd(hm + 0, static_cast<unsigned long long>(nhits));
        atomicAdd(hm + 1, static_cast<unsigned long long>(nu - nhits));
    }
    for (int u = lane; u < nu; u += 32) {
        const int mslot = s_map[u];
        mm_u[ring * 2 * max_u + u] = mslot;
        mm_u[ring * 2 * max_u + max_u + u] = s_miss[u];
        const int e = s_uid[u];
        const unsigned long long* t = rtab + static_cast<size_t>(e) * 9;
        const unsigned char* r = ttab + static_cast<size_t>(e) * 8;
        unsigned char* rd = u_rates + static_cast<size_t>(u) * 6;
        for (int k = 0; k < 6; ++k) rd[k] = r[k];
        unsigned long long* wd = u_rows + static_cast<size_t>(u) * 9;
        if (mslot >= 0) {
            const unsigned long long d0 = reinterpret_cast<unsigned long long>(
                cache + region_off
                + spec_dp_slot_off(mslot - slot_base, n_small, small_stride, slot_stride));
            const unsigned long long d1 = d0 + (t[3] - t[0]);
            const unsigned long long d2 = d0 + (t[6] - t[0]);
            wd[0] = d0; wd[1] = d0 + (t[1] - t[0]); wd[2] = d0 + (t[2] - t[0]);
            wd[3] = d1; wd[4] = d1 + (t[4] - t[3]); wd[5] = d1 + (t[5] - t[3]);
            wd[6] = d2; wd[7] = d2 + (t[7] - t[6]); wd[8] = d2 + (t[8] - t[6]);
        } else {
            for (int k = 0; k < 9; ++k) wd[k] = t[k];
        }
    }
}

__global__ void __launch_bounds__(256) spec_moe_ragged_dp_fill(
        const unsigned long long* __restrict__ rtab,
        const int* __restrict__ d_n_union,
        const int* __restrict__ u_ids,
        const int* __restrict__ mm_u,
        int* __restrict__ tag,
        int* __restrict__ pctl,
        unsigned char* __restrict__ cache,
        unsigned long long region_off,
        unsigned long long small_stride,
        unsigned long long slot_stride,
        int n_small,
        const unsigned long long* __restrict__ bytes_tab,
        unsigned long long* __restrict__ fill_bytes,
        int key_base, int slot_base, int parts, int ring, int max_u) {
    const int u = static_cast<int>(blockIdx.x);
    if (u >= *d_n_union) return;
    const int part = static_cast<int>(blockIdx.y);
    const int mslot = mm_u[ring * 2 * max_u + u];
    if (mslot < 0 || mm_u[ring * 2 * max_u + max_u + u] != 1) return;
    const int e = u_ids[u];
    const unsigned long long src = rtab[static_cast<size_t>(e) * 9];
    const size_t n = static_cast<size_t>(bytes_tab[key_base + e]);
    unsigned char* dst = cache + region_off
        + spec_dp_slot_off(mslot - slot_base, n_small, small_stride, slot_stride);
    const size_t chunk = (n + static_cast<size_t>(parts) * 4 - 1) / (static_cast<size_t>(parts) * 4) * 4;
    const size_t b0 = static_cast<size_t>(part) * chunk;
    if (b0 < n) {
        const size_t b1 = (b0 + chunk > n) ? n : (b0 + chunk);
        const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src + b0);
        uint32_t* d4 = reinterpret_cast<uint32_t*>(dst + b0);
        const size_t wcnt = (b1 - b0) >> 2;
        for (size_t w = threadIdx.x; w < wcnt; w += blockDim.x) d4[w] = s4[w];
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const int done = atomicAdd(&pctl[mslot], 1) + 1;
        if (done == parts) {
            tag[mslot - slot_base] = key_base + e;
            atomicAdd(fill_bytes, static_cast<unsigned long long>(n));
        }
    }
}

// Gate + up had_in for all B*8 consumers (grid.y = B*8, grid.z = 2).
__global__ void spec_moe_ragged_had_in(
        const float* __restrict__ fcur_n,    // [B][k]
        const int* __restrict__ u_tok,       // [B*8]
        const int* __restrict__ u_of_c,      // [B*8]
        const unsigned long long* __restrict__ u_rows,
        float* __restrict__ xh_g,            // [B*8][k]
        float* __restrict__ xh_u,            // [B*8][k]
        int k) {
    const int seg = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c = static_cast<int>(blockIdx.y);
    const int proj = static_cast<int>(blockIdx.z);  // 0=gate, 1=up
    const int bse = seg * 128;
    if (bse >= k) return;
    const int tok = u_tok[c];
    const int u = u_of_c[c];
    const auto* suh = reinterpret_cast<const uint16_t*>(
        static_cast<uintptr_t>(u_rows[static_cast<size_t>(u) * 9 + (proj ? 4 : 1)]));
    const float* xr = fcur_n + static_cast<size_t>(tok) * k;
    const int e0 = bse + lane * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int ei = e0 + i;
        v[i] = (ei < k) ? xr[ei] * __half2float(__ushort_as_half(suh[ei])) : 0.f;
    }
    spec_had128_warp(v, lane * 4);
    float* dst = (proj ? xh_u : xh_g) + static_cast<size_t>(c) * k;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int ei = e0 + i;
        if (ei < k) dst[ei] = v[i] * INV_SQRT128;
    }
}

// Gate + up had_in filtered by expert multiplicity [m_lo, m_hi] and, when
// `u_is_miss` is given, by residency (`filter`: 0 = all, 1 = hits, 2 = misses).
__global__ void spec_moe_ragged_had_in_range(
        const float* __restrict__ fcur_n,    // [B][k]
        const int* __restrict__ u_tok,       // [B*8]
        const int* __restrict__ u_of_c,      // [B*8]
        const int* __restrict__ u_off,       // [max_u + 1]
        const unsigned long long* __restrict__ u_rows,
        float* __restrict__ xh_g,            // [B*8][k]
        float* __restrict__ xh_u,            // [B*8][k]
        int k, int m_lo, int m_hi,
        const unsigned char* __restrict__ u_is_miss, int filter) {
    const int seg = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c = static_cast<int>(blockIdx.y);
    const int proj = static_cast<int>(blockIdx.z);  // 0=gate, 1=up
    const int bse = seg * 128;
    if (bse >= k) return;
    const int u = u_of_c[c];
    const int m = u_off[u + 1] - u_off[u];
    if (m < m_lo || m > m_hi) return;
    if (u_is_miss != nullptr && filter != 0 && (u_is_miss[u] != 0) != (filter == 2)) return;
    const int tok = u_tok[c];
    const auto* suh = reinterpret_cast<const uint16_t*>(
        static_cast<uintptr_t>(u_rows[static_cast<size_t>(u) * 9 + (proj ? 4 : 1)]));
    const float* xr = fcur_n + static_cast<size_t>(tok) * k;
    const int e0 = bse + lane * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int ei = e0 + i;
        v[i] = (ei < k) ? xr[ei] * __half2float(__ushort_as_half(suh[ei])) : 0.f;
    }
    spec_had128_warp(v, lane * 4);
    float* dst = (proj ? xh_u : xh_g) + static_cast<size_t>(c) * k;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int ei = e0 + i;
        if (ei < k) dst[ei] = v[i] * INV_SQRT128;
    }
}

template <int TN, int M>
__device__ __forceinline__ void spec_moe_ragged_run_m(
        const uint32_t* __restrict__ trel,
        const float* __restrict__ xh_base,
        float* __restrict__ t_base,
        int tk, int kk, int tn_i, bool live) {
    constexpr int n = TN * 16;
    const int k_stride = tk * 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int slot = spec_perm_slot(tid);
    const bool use_ch2 = (kk >= 3 && kk <= 8);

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
            const int sdst = use_ch2 ? slot : tid;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float v = xh_base[static_cast<size_t>(m) * k_stride + e];
                sxl[m] += v;
                xs[m][sdst] = v;
            }
        }
        __syncthreads();
        if (live) {
            switch (kk) {
                case 3:  spec_exl3_chunk_m<1, 1, TN, M, true >(trel, TN, tn_i, c, c + rows, xs, a0, a1); break;
                case 4:  spec_exl3_chunk_m<2, 0, TN, M, true >(trel, TN, tn_i, c, c + rows, xs, a0, a1); break;
                case 5:  spec_exl3_chunk_m<2, 1, TN, M, true >(trel, TN, tn_i, c, c + rows, xs, a0, a1); break;
                case 6:  spec_exl3_chunk_m<3, 0, TN, M, true >(trel, TN, tn_i, c, c + rows, xs, a0, a1); break;
                case 7:  spec_exl3_chunk_m<3, 1, TN, M, true >(trel, TN, tn_i, c, c + rows, xs, a0, a1); break;
                case 8:  spec_exl3_chunk_m<4, 0, TN, M, true >(trel, TN, tn_i, c, c + rows, xs, a0, a1); break;
                case 10: spec_exl3_chunk_m<5, 0, TN, M, false>(trel, TN, tn_i, c, c + rows, xs, a0, a1); break;
                default: spec_exl3_chunk_m<4, 0, TN, M, true >(trel, TN, tn_i, c, c + rows, xs, a0, a1); break;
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

// Ragged MoE EXL3 GEMV: grid (ceil(TN/8), max_u, nsel).
// `nsel = 2` for gate+up (TN=72, tk=144), `nsel = 1` for down (TN=144, tk=72).
template <int TN>
__global__ void __launch_bounds__(256) spec_moe_ragged_gemv_s(
        const int* __restrict__ d_n_union,
        const int* __restrict__ u_off,
        const unsigned long long* __restrict__ u_rows,
        const unsigned char* __restrict__ u_rates,
        const float* __restrict__ xh_a,
        const float* __restrict__ xh_b,
        float* __restrict__ t_a,
        float* __restrict__ t_b,
        int tk, int is_gu) {
    const int u = static_cast<int>(blockIdx.y);
    if (u >= *d_n_union) return;
    const int c0 = u_off[u];
    const int nc = u_off[u + 1] - c0;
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
    const bool live = tn_i < TN;

    if (nc == 1) {
        spec_moe_ragged_run_m<TN, 1>(trel, xh_base, t_base, tk, kk, tn_i, live);
    } else if (nc == 2) {
        spec_moe_ragged_run_m<TN, 2>(trel, xh_base, t_base, tk, kk, tn_i, live);
    } else if (nc == 3) {
        spec_moe_ragged_run_m<TN, 3>(trel, xh_base, t_base, tk, kk, tn_i, live);
    } else {
        // B is bounded to 4; handle >4 conservatively via sliding 4-row chunks.
        int off = 0;
        while (off < nc) {
            const int rem = nc - off;
            const float* xb = xh_base + static_cast<size_t>(off) * tk * 16;
            float* tb = t_base + static_cast<size_t>(off) * TN * 16;
            if (rem >= 4) {
                spec_moe_ragged_run_m<TN, 4>(trel, xb, tb, tk, kk, tn_i, live);
                off += 4;
            } else if (rem == 3) {
                spec_moe_ragged_run_m<TN, 3>(trel, xb, tb, tk, kk, tn_i, live);
                off += 3;
            } else if (rem == 2) {
                spec_moe_ragged_run_m<TN, 2>(trel, xb, tb, tk, kk, tn_i, live);
                off += 2;
            } else {
                spec_moe_ragged_run_m<TN, 1>(trel, xb, tb, tk, kk, tn_i, live);
                off += 1;
            }
        }
    }
}

__global__ void spec_moe_ragged_epilogue_gu_had_in(
        const float* __restrict__ t_g,
        const float* __restrict__ t_u,
        const int* __restrict__ u_of_c,
        const unsigned long long* __restrict__ u_rows,
        float* __restrict__ xh_d,
        int n, float beta, float lin_beta) {
    const int seg = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c = static_cast<int>(blockIdx.y);
    const int bse = seg * 128;
    if (bse >= n) return;
    const int u = u_of_c[c];
    const int e0 = bse + lane * 4;
    float g[4], upv[4];
    const float* gp = t_g + static_cast<size_t>(c) * n + e0;
    const float* up = t_u + static_cast<size_t>(c) * n + e0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        g[i] = (e0 + i < n) ? gp[i] : 0.f;
        upv[i] = (e0 + i < n) ? up[i] : 0.f;
    }
    spec_had128_warp(g, lane * 4);
    spec_had128_warp(upv, lane * 4);
    const auto* svhg = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(u_rows[static_cast<size_t>(u) * 9 + 2]));
    const auto* svhu = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(u_rows[static_cast<size_t>(u) * 9 + 5]));
    const auto* suhd = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(u_rows[static_cast<size_t>(u) * 9 + 7]));
    const uint2 wg = *reinterpret_cast<const uint2*>(svhg + e0);
    const uint2 wu = *reinterpret_cast<const uint2*>(svhu + e0);
    const uint2 wd = *reinterpret_cast<const uint2*>(suhd + e0);
    const float gs[4] = {
        __half2float(__ushort_as_half(static_cast<uint16_t>(wg.x & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(wg.x >> 16))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(wg.y & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(wg.y >> 16))),
    };
    const float us[4] = {
        __half2float(__ushort_as_half(static_cast<uint16_t>(wu.x & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(wu.x >> 16))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(wu.y & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(wu.y >> 16))),
    };
    const float ds[4] = {
        __half2float(__ushort_as_half(static_cast<uint16_t>(wd.x & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(wd.x >> 16))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(wd.y & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(wd.y >> 16))),
    };
    float h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gate = __fmul_rn(__fmul_rn(g[i], INV_SQRT128), gs[i]);
        const float up_s = __fmul_rn(__fmul_rn(upv[i], INV_SQRT128), us[i]);
        const float a = (beta * tanhf(gate / beta)) / (1.f + expf(-gate));
        const float b = lin_beta * tanhf(up_s / lin_beta);
        h[i] = (e0 + i < n) ? (a * b) * ds[i] : 0.f;
    }
    spec_had128_warp(h, lane * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int ei = e0 + i;
        if (ei < n) xh_d[static_cast<size_t>(c) * n + ei] = h[i] * INV_SQRT128;
    }
}

__global__ void spec_moe_ragged_epilogue_gu_had_in_range(
        const float* __restrict__ t_g,
        const float* __restrict__ t_u,
        const int* __restrict__ u_of_c,
        const int* __restrict__ u_off,
        const unsigned long long* __restrict__ u_rows,
        float* __restrict__ xh_d,
        int n, float beta, float lin_beta,
        int m_lo, int m_hi,
        const unsigned char* __restrict__ u_is_miss, int filter) {
    const int seg = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c = static_cast<int>(blockIdx.y);
    const int bse = seg * 128;
    if (bse >= n) return;
    const int u = u_of_c[c];
    const int m = u_off[u + 1] - u_off[u];
    if (m < m_lo || m > m_hi) return;
    if (u_is_miss != nullptr && filter != 0 && (u_is_miss[u] != 0) != (filter == 2)) return;
    const int e0 = bse + lane * 4;
    float g[4], upv[4];
    const float* gp = t_g + static_cast<size_t>(c) * n + e0;
    const float* up = t_u + static_cast<size_t>(c) * n + e0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        g[i] = (e0 + i < n) ? gp[i] : 0.f;
        upv[i] = (e0 + i < n) ? up[i] : 0.f;
    }
    spec_had128_warp(g, lane * 4);
    spec_had128_warp(upv, lane * 4);
    const auto* svhg = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(u_rows[static_cast<size_t>(u) * 9 + 2]));
    const auto* svhu = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(u_rows[static_cast<size_t>(u) * 9 + 5]));
    const auto* suhd = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(u_rows[static_cast<size_t>(u) * 9 + 7]));
    const uint2 wg = *reinterpret_cast<const uint2*>(svhg + e0);
    const uint2 wu = *reinterpret_cast<const uint2*>(svhu + e0);
    const uint2 wd = *reinterpret_cast<const uint2*>(suhd + e0);
    const float gs[4] = {
        __half2float(__ushort_as_half(static_cast<uint16_t>(wg.x & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(wg.x >> 16))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(wg.y & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(wg.y >> 16))),
    };
    const float us[4] = {
        __half2float(__ushort_as_half(static_cast<uint16_t>(wu.x & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(wu.x >> 16))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(wu.y & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(wu.y >> 16))),
    };
    const float ds[4] = {
        __half2float(__ushort_as_half(static_cast<uint16_t>(wd.x & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(wd.x >> 16))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(wd.y & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(wd.y >> 16))),
    };
    float h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gate = __fmul_rn(__fmul_rn(g[i], INV_SQRT128), gs[i]);
        const float up_s = __fmul_rn(__fmul_rn(upv[i], INV_SQRT128), us[i]);
        const float a = (beta * tanhf(gate / beta)) / (1.f + expf(-gate));
        const float b = lin_beta * tanhf(up_s / lin_beta);
        h[i] = (e0 + i < n) ? (a * b) * ds[i] : 0.f;
    }
    spec_had128_warp(h, lane * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int ei = e0 + i;
        if (ei < n) xh_d[static_cast<size_t>(c) * n + ei] = h[i] * INV_SQRT128;
    }
}

// Fused down had_out + exact slot-ordered (0..7) weighted sum per token b.
__global__ void __launch_bounds__(256) spec_moe_ragged_had_out_wsum(
        const float* __restrict__ t_d,
        const int* __restrict__ bs_to_c,
        const int* __restrict__ bs_to_u,
        const unsigned long long* __restrict__ u_rows,
        const float* __restrict__ route_out,  // [B][16] (weights at 0..7)
        float* __restrict__ out,              // [B][n]
        int n) {
    __shared__ float s_dn[8][128];
    const int seg = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int s = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int e0 = seg * 128 + lane * 4;
    const int c_idx = bs_to_c[b * 8 + s];
    const int u = bs_to_u[b * 8 + s];
    float v[4];
    const float* tp = t_d + static_cast<size_t>(c_idx) * n + e0;
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = (e0 + i < n) ? tp[i] : 0.f;
    spec_had128_warp(v, lane * 4);
    const auto* svh = reinterpret_cast<const uint16_t*>(
        static_cast<uintptr_t>(u_rows[static_cast<size_t>(u) * 9 + 8]));
    const uint2 sv = *reinterpret_cast<const uint2*>(svh + e0);
    const float hs[4] = {
        __half2float(__ushort_as_half(static_cast<uint16_t>(sv.x & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(sv.x >> 16))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(sv.y & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(sv.y >> 16))),
    };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_dn[s][lane * 4 + i] = __fmul_rn(__fmul_rn(v[i], INV_SQRT128), hs[i]);
    }
    __syncthreads();
    if (threadIdx.x < 128) {
        const int col = seg * 128 + static_cast<int>(threadIdx.x);
        if (col < n) {
            const float* w8 = route_out + static_cast<size_t>(b) * 16;
            float acc = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) acc += w8[k] * s_dn[k][threadIdx.x];
            out[static_cast<size_t>(b) * n + col] = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Causal batched attn_qkvr_prep, exact/split attention, conv_post
// ---------------------------------------------------------------------------

__device__ __forceinline__ float spec_clip_factor(float c, float thr) {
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

__device__ __forceinline__ float spec_bf16_lo(unsigned int u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float spec_bf16_hi(unsigned int u) { return __uint_as_float(u & 0xffff0000u); }

// Causal batched qkvr_prep for B tokens:
//   * Q and R heads run per token `b` (blockIdx.y = b).
//   * K and V heads run sequentially `b = 0..B-1` inside blockIdx.y = 0,
//     updating the 4-tap conv state in registers and saving post-`b` state
//     into `conv_snap[b]` for `b < B - 1` (live `state` gets post-`B-1`).
//   * Sink projection + relative-bias gather runs per token `b` with exact
//     causal `nkv_b` and `pos_b`.
__global__ void __launch_bounds__(256) spec_attn_qkvr_prep_causal_b(
        const float* __restrict__ proj, int proj_bstride, int nmax,
        const float* __restrict__ dynkv, int dynkv_bstride,
        const float* __restrict__ kw, const float* __restrict__ vw,
        const float* __restrict__ qw, const float* __restrict__ rw,
        const float* __restrict__ tau_b,  // [B] or null
        float* __restrict__ state,        // [6 * ch] live state
        float* __restrict__ conv_snap,    // [B-1][6 * ch] rollback snapshots (may be null)
        int k_region_off, int v_region_off,
        float* __restrict__ out, int out_bstride,
        const int* __restrict__ kvpos0,   // [1] base append row
        void* __restrict__ kdst, void* __restrict__ vdst, __half* __restrict__ mdst,
        int kvcap, int hd, int nh, int hkv, int nrel,
        float conv_scale, float qk_thr, float rel_thr,
        int hk_rot, int hv_rot,
        const float* __restrict__ pkv_pat,
        unsigned char* __restrict__ pkv_idx,
        const int* __restrict__ pkv_npat,
        const unsigned short* __restrict__ sink_w,
        const float* __restrict__ sink_inp, int sink_inp_bstride,
        const unsigned short* __restrict__ sink_rel_bias,
        const int* __restrict__ sink_pos0, // [1] absolute pos of token 0
        const int* __restrict__ sink_nkv0, // [1] nkv of token 0 (may be null)
        int sink_bias_off, int sink_ystride, int sink_nkv_static, int sink_ncols2,
        int sink_mode, int sink_swa, int sink_rel_extent,
        int bsz) {
    __shared__ __align__(16) float s_conv[128];
    __shared__ float s_sr[16];
    __shared__ float s_sinkbuf[32];
    __shared__ float s_sink;
    const int head_blk = static_cast<int>(blockIdx.x);
    const int i = static_cast<int>(threadIdx.x);
    const int b_y = static_cast<int>(blockIdx.y);

    if (head_blk < nh) {
        const int h = head_blk;
        const float* pb = proj + static_cast<size_t>(b_y) * proj_bstride;
        float* ob = out + static_cast<size_t>(b_y) * out_bstride;
        float c = 0.f;
        if (i < hd) {
            c = pb[static_cast<size_t>(h) * hd + i];
            if (qw) c *= qw[static_cast<size_t>(h) * hd + i];
        }
        const float f = spec_clip_factor(c, qk_thr);
        if (i < hd) {
            float y = c * f;
            if (tau_b) y *= tau_b[b_y];
            ob[static_cast<size_t>(h) * hd + i] = y;
        }
        return;
    }

    if (head_blk < nh + hkv) {
        if (b_y != 0) return;
        const int h = head_blk - nh;
        const int ch = hd * hkv;
        float* st = state + 3 * static_cast<size_t>(k_region_off);
        const int c_idx = h * hd + i;
        float x0 = 0.f, x1 = 0.f, x2 = 0.f;
        if (i < hd) {
            x0 = st[3 * c_idx];
            x1 = st[3 * c_idx + 1];
            x2 = st[3 * c_idx + 2];
        }
        const int pos_base = kvpos0[0];
        for (int b = 0; b < bsz; ++b) {
            const float* x_in = proj + static_cast<size_t>(b) * proj_bstride + 3 * static_cast<size_t>(nmax);
            const float* dyn = dynkv ? (dynkv + static_cast<size_t>(b) * dynkv_bstride) : nullptr;
            if (i < hd) {
                const float x3 = x_in[c_idx];
                float acc = kw[4 * c_idx] * x0 + kw[4 * c_idx + 1] * x1
                          + kw[4 * c_idx + 2] * x2 + kw[4 * c_idx + 3] * x3;
                if (dyn) {
                    acc += dyn[4 * h] * x3 + dyn[4 * h + 1] * x2
                         + dyn[4 * h + 2] * x1 + dyn[4 * h + 3] * x0;
                }
                x0 = x1; x1 = x2; x2 = x3;
                if (b < bsz - 1 && conv_snap) {
                    float* sn = conv_snap + static_cast<size_t>(b) * 6 * ch + 3 * static_cast<size_t>(k_region_off);
                    sn[3 * c_idx] = x0; sn[3 * c_idx + 1] = x1; sn[3 * c_idx + 2] = x2;
                }
                s_conv[i] = (x3 + acc) * conv_scale;
            }
            __syncthreads();
            const float c = (i < hd) ? s_conv[i] : 0.f;
            const float f = spec_clip_factor(c, qk_thr);
            const float y = (i < hd) ? (c * f) : 0.f;
            if (i < hd) {
                float* ob = out + static_cast<size_t>(b) * out_bstride;
                ob[static_cast<size_t>(nh) * hd + static_cast<size_t>(h) * hd + i] = y;
                if (kdst && !mdst) {
                    const int pos = pos_base + b;
                    const int row = spec_ring_row(pos, kvcap);
                    if (pos >= 0 && row < kvcap)
                        static_cast<__half*>(kdst)[(static_cast<size_t>(h) * kvcap + row) * hd + i] = __float2half(y);
                }
            }
            if (kdst && mdst) {
                __syncthreads();
                if (i < hd) s_conv[i] = y;
                __syncthreads();
                const int pos = pos_base + b;
                const int row = spec_ring_row(pos, kvcap);
                if (pos >= 0 && row < kvcap) {
                    ink_k8v4_quantize_k(
                        s_conv, i,
                        static_cast<signed char*>(kdst) + (static_cast<size_t>(h) * kvcap + row) * hd,
                        mdst + (static_cast<size_t>(h) * kvcap + row) * 6,
                        hk_rot);
                }
            }
            __syncthreads();
        }
        if (i < hd) {
            st[3 * c_idx] = x0;
            st[3 * c_idx + 1] = x1;
            st[3 * c_idx + 2] = x2;
        }
        return;
    }

    if (head_blk < nh + 2 * hkv) {
        if (b_y != 0) return;
        const int h = head_blk - nh - hkv;
        const int ch = hd * hkv;
        float* st = state + 3 * static_cast<size_t>(v_region_off);
        const int c_idx = h * hd + i;
        float x0 = 0.f, x1 = 0.f, x2 = 0.f;
        if (i < hd) {
            x0 = st[3 * c_idx];
            x1 = st[3 * c_idx + 1];
            x2 = st[3 * c_idx + 2];
        }
        const int pos_base = kvpos0[0];
        for (int b = 0; b < bsz; ++b) {
            const float* x_in = proj + static_cast<size_t>(b) * proj_bstride + 4 * static_cast<size_t>(nmax);
            const float* dyn = dynkv ? (dynkv + static_cast<size_t>(b) * dynkv_bstride + 32) : nullptr;
            if (i < hd) {
                const float x3 = x_in[c_idx];
                float acc = vw[4 * c_idx] * x0 + vw[4 * c_idx + 1] * x1
                          + vw[4 * c_idx + 2] * x2 + vw[4 * c_idx + 3] * x3;
                if (dyn) {
                    acc += dyn[4 * h] * x3 + dyn[4 * h + 1] * x2
                         + dyn[4 * h + 2] * x1 + dyn[4 * h + 3] * x0;
                }
                x0 = x1; x1 = x2; x2 = x3;
                if (b < bsz - 1 && conv_snap) {
                    float* sn = conv_snap + static_cast<size_t>(b) * 6 * ch + 3 * static_cast<size_t>(v_region_off);
                    sn[3 * c_idx] = x0; sn[3 * c_idx + 1] = x1; sn[3 * c_idx + 2] = x2;
                }
                s_conv[i] = (x3 + acc) * conv_scale;
            }
            __syncthreads();
            if (i < 32) {
                const float4 xs = *reinterpret_cast<const float4*>(s_conv + 4 * i);
                float tmp = xs.x * xs.x + xs.y * xs.y + xs.z * xs.z + xs.w * xs.w;
                for (int o = 16; o; o >>= 1) tmp += __shfl_xor_sync(0xffffffffu, tmp, o);
                const float scale = rsqrtf(tmp / static_cast<float>(hd) + 1e-6f);
                const float4 r = make_float4(scale * xs.x, scale * xs.y, scale * xs.z, scale * xs.w);
                float* ob = out + static_cast<size_t>(b) * out_bstride;
                *reinterpret_cast<float4*>(ob + static_cast<size_t>(nh + hkv) * hd + static_cast<size_t>(h) * hd + 4 * i) = r;
                if (vdst && !mdst) {
                    const int pos = pos_base + b;
                    const int row = spec_ring_row(pos, kvcap);
                    if (pos >= 0 && row < kvcap) {
                        __half* d = static_cast<__half*>(vdst) + (static_cast<size_t>(h) * kvcap + row) * hd + 4 * i;
                        d[0] = __float2half(r.x); d[1] = __float2half(r.y);
                        d[2] = __float2half(r.z); d[3] = __float2half(r.w);
                    }
                } else if (vdst && mdst) {
                    *reinterpret_cast<float4*>(s_conv + 4 * i) = r;
                }
            }
            if (vdst && mdst) {
                __syncthreads();
                const int pos = pos_base + b;
                const int row = spec_ring_row(pos, kvcap);
                if (pos >= 0 && row < kvcap) {
                    const float* pkv_pat_h = pkv_pat
                        ? (pkv_pat + static_cast<size_t>(h) * INK_PKV_MAX_PAT * hd) : nullptr;
                    unsigned char* pkv_idx_row = pkv_idx
                        ? (pkv_idx + static_cast<size_t>(h) * kvcap + row) : nullptr;
                    const int* pkv_npat_h = pkv_npat ? (pkv_npat + h) : nullptr;
                    ink_k8v4_quantize_v(
                        s_conv, i,
                        static_cast<unsigned char*>(vdst) + (static_cast<size_t>(h) * kvcap + row) * 64,
                        mdst + (static_cast<size_t>(h) * kvcap + row) * 6,
                        hv_rot, pkv_pat_h, pkv_idx_row, pkv_npat_h);
                }
            }
            __syncthreads();
        }
        if (i < hd) {
            st[3 * c_idx] = x0;
            st[3 * c_idx + 1] = x1;
            st[3 * c_idx + 2] = x2;
        }
        return;
    }

    const int h = head_blk - nh - 2 * hkv;
    if (h < nh) {
        const float* pb = proj + static_cast<size_t>(b_y) * proj_bstride;
        float* ob = out + static_cast<size_t>(b_y) * out_bstride;
        const float* rp = pb + 2 * static_cast<size_t>(nmax);
        float c = 0.f;
        if (i < nrel) {
            c = rp[static_cast<size_t>(h) * nrel + i];
            if (rw) c *= rw[static_cast<size_t>(h) * nrel + i];
        }
        const float f = spec_clip_factor(c, rel_thr);
        float y = 0.f;
        if (i < nrel) {
            y = c * f;
            if (tau_b) y *= tau_b[b_y];
            ob[static_cast<size_t>(nh + 2 * hkv) * hd + static_cast<size_t>(h) * nrel + i] = y;
        }
        if (!sink_w) return;

        if (i < 32) s_sinkbuf[i] = 0.0f;
        if (i < 16) s_sr[i] = y;
        __syncthreads();

        const unsigned int* x2 = reinterpret_cast<const unsigned int*>(sink_w + static_cast<size_t>(h) * (sink_ncols2 * 2));
        const float2* y2 = reinterpret_cast<const float2*>(sink_inp + static_cast<size_t>(b_y) * sink_inp_bstride);
        float sumf = 0.0f;
        for (int col2 = i; col2 < sink_ncols2; col2 += 256) {
            const unsigned int tw = __ldg(&x2[col2]);
            const float2 tmpy = __ldg(&y2[col2]);
            sumf += spec_bf16_lo(tw) * tmpy.x;
            sumf += spec_bf16_hi(tw) * tmpy.y;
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
        const float4 r0 = reinterpret_cast<const float4*>(s_sr)[0];
        const float4 r1 = reinterpret_cast<const float4*>(s_sr)[1];
        const float4 r2 = reinterpret_cast<const float4*>(s_sr)[2];
        const float4 r3 = reinterpret_cast<const float4*>(s_sr)[3];
        const int nkv_raw = (sink_nkv0 ? sink_nkv0[0] : sink_nkv_static) + b_y;
        const int nkv = (sink_mode == 2 && sink_swa > 0) ? min(nkv_raw, sink_swa) : nkv_raw;
        const int pos = (sink_mode >= 0 && sink_pos0) ? (sink_pos0[0] + b_y) : 0;
        float* kq_b = ob + sink_bias_off;
        for (int j = i; j < nkv; j += 256) {
            int rp2;
            if (sink_mode == 2) {
                rp2 = nkv - 1 - j;
            } else if (sink_mode == 1) {
                const int dpos = pos - j;
                if (pos < sink_swa) rp2 = dpos;
                else if ((sink_swa & (sink_swa - 1)) == 0) rp2 = dpos & (sink_swa - 1);
                else { rp2 = dpos % sink_swa; if (rp2 < 0) rp2 += sink_swa; }
            } else {
                rp2 = pos - j;
            }
            if (sink_mode >= 0) rp2 = min(rp2, sink_rel_extent);
            const uint4* rb = reinterpret_cast<const uint4*>(sink_rel_bias + static_cast<size_t>(rp2) * 16);
            const uint4 q0 = __ldg(&rb[0]);
            const uint4 q1 = __ldg(&rb[1]);
            float acc = 0.0f;
            acc = fmaf(spec_bf16_lo(q0.x), r0.x, acc);
            acc = fmaf(spec_bf16_hi(q0.x), r0.y, acc);
            acc = fmaf(spec_bf16_lo(q0.y), r0.z, acc);
            acc = fmaf(spec_bf16_hi(q0.y), r0.w, acc);
            acc = fmaf(spec_bf16_lo(q0.z), r1.x, acc);
            acc = fmaf(spec_bf16_hi(q0.z), r1.y, acc);
            acc = fmaf(spec_bf16_lo(q0.w), r1.z, acc);
            acc = fmaf(spec_bf16_hi(q0.w), r1.w, acc);
            acc = fmaf(spec_bf16_lo(q1.x), r2.x, acc);
            acc = fmaf(spec_bf16_hi(q1.x), r2.y, acc);
            acc = fmaf(spec_bf16_lo(q1.y), r2.z, acc);
            acc = fmaf(spec_bf16_hi(q1.y), r2.w, acc);
            acc = fmaf(spec_bf16_lo(q1.z), r3.x, acc);
            acc = fmaf(spec_bf16_hi(q1.z), r3.y, acc);
            acc = fmaf(spec_bf16_lo(q1.w), r3.z, acc);
            acc = fmaf(spec_bf16_hi(q1.w), r3.w, acc);
            kq_b[static_cast<size_t>(h) * sink_ystride + j] = __fsub_rn(acc, sk);
        }
    }
}

// Causal batched exact GQA3 attention: grid (n_kv_head, B).
// Bit-exact match with `ink_attn_gqa3_exact` for every token b.
__global__ void spec_attn_gqa3_exact_causal_b(
        const void* __restrict__ K,
        const void* __restrict__ V,
        const float* __restrict__ Q, int q_bstride,
        const float* __restrict__ bias, int b_bstride,
        const float* __restrict__ mask,
        float* __restrict__ out, int o_bstride,
        int n_kv_base, const int* __restrict__ d_nkv0,
        const int* __restrict__ d_swa_row0, int swa_win,
        int k_s1, int k_s2, int v_s1, int v_s2, int q_s2, int b_s2,
        float scale) {
    const int b = static_cast<int>(blockIdx.y);
    const int n_kv_raw = (d_nkv0 ? d_nkv0[0] : n_kv_base) + b;
    int n_kv = n_kv_raw;
    int row0 = 0;
    if (swa_win > 0) {
        n_kv = min(n_kv_raw, swa_win);
        const int swa_row = d_swa_row0 ? (d_swa_row0[0] + b) : (n_kv_raw - 1);
        row0 = swa_row + 1 - n_kv;
    }
    const float* Qb = Q + static_cast<size_t>(b) * q_bstride;
    const float* Bb = bias + static_cast<size_t>(b) * b_bstride;
    float* Ob = out + static_cast<size_t>(b) * o_bstride;

    extern __shared__ float smg[];
    float* scores = smg;
    float* qs = smg + 3 * n_kv;
    __shared__ float red[3][32];
    __shared__ uint2 kvbuf[SPEC_V_TILE][32];
    const int hk = static_cast<int>(blockIdx.x);
    const int h0 = hk * 3;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int w = tid >> 5;

    if (((reinterpret_cast<uintptr_t>(Qb)) & 15) == 0 && (q_s2 & 3) == 0) {
        for (int i = tid; i < 96; i += 256) {
            const int g = i >> 5;
            const int f = (i & 31) * 4;
            const float4 qv = __ldg(reinterpret_cast<const float4*>(Qb + static_cast<size_t>(h0 + g) * q_s2 + f));
            qs[g * SPEC_GQA_HD + f] = qv.x;
            qs[g * SPEC_GQA_HD + f + 1] = qv.y;
            qs[g * SPEC_GQA_HD + f + 2] = qv.z;
            qs[g * SPEC_GQA_HD + f + 3] = qv.w;
        }
    } else {
        for (int i = tid; i < 384; i += 256)
            qs[i] = Qb[static_cast<size_t>(h0 + (i >> 7)) * q_s2 + (i & 127)];
    }
    __syncthreads();

    const int ring_cap = (swa_win > 0 && k_s1 > 0) ? k_s2 / k_s1 : 0;
    const char* Kh = static_cast<const char*>(K) + static_cast<size_t>(hk) * k_s2;
    for (int base = 0; base < n_kv; base += SPEC_V_TILE) {
        const int cnt = min(SPEC_V_TILE, n_kv - base);
        for (int r = w; r < cnt; r += 8) {
            const int row = spec_ring_row(row0 + base + r, ring_cap);
            kvbuf[r][lane] = __ldcs(reinterpret_cast<const uint2*>(
                Kh + static_cast<size_t>(row) * k_s1 + lane * 8));
        }
        __syncthreads();
        for (int r = w; r < cnt; r += 8) {
            const int j = base + r;
            const __half* kh = reinterpret_cast<const __half*>(kvbuf[r]);
            float a0 = 0.f, a1 = 0.f, a2 = 0.f;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int d = lane + 32 * t;
                const float kv = __half2float(kh[d]);
                a0 += qs[d] * kv;
                a1 += qs[SPEC_GQA_HD + d] * kv;
                a2 += qs[2 * SPEC_GQA_HD + d] * kv;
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
        const float s0 = scores[j] * scale + __ldg(&Bb[j + h0 * b_s2]) + mk;
        const float s1 = scores[n_kv + j] * scale + __ldg(&Bb[j + (h0 + 1) * b_s2]) + mk;
        const float s2 = scores[2 * n_kv + j] * scale + __ldg(&Bb[j + (h0 + 2) * b_s2]) + mk;
        scores[j] = s0; scores[n_kv + j] = s1; scores[2 * n_kv + j] = s2;
        m0 = fmaxf(m0, s0); m1 = fmaxf(m1, s1); m2 = fmaxf(m2, s2);
    }
    const float msink = mask[n_kv];
    m0 = fmaxf(m0, msink); m1 = fmaxf(m1, msink); m2 = fmaxf(m2, msink);
    for (int o = 16; o > 0; o >>= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
        m2 = fmaxf(m2, __shfl_xor_sync(0xffffffffu, m2, o));
    }
    if (lane == 0) { red[0][w] = m0; red[1][w] = m1; red[2][w] = m2; }
    __syncthreads();
    if (w == 0) {
        float mm0 = -1e30f, mm1 = -1e30f, mm2 = -1e30f;
        for (int i = lane; i < 8; i += 32) {
            mm0 = fmaxf(mm0, red[0][i]); mm1 = fmaxf(mm1, red[1][i]); mm2 = fmaxf(mm2, red[2][i]);
        }
        for (int o = 16; o > 0; o >>= 1) {
            mm0 = fmaxf(mm0, __shfl_xor_sync(0xffffffffu, mm0, o));
            mm1 = fmaxf(mm1, __shfl_xor_sync(0xffffffffu, mm1, o));
            mm2 = fmaxf(mm2, __shfl_xor_sync(0xffffffffu, mm2, o));
        }
        if (lane == 0) { red[0][0] = mm0; red[1][0] = mm1; red[2][0] = mm2; }
    }
    __syncthreads();
    const float mx0 = red[0][0], mx1 = red[1][0], mx2 = red[2][0];

    float den0 = 0.f, den1 = 0.f, den2 = 0.f;
    for (int j = tid; j < n_kv; j += 256) {
        const float e0 = expf(scores[j] - mx0);
        const float e1 = expf(scores[n_kv + j] - mx1);
        const float e2 = expf(scores[2 * n_kv + j] - mx2);
        scores[j] = e0; scores[n_kv + j] = e1; scores[2 * n_kv + j] = e2;
        den0 += e0; den1 += e1; den2 += e2;
    }
    if (tid == 0) {
        den0 += expf(msink - mx0); den1 += expf(msink - mx1); den2 += expf(msink - mx2);
    }
    for (int o = 16; o > 0; o >>= 1) {
        den0 += __shfl_xor_sync(0xffffffffu, den0, o);
        den1 += __shfl_xor_sync(0xffffffffu, den1, o);
        den2 += __shfl_xor_sync(0xffffffffu, den2, o);
    }
    if (lane == 0) { red[0][w] = den0; red[1][w] = den1; red[2][w] = den2; }
    __syncthreads();
    if (w == 0) {
        float dd0 = 0.f, dd1 = 0.f, dd2 = 0.f;
        for (int i = lane; i < 8; i += 32) {
            dd0 += red[0][i]; dd1 += red[1][i]; dd2 += red[2][i];
        }
        for (int o = 16; o > 0; o >>= 1) {
            dd0 += __shfl_xor_sync(0xffffffffu, dd0, o);
            dd1 += __shfl_xor_sync(0xffffffffu, dd1, o);
            dd2 += __shfl_xor_sync(0xffffffffu, dd2, o);
        }
        if (lane == 0) { red[0][0] = dd0; red[1][0] = dd1; red[2][0] = dd2; }
    }
    __syncthreads();
    const float inv0 = 1.f / red[0][0], inv1 = 1.f / red[1][0], inv2 = 1.f / red[2][0];

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;
    const char* Vh = static_cast<const char*>(V) + static_cast<size_t>(hk) * v_s2;
    for (int base = 0; base < n_kv; base += SPEC_V_TILE) {
        const int cnt = min(SPEC_V_TILE, n_kv - base);
        for (int r = w; r < cnt; r += 8) {
            const int row = spec_ring_row(row0 + base + r, ring_cap);
            kvbuf[r][lane] = __ldcs(reinterpret_cast<const uint2*>(
                Vh + static_cast<size_t>(row) * v_s1 + lane * 8));
        }
        __syncthreads();
        if (tid < SPEC_GQA_HD) {
            for (int r = 0; r < cnt; ++r) {
                const int j = base + r;
                const float vv = __half2float(reinterpret_cast<const __half*>(kvbuf[r])[tid]);
                acc0 += scores[j] * vv;
                acc1 += scores[n_kv + j] * vv;
                acc2 += scores[2 * n_kv + j] * vv;
            }
        }
        __syncthreads();
    }
    if (tid < SPEC_GQA_HD) {
        Ob[h0 * SPEC_GQA_HD + tid] = acc0 * inv0;
        Ob[(h0 + 1) * SPEC_GQA_HD + tid] = acc1 * inv1;
        Ob[(h0 + 2) * SPEC_GQA_HD + tid] = acc2 * inv2;
    }
}

constexpr int SPEC_V_TILE_B2 = 32;

__device__ __forceinline__ void spec_unpack_u2_f16(uint2 p, float out[4]) {
    const __half2 h01 = *reinterpret_cast<const __half2*>(&p.x);
    const __half2 h23 = *reinterpret_cast<const __half2*>(&p.y);
    out[0] = __low2float(h01);
    out[1] = __high2float(h01);
    out[2] = __low2float(h23);
    out[3] = __high2float(h23);
}

// Dual-row (B2) exact GQA3 causal attention: grid (n_kv_head, (bsz + 1) / 2).
// Streams each historical KV tile once across verifier rows (r0, r1 = r0 + 1)
// while preserving exact per-row accumulation order (0 ULP vs B=1).
// Dynamic smem: (6 * max_nkv_smem + 768) floats.
__global__ void spec_attn_gqa3_exact_causal_b2(
        const void* __restrict__ K,
        const void* __restrict__ V,
        const float* __restrict__ Q, int q_bstride,
        const float* __restrict__ bias, int b_bstride,
        const float* __restrict__ mask,
        float* __restrict__ out, int o_bstride,
        int n_kv_base, const int* __restrict__ d_nkv0,
        const int* __restrict__ d_swa_row0, int swa_win,
        int k_s1, int k_s2, int v_s1, int v_s2, int q_s2, int b_s2,
        float scale, int max_nkv_stride, int bsz) {
    const int r0 = static_cast<int>(blockIdx.y) * 2;
    const int r1 = r0 + 1;
    const bool has_r1 = (r1 < bsz);
    const int base_nkv = d_nkv0 ? d_nkv0[0] : n_kv_base;
    const int n_kv_raw0 = base_nkv + r0;
    const int n_kv_raw1 = base_nkv + r1;
    int n_kv0 = n_kv_raw0;
    int n_kv1 = has_r1 ? n_kv_raw1 : 0;
    int row0_0 = 0;
    int row0_1 = 0;
    if (swa_win > 0) {
        n_kv0 = min(n_kv_raw0, swa_win);
        const int swa_row0 = d_swa_row0 ? (d_swa_row0[0] + r0) : (n_kv_raw0 - 1);
        row0_0 = swa_row0 + 1 - n_kv0;
        if (has_r1) {
            n_kv1 = min(n_kv_raw1, swa_win);
            const int swa_row1 = d_swa_row0 ? (d_swa_row0[0] + r1) : (n_kv_raw1 - 1);
            row0_1 = swa_row1 + 1 - n_kv1;
        }
    }
    const int shift = has_r1 ? (row0_1 - row0_0) : 0;
    const int n_kv_max = has_r1 ? max(n_kv0, n_kv1) : n_kv0;

    const float* Qb0 = Q + static_cast<size_t>(r0) * q_bstride;
    const float* Qb1 = Q + static_cast<size_t>(r1) * q_bstride;
    const float* Bb0 = bias + static_cast<size_t>(r0) * b_bstride;
    const float* Bb1 = bias + static_cast<size_t>(r1) * b_bstride;
    float* Ob0 = out + static_cast<size_t>(r0) * o_bstride;
    float* Ob1 = out + static_cast<size_t>(r1) * o_bstride;

    extern __shared__ float smg[];
    float* scores0 = smg;
    float* scores1 = smg + 3 * max_nkv_stride;
    float* qs0 = smg + 6 * max_nkv_stride;
    float* qs1 = qs0 + 384;
    __shared__ float red[6][32];
    __shared__ uint2 kvbuf[SPEC_V_TILE_B2 + 1][32];
    const int hk = static_cast<int>(blockIdx.x);
    const int h0 = hk * 3;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int w = tid >> 5;

    if (((reinterpret_cast<uintptr_t>(Qb0)) & 15) == 0 && (q_s2 & 3) == 0) {
        for (int i = tid; i < 96; i += 256) {
            const int g = i >> 5;
            const int f = (i & 31) * 4;
            const float4 qv = __ldg(reinterpret_cast<const float4*>(Qb0 + static_cast<size_t>(h0 + g) * q_s2 + f));
            qs0[g * SPEC_GQA_HD + f] = qv.x;
            qs0[g * SPEC_GQA_HD + f + 1] = qv.y;
            qs0[g * SPEC_GQA_HD + f + 2] = qv.z;
            qs0[g * SPEC_GQA_HD + f + 3] = qv.w;
        }
    } else {
        for (int i = tid; i < 384; i += 256)
            qs0[i] = Qb0[static_cast<size_t>(h0 + (i >> 7)) * q_s2 + (i & 127)];
    }
    if (has_r1) {
        if (((reinterpret_cast<uintptr_t>(Qb1)) & 15) == 0 && (q_s2 & 3) == 0) {
            for (int i = tid; i < 96; i += 256) {
                const int g = i >> 5;
                const int f = (i & 31) * 4;
                const float4 qv = __ldg(reinterpret_cast<const float4*>(Qb1 + static_cast<size_t>(h0 + g) * q_s2 + f));
                qs1[g * SPEC_GQA_HD + f] = qv.x;
                qs1[g * SPEC_GQA_HD + f + 1] = qv.y;
                qs1[g * SPEC_GQA_HD + f + 2] = qv.z;
                qs1[g * SPEC_GQA_HD + f + 3] = qv.w;
            }
        } else {
            for (int i = tid; i < 384; i += 256)
                qs1[i] = Qb1[static_cast<size_t>(h0 + (i >> 7)) * q_s2 + (i & 127)];
        }
    }
    __syncthreads();

    const int ring_cap = (swa_win > 0 && k_s1 > 0) ? k_s2 / k_s1 : 0;
    const char* Kh = static_cast<const char*>(K) + static_cast<size_t>(hk) * k_s2;
    for (int base = 0; base < n_kv_max; base += SPEC_V_TILE_B2) {
        const int cnt = min(SPEC_V_TILE_B2, n_kv_max - base);
        const int load_cnt = cnt + shift;
        for (int r = w; r < load_cnt; r += 8) {
            const int row = spec_ring_row(row0_0 + base + r, ring_cap);
            kvbuf[r][lane] = __ldcs(reinterpret_cast<const uint2*>(
                Kh + static_cast<size_t>(row) * k_s1 + lane * 8));
        }
        __syncthreads();
        for (int r = w; r < cnt; r += 8) {
            const int j = base + r;
            if (j < n_kv0) {
                const __half* kh = reinterpret_cast<const __half*>(kvbuf[r]);
                float a0 = 0.f, a1 = 0.f, a2 = 0.f;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int d = lane + 32 * t;
                    const float kv = __half2float(kh[d]);
                    a0 += qs0[d] * kv;
                    a1 += qs0[SPEC_GQA_HD + d] * kv;
                    a2 += qs0[2 * SPEC_GQA_HD + d] * kv;
                }
                for (int o = 16; o > 0; o >>= 1) {
                    a0 += __shfl_down_sync(0xffffffffu, a0, o);
                    a1 += __shfl_down_sync(0xffffffffu, a1, o);
                    a2 += __shfl_down_sync(0xffffffffu, a2, o);
                }
                if (lane == 0) {
                    scores0[j] = a0;
                    scores0[n_kv0 + j] = a1;
                    scores0[2 * n_kv0 + j] = a2;
                }
            }
            if (has_r1 && j < n_kv1) {
                const __half* kh = reinterpret_cast<const __half*>(kvbuf[r + shift]);
                float a0 = 0.f, a1 = 0.f, a2 = 0.f;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int d = lane + 32 * t;
                    const float kv = __half2float(kh[d]);
                    a0 += qs1[d] * kv;
                    a1 += qs1[SPEC_GQA_HD + d] * kv;
                    a2 += qs1[2 * SPEC_GQA_HD + d] * kv;
                }
                for (int o = 16; o > 0; o >>= 1) {
                    a0 += __shfl_down_sync(0xffffffffu, a0, o);
                    a1 += __shfl_down_sync(0xffffffffu, a1, o);
                    a2 += __shfl_down_sync(0xffffffffu, a2, o);
                }
                if (lane == 0) {
                    scores1[j] = a0;
                    scores1[n_kv1 + j] = a1;
                    scores1[2 * n_kv1 + j] = a2;
                }
            }
        }
        __syncthreads();
    }

    // Softmax normalization for both rows (exact per-row tree order).
    float m0[3] = {-1e30f, -1e30f, -1e30f};
    float m1[3] = {-1e30f, -1e30f, -1e30f};
    for (int j = tid; j < n_kv_max; j += 256) {
        const float mk = __ldg(&mask[j]);
        if (j < n_kv0) {
            const float s0 = scores0[j] * scale + __ldg(&Bb0[j + h0 * b_s2]) + mk;
            const float s1 = scores0[n_kv0 + j] * scale + __ldg(&Bb0[j + (h0 + 1) * b_s2]) + mk;
            const float s2 = scores0[2 * n_kv0 + j] * scale + __ldg(&Bb0[j + (h0 + 2) * b_s2]) + mk;
            scores0[j] = s0; scores0[n_kv0 + j] = s1; scores0[2 * n_kv0 + j] = s2;
            m0[0] = fmaxf(m0[0], s0); m0[1] = fmaxf(m0[1], s1); m0[2] = fmaxf(m0[2], s2);
        }
        if (has_r1 && j < n_kv1) {
            const float s0 = scores1[j] * scale + __ldg(&Bb1[j + h0 * b_s2]) + mk;
            const float s1 = scores1[n_kv1 + j] * scale + __ldg(&Bb1[j + (h0 + 1) * b_s2]) + mk;
            const float s2 = scores1[2 * n_kv1 + j] * scale + __ldg(&Bb1[j + (h0 + 2) * b_s2]) + mk;
            scores1[j] = s0; scores1[n_kv1 + j] = s1; scores1[2 * n_kv1 + j] = s2;
            m1[0] = fmaxf(m1[0], s0); m1[1] = fmaxf(m1[1], s1); m1[2] = fmaxf(m1[2], s2);
        }
    }
    const float msink0 = mask[n_kv0];
    const float msink1 = has_r1 ? mask[n_kv1] : -1e30f;
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        m0[g] = fmaxf(m0[g], msink0);
        if (has_r1) m1[g] = fmaxf(m1[g], msink1);
    }
    for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            m0[g] = fmaxf(m0[g], __shfl_xor_sync(0xffffffffu, m0[g], o));
            if (has_r1) m1[g] = fmaxf(m1[g], __shfl_xor_sync(0xffffffffu, m1[g], o));
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            red[g][w] = m0[g];
            if (has_r1) red[3 + g][w] = m1[g];
        }
    }
    __syncthreads();
    if (w == 0) {
        float mm0[3] = {-1e30f, -1e30f, -1e30f};
        float mm1[3] = {-1e30f, -1e30f, -1e30f};
        for (int i = lane; i < 8; i += 32) {
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                mm0[g] = fmaxf(mm0[g], red[g][i]);
                if (has_r1) mm1[g] = fmaxf(mm1[g], red[3 + g][i]);
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                mm0[g] = fmaxf(mm0[g], __shfl_xor_sync(0xffffffffu, mm0[g], o));
                if (has_r1) mm1[g] = fmaxf(mm1[g], __shfl_xor_sync(0xffffffffu, mm1[g], o));
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                red[g][0] = mm0[g];
                if (has_r1) red[3 + g][0] = mm1[g];
            }
        }
    }
    __syncthreads();
    const float mx0[3] = {red[0][0], red[1][0], red[2][0]};
    const float mx1[3] = {red[3][0], red[4][0], red[5][0]};

    float den0[3] = {0.f, 0.f, 0.f};
    float den1[3] = {0.f, 0.f, 0.f};
    for (int j = tid; j < n_kv_max; j += 256) {
        if (j < n_kv0) {
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                const float e = expf(scores0[g * n_kv0 + j] - mx0[g]);
                scores0[g * n_kv0 + j] = e;
                den0[g] += e;
            }
        }
        if (has_r1 && j < n_kv1) {
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                const float e = expf(scores1[g * n_kv1 + j] - mx1[g]);
                scores1[g * n_kv1 + j] = e;
                den1[g] += e;
            }
        }
    }
    if (tid == 0) {
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            den0[g] += expf(msink0 - mx0[g]);
            if (has_r1) den1[g] += expf(msink1 - mx1[g]);
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            den0[g] += __shfl_xor_sync(0xffffffffu, den0[g], o);
            if (has_r1) den1[g] += __shfl_xor_sync(0xffffffffu, den1[g], o);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            red[g][w] = den0[g];
            if (has_r1) red[3 + g][w] = den1[g];
        }
    }
    __syncthreads();
    if (w == 0) {
        float dd0[3] = {0.f, 0.f, 0.f};
        float dd1[3] = {0.f, 0.f, 0.f};
        for (int i = lane; i < 8; i += 32) {
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                dd0[g] += red[g][i];
                if (has_r1) dd1[g] += red[3 + g][i];
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                dd0[g] += __shfl_xor_sync(0xffffffffu, dd0[g], o);
                if (has_r1) dd1[g] += __shfl_xor_sync(0xffffffffu, dd1[g], o);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                red[g][0] = dd0[g];
                if (has_r1) red[3 + g][0] = dd1[g];
            }
        }
    }
    __syncthreads();
    const float inv0[3] = {1.f / red[0][0], 1.f / red[1][0], 1.f / red[2][0]};
    const float inv1[3] = {1.f / red[3][0], 1.f / red[4][0], 1.f / red[5][0]};

    float acc0[3] = {0.f, 0.f, 0.f};
    float acc1[3] = {0.f, 0.f, 0.f};
    const char* Vh = static_cast<const char*>(V) + static_cast<size_t>(hk) * v_s2;
    for (int base = 0; base < n_kv_max; base += SPEC_V_TILE_B2) {
        const int cnt = min(SPEC_V_TILE_B2, n_kv_max - base);
        const int load_cnt = cnt + shift;
        for (int r = w; r < load_cnt; r += 8) {
            const int row = spec_ring_row(row0_0 + base + r, ring_cap);
            kvbuf[r][lane] = __ldcs(reinterpret_cast<const uint2*>(
                Vh + static_cast<size_t>(row) * v_s1 + lane * 8));
        }
        __syncthreads();
        if (tid < SPEC_GQA_HD) {
            for (int r = 0; r < cnt; ++r) {
                const int j = base + r;
                if (j < n_kv0) {
                    const float vv = __half2float(reinterpret_cast<const __half*>(kvbuf[r])[tid]);
                    acc0[0] += scores0[j] * vv;
                    acc0[1] += scores0[n_kv0 + j] * vv;
                    acc0[2] += scores0[2 * n_kv0 + j] * vv;
                }
                if (has_r1 && j < n_kv1) {
                    const float vv = __half2float(reinterpret_cast<const __half*>(kvbuf[r + shift])[tid]);
                    acc1[0] += scores1[j] * vv;
                    acc1[1] += scores1[n_kv1 + j] * vv;
                    acc1[2] += scores1[2 * n_kv1 + j] * vv;
                }
            }
        }
        __syncthreads();
    }
    if (tid < SPEC_GQA_HD) {
        Ob0[h0 * SPEC_GQA_HD + tid] = acc0[0] * inv0[0];
        Ob0[(h0 + 1) * SPEC_GQA_HD + tid] = acc0[1] * inv0[1];
        Ob0[(h0 + 2) * SPEC_GQA_HD + tid] = acc0[2] * inv0[2];
        if (has_r1) {
            Ob1[h0 * SPEC_GQA_HD + tid] = acc1[0] * inv1[0];
            Ob1[(h0 + 1) * SPEC_GQA_HD + tid] = acc1[1] * inv1[1];
            Ob1[(h0 + 2) * SPEC_GQA_HD + tid] = acc1[2] * inv1[2];
        }
    }
}

// Causal batched split-K attention (4K/16K full-attn): exact match with
// `ink_attn_splitw<false>` + `ink_attn_reduce` for every token b.
template <bool RING>
__global__ void __launch_bounds__(64) spec_attn_splitw_causal_b(
        const void* __restrict__ K,
        const void* __restrict__ V,
        const float* __restrict__ Q, int q_bstride,
        const float* __restrict__ bias, int b_bstride,
        const float* __restrict__ mask,
        float* __restrict__ part, size_t part_bstride,
        int nh, int hkv, int n_kv_base,
        const int* __restrict__ d_nkv0,
        const int* __restrict__ d_swa_row0, int swa_win,
        int k_s1, int k_s2, int v_s1, int v_s2, int q_s2, int b_s2,
        float scale, int chunk_len, int qper, int nsub) {
    extern __shared__ float sw[];
    float* sacc = sw;
    float* smm = sacc + 3 * SPEC_MAX_QG * SPEC_GQA_HD;
    float* sml = smm + 4 * SPEC_MAX_QG;

    const int b = static_cast<int>(blockIdx.z);
    const int n_kv_raw = (d_nkv0 ? d_nkv0[0] : n_kv_base) + b;
    int n_kv = n_kv_raw;
    int row0 = 0;
    if (swa_win > 0) {
        n_kv = min(n_kv_raw, swa_win);
        const int swa_row = d_swa_row0 ? (d_swa_row0[0] + b) : (n_kv_raw - 1);
        row0 = swa_row + 1 - n_kv;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int nw = blockDim.x >> 5;
    const int chunk = static_cast<int>(blockIdx.x);
    const int hk = static_cast<int>(blockIdx.y) / nsub;
    const int sg = static_cast<int>(blockIdx.y) - hk * nsub;
    const int ratio = nh / hkv;
    const int qrel0 = sg * qper;
    const int gc = min(qper, ratio - qrel0);
    const int qbase = hk * ratio + qrel0;
    const int j0 = chunk * chunk_len;
    if (j0 >= n_kv) return;
    const int j1 = min(n_kv, j0 + chunk_len);
    const int d0 = lane * 4;
    const float* Qb = Q + static_cast<size_t>(b) * q_bstride;
    const float* Bb = bias + static_cast<size_t>(b) * b_bstride;
    float* Pb = part + static_cast<size_t>(b) * part_bstride;
    const int ring_cap = (RING && swa_win > 0 && k_s1 > 0) ? k_s2 / k_s1 : 0;
    const char* Kh = static_cast<const char*>(K) + static_cast<size_t>(hk) * k_s2
        + (RING ? 0 : static_cast<size_t>(row0) * k_s1);
    const char* Vh = static_cast<const char*>(V) + static_cast<size_t>(hk) * v_s2
        + (RING ? 0 : static_cast<size_t>(row0) * v_s1);

    float qr[SPEC_MAX_QG][4] = {};
    float acc[SPEC_MAX_QG][4] = {};
    float mst[SPEC_MAX_QG], lst[SPEC_MAX_QG];
#pragma unroll
    for (int g = 0; g < SPEC_MAX_QG; ++g) { mst[g] = -1e30f; lst[g] = 0.f; }
    for (int g = 0; g < gc; ++g) {
        const float* qp = Qb + static_cast<size_t>(qbase + g) * q_s2 + d0;
#pragma unroll
        for (int f = 0; f < 4; ++f) qr[g][f] = qp[f];
    }

    float kval[4] = {}, vval[4] = {}, knxt[4] = {}, vnxt[4] = {};
    if (j0 + w < j1) {
        const int row = RING ? spec_ring_row(row0 + j0 + w, ring_cap) : (j0 + w);
        ink::load4<ink::kF16>(Kh + static_cast<size_t>(row) * k_s1, lane, kval);
        ink::load4<ink::kF16>(Vh + static_cast<size_t>(row) * v_s1, lane, vval);
    }
    for (int j = j0 + w; j < j1; j += nw) {
        const int jn = j + nw;
        if (jn < j1) {
            const int row = RING ? spec_ring_row(row0 + jn, ring_cap) : jn;
            ink::load4<ink::kF16>(Kh + static_cast<size_t>(row) * k_s1, lane, knxt);
            ink::load4<ink::kF16>(Vh + static_cast<size_t>(row) * v_s1, lane, vnxt);
        }
        float a[SPEC_MAX_QG] = {};
#pragma unroll
        for (int g = 0; g < SPEC_MAX_QG; ++g) {
            if (g < gc)
                a[g] = ink::dot4_rn(qr[g][0], qr[g][1], qr[g][2], qr[g][3], kval);
        }
        for (int g = 0; g < gc; ++g)
            for (int o = 16; o > 0; o >>= 1) a[g] = __fadd_rn(a[g], __shfl_xor_sync(0xffffffffu, a[g], o));
        const float mk = __ldg(&mask[j]);
        float sc[SPEC_MAX_QG];
        bool live_g[SPEC_MAX_QG];
#pragma unroll
        for (int g = 0; g < SPEC_MAX_QG; ++g) {
            if (g < gc) {
                sc[g] = ink::score_rn(a[g], scale, __ldg(&Bb[j + (qbase + g) * b_s2]), mk);
                live_g[g] = sc[g] > -1e29f;
            } else {
                sc[g] = -1e30f; live_g[g] = false;
            }
        }
        float ev = 0.f;
        if (lane < gc) {
            const float sc_l = (lane == 0) ? sc[0] : ((lane == 1) ? sc[1] : sc[2]);
            const float m_l = (lane == 0) ? mst[0] : ((lane == 1) ? mst[1] : mst[2]);
            if (sc_l > -1e29f) ev = expf(sc_l > m_l ? __fsub_rn(m_l, sc_l) : __fsub_rn(sc_l, m_l));
        }
#pragma unroll
        for (int g = 0; g < SPEC_MAX_QG; ++g) {
            const float e = __shfl_sync(0xffffffffu, ev, g);
            if (!live_g[g]) continue;
            ink::online_update_rn(sc[g], e, vval, mst[g], lst[g],
                                  acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
        }
#pragma unroll
        for (int f = 0; f < 4; ++f) { kval[f] = knxt[f]; vval[f] = vnxt[f]; }
    }

    if (w == 0) {
#pragma unroll
        for (int g = 0; g < SPEC_MAX_QG; ++g) {
            if (g < gc) {
                if (lane == 0) { smm[g] = mst[g]; sml[g] = lst[g]; }
#pragma unroll
                for (int f = 0; f < 4; ++f) sacc[g * SPEC_GQA_HD + d0 + f] = acc[g][f];
            }
        }
    }
    __syncthreads();
    if (w == 1) {
#pragma unroll
        for (int g = 0; g < SPEC_MAX_QG; ++g) {
            if (g >= gc) continue;
            float* pb = Pb + (static_cast<size_t>(chunk) * nh + qbase + g) * (SPEC_GQA_HD + 2);
            ink::merge_partial2_rn(pb, smm[g], sml[g], sacc + g * SPEC_GQA_HD,
                                   mst[g], lst[g], acc[g][0], acc[g][1], acc[g][2], acc[g][3],
                                   lane, d0);
        }
    }
}

// Pure-scalar GQA3 (gc == 3) online softmax update for one verifier row.
// Avoids every indexed local array so clang++/LLVM keeps 100% of state in
// registers (0 LDL, 0 STL, 0 stack frame) while matching
// `spec_attn_splitw_causal_b` bit-for-bit.
__device__ __forceinline__ void spec_splitw_update_scalar_row(
        const float vval[4],
        float e0, float e1, float e2,
        float sc0, float sc1, float sc2,
        float& m0, float& m1, float& m2,
        float& l0, float& l1, float& l2,
        float4& acc0, float4& acc1, float4& acc2) {
    ink::online_update_rn(sc0, e0, vval, m0, l0, acc0.x, acc0.y, acc0.z, acc0.w);
    ink::online_update_rn(sc1, e1, vval, m1, l1, acc1.x, acc1.y, acc1.z, acc1.w);
    ink::online_update_rn(sc2, e2, vval, m2, l2, acc2.x, acc2.y, acc2.z, acc2.w);
}

__device__ __forceinline__ void spec_splitw_dot3_sc(
        const float kval[4], const float4 q0, const float4 q1, const float4 q2,
        const float* __restrict__ Bb, float mk, float scale, int j, int qbase, int b_s2,
        float& sc0, float& sc1, float& sc2) {
    float a0 = ink::dot4_rn(q0.x, q0.y, q0.z, q0.w, kval);
    float a1 = ink::dot4_rn(q1.x, q1.y, q1.z, q1.w, kval);
    float a2 = ink::dot4_rn(q2.x, q2.y, q2.z, q2.w, kval);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 = __fadd_rn(a0, __shfl_xor_sync(0xffffffffu, a0, o));
        a1 = __fadd_rn(a1, __shfl_xor_sync(0xffffffffu, a1, o));
        a2 = __fadd_rn(a2, __shfl_xor_sync(0xffffffffu, a2, o));
    }
    sc0 = ink::score_rn(a0, scale, __ldg(&Bb[j + (qbase + 0) * b_s2]), mk);
    sc1 = ink::score_rn(a1, scale, __ldg(&Bb[j + (qbase + 1) * b_s2]), mk);
    sc2 = ink::score_rn(a2, scale, __ldg(&Bb[j + (qbase + 2) * b_s2]), mk);
}

__device__ __forceinline__ void spec_splitw_epilogue_g3(
        float* __restrict__ sacc, float* __restrict__ smm, float* __restrict__ sml,
        float* __restrict__ Pb, int chunk, int nh, int qbase, int w, int lane, int d0,
        float m0, float m1, float m2, float l0, float l1, float l2,
        float4 acc0, float4 acc1, float4 acc2) {
    if (w == 0) {
        if (lane == 0) {
            smm[0] = m0; smm[1] = m1; smm[2] = m2;
            sml[0] = l0; sml[1] = l1; sml[2] = l2;
        }
        *reinterpret_cast<float4*>(sacc + 0 * SPEC_GQA_HD + d0) = acc0;
        *reinterpret_cast<float4*>(sacc + 1 * SPEC_GQA_HD + d0) = acc1;
        *reinterpret_cast<float4*>(sacc + 2 * SPEC_GQA_HD + d0) = acc2;
    }
    __syncthreads();
    if (w == 1) {
        float* pb0 = Pb + (static_cast<size_t>(chunk) * nh + qbase + 0) * (SPEC_GQA_HD + 2);
        float* pb1 = Pb + (static_cast<size_t>(chunk) * nh + qbase + 1) * (SPEC_GQA_HD + 2);
        float* pb2 = Pb + (static_cast<size_t>(chunk) * nh + qbase + 2) * (SPEC_GQA_HD + 2);
        ink::merge_partial2_rn(pb0, smm[0], sml[0], sacc + 0 * SPEC_GQA_HD,
                               m0, l0, acc0.x, acc0.y, acc0.z, acc0.w, lane, d0);
        ink::merge_partial2_rn(pb1, smm[1], sml[1], sacc + 1 * SPEC_GQA_HD,
                               m1, l1, acc1.x, acc1.y, acc1.z, acc1.w, lane, d0);
        ink::merge_partial2_rn(pb2, smm[2], sml[2], sacc + 2 * SPEC_GQA_HD,
                               m2, l2, acc2.x, acc2.y, acc2.z, acc2.w, lane, d0);
    }
}

// Dual-row (B2) causal split-K attention specialized for GQA3 (ratio == 3, nsub == 1).
// Grid: (nchunks, n_kv_head, (bsz + 1) / 2).
// - Zero indexed local arrays => zero LDL/STL stack-array traffic under clang++ and nvcc.
// - Fused 6-lane expf computes both verifier rows' 3 query-head exponentials in
//   a single warp expf instruction.
// - CHECK_SWA == false (full-attn 4K/8K): shift is 0, pure software-pipelined
//   register KV reuse across both rows.
// - CHECK_SWA == true (SWA): reuses `sacc` (4608 B) as a 9-row FP16 KV tile when
//   saturated (shift == 1) so both rows keep exact logical j order (0 ULP vs B=1).
template <bool CHECK_SWA>
__global__ void __launch_bounds__(64) spec_attn_splitw_causal_b2(
        const void* __restrict__ K,
        const void* __restrict__ V,
        const float* __restrict__ Q, int q_bstride,
        const float* __restrict__ bias, int b_bstride,
        const float* __restrict__ mask,
        float* __restrict__ part, size_t part_bstride,
        int nh, int n_kv_base,
        const int* __restrict__ d_nkv0,
        const int* __restrict__ d_swa_row0, int swa_win,
        int k_s1, int k_s2, int v_s1, int v_s2, int q_s2, int b_s2,
        float scale, int chunk_len, int bsz) {
    static_assert(sizeof(uint2) * 2 * 9 * 32 <= sizeof(float) * 3 * SPEC_MAX_QG * SPEC_GQA_HD,
                  "SWA shift-1 KV tile must fit in sacc");
    extern __shared__ float sw[];
    float* sacc = sw;
    float* smm = sacc + 3 * SPEC_MAX_QG * SPEC_GQA_HD;
    float* sml = smm + 4 * SPEC_MAX_QG;

    const int r0 = static_cast<int>(blockIdx.z) * 2;
    const int r1 = r0 + 1;
    const bool has_r1 = (r1 < bsz);
    const int base_nkv = d_nkv0 ? d_nkv0[0] : n_kv_base;
    const int n_kv_raw0 = base_nkv + r0;
    const int n_kv_raw1 = base_nkv + r1;
    int n_kv0 = n_kv_raw0;
    int n_kv1 = has_r1 ? n_kv_raw1 : 0;
    int row0_0 = 0;
    int row0_1 = 0;
    if (CHECK_SWA && swa_win > 0) {
        n_kv0 = min(n_kv_raw0, swa_win);
        const int swa_row0 = d_swa_row0 ? (d_swa_row0[0] + r0) : (n_kv_raw0 - 1);
        row0_0 = swa_row0 + 1 - n_kv0;
        if (has_r1) {
            n_kv1 = min(n_kv_raw1, swa_win);
            const int swa_row1 = d_swa_row0 ? (d_swa_row0[0] + r1) : (n_kv_raw1 - 1);
            row0_1 = swa_row1 + 1 - n_kv1;
        }
    }
    const int shift = (CHECK_SWA && has_r1) ? (row0_1 - row0_0) : 0;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int nw = blockDim.x >> 5;
    const int chunk = static_cast<int>(blockIdx.x);
    const int hk = static_cast<int>(blockIdx.y);
    const int qbase = hk * 3;
    const int j0 = chunk * chunk_len;
    const int n_kv_max = has_r1 ? max(n_kv0, n_kv1) : n_kv0;
    if (j0 >= n_kv_max) return;
    const int j1_0 = (j0 < n_kv0) ? min(n_kv0, j0 + chunk_len) : j0;
    const int j1_1 = (has_r1 && j0 < n_kv1) ? min(n_kv1, j0 + chunk_len) : j0;
    const int j_end = max(j1_0, j1_1);
    const int d0 = lane * 4;

    const float* Qb0 = Q + static_cast<size_t>(r0) * q_bstride;
    const float* Qb1 = Q + static_cast<size_t>(r1) * q_bstride;
    const float* Bb0 = bias + static_cast<size_t>(r0) * b_bstride;
    const float* Bb1 = bias + static_cast<size_t>(r1) * b_bstride;
    float* Pb0 = part + static_cast<size_t>(r0) * part_bstride;
    float* Pb1 = part + static_cast<size_t>(r1) * part_bstride;
    const int ring_cap = (swa_win > 0 && k_s1 > 0) ? k_s2 / k_s1 : 0;
    const char* Kh = static_cast<const char*>(K) + static_cast<size_t>(hk) * k_s2;
    const char* Vh = static_cast<const char*>(V) + static_cast<size_t>(hk) * v_s2;

    const float4 q0_0 = *reinterpret_cast<const float4*>(Qb0 + static_cast<size_t>(qbase + 0) * q_s2 + d0);
    const float4 q0_1 = *reinterpret_cast<const float4*>(Qb0 + static_cast<size_t>(qbase + 1) * q_s2 + d0);
    const float4 q0_2 = *reinterpret_cast<const float4*>(Qb0 + static_cast<size_t>(qbase + 2) * q_s2 + d0);
    float4 q1_0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 q1_1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 q1_2 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (has_r1) {
        q1_0 = *reinterpret_cast<const float4*>(Qb1 + static_cast<size_t>(qbase + 0) * q_s2 + d0);
        q1_1 = *reinterpret_cast<const float4*>(Qb1 + static_cast<size_t>(qbase + 1) * q_s2 + d0);
        q1_2 = *reinterpret_cast<const float4*>(Qb1 + static_cast<size_t>(qbase + 2) * q_s2 + d0);
    }

    float4 a0_0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 a0_1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 a0_2 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 a1_0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 a1_1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 a1_2 = make_float4(0.f, 0.f, 0.f, 0.f);
    float m0_0 = -1e30f, m0_1 = -1e30f, m0_2 = -1e30f;
    float l0_0 = 0.f,    l0_1 = 0.f,    l0_2 = 0.f;
    float m1_0 = -1e30f, m1_1 = -1e30f, m1_2 = -1e30f;
    float l1_0 = 0.f,    l1_1 = 0.f,    l1_2 = 0.f;

    auto pair_step = [&](const float kv0[4], const float vv0[4],
                         const float kv1[4], const float vv1[4],
                         bool do0, bool do1, int j) {
        const float mk = __ldg(&mask[j]);
        float s00 = -1e30f, s01 = -1e30f, s02 = -1e30f;
        float s10 = -1e30f, s11 = -1e30f, s12 = -1e30f;
        if (do0) spec_splitw_dot3_sc(kv0, q0_0, q0_1, q0_2, Bb0, mk, scale, j, qbase, b_s2, s00, s01, s02);
        if (do1) spec_splitw_dot3_sc(kv1, q1_0, q1_1, q1_2, Bb1, mk, scale, j, qbase, b_s2, s10, s11, s12);
        float ev = 0.f;
        if (lane < 6) {
            const float sc_l = (lane == 0) ? s00 : (lane == 1) ? s01 : (lane == 2) ? s02
                             : (lane == 3) ? s10 : (lane == 4) ? s11 : s12;
            const float m_l  = (lane == 0) ? m0_0 : (lane == 1) ? m0_1 : (lane == 2) ? m0_2
                             : (lane == 3) ? m1_0 : (lane == 4) ? m1_1 : m1_2;
            if (sc_l > -1e29f) ev = expf(sc_l > m_l ? __fsub_rn(m_l, sc_l) : __fsub_rn(sc_l, m_l));
        }
        if (do0) {
            spec_splitw_update_scalar_row(
                vv0,
                __shfl_sync(0xffffffffu, ev, 0),
                __shfl_sync(0xffffffffu, ev, 1),
                __shfl_sync(0xffffffffu, ev, 2),
                s00, s01, s02, m0_0, m0_1, m0_2, l0_0, l0_1, l0_2, a0_0, a0_1, a0_2);
        }
        if (do1) {
            spec_splitw_update_scalar_row(
                vv1,
                __shfl_sync(0xffffffffu, ev, 3),
                __shfl_sync(0xffffffffu, ev, 4),
                __shfl_sync(0xffffffffu, ev, 5),
                s10, s11, s12, m1_0, m1_1, m1_2, l1_0, l1_1, l1_2, a1_0, a1_1, a1_2);
        }
    };

    if (!CHECK_SWA || shift == 0) {
        float kval[4] = {}, vval[4] = {}, knxt[4] = {}, vnxt[4] = {};
        if (j0 + w < j_end) {
            const int row = spec_ring_row(row0_0 + j0 + w, ring_cap);
            ink::load4<ink::kF16>(Kh + static_cast<size_t>(row) * k_s1, lane, kval);
            ink::load4<ink::kF16>(Vh + static_cast<size_t>(row) * v_s1, lane, vval);
        }
        for (int j = j0 + w; j < j_end; j += nw) {
            const int jn = j + nw;
            if (jn < j_end) {
                const int row = spec_ring_row(row0_0 + jn, ring_cap);
                ink::load4<ink::kF16>(Kh + static_cast<size_t>(row) * k_s1, lane, knxt);
                ink::load4<ink::kF16>(Vh + static_cast<size_t>(row) * v_s1, lane, vnxt);
            }
            pair_step(kval, vval, kval, vval, j < j1_0, has_r1 && (j < j1_1), j);
#pragma unroll
            for (int f = 0; f < 4; ++f) { kval[f] = knxt[f]; vval[f] = vnxt[f]; }
        }
    } else {
        // Saturated SWA: row1's physical window is shifted +1 relative to row0.
        // Reuse `sacc` (4608 B) as a 9-row FP16 KV tile so every chunk loads
        // exactly `len + 1` rows from DRAM and preserves exact logical j order.
        uint2* sm_k = reinterpret_cast<uint2*>(sacc);
        uint2* sm_v = sm_k + 9 * 32;
        if (w == 0) {
            const int row = spec_ring_row(row0_0 + j0, ring_cap);
            sm_k[lane] = __ldcs(reinterpret_cast<const uint2*>(Kh + static_cast<size_t>(row) * k_s1 + lane * 8));
            sm_v[lane] = __ldcs(reinterpret_cast<const uint2*>(Vh + static_cast<size_t>(row) * v_s1 + lane * 8));
        }
        for (int base = j0; base < j_end; base += 8) {
            const int cnt = min(8, j_end - base);
            for (int r = w; r < cnt; r += nw) {
                const int row = spec_ring_row(row0_0 + base + 1 + r, ring_cap);
                sm_k[(1 + r) * 32 + lane] = __ldcs(reinterpret_cast<const uint2*>(
                    Kh + static_cast<size_t>(row) * k_s1 + lane * 8));
                sm_v[(1 + r) * 32 + lane] = __ldcs(reinterpret_cast<const uint2*>(
                    Vh + static_cast<size_t>(row) * v_s1 + lane * 8));
            }
            __syncthreads();
            for (int r = w; r < cnt; r += nw) {
                const int j = base + r;
                float k0[4] = {}, v0[4] = {}, k1[4] = {}, v1[4] = {};
                if (j < j1_0) {
                    spec_unpack_u2_f16(sm_k[r * 32 + lane], k0);
                    spec_unpack_u2_f16(sm_v[r * 32 + lane], v0);
                }
                if (j < j1_1) {
                    spec_unpack_u2_f16(sm_k[(r + 1) * 32 + lane], k1);
                    spec_unpack_u2_f16(sm_v[(r + 1) * 32 + lane], v1);
                }
                pair_step(k0, v0, k1, v1, j < j1_0, j < j1_1, j);
            }
            __syncthreads();
            // Reload boundary row `base + 8` from L2 (saves 4 live uint regs/thread).
            if (w == 0 && cnt == 8 && base + 8 < j_end) {
                const int row = spec_ring_row(row0_0 + base + 8, ring_cap);
                sm_k[lane] = __ldcg(reinterpret_cast<const uint2*>(
                    Kh + static_cast<size_t>(row) * k_s1 + lane * 8));
                sm_v[lane] = __ldcg(reinterpret_cast<const uint2*>(
                    Vh + static_cast<size_t>(row) * v_s1 + lane * 8));
            }
        }
    }

    if (j0 < n_kv0) {
        spec_splitw_epilogue_g3(sacc, smm, sml, Pb0, chunk, nh, qbase, w, lane, d0,
                                m0_0, m0_1, m0_2, l0_0, l0_1, l0_2, a0_0, a0_1, a0_2);
    }
    if (has_r1 && j0 < n_kv1) {
        if (j0 < n_kv0) __syncthreads();
        spec_splitw_epilogue_g3(sacc, smm, sml, Pb1, chunk, nh, qbase, w, lane, d0,
                                m1_0, m1_1, m1_2, l1_0, l1_1, l1_2, a1_0, a1_1, a1_2);
    }
}

// Dual-row (B2) causal split-K attention for K8V4 + H128-K/V (and optional
// PatternKV-V4). Launches dim3(64) (nw = 2) with chunk_len = 512 so every
// verifier row reproduces B=1 `ink_attn_splitw<INK_KV_K8V4>` bit-for-bit.
template <bool CHECK_SWA>
__global__ void __launch_bounds__(64) spec_attn_splitw_k8v4_b2(
        const void* __restrict__ K,
        const void* __restrict__ V,
        const void* __restrict__ meta,
        const float* __restrict__ Q, int q_bstride,
        const float* __restrict__ bias, int b_bstride,
        const float* __restrict__ mask,
        float* __restrict__ part, size_t part_bstride,
        int nh, int n_kv_base,
        const int* __restrict__ d_nkv0,
        const int* __restrict__ d_swa_row0, int swa_win,
        int k_s1, int k_s2, int v_s1, int v_s2, int m_s1, int m_s2,
        int q_s2, int b_s2, float scale, int chunk_len,
        int hk_rot, const float* __restrict__ pkv_pat,
        const unsigned char* __restrict__ pkv_idx, int bsz) {
    __shared__ __align__(16) float sacc[3 * SPEC_GQA_HD];
    __shared__ float smm[3];
    __shared__ float sml[3];

    const int r0 = static_cast<int>(blockIdx.z) * 2;
    const int r1 = r0 + 1;
    const bool has_r1 = (r1 < bsz);
    const int base_nkv = d_nkv0 ? d_nkv0[0] : n_kv_base;
    const int n_kv_raw0 = base_nkv + r0;
    const int n_kv_raw1 = base_nkv + r1;
    int n_kv0 = n_kv_raw0;
    int n_kv1 = has_r1 ? n_kv_raw1 : 0;
    int row0_0 = 0;
    int row0_1 = 0;
    if (CHECK_SWA && swa_win > 0) {
        n_kv0 = min(n_kv_raw0, swa_win);
        const int swa_row0 = d_swa_row0 ? (d_swa_row0[0] + r0) : (n_kv_raw0 - 1);
        row0_0 = swa_row0 + 1 - n_kv0;
        if (has_r1) {
            n_kv1 = min(n_kv_raw1, swa_win);
            const int swa_row1 = d_swa_row0 ? (d_swa_row0[0] + r1) : (n_kv_raw1 - 1);
            row0_1 = swa_row1 + 1 - n_kv1;
        }
    }
    const int shift = (CHECK_SWA && has_r1) ? (row0_1 - row0_0) : 0;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int nw = 2;
    const int chunk = static_cast<int>(blockIdx.x);
    const int hk = static_cast<int>(blockIdx.y);
    const int qbase = hk * 3;
    const int j0 = chunk * chunk_len;
    const int n_kv_max = has_r1 ? max(n_kv0, n_kv1) : n_kv0;
    if (j0 >= n_kv_max) return;
    const int j1_0 = (j0 < n_kv0) ? min(n_kv0, j0 + chunk_len) : j0;
    const int j1_1 = (has_r1 && j0 < n_kv1) ? min(n_kv1, j0 + chunk_len) : j0;
    const int j_end = max(j1_0, j1_1);
    const int d0 = lane * 4;

    const int kv_stride_rows = (k_s1 > 0) ? (k_s2 / k_s1) : 0;
    const int ring_cap = (CHECK_SWA && swa_win > 0) ? kv_stride_rows : 0;
    const char* Kh = static_cast<const char*>(K) + static_cast<size_t>(hk) * k_s2;
    const char* Vh = static_cast<const char*>(V) + static_cast<size_t>(hk) * v_s2;
    const char* Mh = static_cast<const char*>(meta) + static_cast<size_t>(hk) * m_s2;
    const float* pkv_pat_h = (pkv_pat != nullptr)
        ? (pkv_pat + static_cast<size_t>(hk) * INK_PKV_MAX_PAT * SPEC_GQA_HD) : nullptr;
    const unsigned char* pkv_idx_h = (pkv_idx != nullptr)
        ? (pkv_idx + static_cast<size_t>(hk) * kv_stride_rows) : nullptr;

    const float* Qb0 = Q + static_cast<size_t>(r0) * q_bstride;
    const float* Qb1 = Q + static_cast<size_t>(r1) * q_bstride;
    const float* Bb0 = bias + static_cast<size_t>(r0) * b_bstride;
    const float* Bb1 = bias + static_cast<size_t>(r1) * b_bstride;
    float* Pb0 = part + static_cast<size_t>(r0) * part_bstride;
    float* Pb1 = part + static_cast<size_t>(r1) * part_bstride;

    float q0[3][4] = {};
    float q1[3][4] = {};
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        const float* qp0 = Qb0 + static_cast<size_t>(qbase + g) * q_s2 + d0;
#pragma unroll
        for (int f = 0; f < 4; ++f) q0[g][f] = qp0[f];
        if (hk_rot != 0) ink_had128_lane4(q0[g], lane);
        if (has_r1) {
            const float* qp1 = Qb1 + static_cast<size_t>(qbase + g) * q_s2 + d0;
#pragma unroll
            for (int f = 0; f < 4; ++f) q1[g][f] = qp1[f];
            if (hk_rot != 0) ink_had128_lane4(q1[g], lane);
        }
    }

    float acc0[3][4] = {}, acc1[3][4] = {};
    float mst0[3] = {-1e30f, -1e30f, -1e30f};
    float lst0[3] = {0.f, 0.f, 0.f};
    float mst1[3] = {-1e30f, -1e30f, -1e30f};
    float lst1[3] = {0.f, 0.f, 0.f};

    if (!CHECK_SWA || shift == 0) {
        float kval[4] = {}, vval[4] = {}, knxt[4] = {}, vnxt[4] = {};
        if (j0 + w < j_end) {
            const int r = spec_ring_row(row0_0 + j0 + w, ring_cap);
            ink_k8v4_load4(Kh + static_cast<size_t>(r) * k_s1, Vh + static_cast<size_t>(r) * v_s1,
                           Mh + static_cast<size_t>(r) * m_s1, pkv_pat_h, pkv_idx_h, r,
                           lane, kval, vval);
        }
        for (int j = j0 + w; j < j_end; j += nw) {
            const int jn = j + nw;
            if (jn < j_end) {
                const int rn = spec_ring_row(row0_0 + jn, ring_cap);
                ink_k8v4_load4(Kh + static_cast<size_t>(rn) * k_s1, Vh + static_cast<size_t>(rn) * v_s1,
                               Mh + static_cast<size_t>(rn) * m_s1, pkv_pat_h, pkv_idx_h, rn,
                               lane, knxt, vnxt);
            }
            const float mk = __ldg(&mask[j]);
            if (j < j1_0) {
                ink_k8v4_dot_step(q0, kval, vval, Bb0, b_s2, qbase, 3, j, scale, mk, mst0, lst0, acc0);
            }
            if (has_r1 && j < j1_1) {
                ink_k8v4_dot_step(q1, kval, vval, Bb1, b_s2, qbase, 3, j, scale, mk, mst1, lst1, acc1);
            }
#pragma unroll
            for (int f = 0; f < 4; ++f) { kval[f] = knxt[f]; vval[f] = vnxt[f]; }
        }
    } else {
        for (int j = j0 + w; j < j_end; j += nw) {
            const float mk = __ldg(&mask[j]);
            if (j < j1_0) {
                float kval[4], vval[4];
                const int r = spec_ring_row(row0_0 + j, ring_cap);
                ink_k8v4_load4(Kh + static_cast<size_t>(r) * k_s1, Vh + static_cast<size_t>(r) * v_s1,
                               Mh + static_cast<size_t>(r) * m_s1, pkv_pat_h, pkv_idx_h, r,
                               lane, kval, vval);
                ink_k8v4_dot_step(q0, kval, vval, Bb0, b_s2, qbase, 3, j, scale, mk, mst0, lst0, acc0);
            }
            if (j < j1_1) {
                float kval[4], vval[4];
                const int r = spec_ring_row(row0_1 + j, ring_cap);
                ink_k8v4_load4(Kh + static_cast<size_t>(r) * k_s1, Vh + static_cast<size_t>(r) * v_s1,
                               Mh + static_cast<size_t>(r) * m_s1, pkv_pat_h, pkv_idx_h, r,
                               lane, kval, vval);
                ink_k8v4_dot_step(q1, kval, vval, Bb1, b_s2, qbase, 3, j, scale, mk, mst1, lst1, acc1);
            }
        }
    }

    auto epilogue_2w = [&](float* Pb, const float mst[3], const float lst[3],
                           const float acc[3][4]) {
        if (w == 0) {
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                if (lane == 0) { smm[g] = mst[g]; sml[g] = lst[g]; }
#pragma unroll
                for (int f = 0; f < 4; ++f) sacc[g * SPEC_GQA_HD + d0 + f] = acc[g][f];
            }
        }
        __syncthreads();
        if (w == 1) {
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                float* pb = Pb + (static_cast<size_t>(chunk) * nh + qbase + g) * (SPEC_GQA_HD + 2);
                ink_k8v4_merge_partial(pb, smm[g], sml[g], sacc + g * SPEC_GQA_HD,
                                       mst[g], lst[g], acc[g], lane, d0);
            }
        }
    };

    if (j0 < n_kv0) epilogue_2w(Pb0, mst0, lst0, acc0);
    if (has_r1 && j0 < n_kv1) {
        if (j0 < n_kv0) __syncthreads();
        epilogue_2w(Pb1, mst1, lst1, acc1);
    }
}

__global__ void spec_attn_reduce_causal_b(
        const float* __restrict__ part, size_t part_bstride,
        const float* __restrict__ mask,
        float* __restrict__ out, int o_bstride,
        int nh, int n_kv_base, const int* __restrict__ d_nkv0, int swa_win,
        int nchunks, int chunk_len, int hv_rot) {
    const int b = static_cast<int>(blockIdx.y);
    int n_kv = (d_nkv0 ? d_nkv0[0] : n_kv_base) + b;
    if (swa_win > 0) n_kv = min(n_kv, swa_win);
    const int live = min(nchunks, (n_kv + chunk_len - 1) / chunk_len);
    const float* Pb = part + static_cast<size_t>(b) * part_bstride;
    float* Ob = out + static_cast<size_t>(b) * o_bstride;
    __shared__ float ws[SPEC_MAX_SPLIT];
    __shared__ float red[128];
    __shared__ float s_out[SPEC_GQA_HD];
    const int h = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    float mc = -1e30f;
    for (int c = tid; c < live; c += 128)
        mc = fmaxf(mc, Pb[(static_cast<size_t>(c) * nh + h) * (SPEC_GQA_HD + 2)]);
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
        const float* pb = Pb + (static_cast<size_t>(c) * nh + h) * (SPEC_GQA_HD + 2);
        const float wc = expf(__fsub_rn(pb[0], mx));
        ws[c] = wc;
        den = fmaf(pb[1], wc, den);
    }
    red[tid] = den;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) red[tid] = __fadd_rn(red[tid], red[tid + s]);
        __syncthreads();
    }
    const float inv = __fdiv_rn(1.f, __fadd_rn(red[0], expf(__fsub_rn(mask[n_kv], mx))));
    if (hv_rot != 0) {
        if (tid < SPEC_GQA_HD) {
            float o = 0.f;
            for (int c = 0; c < live; ++c)
                o = fmaf(Pb[(static_cast<size_t>(c) * nh + h) * (SPEC_GQA_HD + 2) + 2 + tid], ws[c], o);
            s_out[tid] = __fmul_rn(o, inv);
        }
        __syncthreads();
        ink_had128_smem(s_out, tid, tid < SPEC_GQA_HD);
        if (tid < SPEC_GQA_HD) Ob[h * SPEC_GQA_HD + tid] = s_out[tid];
    } else {
        for (int d = tid; d < SPEC_GQA_HD; d += blockDim.x) {
            float o = 0.f;
            for (int c = 0; c < live; ++c)
                o = fmaf(Pb[(static_cast<size_t>(c) * nh + h) * (SPEC_GQA_HD + 2) + 2 + d], ws[c], o);
            Ob[h * SPEC_GQA_HD + d] = __fmul_rn(o, inv);
        }
    }
}

// Snapshot copy for exact B=1 `inkwell_conv_post` rollback state.
// `inkwell_spec_conv_post_b` replays the exact `B=1` `inkwell_conv_post`
// kernel per row so LLVM's `-ffp-contract=fast` FMA lowering matches 0 ULP
// without touching `ink_conv_post` (preserves B=1 golden sha256).
__global__ void spec_conv_snap_copy(const float* __restrict__ src,
                                    float* __restrict__ dst, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] = src[i];
}

// ---------------------------------------------------------------------------
// 4. Batched kv_sconv, controllers, gate_router, loopcd, mix fallback
// ---------------------------------------------------------------------------

__global__ void spec_kv_sconv_b(
        const unsigned short* __restrict__ wk,
        const unsigned short* __restrict__ wv,
        const float* __restrict__ xk, int xk_bstride,
        const float* __restrict__ xv, int xv_bstride,
        float* __restrict__ dk, int dk_bstride,
        float* __restrict__ dv, int dv_bstride,
        int nrows, int ncols2) {
    const int b = static_cast<int>(blockIdx.z);
    const unsigned short* wrow = blockIdx.y ? wv : wk;
    const float* y = blockIdx.y
        ? (xv + static_cast<size_t>(b) * xv_bstride)
        : (xk + static_cast<size_t>(b) * xk_bstride);
    float* dst = blockIdx.y
        ? (dv + static_cast<size_t>(b) * dv_bstride)
        : (dk + static_cast<size_t>(b) * dk_bstride);
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5, lane = tid & 31;
    __shared__ float buf[32];
    if (tid < 32) buf[tid] = 0.f;
    __syncthreads();
    const float2* y2 = reinterpret_cast<const float2*>(y);
    const unsigned int* w2 = reinterpret_cast<const unsigned int*>(wrow);
    float sum = 0.f;
    if (r < nrows) {
        const size_t base = static_cast<size_t>(r) * ncols2;
        for (int col2 = tid; col2 < ncols2; col2 += 256) {
            const float2 xy = __ldg(&y2[col2]);
            const unsigned int tw = __ldg(&w2[base + col2]);
            sum += ink::bf16_to_float(static_cast<unsigned short>(tw & 0xffffu)) * xy.x;
            sum += ink::bf16_to_float(static_cast<unsigned short>(tw >> 16)) * xy.y;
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

struct SpecCtrlRmsPtrs {
    const float* x0[3];
    const float* x1[3];
    const __nv_bfloat16* w[3];
    float* dst[3];
};

struct SpecCtrlGfPtrs {
    const __nv_bfloat16* wg[3];
    const __nv_bfloat16* wf[3];
    const float* y[3];
    const float* cur[3];
    const float* msg[3];
    float* dst[3];
};

template <typename T>
__device__ __forceinline__ T spec_sel3(T const (&a)[3], int c) {
    return c == 0 ? a[0] : (c == 1 ? a[1] : a[2]);
}

template <int R, int NC>
__global__ void spec_rms2down_b(SpecCtrlRmsPtrs ps, int n, int x0_bs, int x1_bs, int g_bs, float eps) {
    __shared__ float s_sum[32];
    __shared__ float s_buf[R][32];
    const int b = (NC == 1) ? static_cast<int>(blockIdx.y) : (static_cast<int>(blockIdx.y) / NC);
    const int ci = (NC == 1) ? 0 : (static_cast<int>(blockIdx.y) - b * NC);
    const float* __restrict__ x0 = spec_sel3(ps.x0, ci) + static_cast<size_t>(b) * x0_bs;
    const float* __restrict__ x1 = spec_sel3(ps.x1, ci) + static_cast<size_t>(b) * x1_bs;
    const __nv_bfloat16* __restrict__ w = spec_sel3(ps.w, ci);
    float* __restrict__ dst = spec_sel3(ps.dst, ci) + static_cast<size_t>(b) * g_bs;

    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5;
    const int n4 = n >> 2;
    if (tid >= 24 && tid < 32) s_sum[tid] = 0.0f;
    float scales[2];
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
        scales[bx] = rsqrtf(__fdiv_rn(t, static_cast<float>(n)) + eps);
    }
    if (tid < 32) {
#pragma unroll
        for (int r = 0; r < R; ++r) s_buf[r][tid] = 0.0f;
    }
    __syncthreads();
    const int r0 = static_cast<int>(blockIdx.x) * R;
    const size_t stride2 = static_cast<size_t>(n);
    const __nv_bfloat162* wbase = reinterpret_cast<const __nv_bfloat162*>(w) + static_cast<size_t>(r0) * stride2;
    const float2* x0_2 = reinterpret_cast<const float2*>(x0);
    const float2* x1_2 = reinterpret_cast<const float2*>(x1);
    const int half2 = n >> 1;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int c = tid; c < n; c += 256) {
        const bool in0 = (c < half2);
        const float2 raw = in0 ? __ldg(&x0_2[c]) : __ldg(&x1_2[c - half2]);
        const float sc = in0 ? scales[0] : scales[1];
        const float2 tg = make_float2(__fmul_rn(sc, raw.x), __fmul_rn(sc, raw.y));
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const __nv_bfloat162 tw = wbase[static_cast<size_t>(r) * stride2 + c];
            acc[r] += __bfloat162float(tw.x) * tg.x;
            acc[r] += __bfloat162float(tw.y) * tg.y;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], m);
        if (lane == 0) s_buf[r][wid] = acc[r];
    }
    __syncthreads();
    if (wid < R) {
        const int r = wid;
        float v = s_buf[r][lane];
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
        if (lane == 0) dst[r0 + r] = v;
    }
}

template <int NC>
__global__ void spec_gf_apply_b(SpecCtrlGfPtrs ps, int n, int g_bs, int cur_bs, int msg_bs, int dst_bs) {
    const int b = (NC == 1) ? static_cast<int>(blockIdx.y) : (static_cast<int>(blockIdx.y) / NC);
    const int ci = (NC == 1) ? 0 : (static_cast<int>(blockIdx.y) - b * NC);
    const __nv_bfloat16* __restrict__ wg = spec_sel3(ps.wg, ci);
    const __nv_bfloat16* __restrict__ wf = spec_sel3(ps.wf, ci);
    const float* __restrict__ y = spec_sel3(ps.y, ci) + static_cast<size_t>(b) * g_bs;
    const float* __restrict__ cur = spec_sel3(ps.cur, ci) + static_cast<size_t>(b) * cur_bs;
    const float* __restrict__ msg = spec_sel3(ps.msg, ci) + static_cast<size_t>(b) * msg_bs;
    float* __restrict__ dst = spec_sel3(ps.dst, ci) + static_cast<size_t>(b) * dst_bs;

    const int w = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int i = static_cast<int>(blockIdx.x) * 8 + w;
    if (i >= n) return;
    const float2 t = __ldg(&reinterpret_cast<const float2*>(y)[lane]);
    const __nv_bfloat162 vg = reinterpret_cast<const __nv_bfloat162*>(wg + static_cast<size_t>(i) * 64)[lane];
    const __nv_bfloat162 vf = reinterpret_cast<const __nv_bfloat162*>(wf + static_cast<size_t>(i) * 64)[lane];
    float g = 0.0f, f = 0.0f;
    g += __bfloat162float(vg.x) * t.x; g += __bfloat162float(vg.y) * t.y;
    f += __bfloat162float(vf.x) * t.x; f += __bfloat162float(vf.y) * t.y;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        g += __shfl_xor_sync(0xffffffffu, g, m);
        f += __shfl_xor_sync(0xffffffffu, f, m);
    }
    if (lane == 0) {
        const float gn = tanhf(g), fg = tanhf(f);
        const float r = __fsub_rn(cur[i], __fmul_rn(fg, cur[i]));
        dst[i] = __fadd_rn(r, __fmul_rn(gn, msg[i]));
    }
}

__device__ float spec_gate_router_logits_b[SPEC_MAX_B][128];
__device__ unsigned int spec_gate_router_ticket_b[SPEC_MAX_B];

__device__ __forceinline__ void spec_router_par_128_body(
        const float* __restrict__ logits, const float* __restrict__ bias,
        float* __restrict__ out, int k, float wscale, float wfloor) {
    __shared__ float s_prb[128];
    __shared__ float s_wv[4];
    __shared__ int s_wi[4];
    __shared__ int s_best;
    __shared__ int s_ids[16];
    const int t = static_cast<int>(threadIdx.x);
    const int wid = t >> 5, lane = t & 31;
    float sel = -INFINITY;
    if (t < 128) {
        const float p = 1.0f / (1.0f + expf(-logits[t]));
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
                if (s_wv[w] > bv || (s_wv[w] == bv && s_wi[w] < bi)) { bv = s_wv[w]; bi = s_wi[w]; }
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

__global__ void __launch_bounds__(256) spec_gate_router_fused_b(
        const unsigned short* __restrict__ w,
        const float* __restrict__ x, int x_bstride,
        const float* __restrict__ bias,
        float* __restrict__ out, int out_bstride,
        int ncols2, int k, float wscale, float wfloor) {
    constexpr int R = 4;
    const int b = static_cast<int>(blockIdx.y);
    const int r0 = static_cast<int>(blockIdx.x) * R;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5, lane = tid & 31;
    __shared__ float buf[R][32];
    __shared__ unsigned int ticket;
    if (tid < 32) {
#pragma unroll
        for (int r = 0; r < R; ++r) buf[r][tid] = 0.0f;
    }
    __syncthreads();
    const float2* y2 = reinterpret_cast<const float2*>(x + static_cast<size_t>(b) * x_bstride);
    float sum[R];
#pragma unroll
    for (int r = 0; r < R; ++r) sum[r] = 0.0f;
    const size_t stride2 = static_cast<size_t>(ncols2);
    const unsigned int* base = reinterpret_cast<const unsigned int*>(w) + static_cast<size_t>(r0) * stride2;
    for (int col2 = tid; col2 < ncols2; col2 += 256) {
        const float2 tmpy = __ldg(&y2[col2]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const unsigned int tw = base[static_cast<size_t>(r) * stride2 + col2];
            sum[r] += spec_bf16_lo(tw) * tmpy.x;
            sum[r] += spec_bf16_hi(tw) * tmpy.y;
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
        if (lane == 0) spec_gate_router_logits_b[b][r0 + r] = v;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) ticket = atomicAdd(&spec_gate_router_ticket_b[b], 1u);
    __syncthreads();
    if (ticket != gridDim.x - 1) return;
    __threadfence();
    if (tid == 0) spec_gate_router_ticket_b[b] = 0u;
    __shared__ float s_log[128];
    if (tid < 128) s_log[tid] = __ldcg(&spec_gate_router_logits_b[b][tid]);
    __syncthreads();
    spec_router_par_128_body(s_log, bias, out + static_cast<size_t>(b) * out_bstride, k, wscale, wfloor);
}

__global__ void spec_loopcd_margin_b(const float* __restrict__ z, int n, int z_bstride,
                                     float omega, float* __restrict__ weight) {
    __shared__ float a[256], b_sh[256], sum[256];
    const int row = static_cast<int>(blockIdx.x);
    const float* zr = z + static_cast<size_t>(row) * z_bstride;
    const int t = static_cast<int>(threadIdx.x);
    float x = -INFINITY, y = -INFINITY;
    for (int i = t; i < n; i += 256) {
        if (zr[i] > x) { y = x; x = zr[i]; }
        else { y = fmaxf(y, zr[i]); }
    }
    a[t] = x; b_sh[t] = y;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (t < s) {
            b_sh[t] = fmaxf(fminf(a[t], a[t + s]), fmaxf(b_sh[t], b_sh[t + s]));
            a[t] = fmaxf(a[t], a[t + s]);
        }
        __syncthreads();
    }
    float total = 0.f;
    for (int i = t; i < n; i += 256) total += expf(zr[i] - a[0]);
    sum[t] = total;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (t < s) sum[t] += sum[t + s];
        __syncthreads();
    }
    if (t == 0) {
        const float gap = (1.0f - expf(b_sh[0] - a[0])) / sum[0];
        weight[row] = omega * (1.0f - fminf(1.0f, fmaxf(0.0f, gap)));
    }
}

__global__ void spec_loopcd_apply_b(float* __restrict__ z, const float* __restrict__ ref,
                                    const unsigned* __restrict__ mask,
                                    const float* __restrict__ weight,
                                    int n, int bstride, float omega, int hidden) {
    const int row = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n || (mask && (mask[i / 32] & (1u << (i % 32))))) return;
    const float w = weight ? weight[row] : omega;
    if (w != 0.0f) {
        const size_t idx = static_cast<size_t>(row) * bstride + i;
        z[idx] = hidden ? ((1.0f + w) * z[idx] - w * ref[idx])
                        : (z[idx] + w * (z[idx] - ref[idx]));
    }
}

// Batched exact RMS-norm + multiply: grid (nrows_per_tok, bsz), 1024 threads.
// Mirrors `inkwell_rmsnorm_mul3_h2304` verbatim per block.
struct SpecRms3Ptrs {
    const float* x[3];
    const float* w[3];
    float* o[3];
};

__global__ void __launch_bounds__(1024) spec_rmsnorm_mul_b(
        SpecRms3Ptrs p, int n, int x_bs, int o_bs, float eps) {
    __shared__ float s_sum[32];
    const int r = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, wid = tid >> 5;
    const int n4 = n >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(spec_sel3(p.x, r) + static_cast<size_t>(b) * x_bs);
    const float4* w4 = reinterpret_cast<const float4*>(spec_sel3(p.w, r));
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
        float4 res = make_float4(scale * xs.x, scale * xs.y, scale * xs.z, scale * xs.w);
        const float4 m = w4[tid];
        res.x *= m.x; res.y *= m.y; res.z *= m.z; res.w *= m.w;
        float4* o4 = reinterpret_cast<float4*>(spec_sel3(p.o, r) + static_cast<size_t>(b) * o_bs);
        o4[tid] = res;
    }
}

// Compact top-8 expert IDs from `[B][16]` router output (weights|ids) into `[B*8]`.
__global__ void __launch_bounds__(32) spec_pack_route_ids(
        const float* __restrict__ route_out, int* __restrict__ ids_out, int bsz) {
    const int i = static_cast<int>(threadIdx.x);
    if (i < bsz * 8) {
        const int b = i >> 3;
        const int s = i & 7;
        ids_out[i] = __float_as_int(route_out[b * 16 + 8 + s]);
    }
}

// Fallback batched mix when `exl3_aux_cubin` is disabled (matches
// `ink_mix_fused_ptrs_h2304_dev` in `inkling_glue.cu` verbatim).
__global__ void __launch_bounds__(256) spec_mix_ptrs_b_dev_fallback(
        const float* const* __restrict__ rows_dev, const int* __restrict__ nrows_dev,
        const float* __restrict__ q, float* __restrict__ out,
        int embd, int qcols, float scale) {
    __shared__ float s_q[2304];
    __shared__ float s_rms[64];
    __shared__ float s_p[64];
    __shared__ const float* s_rows[SPEC_MIX_MAX_ROWS];
    const int b = static_cast<int>(blockIdx.y) / qcols;
    const int qc = static_cast<int>(blockIdx.y) - b * qcols;
    for (int j = static_cast<int>(threadIdx.x); j < SPEC_MIX_MAX_ROWS; j += static_cast<int>(blockDim.x)) {
        const float* base = rows_dev[j];
        s_rows[j] = base ? (base + static_cast<size_t>(b) * embd) : nullptr;
    }
    __syncthreads();
    const int nrows = min(*nrows_dev, SPEC_MIX_MAX_ROWS);
    const int w = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int nw = static_cast<int>(blockDim.x) >> 5;
    for (int i = static_cast<int>(threadIdx.x); i < embd; i += static_cast<int>(blockDim.x))
        s_q[i] = q[static_cast<size_t>(qc) * embd + i];
    __syncthreads();
    for (int j = w; j < nrows; j += nw) {
        const float* col = s_rows[j];
        float c[SPEC_MIX_NPL];
#pragma unroll
        for (int t = 0; t < SPEC_MIX_NPL; ++t) c[t] = col[lane + 32 * t];
        float ss = 0.f;
#pragma unroll
        for (int t = 0; t < SPEC_MIX_NPL; ++t) ss += c[t] * c[t];
        for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(~0u, ss, m);
        const float rms = sqrtf(ss / static_cast<float>(embd) + 1e-6f);
        float dp = 0.f;
#pragma unroll
        for (int t = 0; t < SPEC_MIX_NPL; ++t) dp += c[t] / rms * s_q[lane + 32 * t];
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
    for (int e = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); e < embd; e += static_cast<int>(gridDim.x * blockDim.x)) {
        float a = 0.f;
        for (int j0 = 0; j0 < nrows; j0 += 8) {
            float v[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) v[u] = (j0 + u < nrows) ? s_rows[j0 + u][e] : 0.f;
#pragma unroll
            for (int u = 0; u < 8; ++u) if (j0 + u < nrows) a += v[u] / s_rms[j0 + u] * s_p[j0 + u];
        }
        out[static_cast<size_t>(blockIdx.y) * embd + e] = a;
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// extern "C" launchers
// ---------------------------------------------------------------------------

extern "C" {

void inkwell_spec_dense_gemv_sf_ch2_b(
        const uint32_t* trel, const float* xh, const uint16_t* svh,
        float* y, float* t, int* ctr,
        int tk, int tn, int ka, int halfk, int nky, int bsz, void* stream) {
    const dim3 g(static_cast<unsigned>((tn + 7) / 8), static_cast<unsigned>(nky), 1);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (bsz == 2)      spec_dense_gemv_sf_ch2_b<2><<<g, 256, 0, st>>>(trel, xh, svh, y, t, ctr, tk, tn, ka, halfk);
    else if (bsz == 3) spec_dense_gemv_sf_ch2_b<3><<<g, 256, 0, st>>>(trel, xh, svh, y, t, ctr, tk, tn, ka, halfk);
    else if (bsz == 4) spec_dense_gemv_sf_ch2_b<4><<<g, 256, 0, st>>>(trel, xh, svh, y, t, ctr, tk, tn, ka, halfk);
}

void inkwell_spec_dense_gemv_batchf_b(const void* args, int bsz, void* stream) {
    const auto* ba = static_cast<const SpecDenseBatchArgs*>(args);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (bsz == 2)      spec_dense_gemv_batchf_b<2><<<static_cast<unsigned>(ba->total), 256, 0, st>>>(*ba);
    else if (bsz == 3) spec_dense_gemv_batchf_b<3><<<static_cast<unsigned>(ba->total), 256, 0, st>>>(*ba);
    else if (bsz == 4) spec_dense_gemv_batchf_b<4><<<static_cast<unsigned>(ba->total), 256, 0, st>>>(*ba);
}

void inkwell_spec_dense_gemv_sf_ch2_dual_ka4_b(
        const uint32_t* trel, const float* xh_fin, const float* xh_ref,
        const uint16_t* svh, float* y_fin, float* y_ref,
        int tk, int tn, int bsz, void* stream) {
    const dim3 g(static_cast<unsigned>((tn + 7) / 8), 1, 1);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (bsz == 2)      spec_dense_gemv_sf_ch2_dual_ka4_b<2><<<g, 256, 0, st>>>(trel, xh_fin, xh_ref, svh, y_fin, y_ref, tk, tn);
    else if (bsz == 3) spec_dense_gemv_sf_ch2_dual_ka4_b<3><<<g, 256, 0, st>>>(trel, xh_fin, xh_ref, svh, y_fin, y_ref, tk, tn);
    else if (bsz == 4) spec_dense_gemv_sf_ch2_dual_ka4_b<4><<<g, 256, 0, st>>>(trel, xh_fin, xh_ref, svh, y_fin, y_ref, tk, tn);
}

void inkwell_spec_moe_ragged_build(
        const int* ids, int bsz,
        const unsigned long long* rtab, const unsigned char* ttab,
        int* d_n_union, int* u_ids, int* u_off,
        int* u_tok, int* u_slot, int* u_of_c,
        int* bs_to_c, int* bs_to_u,
        int* d_m_cnt, int* u_m_list,
        unsigned long long* u_rows, unsigned char* u_rates,
        int* tag, int* cnt, int* mm_u, unsigned char* cache,
        unsigned long long region_off, unsigned long long small_stride,
        unsigned long long slot_stride,
        int n_small, int nslots, int slot_base, int key_base, int ring,
        int max_u, int* pctl, unsigned long long* hm,
        const unsigned long long* bytes_tab,
        unsigned long long miss_lo, unsigned long long miss_hi,
        int* d_hit_cnt, int* u_hit_list, int* d_miss_cnt, int* u_miss_list,
        unsigned char* u_is_miss, void* stream) {
    spec_moe_ragged_build<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        ids, bsz, rtab, ttab, d_n_union, u_ids, u_off, u_tok, u_slot, u_of_c,
        bs_to_c, bs_to_u, d_m_cnt, u_m_list, u_rows, u_rates, tag, cnt, mm_u, cache,
        region_off, small_stride, slot_stride, n_small, nslots, slot_base,
        key_base, ring, max_u, pctl, hm, bytes_tab,
        miss_lo, miss_hi, d_hit_cnt, u_hit_list, d_miss_cnt, u_miss_list, u_is_miss);
}

void inkwell_spec_moe_ragged_dp_fill(
        const unsigned long long* rtab, const int* d_n_union,
        const int* u_ids, const int* mm_u,
        int* tag, int* pctl, unsigned char* cache,
        unsigned long long region_off, unsigned long long small_stride,
        unsigned long long slot_stride, int n_small,
        const unsigned long long* bytes_tab, unsigned long long* fill_bytes,
        int key_base, int slot_base, int parts, int ring, int max_u,
        void* stream) {
    spec_moe_ragged_dp_fill<<<dim3(static_cast<unsigned>(max_u), static_cast<unsigned>(parts)),
                              256, 0, static_cast<cudaStream_t>(stream)>>>(
        rtab, d_n_union, u_ids, mm_u, tag, pctl, cache,
        region_off, small_stride, slot_stride, n_small, bytes_tab, fill_bytes,
        key_base, slot_base, parts, ring, max_u);
}

void inkwell_spec_moe_ragged_had_in(
        const float* fcur_n, const int* u_tok, const int* u_of_c,
        const unsigned long long* u_rows, float* xh_g, float* xh_u,
        int k, int bsz, void* stream) {
    const dim3 g(static_cast<unsigned>((k + 511) / 512), static_cast<unsigned>(bsz * 8), 2);
    spec_moe_ragged_had_in<<<g, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        fcur_n, u_tok, u_of_c, u_rows, xh_g, xh_u, k);
}

void inkwell_spec_moe_ragged_had_in_range(
        const float* fcur_n, const int* u_tok, const int* u_of_c, const int* u_off,
        const unsigned long long* u_rows, float* xh_g, float* xh_u,
        int k, int bsz, int m_lo, int m_hi,
        const unsigned char* u_is_miss, int filter, void* stream) {
    const dim3 g(static_cast<unsigned>((k + 511) / 512), static_cast<unsigned>(bsz * 8), 2);
    spec_moe_ragged_had_in_range<<<g, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        fcur_n, u_tok, u_of_c, u_off, u_rows, xh_g, xh_u, k, m_lo, m_hi, u_is_miss, filter);
}

void inkwell_spec_moe_ragged_gemv_s(
        const int* d_n_union, const int* u_off,
        const unsigned long long* u_rows, const unsigned char* u_rates,
        const float* xh_a, const float* xh_b, float* t_a, float* t_b,
        int tk, int tn, int is_gu, int max_u, void* stream) {
    const dim3 g(static_cast<unsigned>((tn + 7) / 8),
                 static_cast<unsigned>(max_u),
                 static_cast<unsigned>(is_gu ? 2 : 1));
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (tn == 72) {
        spec_moe_ragged_gemv_s<72><<<g, 256, 0, st>>>(
            d_n_union, u_off, u_rows, u_rates, xh_a, xh_b, t_a, t_b, tk, is_gu);
    } else if (tn == 144) {
        spec_moe_ragged_gemv_s<144><<<g, 256, 0, st>>>(
            d_n_union, u_off, u_rows, u_rates, xh_a, xh_b, t_a, t_b, tk, is_gu);
    }
}

void inkwell_spec_moe_ragged_epilogue_gu_had_in(
        const float* t_g, const float* t_u, const int* u_of_c,
        const unsigned long long* u_rows, float* xh_d,
        int n, int bsz, float beta, float lin_beta, void* stream) {
    const dim3 g(static_cast<unsigned>((n + 511) / 512), static_cast<unsigned>(bsz * 8), 1);
    spec_moe_ragged_epilogue_gu_had_in<<<g, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        t_g, t_u, u_of_c, u_rows, xh_d, n, beta, lin_beta);
}

void inkwell_spec_moe_ragged_epilogue_gu_had_in_range(
        const float* t_g, const float* t_u, const int* u_of_c, const int* u_off,
        const unsigned long long* u_rows, float* xh_d,
        int n, int bsz, float beta, float lin_beta,
        int m_lo, int m_hi, const unsigned char* u_is_miss, int filter, void* stream) {
    const dim3 g(static_cast<unsigned>((n + 511) / 512), static_cast<unsigned>(bsz * 8), 1);
    spec_moe_ragged_epilogue_gu_had_in_range<<<g, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        t_g, t_u, u_of_c, u_off, u_rows, xh_d, n, beta, lin_beta, m_lo, m_hi, u_is_miss, filter);
}

void inkwell_spec_moe_ragged_had_out_wsum(
        const float* t_d, const int* bs_to_c, const int* bs_to_u,
        const unsigned long long* u_rows, const float* route_out,
        float* out, int n, int bsz, void* stream) {
    const dim3 g(static_cast<unsigned>((n + 127) / 128), static_cast<unsigned>(bsz), 1);
    spec_moe_ragged_had_out_wsum<<<g, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        t_d, bs_to_c, bs_to_u, u_rows, route_out, out, n);
}

void inkwell_spec_attn_qkvr_prep_causal_b(
        const float* proj, int proj_bstride, int nmax,
        const float* dynkv, int dynkv_bstride,
        const float* kw, const float* vw, const float* qw, const float* rw,
        const float* tau_b, float* state, float* conv_snap,
        int k_region_off, int v_region_off,
        float* out, int out_bstride,
        const int* kvpos0, void* kdst, void* vdst, void* mdst,
        int kvcap, int hd, int nh, int hkv, int nrel,
        float conv_scale, float qk_thr, float rel_thr,
        int hk_rot, int hv_rot,
        const float* pkv_pat, unsigned char* pkv_idx, const int* pkv_npat,
        const void* sink_w, const float* sink_inp, int sink_inp_bstride,
        const void* sink_rel_bias, const int* sink_pos0, const int* sink_nkv0,
        int sink_bias_off, int sink_ystride, int sink_nkv_static, int sink_ncols2,
        int sink_mode, int sink_swa, int sink_rel_extent,
        int bsz, void* stream) {
    const dim3 g(static_cast<unsigned>(2 * nh + 2 * hkv), static_cast<unsigned>(bsz), 1);
    spec_attn_qkvr_prep_causal_b<<<g, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        proj, proj_bstride, nmax, dynkv, dynkv_bstride, kw, vw, qw, rw, tau_b,
        state, conv_snap, k_region_off, v_region_off, out, out_bstride,
        kvpos0, kdst, vdst, static_cast<__half*>(mdst),
        kvcap, hd, nh, hkv, nrel, conv_scale, qk_thr, rel_thr,
        hk_rot, hv_rot, pkv_pat, pkv_idx, pkv_npat,
        static_cast<const unsigned short*>(sink_w), sink_inp, sink_inp_bstride,
        static_cast<const unsigned short*>(sink_rel_bias), sink_pos0, sink_nkv0,
        sink_bias_off, sink_ystride, sink_nkv_static, sink_ncols2,
        sink_mode, sink_swa, sink_rel_extent, bsz);
}

void inkwell_spec_attn_decode_gqa3_exact_causal_b(
        const void* k, const void* v,
        const float* q, int q_bstride,
        const float* bias, int b_bstride,
        const float* mask, float* out, int o_bstride,
        int n_kv_head, int n_kv_base, const int* d_nkv0,
        const int* d_swa_row0, int swa_win,
        int k_s1, int k_s2, int v_s1, int v_s2, int q_s2, int b_s2,
        float scale, int max_nkv_smem, int bsz, void* stream) {
    const size_t sm = static_cast<size_t>(3 * max_nkv_smem + 384) * sizeof(float);
    const dim3 g(static_cast<unsigned>(n_kv_head), static_cast<unsigned>(bsz), 1);
    spec_attn_gqa3_exact_causal_b<<<g, 256, sm, static_cast<cudaStream_t>(stream)>>>(
        k, v, q, q_bstride, bias, b_bstride, mask, out, o_bstride,
        n_kv_base, d_nkv0, d_swa_row0, swa_win, k_s1, k_s2, v_s1, v_s2, q_s2, b_s2, scale);
}

void inkwell_spec_attn_decode_gqa3_exact_causal_b2(
        const void* k, const void* v,
        const float* q, int q_bstride,
        const float* bias, int b_bstride,
        const float* mask, float* out, int o_bstride,
        int n_kv_head, int n_kv_base, const int* d_nkv0,
        const int* d_swa_row0, int swa_win,
        int k_s1, int k_s2, int v_s1, int v_s2, int q_s2, int b_s2,
        float scale, int max_nkv_smem, int bsz, void* stream) {
    const int npairs = (bsz + 1) / 2;
    const size_t sm = static_cast<size_t>(6 * max_nkv_smem + 768) * sizeof(float);
    const dim3 g(static_cast<unsigned>(n_kv_head), static_cast<unsigned>(npairs), 1);
    spec_attn_gqa3_exact_causal_b2<<<g, 256, sm, static_cast<cudaStream_t>(stream)>>>(
        k, v, q, q_bstride, bias, b_bstride, mask, out, o_bstride,
        n_kv_base, d_nkv0, d_swa_row0, swa_win, k_s1, k_s2, v_s1, v_s2, q_s2, b_s2,
        scale, max_nkv_smem, bsz);
}

extern "C" int inkwell_spec_attn_b2_launch(
        const void* k, const void* v,
        const float* q, int q_bstride,
        const float* bias, int b_bstride,
        const float* mask, float* part, size_t part_bstride,
        int nh, int n_kv_head, int n_kv_cap,
        const int* d_nkv0, const int* d_swa_row0, int swa_win,
        int k_s1, int k_s2, int v_s1, int v_s2, int q_s2, int b_s2,
        float scale, int chunk_len, int bsz, void* stream);

void inkwell_spec_attn_decode_split_causal_b2(
        const void* k, const void* v,
        const float* q, int q_bstride,
        const float* bias, int b_bstride,
        const float* mask, float* part, size_t part_bstride,
        float* out, int o_bstride,
        int nh, int n_kv_head, int n_kv_cap, const int* d_nkv0,
        const int* d_swa_row0, int swa_win,
        int k_s1, int k_s2, int v_s1, int v_s2, int q_s2, int b_s2,
        float scale, int chunk_len, int bsz, void* stream) {
    const int ratio = nh / n_kv_head;
    const int nchunks = (n_kv_cap + chunk_len - 1) / chunk_len;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (ratio != SPEC_MAX_QG) {
        const int qper = (SPEC_MAX_QG < ratio) ? SPEC_MAX_QG : ratio;
        const int nsub = (ratio + qper - 1) / qper;
        const dim3 gp_fb(static_cast<unsigned>(nchunks),
                         static_cast<unsigned>(n_kv_head * nsub),
                         static_cast<unsigned>(bsz));
        const size_t smw_fb = static_cast<size_t>(3 * SPEC_MAX_QG * SPEC_GQA_HD + 8 * SPEC_MAX_QG) * sizeof(float);
        if (swa_win > 0) {
            spec_attn_splitw_causal_b<true><<<gp_fb, dim3(64), smw_fb, st>>>(
                k, v, q, q_bstride, bias, b_bstride, mask, part, part_bstride,
                nh, n_kv_head, n_kv_cap, d_nkv0, d_swa_row0, swa_win,
                k_s1, k_s2, v_s1, v_s2, q_s2, b_s2, scale, chunk_len, qper, nsub);
        } else {
            spec_attn_splitw_causal_b<false><<<gp_fb, dim3(64), smw_fb, st>>>(
                k, v, q, q_bstride, bias, b_bstride, mask, part, part_bstride,
                nh, n_kv_head, n_kv_cap, d_nkv0, d_swa_row0, swa_win,
                k_s1, k_s2, v_s1, v_s2, q_s2, b_s2, scale, chunk_len, qper, nsub);
        }
        spec_attn_reduce_causal_b<<<dim3(static_cast<unsigned>(nh), static_cast<unsigned>(bsz), 1),
                                    128, 0, st>>>(
            part, part_bstride, mask, out, o_bstride,
            nh, n_kv_cap, d_nkv0, swa_win, nchunks, chunk_len, 0);
        return;
    }
    const int launched = inkwell_spec_attn_b2_launch(
        k, v, q, q_bstride, bias, b_bstride, mask, part, part_bstride,
        nh, n_kv_head, n_kv_cap, d_nkv0, d_swa_row0, swa_win,
        k_s1, k_s2, v_s1, v_s2, q_s2, b_s2, scale, chunk_len, bsz, stream);
    if (!launched) {
        const int npairs = (bsz + 1) / 2;
        const dim3 gp(static_cast<unsigned>(nchunks),
                      static_cast<unsigned>(n_kv_head),
                      static_cast<unsigned>(npairs));
        const size_t smw = static_cast<size_t>(3 * SPEC_MAX_QG * SPEC_GQA_HD + 8 * SPEC_MAX_QG) * sizeof(float);
        if (swa_win > 0) {
            spec_attn_splitw_causal_b2<true><<<gp, dim3(64), smw, st>>>(
                k, v, q, q_bstride, bias, b_bstride, mask, part, part_bstride,
                nh, n_kv_cap, d_nkv0, d_swa_row0, swa_win,
                k_s1, k_s2, v_s1, v_s2, q_s2, b_s2, scale, chunk_len, bsz);
        } else {
            spec_attn_splitw_causal_b2<false><<<gp, dim3(64), smw, st>>>(
                k, v, q, q_bstride, bias, b_bstride, mask, part, part_bstride,
                nh, n_kv_cap, d_nkv0, d_swa_row0, swa_win,
                k_s1, k_s2, v_s1, v_s2, q_s2, b_s2, scale, chunk_len, bsz);
        }
    }
    spec_attn_reduce_causal_b<<<dim3(static_cast<unsigned>(nh), static_cast<unsigned>(bsz), 1),
                                128, 0, st>>>(
        part, part_bstride, mask, out, o_bstride,
        nh, n_kv_cap, d_nkv0, swa_win, nchunks, chunk_len, 0);
}

void inkwell_spec_attn_decode_split_causal_k8v4_b2(
        const void* k, const void* v, const void* meta,
        const float* q, int q_bstride,
        const float* bias, int b_bstride,
        const float* mask, float* part, size_t part_bstride,
        float* out, int o_bstride,
        int nh, int n_kv_head, int n_kv_cap, const int* d_nkv0,
        const int* d_swa_row0, int swa_win,
        int k_s1, int k_s2, int v_s1, int v_s2, int m_s1, int m_s2,
        int q_s2, int b_s2, float scale, int chunk_len,
        int hk_rot, int hv_rot,
        const float* pkv_pat, const unsigned char* pkv_idx,
        int bsz, void* stream) {
    if (nh != n_kv_head * SPEC_MAX_QG) return;  // rejected by the Rust wrapper
    const int nchunks = (n_kv_cap + chunk_len - 1) / chunk_len;
    const int npairs = (bsz + 1) / 2;
    const dim3 gp(static_cast<unsigned>(nchunks),
                  static_cast<unsigned>(n_kv_head),
                  static_cast<unsigned>(npairs));
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (swa_win > 0) {
        spec_attn_splitw_k8v4_b2<true><<<gp, dim3(64), 0, st>>>(
            k, v, meta, q, q_bstride, bias, b_bstride, mask, part, part_bstride,
            nh, n_kv_cap, d_nkv0, d_swa_row0, swa_win,
            k_s1, k_s2, v_s1, v_s2, m_s1, m_s2, q_s2, b_s2, scale, chunk_len,
            hk_rot, pkv_pat, pkv_idx, bsz);
    } else {
        spec_attn_splitw_k8v4_b2<false><<<gp, dim3(64), 0, st>>>(
            k, v, meta, q, q_bstride, bias, b_bstride, mask, part, part_bstride,
            nh, n_kv_cap, d_nkv0, d_swa_row0, swa_win,
            k_s1, k_s2, v_s1, v_s2, m_s1, m_s2, q_s2, b_s2, scale, chunk_len,
            hk_rot, pkv_pat, pkv_idx, bsz);
    }
    spec_attn_reduce_causal_b<<<dim3(static_cast<unsigned>(nh), static_cast<unsigned>(bsz), 1),
                                128, 0, st>>>(
        part, part_bstride, mask, out, o_bstride,
        nh, n_kv_cap, d_nkv0, swa_win, nchunks, chunk_len, hv_rot);
}

void inkwell_spec_attn_decode_split_causal_b(
        const void* k, const void* v,
        const float* q, int q_bstride,
        const float* bias, int b_bstride,
        const float* mask, float* part, size_t part_bstride,
        float* out, int o_bstride,
        int nh, int n_kv_head, int n_kv_cap, const int* d_nkv0,
        const int* d_swa_row0, int swa_win,
        int k_s1, int k_s2, int v_s1, int v_s2, int q_s2, int b_s2,
        float scale, int chunk_len, int bsz, void* stream) {
    const int ratio = nh / n_kv_head;
    const int nchunks = (n_kv_cap + chunk_len - 1) / chunk_len;
    const int qper = (SPEC_MAX_QG < ratio) ? SPEC_MAX_QG : ratio;
    const int nsub = (ratio + qper - 1) / qper;
    const dim3 gp(static_cast<unsigned>(nchunks),
                  static_cast<unsigned>(n_kv_head * nsub),
                  static_cast<unsigned>(bsz));
    const size_t smw = static_cast<size_t>(3 * SPEC_MAX_QG * SPEC_GQA_HD + 8 * SPEC_MAX_QG) * sizeof(float);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (swa_win > 0) {
        spec_attn_splitw_causal_b<true><<<gp, dim3(64), smw, st>>>(
            k, v, q, q_bstride, bias, b_bstride, mask, part, part_bstride,
            nh, n_kv_head, n_kv_cap, d_nkv0, d_swa_row0, swa_win,
            k_s1, k_s2, v_s1, v_s2, q_s2, b_s2, scale, chunk_len, qper, nsub);
    } else {
        spec_attn_splitw_causal_b<false><<<gp, dim3(64), smw, st>>>(
            k, v, q, q_bstride, bias, b_bstride, mask, part, part_bstride,
            nh, n_kv_head, n_kv_cap, d_nkv0, d_swa_row0, swa_win,
            k_s1, k_s2, v_s1, v_s2, q_s2, b_s2, scale, chunk_len, qper, nsub);
    }
    spec_attn_reduce_causal_b<<<dim3(static_cast<unsigned>(nh), static_cast<unsigned>(bsz), 1),
                                128, 0, st>>>(
        part, part_bstride, mask, out, o_bstride,
        nh, n_kv_cap, d_nkv0, swa_win, nchunks, chunk_len, 0);
}

void inkwell_conv_post(const float* x_in, float* state, const float* w,
                       const float* res, float scale, float* out, int n,
                       void* stream);

void inkwell_spec_conv_post_b(
        const float* x_in, float* state, float* snap,
        const float* w, const float* res, float scale,
        float* out, int n, int bsz, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    for (int b = 0; b < bsz; ++b) {
        const size_t off = static_cast<size_t>(b) * n;
        inkwell_conv_post(x_in + off, state, w,
                          res ? (res + off) : nullptr,
                          scale, out + off, n, stream);
        if (b < bsz - 1 && snap) {
            const int sn = 3 * n;
            spec_conv_snap_copy<<<(sn + 255) / 256, 256, 0, st>>>(
                state, snap + static_cast<size_t>(b) * sn, sn);
        }
    }
}

void inkwell_spec_kv_sconv_b(
        const void* wk, const void* wv,
        const float* xk, int xk_bstride,
        const float* xv, int xv_bstride,
        float* dk, int dk_bstride,
        float* dv, int dv_bstride,
        int nrows, int ncols2, int bsz, void* stream) {
    const dim3 g(static_cast<unsigned>(nrows), 2, static_cast<unsigned>(bsz));
    spec_kv_sconv_b<<<g, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const unsigned short*>(wk),
        static_cast<const unsigned short*>(wv),
        xk, xk_bstride, xv, xv_bstride, dk, dk_bstride, dv, dv_bstride,
        nrows, ncols2);
}

void inkwell_spec_ctrl_triad_b(
        const float* const* x0, const float* const* x1,
        const void* const* down,
        float* const* gates,
        const void* const* wg,
        const void* const* wf,
        const float* const* cur, const float* const* msg,
        float* const* dst, int n, int cur_bs, int msg_bs, int gate_bs,
        float eps, int bsz, void* stream) {
    SpecCtrlRmsPtrs rp{};
    SpecCtrlGfPtrs gp{};
    for (int ci = 0; ci < 3; ++ci) {
        rp.x0[ci] = x0[ci]; rp.x1[ci] = x1[ci];
        rp.w[ci] = static_cast<const __nv_bfloat16*>(down[ci]); rp.dst[ci] = gates[ci];
        gp.wg[ci] = static_cast<const __nv_bfloat16*>(wg[ci]);
        gp.wf[ci] = static_cast<const __nv_bfloat16*>(wf[ci]);
        gp.y[ci] = gates[ci]; gp.cur[ci] = cur[ci]; gp.msg[ci] = msg[ci]; gp.dst[ci] = dst[ci];
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    spec_rms2down_b<4, 3><<<dim3(16, static_cast<unsigned>(3 * bsz)), 256, 0, st>>>(
        rp, n, cur_bs, msg_bs, gate_bs, eps);
    spec_gf_apply_b<3><<<dim3(static_cast<unsigned>((n + 7) / 8), static_cast<unsigned>(3 * bsz)), 256, 0, st>>>(
        gp, n, gate_bs, cur_bs, msg_bs, cur_bs);
}

void inkwell_spec_ctrl_one_b(
        const float* x0, const float* x1,
        const void* down, float* gate,
        const void* wg, const void* wf,
        const float* cur, const float* msg,
        float* dst, int n, int cur_bs, int msg_bs, int gate_bs,
        float eps, int bsz, void* stream) {
    SpecCtrlRmsPtrs rp{};
    SpecCtrlGfPtrs gp{};
    rp.x0[0] = x0; rp.x1[0] = x1;
    rp.w[0] = static_cast<const __nv_bfloat16*>(down); rp.dst[0] = gate;
    gp.wg[0] = static_cast<const __nv_bfloat16*>(wg);
    gp.wf[0] = static_cast<const __nv_bfloat16*>(wf);
    gp.y[0] = gate; gp.cur[0] = cur; gp.msg[0] = msg; gp.dst[0] = dst;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    spec_rms2down_b<4, 1><<<dim3(16, static_cast<unsigned>(bsz)), 256, 0, st>>>(
        rp, n, cur_bs, msg_bs, gate_bs, eps);
    spec_gf_apply_b<1><<<dim3(static_cast<unsigned>((n + 7) / 8), static_cast<unsigned>(bsz)), 256, 0, st>>>(
        gp, n, gate_bs, cur_bs, msg_bs, cur_bs);
}

void inkwell_spec_gate_router_fused_b(
        const void* w, const float* x, int x_bstride,
        const void* bias, float* out, int out_bstride,
        int nrows, int ncols2, int k, float wscale, float wfloor,
        int bsz, void* stream) {
    if (nrows == 128 && bsz >= 1 && bsz <= SPEC_MAX_B) {
        spec_gate_router_fused_b<<<dim3(32, static_cast<unsigned>(bsz)), 256, 0,
                                   static_cast<cudaStream_t>(stream)>>>(
            static_cast<const unsigned short*>(w), x, x_bstride,
            static_cast<const float*>(bias), out, out_bstride,
            ncols2, k, wscale, wfloor);
    }
}

void inkwell_spec_loopcd_b(
        float* z, const float* ref, const unsigned* mask,
        float* weight, int n, int bstride, float omega, int hidden,
        int bsz, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (weight)
        spec_loopcd_margin_b<<<static_cast<unsigned>(bsz), 256, 0, st>>>(z, n, bstride, omega, weight);
    spec_loopcd_apply_b<<<dim3(static_cast<unsigned>((n + 255) / 256), static_cast<unsigned>(bsz)), 256, 0, st>>>(
        z, ref, mask, weight, n, bstride, omega, hidden);
}

void inkwell_spec_mix_ptrs_b_dev_fallback(
        const float* const* rows_dev, const int* nrows_dev,
        const float* q, float* out, int embd, int qcols, int bsz,
        float scale, void* stream) {
    spec_mix_ptrs_b_dev_fallback<<<dim3(1, static_cast<unsigned>(bsz * qcols)), 256, 0,
                                   static_cast<cudaStream_t>(stream)>>>(
        rows_dev, nrows_dev, q, out, embd, qcols, scale);
}

void inkwell_spec_rmsnorm_mul_b(
        const float* const* xs, const float* const* ws, float* const* outs,
        int rows_per_tok, int n, int x_bs, int o_bs, float eps, int bsz, void* stream) {
    SpecRms3Ptrs p{};
    for (int r = 0; r < rows_per_tok && r < 3; ++r) {
        p.x[r] = xs[r]; p.w[r] = ws[r]; p.o[r] = outs[r];
    }
    spec_rmsnorm_mul_b<<<dim3(static_cast<unsigned>(rows_per_tok), static_cast<unsigned>(bsz)),
                         1024, 0, static_cast<cudaStream_t>(stream)>>>(p, n, x_bs, o_bs, eps);
}

void inkwell_spec_pack_route_ids(
        const float* route_out, int* ids_out, int bsz, void* stream) {
    spec_pack_route_ids<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(route_out, ids_out, bsz);
}

// ---------------------------------------------------------------------------
// 5. DSpark MTP drafter kernels (EXL3 body + FP16 ring KV + Markov GRU)
//    Exact reference math: opt/kbench/drafter/acceptance_proxy.cu
// ---------------------------------------------------------------------------

__global__ void mtp_dflare_mix_norm_k(
        const float* __restrict__ feats, int feat_stride, int row_stride,
        const float* __restrict__ alpha4,
        const float* __restrict__ w,
        float* __restrict__ out,
        int dim, float eps) {
    __shared__ float s_red[8];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float a0 = alpha4[0], a1 = alpha4[1], a2 = alpha4[2], a3 = alpha4[3];
    const size_t ro = static_cast<size_t>(row) * row_stride;
    float ss = 0.f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = a0 * feats[0 * static_cast<size_t>(feat_stride) + ro + i]
                      + a1 * feats[1 * static_cast<size_t>(feat_stride) + ro + i]
                      + a2 * feats[2 * static_cast<size_t>(feat_stride) + ro + i]
                      + a3 * feats[3 * static_cast<size_t>(feat_stride) + ro + i];
        out[static_cast<size_t>(row) * dim + i] = v;
        ss += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.f;
        for (int o = 4; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        const size_t oi = static_cast<size_t>(row) * dim + i;
        out[oi] = out[oi] * inv * (w ? w[i] : 1.f);
    }
}

__global__ void mtp_add_rmsnorm_k(
        const float* __restrict__ x,
        const float* __restrict__ res,
        const float* __restrict__ w,
        float* __restrict__ out,
        float* __restrict__ res_out,
        int dim, float eps) {
    __shared__ float s_red[8];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const size_t ro = static_cast<size_t>(row) * dim;
    float ss = 0.f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = x[ro + i] + (res ? res[ro + i] : 0.f);
        if (res_out) res_out[ro + i] = v;
        out[ro + i] = v;
        ss += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.f;
        for (int o = 4; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        out[ro + i] = out[ro + i] * inv * w[i];
    }
}

__global__ void mtp_qk_norm_rope_k(
        float* __restrict__ x,
        const float* __restrict__ w,
        int pos0, int nb, int nh, int hd, float theta, float eps) {
    const int r = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    if (r >= nb || h >= nh) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int hh = hd >> 1;
    __shared__ float s_x[128];
    __shared__ float s_inv;
    float* p = x + (static_cast<size_t>(r) * nh + h) * hd;
    float v = (tid < hd) ? p[tid] : 0.f;
    float ss = v * v;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        s_inv = rsqrtf(tot / static_cast<float>(hd) + eps);
    }
    __syncthreads();
    if (tid < hd) s_x[tid] = v * s_inv * w[tid];
    __syncthreads();
    if (tid < hh) {
        const float pos = static_cast<float>(pos0 + r);
        const float f = pos * powf(theta, -2.f * static_cast<float>(tid) / static_cast<float>(hd));
        const float co = cosf(f);
        const float si = sinf(f);
        const float x1 = s_x[tid];
        const float x2 = s_x[tid + hh];
        p[tid] = x1 * co - x2 * si;
        p[tid + hh] = x2 * co + x1 * si;
    }
}

__global__ void mtp_kv_append_f16_k(
        const float* __restrict__ src,
        __half* __restrict__ dst,
        int pos0, int n_rows, int cap, int nkv, int hd) {
    const int total = n_rows * nkv * hd;
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total) return;
    const int d = idx % hd;
    const int tmp = idx / hd;
    const int h = tmp % nkv;
    const int r = tmp / nkv;
    const int slot = (pos0 + r) % cap;
    dst[(static_cast<size_t>(slot) * nkv + h) * hd + d] = __float2half(src[idx]);
}

__global__ void mtp_gqa3_attn_f16_k(
        const float* __restrict__ q,
        const __half* __restrict__ kc,
        const __half* __restrict__ vc,
        const float* __restrict__ kb,
        const float* __restrict__ vb,
        float* __restrict__ out,
        int c, int win_lo, int cap, int nb, int nkv, int g, int hd) {
    const int r = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int nh = nkv * g;
    if (r >= nb || h >= nh) return;
    const int kvh = h / g;
    const int nctx = (c > win_lo) ? (c - win_lo) : 0;
    const int T = nctx + nb;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float scale = rsqrtf(static_cast<float>(hd));
    const float* qr = q + (static_cast<size_t>(r) * nh + h) * hd;
    float qv = (tid < hd) ? qr[tid] : 0.f;

    // Online softmax across T = nctx + nb keys/values (exact FP32 accumulation).
    float m_run = -1e30f;
    float l_run = 0.f;
    float o_val = 0.f;
    __shared__ float s_dot[4];
    __shared__ float s_q[128];
    if (tid < hd) s_q[tid] = qv;
    __syncthreads();
    for (int t = 0; t < T; ++t) {
        float kv;
        float vv;
        if (t < nctx) {
            const int slot = (win_lo + t) % cap;
            const size_t off = (static_cast<size_t>(slot) * nkv + kvh) * hd + tid;
            kv = __half2float(kc[off]);
            vv = __half2float(vc[off]);
        } else {
            const size_t off = (static_cast<size_t>(t - nctx) * nkv + kvh) * hd + tid;
            kv = kb[off];
            vv = vb[off];
        }
        float d = s_q[tid] * kv;
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        if (lane == 0) s_dot[wid] = d;
        __syncthreads();
        const float dot = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * scale;
        if (dot > m_run) {
            const float e = expf(m_run - dot);
            m_run = dot;
            l_run = l_run * e + 1.f;
            o_val = o_val * e + vv;
        } else {
            const float e = expf(dot - m_run);
            l_run += e;
            o_val += e * vv;
        }
        __syncthreads();
    }
    if (tid < hd) {
        out[(static_cast<size_t>(r) * nh + h) * hd + tid] = o_val / l_run;
    }
}

__global__ void mtp_silu_mul_k(
        const float* __restrict__ g,
        const float* __restrict__ u,
        float* __restrict__ out,
        int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        const float gv = g[i];
        out[i] = (gv / (1.f + expf(-gv))) * u[i];
    }
}

__global__ void mtp_markov_pack_k(
        const float* __restrict__ state,
        const float* __restrict__ w1_row,
        const float* __restrict__ hid_i,
        const float* __restrict__ f2,
        float* __restrict__ rnn_in,
        int rank, int h) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = 2 * rank + 2 * h;
    if (i >= total) return;
    if (i < rank) rnn_in[i] = state[i];
    else if (i < 2 * rank) rnn_in[i] = w1_row[i - rank];
    else if (i < 2 * rank + h) rnn_in[i] = hid_i[i - 2 * rank];
    else rnn_in[i] = f2[i - 2 * rank - h];
}

__global__ void mtp_markov_gru_k(
        const float* __restrict__ raw,
        const float* __restrict__ rnn_bias,
        float* __restrict__ state,
        float* __restrict__ latent,
        int rank) {
    const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= rank) return;
    const float gt = 1.f / (1.f + expf(-(raw[c] + rnn_bias[c])));
    const float cand = tanhf(raw[rank + c] + rnn_bias[rank + c]);
    state[c] = gt * state[c] + (1.f - gt) * cand;
    latent[c] = tanhf(raw[2 * rank + c] + rnn_bias[2 * rank + c]);
}

__global__ void mtp_add_bias_res_k(
        const float* __restrict__ ho,
        const float* __restrict__ bias,
        const float* __restrict__ res,
        float* __restrict__ out,
        int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) out[i] = ho[i] + bias[i] + res[i];
}

// Same expression as `ink_softcap`; `cap <= 0` leaves the logit unchanged.
__device__ __forceinline__ float mtp_softcap(float v, float cap) {
    return (cap > 0.f) ? cap * tanhf(v / cap) : v;
}

__device__ __forceinline__ void mtp_online_merge(
        float& m1, int& i1, float& d1, float m2, int i2, float d2) {
    if (d2 == 0.f) return;
    if (d1 == 0.f) {
        m1 = m2;
        i1 = i2;
        d1 = d2;
    } else if (m2 > m1) {
        d1 = d2 + d1 * expf(m1 - m2);
        m1 = m2;
        i1 = i2;
    } else if (m2 == m1) {
        d1 += d2;
        if (i2 < i1) i1 = i2;
    } else {
        d1 += d2 * expf(m2 - m1);
    }
}

__global__ void __launch_bounds__(256) mtp_argmax_prob_part_k(
        const float* __restrict__ logits,
        int n, float softcap,
        float* __restrict__ part_val,
        int* __restrict__ part_idx,
        float* __restrict__ part_sum) {
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    __shared__ float s_sum[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int bx = static_cast<int>(blockIdx.x);
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    const int gtid = bx * static_cast<int>(blockDim.x) + tid;

    float best = -INFINITY;
    int bi = 0x7fffffff;
    float den = 0.f;

    const int n4 = n >> 2;
    if ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0) {
        const float4* l4 = reinterpret_cast<const float4*>(logits);
        for (int i4 = gtid; i4 < n4; i4 += stride) {
            const float4 v4 = __ldg(&l4[i4]);
            const int base = i4 << 2;
            const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                mtp_online_merge(best, bi, den, mtp_softcap(vals[c], softcap), base + c, 1.f);
            }
        }
        for (int i = (n4 << 2) + gtid; i < n; i += stride) {
            mtp_online_merge(best, bi, den, mtp_softcap(__ldg(&logits[i]), softcap), i, 1.f);
        }
    } else {
        for (int i = gtid; i < n; i += stride) {
            mtp_online_merge(best, bi, den, mtp_softcap(__ldg(&logits[i]), softcap), i, 1.f);
        }
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        const float od = __shfl_xor_sync(0xffffffffu, den, o);
        mtp_online_merge(best, bi, den, ov, oi, od);
    }
    if (lane == 0) {
        s_val[wid] = best;
        s_idx[wid] = bi;
        s_sum[wid] = den;
    }
    __syncthreads();
    if (wid == 0) {
        float bv = (lane < 8) ? s_val[lane] : -INFINITY;
        int bix = (lane < 8) ? s_idx[lane] : 0x7fffffff;
        float bd = (lane < 8) ? s_sum[lane] : 0.f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
            const float od = __shfl_xor_sync(0xffffffffu, bd, o);
            mtp_online_merge(bv, bix, bd, ov, oi, od);
        }
        if (lane == 0) {
            part_val[bx] = bv;
            part_idx[bx] = bix;
            part_sum[bx] = bd;
        }
    }
}

__global__ void __launch_bounds__(64) mtp_argmax_prob_merge_k(
        const float* __restrict__ part_val,
        const int* __restrict__ part_idx,
        const float* __restrict__ part_sum,
        int n_parts,
        int* __restrict__ out_id,
        float* __restrict__ out_prob) {
    __shared__ float s_val[2];
    __shared__ int s_idx[2];
    __shared__ float s_sum[2];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float best = (tid < n_parts) ? part_val[tid] : -INFINITY;
    int bi = (tid < n_parts) ? part_idx[tid] : 0x7fffffff;
    float den = (tid < n_parts) ? part_sum[tid] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        const float od = __shfl_xor_sync(0xffffffffu, den, o);
        mtp_online_merge(best, bi, den, ov, oi, od);
    }
    if (lane == 0) {
        s_val[wid] = best;
        s_idx[wid] = bi;
        s_sum[wid] = den;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = s_val[0];
        int bix = s_idx[0];
        float bd = s_sum[0];
        mtp_online_merge(bv, bix, bd, s_val[1], s_idx[1], s_sum[1]);
        *out_id = bix;
        *out_prob = (bd > 0.f) ? (1.f / bd) : 0.f;
    }
}

__global__ void mtp_argmax_prob_k(
        const float* __restrict__ logits,
        int n, float softcap,
        int* __restrict__ out_id,
        float* __restrict__ out_prob) {
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    __shared__ float s_sum[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float best = -1e30f;
    int bi = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = mtp_softcap(logits[i], softcap);
        if (v > best) { best = v; bi = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    if (lane == 0) { s_val[wid] = best; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float bv = (lane < 8) ? s_val[lane] : -1e30f;
        int bix = (lane < 8) ? s_idx[lane] : 0;
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
            if (ov > bv || (ov == bv && oi < bix)) { bv = ov; bix = oi; }
        }
        if (lane == 0) { s_val[0] = bv; s_idx[0] = bix; }
    }
    __syncthreads();
    const float mx = s_val[0];
    float den = 0.f;
    for (int i = tid; i < n; i += blockDim.x) den += expf(mtp_softcap(logits[i], softcap) - mx);
    for (int o = 16; o > 0; o >>= 1) den += __shfl_xor_sync(0xffffffffu, den, o);
    if (lane == 0) s_sum[wid] = den;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? s_sum[lane] : 0.f;
        for (int o = 4; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (lane == 0) {
            *out_id = s_idx[0];
            *out_prob = 1.f / t;
        }
    }
}

void inkwell_mtp_dflare_mix_norm(
        const float* feats, int feat_stride, int row_stride,
        const float* alpha4, const float* w, float* out,
        int n_rows, int dim, float eps, void* stream) {
    mtp_dflare_mix_norm_k<<<static_cast<unsigned>(n_rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        feats, feat_stride, row_stride, alpha4, w, out, dim, eps);
}

void inkwell_mtp_add_rmsnorm(
        const float* x, const float* res, const float* w,
        float* out, float* res_out, int n_rows, int dim, float eps, void* stream) {
    mtp_add_rmsnorm_k<<<static_cast<unsigned>(n_rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, res, w, out, res_out, dim, eps);
}

void inkwell_mtp_qk_norm_rope(
        float* x, const float* w, int pos0, int nb, int nh, int hd,
        float theta, float eps, void* stream) {
    mtp_qk_norm_rope_k<<<dim3(static_cast<unsigned>(nb), static_cast<unsigned>(nh)), 128, 0,
                         static_cast<cudaStream_t>(stream)>>>(x, w, pos0, nb, nh, hd, theta, eps);
}

void inkwell_mtp_kv_append_f16(
        const float* src, void* dst, int pos0, int n_rows, int cap, int nkv, int hd, void* stream) {
    const int total = n_rows * nkv * hd;
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    mtp_kv_append_f16_k<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src, static_cast<__half*>(dst), pos0, n_rows, cap, nkv, hd);
}

void inkwell_mtp_gqa3_attn_f16(
        const float* q, const void* kc, const void* vc,
        const float* kb, const float* vb, float* out,
        int c, int win_lo, int cap, int nb, int nkv, int g, int hd, void* stream) {
    mtp_gqa3_attn_f16_k<<<dim3(static_cast<unsigned>(nb), static_cast<unsigned>(nkv * g)), 128, 0,
                          static_cast<cudaStream_t>(stream)>>>(
        q, static_cast<const __half*>(kc), static_cast<const __half*>(vc),
        kb, vb, out, c, win_lo, cap, nb, nkv, g, hd);
}

void inkwell_mtp_silu_mul(
        const float* g, const float* u, float* out, int n, void* stream) {
    const unsigned grid = static_cast<unsigned>((n + 255) / 256);
    mtp_silu_mul_k<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(g, u, out, n);
}

void inkwell_mtp_markov_pack(
        const float* state, const float* w1_row, const float* hid_i, const float* f2,
        float* rnn_in, int rank, int h, void* stream) {
    const int total = 2 * rank + 2 * h;
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    mtp_markov_pack_k<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        state, w1_row, hid_i, f2, rnn_in, rank, h);
}

void inkwell_mtp_markov_gru(
        const float* raw, const float* rnn_bias, float* state, float* latent,
        int rank, void* stream) {
    const unsigned grid = static_cast<unsigned>((rank + 255) / 256);
    mtp_markov_gru_k<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        raw, rnn_bias, state, latent, rank);
}

void inkwell_mtp_add_bias_res(
        const float* ho, const float* bias, const float* res, float* out,
        int n, void* stream) {
    const unsigned grid = static_cast<unsigned>((n + 255) / 256);
    mtp_add_bias_res_k<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(ho, bias, res, out, n);
}

void inkwell_mtp_argmax_prob(
        const float* logits, int n, float softcap,
        float* part_val, int* part_idx, float* part_sum,
        int* out_id, float* out_prob, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (part_val != nullptr && part_idx != nullptr && part_sum != nullptr && n >= 1024) {
        constexpr int kParts = 64;
        mtp_argmax_prob_part_k<<<kParts, 256, 0, st>>>(logits, n, softcap, part_val, part_idx, part_sum);
        mtp_argmax_prob_merge_k<<<1, 64, 0, st>>>(part_val, part_idx, part_sum, kParts, out_id, out_prob);
    } else {
        mtp_argmax_prob_k<<<1, 256, 0, st>>>(logits, n, softcap, out_id, out_prob);
    }
}

struct SpecDescUpdate {
    unsigned int dest_idx;
    unsigned int pad;
    unsigned long long row[9];
};

static_assert(sizeof(SpecDescUpdate) == 80, "SpecDescUpdate ABI mismatch");

__global__ void spec_scatter_desc_rows_k(
        const SpecDescUpdate* __restrict__ updates,
        unsigned long long* __restrict__ desc_rows,
        int n) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= n) return;
    const int t = static_cast<int>(threadIdx.x);
    if (t < 9) {
        const size_t dst = static_cast<size_t>(updates[i].dest_idx) + t;
        desc_rows[dst] = updates[i].row[t];
    }
}

void inkwell_spec_scatter_desc_rows(
        const void* updates, unsigned long long* desc_rows, int n, void* stream) {
    if (n <= 0) return;
    spec_scatter_desc_rows_k<<<static_cast<unsigned>(n), 32, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const SpecDescUpdate*>(updates), desc_rows, n);
}

__global__ void spec_had_in_gated_b_k(
        const float* __restrict__ a, const float* __restrict__ gate,
        const uint16_t* __restrict__ suh, float* __restrict__ xh,
        int k, int bsz) {
    const int seg = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.y);
    const int base = seg * 128;
    if (b >= bsz || base >= k) return;
    const size_t roff = static_cast<size_t>(b) * k;
    const int e0 = base + lane * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = e0 + i;
        if (e < k) {
            const float sig = 1.f / (1.f + expf(-gate[roff + e]));
            const float xg = __fmul_rn(a[roff + e], sig);
            v[i] = __fmul_rn(xg, __half2float(__ushort_as_half(suh[e])));
        } else {
            v[i] = 0.f;
        }
    }
    spec_had128_warp(v, lane * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = e0 + i;
        if (e < k) xh[roff + e] = v[i] * INV_SQRT128;
    }
}

void inkwell_spec_had_in_gated_b(
        const float* a, const float* gate, const uint16_t* suh,
        float* xh, int k, int bsz, void* stream) {
    const dim3 g(static_cast<unsigned>((k + 511) / 512), static_cast<unsigned>(bsz), 1);
    spec_had_in_gated_b_k<<<g, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        a, gate, suh, xh, k, bsz);
}

}  // extern "C"

// ---------------------------------------------------------------------------
// 6. DFlash 2 block drafter kernels (Q4 g128 trunk + FP16 ring KV + top-16)
//    These only shape drafts; the target verifies every token, so none of
//    them is part of the bit-exactness contract at the top of this file.
//    Row counts are template parameters so per-row accumulators stay in
//    registers.
// ---------------------------------------------------------------------------

namespace {

constexpr int DFLASH_GROUP = 128;
constexpr int DFLASH_G = 4;
constexpr int DFLASH_HD = 128;
constexpr int DFLASH_TOPK = 16;
constexpr int DFLASH_TOPK_PARTS = 256;
constexpr int DFLASH_TOPK_SPAN = 1024;  // logits per partial: 256 threads x 4
constexpr float DFLASH_NEG = -1e38f;

__device__ __forceinline__ int dflash_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        c += static_cast<int>(static_cast<signed char>((a >> (8 * i)) & 0xff))
           * static_cast<int>(static_cast<signed char>((b >> (8 * i)) & 0xff));
    }
    return c;
#endif
}

// Concatenate the four target taps of each row: `[4][rows][dim]` -> `[rows][4 * dim]`.
__global__ void dflash_pack_taps_k(
        const float* __restrict__ feats, int feat_stride, int row_stride,
        float* __restrict__ out, int n_rows, int dim) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int wide = 4 * dim;
    if (idx >= n_rows * wide) return;
    const int r = idx / wide;
    const int rem = idx - r * wide;
    const int t = rem / dim;
    const int d = rem - t * dim;
    out[idx] = feats[static_cast<size_t>(t) * feat_stride + static_cast<size_t>(r) * row_stride + d];
}

// Quantize the block's 128 values (one per thread) to symmetric int8 with one
// shared scale. `xq` is the thread's own slot, `xs` the group's.
__device__ __forceinline__ void dflash_quant_group(float v, int8_t* xq, float* xs) {
    __shared__ float s_max[4];
    const int tid = static_cast<int>(threadIdx.x);
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if ((tid & 31) == 0) s_max[tid >> 5] = am;
    __syncthreads();
    const float amax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    const bool live = amax > 1e-12f;
    const float inv = live ? 127.0f / amax : 0.0f;
    *xq = static_cast<int8_t>(max(-127, min(127, static_cast<int>(rintf(v * inv)))));
    if (tid == 0) *xs = live ? amax / 127.0f : 1.0f;
}

__global__ void __launch_bounds__(128) dflash_quant_x_g128_k(
        const float* __restrict__ x, int8_t* __restrict__ xq,
        float* __restrict__ xs, int k) {
    const int g = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const size_t e = static_cast<size_t>(r) * k + g * DFLASH_GROUP + threadIdx.x;
    dflash_quant_group(x[e], xq + e, xs + r * (k / DFLASH_GROUP) + g);
}

// Sum two per-lane accumulators over the warp in five shuffles instead of ten:
// lanes 0-15 end with the total of `a`, lanes 16-31 with the total of `b`.
__device__ __forceinline__ float dflash_sum_pair(float a, float b, int lane) {
    const bool upper = (lane & 16) != 0;
    float s = (upper ? b : a) + __shfl_xor_sync(0xffffffffu, upper ? a : b, 16);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}

// Write a warp's two adjacent output columns `out` and `out + 1`.
template <int R>
__device__ __forceinline__ void dflash_store_pair(
        const float (&ya)[R], const float (&yb)[R], float* y, int n, int out) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float s = dflash_sum_pair(ya[r], yb[r], lane);
        if ((lane & 15) == 0) y[static_cast<size_t>(r) * n + out + (lane >> 4)] = s;
    }
}

// 32 Q4 weights as signed bytes scaled by 16. A nibble stores `q + 8`, so
// flipping its top bit gives two's complement `q`, and leaving it in the high
// half of a byte gives `16 * q` without sign extension.
struct DflashQ4x32 {
    int lo[4], hi[4];
};

__device__ __forceinline__ DflashQ4x32 dflash_q4_unpack(const uint4& p) {
    const uint32_t w[4] = {p.x, p.y, p.z, p.w};
    DflashQ4x32 q;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t t = w[i] ^ 0x88888888u;
        q.lo[i] = static_cast<int>((t << 4) & 0xf0f0f0f0u);
        q.hi[i] = static_cast<int>(t & 0xf0f0f0f0u);
    }
    return q;
}

__device__ __forceinline__ float dflash_q4_dot(
        const DflashQ4x32& q, const int4& x0, const int4& x1) {
    int s = dflash_dp4a(q.lo[0], x0.x, 0);
    s = dflash_dp4a(q.hi[0], x0.y, s);
    s = dflash_dp4a(q.lo[1], x0.z, s);
    s = dflash_dp4a(q.hi[1], x0.w, s);
    s = dflash_dp4a(q.lo[2], x1.x, s);
    s = dflash_dp4a(q.hi[2], x1.y, s);
    s = dflash_dp4a(q.lo[3], x1.z, s);
    s = dflash_dp4a(q.hi[3], x1.w, s);
    return static_cast<float>(s);
}

// Q4 (group 128) x int8 dot products of two weight rows `a` and `b` per warp
// against R activation rows. A warp covers eight groups per step, four lanes
// each. The group scale is common to those lanes, so each lane scales its own
// partial and the caller reduces once at the end. The block's 256 threads share
// each step's activations through shared memory; the weight loads are issued
// first so they overlap that fill.
template <int R>
__device__ __forceinline__ void dflash_q4_pair(
        const uint4* wa, const uint16_t* sa, const uint4* wb, const uint16_t* sb,
        const int4* xq, const float* xs, int k, float (&ya)[R], float (&yb)[R]) {
    __shared__ int4 s_x[R][64];
    __shared__ float s_s[R][8];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int slot = lane >> 2;
    const int ng = k / DFLASH_GROUP;
#pragma unroll
    for (int r = 0; r < R; ++r) ya[r] = yb[r] = 0.f;
    for (int g0 = 0; g0 < ng; g0 += 8) {
        const int g = g0 + slot;
        const bool live = g < ng;
        uint4 pa = make_uint4(0u, 0u, 0u, 0u), pb = pa;
        float ca = 0.f, cb = 0.f;
        if (live) {
            pa = __ldg(wa + g0 * 4 + lane);
            pb = __ldg(wb + g0 * 4 + lane);
            ca = __half2float(__ushort_as_half(__ldg(sa + g)));
            cb = __half2float(__ushort_as_half(__ldg(sb + g)));
        }
        for (int i = tid; i < R * 64; i += 256) {
            const int r = i >> 6;
            const int at = g0 * 8 + (i & 63);
            if (at < ng * 8) s_x[r][i & 63] = __ldg(xq + static_cast<size_t>(r) * (k / 16) + at);
        }
        if (tid < R * 8 && g0 + (tid & 7) < ng) {
            // The 1/16 undoes the scaling of `DflashQ4x32`.
            s_s[tid >> 3][tid & 7] = 0.0625f * __ldg(xs + (tid >> 3) * ng + g0 + (tid & 7));
        }
        __syncthreads();
        if (live) {
            const DflashQ4x32 qa = dflash_q4_unpack(pa);
            const DflashQ4x32 qb = dflash_q4_unpack(pb);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int4 x0 = s_x[r][lane * 2];
                const int4 x1 = s_x[r][lane * 2 + 1];
                const float s = s_s[r][slot];
                ya[r] += dflash_q4_dot(qa, x0, x1) * (ca * s);
                yb[r] += dflash_q4_dot(qb, x0, x1) * (cb * s);
            }
        }
        __syncthreads();
    }
}

// Up to three Q4 matrices sharing one input, 16 output columns per block. The
// matrices are separate arguments because indexing an array of them would
// force the parameters into local memory. Every `n` is a multiple of 16.
template <int R>
__global__ void __launch_bounds__(256) dflash_q4_g128_gemm_k(
        const uint4* __restrict__ w0, const uint16_t* __restrict__ s0, float* __restrict__ y0, int n0,
        const uint4* __restrict__ w1, const uint16_t* __restrict__ s1, float* __restrict__ y1, int n1,
        const uint4* __restrict__ w2, const uint16_t* __restrict__ s2, float* __restrict__ y2, int n2,
        const int4* __restrict__ xq, const float* __restrict__ xs, int k) {
    int out = static_cast<int>(blockIdx.x) * 16;
    const uint4* w = w0;
    const uint16_t* s = s0;
    float* y = y0;
    int n = n0;
    if (out >= n0 + n1) {
        w = w2; s = s2; y = y2; n = n2;
        out -= n0 + n1;
    } else if (out >= n0) {
        w = w1; s = s1; y = y1; n = n1;
        out -= n0;
    }
    out += static_cast<int>(threadIdx.x >> 5) * 2;
    const int ng = k / DFLASH_GROUP;
    const uint4* wa = w + static_cast<size_t>(out) * (k / 32);
    const uint16_t* sa = s + static_cast<size_t>(out) * ng;
    float ya[R], yb[R];
    dflash_q4_pair<R>(wa, sa, wa + k / 32, sa + ng, xq, xs, k, ya, yb);
    dflash_store_pair<R>(ya, yb, y, n, out);
}

// Fused `silu(gate x) * (up x)`, 8 output columns per block: each warp's pair
// is the same row of both matrices. `n` is a multiple of 8.
template <int R>
__global__ void __launch_bounds__(256) dflash_q4_g128_gate_up_k(
        const uint4* __restrict__ wg, const uint16_t* __restrict__ sg,
        const uint4* __restrict__ wu, const uint16_t* __restrict__ su,
        const int4* __restrict__ xq, const float* __restrict__ xs,
        float* __restrict__ act, int k, int n) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int out = static_cast<int>(blockIdx.x * 8 + (threadIdx.x >> 5));
    const size_t wo = static_cast<size_t>(out) * (k / 32);
    const size_t so = static_cast<size_t>(out) * (k / DFLASH_GROUP);
    float yg[R], yu[R];
    dflash_q4_pair<R>(wg + wo, sg + so, wu + wo, su + so, xq, xs, k, yg, yu);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float g = dflash_sum_pair(yg[r], yu[r], lane);
        const float u = __shfl_xor_sync(0xffffffffu, g, 16);
        if (lane == 0) act[static_cast<size_t>(r) * n + out] = (g / (1.f + expf(-g))) * u;
    }
}

__device__ __forceinline__ void dflash_widen8(const uint4& p, float (&f)[8]) {
    const uint32_t w[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = __half2float(__ushort_as_half(static_cast<unsigned short>(w[i] & 0xffffu)));
        f[2 * i + 1] = __half2float(__ushort_as_half(static_cast<unsigned short>(w[i] >> 16)));
    }
}

__device__ __forceinline__ float dflash_f16_dot(
        const float (&w)[8], const float4& x0, const float4& x1, float acc) {
    acc = fmaf(w[0], x0.x, acc);
    acc = fmaf(w[1], x0.y, acc);
    acc = fmaf(w[2], x0.z, acc);
    acc = fmaf(w[3], x0.w, acc);
    acc = fmaf(w[4], x1.x, acc);
    acc = fmaf(w[5], x1.y, acc);
    acc = fmaf(w[6], x1.z, acc);
    return fmaf(w[7], x1.w, acc);
}

// Small dense FP16 projection with the Q4 kernel's layout: 16 output columns
// per block, two per warp, 256 shared activations per step. `k` is a multiple
// of 256 and `n` of 16.
template <int R>
__global__ void __launch_bounds__(256) dflash_f16_gemm_k(
        const uint16_t* __restrict__ w, const float* __restrict__ x,
        float* __restrict__ y, int k, int n) {
    __shared__ float4 s_x[R][64];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int out = static_cast<int>(blockIdx.x) * 16 + (tid >> 5) * 2;
    const uint4* wa = reinterpret_cast<const uint4*>(w + static_cast<size_t>(out) * k) + lane;
    const uint4* wb = wa + k / 8;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float ya[R], yb[R];
#pragma unroll
    for (int r = 0; r < R; ++r) ya[r] = yb[r] = 0.f;
    for (int j = 0; j < k; j += 256) {
        const uint4 pa = __ldg(wa + j / 8);
        const uint4 pb = __ldg(wb + j / 8);
        for (int i = tid; i < R * 64; i += 256) {
            s_x[i >> 6][i & 63] = __ldg(x4 + static_cast<size_t>(i >> 6) * (k / 4) + j / 4 + (i & 63));
        }
        __syncthreads();
        float fa[8], fb[8];
        dflash_widen8(pa, fa);
        dflash_widen8(pb, fb);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4 x0 = s_x[r][lane * 2];
            const float4 x1 = s_x[r][lane * 2 + 1];
            ya[r] = dflash_f16_dot(fa, x0, x1, ya[r]);
            yb[r] = dflash_f16_dot(fb, x0, x1, yb[r]);
        }
        __syncthreads();
    }
    dflash_store_pair<R>(ya, yb, y, n, out);
}

// Two-tap causal depthwise conv over the block: a static per-channel kernel
// plus a per-row dynamic correction shared by 16 channels.
__device__ __forceinline__ float dflash_conv_at(
        const float* x, const float* base, const float* cf,
        int h, int r, int d, int is_finish) {
    const int groups = h >> 4;
    const int g = d >> 4;
    const float* xr = x + static_cast<size_t>(r) * h + d;
    const float* bs = base + (is_finish ? 2 * h : 0);
    const float* cr = cf + static_cast<size_t>((r * 2 + (is_finish ? 1 : 0)) * 2) * groups;
    const float val1 = (r > 0) ? *(xr - h) : 0.0f;
    return *xr * (bs[d] + cr[g]) + val1 * (bs[h + d] + cr[groups + g]);
}

// `out` must not alias `x`, since row r reads row r - 1.
__global__ void dflash_dyn_conv_k(
        const float* __restrict__ x, const float* __restrict__ base,
        const float* __restrict__ cf, float* __restrict__ out,
        int nb, int h, int is_finish) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= nb * h) return;
    const int r = idx / h;
    out[idx] = dflash_conv_at(x, base, cf, h, r, idx - r * h, is_finish);
}

// The start conv, quantized in place of a separate `dflash_quant_x_g128_k`.
__global__ void __launch_bounds__(128) dflash_conv_quant_g128_k(
        const float* __restrict__ x, const float* __restrict__ base,
        const float* __restrict__ cf, int8_t* __restrict__ xq,
        float* __restrict__ xs, int h) {
    const int g = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const int d = g * DFLASH_GROUP + static_cast<int>(threadIdx.x);
    const float v = dflash_conv_at(x, base, cf, h, r, d, 0);
    dflash_quant_group(v, xq + static_cast<size_t>(r) * h + d, xs + r * (h / DFLASH_GROUP) + g);
}

// Non-causal GQA over the FP16 context ring plus the FP32 block, with the
// symmetric window `|kp - qp| < window`. One block serves the four query heads
// of a KV head for Q consecutive rows, so those rows share each ring read. Each
// warp runs an online softmax over every fourth key and the four partial
// softmaxes merge at the end.
template <int Q>
__global__ void __launch_bounds__(128) dflash_gqa_attn_f16_k(
        const float* __restrict__ q,
        const __half* __restrict__ kc, const __half* __restrict__ vc,
        const float* __restrict__ kb, const float* __restrict__ vb,
        float* __restrict__ out,
        int r0, int c, int cap, int nb, int nkv, int window) {
    __shared__ float s_m[4][Q][DFLASH_G];
    __shared__ float s_l[4][Q][DFLASH_G];
    __shared__ float4 s_acc[4][Q][DFLASH_G][32];
    const int rb = r0 + static_cast<int>(blockIdx.x) * Q;
    const int kvh = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nh = nkv * DFLASH_G;
    // The first row has the widest window; later rows mask its oldest keys.
    const int hi = c + rb + 1;
    const int lo = (hi > window) ? (hi - window) : 0;
    const int nctx = (c > lo) ? (c - lo) : 0;
    const int total = nctx + nb;
    const int slot0 = lo % cap;
    // In float4 units: 32 per head.
    const size_t head0 = (static_cast<size_t>(rb) * nh + kvh * DFLASH_G) * 32 + lane;
    const float4* q4 = reinterpret_cast<const float4*>(q) + head0;
    const float4* kb4 = reinterpret_cast<const float4*>(kb) + kvh * 32 + lane;
    const float4* vb4 = reinterpret_cast<const float4*>(vb) + kvh * 32 + lane;

    float4 qv[Q][DFLASH_G], acc[Q][DFLASH_G];
    float m_run[Q][DFLASH_G], l_run[Q][DFLASH_G];
#pragma unroll
    for (int r = 0; r < Q; ++r) {
#pragma unroll
        for (int g = 0; g < DFLASH_G; ++g) {
            qv[r][g] = __ldg(q4 + (r * nh + g) * 32);
            acc[r][g] = make_float4(0.f, 0.f, 0.f, 0.f);
            m_run[r][g] = -1e30f;
            l_run[r][g] = 0.f;
        }
    }
    for (int t = wid; t < total; t += 4) {
        float4 kv, vv;
        if (t < nctx) {
            int slot = slot0 + t;
            if (slot >= cap) slot -= cap;
            const size_t off = (static_cast<size_t>(slot) * nkv + kvh) * DFLASH_HD;
            float k4[4], v4[4];
            ink::load4<ink::kF16>(reinterpret_cast<const char*>(kc + off), lane, k4);
            ink::load4<ink::kF16>(reinterpret_cast<const char*>(vc + off), lane, v4);
            kv = make_float4(k4[0], k4[1], k4[2], k4[3]);
            vv = make_float4(v4[0], v4[1], v4[2], v4[3]);
        } else {
            const size_t off = static_cast<size_t>(t - nctx) * nkv * 32;
            kv = __ldg(kb4 + off);
            vv = __ldg(vb4 + off);
        }
#pragma unroll
        for (int r = 0; r < Q; ++r) {
            const bool masked = r > 0 && lo + t <= c + rb + r - window;
#pragma unroll
            for (int g = 0; g < DFLASH_G; ++g) {
                const float4 qx = qv[r][g];
                float dot = qx.x * kv.x + qx.y * kv.y + qx.z * kv.z + qx.w * kv.w;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
                // A masked key gets zero weight and leaves the maximum alone.
                dot = masked ? -INFINITY : dot * INV_SQRT128;
                const bool up = dot > m_run[r][g];
                const float e = expf(-fabsf(dot - m_run[r][g]));
                const float keep = up ? e : 1.f;
                const float add = up ? 1.f : e;
                m_run[r][g] = up ? dot : m_run[r][g];
                l_run[r][g] = l_run[r][g] * keep + add;
                float4& a = acc[r][g];
                a.x = a.x * keep + add * vv.x;
                a.y = a.y * keep + add * vv.y;
                a.z = a.z * keep + add * vv.z;
                a.w = a.w * keep + add * vv.w;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q; ++r) {
#pragma unroll
        for (int g = 0; g < DFLASH_G; ++g) {
            if (lane == 0) {
                s_m[wid][r][g] = m_run[r][g];
                s_l[wid][r][g] = l_run[r][g];
            }
            s_acc[wid][r][g][lane] = acc[r][g];
        }
    }
    __syncthreads();
    if (wid != 0) return;
    float4* o4 = reinterpret_cast<float4*>(out) + head0;
#pragma unroll
    for (int r = 0; r < Q; ++r) {
#pragma unroll
        for (int g = 0; g < DFLASH_G; ++g) {
            const float mx = fmaxf(fmaxf(s_m[0][r][g], s_m[1][r][g]),
                                   fmaxf(s_m[2][r][g], s_m[3][r][g]));
            float den = 0.f;
            float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float l = s_l[w][r][g];
                const float e = (l > 0.f) ? expf(s_m[w][r][g] - mx) : 0.f;
                const float4 a = s_acc[w][r][g][lane];
                den += e * l;
                s.x += e * a.x;
                s.y += e * a.y;
                s.z += e * a.z;
                s.w += e * a.w;
            }
            const float inv = 1.f / den;
            o4[(r * nh + g) * 32] = make_float4(s.x * inv, s.y * inv, s.z * inv, s.w * inv);
        }
    }
}

// Block-wide maximum (256 threads); ties go to the lowest id. Every thread
// returns the same winner.
__device__ __forceinline__ void dflash_block_max(float& bv, int& bi) {
    __shared__ float s_v[8];
    __shared__ int s_i[8];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((threadIdx.x & 31) == 0) {
        s_v[threadIdx.x >> 5] = bv;
        s_i[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    bv = s_v[0];
    bi = s_i[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) { bv = s_v[w]; bi = s_i[w]; }
    }
    __syncthreads();
}

// Clamp a logit above the -INFINITY that marks consumed entries. Maps NaN too.
__device__ __forceinline__ float dflash_topk_key(float v) {
    return (v > DFLASH_NEG) ? v : DFLASH_NEG;
}

// Stage 1: exact top-16 of each 1024-logit vocabulary slice, four consecutive
// logits per thread. A short last slice pads its list with -INFINITY.
__global__ void __launch_bounds__(256) dflash_topk16_part_k(
        const float* __restrict__ logits, int vocab, int row_stride,
        int* __restrict__ part_ids, float* __restrict__ part_vals) {
    const int bid = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int i0 = bid * DFLASH_TOPK_SPAN + tid * 4;
    float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
    if (i0 < vocab) {
        const float4 l = __ldg(reinterpret_cast<const float4*>(
            logits + static_cast<size_t>(r) * row_stride + i0));
        v0 = dflash_topk_key(l.x);
        if (i0 + 1 < vocab) v1 = dflash_topk_key(l.y);
        if (i0 + 2 < vocab) v2 = dflash_topk_key(l.z);
        if (i0 + 3 < vocab) v3 = dflash_topk_key(l.w);
    }
    const size_t po = static_cast<size_t>(r * DFLASH_TOPK_PARTS + bid) * DFLASH_TOPK;
    for (int k = 0; k < DFLASH_TOPK; ++k) {
        // Strict comparisons keep the lowest id on ties.
        float bv = v0;
        int bi = i0;
        if (v1 > bv) { bv = v1; bi = i0 + 1; }
        if (v2 > bv) { bv = v2; bi = i0 + 2; }
        if (v3 > bv) { bv = v3; bi = i0 + 3; }
        dflash_block_max(bv, bi);
        if (bi == i0) v0 = -INFINITY;
        if (bi == i0 + 1) v1 = -INFINITY;
        if (bi == i0 + 2) v2 = -INFINITY;
        if (bi == i0 + 3) v3 = -INFINITY;
        if (tid == 0) {
            part_vals[po + k] = bv;
            part_ids[po + k] = bi;
        }
    }
}

// Stage 2: merge the sorted partials, one per thread, into the exact
// descending top-16. The launcher's `vocab` bound guarantees 16 real entries,
// so padding never wins.
__global__ void __launch_bounds__(256) dflash_topk16_merge_k(
        const int* __restrict__ part_ids, const float* __restrict__ part_vals,
        int* __restrict__ out_ids, float* __restrict__ out_vals, int n_parts) {
    const int r = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const size_t po = static_cast<size_t>(r * DFLASH_TOPK_PARTS + tid) * DFLASH_TOPK;
    int head = 0;
    float v = (tid < n_parts) ? part_vals[po] : -INFINITY;
    int id = (tid < n_parts) ? part_ids[po] : 0x7fffffff;
    for (int k = 0; k < DFLASH_TOPK; ++k) {
        float bv = v;
        int bi = id;
        dflash_block_max(bv, bi);
        if (id == bi) {
            ++head;
            v = (head < DFLASH_TOPK) ? part_vals[po + head] : -INFINITY;
            id = (head < DFLASH_TOPK) ? part_ids[po + head] : 0x7fffffff;
        }
        if (tid == 0) {
            out_vals[r * DFLASH_TOPK + k] = bv;
            out_ids[r * DFLASH_TOPK + k] = bi;
        }
    }
}

}  // namespace

// Launch the instantiation for a runtime row count in 1..=8; the Rust wrappers
// reject anything else.
#define DFLASH_FOR_ROWS(rows, LAUNCH) \
    switch (rows) { \
        case 1: LAUNCH(1); break; \
        case 2: LAUNCH(2); break; \
        case 3: LAUNCH(3); break; \
        case 4: LAUNCH(4); break; \
        case 5: LAUNCH(5); break; \
        case 6: LAUNCH(6); break; \
        case 7: LAUNCH(7); break; \
        case 8: LAUNCH(8); break; \
        default: break; \
    }

extern "C" {

void inkwell_dflash_pack_taps(
        const float* feats, int feat_stride, int row_stride,
        float* out, int n_rows, int dim, void* stream) {
    const unsigned grid = static_cast<unsigned>((n_rows * 4 * dim + 255) / 256);
    dflash_pack_taps_k<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        feats, feat_stride, row_stride, out, n_rows, dim);
}

void inkwell_dflash_quant_x_g128(
        const float* x, int8_t* xq, float* xs, int rows, int k, void* stream) {
    const dim3 g(static_cast<unsigned>(k / DFLASH_GROUP), static_cast<unsigned>(rows), 1);
    dflash_quant_x_g128_k<<<g, 128, 0, static_cast<cudaStream_t>(stream)>>>(x, xq, xs, k);
}

void inkwell_dflash_conv_quant_g128(
        const float* x, const float* base, const float* cf, int8_t* xq, float* xs,
        int nb, int h, void* stream) {
    const dim3 g(static_cast<unsigned>(h / DFLASH_GROUP), static_cast<unsigned>(nb), 1);
    dflash_conv_quant_g128_k<<<g, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        x, base, cf, xq, xs, h);
}

// One to three matrices in host arrays of three; unused slots have `n = 0`.
void inkwell_dflash_q4_g128_gemm(
        const uint8_t* const* qdata, const uint16_t* const* scales,
        float* const* y, const int* n,
        const int8_t* xq, const float* xs, int rows, int k, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned grid = static_cast<unsigned>((n[0] + n[1] + n[2]) / 16);
#define DFLASH_LAUNCH(R) \
    dflash_q4_g128_gemm_k<R><<<grid, 256, 0, st>>>( \
        reinterpret_cast<const uint4*>(qdata[0]), scales[0], y[0], n[0], \
        reinterpret_cast<const uint4*>(qdata[1]), scales[1], y[1], n[1], \
        reinterpret_cast<const uint4*>(qdata[2]), scales[2], y[2], n[2], \
        reinterpret_cast<const int4*>(xq), xs, k)
    DFLASH_FOR_ROWS(rows, DFLASH_LAUNCH)
#undef DFLASH_LAUNCH
}

void inkwell_dflash_q4_g128_gate_up(
        const uint8_t* gate, const uint16_t* gate_scales,
        const uint8_t* up, const uint16_t* up_scales,
        const int8_t* xq, const float* xs, float* act,
        int rows, int k, int n, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned grid = static_cast<unsigned>(n / 8);
#define DFLASH_LAUNCH(R) \
    dflash_q4_g128_gate_up_k<R><<<grid, 256, 0, st>>>( \
        reinterpret_cast<const uint4*>(gate), gate_scales, \
        reinterpret_cast<const uint4*>(up), up_scales, \
        reinterpret_cast<const int4*>(xq), xs, act, k, n)
    DFLASH_FOR_ROWS(rows, DFLASH_LAUNCH)
#undef DFLASH_LAUNCH
}

void inkwell_dflash_f16_gemm(
        const uint16_t* w, const float* x, float* y,
        int rows, int k, int n, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned grid = static_cast<unsigned>(n / 16);
#define DFLASH_LAUNCH(R) dflash_f16_gemm_k<R><<<grid, 256, 0, st>>>(w, x, y, k, n)
    DFLASH_FOR_ROWS(rows, DFLASH_LAUNCH)
#undef DFLASH_LAUNCH
}

void inkwell_dflash_dyn_conv(
        const float* x, const float* base, const float* cf, float* out,
        int nb, int h, int is_finish, void* stream) {
    const unsigned grid = static_cast<unsigned>((nb * h + 255) / 256);
    dflash_dyn_conv_k<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, base, cf, out, nb, h, is_finish);
}

void inkwell_dflash_gqa_attn_f16(
        const float* q, const void* kc, const void* vc,
        const float* kb, const float* vb, float* out,
        int c, int cap, int nb, int nkv, int g, int hd, int window, void* stream) {
    if (g != DFLASH_G || hd != DFLASH_HD) return;  // rejected by the Rust wrapper
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const __half* kr = static_cast<const __half*>(kc);
    const __half* vr = static_cast<const __half*>(vc);
    const unsigned heads = static_cast<unsigned>(nkv);
    if (nb >= 2) {
        dflash_gqa_attn_f16_k<2><<<dim3(static_cast<unsigned>(nb / 2), heads), 128, 0, st>>>(
            q, kr, vr, kb, vb, out, 0, c, cap, nb, nkv, window);
    }
    if (nb & 1) {
        dflash_gqa_attn_f16_k<1><<<dim3(1, heads), 128, 0, st>>>(
            q, kr, vr, kb, vb, out, nb - 1, c, cap, nb, nkv, window);
    }
}

void inkwell_dflash_topk16_rows(
        const float* logits, int rows, int vocab, int row_stride,
        int* part_ids, float* part_vals, int* out_ids, float* out_vals, void* stream) {
    const int n_parts = (vocab + DFLASH_TOPK_SPAN - 1) / DFLASH_TOPK_SPAN;
    if (n_parts > DFLASH_TOPK_PARTS) return;  // rejected by the Rust wrapper
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    dflash_topk16_part_k<<<dim3(static_cast<unsigned>(n_parts), static_cast<unsigned>(rows)), 256, 0, st>>>(
        logits, vocab, row_stride, part_ids, part_vals);
    dflash_topk16_merge_k<<<dim3(1, static_cast<unsigned>(rows)), 256, 0, st>>>(
        part_ids, part_vals, out_ids, out_vals, n_parts);
}

#undef DFLASH_FOR_ROWS

}  // extern "C"
