// Fused multi-expert Inkling MoE decode kernels.
//
// The per-expert chain (had_in -> gemv_m1 -> had_out, per projection, per
// expert) costs ~72 launches per MoE visit; on the GTX 1060 the launch gaps
// and the small per-expert grids dominate the visit. These kernels run the
// same device math (exl3_common.cuh's ring-pipeline GEMV and the warp
// Hadamard butterflies, identical per-lane FFMA and z-slice order) with an
// added expert/projection grid dimension, so a handful of launches covers
// all 8 experts of a visit. Weights are addressed through per-expert base
// pointers staged H2D each visit: a pool slot for resident experts, the
// pinned host blob otherwise, so a miss reads zero-copy over PCIe inside
// the gemv instead of gating the visit on a staging copy.

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../exl3/exl3_ch2.cuh"
#include "../exl3/exl3_common.cuh"
#include "../exl3/exl3_sgemv.cuh"

namespace {

constexpr float INV_SQRT128 = 0.08838834764831845f;

// 128-point butterfly across the warp's 128 elements (4 per lane); same
// stage order as the exl3 had kernels (bit-identical per element).
__device__ __forceinline__ void had128_warp(float* __restrict__ v, int ebase) {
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

// xh[row] = H128 * (suh_row .* x_row) / sqrt(128), where suh_rows[row] points
// at the row's fp16 in-Hadamard scales and x_row = x + row*xrstride (xrstride
// 0 when every row shares one input vector, row*128-element slices otherwise).
// One warp per 128-block, grid.y = n_rows.
__global__ void moe_had_in_kernel(const float* __restrict__ x, long long xrstride,
                                  const uint64_t* __restrict__ suh_rows,
                                  float* __restrict__ xh, int k,
                                  const int* __restrict__ missf, int skipmode) {
    const int seg = blockIdx.x * (blockDim.x >> 5) + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = blockIdx.y;
    if (skipmode && ((missf[row & 7] != 0) == (skipmode == 1))) return;
    const int bse = seg * 128;
    if (bse >= k) return;
    const auto* suh = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(suh_rows[row]));
    const float* xr = x + static_cast<size_t>(row) * xrstride;
    const int e0 = bse + lane * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int ei = e0 + i;
        v[i] = (ei < k) ? xr[ei] * __half2float(__ushort_as_half(suh[ei])) : 0.f;
    }
    had128_warp(v, lane * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int ei = e0 + i;
        if (ei < k) xh[static_cast<size_t>(row) * k + ei] = v[i] * INV_SQRT128;
    }
}

// y_row = svh_rows[row] .* (H128 * (sum_z t[z][row])) / sqrt(128), with
// y_row = y + row*yrstride; t partials are [(nky*n_rows)][n] (z-major, row
// within z).
__global__ void moe_had_out_kernel(const float* __restrict__ t,
                                   const uint64_t* __restrict__ svh_rows,
                                   float* __restrict__ y, long long yrstride, int n, int nky,
                                   int n_rows) {
    const int seg = blockIdx.x * (blockDim.x >> 5) + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = blockIdx.y;
    const int bse = seg * 128;
    if (bse >= n) return;
    const int e0 = bse + lane * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int ei = e0 + i;
        float a = 0.f;
        if (ei < n) {
            const float* tz = t + static_cast<size_t>(row) * n + ei;
            for (int z = 0; z < nky; ++z) a += tz[static_cast<size_t>(z) * n_rows * n];
        }
        v[i] = a;
    }
    had128_warp(v, lane * 4);
    const auto* svh = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(svh_rows[row]));
    const uint2 sv = *reinterpret_cast<const uint2*>(svh + e0);
    const float hs[4] = {
        __half2float(__ushort_as_half(static_cast<uint16_t>(sv.x & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(sv.x >> 16))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(sv.y & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(sv.y >> 16))),
    };
    float* yr = y + static_cast<size_t>(row) * yrstride;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int ei = e0 + i;
        if (ei < n) {
            yr[ei] = __fmul_rn(__fmul_rn(v[i], INV_SQRT128), hs[i]);
        }
    }
}

// Fused gate/up had_out + SiTU + down had_in: replaces 4 separate launches
// (had_out_zs gate, had_out_zs up, situ_pair, had_in down) with one warp per
// 128-element segment, eliminating sc.gu and sc.hid global memory traffic.
__global__ void moe_epilogue_gu_had_in_kernel(const float* __restrict__ t,
                                              const uint64_t* __restrict__ svhg_rows,
                                              const uint64_t* __restrict__ svhu_rows,
                                              const uint64_t* __restrict__ suhd_rows,
                                              float* __restrict__ xh, int n, int nky,
                                              int zrows, float beta, float lin_beta,
                                              const int* __restrict__ missf, int skipmode) {
    const int seg = blockIdx.x * (blockDim.x >> 5) + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = blockIdx.y;
    if (skipmode && ((missf[row] != 0) == (skipmode == 1))) return;
    const int bse = seg * 128;
    if (bse >= n) return;
    const int e0 = bse + lane * 4;
    float g[4], u[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int ei = e0 + i;
        float ag = 0.f, au = 0.f;
        if (ei < n) {
            const float* tzg = t + static_cast<size_t>(row) * n + ei;
            const float* tzu = t + static_cast<size_t>(8 + row) * n + ei;
            for (int z = 0; z < nky; ++z) {
                const size_t zoff = static_cast<size_t>(z) * zrows * n;
                ag += tzg[zoff];
                au += tzu[zoff];
            }
        }
        g[i] = ag;
        u[i] = au;
    }
    had128_warp(g, lane * 4);
    had128_warp(u, lane * 4);
    const auto* svhg = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(svhg_rows[row]));
    const auto* svhu = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(svhu_rows[row]));
    const auto* suhd = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(suhd_rows[row]));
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
        const float up = __fmul_rn(__fmul_rn(u[i], INV_SQRT128), us[i]);
        const float a = (beta * tanhf(gate / beta)) / (1.f + expf(-gate));
        const float b = lin_beta * tanhf(up / lin_beta);
        h[i] = (e0 + i < n) ? (a * b) * ds[i] : 0.f;
    }
    had128_warp(h, lane * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int ei = e0 + i;
        if (ei < n) xh[static_cast<size_t>(row) * n + ei] = h[i] * INV_SQRT128;
    }
}

// Fused down had_out + 8-expert weighted sum: one 256-thread block (8 warps)
// per 128-element segment. Warp s computes expert s's had_out into shared
// memory, then threads 0..127 accumulate the exact slot-ordered weighted sum
// directly into moe_out (eliminates sc.dn global traffic and 1 launch/visit).
__global__ void __launch_bounds__(256) moe_had_out_wsum_kernel(
        const float* __restrict__ t, const uint64_t* __restrict__ svh_rows,
        const float* __restrict__ w8, float* __restrict__ out, int n, int nky) {
    __shared__ float s_dn[8][128];
    const int seg = blockIdx.x;
    const int s = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int e0 = seg * 128 + lane * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int ei = e0 + i;
        float a = 0.f;
        if (ei < n) {
            const float* tz = t + static_cast<size_t>(s) * n + ei;
            for (int z = 0; z < nky; ++z) a += tz[static_cast<size_t>(z) * 8 * n];
        }
        v[i] = a;
    }
    had128_warp(v, lane * 4);
    const auto* svh = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(svh_rows[s]));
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
        const int c = seg * 128 + static_cast<int>(threadIdx.x);
        if (c < n) {
            float acc = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) acc += w8[k] * s_dn[k][threadIdx.x];
            out[c] = acc;
        }
    }
}

// Multi-expert copy of `gemv_batch<1, PAIRED>`: identical math and FFMA
// order, plus an expert/projection row dimension (blockIdx.z). t partials
// are [(nky*n_rows)][n]. `trel_rows[row]` points at the row's trellis words;
// `rates` holds one (ka, halfk) byte pair per row (UD checkpoints mix rates
// across experts and projections).
template <bool PAIRED>
__global__ void __launch_bounds__(256) moe_gemv_kernel(const uint64_t* __restrict__ trel_rows,
                                                       const float* __restrict__ xh,
                                                       float* __restrict__ t, int tk, int tn,
                                                       const unsigned char* __restrict__ rates) {
    constexpr int TB = 8, WM = 48, DEPTH = 2;
    constexpr int XSTRIDE = TB * 16;
    using SL = exl3::Slots<TB, WM>;
    __shared__ exl3::Ring<TB, WM> ring;
    __shared__ float xs[2][1][XSTRIDE];
    __shared__ float red[8];
    const int tid = threadIdx.x;
    const int g = tid >> 6, c = (tid & 63) >> 2, m = tid & 3;
    const int tile = blockIdx.x * 4 + g;
    const bool live = tile < tn;
    const int tkc = (tk + gridDim.y - 1) / gridDim.y;
    const int tk_lo = blockIdx.y * tkc, tk_hi = min(tk_lo + tkc, tk);
    const int row = blockIdx.z;
    const int kk = rates[row * 2] * 2 + rates[row * 2 + 1];
    const int w = exl3::words_of(kk >> 1, kk & 1);
    const auto* trel = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(trel_rows[row]));
    const float* xrow = xh + static_cast<size_t>(row) * tk * 16;
    const exl3::WinGeo geo = exl3::win_geo(c, m, kk >> 1, kk & 1);
    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    SL sl;
    sl.init(tid, w);

    float sx[1];
    exl3::block_sum_rows<1>(xrow, static_cast<long long>(tk) * 16, tk_lo * 16, (tk_hi - tk_lo) * 4, red, sx);

    const auto stage_x = [&](int bi, int buf) {
        for (int idx = tid; idx < XSTRIDE; idx += 256) {
            const int r16 = idx >> 4;
            const int r = idx & 15;
            const int slot = 4 * ((r & 7) >> 1) + (r & 1) + ((r & 8) ? 2 : 0);
            const int g_row = tk_lo + bi * TB + r16;
            xs[buf][0][r16 * 16 + slot] =
                (g_row < tk_hi) ? xrow[g_row * 16 + r] : 0.f;
        }
    };

    float s[1];
    s[0] = 0.f;
    const int nb = (tk_hi - tk_lo + TB - 1) / TB;
    uint4 pf[DEPTH][SL::NS];
    const auto load = [&](int bi, uint4 (&dst)[SL::NS]) {
#pragma unroll
        for (int j = 0; j < SL::NS; ++j) {
            dst[j] = make_uint4(0u, 0u, 0u, 0u);
            if (sl.g[j] >= 0) {
                const int trow = tk_lo + bi * TB + sl.r[j];
                const int gtile = blockIdx.x * 4 + sl.g[j];
                if (gtile < tn && trow < tk_hi)
                    dst[j] = *reinterpret_cast<const uint4*>(
                        trel + (static_cast<size_t>(trow) * tn + gtile) * static_cast<size_t>(w) + sl.q[j] * 4);
            }
        }
    };
    if (nb > 0) stage_x(0, 0);
#pragma unroll
    for (int jj = 0; jj < DEPTH; ++jj)
        if (jj < nb) load(jj, pf[jj]);
    ring.store<SL::NS>(0, sl, pf[0]);
    __syncthreads();
    for (int b0 = 0; b0 < nb; b0 += DEPTH) {
#pragma unroll
        for (int jj = 0; jj < DEPTH; ++jj) {
            const int bi = b0 + jj;
            if (bi >= nb) break;
            if (bi + DEPTH < nb) load(bi + DEPTH, pf[jj]);
            if (live) {
                const int nrows = tk_hi - tk_lo - bi * TB;
                if (nrows >= TB) exl3::batch_full<1, TB, WM>(ring, bi & 1, g, geo, PAIRED, &xs[bi & 1][0][0], XSTRIDE, m, s);
                else exl3::batch_tail<1, TB, WM>(ring, bi & 1, g, geo, PAIRED, &xs[bi & 1][0][0], XSTRIDE, m, s, nrows);
            }
            if (bi + 1 < nb) {
                stage_x(bi + 1, (bi + 1) & 1);
                ring.store<SL::NS>((bi + 1) & 1, sl, pf[(jj + 1) % DEPTH]);
                __syncthreads();
            }
        }
    }
    exl3::finish<1>(s, sx, kinv, koff);
    if (live && m == 0) {
        t[(static_cast<size_t>(blockIdx.y) * gridDim.z + row) * static_cast<size_t>(tn * 16)
          + static_cast<size_t>(tile) * 16 + c] = s[0];
    }
}

// Specialized CH2 MoE stream-decode kernel (TN = 72 for gate/up, TN = 144
// for down, kk in 3..8): drops the dead sgemv::run branches and wrong-TN
// paths so launch_bounds(256, 4) keeps <= 64 regs/thread (4 blocks = 32
// warps/SM on GTX 1060). Supports skipmode (1 = hits only, 2 = misses only,
// 0 = all slots) for async side-stream dp_fill overlap.
template <int TN>
__global__ void __launch_bounds__(256, 4) moe_gemv_s_ch2_kernel(
    const uint64_t* __restrict__ trel_rows,
    const float* __restrict__ xh, float* __restrict__ t, int tk,
    const unsigned char* __restrict__ rates,
    const int* __restrict__ missf, int skipmode) {
    const int row = blockIdx.z;
    if (skipmode && ((missf[row & 7] != 0) == (skipmode == 1))) return;
    extern __shared__ __align__(16) float xs[];
    __shared__ float red[8];
    constexpr int n = TN * 16;
    const int tkc = (tk + gridDim.y - 1) / gridDim.y;
    const int tk_lo = blockIdx.y * tkc;
    const int tk_hi = min(tk_lo + tkc, tk);
    const int kk = rates[row * 2] * 2 + rates[row * 2 + 1];
    const int e_lo = tk_lo * 16, e_hi = tk_hi * 16;
    const auto* trel = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(trel_rows[row]));
    const float* xrow = xh + static_cast<size_t>(row) * tk * 16;
    float sx = 0.f;
    for (int ei = e_lo + static_cast<int>(threadIdx.x); ei < e_hi; ei += 256) {
        const float v = xrow[ei];
        sx += v;
        const int r = ei & 15;
        xs[((ei & ~15) - e_lo) + (((r & 7) >> 1) * 4) + (r & 1) + ((r & 8) ? 2 : 0)] = v;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sx += __shfl_xor_sync(0xffffffffu, sx, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sx;
    __syncthreads();
    sx = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sx += red[i];
    const int tn_i = blockIdx.x * 8 + static_cast<int>(threadIdx.x >> 5);
    const bool live = tn_i < TN;
    float a0 = 0.f, a1 = 0.f;
    if (tk_hi > tk_lo && live) {
        const float* xs_abs = xs - e_lo;
        switch (kk) {
            case 3: exl3ch2::ch2_run_impl<1, 1, TN>(trel, TN, tn_i, tk_lo, tk_hi, xs_abs, a0, a1); break;
            case 4: exl3ch2::ch2_run_impl<2, 0, TN>(trel, TN, tn_i, tk_lo, tk_hi, xs_abs, a0, a1); break;
            case 5: exl3ch2::ch2_run_impl<2, 1, TN>(trel, TN, tn_i, tk_lo, tk_hi, xs_abs, a0, a1); break;
            case 6: exl3ch2::ch2_run_impl<3, 0, TN>(trel, TN, tn_i, tk_lo, tk_hi, xs_abs, a0, a1); break;
            case 7: exl3ch2::ch2_run_impl<3, 1, TN>(trel, TN, tn_i, tk_lo, tk_hi, xs_abs, a0, a1); break;
            default: exl3ch2::ch2_run_impl<4, 0, TN>(trel, TN, tn_i, tk_lo, tk_hi, xs_abs, a0, a1); break;
        }
    }
    a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
    a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (live && (lane & 3) == 0) {
        float kinv, koff;
        exl3::affine_consts(kinv, koff);
        float* dst = &t[(static_cast<size_t>(blockIdx.y) * gridDim.z + row) * n
                        + static_cast<size_t>(tn_i) * 16 + static_cast<size_t>(lane >> 2)];
        dst[0] = fmaf(kinv, a0, koff * sx);
        dst[8] = fmaf(kinv, a1, koff * sx);
    }
}

// Generic fallback stream-decode MoE kernel for non-72/144 shapes.
__global__ void __launch_bounds__(256) moe_gemv_s_kernel(
    const uint64_t* __restrict__ trel_rows,
    const float* __restrict__ xh, float* __restrict__ t, int tk, int tn,
    const unsigned char* __restrict__ rates,
    const int* __restrict__ missf, int skipmode) {
    const int row = blockIdx.z;
    if (skipmode && ((missf[row & 7] != 0) == (skipmode == 1))) return;
    extern __shared__ __align__(16) float xs[];
    __shared__ float red[8];
    const int n = tn * 16;
    const int tkc = (tk + gridDim.y - 1) / gridDim.y;
    const int tk_lo = blockIdx.y * tkc;
    const int tk_hi = min(tk_lo + tkc, tk);
    const int kk = rates[row * 2] * 2 + rates[row * 2 + 1];
    const int e_lo = tk_lo * 16, e_hi = tk_hi * 16;
    const int span = e_hi - e_lo;
    // CH2 core for the 3-bit-class rates (the model's experts are kk 3..8);
    // the permutation below is the layout ch2_run_impl's float4 loads expect.
    const bool ch2 = kk >= 3 && kk <= 8 && (tn == 72 || tn == 144);
    const auto* trel = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(trel_rows[row]));
    const float* xrow = xh + static_cast<size_t>(row) * tk * 16;
    float sx = 0.f;
    for (int ei = e_lo + static_cast<int>(threadIdx.x); ei < e_hi; ei += 256) {
        const float v = xrow[ei];
        sx += v;
        if (ch2) {
            const int r = ei & 15;
            xs[((ei & ~15) - e_lo) + (((r & 7) >> 1) * 4) + (r & 1) + ((r & 8) ? 2 : 0)] = v;
        } else {
            xs[ei - e_lo] = v;
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sx += __shfl_xor_sync(0xffffffffu, sx, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sx;
    __syncthreads();
    sx = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sx += red[i];
    const int tn_i = blockIdx.x * 8 + static_cast<int>(threadIdx.x >> 5);
    const bool live = tn_i < tn;
    float a0[1] = {0.f}, a1[1] = {0.f};
    if (tk_hi > tk_lo && live) {
        if (ch2) {
            // The ch2 core indexes xs with absolute tile-row offsets (kb =
            // a*16+..), but this kernel's dynamic smem is staged relative to
            // this block's k-range; shift the base back so reads land in
            // [xs, xs+span).
            const float* xs_abs = xs - e_lo;
            switch (kk) {
                case 3: exl3ch2::ch2_run<1, 1>(trel, tn, tn_i, tk_lo, tk_hi, xs_abs, a0[0], a1[0]); break;
                case 4: exl3ch2::ch2_run<2, 0>(trel, tn, tn_i, tk_lo, tk_hi, xs_abs, a0[0], a1[0]); break;
                case 5: exl3ch2::ch2_run<2, 1>(trel, tn, tn_i, tk_lo, tk_hi, xs_abs, a0[0], a1[0]); break;
                case 6: exl3ch2::ch2_run<3, 0>(trel, tn, tn_i, tk_lo, tk_hi, xs_abs, a0[0], a1[0]); break;
                case 7: exl3ch2::ch2_run<3, 1>(trel, tn, tn_i, tk_lo, tk_hi, xs_abs, a0[0], a1[0]); break;
                default: exl3ch2::ch2_run<4, 0>(trel, tn, tn_i, tk_lo, tk_hi, xs_abs, a0[0], a1[0]); break;
            }
        } else {
            switch (kk) {
                case 3: exl3::sgemv::run<1, 1, 1>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
                case 4: exl3::sgemv::run<2, 0, 1>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
                case 5: exl3::sgemv::run<2, 1, 1>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
                case 6: exl3::sgemv::run<3, 0, 1>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
                case 7: exl3::sgemv::run<3, 1, 1>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
                case 8: exl3::sgemv::run<4, 0, 1>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
                case 10: exl3::sgemv::run<5, 0, 1>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
                case 11: exl3::sgemv::run<5, 1, 1>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
                default: exl3::sgemv::run<6, 0, 1>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
            }
        }
    }
    a0[0] += __shfl_xor_sync(0xffffffffu, a0[0], 1);
    a1[0] += __shfl_xor_sync(0xffffffffu, a1[0], 1);
    a0[0] += __shfl_xor_sync(0xffffffffu, a0[0], 2);
    a1[0] += __shfl_xor_sync(0xffffffffu, a1[0], 2);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (live && (lane & 3) == 0) {
        float kinv, koff;
        exl3::affine_consts(kinv, koff);
        float* dst = &t[(static_cast<size_t>(blockIdx.y) * gridDim.z + row) * n
                        + static_cast<size_t>(tn_i) * 16 + static_cast<size_t>(lane >> 2)];
        dst[0] = fmaf(kinv, a0[0], koff * sx);
        dst[8] = fmaf(kinv, a1[0], koff * sx);
    }
}

}  // namespace

// Resident-dispatch gather: build the fused kernels' per-row base pointer
// and rate tables on device from the router's top-8 ids, so no id ever
// reaches the host. `rtab`/`ttab` are the per-layer tables (8 experts x
// 9 offsets / 8 rate bytes); `rows` is the 72-entry u64 table the gemv
// launch ABI expects, `rates` the 48-byte side table.
//
// Row layout (gate/up de-interleaved so the patched-cubin gemv can read the
// had_in outputs as two slot-major planes): rows 0..7 gate trel, 8..15 up
// trel, 16..23 gate suh, 24..31 up suh, 32..39 gate svh, 40..47 up svh,
// 48..55 down trel, 56..63 down suh, 64..71 down svh. Rates: rows 0..15 as
// (ka, hk) pairs in row order, 32..47 the down pairs.
//
// `mdescs` (when non-null) receives master's per-expert descriptor tables
// ([128][4] u64 each: trel, suh, svh, ka|hk<<8) for the patched-cubin gemv,
// gate | up | down; only the 8 selected experts' entries are written.
__global__ void ink_moe_gather(const int* __restrict__ ids,
                               const unsigned long long* __restrict__ rtab,
                               unsigned long long* rows,
                               const unsigned char* __restrict__ ttab,
                               unsigned char* rates,
                               unsigned long long* mdescs) {
    const int i = static_cast<int>(threadIdx.x);
    if (i >= 8) return;
    const int e = ids[i];
    const unsigned long long* t = rtab + static_cast<size_t>(e) * 9;
    rows[i] = t[0];
    rows[8 + i] = t[3];
    rows[16 + i] = t[1];
    rows[24 + i] = t[4];
    rows[32 + i] = t[2];
    rows[40 + i] = t[5];
    rows[48 + i] = t[6];
    rows[56 + i] = t[7];
    rows[64 + i] = t[8];
    const unsigned char* r = ttab + static_cast<size_t>(e) * 8;
    rates[2 * i] = r[0];
    rates[2 * i + 1] = r[1];
    rates[2 * (8 + i)] = r[2];
    rates[2 * (8 + i) + 1] = r[3];
    rates[32 + 2 * i] = r[4];
    rates[32 + 2 * i + 1] = r[5];
    if (mdescs == nullptr) return;
    unsigned long long* mg = mdescs;
    unsigned long long* mu = mdescs + 128 * 4;
    unsigned long long* md = mdescs + 2 * 128 * 4;
    mg[static_cast<size_t>(e) * 4 + 0] = t[0];
    mg[static_cast<size_t>(e) * 4 + 1] = t[1];
    mg[static_cast<size_t>(e) * 4 + 2] = t[2];
    mg[static_cast<size_t>(e) * 4 + 3] = static_cast<unsigned long long>(r[0]) | (static_cast<unsigned long long>(r[1]) << 8);
    mu[static_cast<size_t>(e) * 4 + 0] = t[3];
    mu[static_cast<size_t>(e) * 4 + 1] = t[4];
    mu[static_cast<size_t>(e) * 4 + 2] = t[5];
    mu[static_cast<size_t>(e) * 4 + 3] = static_cast<unsigned long long>(r[2]) | (static_cast<unsigned long long>(r[3]) << 8);
    md[static_cast<size_t>(e) * 4 + 0] = t[6];
    md[static_cast<size_t>(e) * 4 + 1] = t[7];
    md[static_cast<size_t>(e) * 4 + 2] = t[8];
    md[static_cast<size_t>(e) * 4 + 3] = static_cast<unsigned long long>(r[4]) | (static_cast<unsigned long long>(r[5]) << 8);
}

extern "C" void inkwell_moe_gather(const void* ids, const void* rtab, void* rows,
                                   const void* ttab, void* rates, void* stream) {
    ink_moe_gather<<<1, 8, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const int*>(ids), static_cast<const unsigned long long*>(rtab),
        static_cast<unsigned long long*>(rows), static_cast<const unsigned char*>(ttab),
        static_cast<unsigned char*>(rates), nullptr);
}

extern "C" void inkwell_moe_gather2(const void* ids, const void* rtab, void* rows,
                                    const void* ttab, void* rates, void* mdescs,
                                    void* stream) {
    ink_moe_gather<<<1, 8, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const int*>(ids), static_cast<const unsigned long long*>(rtab),
        static_cast<unsigned long long*>(rows), static_cast<const unsigned char*>(ttab),
        static_cast<unsigned char*>(rates), static_cast<unsigned long long*>(mdescs));
}

extern "C" void inkwell_inkling_moe_had_in(const void* x, long long xrstride,
                                           const void* suh_rows, void* xh, int k, int n_rows,
                                           void* stream) {
    const dim3 grid(static_cast<unsigned>((k + 511) / 512), static_cast<unsigned>(n_rows));
    moe_had_in_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(x), xrstride, static_cast<const uint64_t*>(suh_rows),
        static_cast<float*>(xh), k, nullptr, 0);
}

extern "C" void inkwell_inkling_moe_had_in_skip(const void* x, long long xrstride,
                                                const void* suh_rows, void* xh, int k,
                                                int n_rows, const void* missf, int skipmode,
                                                void* stream) {
    const dim3 grid(static_cast<unsigned>((k + 511) / 512), static_cast<unsigned>(n_rows));
    moe_had_in_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(x), xrstride, static_cast<const uint64_t*>(suh_rows),
        static_cast<float*>(xh), k, static_cast<const int*>(missf), skipmode);
}

extern "C" void inkwell_inkling_moe_had_out(const void* t, const void* svh_rows,
                                            void* y, long long yrstride, int n, int nky,
                                            int n_rows, void* stream) {
    const dim3 grid(static_cast<unsigned>((n + 511) / 512), static_cast<unsigned>(n_rows));
    moe_had_out_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(t), static_cast<const uint64_t*>(svh_rows),
        static_cast<float*>(y), yrstride, n, nky, n_rows);
}

// Had-out with the z-plane stride decoupled from the launched row count: the
// de-interleaved gate/up split reads 8 rows each out of the 16-row plane
// layout the gemv wrote.
extern "C" void inkwell_inkling_moe_had_out_zs(const void* t, const void* svh_rows,
                                               void* y, long long yrstride, int n,
                                               int nky, int zrows, int n_rows,
                                               void* stream) {
    const dim3 grid(static_cast<unsigned>((n + 511) / 512), static_cast<unsigned>(n_rows));
    moe_had_out_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(t), static_cast<const uint64_t*>(svh_rows),
        static_cast<float*>(y), yrstride, n, nky, zrows);
}

extern "C" void inkwell_inkling_moe_epilogue_gu_had_in(
        const void* t, const void* svhg_rows, const void* svhu_rows,
        const void* suhd_rows, void* xh, int n, int nky, int zrows, int n_rows,
        float beta, float lin_beta, void* stream) {
    const dim3 grid(static_cast<unsigned>((n + 511) / 512), static_cast<unsigned>(n_rows));
    moe_epilogue_gu_had_in_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(t), static_cast<const uint64_t*>(svhg_rows),
        static_cast<const uint64_t*>(svhu_rows), static_cast<const uint64_t*>(suhd_rows),
        static_cast<float*>(xh), n, nky, zrows, beta, lin_beta, nullptr, 0);
}

extern "C" void inkwell_inkling_moe_epilogue_gu_had_in_skip(
        const void* t, const void* svhg_rows, const void* svhu_rows,
        const void* suhd_rows, void* xh, int n, int nky, int zrows, int n_rows,
        float beta, float lin_beta, const void* missf, int skipmode, void* stream) {
    const dim3 grid(static_cast<unsigned>((n + 511) / 512), static_cast<unsigned>(n_rows));
    moe_epilogue_gu_had_in_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(t), static_cast<const uint64_t*>(svhg_rows),
        static_cast<const uint64_t*>(svhu_rows), static_cast<const uint64_t*>(suhd_rows),
        static_cast<float*>(xh), n, nky, zrows, beta, lin_beta,
        static_cast<const int*>(missf), skipmode);
}

extern "C" void inkwell_inkling_moe_had_out_wsum(
        const void* t, const void* svh_rows, const void* w8, void* out,
        int n, int nky, void* stream) {
    moe_had_out_wsum_kernel<<<static_cast<unsigned>((n + 127) / 128), 256, 0,
                              static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(t), static_cast<const uint64_t*>(svh_rows),
        static_cast<const float*>(w8), static_cast<float*>(out), n, nky);
}

// Patched-cubin stages (master 2127b21's CH2 nopless inkwell_exl3_gemv_moe_s,
// built by build.rs). Each returns 1 when the stage ran through the module;
// the caller then skips the runtime-linked gemv and its had_out (the cubin
// writes its outputs directly, nky=1). Returns 0 to fall back.

extern "C" int inkwell_moe_ch2_launch(const unsigned long long*, const unsigned long long*,
                                      const int*, const float*, const float*, int, float*,
                                      int, int, int, int, int, int, int, unsigned int,
                                      unsigned int, unsigned int, void*);

extern "C" int inkwell_inkling_moe_gemv_ch2_gu(const void* mdescs, const void* ids,
                                               const void* xh, void* t, void* stream) {
    const unsigned long long* mg = static_cast<const unsigned long long*>(mdescs);
    // gate: xh[slot*2304]; up: xh2 base xh+8 rows, stride 2304. Raw gemv
    // results land in the t-plane layout the had-out fold consumes: the
    // gu-stage planes are n=NG=1152 wide, gate slot s -> t[s*1152], up
    // slot s -> t[(8+s)*1152] (zsel offset 8*1152 = 9216).
    return inkwell_moe_ch2_launch(
        mg, mg + 128 * 4, static_cast<const int*>(ids),
        static_cast<const float*>(xh), static_cast<const float*>(xh) + 8 * 2304, 2304,
        static_cast<float*>(t), 1152, 9216, 144, 72, 2304, 1152, 1, 9, 8, 2, stream);
}

extern "C" int inkwell_inkling_moe_gemv_ch2_dn(const void* mdescs, const void* ids,
                                               const void* hid, void* t, void* stream) {
    const unsigned long long* md = static_cast<const unsigned long long*>(mdescs) + 2 * 128 * 4;
    // down raw results -> t[slot*2304] planes (rows 0..7), then had_out.
    return inkwell_moe_ch2_launch(
        md, nullptr, static_cast<const int*>(ids),
        static_cast<const float*>(hid), nullptr, 0,
        static_cast<float*>(t), 2304, 0, 72, 144, 1152, 2304, 1, 18, 8, 1, stream);
}

extern "C" void inkwell_inkling_moe_gemv_s_skip(const void* trel_rows, const void* xh, void* t,
                                                int tk, int tn, const void* rates, int nky,
                                                int n_rows, const void* missf, int skipmode,
                                                void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int tkc = (tk + nky - 1) / nky;
    const dim3 grid(static_cast<unsigned>(tn + 7) / 8, static_cast<unsigned>(nky),
                    static_cast<unsigned>(n_rows));
    const size_t smem = static_cast<size_t>(tkc) * 64;
    if (tn == 72) {
        moe_gemv_s_ch2_kernel<72><<<grid, 256, smem, st>>>(
            static_cast<const uint64_t*>(trel_rows), static_cast<const float*>(xh),
            static_cast<float*>(t), tk, static_cast<const unsigned char*>(rates),
            static_cast<const int*>(missf), skipmode);
    } else if (tn == 144) {
        moe_gemv_s_ch2_kernel<144><<<grid, 256, smem, st>>>(
            static_cast<const uint64_t*>(trel_rows), static_cast<const float*>(xh),
            static_cast<float*>(t), tk, static_cast<const unsigned char*>(rates),
            static_cast<const int*>(missf), skipmode);
    } else {
        moe_gemv_s_kernel<<<grid, 256, smem, st>>>(
            static_cast<const uint64_t*>(trel_rows), static_cast<const float*>(xh),
            static_cast<float*>(t), tk, tn, static_cast<const unsigned char*>(rates),
            static_cast<const int*>(missf), skipmode);
    }
}

extern "C" void inkwell_inkling_moe_gemv_s(const void* trel_rows, const void* xh, void* t,
                                           int tk, int tn, const void* rates, int nky,
                                           int n_rows, void* stream) {
    inkwell_inkling_moe_gemv_s_skip(trel_rows, xh, t, tk, tn, rates, nky, n_rows,
                                    nullptr, 0, stream);
}

extern "C" void inkwell_inkling_moe_gemv(const void* trel_rows, const void* xh, void* t,
                                         int tk, int tn, const void* rates, int nky,
                                         int n_rows, int np, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(tn + 3) / 4, static_cast<unsigned>(nky),
                    static_cast<unsigned>(n_rows));
    if (np == 2) {
        moe_gemv_kernel<true><<<grid, 256, 0, st>>>(static_cast<const uint64_t*>(trel_rows),
            static_cast<const float*>(xh), static_cast<float*>(t), tk, tn,
            static_cast<const unsigned char*>(rates));
    } else {
        moe_gemv_kernel<false><<<grid, 256, 0, st>>>(static_cast<const uint64_t*>(trel_rows),
            static_cast<const float*>(xh), static_cast<float*>(t), tk, tn,
            static_cast<const unsigned char*>(rates));
    }
}

// ---- device pager: resident slot resolve + async fill (INKWELL_DEV_PAGER) ----
//
// The resolve runs on the compute stream inside the visit graph: hits (a
// slot already holds the expert, filled by an earlier visit) are claimed for
// the repoint; every miss gets a free or least-recently-used slot whose tag
// flips to PENDING. The visit itself keeps the miss's zero-copy host blob
// pointers, and the host pump (route readback) later fills pending slots on
// the side stream, flipping the tag to valid only after the copy — so no
// visit ever reads a half-filled slot, no table write ever crosses streams,
// and the fills overlap compute instead of gating it.

#define DP_NS_MAX 2048

// Byte offset of a layer-local slot inside a 2-tier region: slots [0..n_small)
// have stride `small_stride`, slots [n_small..nslots) have `large_stride`.
__device__ __forceinline__ unsigned long long dp_slot_off(
        int local_slot, int n_small,
        unsigned long long small_stride, unsigned long long large_stride) {
    if (local_slot < n_small) {
        return static_cast<unsigned long long>(local_slot) * small_stride;
    }
    return static_cast<unsigned long long>(n_small) * small_stride
         + static_cast<unsigned long long>(local_slot - n_small) * large_stride;
}
// tag encodings: -1 free, >= 0 valid (layer*128+expert key), <= -2 pending
// (the fill is queued; -tag - 2 is the key)
__global__ void __launch_bounds__(32) ink_exl3_dp_resolve(
        const int* __restrict__ ids, int* __restrict__ tag, int* __restrict__ cnt,
        int* map, int* miss, int nslots, int slot_base, int key_base,
        int ring, int* __restrict__ pctl, unsigned long long* __restrict__ hm) {
    const int lane = threadIdx.x & 31;
    __shared__ int s_tag[DP_NS_MAX];
    __shared__ unsigned s_claim[DP_NS_MAX / 32];
    __shared__ int s_map[8];
    __shared__ int s_miss[8];
    for (int j = lane; j < nslots; j += 32) s_tag[j] = tag[j];
    for (int j = lane; j < (nslots + 31) / 32; j += 32) s_claim[j] = 0u;
    __syncthreads();
    int nhits = 0;
    // pass 1: hits (slot already holds the expert); count uses for LFU
    for (int s = 0; s < 8; ++s) {
        const int e = ids[s] + key_base;
        int v = -1;
        for (int c = 0; c < nslots && v < 0; c += 32) {
            const int j = c + lane;
            const unsigned m = __ballot_sync(0xffffffffu, j < nslots && s_tag[j] == e);
            if (m) v = c + __ffs(m) - 1;
        }
        if (lane == 0) cnt[e] += 1;
        if (v >= 0) {
            if (lane == 0) {
                s_map[s] = slot_base + v;
                s_miss[s] = 0;
                nhits += 1;
                s_claim[v >> 5] |= 1u << (v & 31);
            }
            __syncwarp();
        } else if (lane == 0) {
            s_map[s] = -1;
            s_miss[s] = 1;
        }
    }
    __syncthreads();
    // pass 2: assign a pending slot to every miss: first free slot, else
    // evict the globally least-used unclaimed resident
    for (int s = 0; s < 8; ++s) {
        if (!s_miss[s]) continue;
        const int e = ids[s] + key_base;
        // a fill for this expert may already be in flight (the side stream
        // is backlogged, so its flip lags); re-assigning would queue a
        // duplicate 2 MB fill every visit — read zero-copy instead, the
        // flip publishes the slot for later visits
        int pv = -1;
        for (int c = 0; c < nslots && pv < 0; c += 32) {
            const int j = c + lane;
            const unsigned m = __ballot_sync(0xffffffffu, j < nslots && s_tag[j] == -e - 2);
            if (m) pv = c + __ffs(m) - 1;
        }
        if (pv >= 0) {
            if (lane == 0) s_map[s] = -1;
            continue;
        }
        int v = -1;
        for (int c = 0; c < nslots && v < 0; c += 32) {
            const int j = c + lane;
            const bool freej = j < nslots && s_tag[j] == -1
                && !(s_claim[j >> 5] & (1u << (j & 31)));
            const unsigned m = __ballot_sync(0xffffffffu, freej);
            if (m) v = c + __ffs(m) - 1;
        }
        if (v < 0) {
            int best = -1;
            int bestc = 0x7fffffff;
            for (int c = 0; c < nslots; c += 32) {
                const int j = c + lane;
                int jc = 0x7fffffff;
                int jj = -1;
                if (j < nslots && !(s_claim[j >> 5] & (1u << (j & 31)))) {
                    const int t2 = s_tag[j];
                    if (t2 >= 0) { jj = j; jc = cnt[t2]; }
                }
                // total order (count, then slot): a plain count comparison
                // leaves equal-count lanes with different winners, and the
                // divergent s_tag writes would key two slots to one expert
                for (int off = 16; off > 0; off >>= 1) {
                    const int oc = __shfl_xor_sync(0xffffffffu, jc, off);
                    const int oj = __shfl_xor_sync(0xffffffffu, jj, off);
                    if (oc < jc || (oc == jc && oj < jj)) { jc = oc; jj = oj; }
                }
                if (jj >= 0 && jc < bestc) { bestc = jc; best = jj; }
            }
            if (best >= 0) {
                if (lane == 0) s_tag[best] = -1;
                v = best;
                __syncwarp();
            }
        }
        if (v < 0) {
            // pool exhausted: read the blob zero-copy (pointer stays as-is)
            if (lane == 0) s_map[s] = -1;
            continue;
        }
        // pending: the in-stream fill kernel flips this to `e` once its
        // copy parts complete
        if (lane == 0) {
            s_tag[v] = -e - 2;
            pctl[slot_base + v] = 0;
            s_map[s] = slot_base + v;
            s_miss[s] = 1;
            s_claim[v >> 5] |= 1u << (v & 31);
        }
        __syncwarp();
    }
    __syncthreads();
    for (int j = lane; j < nslots; j += 32) tag[j] = s_tag[j];
    if (lane == 0) {
        atomicAdd(hm + 0, static_cast<unsigned long long>(nhits));
        atomicAdd(hm + 1, 8u - static_cast<unsigned int>(nhits));
    }
    if (lane < 8) {
        // per-visit ring slot: map at [ring*16, +8), miss at [+8, +16) — one
        // contiguous 64 B block the visit's D2H readback copies for the pump
        map += ring * 16;
        miss = map + 8;
        map[lane] = s_map[lane];
        miss[lane] = s_miss[lane];
    }
}

// One block per routed expert. Repoints the per-visit row/desc tables of
// every slotted expert (hit: the slot already holds the expert's weights;
// miss: the slot is pending and the fill kernel stages it later on this
// same stream, before the gemv reads it) at the slot. Only a pool-
// exhausted miss (mslot < 0) keeps the blob pointers (zero-copy read).
// All writes land on the compute stream the tables are read on.
__global__ void __launch_bounds__(8) ink_exl3_dp_stage(
        const unsigned long long* __restrict__ rtab,
        const int* __restrict__ ids, const int* __restrict__ mm,
        unsigned long long* rows, unsigned long long* mdescs,
        unsigned char* __restrict__ cache, unsigned long long region_off,
        unsigned long long slot_stride, int slot_base, int ring) {
    const int s = blockIdx.x;
    const int tid = static_cast<int>(threadIdx.x);
    const int e = ids[s];
    const int mslot = mm[ring * 16 + s];
    if (mslot < 0) return;  // pool exhausted: keep the zero-copy blob pointers
    const unsigned long long* t = rtab + static_cast<size_t>(e) * 9;
    const unsigned long long d0 = reinterpret_cast<unsigned long long>(
        cache + region_off
        + static_cast<unsigned long long>(mslot - slot_base) * slot_stride);
    // per-projection blob offsets from the descriptor gaps (the gate trel
    // pointer is the blob base); the slot mirrors the blob layout
    const unsigned long long d[3] = {
        d0 + (t[0] - t[0]), d0 + (t[3] - t[0]), d0 + (t[6] - t[0]),
    };
    if (tid < 3) {
        // gate: rows[s]=trel, 16+s=suh, 32+s=svh; up: 8/24/40; down: 48/56/64
        const int rbase = tid == 0 ? s : (tid == 1 ? 8 + s : 48 + s);
        const int suh_off = tid == 2 ? 8 : 16;
        const int svh_off = tid == 2 ? 16 : 32;
        rows[rbase] = d[tid];
        rows[rbase + suh_off] = d[tid] + (t[3 * tid + 1] - t[3 * tid]);
        rows[rbase + svh_off] = d[tid] + (t[3 * tid + 2] - t[3 * tid]);
        unsigned long long* md = mdescs + static_cast<size_t>(tid) * 128 * 4
            + static_cast<size_t>(e) * 4;
        md[0] = d[tid];
        md[1] = d[tid] + (t[3 * tid + 1] - t[3 * tid]);
        md[2] = d[tid] + (t[3 * tid + 2] - t[3 * tid]);
        // md[3] (rate meta) stays as gather wrote it
    }
}

// In-stream miss fill: one block per (routed expert, part). Copies the
// missed expert's contiguous pinned host blob into its pending pool slot
// with coalesced 4 B loads (near-peak H2D bandwidth, unlike the scattered
// zero-copy trellis reads a gemv would pull), then the last part to finish
// publishes the slot by flipping its tag to the expert key. Everything
// runs on the compute stream inside the visit graph: the visit's own gemv
// is stream-ordered behind every fill, and future visits' resolves only
// see the tag after the whole kernel retires — no cross-stream events, no
// host pump, no way to read a half-filled slot.
__global__ void __launch_bounds__(256) ink_exl3_dp_fill(
        const unsigned long long* __restrict__ rtab,
        const int* __restrict__ ids, const int* __restrict__ mm,
        int* __restrict__ tag, int* __restrict__ pctl,
        unsigned char* __restrict__ cache, unsigned long long region_off,
        unsigned long long small_stride, unsigned long long slot_stride,
        int n_small,
        const unsigned long long* __restrict__ bytes_tab,
        unsigned long long* __restrict__ fill_bytes,
        int key_base, int slot_base, int parts, int ring) {
    const int s = blockIdx.x;
    const int part = blockIdx.y;
    const int mslot = mm[ring * 16 + s];
    if (mslot < 0 || mm[ring * 16 + 8 + s] != 1) return;
    const int e = ids[s];
    const unsigned long long src =
        rtab[static_cast<size_t>(e) * 9];  // blob base (gate trel) on host
    const size_t n = static_cast<size_t>(bytes_tab[key_base + e]);
    unsigned char* dst = cache + region_off
        + dp_slot_off(mslot - slot_base, n_small, small_stride, slot_stride);
    // 4-byte-aligned contiguous chunk for this part. Measured on this card
    // (GP106): 4 B kernel reads of pinned host memory saturate the PCIe link
    // (~12.5 GB/s) while 16 B uint4 reads halve it (~6 GB/s, four times
    // fewer but four times larger read completions), so keep the narrow
    // loads. Blob bases are pinned 256 B aligned and dst is region base +
    // a 256-multiple stride; a blob's byte count is only 4 B aligned, hence
    // the scalar tail on the last part.
    size_t chunk = (n + static_cast<size_t>(parts) * 4 - 1) / (static_cast<size_t>(parts) * 4) * 4;
    const size_t b0 = static_cast<size_t>(part) * chunk;
    if (b0 < n) {
        const size_t b1 = b0 + chunk > n ? n : b0 + chunk;
        const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src + b0);
        uint32_t* d4 = reinterpret_cast<uint32_t*>(dst + b0);
        const size_t wcnt = (b1 - b0) >> 2;
        for (size_t w = threadIdx.x; w < wcnt; w += blockDim.x) d4[w] = s4[w];
    }
    // publish: the last part to arrive flips the tag; the threadfence makes
    // this part's copies visible before the counter bump, so the winner
    // (and any later kernel) sees every part's bytes
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const int done = atomicAdd(&pctl[mslot], 1) + 1;
        if (done == parts) {
            tag[mslot] = key_base + e;
            atomicAdd(fill_bytes, static_cast<unsigned long long>(n));
        }
    }
}

extern "C" void inkwell_exl3_dp_resolve(const void* ids, void* tag, void* cnt,
                                        void* map, void* miss, int nslots,
                                        int slot_base, int key_base, int ring,
                                        void* pctl, void* hm, void* stream) {
    ink_exl3_dp_resolve<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const int*>(ids), static_cast<int*>(tag), static_cast<int*>(cnt),
        static_cast<int*>(map), static_cast<int*>(miss), nslots, slot_base, key_base, ring,
        static_cast<int*>(pctl), static_cast<unsigned long long*>(hm));
}

extern "C" void inkwell_exl3_dp_stage(const void* rtab,
                                      const void* ids, const void* mm,
                                      void* rows, void* mdescs, void* cache,
                                      unsigned long long region_off,
                                      unsigned long long slot_stride,
                                      int slot_base, int ring, void* stream) {
    ink_exl3_dp_stage<<<8, 8, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const unsigned long long*>(rtab), static_cast<const int*>(ids),
        static_cast<const int*>(mm),
        static_cast<unsigned long long*>(rows), static_cast<unsigned long long*>(mdescs),
        static_cast<unsigned char*>(cache), region_off, slot_stride, slot_base, ring);
}

// Fused gather + resolve + stage in one 32-thread launch: eliminates 2
// serial metadata launches per visit (96 launches/token) and writes rows/
// mdescs directly with final slotted (or host-fallback) pointers.
__global__ void __launch_bounds__(32) ink_exl3_dp_resolve_stage(
        const int* __restrict__ ids,
        const unsigned long long* __restrict__ rtab,
        const unsigned char* __restrict__ ttab,
        unsigned long long* rows, unsigned char* rates, unsigned long long* mdescs,
        int* __restrict__ tag, int* __restrict__ cnt, int* mm,
        unsigned char* __restrict__ cache, unsigned long long region_off,
        unsigned long long small_stride, unsigned long long slot_stride,
        int n_small, int nslots, int slot_base, int key_base,
        int ring, int* __restrict__ pctl, unsigned long long* __restrict__ hm,
        const unsigned long long* __restrict__ bytes_tab) {
    const int lane = threadIdx.x & 31;
    __shared__ int s_tag[DP_NS_MAX];
    __shared__ unsigned s_claim[DP_NS_MAX / 32];
    __shared__ int s_map[8];
    __shared__ int s_miss[8];
    for (int j = lane; j < nslots; j += 32) s_tag[j] = tag[j];
    for (int j = lane; j < (nslots + 31) / 32; j += 32) s_claim[j] = 0u;
    __syncthreads();
    int nhits = 0;
    for (int s = 0; s < 8; ++s) {
        const int e = ids[s] + key_base;
        int v = -1;
        for (int c = 0; c < nslots && v < 0; c += 32) {
            const int j = c + lane;
            const unsigned m = __ballot_sync(0xffffffffu, j < nslots && s_tag[j] == e);
            if (m) v = c + __ffs(m) - 1;
        }
        if (lane == 0) cnt[e] += 1;
        if (v >= 0) {
            if (lane == 0) { s_map[s] = slot_base + v; s_miss[s] = 0; nhits += 1; }
            atomicOr(&s_claim[v >> 5], 1u << (v & 31));
        } else if (lane == 0) {
            s_map[s] = -1;
            s_miss[s] = 1;
        }
    }
    __syncthreads();
    for (int s = 0; s < 8; ++s) {
        if (!s_miss[s]) continue;
        const int e = ids[s] + key_base;
        int pv = -1;
        for (int c = 0; c < nslots && pv < 0; c += 32) {
            const int j = c + lane;
            const unsigned m = __ballot_sync(0xffffffffu, j < nslots && s_tag[j] == -e - 2);
            if (m) pv = c + __ffs(m) - 1;
        }
        if (pv >= 0) {
            if (lane == 0) s_map[s] = -1;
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
            if (lane == 0) s_map[s] = -1;
            continue;
        }
        s_tag[v] = -e - 2;
        pctl[slot_base + v] = 0;
        if (lane == 0) { s_map[s] = slot_base + v; s_miss[s] = 1; }
        s_claim[v >> 5] |= 1u << (v & 31);
        __syncwarp();
    }
    __syncthreads();
    for (int j = lane; j < nslots; j += 32) tag[j] = s_tag[j];
    if (lane == 0) {
        atomicAdd(hm + 0, static_cast<unsigned long long>(nhits));
        atomicAdd(hm + 1, 8u - static_cast<unsigned int>(nhits));
    }
    if (lane < 8) {
        const int s = lane;
        const int mslot = s_map[s];
        mm[ring * 16 + s] = mslot;
        mm[ring * 16 + 8 + s] = s_miss[s];
        const int e = ids[s];
        const unsigned long long* t = rtab + static_cast<size_t>(e) * 9;
        const unsigned char* r = ttab + static_cast<size_t>(e) * 8;
        rates[2 * s] = r[0];
        rates[2 * s + 1] = r[1];
        rates[2 * (8 + s)] = r[2];
        rates[2 * (8 + s) + 1] = r[3];
        rates[32 + 2 * s] = r[4];
        rates[32 + 2 * s + 1] = r[5];
        unsigned long long p0, p1, p2, p3, p4, p5, p6, p7, p8;
        if (mslot >= 0) {
            const unsigned long long d0 = reinterpret_cast<unsigned long long>(
                cache + region_off
                + dp_slot_off(mslot - slot_base, n_small, small_stride, slot_stride));
            const unsigned long long d1 = d0 + (t[3] - t[0]);
            const unsigned long long d2 = d0 + (t[6] - t[0]);
            p0 = d0; p1 = d0 + (t[1] - t[0]); p2 = d0 + (t[2] - t[0]);
            p3 = d1; p4 = d1 + (t[4] - t[3]); p5 = d1 + (t[5] - t[3]);
            p6 = d2; p7 = d2 + (t[7] - t[6]); p8 = d2 + (t[8] - t[6]);
        } else {
            p0 = t[0]; p1 = t[1]; p2 = t[2];
            p3 = t[3]; p4 = t[4]; p5 = t[5];
            p6 = t[6]; p7 = t[7]; p8 = t[8];
        }
        rows[s] = p0;      rows[8 + s] = p3;
        rows[16 + s] = p1; rows[24 + s] = p4;
        rows[32 + s] = p2; rows[40 + s] = p5;
        rows[48 + s] = p6; rows[56 + s] = p7; rows[64 + s] = p8;
        unsigned long long* mg = mdescs;
        unsigned long long* mu = mdescs + 128 * 4;
        unsigned long long* md = mdescs + 2 * 128 * 4;
        mg[static_cast<size_t>(e) * 4 + 0] = p0;
        mg[static_cast<size_t>(e) * 4 + 1] = p1;
        mg[static_cast<size_t>(e) * 4 + 2] = p2;
        mg[static_cast<size_t>(e) * 4 + 3] = static_cast<unsigned long long>(r[0]) | (static_cast<unsigned long long>(r[1]) << 8);
        mu[static_cast<size_t>(e) * 4 + 0] = p3;
        mu[static_cast<size_t>(e) * 4 + 1] = p4;
        mu[static_cast<size_t>(e) * 4 + 2] = p5;
        mu[static_cast<size_t>(e) * 4 + 3] = static_cast<unsigned long long>(r[2]) | (static_cast<unsigned long long>(r[3]) << 8);
        md[static_cast<size_t>(e) * 4 + 0] = p6;
        md[static_cast<size_t>(e) * 4 + 1] = p7;
        md[static_cast<size_t>(e) * 4 + 2] = p8;
        md[static_cast<size_t>(e) * 4 + 3] = static_cast<unsigned long long>(r[4]) | (static_cast<unsigned long long>(r[5]) << 8);
    }
}

extern "C" void inkwell_exl3_dp_resolve_stage(
        const void* ids, const void* rtab, const void* ttab,
        void* rows, void* rates, void* mdescs,
        void* tag, void* cnt, void* mm, void* cache,
        unsigned long long region_off, unsigned long long small_stride,
        unsigned long long slot_stride, int n_small, int nslots,
        int slot_base, int key_base, int ring,
        void* pctl, void* hm, const void* bytes_tab, void* stream) {
    ink_exl3_dp_resolve_stage<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const int*>(ids), static_cast<const unsigned long long*>(rtab),
        static_cast<const unsigned char*>(ttab), static_cast<unsigned long long*>(rows),
        static_cast<unsigned char*>(rates), static_cast<unsigned long long*>(mdescs),
        static_cast<int*>(tag), static_cast<int*>(cnt), static_cast<int*>(mm),
        static_cast<unsigned char*>(cache), region_off, small_stride, slot_stride,
        n_small, nslots, slot_base, key_base, ring, static_cast<int*>(pctl),
        static_cast<unsigned long long*>(hm),
        static_cast<const unsigned long long*>(bytes_tab));
}

extern "C" void inkwell_exl3_dp_fill(const void* rtab, const void* ids,
                                     const void* mm, void* tag, void* pctl,
                                     void* cache, unsigned long long region_off,
                                     unsigned long long small_stride,
                                     unsigned long long slot_stride, int n_small,
                                     const void* bytes_tab, void* fill_bytes,
                                     int key_base, int slot_base, int parts,
                                     int ring, void* stream) {
    ink_exl3_dp_fill<<<dim3(8, static_cast<unsigned>(parts)), 256, 0,
                       static_cast<cudaStream_t>(stream)>>>(
        static_cast<const unsigned long long*>(rtab), static_cast<const int*>(ids),
        static_cast<const int*>(mm), static_cast<int*>(tag), static_cast<int*>(pctl),
        static_cast<unsigned char*>(cache), region_off, small_stride, slot_stride,
        n_small, static_cast<const unsigned long long*>(bytes_tab),
        static_cast<unsigned long long*>(fill_bytes), key_base, slot_base, parts, ring);
}
