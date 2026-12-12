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

// xh[row] = H128 * (suh_row .* x_row) / sqrt(128). Row r covers expert
// e = r/np, projection p = r%np: x_row = x + e*xstride + p*xpoff, suh =
// base[e] + (p ? off_hi : off_lo). One warp per 128-block, grid.y = n_rows.
__global__ void moe_had_in_kernel(const float* __restrict__ x, const uint64_t* __restrict__ base,
                                  long long xstride, long long xpoff, long long off_lo,
                                  long long off_hi, float* __restrict__ xh, int k, int np) {
    const int seg = blockIdx.x * (blockDim.x >> 5) + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = blockIdx.y;
    const int e = row / np, p = row % np;
    const int bse = seg * 128;
    if (bse >= k) return;
    const auto* suh = reinterpret_cast<const uint16_t*>(base[e] + (p ? off_hi : off_lo));
    const float* xr = x + static_cast<size_t>(e) * xstride + static_cast<size_t>(p) * xpoff;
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

// y[row] = svh_row .* (H128 * (sum_z t[z][row])) / sqrt(128); t partials are
// [(nky*n_rows)][n] (z-major, row within z), y_row = y + e*ystride + p*ypoff.
__global__ void moe_had_out_kernel(const float* __restrict__ t, const uint64_t* __restrict__ base,
                                   long long ystride, long long ypoff, long long off_lo,
                                   long long off_hi, float* __restrict__ y, int n, int nky,
                                   int n_rows, int np) {
    const int seg = blockIdx.x * (blockDim.x >> 5) + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = blockIdx.y;
    const int e = row / np, p = row % np;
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
    const auto* svh = reinterpret_cast<const uint16_t*>(base[e] + (p ? off_hi : off_lo));
    const uint2 sv = *reinterpret_cast<const uint2*>(svh + e0);
    const float hs[4] = {
        __half2float(__ushort_as_half(static_cast<uint16_t>(sv.x & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(sv.x >> 16))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(sv.y & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(sv.y >> 16))),
    };
    float* yr = y + static_cast<size_t>(e) * ystride + static_cast<size_t>(p) * ypoff;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int ei = e0 + i;
        if (ei < n) {
            yr[ei] = __fmul_rn(__fmul_rn(v[i], INV_SQRT128), hs[i]);
        }
    }
}

// Multi-expert copy of `gemv_batch<1, PAIRED>`: identical math and FFMA
// order, plus an expert/projection row dimension (blockIdx.z). t partials
// are [(nky*n_rows)][n].
template <int NP, bool PAIRED>
__global__ void __launch_bounds__(256) moe_gemv_kernel(const uint64_t* __restrict__ base,
                                                       long long off_lo, long long off_hi,
                                                       const float* __restrict__ xh,
                                                       float* __restrict__ t, int tk, int tn,
                                                       int ka, int halfk) {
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
    const int w = exl3::words_of(ka, halfk);
    const int tkc = (tk + gridDim.y - 1) / gridDim.y;
    const int tk_lo = blockIdx.y * tkc, tk_hi = min(tk_lo + tkc, tk);
    const int row = blockIdx.z;
    const int e = row / NP, p = row % NP;
    const auto* trel = reinterpret_cast<const uint32_t*>(base[e] + (p ? off_hi : off_lo));
    const float* xrow = xh + static_cast<size_t>(row) * tk * 16;
    const exl3::WinGeo geo = exl3::win_geo(c, m, ka, halfk);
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

// Multi-expert copy of `sgemv::gemv_s<1>` (stream-decode core): same affine
// epilogue per z slice, plus an expert/projection row dimension. t partials
// are [(nky*n_rows)][n]. Grid (ceil(tn/8), nky, n_rows); one warp per tile
// column, x planes staged in dynamic smem.
__global__ void __launch_bounds__(256) moe_gemv_s_kernel(
    const uint64_t* __restrict__ base, long long off_lo, long long off_hi,
    const float* __restrict__ xh, float* __restrict__ t, int tk, int tn, int ka,
    int halfk, int np) {
    extern __shared__ __align__(16) float xs[];
    __shared__ float red[8];
    const int n = tn * 16;
    const int tkc = (tk + gridDim.y - 1) / gridDim.y;
    const int tk_lo = blockIdx.y * tkc;
    const int tk_hi = min(tk_lo + tkc, tk);
    const int kk = ka * 2 + halfk;
    const int e_lo = tk_lo * 16, e_hi = tk_hi * 16;
    const int span = e_hi - e_lo;
    const int row = blockIdx.z;
    const int e = row / np, p = row % np;
    const auto* trel = reinterpret_cast<const uint32_t*>(base[e] + (p ? off_hi : off_lo));
    const float* xrow = xh + static_cast<size_t>(row) * tk * 16;
    float sx = 0.f;
    for (int ei = e_lo + static_cast<int>(threadIdx.x); ei < e_hi; ei += 256) {
        const float v = xrow[ei];
        sx += v;
        xs[ei - e_lo] = v;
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
    a0[0] += __shfl_xor_sync(0xffffffffu, a0[0], 1);
    a1[0] += __shfl_xor_sync(0xffffffffu, a1[0], 1);
    a0[0] += __shfl_xor_sync(0xffffffffu, a0[0], 2);
    a1[0] += __shfl_xor_sync(0xffffffffu, a1[0], 2);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if ((lane & 3) == 0) {
        float kinv, koff;
        exl3::affine_consts(kinv, koff);
        float* dst = &t[(static_cast<size_t>(blockIdx.y) * gridDim.z + row) * n
                        + static_cast<size_t>(tn_i) * 16 + static_cast<size_t>(lane >> 2)];
        dst[0] = fmaf(kinv, a0[0], koff * sx);
        dst[8] = fmaf(kinv, a1[0], koff * sx);
    }
}

}  // namespace

extern "C" void inkwell_inkling_moe_had_in(const void* x, const void* base, long long xstride,
                                           long long xpoff, long long off_lo, long long off_hi,
                                           void* xh, int k, int n_rows, int np, void* stream) {
    const dim3 grid(static_cast<unsigned>((k + 511) / 512), static_cast<unsigned>(n_rows));
    moe_had_in_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(x), static_cast<const uint64_t*>(base), xstride, xpoff,
        off_lo, off_hi, static_cast<float*>(xh), k, np);
}

extern "C" void inkwell_inkling_moe_had_out(const void* t, const void* base, long long ystride,
                                            long long ypoff, long long off_lo, long long off_hi,
                                            void* y, int n, int nky, int n_rows, int np,
                                            void* stream) {
    const dim3 grid(static_cast<unsigned>((n + 511) / 512), static_cast<unsigned>(n_rows));
    moe_had_out_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(t), static_cast<const uint64_t*>(base), ystride, ypoff,
        off_lo, off_hi, static_cast<float*>(y), n, nky, n_rows, np);
}

extern "C" void inkwell_inkling_moe_gemv_s(const void* base, long long off_lo, long long off_hi,
                                           const void* xh, void* t, int tk, int tn, int ka,
                                           int halfk, int nky, int n_rows, int np, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int tkc = (tk + nky - 1) / nky;
    const dim3 grid(static_cast<unsigned>(tn + 7) / 8, static_cast<unsigned>(nky),
                    static_cast<unsigned>(n_rows));
    moe_gemv_s_kernel<<<grid, 256, static_cast<size_t>(tkc) * 64, st>>>(
        static_cast<const uint64_t*>(base), off_lo, off_hi, static_cast<const float*>(xh),
        static_cast<float*>(t), tk, tn, ka, halfk, np);
}

extern "C" void inkwell_inkling_moe_gemv(const void* base, long long off_lo, long long off_hi,
                                         const void* xh, void* t, int tk, int tn, int ka,
                                         int halfk, int nky, int n_rows, int np, int paired,
                                         void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(tn + 3) / 4, static_cast<unsigned>(nky),
                    static_cast<unsigned>(n_rows));
    if (np == 2) {
        if (paired) {
            moe_gemv_kernel<2, true><<<grid, 256, 0, st>>>(static_cast<const uint64_t*>(base),
                off_lo, off_hi, static_cast<const float*>(xh), static_cast<float*>(t), tk, tn, ka, halfk);
        } else {
            moe_gemv_kernel<2, false><<<grid, 256, 0, st>>>(static_cast<const uint64_t*>(base),
                off_lo, off_hi, static_cast<const float*>(xh), static_cast<float*>(t), tk, tn, ka, halfk);
        }
    } else {
        if (paired) {
            moe_gemv_kernel<1, true><<<grid, 256, 0, st>>>(static_cast<const uint64_t*>(base),
                off_lo, off_hi, static_cast<const float*>(xh), static_cast<float*>(t), tk, tn, ka, halfk);
        } else {
            moe_gemv_kernel<1, false><<<grid, 256, 0, st>>>(static_cast<const uint64_t*>(base),
                off_lo, off_hi, static_cast<const float*>(xh), static_cast<float*>(t), tk, tn, ka, halfk);
        }
    }
}
