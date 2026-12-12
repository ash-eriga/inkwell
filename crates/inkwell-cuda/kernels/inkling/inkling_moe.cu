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
                                  float* __restrict__ xh, int k) {
    const int seg = blockIdx.x * (blockDim.x >> 5) + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = blockIdx.y;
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

// Multi-expert copy of `sgemv::gemv_s<1>` (stream-decode core): same affine
// epilogue per z slice, plus an expert/projection row dimension. t partials
// are [(nky*n_rows)][n]. Grid (ceil(tn/8), nky, n_rows); one warp per tile
// column, x planes staged in dynamic smem. `rates` holds one (ka, halfk)
// byte pair per row.
__global__ void __launch_bounds__(256) moe_gemv_s_kernel(
    const uint64_t* __restrict__ trel_rows,
    const float* __restrict__ xh, float* __restrict__ t, int tk, int tn,
    const unsigned char* __restrict__ rates) {
    extern __shared__ __align__(16) float xs[];
    __shared__ float red[8];
    const int n = tn * 16;
    const int tkc = (tk + gridDim.y - 1) / gridDim.y;
    const int tk_lo = blockIdx.y * tkc;
    const int tk_hi = min(tk_lo + tkc, tk);
    const int row = blockIdx.z;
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
        static_cast<float*>(xh), k);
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

extern "C" void inkwell_inkling_moe_gemv_s(const void* trel_rows, const void* xh, void* t,
                                           int tk, int tn, const void* rates, int nky,
                                           int n_rows, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int tkc = (tk + nky - 1) / nky;
    const dim3 grid(static_cast<unsigned>(tn + 7) / 8, static_cast<unsigned>(nky),
                    static_cast<unsigned>(n_rows));
    moe_gemv_s_kernel<<<grid, 256, static_cast<size_t>(tkc) * 64, st>>>(
        static_cast<const uint64_t*>(trel_rows), static_cast<const float*>(xh),
        static_cast<float*>(t), tk, tn, static_cast<const unsigned char*>(rates));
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
        moe_gemv_kernel<true><<<grid, 256, 0, st>>>(static_cast<const uint64_t*>(trel_rows),
            static_cast<const float*>(xh), static_cast<float*>(t), tk, tn,
            static_cast<const unsigned char*>(rates));
    }
}
