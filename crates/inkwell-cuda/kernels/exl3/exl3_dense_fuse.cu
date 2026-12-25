// Dense-projection fuse, ported from origin/master 2127b21's kernels.cu:
//   * `inkwell_exl3_had_in_n`   — merged multi-member had_in (:4924)
//   * `inkwell_exl3_gemv_sf_ch2`— dense gemv + fused had_out, CH2 core for
//     the 3/3.5/4-bit streams (:6638, pw16 layout dropped)
//   * `inkwell_exl3_gemv_batchf`— one launch covering every block of up to 8
//     same-K dense projections (:6789), each member keeping its own split-K
//     factor, trellis, scales, output, partials and strip counters, so every
//     output is bit-identical to a separate `gemv_sf_ch2` launch.
//
// The math is the stream-decode core (one warp per 16-wide tile column, 3
// __ldg words per tile row, no smem ring): `sgemv_run` for the 2-bit-class
// streams and `ch2_run_impl` for the 3-bit-class ones. Zero-copy and VRAM
// trellis read through the same code; split-K partials live in per-projection
// scratch and the last block per column runs the fused H128*svh epilogue.
//
// Not ported (V0.2 policy): the pw16 permuted-input layout, the build-time
// SASS cubin patcher (the C++ ch2_mul16_hi keeps both XMAD halves), and the
// env killswitches — the Rust callers own the dispatch policy.

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "exl3_common.cuh"
#include "exl3_ch2.cuh"

namespace {

constexpr int SGEMV_DENSE_MAXK = 3072;
constexpr int GEMV_SF_BATCH_MAXP = 8;
constexpr int GEMV_SF_BATCH_MAXB = 512;

// The stream-decode cores (ch2_run_impl / sgemv_run and helpers) live in the
// shared header so the MoE gemv uses the same bit-exact code.
using namespace exl3ch2;  // NOLINT(misc-unused-using-decls,build/namespaces)

struct GemvSfBatchProj {
    const uint32_t* trel;
    const float* xh;
    const uint16_t* svh;
    float* y;
    float* t;
    int* ctr;
    int tk, tn, ka, halfk, nky, nb;
};

struct GemvSfBatchArgs {
    GemvSfBatchProj p[GEMV_SF_BATCH_MAXP];
    unsigned int map[GEMV_SF_BATCH_MAXB];   // proj<<20 | ky<<16 | local_bx
    int np, total;
};

}  // namespace

// Merged multi-member had_in (master :4924). Member z applies the 128-point
// butterfly to its own x with its own suh into its own xh.
struct HadNArgs {
    const float* x[8];
    const uint16_t* suh[8];
    float* xh[8];
    int n;
    int k;
};

// 128-point warp-shuffle Hadamard butterfly (4 elements/lane, 0 barriers),
// bit-identical to the shared-memory butterfly.
__device__ __forceinline__ void dense_had128_warp(float* __restrict__ v, int ebase) {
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

__global__ void inkwell_exl3_had_in_n(const HadNArgs a) {
    const int blk = blockIdx.x;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int base = blk * 128 + lane * 4;
    const int z = blockIdx.y;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = base + i;
        v[i] = (idx < a.k) ? a.x[z][idx] * __half2float(__ushort_as_half(a.suh[z][idx])) : 0.f;
    }
    dense_had128_warp(v, lane * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = base + i;
        if (idx < a.k) a.xh[z][idx] = v[i] * 0.08838834764831845f;  // 1/sqrt(128)
    }
}

// Rate-specialized dense fused GEMV + warp-shuffle Hadamard epilogue:
// templating on KK removes the 6 dead switch branches and allows
// launch_bounds(256, 4) (<= 64 regs/thread, 4 blocks = 32 warps/SM on sm_61).
template <int KK>
__global__ void __launch_bounds__(256, 4) inkwell_exl3_gemv_sf_ch2_k(
                                       const uint32_t* __restrict__ trel,
                                       const float* __restrict__ xh,
                                       const uint16_t* __restrict__ svh,
                                       float* __restrict__ y,
                                       float* __restrict__ t,
                                       int* __restrict__ ctr,
                                       int tk, int tn) {
    const int n = tn * 16;
    const int tkc = (tk + gridDim.y - 1) / gridDim.y;
    const int tk_lo = blockIdx.y * tkc;
    const int tk_hi = min(tk_lo + tkc, tk);
    constexpr bool USE_CH2 = (KK >= 6 && KK != 10);
    __shared__ __align__(16) float xs[SGEMV_DENSE_MAXK];
    __shared__ float red[8];
    __shared__ unsigned int ticket;
    __shared__ __align__(16) float strip[128];
    const int e_lo = tk_lo * 16, e_hi = tk_hi * 16;
    float sxl = 0.f;
    for (int e = e_lo + static_cast<int>(threadIdx.x); e < e_hi; e += 256) {
        const float v = xh[e];
        sxl += v;
        if constexpr (USE_CH2) {
            const int r = e & 15;
            xs[(e & ~15) + ((r & 7) >> 1) * 4 + (r & 1) + ((r & 8) ? 2 : 0)] = v;
        } else {
            xs[e] = v;
        }
    }
#pragma unroll
    for (int s = 16; s; s >>= 1) sxl += __shfl_xor_sync(0xffffffffu, sxl, s);
    if ((threadIdx.x & 31) == 0) red[static_cast<int>(threadIdx.x) >> 5] = sxl;
    __syncthreads();
    float sx = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sx += red[i];
    const int tn_i = blockIdx.x * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const bool live = tn_i < tn;
    float a0 = 0.f, a1 = 0.f;
    if (tk_hi > tk_lo && live) {
        if constexpr (KK == 3) sgemv_run<1, 1>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1);
        else if constexpr (KK == 4) sgemv_run<2, 0>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1);
        else if constexpr (KK == 5) sgemv_run<2, 1>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1);
        else if constexpr (KK == 6) ch2_run_impl<3, 0, 0, false>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1);
        else if constexpr (KK == 7) ch2_run_impl<3, 1, 0, false>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1);
        else if constexpr (KK == 8) ch2_run_impl<4, 0, 0, false>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1);
        else if constexpr (KK == 10) sgemv_run<5, 0>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1);
    }
    a0 += __shfl_xor_sync(0xffffffffu, a0, 1); a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
    a0 += __shfl_xor_sync(0xffffffffu, a0, 2); a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    const float off = koff * sx;
    const bool wr = live && ((lane & 3) == 0);
    const int scol = (static_cast<int>(threadIdx.x) >> 5) * 16 + (lane >> 2);
    if (gridDim.y == 1) {
        if (static_cast<int>(threadIdx.x) < 128) strip[static_cast<int>(threadIdx.x)] = 0.f;
        __syncthreads();
        if (wr) {
            strip[scol] = fmaf(kinv, a0, off);
            strip[scol + 8] = fmaf(kinv, a1, off);
        }
        __syncthreads();
    } else {
        if (wr) {
            float* dst = &t[static_cast<size_t>(blockIdx.y) * n + blockIdx.x * 128 + scol];
            dst[0] = fmaf(kinv, a0, off);
            dst[8] = fmaf(kinv, a1, off);
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) ticket = atomicAdd(&ctr[blockIdx.x], 1u);
        __syncthreads();
        if (ticket != static_cast<unsigned>(gridDim.y) - 1) return;   // not last: done
        __threadfence();
        if (threadIdx.x == 0) ctr[blockIdx.x] = 0;   // self-reset for next launch
        const int c = blockIdx.x * 128 + static_cast<int>(threadIdx.x);
        if (static_cast<int>(threadIdx.x) < 128) {
            float v = 0.f;
            if (c < n) {
                for (int z = 0; z < static_cast<int>(gridDim.y); ++z) v += __ldcg(&t[static_cast<size_t>(z) * n + c]);
            }
            strip[static_cast<int>(threadIdx.x)] = v;
        }
        __syncthreads();
    }
    if (static_cast<int>(threadIdx.x) < 32) {
        const float4 sv = *reinterpret_cast<const float4*>(&strip[lane * 4]);
        float v[4] = {sv.x, sv.y, sv.z, sv.w};
        dense_had128_warp(v, lane * 4);
        const int c0 = blockIdx.x * 128 + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = c0 + i;
            if (c < n) {
                y[c] = v[i] * 0.08838834764831845f * __half2float(__ushort_as_half(svh[c]));
            }
        }
    }
}

// Multi-projection dense fused GEMV (master :6789). Every projection keeps
// its own split-K factor/chunking and its own scratch/counters, so each
// output is bit-identical to a separate `gemv_sf_ch2` launch; the launch
// itself is shared to fill the small-projection occupancy tails.
__global__ void __launch_bounds__(256) inkwell_exl3_gemv_batchf(const GemvSfBatchArgs a) {
    if (blockIdx.x >= static_cast<unsigned>(a.total)) return;
    const unsigned int m = a.map[blockIdx.x];
    const int pi = static_cast<int>(m >> 20), ky = static_cast<int>((m >> 16) & 15), bx = static_cast<int>(m & 0xffffu);
    const GemvSfBatchProj pr = a.p[pi];
    const uint32_t* __restrict__ trel = pr.trel;
    const float* __restrict__ xh = pr.xh;
    const uint16_t* __restrict__ svh = pr.svh;
    float* __restrict__ y = pr.y;
    float* __restrict__ t = pr.t;
    int* __restrict__ ctr = pr.ctr;
    const int tk = pr.tk, tn = pr.tn, ka = pr.ka, halfk = pr.halfk, nky = pr.nky;
    const int n = tn * 16;
    const int tkc = (tk + nky - 1) / nky;
    const int tk_lo = ky * tkc;
    const int tk_hi = min(tk_lo + tkc, tk);
    const int kk = ka * 2 + halfk;
    __shared__ __align__(16) float xs[SGEMV_DENSE_MAXK];
    __shared__ float red[8];
    __shared__ unsigned int ticket;
    __shared__ __align__(16) float strip[128];
    const int e_lo = tk_lo * 16, e_hi = tk_hi * 16;
    float sxl = 0.f;
    for (int e = e_lo + static_cast<int>(threadIdx.x); e < e_hi; e += 256) {
        const float v = xh[e];
        sxl += v;
        if (kk >= 6 && kk != 10) {
            const int r = e & 15;
            xs[(e & ~15) + ((r & 7) >> 1) * 4 + (r & 1) + ((r & 8) ? 2 : 0)] = v;
        } else {
            xs[e] = v;
        }
    }
#pragma unroll
    for (int s = 16; s; s >>= 1) sxl += __shfl_xor_sync(0xffffffffu, sxl, s);
    if ((threadIdx.x & 31) == 0) red[static_cast<int>(threadIdx.x) >> 5] = sxl;
    __syncthreads();
    float sx = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sx += red[i];
    const int tn_i = bx * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const bool live = tn_i < tn;
    float a0 = 0.f, a1 = 0.f;
    if (tk_hi > tk_lo && live) {
        switch (kk) {
            case 3:  sgemv_run<1, 1>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            case 4:  sgemv_run<2, 0>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            case 5:  sgemv_run<2, 1>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            case 6:  ch2_run_impl<3, 0, 0, false>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            case 7:  ch2_run_impl<3, 1, 0, false>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            case 8:  ch2_run_impl<4, 0, 0, false>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            case 10: sgemv_run<5, 0>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            default: __trap();
        }
    }
    a0 += __shfl_xor_sync(0xffffffffu, a0, 1); a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
    a0 += __shfl_xor_sync(0xffffffffu, a0, 2); a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    const float off = koff * sx;
    const bool wr = live && ((lane & 3) == 0);
    const int scol = (static_cast<int>(threadIdx.x) >> 5) * 16 + (lane >> 2);
    if (nky == 1) {
        if (static_cast<int>(threadIdx.x) < 128) strip[static_cast<int>(threadIdx.x)] = 0.f;
        __syncthreads();
        if (wr) {
            strip[scol] = fmaf(kinv, a0, off);
            strip[scol + 8] = fmaf(kinv, a1, off);
        }
        __syncthreads();
    } else {
        if (wr) {
            float* dst = &t[static_cast<size_t>(ky) * n + bx * 128 + scol];
            dst[0] = fmaf(kinv, a0, off);
            dst[8] = fmaf(kinv, a1, off);
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) ticket = atomicAdd(&ctr[bx], 1u);
        __syncthreads();
        if (ticket != static_cast<unsigned>(nky) - 1) return;
        __threadfence();
        if (threadIdx.x == 0) ctr[bx] = 0;
        const int c = bx * 128 + static_cast<int>(threadIdx.x);
        if (static_cast<int>(threadIdx.x) < 128) {
            float v = 0.f;
            if (c < n) {
                for (int z = 0; z < nky; ++z) v += __ldcg(&t[static_cast<size_t>(z) * n + c]);
            }
            strip[static_cast<int>(threadIdx.x)] = v;
        }
        __syncthreads();
    }
    {
        const int c = bx * 128 + static_cast<int>(threadIdx.x);
        const bool live128 = static_cast<int>(threadIdx.x) < 128;
        for (int s = 1; s < 128; s <<= 1) {
            const float u = !live128 ? 0.f
                : (static_cast<int>(threadIdx.x) & s) ? strip[static_cast<int>(threadIdx.x) - s] - strip[static_cast<int>(threadIdx.x)]
                                                      : strip[static_cast<int>(threadIdx.x)] + strip[static_cast<int>(threadIdx.x) + s];
            __syncthreads();
            if (live128) strip[static_cast<int>(threadIdx.x)] = u;
            __syncthreads();
        }
        if (live128 && c < n) {
            y[c] = strip[static_cast<int>(threadIdx.x)] * 0.08838834764831845f
                 * __half2float(__ushort_as_half(svh[c]));
        }
    }
}

// ---------------------------------------------------------------------------
// C launchers
// ---------------------------------------------------------------------------

extern "C" void inkwell_dense_had_in_n(const float* const* x, const uint16_t* const* suh,
                                       float* const* xh, int n, int k, void* stream) {
    HadNArgs a;
    a.n = n;
    a.k = k;
    for (int z = 0; z < n && z < 8; ++z) {
        a.x[z] = x[z];
        a.suh[z] = suh[z];
        a.xh[z] = xh[z];
    }
    for (int z = n; z < 8; ++z) {
        a.x[z] = nullptr;
        a.suh[z] = nullptr;
        a.xh[z] = nullptr;
    }
    inkwell_exl3_had_in_n<<<dim3(static_cast<unsigned>(k / 128), static_cast<unsigned>(n)), 32, 0,
                             static_cast<cudaStream_t>(stream)>>>(a);
}

// Dual-row KA=4 (4-bit) dense GEMV + had_out for the LoopCD unembed pair:
// one trellis pass feeds the final and reference rows, each bit-identical
// to a separate inkwell_exl3_gemv_sf_ch2 launch (nky=1).
__global__ void __launch_bounds__(256) inkwell_exl3_gemv_sf_ch2_dual_ka4(
                                       const uint32_t* __restrict__ trel,
                                       const float* __restrict__ xh0,
                                       const float* __restrict__ xh1,
                                       const uint16_t* __restrict__ svh,
                                       float* __restrict__ y0,
                                       float* __restrict__ y1,
                                       int tk, int tn) {
    const int n = tn * 16;
    __shared__ __align__(16) float xs0[SGEMV_DENSE_MAXK];
    __shared__ __align__(16) float xs1[SGEMV_DENSE_MAXK];
    __shared__ float red0[8];
    __shared__ float red1[8];
    __shared__ float strip0[128];
    __shared__ float strip1[128];
    const int e_hi = tk * 16;
    float s0 = 0.f, s1 = 0.f;
    for (int e = static_cast<int>(threadIdx.x); e < e_hi; e += 256) {
        const float v0 = xh0[e];
        const float v1 = xh1[e];
        s0 += v0;
        s1 += v1;
        const int r = e & 15;
        const int idx = (e & ~15) + ((r & 7) >> 1) * 4 + (r & 1) + ((r & 8) ? 2 : 0);
        xs0[idx] = v0;
        xs1[idx] = v1;
    }
#pragma unroll
    for (int s = 16; s; s >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, s);
        s1 += __shfl_xor_sync(0xffffffffu, s1, s);
    }
    if ((threadIdx.x & 31) == 0) {
        const int w = static_cast<int>(threadIdx.x) >> 5;
        red0[w] = s0;
        red1[w] = s1;
    }
    __syncthreads();
    float sx0 = 0.f, sx1 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        sx0 += red0[i];
        sx1 += red1[i];
    }
    const int tn_i = blockIdx.x * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const bool live = tn_i < tn;
    float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
    if (live) ch2_run_dual_ka4<0>(trel, tn, tn_i, 0, tk, xs0, xs1, a0, a1, b0, b1);
    a0 += __shfl_xor_sync(0xffffffffu, a0, 1); a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
    a0 += __shfl_xor_sync(0xffffffffu, a0, 2); a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
    b0 += __shfl_xor_sync(0xffffffffu, b0, 1); b1 += __shfl_xor_sync(0xffffffffu, b1, 1);
    b0 += __shfl_xor_sync(0xffffffffu, b0, 2); b1 += __shfl_xor_sync(0xffffffffu, b1, 2);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    const float off0 = koff * sx0;
    const float off1 = koff * sx1;
    const bool wr = live && ((lane & 3) == 0);
    const int scol = (static_cast<int>(threadIdx.x) >> 5) * 16 + (lane >> 2);
    if (static_cast<int>(threadIdx.x) < 128) strip0[static_cast<int>(threadIdx.x)] = 0.f;
    if (static_cast<int>(threadIdx.x) < 128) strip1[static_cast<int>(threadIdx.x)] = 0.f;
    __syncthreads();
    if (wr) {
        strip0[scol] = fmaf(kinv, a0, off0);
        strip0[scol + 8] = fmaf(kinv, a1, off0);
        strip1[scol] = fmaf(kinv, b0, off1);
        strip1[scol + 8] = fmaf(kinv, b1, off1);
    }
    __syncthreads();
    const int c = blockIdx.x * 128 + static_cast<int>(threadIdx.x);
    const bool live128 = static_cast<int>(threadIdx.x) < 128;
    for (int s = 1; s < 128; s <<= 1) {
        const bool hi = live128 && ((static_cast<int>(threadIdx.x) & s) != 0);
        float u0 = 0.f, u1 = 0.f;
        if (live128) {
            const int t = static_cast<int>(threadIdx.x);
            const float a = strip0[hi ? t - s : t];
            const float b = strip0[hi ? t : t + s];
            u0 = hi ? a - b : a + b;
            const float c0 = strip1[hi ? t - s : t];
            const float d0 = strip1[hi ? t : t + s];
            u1 = hi ? c0 - d0 : c0 + d0;
        }
        __syncthreads();
        if (live128) {
            strip0[static_cast<int>(threadIdx.x)] = u0;
            strip1[static_cast<int>(threadIdx.x)] = u1;
        }
        __syncthreads();
    }
    if (live128 && c < n) {
        const float sv = __half2float(__ushort_as_half(svh[c]));
        y0[c] = strip0[static_cast<int>(threadIdx.x)] * 0.08838834764831845f * sv;
        y1[c] = strip1[static_cast<int>(threadIdx.x)] * 0.08838834764831845f * sv;
    }
}

extern "C" void inkwell_dense_gemv_sf_ch2(const uint32_t* trel, const float* xh,
                                          const uint16_t* svh, float* y, float* t,
                                          int* ctr, int tk, int tn, int ka, int halfk,
                                          int nky, void* stream) {
    const int nb = (tn + 7) / 8;
    const dim3 gsz(static_cast<unsigned>(nb), static_cast<unsigned>(nky), 1);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int kk = ka * 2 + halfk;
    switch (kk) {
        case 3:  inkwell_exl3_gemv_sf_ch2_k<3><<<gsz, 256, 0, st>>>(trel, xh, svh, y, t, ctr, tk, tn); break;
        case 4:  inkwell_exl3_gemv_sf_ch2_k<4><<<gsz, 256, 0, st>>>(trel, xh, svh, y, t, ctr, tk, tn); break;
        case 5:  inkwell_exl3_gemv_sf_ch2_k<5><<<gsz, 256, 0, st>>>(trel, xh, svh, y, t, ctr, tk, tn); break;
        case 6:  inkwell_exl3_gemv_sf_ch2_k<6><<<gsz, 256, 0, st>>>(trel, xh, svh, y, t, ctr, tk, tn); break;
        case 7:  inkwell_exl3_gemv_sf_ch2_k<7><<<gsz, 256, 0, st>>>(trel, xh, svh, y, t, ctr, tk, tn); break;
        case 8:  inkwell_exl3_gemv_sf_ch2_k<8><<<gsz, 256, 0, st>>>(trel, xh, svh, y, t, ctr, tk, tn); break;
        case 10: inkwell_exl3_gemv_sf_ch2_k<10><<<gsz, 256, 0, st>>>(trel, xh, svh, y, t, ctr, tk, tn); break;
        default: break;
    }
}

extern "C" void inkwell_dense_gemv_sf_ch2_dual_ka4(const uint32_t* trel, const float* xh0,
                                                 const float* xh1, const uint16_t* svh,
                                                 float* y0, float* y1, int tk, int tn,
                                                 void* stream) {
    const int nb = (tn + 7) / 8;
    dim3 gsz(static_cast<unsigned>(nb), 1, 1);
    inkwell_exl3_gemv_sf_ch2_dual_ka4<<<gsz, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        trel, xh0, xh1, svh, y0, y1, tk, tn);
}

extern "C" void inkwell_dense_gemv_batchf(const void* args, void* stream) {
    const GemvSfBatchArgs* ba = static_cast<const GemvSfBatchArgs*>(args);
    inkwell_exl3_gemv_batchf<<<ba->total, 256, 0, static_cast<cudaStream_t>(stream)>>>(*ba);
}

// Split-K target for the dense projections, mirroring master's
// `ink_sgemv_dense_tgt` (10-SM cards take 32; larger cards scale by SMs).
extern "C" int inkwell_dense_sgemv_tgt() {
    static int tgt = -1;
    if (tgt < 0) {
        int sm = 0;
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess || sm <= 0) sm = 10;
        tgt = sm > 16 ? (sm * 4 > 256 ? 256 : sm * 4) : 32;
    }
    return tgt;
}
