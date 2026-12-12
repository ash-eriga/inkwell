// Stream-decode EXL3 GEMV core for sm_61 (origin/master 2127b21's
// `sgemv_run`, ported behind V0.2's gemv_m1/gemv_batched launch contract).
//
// Why a second core next to `exl3_common.cuh`'s ring pipeline (measured,
// /tmp microbench vs `gemv_batch`, GTX 1060): the ring pipeline spends its
// issue slots on ring stores/LDS and one __syncthreads per 8 tile rows. This
// core gives each WARP one 16-wide tile column and walks the k range with
// 3 __ldg words straight from L1 (adjacent lanes' windows overlap, so the
// overfetch is L1-absorbed), no weight smem, no __syncthreads in the loop,
// and compile-time window offsets (j*KA + H*((j+1)>>1)). Lane t owns ring
// positions 8t..8t+7: windows 0..3 dot x rows {2m,2m+1,2m+8,2m+9} into output
// column tn_i*16 + lane/2's group, windows 4..7 into the column +8 — the same
// lane/row mapping the ring pipeline decodes, so M=4 batched rows stay
// exactly equal to serial M=1 rows (identical per-row FFMA order).
//
// The decode math is the stock mul1 bytesum (exact, no dp4a-x tricks): every
// window's 16-bit value lands in the LOW half of a u32 via compile-time
// funnel shifts, then mul16 (16-bit halves of U*0x83DCD12D) + dp4a bytesum.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "exl3_common.cuh"

namespace exl3 {

namespace sgemv {

// (w & 0xffff) * 0x83DCD12D mod 2^32, via two 16-bit lane multiplies: ptxas
// keeps this the fast mul.wide.u16 + shift-add form (the full 32x32 IMAD is
// measurably slower on sm_61).
__device__ __forceinline__ uint32_t mul16(uint32_t U) {
    uint32_t r;
    asm("{\n\t.reg .u16 lo, hi;\n\t.reg .u32 t, p;\n\tmov.b32 {lo, hi}, %1;\n\tmul.wide.u16 t, lo, 0xd12d;\n\tmul.wide.u16 p, lo, 0x83dc;\n\tmov.b32 p, {0, p};\n\tadd.u32 %0, p, t;\n\t}"
        : "=r"(r)
        : "r"(U));
    return r;
}

// Window j (16 bits, MSB-first) of the 64-bit stream hi:lo; D is compile-time.
template <int D>
__device__ __forceinline__ uint32_t win(uint32_t hi, uint32_t lo) {
    if constexpr (D <= 16) return hi >> (16 - D);
    else return __funnelshift_r(lo, hi, 48 - D);
}

// One k row for NC tokens: decode the lane's 8 windows once per tile row,
// MAC against the NC x planes staged at
// xs[tt * xstride + x_off + (a - tk_lo) * 16 ..] (xstride = the staged plane
// stride in floats; x_off = the z slice's offset inside a plane, so a caller
// splitting k over z slices points run() at its range of one full plane).
// NC=1 reproduces master's sgemv_run accumulation order exactly; NC>1 keeps
// the same order per token, so batched rows equal serial rows bit-for-bit.
template <int KA, int H, int NC>
__device__ __forceinline__ void run(const uint32_t* __restrict__ tb, int tn, int tn_i,
                                    int tk_lo, int tk_hi, const float* __restrict__ xs,
                                    int xstride, int x_off, float (&a0)[NC], float (&a1)[NC]) {
    constexpr int NW = 8 * KA + 4 * H;
    const int t = static_cast<int>(threadIdx.x) & 31;
    constexpr int R = 32 * NW;
    int B = (H ? (8 * t + 1) * KA + ((8 * t + 1) >> 1) : (8 * t + 1) * KA) - 16;
    if (B < 0) B += R;
    const int w0 = B >> 5, o = B & 31;
    const int w1 = (w0 + 1 == NW) ? 0 : w0 + 1;
    const int w2 = (w1 + 1 == NW) ? 0 : w1 + 1;
    const int r0 = 2 * (t & 3);
    const size_t stride = static_cast<size_t>(tn) * NW;
    const uint32_t* p = tb + static_cast<size_t>(tn_i) * NW;
    // One k row: decode the lane's 8 windows, MAC against the NC staged x
    // planes. Written as a lambda so the manual 2-row block below interleaves
    // two independent rows' FFMA chains (the FMA latency chain per
    // accumulator is otherwise the M=4 limiter; clang cannot #pragma-unroll
    // this body at NC=4).
    const auto row = [&](int a) {
        const uint32_t* q = p + static_cast<size_t>(a) * stride;
        const int kb = (a - tk_lo) * 16 + r0;
        const uint32_t W0 = __ldg(q + w0), W1 = __ldg(q + w1), W2 = __ldg(q + w2);
        const uint32_t hi = __funnelshift_l(W1, W0, o), lo = __funnelshift_l(W2, W1, o);
        uint32_t pp[8];
#define SG_D(j) ((j) * KA + H * (((j) + 1) >> 1))
        pp[0] = mul16(win<SG_D(0)>(hi, lo));
        pp[1] = mul16(win<SG_D(1)>(hi, lo));
        pp[2] = mul16(win<SG_D(2)>(hi, lo));
        pp[3] = mul16(win<SG_D(3)>(hi, lo));
        pp[4] = mul16(win<SG_D(4)>(hi, lo));
        pp[5] = mul16(win<SG_D(5)>(hi, lo));
        pp[6] = mul16(win<SG_D(6)>(hi, lo));
        pp[7] = mul16(win<SG_D(7)>(hi, lo));
#undef SG_D
        float f[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) f[j] = static_cast<float>(static_cast<int>(bytesum_u32(pp[j], 0u)));
#pragma unroll
        for (int tt = 0; tt < NC; ++tt) {
            const float2 xa = *reinterpret_cast<const float2*>(&xs[tt * xstride + x_off + kb]);
            const float2 xc = *reinterpret_cast<const float2*>(&xs[tt * xstride + x_off + kb + 8]);
            a0[tt] = fmaf(xa.x, f[0], a0[tt]);
            a0[tt] = fmaf(xa.y, f[1], a0[tt]);
            a0[tt] = fmaf(xc.x, f[2], a0[tt]);
            a0[tt] = fmaf(xc.y, f[3], a0[tt]);
            a1[tt] = fmaf(xa.x, f[4], a1[tt]);
            a1[tt] = fmaf(xa.y, f[5], a1[tt]);
            a1[tt] = fmaf(xc.x, f[6], a1[tt]);
            a1[tt] = fmaf(xc.y, f[7], a1[tt]);
        }
    };
    if constexpr (NC == 1) {
#pragma unroll 4
        for (int a = tk_lo; a < tk_hi; ++a) row(a);
    } else {
        int a = tk_lo;
        for (; a + 1 < tk_hi; a += 2) {
            row(a);
            row(a + 1);
        }
        if (a < tk_hi) row(a);
    }
}

// Dense M-token GEMV, same contract as `gemv_batch`: grid (ceil(tn/8), nky),
// block 256 = 8 warps = 8 tile columns; writes
// t[(z*NC + tt) * (tn*16) + tn_i*16 + col(+8)] per z slice. x planes for the
// block's k range are staged in dynamic smem: NC * tkc * 16 floats.
template <int NC>
__global__ void __launch_bounds__(256) gemv_s(const uint32_t* __restrict__ trel,
                                              const float* __restrict__ xh,
                                              float* __restrict__ t,
                                              int tk, int tn, int ka, int halfk) {
    extern __shared__ __align__(16) float xs[];
    __shared__ float red[8 * NC];
    const int n = tn * 16;
    const int tkc = (tk + gridDim.y - 1) / gridDim.y;
    const int tk_lo = blockIdx.y * tkc;
    const int tk_hi = min(tk_lo + tkc, tk);
    const int kk = ka * 2 + halfk;
    const int e_lo = tk_lo * 16, e_hi = tk_hi * 16;
    const int span = e_hi - e_lo;
    // prologue: stage this block's k range of every x row and reduce each
    // row's sum(x) (the affine epilogue applies row tt's sum to row tt's
    // columns once per z slice)
    float sx[NC];
#pragma unroll
    for (int tt = 0; tt < NC; ++tt) {
        float s = 0.f;
        float* dst = xs + tt * span;
        for (int e = e_lo + static_cast<int>(threadIdx.x); e < e_hi; e += 256) {
            const float v = xh[static_cast<size_t>(tt) * tk * 16 + e];
            s += v;
            dst[e - e_lo] = v;
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if ((threadIdx.x & 31) == 0) red[(threadIdx.x >> 5) * NC + tt] = s;
        sx[tt] = 0.f;  // block-wide value assembled after the barrier
    }
    __syncthreads();
#pragma unroll
    for (int tt = 0; tt < NC; ++tt) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a += red[i * NC + tt];
        sx[tt] = a;
    }
    const int tn_i = blockIdx.x * 8 + static_cast<int>(threadIdx.x >> 5);
    const bool live = tn_i < tn;
    float a0[NC], a1[NC];
#pragma unroll
    for (int tt = 0; tt < NC; ++tt) {
        a0[tt] = 0.f;
        a1[tt] = 0.f;
    }
    if (tk_hi > tk_lo && live) {
        switch (kk) {
            case 3: run<1, 1, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
            case 4: run<2, 0, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
            case 5: run<2, 1, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
            case 6: run<3, 0, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
            case 7: run<3, 1, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
            case 8: run<4, 0, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
            case 10: run<5, 0, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
            case 11: run<5, 1, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
            default: run<6, 0, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
        }
    }
#pragma unroll
    for (int tt = 0; tt < NC; ++tt) {
        a0[tt] += __shfl_xor_sync(0xffffffffu, a0[tt], 1);
        a1[tt] += __shfl_xor_sync(0xffffffffu, a1[tt], 1);
        a0[tt] += __shfl_xor_sync(0xffffffffu, a0[tt], 2);
        a1[tt] += __shfl_xor_sync(0xffffffffu, a1[tt], 2);
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if ((lane & 3) == 0) {
        float kinv, koff;
        affine_consts(kinv, koff);
        float* dst = &t[static_cast<size_t>(blockIdx.y) * NC * n
                        + static_cast<size_t>(tn_i) * 16 + static_cast<size_t>(lane >> 2)];
#pragma unroll
        for (int tt = 0; tt < NC; ++tt) {
            dst[static_cast<size_t>(tt) * n] = fmaf(kinv, a0[tt], koff * sx[tt]);
            dst[static_cast<size_t>(tt) * n + 8] = fmaf(kinv, a1[tt], koff * sx[tt]);
        }
    }
}

}  // namespace sgemv

}  // namespace exl3
