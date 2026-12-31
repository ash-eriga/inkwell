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
#include <cstdlib>
#include <cuda_fp16.h>

#include "exl3_common.cuh"

namespace exl3 {

namespace sgemv {

// (w & 0xffff) * 0x83DCD12D mod 2^32; exl3::mul16_low emits two 16-bit
// multiplies plus a funnel shift that ptxas folds to 2 XMAD + LEA.HI.
__device__ __forceinline__ uint32_t mul16(uint32_t U) {
    return mul16_low(U);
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
    constexpr bool NEED_LO = (7 * KA + 4 * H) > 16;
    const int t = static_cast<int>(threadIdx.x) & 31;
    constexpr int R = 32 * NW;
    int B = (H ? (8 * t + 1) * KA + ((8 * t + 1) >> 1) : (8 * t + 1) * KA) - 16;
    if (B < 0) B += R;
    const int w0 = B >> 5, o = B & 31;
    const int w1 = (w0 + 1 == NW) ? 0 : w0 + 1;
    const int w2 = NEED_LO ? ((w1 + 1 == NW) ? 0 : w1 + 1) : 0;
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
        const uint32_t W0 = __ldg(q + w0), W1 = __ldg(q + w1);
        const uint32_t hi = __funnelshift_l(W1, W0, o);
        uint32_t lo = 0u;
        if constexpr (NEED_LO) {
            const uint32_t W2 = __ldg(q + w2);
            lo = __funnelshift_l(W2, W1, o);
        }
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
        for (int j = 0; j < 8; ++j) f[j] = bs_f32_from_mul(pp[j]);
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
    if constexpr (NC == 5) {
#pragma unroll 2
        for (int a = tk_lo; a < tk_hi; ++a) row(a);
    } else if constexpr (NC == 1) {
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

// Same row decode/accumulation as run(), with the row pointer and k-block
// offset carried across iterations instead of remultiplying row*stride.
// Callers whose kernel budget allows the extra registers (gate_split,
// down_specialized) opt in; the generic-rate MoE gemv kernels keep run()'s
// smaller live set.
template <int KA, int H, int NC>
__device__ __forceinline__ void run_ptr(const uint32_t* __restrict__ tb, int tn, int tn_i,
                                        int tk_lo, int tk_hi, const float* __restrict__ xs,
                                        int xstride, int x_off, float (&a0)[NC], float (&a1)[NC]) {
    constexpr int NW = 8 * KA + 4 * H;
    constexpr bool NEED_LO = (7 * KA + 4 * H) > 16;
    const int t = static_cast<int>(threadIdx.x) & 31;
    constexpr int R = 32 * NW;
    int B = (H ? (8 * t + 1) * KA + ((8 * t + 1) >> 1) : (8 * t + 1) * KA) - 16;
    if (B < 0) B += R;
    const int w0 = B >> 5, o = B & 31;
    const int w1 = (w0 + 1 == NW) ? 0 : w0 + 1;
    const int w2 = NEED_LO ? ((w1 + 1 == NW) ? 0 : w1 + 1) : 0;
    const int r0 = 2 * (t & 3);
    const size_t stride = static_cast<size_t>(tn) * NW;
    const uint32_t* q = tb + static_cast<size_t>(tn_i) * NW
                           + static_cast<size_t>(tk_lo) * stride;
    int kb = r0;
    const auto row = [&](const uint32_t* qrow, int kbo) {
        const uint32_t W0 = __ldg(qrow + w0), W1 = __ldg(qrow + w1);
        const uint32_t hi = __funnelshift_l(W1, W0, o);
        uint32_t lo = 0u;
        if constexpr (NEED_LO) {
            const uint32_t W2 = __ldg(qrow + w2);
            lo = __funnelshift_l(W2, W1, o);
        }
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
        for (int j = 0; j < 8; ++j) f[j] = bs_f32_from_mul(pp[j]);
#pragma unroll
        for (int tt = 0; tt < NC; ++tt) {
            const float2 xa = *reinterpret_cast<const float2*>(&xs[tt * xstride + x_off + kbo]);
            const float2 xc = *reinterpret_cast<const float2*>(&xs[tt * xstride + x_off + kbo + 8]);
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
    const int nrows = tk_hi - tk_lo;
    if constexpr (NC == 5) {
#pragma unroll 2
        for (int r = 0; r < nrows; ++r, q += stride, kb += 16) row(q, kb);
    } else if constexpr (NC == 1) {
#pragma unroll 4
        for (int r = 0; r < nrows; ++r, q += stride, kb += 16) row(q, kb);
    } else {
        int r = 0;
        for (; r + 1 < nrows; r += 2) {
            row(q, kb);
            row(q + stride, kb + 16);
            q += 2 * stride;
            kb += 32;
        }
        if (r < nrows) row(q, kb);
    }
}

template <int KA, int H, int NC, bool PTR>
__device__ __forceinline__ void run_selected(const uint32_t* __restrict__ tb, int tn, int tn_i,
                                             int tk_lo, int tk_hi, const float* __restrict__ xs,
                                             int xstride, int x_off, float (&a0)[NC], float (&a1)[NC]) {
    if constexpr (PTR)
        run_ptr<KA, H, NC>(tb, tn, tn_i, tk_lo, tk_hi, xs, xstride, x_off, a0, a1);
    else
        run<KA, H, NC>(tb, tn, tn_i, tk_lo, tk_hi, xs, xstride, x_off, a0, a1);
}

// Per-m x stride in floats: NC*4 keeps each lane group's token floats
// 16-byte aligned; NC=4 would land m and m+2 on the same shared banks, so it
// gets one extra 16-byte slot.
__host__ __device__ constexpr int sgemv_xpad(int NC) { return NC == 4 ? 20 : NC * 4; }

// Dense variant of the stream core: same decode and per-row FFMA order, but
// the weight and x pointers advance by the row stride instead of remultiplying
// the running row index, and each (row, m) block holds NC tokens' four x
// values contiguously so a token's values land in one 16-byte shared load.
template <int KA, int H, int NC>
__device__ __forceinline__ void run_dense(const uint32_t* __restrict__ tb, int tn, int tn_i,
                                          int tk_lo, int tk_hi, const float* __restrict__ xs,
                                          int xstride, float (&a0)[NC], float (&a1)[NC]) {
    constexpr int NW = 8 * KA + 4 * H;
    constexpr bool NEED_LO = (7 * KA + 4 * H) > 16;
    const int t = static_cast<int>(threadIdx.x) & 31;
    constexpr int R = 32 * NW;
    int B = (H ? (8 * t + 1) * KA + ((8 * t + 1) >> 1) : (8 * t + 1) * KA) - 16;
    if (B < 0) B += R;
    const int w0 = B >> 5, o = B & 31;
    const int w1 = (w0 + 1 == NW) ? 0 : w0 + 1;
    const int w2 = NEED_LO ? ((w1 + 1 == NW) ? 0 : w1 + 1) : 0;
    const size_t stride = static_cast<size_t>(tn) * NW;
    const uint32_t* q = tb + static_cast<size_t>(tn_i) * NW
                           + static_cast<size_t>(tk_lo) * stride;
    constexpr int XP = sgemv_xpad(NC);
    constexpr int XROW = 4 * XP;
    const float* xp = xs + (t & 3) * XP;
    const auto row = [&](const uint32_t* qrow, const float* xrow) {
        const uint32_t W0 = __ldg(qrow + w0), W1 = __ldg(qrow + w1);
        const uint32_t hi = __funnelshift_l(W1, W0, o);
        uint32_t lo = 0u;
        if constexpr (NEED_LO) {
            const uint32_t W2 = __ldg(qrow + w2);
            lo = __funnelshift_l(W2, W1, o);
        }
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
        for (int j = 0; j < 8; ++j) f[j] = bs_f32_from_mul(pp[j]);
#pragma unroll
        for (int tt = 0; tt < NC; ++tt) {
            const float4 xv = *reinterpret_cast<const float4*>(xrow + tt * 4);
            a0[tt] = fmaf(xv.x, f[0], a0[tt]);
            a0[tt] = fmaf(xv.y, f[1], a0[tt]);
            a0[tt] = fmaf(xv.z, f[2], a0[tt]);
            a0[tt] = fmaf(xv.w, f[3], a0[tt]);
            a1[tt] = fmaf(xv.x, f[4], a1[tt]);
            a1[tt] = fmaf(xv.y, f[5], a1[tt]);
            a1[tt] = fmaf(xv.z, f[6], a1[tt]);
            a1[tt] = fmaf(xv.w, f[7], a1[tt]);
        }
    };
    int nrows = tk_hi - tk_lo;
    if (nrows & 1) {
        row(q, xp);
        q += stride;
        xp += XROW;
        --nrows;
    }
    for (int r = 0; r < nrows; r += 2) {
        row(q, xp);
        row(q + stride, xp + XROW);
        q += 2 * stride;
        xp += 2 * XROW;
    }
}

// Dense M-token GEMV, same contract as `gemv_batch`: grid (ceil(tn/8), nky),
// block 256 = 8 warps = 8 tile columns; writes
// t[(z*NC + tt) * (tn*16) + tn_i*16 + col(+8)] per z slice. x planes are
// staged in dynamic smem in chunks of CH rows (NC tokens per row, permuted
// for the float4 x reads in `run_dense`); the host reserves
// sgemv_dense_smem_bytes rows' worth of shared memory.
// M=1 keeps the original token-major layout and unrolled row loop; the
// interleaved chunked layout is used for batched M=2..5.
template <int NC, int KA, int H, bool FUSE_HAD = false>
__device__ __forceinline__ void gemv_s_body(const uint32_t* __restrict__ trel,
                                              const float* __restrict__ xh,
                                              float* __restrict__ t,
                                              int tk, int tn, int ka, int halfk,
                                              const uint16_t* __restrict__ svh = nullptr) {
    extern __shared__ __align__(16) float xs[];
    __shared__ float red[8 * NC];
    if constexpr (NC == 1) {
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
            if constexpr (KA != 0) {
                run<KA, H, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1);
            } else switch (kk) {
                case 3: run<1, 1, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
                case 4: run<2, 0, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
                case 5: run<2, 1, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
                case 6: run<3, 0, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
                case 7: run<3, 1, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
                case 8: run<4, 0, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
                case 10: run<5, 0, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
                case 12: run<6, 0, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, 0, a0, a1); break;
                default: return;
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
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        if constexpr (FUSE_HAD) {
            constexpr float kInvSqrt128 = 0.08838834764831845f;
            __syncthreads();
            if ((lane & 3) == 0) {
                float kinv, koff;
                affine_consts(kinv, koff);
                const int col = warp * 16 + (lane >> 2);
                xs[col] = live ? fmaf(kinv, a0[0], koff * sx[0]) : 0.f;
                xs[col + 8] = live ? fmaf(kinv, a1[0], koff * sx[0]) : 0.f;
            }
            __syncthreads();
            if (warp == 0) {
                const int e0 = static_cast<int>(blockIdx.x) * 128 + lane * 4;
                const float4 xv = *reinterpret_cast<const float4*>(xs + lane * 4);
                float v[4] = {xv.x, xv.y, xv.z, xv.w};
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
                        v[i] = ((lane * 4 + i) & s) ? __fsub_rn(o, v[i]) : __fadd_rn(v[i], o);
                    }
                }
                if (e0 < n) {
                    const bool full = e0 + 3 < n;
                    const bool svh_aligned = full && ((reinterpret_cast<uintptr_t>(svh + e0) & 7u) == 0);
                    float hs[4];
                    if (svh_aligned) {
                        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + e0));
                        hs[0] = __half2float(__ushort_as_half(static_cast<uint16_t>(sv.x & 0xffffu)));
                        hs[1] = __half2float(__ushort_as_half(static_cast<uint16_t>(sv.x >> 16)));
                        hs[2] = __half2float(__ushort_as_half(static_cast<uint16_t>(sv.y & 0xffffu)));
                        hs[3] = __half2float(__ushort_as_half(static_cast<uint16_t>(sv.y >> 16)));
                    } else {
    #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            hs[i] = (e0 + i < n) ? __half2float(__ushort_as_half(__ldg(&svh[e0 + i]))) : 0.f;
                    }
                    const bool vec4 = full && ((n & 3) == 0)
                        && ((reinterpret_cast<uintptr_t>(t) & 15u) == 0);
                    if (vec4) {
                        *reinterpret_cast<float4*>(t + e0) = make_float4(
                            __fmul_rn(__fmul_rn(v[0], kInvSqrt128), hs[0]),
                            __fmul_rn(__fmul_rn(v[1], kInvSqrt128), hs[1]),
                            __fmul_rn(__fmul_rn(v[2], kInvSqrt128), hs[2]),
                            __fmul_rn(__fmul_rn(v[3], kInvSqrt128), hs[3]));
                    } else {
    #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if (e0 + i < n)
                                t[e0 + i] = __fmul_rn(__fmul_rn(v[i], kInvSqrt128), hs[i]);
                        }
                    }
                }
            }
        } else if (live && (lane & 3) == 0) {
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
    } else {
        const int n = tn * 16;
        const int tkc = (tk + gridDim.y - 1) / gridDim.y;
        const int tk_lo = blockIdx.y * tkc;
        const int tk_hi = min(tk_lo + tkc, tk);
        const int kk = ka * 2 + halfk;
        const int tid = static_cast<int>(threadIdx.x);
        const int xr = tid & 15;
        const int xm = (xr & 7) >> 1;
        const int xj = (xr & 1) + ((xr & 8) ? 2 : 0);
        constexpr int XP = sgemv_xpad(NC);
        const int xbase = ((tid >> 4) * 4 + xm) * XP + xj;
        const int tn_i = blockIdx.x * 8 + static_cast<int>(threadIdx.x >> 5);
        const bool live = tn_i < tn;
        float sx[NC];
        float a0[NC], a1[NC];
    #pragma unroll
        for (int tt = 0; tt < NC; ++tt) {
            sx[tt] = 0.f;
            a0[tt] = 0.f;
            a1[tt] = 0.f;
        }
        constexpr int CH = (KA == 6 || NC >= 3) ? 32 : 64;
        constexpr int NK = CH / 16;
        if (tk_hi > tk_lo) {
            for (int c = tk_lo; c < tk_hi; c += CH) {
                const int rows = min(CH, tk_hi - c);
    #pragma unroll
                for (int k = 0; k < NK; ++k) {
                    if (tid + k * 256 < rows * 16) {
                        const int e = c * 16 + tid + k * 256;
                        const int xo = xbase + k * 64 * XP;
    #pragma unroll
                        for (int tt = 0; tt < NC; ++tt) {
                            const float v = xh[static_cast<size_t>(tt) * tk * 16 + e];
                            sx[tt] += v;
                            xs[xo + tt * 4] = v;
                        }
                    }
                }
                const bool last = c + CH >= tk_hi;
                if (last) {
    #pragma unroll
                    for (int tt = 0; tt < NC; ++tt) {
                        float s = sx[tt];
    #pragma unroll
                        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                        if ((threadIdx.x & 31) == 0) red[(threadIdx.x >> 5) * NC + tt] = s;
                    }
                }
                __syncthreads();
                if (live) {
                    if constexpr (KA != 0) {
                        run_dense<KA, H, NC>(trel, tn, tn_i, c, c + rows, xs, 0, a0, a1);
                    } else switch (kk) {
                        case 3: run_dense<1, 1, NC>(trel, tn, tn_i, c, c + rows, xs, 0, a0, a1); break;
                        case 4: run_dense<2, 0, NC>(trel, tn, tn_i, c, c + rows, xs, 0, a0, a1); break;
                        case 5: run_dense<2, 1, NC>(trel, tn, tn_i, c, c + rows, xs, 0, a0, a1); break;
                        case 6: run_dense<3, 0, NC>(trel, tn, tn_i, c, c + rows, xs, 0, a0, a1); break;
                        case 7: run_dense<3, 1, NC>(trel, tn, tn_i, c, c + rows, xs, 0, a0, a1); break;
                        case 8: run_dense<4, 0, NC>(trel, tn, tn_i, c, c + rows, xs, 0, a0, a1); break;
                        case 10: run_dense<5, 0, NC>(trel, tn, tn_i, c, c + rows, xs, 0, a0, a1); break;
                        case 12: run_dense<6, 0, NC>(trel, tn, tn_i, c, c + rows, xs, 0, a0, a1); break;
                        default: break;
                    }
                }
                if (!last) __syncthreads();
            }
        } else {
            if ((threadIdx.x & 31) == 0) {
    #pragma unroll
                for (int tt = 0; tt < NC; ++tt) red[(threadIdx.x >> 5) * NC + tt] = 0.f;
            }
            __syncthreads();
        }
    #pragma unroll
        for (int tt = 0; tt < NC; ++tt) {
            float a = 0.f;
    #pragma unroll
            for (int i = 0; i < 8; ++i) a += red[i * NC + tt];
            sx[tt] = a;
        }
    #pragma unroll
        for (int tt = 0; tt < NC; ++tt) {
            a0[tt] += __shfl_xor_sync(0xffffffffu, a0[tt], 1);
            a1[tt] += __shfl_xor_sync(0xffffffffu, a1[tt], 1);
            a0[tt] += __shfl_xor_sync(0xffffffffu, a0[tt], 2);
            a1[tt] += __shfl_xor_sync(0xffffffffu, a1[tt], 2);
        }
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        if constexpr (FUSE_HAD) {
            constexpr float kInvSqrt128 = 0.08838834764831845f;
            __syncthreads();
            if ((lane & 3) == 0) {
                float kinv, koff;
                affine_consts(kinv, koff);
                const int col = warp * 16 + (lane >> 2);
    #pragma unroll
                for (int tt = 0; tt < NC; ++tt) {
                    xs[tt * 128 + col] = live ? fmaf(kinv, a0[tt], koff * sx[tt]) : 0.f;
                    xs[tt * 128 + col + 8] = live ? fmaf(kinv, a1[tt], koff * sx[tt]) : 0.f;
                }
            }
            __syncthreads();
            if (warp < NC) {
                const int tt = warp;
                const int e0 = static_cast<int>(blockIdx.x) * 128 + lane * 4;
                const float4 xv = *reinterpret_cast<const float4*>(xs + tt * 128 + lane * 4);
                float v[4] = {xv.x, xv.y, xv.z, xv.w};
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
                        v[i] = ((lane * 4 + i) & s) ? __fsub_rn(o, v[i]) : __fadd_rn(v[i], o);
                    }
                }
                if (e0 < n) {
                    const bool full = e0 + 3 < n;
                    const bool svh_aligned = full && ((reinterpret_cast<uintptr_t>(svh + e0) & 7u) == 0);
                    float hs[4];
                    if (svh_aligned) {
                        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + e0));
                        hs[0] = __half2float(__ushort_as_half(static_cast<uint16_t>(sv.x & 0xffffu)));
                        hs[1] = __half2float(__ushort_as_half(static_cast<uint16_t>(sv.x >> 16)));
                        hs[2] = __half2float(__ushort_as_half(static_cast<uint16_t>(sv.y & 0xffffu)));
                        hs[3] = __half2float(__ushort_as_half(static_cast<uint16_t>(sv.y >> 16)));
                    } else {
    #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            hs[i] = (e0 + i < n) ? __half2float(__ushort_as_half(__ldg(&svh[e0 + i]))) : 0.f;
                    }
                    float* yrow = t + static_cast<size_t>(tt) * n;
                    const bool vec4 = full && ((n & 3) == 0)
                        && ((reinterpret_cast<uintptr_t>(yrow) & 15u) == 0);
                    if (vec4) {
                        *reinterpret_cast<float4*>(yrow + e0) = make_float4(
                            __fmul_rn(__fmul_rn(v[0], kInvSqrt128), hs[0]),
                            __fmul_rn(__fmul_rn(v[1], kInvSqrt128), hs[1]),
                            __fmul_rn(__fmul_rn(v[2], kInvSqrt128), hs[2]),
                            __fmul_rn(__fmul_rn(v[3], kInvSqrt128), hs[3]));
                    } else {
    #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if (e0 + i < n)
                                yrow[e0 + i] = __fmul_rn(__fmul_rn(v[i], kInvSqrt128), hs[i]);
                        }
                    }
                }
            }
        } else if (live && (lane & 3) == 0) {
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
}

// Clamp minBlocksPerMultiprocessor to the target SM's resident-thread limit:
// sm_61 keeps the original 2048 thr/SM bounds verbatim; sm_75 caps at 1024;
// sm_80+ caps at 1536 (safe across Ampere/Ada/Hopper/Blackwell).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
#define EXL3_MIN_BLOCKS_256(b) (b)
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
#define EXL3_MIN_BLOCKS_256(b) ((b) < 4 ? (b) : 4)
#else
#define EXL3_MIN_BLOCKS_256(b) ((b) < 6 ? (b) : 6)
#endif

template <int NC>
__global__ void __launch_bounds__(256, EXL3_MIN_BLOCKS_256(NC == 1 ? 5 : 4)) gemv_s(const uint32_t* trel, const float* xh, float* t,
                                                 int tk, int tn, int ka, int halfk) {
    gemv_s_body<NC, 0, 0>(trel, xh, t, tk, tn, ka, halfk);
}

template <int NC, int KA, int H>
__global__ void __launch_bounds__(256, EXL3_MIN_BLOCKS_256(NC == 1 ? 8 : 4)) gemv_s_rate(
    const uint32_t* trel, const float* xh, float* t, int tk, int tn) {
    gemv_s_body<NC, KA, H>(trel, xh, t, tk, tn, KA, H);
}

template <int NC, int KA, int H>
__global__ void __launch_bounds__(256, EXL3_MIN_BLOCKS_256(NC == 1 ? 8 : 4)) gemv_s_rate_had(
    const uint32_t* trel, const float* xh, const uint16_t* svh, float* y, int tk, int tn) {
    gemv_s_body<NC, KA, H, true>(trel, xh, y, tk, tn, KA, H, svh);
}

inline int dense_rate_index(int ka, int halfk) {
    if (halfk != 0) return -1;
    switch (ka) {
        case 2: return 0;
        case 3: return 1;
        case 4: return 2;
        case 5: return 3;
        case 6: return 4;
        default: return -1;
    }
}

// Shared bytes reserved for gemv_s/gemv_s_rate: NC=1 keeps the full
// token-major stage, batched kernels use at most CH rows per block.
inline size_t sgemv_dense_smem_bytes(int nc, int ka, int halfk, int tk, int nky) {
    const int tkc = (tk + nky - 1) / nky;
    if (nc == 1) return static_cast<size_t>(tkc) * 64;
    const int ch = ((ka == 6 && halfk == 0) || nc >= 3) ? 32 : 64;
    const int rows = tkc < ch ? tkc : ch;
    return static_cast<size_t>(rows) * 16 * sgemv_xpad(nc);
}

// Shared bytes for fused gemv_s_rate_had (nky == 1): reuses xs[] for the
// NC x 128 Hadamard stage after the GEMV loop.
inline size_t sgemv_dense_had_smem_bytes(int nc, int ka, int halfk, int tk) {
    const size_t base = sgemv_dense_smem_bytes(nc, ka, halfk, tk, 1);
    const size_t had = static_cast<size_t>(nc) * 128 * sizeof(float);
    return base > had ? base : had;
}

template <int NC>
inline void launch_strict(const uint32_t* trel, const float* xh, float* t,
                          int tk, int tn, int ka, int halfk, dim3 grid,
                          cudaStream_t st) {
    const size_t bytes = sgemv_dense_smem_bytes(NC, ka, halfk, tk, grid.y);
    switch (dense_rate_index(ka, halfk)) {
        case 0: gemv_s_rate<NC, 2, 0><<<grid, 256, bytes, st>>>(trel, xh, t, tk, tn); break;
        case 1: gemv_s_rate<NC, 3, 0><<<grid, 256, bytes, st>>>(trel, xh, t, tk, tn); break;
        case 2: gemv_s_rate<NC, 4, 0><<<grid, 256, bytes, st>>>(trel, xh, t, tk, tn); break;
        case 3: gemv_s_rate<NC, 5, 0><<<grid, 256, bytes, st>>>(trel, xh, t, tk, tn); break;
        case 4: gemv_s_rate<NC, 6, 0><<<grid, 256, bytes, st>>>(trel, xh, t, tk, tn); break;
        default: gemv_s<NC><<<grid, 256, bytes, st>>>(trel, xh, t, tk, tn, ka, halfk); break;
    }
}

inline bool decode_dp4a_enabled() {
    static int cached = 0;
    static int initializing = 0;
    int state = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (state != 0) return state == 2;

    // Constant initialization avoids the C++ runtime guard in CUDA host objects.
    int idle = 0;
    if (__atomic_compare_exchange_n(&initializing, &idle, 1, false,
                                    __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
        const char* value = std::getenv("INKWELL_Q4_DECODE_DP4A");
        state = value && value[0] == '1' && value[1] == '\0' ? 2 : 1;
        __atomic_store_n(&cached, state, __ATOMIC_RELAXED);
    } else {
        do {
            state = __atomic_load_n(&cached, __ATOMIC_RELAXED);
        } while (state == 0);
    }
    return state == 2;
}

struct Q8Tile {
    // Pair k=0,1 with k=8,9, matching the stream decoder's lane layout.
    int q[4];
    float scale;
};

__device__ __forceinline__ int signed_dot4(unsigned a, int b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(static_cast<int>(a), b, 0);
#else
    const unsigned bu = static_cast<unsigned>(b);
    int dot = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int x = static_cast<int>((a >> (8 * i)) & 255u);
        const int y = static_cast<int>((bu >> (8 * i)) & 255u);
        dot += (x < 128 ? x : x - 256) * (y < 128 ? y : y - 256);
    }
    return dot;
#endif
}

template <int KA, int H, int NC>
__device__ __forceinline__ void run_dp4a(const uint32_t* trel, int tn, int tn_i,
                                       int tk_lo, int tk_hi, const Q8Tile* xs, int span,
                                       float (&a0)[NC], float (&a1)[NC]) {
    constexpr int NW = 8 * KA + 4 * H;
    const int t = static_cast<int>(threadIdx.x) & 31;
    constexpr int R = 32 * NW;
    int B = (H ? (8 * t + 1) * KA + ((8 * t + 1) >> 1) : (8 * t + 1) * KA) - 16;
    if (B < 0) B += R;
    const int w0 = B >> 5, o = B & 31;
    const int w1 = (w0 + 1 == NW) ? 0 : w0 + 1;
    const int w2 = (w1 + 1 == NW) ? 0 : w1 + 1;
    const size_t stride = static_cast<size_t>(tn) * NW;
    const uint32_t* p = trel + static_cast<size_t>(tn_i) * NW;
    for (int a = tk_lo; a < tk_hi; ++a) {
        const uint32_t* q = p + static_cast<size_t>(a) * stride;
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
        unsigned w0q = 0, w1q = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w0q |= q8_weight(bytesum_u32(pp[j], 0u)) << (8 * j);
            w1q |= q8_weight(bytesum_u32(pp[j + 4], 0u)) << (8 * j);
        }
#pragma unroll
        for (int r = 0; r < NC; ++r) {
            const Q8Tile& tile = xs[r * span + a - tk_lo];
            const int xv = tile.q[t & 3];
            const int d0 = signed_dot4(w0q, xv);
            const int d1 = signed_dot4(w1q, xv);
            a0[r] = fmaf(static_cast<float>(d0), tile.scale, a0[r]);
            a1[r] = fmaf(static_cast<float>(d1), tile.scale, a1[r]);
        }
    }
}

template <int NC>
__global__ void __launch_bounds__(256) gemv_s_dp4a(const uint32_t* trel,
                                                   const float* xh, float* out,
                                                   int tk, int tn, int ka, int halfk) {
    extern __shared__ __align__(16) unsigned char storage[];
    auto* xs = reinterpret_cast<Q8Tile*>(storage);
    __shared__ float partial_sum[8][NC];
    const int tid = threadIdx.x, lane = tid & 31;
    const int tkc = (tk + gridDim.y - 1) / gridDim.y;
    const int tk_lo = blockIdx.y * tkc;
    const int tk_hi = min(tk_lo + tkc, tk);
    const int span = max(0, tk_hi - tk_lo);

#pragma unroll
    for (int r = 0; r < NC; ++r) {
        float sum = 0.f;
        for (int a = tid >> 4; a < span; a += 16) {
            const unsigned mask = 0xffffu << (lane & 16);
            const float v = xh[(static_cast<size_t>(r) * tk + tk_lo + a) * 16 + (lane & 15)];
            float peak = fabsf(v);
            for (int d = 8; d; d >>= 1)
                peak = fmaxf(peak, __shfl_xor_sync(mask, peak, d, 16));
            const float scale = peak / 127.f;
            const float inv = peak > 0.f ? 127.f / peak : 0.f;
            const int q = max(-127, min(127, __float2int_rn(v * inv)));
            const int base = lane & 6;
            unsigned packed = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned byte = __shfl_sync(mask, q, base + (j & 1) + (j & 2) * 4, 16);
                packed |= (byte & 255u) << (8 * j);
            }
            Q8Tile& tile = xs[r * span + a];
            if ((lane & 9) == 0) tile.q[base >> 1] = static_cast<int>(packed);
            if ((lane & 15) == 0) tile.scale = scale;
            sum = fmaf(static_cast<float>(q), scale, sum);
        }
        for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
        if (lane == 0) partial_sum[tid >> 5][r] = sum;
    }
    __syncthreads();

    const int tn_i = blockIdx.x * 8 + (tid >> 5);
    if (tn_i >= tn) return;
    float a0[NC] = {}, a1[NC] = {};
    switch (2 * ka + halfk) {
        case 3: run_dp4a<1, 1, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, a0, a1); break;
        case 4: run_dp4a<2, 0, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, a0, a1); break;
        case 5: run_dp4a<2, 1, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, a0, a1); break;
        case 6: run_dp4a<3, 0, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, a0, a1); break;
        case 7: run_dp4a<3, 1, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, a0, a1); break;
        case 8: run_dp4a<4, 0, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, a0, a1); break;
        case 10: run_dp4a<5, 0, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, a0, a1); break;
        case 12: run_dp4a<6, 0, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, span, a0, a1); break;
        default: return;
    }
    float kinv, koff;
    affine_consts(kinv, koff);
    const float residual = fmaf(510.f, kinv, koff);
    const int n = tn * 16;
#pragma unroll
    for (int r = 0; r < NC; ++r) {
        a0[r] += __shfl_xor_sync(0xffffffffu, a0[r], 1);
        a1[r] += __shfl_xor_sync(0xffffffffu, a1[r], 1);
        a0[r] += __shfl_xor_sync(0xffffffffu, a0[r], 2);
        a1[r] += __shfl_xor_sync(0xffffffffu, a1[r], 2);
        if ((lane & 3) == 0) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += partial_sum[w][r];
            float* dst = out + (static_cast<size_t>(blockIdx.y) * NC + r) * n
                + tn_i * 16 + (lane >> 2);
            dst[0] = fmaf(4.f * kinv, a0[r], residual * sum);
            dst[8] = fmaf(4.f * kinv, a1[r], residual * sum);
        }
    }
}

}  // namespace sgemv

}  // namespace exl3
