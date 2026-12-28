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

// High 16 bits * 0x83DCD12D mod 2^32; reads the .H1 half directly to avoid a
// right shift before the two 16-bit multiplies.
__device__ __forceinline__ uint32_t mul16_high(uint32_t u) {
    uint32_t p;
    asm("{\n\t.reg .u16 lo, w;\n\t.reg .u32 t, h;\n\t"
        "mov.b32 {lo, w}, %1;\n\t"
        "mul.wide.u16 t, w, 0xd12d;\n\t"
        "mul.wide.u16 h, w, 0x83dc;\n\t"
        "shf.l.wrap.b32 h, 0, h, 16;\n\t"
        "add.u32 %0, h, t;\n\t}"
        : "=r"(p) : "r"(u));
    return p;
}

// Window j (16 bits, MSB-first) of the 64-bit stream hi:lo; D is compile-time.
// Callers feed the result to mul16 (which ignores upper 16 bits), so D==16 and
// D==48 need no shift and D>=32 reads lo only (breaking the hi dependency).
template <int D>
__device__ __forceinline__ uint32_t win(uint32_t hi, uint32_t lo) {
    if constexpr (D == 0) return hi >> 16;
    else if constexpr (D < 16) return hi >> (16 - D);
    else if constexpr (D == 16) return hi;
    else if constexpr (D < 32) return __funnelshift_r(lo, hi, 48 - D);
    else if constexpr (D == 32) return lo >> 16;
    else if constexpr (D < 48) return lo >> (48 - D);
    else return lo;
}

template <int KA, int H>
__host__ __device__ constexpr bool is_one_ldg_rate() {
    return (KA == 1 && H == 1) || (KA == 2 && H == 0) || (KA == 2 && H == 1)
        || (KA == 3 && H == 0) || (KA == 3 && H == 1) || (KA == 4 && H == 0);
}

template <int KA, int H>
__host__ __device__ constexpr bool is_two_ldg_rate() {
    return (KA == 5 && H == 0) || (KA == 6 && H == 0);
}

// Minimal per-lane geometry helpers: only w0 (1 register) is kept live across
// loops; shifts, wraps, and warp-shuffle donor lanes are derived cheaply from
// t / w0 to avoid register spills on sm_61 (32-reg cap at NC=1 8 blocks/SM).
template <int KA, int H>
__device__ __forceinline__ int lane_w0(int t) {
    constexpr int NW = 8 * KA + 4 * H;
    constexpr int R = 32 * NW;
    if constexpr (KA == 4 && H == 0) {
        return t;
    } else if constexpr (KA == 2 && H == 0) {
        return ((t + 31) & 31) >> 1;
    } else if constexpr (KA == 1 && H == 1) {
        int B = 12 * t - 15;
        if (B < 0) B += 384;
        return B >> 5;
    } else if constexpr (KA == 2 && H == 1) {
        int B = 20 * t - 14;
        if (B < 0) B += 640;
        return B >> 5;
    } else if constexpr (KA == 3 && H == 0) {
        int B = 24 * t - 13;
        if (B < 0) B += 768;
        return B >> 5;
    } else if constexpr (KA == 3 && H == 1) {
        int B = 28 * t - 13;
        if (B < 0) B += 896;
        return B >> 5;
    } else if constexpr (KA == 5 && H == 0) {
        int B = 40 * t - 11;
        if (B < 0) B += 1280;
        return B >> 5;
    } else if constexpr (KA == 6 && H == 0) {
        int B = 48 * t - 10;
        if (B < 0) B += 1536;
        return B >> 5;
    } else {
        int B = (H ? (8 * t + 1) * KA + ((8 * t + 1) >> 1) : (8 * t + 1) * KA) - 16;
        if (B < 0) B += R;
        return B >> 5;
    }
}

template <int KA, int H>
__device__ __forceinline__ int lane_w_next(int w) {
    constexpr int NW = 8 * KA + 4 * H;
    return (w + 1 == NW) ? 0 : w + 1;
}

template <int KA, int H>
__device__ __forceinline__ int lane_o(int t) {
    constexpr int NW = 8 * KA + 4 * H;
    constexpr int R = 32 * NW;
    if constexpr (KA == 2 && H == 0) {
        return (t & 1) ? 2 : 18;
    } else if constexpr (KA == 1 && H == 1) {
        int B = 12 * t - 15;
        if (B < 0) B += 384;
        return B & 31;
    } else if constexpr (KA == 2 && H == 1) {
        int B = 20 * t - 14;
        if (B < 0) B += 640;
        return B & 31;
    } else if constexpr (KA == 3 && H == 0) {
        int B = 24 * t - 13;
        if (B < 0) B += 768;
        return B & 31;
    } else if constexpr (KA == 3 && H == 1) {
        int B = 28 * t - 13;
        if (B < 0) B += 896;
        return B & 31;
    } else if constexpr (KA == 5 && H == 0) {
        return ((t & 3) * 8 + 21) & 31;
    } else if constexpr (KA == 6 && H == 0) {
        return (t & 1) ? 6 : 22;
    } else {
        int B = (H ? (8 * t + 1) * KA + ((8 * t + 1) >> 1) : (8 * t + 1) * KA) - 16;
        if (B < 0) B += R;
        return B & 31;
    }
}

template <int KA, int H>
struct RawWords {
    uint32_t r0, r1, r2;
};

template <int KA, int H>
__device__ __forceinline__ RawWords<KA, H> load_raw(const uint32_t* __restrict__ qrow,
                                                    int w0) {
    RawWords<KA, H> rw;
    rw.r0 = __ldg(qrow + w0);
    if constexpr (is_one_ldg_rate<KA, H>()) {
        rw.r1 = 0u;
        rw.r2 = 0u;
    } else if constexpr (is_two_ldg_rate<KA, H>()) {
        rw.r1 = __ldg(qrow + lane_w_next<KA, H>(w0));
        rw.r2 = 0u;
    } else {
        const int w1 = lane_w_next<KA, H>(w0);
        const int w2 = lane_w_next<KA, H>(w1);
        rw.r1 = __ldg(qrow + w1);
        rw.r2 = __ldg(qrow + w2);
    }
    return rw;
}

template <int KA, int H>
__device__ __forceinline__ void decode_pp(const RawWords<KA, H>& rw,
                                          int t,
                                          uint32_t (&pp)[8]) {
    if constexpr (KA == 4 && H == 0) {
        const uint32_t W0 = __shfl_sync(0xffffffffu, rw.r0, (t + 31) & 31);
        const uint32_t u04 = __funnelshift_l(rw.r0, W0, 20);
        const uint32_t u15 = __byte_perm(W0, rw.r0, 0x0765u);
        const uint32_t u26 = __funnelshift_l(rw.r0, W0, 28);
        pp[0] = mul16_high(u04);
        pp[1] = mul16_high(u15);
        pp[2] = mul16_high(u26);
        pp[3] = mul16_high(rw.r0);
        pp[4] = mul16(u04);
        pp[5] = mul16(u15);
        pp[6] = mul16(u26);
        pp[7] = mul16(rw.r0);
    } else if constexpr (KA == 2 && H == 0) {
        const uint32_t W1 = __shfl_sync(0xffffffffu, rw.r0, (t + 2) & 31);
        const uint32_t hi = __funnelshift_l(W1, rw.r0, (t & 1) ? 2 : 18);
        const uint32_t p37 = __byte_perm(rw.r0, W1, (t & 1) ? 0x2110u : 0x0776u);
        pp[0] = mul16_high(hi);
        pp[1] = mul16_high(hi << 2);
        pp[2] = mul16_high(hi << 4);
        pp[3] = mul16_high(p37);
        pp[4] = mul16_high(hi << 8);
        pp[5] = mul16_high(hi << 10);
        pp[6] = mul16_high(hi << 12);
        pp[7] = mul16(p37);
    } else if constexpr (KA == 1 && H == 1) {
        const int r = t & 7;
        const int d = (r == 0 || r == 2 || r == 5) ? 2 : ((r == 4 || r == 7) ? 3 : 1);
        const uint32_t W1 = __shfl_sync(0xffffffffu, rw.r0, (t + d) & 31);
        const uint32_t hi = __funnelshift_l(W1, rw.r0, lane_o<KA, H>(t));
        pp[0] = mul16_high(hi);
        pp[1] = mul16_high(hi << 2);
        pp[2] = mul16_high(hi << 3);
        pp[3] = mul16_high(hi << 5);
        pp[4] = mul16_high(hi << 6);
        pp[5] = mul16_high(hi << 8);
        pp[6] = mul16_high(hi << 9);
        pp[7] = mul16_high(hi << 11);
    } else {
        const int o = lane_o<KA, H>(t);
        uint32_t hi, lo;
        if constexpr (KA == 2 && H == 1) {
            const int r = t & 7;
            const uint32_t W1 = __shfl_sync(0xffffffffu, rw.r0, (t + 1 + ((r == 1) | (r == 4) | (r == 6))) & 31);
            hi = __funnelshift_l(W1, rw.r0, o);
            lo = W1 << o;
        } else if constexpr (KA == 3 && H == 0) {
            const uint32_t W1 = __shfl_sync(0xffffffffu, rw.r0, (t + 1 + ((t & 3) == 2)) & 31);
            hi = __funnelshift_l(W1, rw.r0, o);
            lo = W1 << o;
        } else if constexpr (KA == 3 && H == 1) {
            const int r = t & 7;
            const uint32_t W1 = __shfl_sync(0xffffffffu, rw.r0, (t + 1 + (r == 4)) & 31);
            const uint32_t W2 = __shfl_sync(0xffffffffu, rw.r0, (t + 2 + ((r == 3) | (r == 4))) & 31);
            hi = __funnelshift_l(W1, rw.r0, o);
            lo = __funnelshift_l(W2, W1, o);
        } else if constexpr (KA == 5 && H == 0) {
            const uint32_t W2 = __shfl_sync(0xffffffffu, ((t & 3) == 1) ? rw.r1 : rw.r0, (t + 1) & 31);
            hi = __funnelshift_l(rw.r1, rw.r0, o);
            lo = __funnelshift_l(W2, rw.r1, o);
        } else if constexpr (KA == 6 && H == 0) {
            const uint32_t W2 = __shfl_sync(0xffffffffu, rw.r0, t ^ 1);
            hi = __funnelshift_l(rw.r1, rw.r0, o);
            lo = __funnelshift_l(W2, rw.r1, o);
        } else {
            hi = __funnelshift_l(rw.r1, rw.r0, o);
            lo = __funnelshift_l(rw.r2, rw.r1, o);
        }
#define SG_D(j) ((j) * KA + H * (((j) + 1) >> 1))
        pp[0] = mul16_high(hi);
        pp[1] = mul16(win<SG_D(1)>(hi, lo));
        pp[2] = mul16(win<SG_D(2)>(hi, lo));
        pp[3] = mul16(win<SG_D(3)>(hi, lo));
        pp[4] = mul16(win<SG_D(4)>(hi, lo));
        pp[5] = mul16(win<SG_D(5)>(hi, lo));
        pp[6] = mul16(win<SG_D(6)>(hi, lo));
        pp[7] = mul16(win<SG_D(7)>(hi, lo));
#undef SG_D
    }
}

__device__ __forceinline__ float bs_to_f32(uint32_t p) {
    return static_cast<float>(static_cast<int>(bytesum_u32(p, 0u)));
}

template <int KA, int H>
__device__ __forceinline__ void decode_mac_nc1(const RawWords<KA, H>& rw,
                                               int t,
                                               const float* __restrict__ xp0,
                                               const float* __restrict__ xp1,
                                               float& a0, float& a1) {
    if constexpr (KA == 4 && H == 0) {
        const float2 xa = *reinterpret_cast<const float2*>(xp0);
        const uint32_t W0 = __shfl_sync(0xffffffffu, rw.r0, (t + 31) & 31);
        const uint32_t u04 = __funnelshift_l(rw.r0, W0, 20);
        a0 = fmaf(xa.x, bs_to_f32(mul16_high(u04)), a0);
        a1 = fmaf(xa.x, bs_to_f32(mul16(u04)), a1);
        const uint32_t u15 = __byte_perm(W0, rw.r0, 0x0765u);
        a0 = fmaf(xa.y, bs_to_f32(mul16_high(u15)), a0);
        a1 = fmaf(xa.y, bs_to_f32(mul16(u15)), a1);
        const float2 xc = *reinterpret_cast<const float2*>(xp1);
        const uint32_t u26 = __funnelshift_l(rw.r0, W0, 28);
        a0 = fmaf(xc.x, bs_to_f32(mul16_high(u26)), a0);
        a1 = fmaf(xc.x, bs_to_f32(mul16(u26)), a1);
        a0 = fmaf(xc.y, bs_to_f32(mul16_high(rw.r0)), a0);
        a1 = fmaf(xc.y, bs_to_f32(mul16(rw.r0)), a1);
    } else if constexpr (KA == 2 && H == 0) {
        const float2 xa = *reinterpret_cast<const float2*>(xp0);
        const uint32_t W1 = __shfl_sync(0xffffffffu, rw.r0, (t + 2) & 31);
        const uint32_t hi = __funnelshift_l(W1, rw.r0, (t & 1) ? 2 : 18);
        const uint32_t p37 = __byte_perm(rw.r0, W1, (t & 1) ? 0x2110u : 0x0776u);
        a0 = fmaf(xa.x, bs_to_f32(mul16_high(hi)), a0);
        a1 = fmaf(xa.x, bs_to_f32(mul16_high(hi << 8)), a1);
        a0 = fmaf(xa.y, bs_to_f32(mul16_high(hi << 2)), a0);
        a1 = fmaf(xa.y, bs_to_f32(mul16_high(hi << 10)), a1);
        const float2 xc = *reinterpret_cast<const float2*>(xp1);
        a0 = fmaf(xc.x, bs_to_f32(mul16_high(hi << 4)), a0);
        a1 = fmaf(xc.x, bs_to_f32(mul16_high(hi << 12)), a1);
        a0 = fmaf(xc.y, bs_to_f32(mul16_high(p37)), a0);
        a1 = fmaf(xc.y, bs_to_f32(mul16(p37)), a1);
    } else if constexpr (KA == 1 && H == 1) {
        const int r = t & 7;
        const int d = (r == 0 || r == 2 || r == 5) ? 2 : ((r == 4 || r == 7) ? 3 : 1);
        const float2 xa = *reinterpret_cast<const float2*>(xp0);
        const uint32_t W1 = __shfl_sync(0xffffffffu, rw.r0, (t + d) & 31);
        const uint32_t hi = __funnelshift_l(W1, rw.r0, lane_o<KA, H>(t));
        a0 = fmaf(xa.x, bs_to_f32(mul16_high(hi)), a0);
        a1 = fmaf(xa.x, bs_to_f32(mul16_high(hi << 6)), a1);
        a0 = fmaf(xa.y, bs_to_f32(mul16_high(hi << 2)), a0);
        a1 = fmaf(xa.y, bs_to_f32(mul16_high(hi << 8)), a1);
        const float2 xc = *reinterpret_cast<const float2*>(xp1);
        a0 = fmaf(xc.x, bs_to_f32(mul16_high(hi << 3)), a0);
        a1 = fmaf(xc.x, bs_to_f32(mul16_high(hi << 9)), a1);
        a0 = fmaf(xc.y, bs_to_f32(mul16_high(hi << 5)), a0);
        a1 = fmaf(xc.y, bs_to_f32(mul16_high(hi << 11)), a1);
    } else {
        const int o = lane_o<KA, H>(t);
        uint32_t hi, lo;
        if constexpr (KA == 2 && H == 1) {
            const int r = t & 7;
            const uint32_t W1 = __shfl_sync(0xffffffffu, rw.r0, (t + 1 + ((r == 1) | (r == 4) | (r == 6))) & 31);
            hi = __funnelshift_l(W1, rw.r0, o);
            lo = W1 << o;
        } else if constexpr (KA == 3 && H == 0) {
            const uint32_t W1 = __shfl_sync(0xffffffffu, rw.r0, (t + 1 + ((t & 3) == 2)) & 31);
            hi = __funnelshift_l(W1, rw.r0, o);
            lo = W1 << o;
        } else if constexpr (KA == 3 && H == 1) {
            const int r = t & 7;
            const uint32_t W1 = __shfl_sync(0xffffffffu, rw.r0, (t + 1 + (r == 4)) & 31);
            const uint32_t W2 = __shfl_sync(0xffffffffu, rw.r0, (t + 2 + ((r == 3) | (r == 4))) & 31);
            hi = __funnelshift_l(W1, rw.r0, o);
            lo = __funnelshift_l(W2, W1, o);
        } else if constexpr (KA == 5 && H == 0) {
            const uint32_t W2 = __shfl_sync(0xffffffffu, ((t & 3) == 1) ? rw.r1 : rw.r0, (t + 1) & 31);
            hi = __funnelshift_l(rw.r1, rw.r0, o);
            lo = __funnelshift_l(W2, rw.r1, o);
        } else if constexpr (KA == 6 && H == 0) {
            const uint32_t W2 = __shfl_sync(0xffffffffu, rw.r0, t ^ 1);
            hi = __funnelshift_l(rw.r1, rw.r0, o);
            lo = __funnelshift_l(W2, rw.r1, o);
        } else {
            hi = __funnelshift_l(rw.r1, rw.r0, o);
            lo = __funnelshift_l(rw.r2, rw.r1, o);
        }
#define SG_D(j) ((j) * KA + H * (((j) + 1) >> 1))
        {
            const float2 xa = *reinterpret_cast<const float2*>(xp0);
            a0 = fmaf(xa.x, bs_to_f32(mul16_high(hi)), a0);
            a1 = fmaf(xa.x, bs_to_f32(mul16(win<SG_D(4)>(hi, lo))), a1);
            a0 = fmaf(xa.y, bs_to_f32(mul16(win<SG_D(1)>(hi, lo))), a0);
            a1 = fmaf(xa.y, bs_to_f32(mul16(win<SG_D(5)>(hi, lo))), a1);
        }
        {
            const float2 xc = *reinterpret_cast<const float2*>(xp1);
            a0 = fmaf(xc.x, bs_to_f32(mul16(win<SG_D(2)>(hi, lo))), a0);
            a1 = fmaf(xc.x, bs_to_f32(mul16(win<SG_D(6)>(hi, lo))), a1);
            a0 = fmaf(xc.y, bs_to_f32(mul16(win<SG_D(3)>(hi, lo))), a0);
            a1 = fmaf(xc.y, bs_to_f32(mul16(win<SG_D(7)>(hi, lo))), a1);
        }
#undef SG_D
    }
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
    const int w0 = lane_w0<KA, H>(t);
    const int r0 = 2 * (t & 3);
    const size_t stride = static_cast<size_t>(tn) * NW;
    const uint32_t* p = tb + static_cast<size_t>(tn_i) * NW
                           + static_cast<size_t>(tk_lo) * stride;
    const auto row_from_raw = [&](const RawWords<KA, H>& rw, int kb) {
        if constexpr (NC == 1) {
            decode_mac_nc1<KA, H>(rw, t, &xs[x_off + kb], &xs[x_off + kb + 8], a0[0], a1[0]);
        } else {
            uint32_t pp[8];
            decode_pp<KA, H>(rw, t, pp);
            float f[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) f[j] = bs_to_f32(pp[j]);
#pragma unroll
            for (int tt = 0; tt < NC; ++tt) {
                const float2 xa = *reinterpret_cast<const float2*>(&xs[tt * xstride + x_off + kb]);
                const float2 xc = *reinterpret_cast<const float2*>(&xs[tt * xstride + x_off + kb + 8]);
                a0[tt] = fmaf(xa.x, f[0], a0[tt]);
                a1[tt] = fmaf(xa.x, f[4], a1[tt]);
                a0[tt] = fmaf(xa.y, f[1], a0[tt]);
                a1[tt] = fmaf(xa.y, f[5], a1[tt]);
                a0[tt] = fmaf(xc.x, f[2], a0[tt]);
                a1[tt] = fmaf(xc.x, f[6], a1[tt]);
                a0[tt] = fmaf(xc.y, f[3], a0[tt]);
                a1[tt] = fmaf(xc.y, f[7], a1[tt]);
            }
        }
    };
    const int nrows = tk_hi - tk_lo;
    if constexpr (NC == 1 && !is_one_ldg_rate<KA, H>()) {
        for (int r = 0, kb = r0; r < nrows; ++r, p += stride, kb += 16) {
            row_from_raw(load_raw<KA, H>(p, w0), kb);
        }
    } else {
        int r = 0;
        int kb = r0;
        if (nrows & 1) {
            row_from_raw(load_raw<KA, H>(p, w0), kb);
            p += stride;
            kb += 16;
            r = 1;
        }
        for (; r < nrows; r += 2, p += 2 * stride, kb += 32) {
            const RawWords<KA, H> rw0 = load_raw<KA, H>(p, w0);
            const RawWords<KA, H> rw1 = load_raw<KA, H>(p + stride, w0);
            row_from_raw(rw0, kb);
            row_from_raw(rw1, kb + 16);
        }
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
    const int t = static_cast<int>(threadIdx.x) & 31;
    const int w0 = lane_w0<KA, H>(t);
    const int r0 = 2 * (t & 3);
    const size_t stride = static_cast<size_t>(tn) * NW;
    const uint32_t* q = tb + static_cast<size_t>(tn_i) * NW
                           + static_cast<size_t>(tk_lo) * stride;
    int kb = r0;
    const auto row_from_raw = [&](const RawWords<KA, H>& rw, int kbo) {
        if constexpr (NC == 1) {
            decode_mac_nc1<KA, H>(rw, t, &xs[x_off + kbo], &xs[x_off + kbo + 8], a0[0], a1[0]);
        } else {
            uint32_t pp[8];
            decode_pp<KA, H>(rw, t, pp);
            float f[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) f[j] = bs_to_f32(pp[j]);
#pragma unroll
            for (int tt = 0; tt < NC; ++tt) {
                const float2 xa = *reinterpret_cast<const float2*>(&xs[tt * xstride + x_off + kbo]);
                const float2 xc = *reinterpret_cast<const float2*>(&xs[tt * xstride + x_off + kbo + 8]);
                a0[tt] = fmaf(xa.x, f[0], a0[tt]);
                a1[tt] = fmaf(xa.x, f[4], a1[tt]);
                a0[tt] = fmaf(xa.y, f[1], a0[tt]);
                a1[tt] = fmaf(xa.y, f[5], a1[tt]);
                a0[tt] = fmaf(xc.x, f[2], a0[tt]);
                a1[tt] = fmaf(xc.x, f[6], a1[tt]);
                a0[tt] = fmaf(xc.y, f[3], a0[tt]);
                a1[tt] = fmaf(xc.y, f[7], a1[tt]);
            }
        }
    };
    const int nrows = tk_hi - tk_lo;
    if constexpr (NC == 1 && !is_one_ldg_rate<KA, H>()) {
        for (int r = 0; r < nrows; ++r, q += stride, kb += 16) {
            row_from_raw(load_raw<KA, H>(q, w0), kb);
        }
    } else {
        int r = 0;
        if (nrows & 1) {
            row_from_raw(load_raw<KA, H>(q, w0), kb);
            q += stride;
            kb += 16;
            r = 1;
        }
        for (; r < nrows; r += 2, q += 2 * stride, kb += 32) {
            const RawWords<KA, H> rw0 = load_raw<KA, H>(q, w0);
            const RawWords<KA, H> rw1 = load_raw<KA, H>(q + stride, w0);
            row_from_raw(rw0, kb);
            row_from_raw(rw1, kb + 16);
        }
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

// M=1 dense loop for the two-load rates (KA = 5, 6) under gemv_s_rate's
// 32-register budget. Same windows and FFMA order as decode_mac_nc1, with a
// smaller loop-carried set: w0 folds into the row pointer, one x offset doubles
// as the loop counter, and the donor shuffles take immediate lane distances.
// Only lane 0 starts on the last ring word, so only its second word wraps.
// KA=5's lane 31 gets its own word from shfl_down; its shift is 13, so its
// windows end inside the first two words and never read the third.
template <int KA>
__device__ __forceinline__ void run_dense_nc1_two_ldg(const uint32_t* __restrict__ tb, int tn, int tn_i,
                                                      int tk_lo, int tk_hi, const float* __restrict__ xs,
                                                      float& a0, float& a1) {
    static_assert(is_two_ldg_rate<KA, 0>(), "KA = 5 or 6 only");
    constexpr int NW = 8 * KA;
    constexpr int XROW = 4 * sgemv_xpad(1);
    const int t = static_cast<int>(threadIdx.x) & 31;
    const uint32_t stride = static_cast<uint32_t>(tn) * NW;
    const uint32_t* q = tb + static_cast<size_t>(tn_i) * NW
                           + static_cast<size_t>(tk_lo) * stride + lane_w0<KA, 0>(t);
    const int next = t == 0 ? 1 - NW : 1;
    const int o = lane_o<KA, 0>(t);
    const int end = (tk_hi - tk_lo) * XROW;
#pragma unroll 1
    for (int kb = (t & 3) * 4; kb < end; kb += XROW, q += stride) {
        uint32_t hi, lo;
        {
            const uint32_t r0 = __ldg(q);
            const uint32_t r1 = __ldg(q + next);
            uint32_t r2;
            if constexpr (KA == 5) r2 = __shfl_down_sync(0xffffffffu, (t & 3) == 1 ? r1 : r0, 1);
            else r2 = __shfl_xor_sync(0xffffffffu, r0, 1);
            hi = __funnelshift_l(r1, r0, o);
            lo = __funnelshift_l(r2, r1, o);
        }
        {
            const float2 xa = *reinterpret_cast<const float2*>(xs + kb);
            a0 = fmaf(xa.x, bs_to_f32(mul16_high(hi)), a0);
            a1 = fmaf(xa.x, bs_to_f32(mul16(win<4 * KA>(hi, lo))), a1);
            a0 = fmaf(xa.y, bs_to_f32(mul16(win<KA>(hi, lo))), a0);
            a1 = fmaf(xa.y, bs_to_f32(mul16(win<5 * KA>(hi, lo))), a1);
        }
        {
            const float2 xc = *reinterpret_cast<const float2*>(xs + kb + 2);
            a0 = fmaf(xc.x, bs_to_f32(mul16(win<2 * KA>(hi, lo))), a0);
            a1 = fmaf(xc.x, bs_to_f32(mul16(win<6 * KA>(hi, lo))), a1);
            a0 = fmaf(xc.y, bs_to_f32(mul16(win<3 * KA>(hi, lo))), a0);
            a1 = fmaf(xc.y, bs_to_f32(mul16(win<7 * KA>(hi, lo))), a1);
        }
    }
}

// Dense variant of the stream core: same decode and per-row FFMA order, but
// the weight and x pointers advance by the row stride instead of remultiplying
// the running row index, and each (row, m) block holds NC tokens' four x
// values contiguously so a token's values land in one 16-byte shared load.
template <int KA, int H, int NC, bool PREFETCH = true>
__device__ __forceinline__ void run_dense(const uint32_t* __restrict__ tb, int tn, int tn_i,
                                          int tk_lo, int tk_hi, const float* __restrict__ xs,
                                          int xstride, float (&a0)[NC], float (&a1)[NC]) {
    if constexpr (NC == 1 && is_two_ldg_rate<KA, H>()) {
        run_dense_nc1_two_ldg<KA>(tb, tn, tn_i, tk_lo, tk_hi, xs, a0[0], a1[0]);
        return;
    }
    constexpr int NW = 8 * KA + 4 * H;
    const int t = static_cast<int>(threadIdx.x) & 31;
    const int w0 = lane_w0<KA, H>(t);
    const uint32_t stride = static_cast<uint32_t>(tn) * NW;
    const uint32_t* q = tb + static_cast<size_t>(tn_i) * NW
                           + static_cast<size_t>(tk_lo) * stride;
    constexpr int XP = sgemv_xpad(NC);
    constexpr int XROW = 4 * XP;
    const float* xp = xs + (t & 3) * XP;
    const auto row_from_raw = [&](const RawWords<KA, H>& rw, const float* xrow) {
        if constexpr (NC == 1) {
            decode_mac_nc1<KA, H>(rw, t, xrow, xrow + 2, a0[0], a1[0]);
        } else {
            uint32_t pp[8];
            decode_pp<KA, H>(rw, t, pp);
            float f[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) f[j] = bs_to_f32(pp[j]);
#pragma unroll
            for (int tt = 0; tt < NC; ++tt) {
                const float4 xv = *reinterpret_cast<const float4*>(xrow + tt * 4);
                a0[tt] = fmaf(xv.x, f[0], a0[tt]);
                a1[tt] = fmaf(xv.x, f[4], a1[tt]);
                a0[tt] = fmaf(xv.y, f[1], a0[tt]);
                a1[tt] = fmaf(xv.y, f[5], a1[tt]);
                a0[tt] = fmaf(xv.z, f[2], a0[tt]);
                a1[tt] = fmaf(xv.z, f[6], a1[tt]);
                a0[tt] = fmaf(xv.w, f[3], a0[tt]);
                a1[tt] = fmaf(xv.w, f[7], a1[tt]);
            }
        }
    };
    int nrows = tk_hi - tk_lo;
    if constexpr (!PREFETCH || (NC == 1 && !is_one_ldg_rate<KA, H>())) {
        for (int r = 0; r < nrows; ++r, q += stride, xp += XROW) {
            row_from_raw(load_raw<KA, H>(q, w0), xp);
        }
    } else {
        if (nrows & 1) {
            row_from_raw(load_raw<KA, H>(q, w0), xp);
            q += stride;
            xp += XROW;
            --nrows;
        }
        for (int r = 0; r < nrows; r += 2, q += 2 * stride, xp += 2 * XROW) {
            const RawWords<KA, H> rw0 = load_raw<KA, H>(q, w0);
            const RawWords<KA, H> rw1 = load_raw<KA, H>(q + stride, w0);
            row_from_raw(rw0, xp);
            row_from_raw(rw1, xp + XROW);
        }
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
template <int NC, int KA, int H>
__device__ __forceinline__ void gemv_s_body(const uint32_t* __restrict__ trel,
                                              const float* __restrict__ xh,
                                              float* __restrict__ t,
                                              int tk, int tn, int ka, int halfk) {
    extern __shared__ __align__(16) float xs[];
    __shared__ float red[8 * NC];
    if constexpr (NC == 1) {
        const int n = tn * 16;
        const int tkc = (tk + gridDim.y - 1) / gridDim.y;
        const int tk_lo = blockIdx.y * tkc;
        const int tk_hi = min(tk_lo + tkc, tk);
        const int kk = ka * 2 + halfk;
        const int e_lo = tk_lo * 16, e_hi = tk_hi * 16;
        // prologue: stage this block's k range permuted into lane-group float4
        // order (zero bank conflicts on both store and LDS.128 read) and reduce sum(x).
    #pragma unroll
        for (int tt = 0; tt < NC; ++tt) {
            float s = 0.f;
            float* dst = xs + tt * (e_hi - e_lo);
            const float* src = xh + static_cast<size_t>(tt) * tk * 16;
            for (int e = e_lo + static_cast<int>(threadIdx.x); e < e_hi; e += 256) {
                const float v = __ldg(src + e);
                s += v;
                const int rel = e - e_lo;
                const int r = rel & 15;
                const int slot = ((r & 7) >> 1) * 4 + (r & 1) + ((r & 8) ? 2 : 0);
                dst[(rel & ~15) + slot] = v;
            }
    #pragma unroll
            for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if ((threadIdx.x & 31) == 0) red[(threadIdx.x >> 5) * NC + tt] = s;
        }
        __syncthreads();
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
                run_dense<KA, H, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, 0, a0, a1);
            } else switch (kk) {
                case 3: run_dense<1, 1, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, 0, a0, a1); break;
                case 4: run_dense<2, 0, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, 0, a0, a1); break;
                case 5: run_dense<2, 1, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, 0, a0, a1); break;
                case 6: run_dense<3, 0, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, 0, a0, a1); break;
                case 7: run_dense<3, 1, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, 0, a0, a1); break;
                case 8: run_dense<4, 0, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, 0, a0, a1); break;
                case 10: run_dense<5, 0, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, 0, a0, a1); break;
                case 12: run_dense<6, 0, NC>(trel, tn, tn_i, tk_lo, tk_hi, xs, 0, a0, a1); break;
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
        if (live && (lane & 3) == 0) {
            float kinv, koff;
            affine_consts(kinv, koff);
            float* dst = &t[static_cast<size_t>(blockIdx.y) * NC * n
                            + static_cast<size_t>(tn_i) * 16 + static_cast<size_t>(lane >> 2)];
    #pragma unroll
            for (int tt = 0; tt < NC; ++tt) {
                // red[] is final after the prologue barrier; summing it here
                // keeps the block sum out of the decode loop's live set.
                float sx = 0.f;
    #pragma unroll
                for (int i = 0; i < 8; ++i) sx += red[i * NC + tt];
                dst[static_cast<size_t>(tt) * n] = fmaf(kinv, a0[tt], koff * sx);
                dst[static_cast<size_t>(tt) * n + 8] = fmaf(kinv, a1[tt], koff * sx);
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
        constexpr int CH = (KA == 6 ? 32 : 64);
        constexpr int NK = CH / 16;
        const size_t x_plane_stride = static_cast<size_t>(tk) * 16;
        if (tk_hi > tk_lo) {
            for (int c = tk_lo; c < tk_hi; c += CH) {
                const int rows = min(CH, tk_hi - c);
    #pragma unroll
                for (int k = 0; k < NK; ++k) {
                    if (tid + k * 256 < rows * 16) {
                        const int e = c * 16 + tid + k * 256;
                        const int xo = xbase + k * 64 * XP;
                        const float* xsrc = xh + e;
    #pragma unroll
                        for (int tt = 0; tt < NC; ++tt) {
                            const float v = __ldg(xsrc + static_cast<size_t>(tt) * x_plane_stride);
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
                        run_dense<KA, H, NC, true>(trel, tn, tn_i, c, c + rows, xs, 0, a0, a1);
                    } else switch (kk) {
                        case 3: run_dense<1, 1, NC, (NC < 5)>(trel, tn, tn_i, c, c + rows, xs, 0, a0, a1); break;
                        case 4: run_dense<2, 0, NC, (NC < 5)>(trel, tn, tn_i, c, c + rows, xs, 0, a0, a1); break;
                        case 5: run_dense<2, 1, NC, (NC < 5)>(trel, tn, tn_i, c, c + rows, xs, 0, a0, a1); break;
                        case 6: run_dense<3, 0, NC, (NC < 5)>(trel, tn, tn_i, c, c + rows, xs, 0, a0, a1); break;
                        case 7: run_dense<3, 1, NC, (NC < 5)>(trel, tn, tn_i, c, c + rows, xs, 0, a0, a1); break;
                        case 8: run_dense<4, 0, NC, (NC < 5)>(trel, tn, tn_i, c, c + rows, xs, 0, a0, a1); break;
                        case 10: run_dense<5, 0, NC, (NC < 5)>(trel, tn, tn_i, c, c + rows, xs, 0, a0, a1); break;
                        case 12: run_dense<6, 0, NC, (NC < 5)>(trel, tn, tn_i, c, c + rows, xs, 0, a0, a1); break;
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
        if (live && (lane & 3) == 0) {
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

template <int NC>
__global__ void __launch_bounds__(256, NC == 1 ? 5 : 4) gemv_s(const uint32_t* trel, const float* xh, float* t,
                                                 int tk, int tn, int ka, int halfk) {
    gemv_s_body<NC, 0, 0>(trel, xh, t, tk, tn, ka, halfk);
}

template <int NC, int KA, int H>
__global__ void __launch_bounds__(256, NC == 1 ? 8 : 4) gemv_s_rate(const uint32_t* trel, const float* xh, float* t,
                                                      int tk, int tn) {
    gemv_s_body<NC, KA, H>(trel, xh, t, tk, tn, KA, H);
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
    const int ch = (ka == 6 && halfk == 0) ? 32 : 64;
    const int rows = tkc < ch ? tkc : ch;
    return static_cast<size_t>(rows) * 16 * sgemv_xpad(nc);
}

template <int NC>
inline void launch_strict(const uint32_t* trel, const float* xh, float* t,
                          int tk, int tn, int ka, int halfk, dim3 grid,
                          cudaStream_t st) {
    const size_t bytes = sgemv_dense_smem_bytes(NC, ka, halfk, tk, grid.y);
    // Keep dense_rate_index() limited to 0..4 so cubin/exl3_q4_cubin.cu's
    // fixed gemv_rate[5][5] table never indexes out of bounds; dispatch
    // half-bit specializations here for the runtime-linked kernels.
    switch (dense_rate_index(ka, halfk)) {
        case 0: gemv_s_rate<NC, 2, 0><<<grid, 256, bytes, st>>>(trel, xh, t, tk, tn); break;
        case 1: gemv_s_rate<NC, 3, 0><<<grid, 256, bytes, st>>>(trel, xh, t, tk, tn); break;
        case 2: gemv_s_rate<NC, 4, 0><<<grid, 256, bytes, st>>>(trel, xh, t, tk, tn); break;
        case 3: gemv_s_rate<NC, 5, 0><<<grid, 256, bytes, st>>>(trel, xh, t, tk, tn); break;
        case 4: gemv_s_rate<NC, 6, 0><<<grid, 256, bytes, st>>>(trel, xh, t, tk, tn); break;
        default:
            if (halfk == 1) {
                switch (ka) {
                    case 1: gemv_s_rate<NC, 1, 1><<<grid, 256, bytes, st>>>(trel, xh, t, tk, tn); return;
                    case 2: gemv_s_rate<NC, 2, 1><<<grid, 256, bytes, st>>>(trel, xh, t, tk, tn); return;
                    case 3: gemv_s_rate<NC, 3, 1><<<grid, 256, bytes, st>>>(trel, xh, t, tk, tn); return;
                    case 4: gemv_s_rate<NC, 4, 1><<<grid, 256, bytes, st>>>(trel, xh, t, tk, tn); return;
                    default: break;
                }
            }
            gemv_s<NC><<<grid, 256, bytes, st>>>(trel, xh, t, tk, tn, ka, halfk);
            break;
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
