// Master 2127b21's exact stream-decode MoE gemv + the CH2 nopless driver
// module runtime, verbatim from kernels.cu, compiled by nvcc for the
// build-time SASS patcher (ch2/build_nopless.py). V0.2's clang pipeline
// cannot produce the XMAD.PSL loop shapes the patcher's structural checks
// expect; this TU exists only to host the patched-cubin source of truth.
//
// Entry points added for V0.2 (bottom of file): inkwell_moe_ch2_init and
// inkwell_moe_ch2_launch.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

// master: ink_bytesum_u32 (dp4a byte-sum, exl3_common.cuh form)
__device__ __forceinline__ uint32_t ink_bytesum_u32(uint32_t p, uint32_t add) {
    uint32_t r;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(p), "r"(0x01010101u), "r"(add));
    return r;
}

// stream-decode helpers shared with the MoE kernel (defined near inkwell_exl3_gemv_moe_s)
__device__ __forceinline__ uint32_t sgemv_mul16(uint32_t w);
template <int D> __device__ __forceinline__ uint32_t sgemv_win(uint32_t hi, uint32_t lo);
template <int KA, int H>
__device__ __forceinline__ void sgemv_run(const uint32_t* __restrict__ tb, int tn, int tn_i,
                                          int tk_lo, int tk_hi, const float* __restrict__ xs,
                                          float& a0, float& a1);
template <int KA, int H>
__device__ __forceinline__ void sgemv_run_x2(const uint32_t* __restrict__ tb, int tn, int tn_i,
                                             int tk_lo, int tk_hi,
                                             const float* __restrict__ xs0,
                                             const float* __restrict__ xs1,
                                             float& a00, float& a01,
                                             float& a10, float& a11);

// ---- M=16-paired "C0c" core (port of opt/kbench/exl3_math2 r2::gemv_m16 MODE 0) ----
// 16 lanes per tile (sub = threadIdx.x & 15), 2-way in-block tk split
// (part = threadIdx.x >> 7), exact FP32 I2F: acc += x * (bytesum(h*C) - 510),
// out = KINV*acc + (KOFF + 510*KINV)*sx.
// The round-2 L1 ring rotation (rot bit q == raw bit (q + KA - 16) mod R) is
// folded into the lane bit offset, so trellis words on disk/device are NOT
// transformed and every other reader (ntok, dp4a, v2, dbg) stays valid.
// Killswitch: INKWELL_NO_PW16 -> launchers pass pw16=0 (shipped core).
#define PW16_CENT 0xFFFFFE02u   // -510: zero-centered bytesum bias
#define PW16_KOFFC -0.0018157958984375f  // KOFF + 510*KINV
// CM must reach the MAC asm from an opaque (device-memory) source or ptxas
// refolds h*0x83DCD12D into the slower 4-XMAD form (r2 "CM trick").
__device__ uint32_t ink_pw16_cm = 0x83DCD12Du;
__device__ __forceinline__ uint32_t pw16_h0(uint32_t U, uint32_t cm) {
    uint32_t t, p;
    asm("{\n\t.reg .u16 lo, hi, cl, ch;\n\tmov.b32 {lo, hi}, %1;\n\tmov.b32 {cl, ch}, %2;\n\tmul.wide.u16 %0, lo, cl;\n\t}"
        : "=r"(t) : "r"(U), "r"(cm));
    asm("{\n\t.reg .u16 lo, hi, cl, ch;\n\t.reg .u32 q;\n\tmov.b32 {lo, hi}, %1;\n\tmov.b32 {cl, ch}, %2;\n\t"
        "mul.wide.u16 q, lo, ch;\n\tmad.lo.u32 %0, q, 65536, %3;\n\t}"
        : "=r"(p) : "r"(U), "r"(cm), "r"(t));
    return p;
}
__device__ __forceinline__ uint32_t pw16_h1(uint32_t U, uint32_t cm) {
    uint32_t t, p;
    asm("{\n\t.reg .u16 lo, hi, cl, ch;\n\tmov.b32 {lo, hi}, %1;\n\tmov.b32 {cl, ch}, %2;\n\tmul.wide.u16 %0, hi, cl;\n\t}"
        : "=r"(t) : "r"(U), "r"(cm));
    asm("{\n\t.reg .u16 lo, hi, cl, ch;\n\t.reg .u32 q;\n\tmov.b32 {lo, hi}, %1;\n\tmov.b32 {cl, ch}, %2;\n\t"
        "mul.wide.u16 q, hi, ch;\n\tmad.lo.u32 %0, q, 65536, %3;\n\t}"
        : "=r"(p) : "r"(U), "r"(cm), "r"(t));
    return p;
}
__device__ __forceinline__ void pw16_pair(uint32_t U, float x1, float x0,
                                          float& a1, float& a0, uint32_t cm) {
    a1 = fmaf(x1, (float)(int)ink_bytesum_u32(pw16_h1(U, cm), PW16_CENT), a1);
    a0 = fmaf(x0, (float)(int)ink_bytesum_u32(pw16_h0(U, cm), PW16_CENT), a0);
}
template <int KA, int H>
__device__ __forceinline__ void pw16_run(const uint32_t* __restrict__ tb, int tn, int tn_i,
                                         int a_lo, int a_hi, const float* __restrict__ xs,
                                         float& a0, float& a1) {
    constexpr int NW = 8 * KA + 4 * H;
    const int sub = threadIdx.x & 15;
    const int hx_f = (sub & 1) ? 8 : 0;
    const uint32_t cm = ink_pw16_cm;
    if constexpr (KA == 2 && H == 0) {
        // rot word w = fsl(src[w], src[w-1], 18); lane sub needs rot sub & sub+1.
        // src[sub-1] is lane sub-1's S0 -> SHFL instead of a third LDG (LSU-bound).
        const size_t stride = (size_t)tn * 16;
        const uint32_t* p0 = tb + ((size_t)a_lo * tn + tn_i) * 16 + sub;
        const uint32_t* p1 = tb + ((size_t)a_lo * tn + tn_i) * 16 + ((sub + 1) & 15);
        const int prv = (threadIdx.x & 16) | ((sub + 15) & 15);   // lane sub-1 in own tile group
        const uint32_t tmask = 0xffffu << (threadIdx.x & 16);
#pragma unroll 2
        for (int a = a_lo; a < a_hi; ++a, p0 += stride, p1 += stride) {
            const uint32_t S0 = __ldg(p0), S1 = __ldg(p1);
            const uint32_t Sm = __shfl_sync(tmask, S0, prv);
            const uint32_t W0 = __funnelshift_l(S0, Sm, 18);
            const uint32_t W1 = __funnelshift_l(S1, S0, 18);
            const float4 xA = *(const float4*)&xs[a * 16 + hx_f + 0];
            const float4 xB = *(const float4*)&xs[a * 16 + hx_f + 4];
            pw16_pair(W0,                          xA.x, xA.z, a0, a0, cm);
            pw16_pair(__funnelshift_l(W1, W0, 2), xA.y, xA.w, a0, a0, cm);
            pw16_pair(__funnelshift_l(W1, W0, 4), xB.x, xB.z, a0, a0, cm);
            pw16_pair(__funnelshift_l(W1, W0, 6), xB.y, xB.w, a0, a0, cm);
            pw16_pair(__funnelshift_l(W1, W0, 8), xA.x, xA.z, a1, a1, cm);
            pw16_pair(__funnelshift_l(W1, W0,10), xA.y, xA.w, a1, a1, cm);
            pw16_pair(__funnelshift_l(W1, W0,12), xB.x, xB.z, a1, a1, cm);
            pw16_pair(__funnelshift_l(W1, W0,14), xB.y, xB.w, a1, a1, cm);
        }
        return;
    }
    if constexpr (KA == 4 && H == 0) {
        // rot word w = fsl(src[w], src[w-1], 20); lane sub needs rot 2sub..2sub+2.
        // src[2sub-1] is lane sub-1's S1 -> SHFL; 3 LDG like the rotated-ring version.
        const size_t stride = (size_t)tn * 32;
        const uint32_t* p0 = tb + ((size_t)a_lo * tn + tn_i) * 32 + ((2 * sub) & 31);
        const uint32_t* p1 = tb + ((size_t)a_lo * tn + tn_i) * 32 + ((2 * sub + 1) & 31);
        const uint32_t* p2 = tb + ((size_t)a_lo * tn + tn_i) * 32 + ((2 * sub + 2) & 31);
        const int prv = (threadIdx.x & 16) | ((sub + 15) & 15);
        const uint32_t tmask = 0xffffu << (threadIdx.x & 16);
        auto do_mac = [&](int j, uint32_t U, bool h1, const float* xv) {
            const int s = j >> 3, k = j & 7;
            const int r_loc = ((k & 2) ? 4 : 0) + 2 * s + (k & 1);
            float& acc = (k & 4) ? a1 : a0;
            const uint32_t p = h1 ? pw16_h1(U, cm) : pw16_h0(U, cm);
            acc = fmaf(xv[r_loc], (float)(int)ink_bytesum_u32(p, PW16_CENT), acc);
        };
#pragma unroll 1
        for (int a = a_lo; a < a_hi; ++a, p0 += stride, p1 += stride, p2 += stride) {
            const uint32_t S0 = __ldg(p0), S1 = __ldg(p1), S2 = __ldg(p2);
            const uint32_t Sm = __shfl_sync(tmask, S1, prv);
            const uint32_t W[3] = {
                __funnelshift_l(S0, Sm, 20), __funnelshift_l(S1, S0, 20), __funnelshift_l(S2, S1, 20)};
            const float4 xA = *(const float4*)&xs[a * 16 + hx_f + 0];
            const float4 xB = *(const float4*)&xs[a * 16 + hx_f + 4];
            const float xv[8] = {xA.x, xA.y, xA.z, xA.w, xB.x, xB.y, xB.z, xB.w};
            do_mac(0,  W[0], true, xv); do_mac(4,  W[0], false, xv);
            do_mac(8,  W[1], true, xv); do_mac(12, W[1], false, xv);
            { uint32_t U = __funnelshift_l(W[1], W[0],  4); do_mac(1, U, true, xv); do_mac(5, U, false, xv); }
            { uint32_t U = __funnelshift_l(W[1], W[0],  8); do_mac(2, U, true, xv); do_mac(6, U, false, xv); }
            { uint32_t U = __funnelshift_l(W[1], W[0], 12); do_mac(3, U, true, xv); do_mac(7, U, false, xv); }
            { uint32_t U = __funnelshift_l(W[2], W[1],  4); do_mac(9, U, true, xv); do_mac(13,U, false, xv); }
            { uint32_t U = __funnelshift_l(W[2], W[1],  8); do_mac(10,U, true, xv); do_mac(14,U, false, xv); }
            { uint32_t U = __funnelshift_l(W[2], W[1], 12); do_mac(11,U, true, xv); do_mac(15,U, false, xv); }
        }
        return;
    }
    // generic K: lane base in raw bits = rot base + KA - 16 (mod R)
    int base_bit = sub * (16 * KA + 8 * H) + KA - 16;
    if (base_bit < 0) base_bit += 32 * NW;
    const int w0 = base_bit >> 5, o = base_bit & 31;
    constexpr int MAX_SPAN = 15 * KA + 8 * H + 16;
    constexpr int NA = (MAX_SPAN + 31) / 32;
    const uint32_t stride_b = (uint32_t)(tn * NW * 4);
    const char* qb = (const char*)(tb + ((size_t)a_lo * tn + tn_i) * NW);
    int wi[NA + 1];
#pragma unroll
    for (int m = 0; m <= NA; ++m) { int t = w0 + m; wi[m] = (t >= NW) ? (t - NW) : t; }
#pragma unroll 1
    for (int a = a_lo; a < a_hi; ++a, qb += stride_b) {
        const uint32_t* ptr = (const uint32_t*)qb;
        uint32_t W[NA];
        {
            uint32_t rprev = __ldg(ptr + wi[0]);
#pragma unroll
            for (int m = 0; m < NA; ++m) {
                const uint32_t rcur = __ldg(ptr + wi[m + 1]);
                W[m] = __funnelshift_l(rcur, rprev, o);
                rprev = rcur;
            }
        }
        const float4 xA = *(const float4*)&xs[a * 16 + hx_f + 0];
        const float4 xB = *(const float4*)&xs[a * 16 + hx_f + 4];
        const float xv[8] = {xA.x, xA.y, xA.z, xA.w, xB.x, xB.y, xB.z, xB.w};
        auto get_u = [&](int d) -> uint32_t {
            const int i = d >> 5, bi = d & 31;
            if (bi == 0) return W[i];
            if (bi <= 16) return W[i] << bi;
            return __funnelshift_l(W[i + 1], W[i], bi);
        };
        auto do_mac_j = [&](int j, uint32_t U, bool h1, float& t0, float& t1) {
            const int s = j >> 3, k = j & 7;
            const int r_loc = ((k & 2) ? 4 : 0) + 2 * s + (k & 1);
            float& acc = (k & 4) ? t1 : t0;
            const uint32_t p = h1 ? pw16_h1(U, cm) : pw16_h0(U, cm);
            acc = fmaf(xv[r_loc], (float)(int)ink_bytesum_u32(p, PW16_CENT), acc);
        };
        if constexpr (KA == 4 && H == 0) {
            do_mac_j(0,  W[0], true, a0, a1); do_mac_j(4,  W[0], false, a0, a1);
            do_mac_j(8,  W[1], true, a0, a1); do_mac_j(12, W[1], false, a0, a1);
            { uint32_t U = __funnelshift_l(W[1], W[0],  4); do_mac_j(1, U, true, a0, a1); do_mac_j(5, U, false, a0, a1); }
            { uint32_t U = __funnelshift_l(W[1], W[0],  8); do_mac_j(2, U, true, a0, a1); do_mac_j(6, U, false, a0, a1); }
            { uint32_t U = __funnelshift_l(W[1], W[0], 12); do_mac_j(3, U, true, a0, a1); do_mac_j(7, U, false, a0, a1); }
            { uint32_t U = __funnelshift_l(W[2], W[1],  4); do_mac_j(9, U, true, a0, a1); do_mac_j(13,U, false, a0, a1); }
            { uint32_t U = __funnelshift_l(W[2], W[1],  8); do_mac_j(10,U, true, a0, a1); do_mac_j(14,U, false, a0, a1); }
            { uint32_t U = __funnelshift_l(W[2], W[1], 12); do_mac_j(11,U, true, a0, a1); do_mac_j(15,U, false, a0, a1); }
        } else if constexpr (KA == 1 && H == 1) {
            do_mac_j(0, W[0], true, a0, a1);
            { uint32_t U = __funnelshift_l(W[1], W[0], 2); do_mac_j(1, U, true, a0, a1); do_mac_j(12, U, false, a0, a1); do_mac_j(2, U + U, true, a0, a1); }
            { uint32_t U = __funnelshift_l(W[1], W[0], 5); do_mac_j(3, U, true, a0, a1); do_mac_j(14, U, false, a0, a1); do_mac_j(4, U + U, true, a0, a1); }
            { uint32_t U = __funnelshift_l(W[1], W[0], 8); do_mac_j(5, U, true, a0, a1); do_mac_j(6, U + U, true, a0, a1); }
            { uint32_t U = __funnelshift_l(W[1], W[0],11); do_mac_j(7, U, true, a0, a1); do_mac_j(8, U + U, true, a0, a1); }
            { uint32_t U = __funnelshift_l(W[1], W[0],14); do_mac_j(9, U, true, a0, a1); do_mac_j(10,U + U, true, a0, a1); }
            do_mac_j(11, __funnelshift_l(W[1], W[0], 17), true, a0, a1);
            do_mac_j(13, __funnelshift_l(W[1], W[0], 20), true, a0, a1);
            do_mac_j(15, __funnelshift_l(W[1], W[0], 23), true, a0, a1);
        } else if constexpr (KA == 2 && H == 1) {
            do_mac_j(0, W[0], true, a0, a1);
            { uint32_t U = __funnelshift_l(W[1], W[0],  2); do_mac_j(7,  U, false, a0, a1); do_mac_j(1, U + U, true, a0, a1); }
            { uint32_t U = __funnelshift_l(W[1], W[0],  4); do_mac_j(8,  U, false, a0, a1); do_mac_j(2, U + U, true, a0, a1); }
            { uint32_t U = __funnelshift_l(W[1], W[0],  7); do_mac_j(9,  U, false, a0, a1); do_mac_j(3, U + U, true, a0, a1); }
            { uint32_t U = __funnelshift_l(W[1], W[0],  9); do_mac_j(10, U, false, a0, a1); do_mac_j(4, U + U, true, a0, a1); }
            { uint32_t U = __funnelshift_l(W[1], W[0], 12); do_mac_j(11, U, false, a0, a1); do_mac_j(5, U + U, true, a0, a1); }
            { uint32_t U = __funnelshift_l(W[1], W[0], 14); do_mac_j(12, U, false, a0, a1); do_mac_j(6, U + U, true, a0, a1); }
            do_mac_j(13, W[1] + W[1], true, a0, a1);
            do_mac_j(14, W[1] << 3, true, a0, a1);
            do_mac_j(15, W[1] << 6, true, a0, a1);
        } else if constexpr (KA == 3 && H == 0) {
            do_mac_j(0, W[0], true, a0, a1);
            { uint32_t U = __funnelshift_l(W[1], W[0],  2); do_mac_j(6,  U, false, a0, a1); do_mac_j(1, U + U, true, a0, a1); }
            { uint32_t U = __funnelshift_l(W[1], W[0],  5); do_mac_j(7,  U, false, a0, a1); do_mac_j(2, U + U, true, a0, a1); }
            { uint32_t U = __funnelshift_l(W[1], W[0],  8); do_mac_j(8,  U, false, a0, a1); do_mac_j(3, U + U, true, a0, a1); }
            { uint32_t U = __funnelshift_l(W[1], W[0], 11); do_mac_j(9,  U, false, a0, a1); do_mac_j(4, U + U, true, a0, a1); }
            { uint32_t U = __funnelshift_l(W[1], W[0], 14); do_mac_j(10, U, false, a0, a1); do_mac_j(5, U + U, true, a0, a1); }
            do_mac_j(11, W[1] + W[1], true, a0, a1);
            do_mac_j(12, W[1] << 4, true, a0, a1);
            do_mac_j(13, W[1] << 7, true, a0, a1);
            do_mac_j(14, W[1] << 10, true, a0, a1);
            do_mac_j(15, W[1] << 13, true, a0, a1);
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int D = j * KA + H * ((j + 1) >> 1);
                if ((D & 15) == 0) do_mac_j(j, W[D >> 5], (D & 16) == 0, a0, a1);
                else do_mac_j(j, get_u(D), true, a0, a1);
            }
        }
    }
}

// pw16 per-block epilogue: xor-merge even/odd lane pairs, cross-part reduce
// through `red` (must point at scratch smem >= 128 floats; caller guarantees all
// reads of it are done), then `writer` lanes (part 0, even sub, live tile) hold
// final a0/a1 for output columns tn_i*16 + (sub>>1) [+8].
__device__ __forceinline__ void pw16_reduce(int part, int t_in_blk, int sub, bool live,
                                            float* red, float& a0, float& a1) {
    a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
    __syncthreads();
    if (part == 1 && (sub & 1) == 0 && live) {
        red[t_in_blk * 16 + (sub >> 1)] = a0;
        red[t_in_blk * 16 + (sub >> 1) + 8] = a1;
    }
    __syncthreads();
    if (part == 0 && (sub & 1) == 0 && live) {
        a0 += red[t_in_blk * 16 + (sub >> 1)];
        a1 += red[t_in_blk * 16 + (sub >> 1) + 8];
    }
}

// compile-time enable mask: bit (ka*2+hk) -> use pw16 for that K
#ifndef PW16_KMASK
#define PW16_KMASK ((1 << 4) | (1 << 5) | (1 << 6) | (1 << 8))   // K=2.0/2.5/3.0/4.0 (per-K kbench)
#endif
// opt-in INKWELL_PW16=1 (default off: 16-pair A/B 11/16, below the 12/16 bar)
static inline int ink_pw16_mask() {
    static int m = -1;
    if (m < 0) m = (getenv("INKWELL_PW16") && !getenv("INKWELL_NO_PW16")) ? PW16_KMASK : 0;   // default OFF until E2E A/B passes
    return m;
}
// ---- "stream-decode" MoE gemv (port of kbench sg::gemv_moe_s, MAC=0 f32 exact) ----
// One warp owns one 16x16 tile column (tn) and walks tk. Lane t owns ring
// positions 8t..8t+7: 8 CONSECUTIVE windows -> compile-time bit offsets
// (j*KA + H*((j+1)>>1)). Per tile: 3 __ldg words straight from global, 2 SHF
// align into a 64-bit register stream, then 1 SHF + XMAD-mul16 + IDP/I2F/FFMA
// per window. No smem ring, no __syncthreads in the loop; Σx over the block's
// k-range is precomputed in the prologue. Same affine out as inkwell_exl3_gemv_moe.
__device__ __forceinline__ uint32_t ch2_mul16_lo(uint32_t U) {
    uint32_t r;
#ifdef CH2_UNPATCHED_NVCC
    asm("{\n\t.reg .u16 lo, hi;\n\t.reg .u32 t, h;\n\t"
        "mov.b32 {lo, hi}, %1;\n\t"
        "mul.wide.u16 t, lo, 0xd12d;\n\t"
        "mul.wide.u16 h, lo, 0x83dc;\n\t"
        "shf.l.wrap.b32 h, 0, h, 16;\n\t"
        "add.u32 %0, h, t;\n\t}"
        : "=r"(r) : "r"(U));
#else
    asm("{\n\t.reg .u16 lo, hi;\n\t.reg .u32 t, p;\n\tmov.b32 {lo, hi}, %1;\n\tmul.wide.u16 t, lo, 0xd12d;\n\tmul.wide.u16 p, lo, 0x83dc;\n\tmov.b32 p, {0, p};\n\tadd.u32 %0, p, t;\n\t}"
        : "=r"(r) : "r"(U));
#endif
    return r;
}
__device__ __forceinline__ uint32_t sgemv_mul16(uint32_t w) {   // (w & 0xffff) * 0x83DCD12D mod 2^32
    return ch2_mul16_lo(w);
}
// window j (16 bits, MSB-first) out of the 64-bit stream hi:lo; offset compile-time
template <int D> __device__ __forceinline__ uint32_t sgemv_win(uint32_t hi, uint32_t lo) {
    if constexpr (D <= 16) return hi >> (16 - D);
    else return __funnelshift_r(lo, hi, 48 - D);
}
// Same stream position aligned to the TOP 16 bits. The low half is don't-care:
// the patched CH2 product consumes only XMAD's selected high half.
template <int D> __device__ __forceinline__ uint32_t ch2_view(uint32_t hi, uint32_t lo) {
    if constexpr (D == 0) return hi;
    else if constexpr (D < 32) return __funnelshift_l(lo, hi, D);
    else if constexpr (D == 32) return lo;
    else return lo << (D - 32);
}
#ifdef CH2_UNPATCHED_NVCC
// Unpatched NVCC fallback (when CuAssembler is unavailable): exact high-half
// 16x16 multiply via 2 XMAD + wrapped shift-add (LEA.HI), bit-exact without
// SASS patching.
__device__ __forceinline__ uint32_t ch2_mul16_hi(uint32_t U) {
    uint32_t p;
    asm("{\n\t.reg .u16 lo, w;\n\t.reg .u32 t, h;\n\t"
        "mov.b32 {lo, w}, %1;\n\t"
        "mul.wide.u16 t, w, 0xd12d;\n\t"
        "mul.wide.u16 h, w, 0x83dc;\n\t"
        "shf.l.wrap.b32 h, 0, h, 16;\n\t"
        "add.u32 %0, h, t;\n\t}"
        : "=r"(p) : "r"(U));
    return p;
}
#else
// ptxas cannot select the high-half XMAD.PSL form directly. It emits the full
// low+high decomposition of U*0x83dc; the build-time SASS patcher retires the
// low-half XMAD, leaving exactly ((U.H1*0x83dc)<<16) + U.H1*0xd12d.
__device__ __forceinline__ uint32_t ch2_mul16_hi(uint32_t U) {
    uint32_t t;
    asm("{\n\t.reg .u16 lo, hi;\n\tmov.b32 {lo, hi}, %1;\n\tmul.wide.u16 %0, hi, 0xd12d;\n\t}"
        : "=r"(t) : "r"(U));
    return U * 0x83dcu + t;
}
#endif
__device__ __forceinline__ float ch2_bs_f32(uint32_t p) {
#ifdef CH2_USE_MAGIC_FADD
    const uint32_t bits = ink_bytesum_u32(p, 0x4B000000u);
    return __uint_as_float(bits) - 8388608.f;
#else
    // Same exact integer s, but uses the otherwise idle conversion pipe.
    // On sm_61 the magic-FADD form competes for the saturated main ALU pipe.
    return (float)(int)ink_bytesum_u32(p, 0u);
#endif
}
template <int KA, int H>
__device__ __forceinline__ int ch2_generic_donor(int t, int step) {
    int d;
    if constexpr (KA == 2 && H == 1) {
        const int r = t & 7;
        d = (step == 1) ? 1 + ((r == 1) | (r == 4) | (r == 6))
                        : 3 - ((r == 2) | (r == 7)) + (r == 4);
    } else if constexpr (KA == 3 && H == 0) {
        const int r = t & 3;
        d = (step == 1) ? 1 + (r == 2)
                        : 2 + ((r == 1) | (r == 2));
    } else if constexpr (KA == 3 && H == 1) {
        const int r = t & 7;
        d = (step == 1) ? 1 + (r == 4)
                        : 2 + ((r == 3) | (r == 4));
    } else {
        d = step;
    }
    return (t + d) & 31;
}
template <int KA, int H, int TN, bool DIRECT = false>
__device__ __forceinline__ void ch2_run_impl(const uint32_t* __restrict__ tb, int tn, int tn_i,
                                             int tk_lo, int tk_hi, const float* __restrict__ xs,
                                             float& a0, float& a1) {
    constexpr int NW = 8 * KA + 4 * H;
    const int t = threadIdx.x & 31;
    const int R = 32 * NW;
    int B = (H ? (8 * t + 1) * KA + ((8 * t + 1) >> 1) : (8 * t + 1) * KA) - 16;
    if (B < 0) B += R;
    const int w0 = B >> 5, o = B & 31;
    const int w1 = (w0 + 1 == NW) ? 0 : w0 + 1;
    const int w2 = (w1 + 1 == NW) ? 0 : w1 + 1;
    const size_t stride = (size_t)(TN ? TN : tn) * NW;
    const uint32_t* p = tb + (size_t)tn_i * NW;
#define SG_D(j) ((j) * KA + H * (((j) + 1) >> 1))
#define CH2_ACCUM8() do { \
        const float4 xv = *(const float4*)&xs[kb]; \
        float f[8]; \
        _Pragma("unroll") \
        for (int j = 0; j < 8; ++j) f[j] = ch2_bs_f32(pp[j]); \
        a0 = fmaf(xv.x, f[0], a0); a0 = fmaf(xv.y, f[1], a0); a0 = fmaf(xv.z, f[2], a0); a0 = fmaf(xv.w, f[3], a0); \
        a1 = fmaf(xv.x, f[4], a1); a1 = fmaf(xv.y, f[5], a1); a1 = fmaf(xv.z, f[6], a1); a1 = fmaf(xv.w, f[7], a1); \
    } while (0)
    constexpr bool TOP32 = (7 * KA + 4 * H) < 16;
    if constexpr (TOP32) {
        if constexpr (KA == 2 && H == 0) {
            const int shfl_w1 = (t + 2) & 31;
            // One lane-varying byte permute carries both byte-aligned windows:
            // j=3 in the high half and j=7 in the low half (o=2: W0 bytes 2,1|1,0;
            // o=18: W1/W0 bytes 7,0|7,6).  This is the Challenge-3b K2 pairing.
            const uint32_t sel37 = (o == 2) ? 0x2110u : 0x0776u;
            const uint32_t* rp0 = p + (size_t)tk_lo * stride + w0;
            const uint32_t* rp1 = p + (size_t)tk_lo * stride + w1;
#pragma unroll 4
            for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride, rp1 += stride) {
                const int kb = a * 16 + (t & 3) * 4;
                const uint32_t W0 = TN ? __ldg(rp0) : __ldg(p + (size_t)a * stride + w0);
                const uint32_t W1 = DIRECT ? __ldg(rp1) : __shfl_sync(0xffffffffu, W0, shfl_w1);
                const uint32_t hi = __funnelshift_l(W1, W0, o);
                uint32_t pp[8];
                const uint32_t p37 = __byte_perm(W0, W1, sel37);
                pp[0] = ch2_mul16_hi(hi); pp[1] = ch2_mul16_hi(__funnelshift_l(hi, hi, SG_D(1)));
                pp[2] = ch2_mul16_hi(__funnelshift_l(hi, hi, SG_D(2))); pp[3] = ch2_mul16_hi(p37);
                pp[4] = ch2_mul16_hi(__funnelshift_l(hi, hi, SG_D(4))); pp[5] = ch2_mul16_hi(__funnelshift_l(hi, hi, SG_D(5)));
                pp[6] = ch2_mul16_hi(__funnelshift_l(hi, hi, SG_D(6))); pp[7] = ch2_mul16_lo(p37);
                CH2_ACCUM8();
            }
        } else {
            const int shfl_w1 = ((t & 7) == 1 ? t + 1 : t + 3) & 31;
            const uint32_t* rp0 = p + (size_t)tk_lo * stride + w0;
            const uint32_t* rp1 = p + (size_t)tk_lo * stride + w1;
#pragma unroll 4
            for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride, rp1 += stride) {
                const int kb = a * 16 + (t & 3) * 4;
                const uint32_t W0 = TN ? __ldg(rp0) : __ldg(p + (size_t)a * stride + w0);
                const uint32_t W1 = DIRECT ? __ldg(rp1) : __shfl_sync(0xffffffffu, W0, shfl_w1);
                const uint32_t hi = __funnelshift_l(W1, W0, o);
                uint32_t pp[8];
                pp[0] = ch2_mul16_hi(hi); pp[1] = ch2_mul16_hi(__funnelshift_l(hi, hi, SG_D(1)));
                pp[2] = ch2_mul16_hi(__funnelshift_l(hi, hi, SG_D(2))); pp[3] = ch2_mul16_hi(__funnelshift_l(hi, hi, SG_D(3)));
                pp[4] = ch2_mul16_hi(__funnelshift_l(hi, hi, SG_D(4))); pp[5] = ch2_mul16_hi(__funnelshift_l(hi, hi, SG_D(5)));
                pp[6] = ch2_mul16_hi(__funnelshift_l(hi, hi, SG_D(6))); pp[7] = ch2_mul16_hi(__funnelshift_l(hi, hi, SG_D(7)));
                CH2_ACCUM8();
            }
        }
    } else if constexpr (KA == 4 && H == 0) {
        const uint32_t* rp0 = p + (size_t)tk_lo * stride + w0;
        const uint32_t* rp1 = p + (size_t)tk_lo * stride + w1;
#pragma unroll 4
        for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride, rp1 += stride) {
            const int kb = a * 16 + (t & 3) * 4;
            const uint32_t W0 = TN ? __ldg(rp0) : __ldg(p + (size_t)a * stride + w0);
            const uint32_t W1 = DIRECT ? __ldg(rp1) : __shfl_sync(0xffffffffu, W0, (t + 1) & 31);
            const uint32_t u04 = __funnelshift_l(W1, W0, 20);
            const uint32_t u26 = __funnelshift_l(W1, W0, 28);
            const uint32_t p15 = __byte_perm(W0, W1, 0x0765u);
            uint32_t pp[8];
            pp[0] = ch2_mul16_hi(u04);
            pp[1] = ch2_mul16_hi(p15);
            pp[2] = ch2_mul16_hi(u26);
            pp[3] = ch2_mul16_hi(W1);
            pp[4] = ch2_mul16_lo(u04);
            pp[5] = ch2_mul16_lo(p15);
            pp[6] = ch2_mul16_lo(u26);
            pp[7] = ch2_mul16_lo(W1);
            CH2_ACCUM8();
        }
    } else {
        constexpr bool NEEDS_W2 = (KA == 3 && H == 1);
        const uint32_t* rp0 = p + (size_t)tk_lo * stride + w0;
        const uint32_t* rp1 = p + (size_t)tk_lo * stride + w1;
        const uint32_t* rp2 = p + (size_t)tk_lo * stride + w2;
#pragma unroll 4
        for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride, rp1 += stride, rp2 += stride) {
            const int kb = a * 16 + (t & 3) * 4;
            const uint32_t W0 = TN ? __ldg(rp0) : __ldg(p + (size_t)a * stride + w0);
            const uint32_t W1 = DIRECT ? __ldg(rp1) : __shfl_sync(0xffffffffu, W0, ch2_generic_donor<KA, H>(t, 1));
            const uint32_t W2 = NEEDS_W2 ? (DIRECT ? __ldg(rp2) : __shfl_sync(0xffffffffu, W0, ch2_generic_donor<KA, H>(t, 2))) : W1;
            const uint32_t hi = __funnelshift_l(W1, W0, o), lo = __funnelshift_l(W2, W1, o);
            uint32_t pp[8];
            pp[0] = ch2_mul16_hi(ch2_view<SG_D(0)>(hi, lo)); pp[1] = ch2_mul16_hi(ch2_view<SG_D(1)>(hi, lo));
            pp[2] = ch2_mul16_hi(ch2_view<SG_D(2)>(hi, lo)); pp[3] = ch2_mul16_hi(ch2_view<SG_D(3)>(hi, lo));
            pp[4] = ch2_mul16_hi(ch2_view<SG_D(4)>(hi, lo)); pp[5] = ch2_mul16_hi(ch2_view<SG_D(5)>(hi, lo));
            pp[6] = ch2_mul16_hi(ch2_view<SG_D(6)>(hi, lo)); pp[7] = ch2_mul16_hi(ch2_view<SG_D(7)>(hi, lo));
            CH2_ACCUM8();
        }
    }
#undef CH2_ACCUM8
#undef SG_D
}

template <int KA, int H>
__device__ __forceinline__ void ch2_run(const uint32_t* __restrict__ tb, int tn, int tn_i,
                                        int tk_lo, int tk_hi, const float* __restrict__ xs,
                                        float& a0, float& a1) {
    if (tn == 72) {
        ch2_run_impl<KA, H, 72>(tb, tn, tn_i, tk_lo, tk_hi, xs, a0, a1);
    } else {
        ch2_run_impl<KA, H, 144>(tb, tn, tn_i, tk_lo, tk_hi, xs, a0, a1);
    }
}

template <int KA, int H>
__device__ __forceinline__ void sgemv_run(const uint32_t* __restrict__ tb, int tn, int tn_i,
                                          int tk_lo, int tk_hi, const float* __restrict__ xs,
                                          float& a0, float& a1) {
    constexpr int NW = 8 * KA + 4 * H;
    const int t = threadIdx.x & 31;
    const int R = 32 * NW;
    int B = (H ? (8 * t + 1) * KA + ((8 * t + 1) >> 1) : (8 * t + 1) * KA) - 16;
    if (B < 0) B += R;
    const int w0 = B >> 5, o = B & 31;
    const int w1 = (w0 + 1 == NW) ? 0 : w0 + 1;
    const int w2 = (w1 + 1 == NW) ? 0 : w1 + 1;
    const int r0 = 2 * (t & 3);
    const size_t stride = (size_t)tn * NW;
    const uint32_t* p = tb + (size_t)tn_i * NW;
#pragma unroll 4
    for (int a = tk_lo; a < tk_hi; ++a) {
        const uint32_t* q = p + (size_t)a * stride;
        const int kb = a * 16 + r0;
        const uint32_t W0 = __ldg(q + w0), W1 = __ldg(q + w1), W2 = __ldg(q + w2);
        const uint32_t hi = __funnelshift_l(W1, W0, o), lo = __funnelshift_l(W2, W1, o);
        uint32_t pp[8];
#define SG_D(j) ((j) * KA + H * (((j) + 1) >> 1))
        pp[0] = sgemv_mul16(sgemv_win<SG_D(0)>(hi, lo)); pp[1] = sgemv_mul16(sgemv_win<SG_D(1)>(hi, lo));
        pp[2] = sgemv_mul16(sgemv_win<SG_D(2)>(hi, lo)); pp[3] = sgemv_mul16(sgemv_win<SG_D(3)>(hi, lo));
        pp[4] = sgemv_mul16(sgemv_win<SG_D(4)>(hi, lo)); pp[5] = sgemv_mul16(sgemv_win<SG_D(5)>(hi, lo));
        pp[6] = sgemv_mul16(sgemv_win<SG_D(6)>(hi, lo)); pp[7] = sgemv_mul16(sgemv_win<SG_D(7)>(hi, lo));
#undef SG_D
        const float2 xa = *(const float2*)&xs[kb], xc = *(const float2*)&xs[kb + 8];
        float f[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) f[j] = (float)(int)ink_bytesum_u32(pp[j], 0u);
        a0 = fmaf(xa.x, f[0], a0); a0 = fmaf(xa.y, f[1], a0); a0 = fmaf(xc.x, f[2], a0); a0 = fmaf(xc.y, f[3], a0);
        a1 = fmaf(xa.x, f[4], a1); a1 = fmaf(xa.y, f[5], a1); a1 = fmaf(xc.x, f[6], a1); a1 = fmaf(xc.y, f[7], a1);
    }
}

template <int KA, int H>
__device__ __forceinline__ void sgemv_run_x2(const uint32_t* __restrict__ tb, int tn, int tn_i,
                                             int tk_lo, int tk_hi,
                                             const float* __restrict__ xs0,
                                             const float* __restrict__ xs1,
                                             float& a00, float& a01,
                                             float& a10, float& a11) {
    constexpr int NW = 8 * KA + 4 * H;
    const int t = threadIdx.x & 31;
    const int R = 32 * NW;
    int B = (H ? (8 * t + 1) * KA + ((8 * t + 1) >> 1) : (8 * t + 1) * KA) - 16;
    if (B < 0) B += R;
    const int w0 = B >> 5, o = B & 31;
    const int w1 = (w0 + 1 == NW) ? 0 : w0 + 1;
    const int w2 = (w1 + 1 == NW) ? 0 : w1 + 1;
    const int r0 = 2 * (t & 3);
    const size_t stride = (size_t)tn * NW;
    const uint32_t* p = tb + (size_t)tn_i * NW;
#pragma unroll 4
    for (int a = tk_lo; a < tk_hi; ++a) {
        const uint32_t* q = p + (size_t)a * stride;
        const int kb = a * 16 + r0;
        const uint32_t W0 = __ldg(q + w0), W1 = __ldg(q + w1), W2 = __ldg(q + w2);
        const uint32_t hi = __funnelshift_l(W1, W0, o), lo = __funnelshift_l(W2, W1, o);
        uint32_t pp[8];
#define SG_D(j) ((j) * KA + H * (((j) + 1) >> 1))
        pp[0] = sgemv_mul16(sgemv_win<SG_D(0)>(hi, lo)); pp[1] = sgemv_mul16(sgemv_win<SG_D(1)>(hi, lo));
        pp[2] = sgemv_mul16(sgemv_win<SG_D(2)>(hi, lo)); pp[3] = sgemv_mul16(sgemv_win<SG_D(3)>(hi, lo));
        pp[4] = sgemv_mul16(sgemv_win<SG_D(4)>(hi, lo)); pp[5] = sgemv_mul16(sgemv_win<SG_D(5)>(hi, lo));
        pp[6] = sgemv_mul16(sgemv_win<SG_D(6)>(hi, lo)); pp[7] = sgemv_mul16(sgemv_win<SG_D(7)>(hi, lo));
#undef SG_D
        const float2 xa0 = *(const float2*)&xs0[kb], xc0 = *(const float2*)&xs0[kb + 8];
        const float2 xa1 = *(const float2*)&xs1[kb], xc1 = *(const float2*)&xs1[kb + 8];
        float f[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) f[j] = (float)(int)ink_bytesum_u32(pp[j], 0u);
        a00 = fmaf(xa0.x, f[0], a00); a10 = fmaf(xa1.x, f[0], a10);
        a00 = fmaf(xa0.y, f[1], a00); a10 = fmaf(xa1.y, f[1], a10);
        a00 = fmaf(xc0.x, f[2], a00); a10 = fmaf(xc1.x, f[2], a10);
        a00 = fmaf(xc0.y, f[3], a00); a10 = fmaf(xc1.y, f[3], a10);
        a01 = fmaf(xa0.x, f[4], a01); a11 = fmaf(xa1.x, f[4], a11);
        a01 = fmaf(xa0.y, f[5], a01); a11 = fmaf(xa1.y, f[5], a11);
        a01 = fmaf(xc0.x, f[6], a01); a11 = fmaf(xc1.x, f[6], a11);
        a01 = fmaf(xc0.y, f[7], a01); a11 = fmaf(xc1.y, f[7], a11);
    }
}
#define SGEMV_MAXK 2304
#define SGEMV_DENSE_MAXK 3072
#define GEMV_SF_BATCH_MAXP 8
#define GEMV_SF_BATCH_MAXB 512
// Drop-in for inkwell_exl3_gemv_moe: same params/semantics.
// grid ((tn+7)/8, nslots, nsel*nky), 256 threads = 8 warps = 8 tn tiles of one slot.
__global__ void __launch_bounds__(256) inkwell_exl3_gemv_moe_s(
                                      const uint64_t* __restrict__ descs,
                                      const uint64_t* __restrict__ descs2,
                                      const int* __restrict__ ids,
                                      const float* __restrict__ xh,
                                      const float* __restrict__ xh2, int xh2s,
                                      float* __restrict__ t, int tslot, int tzoff,
                                      int tk, int tn, int k, int n, int nky,
                                      const int* __restrict__ missf, int skipmode, int pw16) {
    const int slot = blockIdx.y;
    // skipmode 1: hits only; 2: misses only; 0: all slots (uniform per block)
    if (skipmode && ((missf[slot] != 0) == (skipmode == 1))) return;
    const int nsel = descs2 ? 2 : 1;             // fused gate+up pairs vs single
    const int ky = blockIdx.z / nsel;            // k-range index
    const int zsel = blockIdx.z % nsel;
    const uint64_t* d = (zsel ? descs2 : descs) + ids[slot] * 4;
    const int tk_lo = (ky * tk) / nky;
    const int tk_hi = ((ky + 1) * tk) / nky;
    const float* xg = zsel ? xh2 + (size_t)slot * xh2s : xh + (size_t)slot * k;
    const uint32_t* tb = (const uint32_t*)(uintptr_t)d[0];
    const int ka = (int)(d[3] & 0xff), hk = (int)((d[3] >> 8) & 1);
    const int kk = ka * 2 + hk;
    const bool ch2 = (pw16 & (1 << 30)) != 0 && kk >= 3 && kk <= 8 && (tn == 72 || tn == 144);
    const bool pw = (pw16 >> kk) & 1;
    __shared__ __align__(16) float xs[SGEMV_MAXK];
    __shared__ float red[8];
    // prologue: stage this block's k-range of x and its Σx (pw16 permutes lanes)
    float sxl = 0.f;
    for (int e = tk_lo * 16 + threadIdx.x; e < tk_hi * 16; e += 256) {
        const float v = xg[e];
        sxl += v;
        if (pw) { const int r = e & 15; xs[(e & ~15) + ((r & 4) ? 8 : 0) + ((r & 8) ? 4 : 0) + (r & 3)] = v; }
        else if (ch2) { const int r = e & 15; xs[(e & ~15) + ((r & 7) >> 1) * 4 + (r & 1) + ((r & 8) ? 2 : 0)] = v; }
        else xs[e] = v;
    }
#pragma unroll
    for (int s = 16; s; s >>= 1) sxl += __shfl_xor_sync(0xffffffffu, sxl, s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sxl;
    __syncthreads();
    float sx = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sx += red[i];
    if (ch2) {
        const int tn_i = blockIdx.x * 8 + (threadIdx.x >> 5);
        if (tn_i >= tn) return;
        float a0 = 0.f, a1 = 0.f;
        switch (kk) {
            case 3:  ch2_run<1, 1>(tb, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            case 4:  ch2_run<2, 0>(tb, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            case 5:  ch2_run<2, 1>(tb, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            case 6:  ch2_run<3, 0>(tb, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            case 7:  ch2_run<3, 1>(tb, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            case 8:  ch2_run<4, 0>(tb, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            case 10: ch2_run<5, 0>(tb, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            default: __trap();
        }
        a0 += __shfl_xor_sync(0xffffffffu, a0, 1); a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
        a0 += __shfl_xor_sync(0xffffffffu, a0, 2); a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
        const int lane = threadIdx.x & 31;
        if ((lane & 3) == 0) {
            const float KINV = __half2float(__ushort_as_half(0x1eee));
            const float KOFF = 1024.f * KINV + __half2float(__ushort_as_half(0xc931));
            const float off = KOFF * sx;
            float* dst = &t[(size_t)slot * n + zsel * tzoff + tn_i * 16 + (lane >> 2)];
            const float v0 = fmaf(KINV, a0, off), v1 = fmaf(KINV, a1, off);
            if (nky > 1) { atomicAdd(dst, v0); atomicAdd(dst + 8, v1); } else { dst[0] = v0; dst[8] = v1; }
        }
        return;
    }
    if (pw) {
        const int part = threadIdx.x >> 7;
        const int t_in_blk = (threadIdx.x & 127) >> 4;
        const int sub = threadIdx.x & 15;
        const int tn_i = blockIdx.x * 8 + t_in_blk;
        const int span = tk_hi - tk_lo;
        const int a_lo = tk_lo + ((part * span) >> 1);
        const int a_hi = tk_lo + (((part + 1) * span) >> 1);
        float a0 = 0.f, a1 = 0.f;
        const bool live = tn_i < tn;
        if (live) {
            switch (kk) {
                case 3:  pw16_run<1, 1>(tb, tn, tn_i, a_lo, a_hi, xs, a0, a1); break;
                case 4:  pw16_run<2, 0>(tb, tn, tn_i, a_lo, a_hi, xs, a0, a1); break;
                case 5:  pw16_run<2, 1>(tb, tn, tn_i, a_lo, a_hi, xs, a0, a1); break;
                case 6:  pw16_run<3, 0>(tb, tn, tn_i, a_lo, a_hi, xs, a0, a1); break;
                case 7:  pw16_run<3, 1>(tb, tn, tn_i, a_lo, a_hi, xs, a0, a1); break;
                case 8:  pw16_run<4, 0>(tb, tn, tn_i, a_lo, a_hi, xs, a0, a1); break;
                case 10: pw16_run<5, 0>(tb, tn, tn_i, a_lo, a_hi, xs, a0, a1); break;
                default: __trap();
            }
        }
        pw16_reduce(part, t_in_blk, sub, live, xs, a0, a1);
        if (part == 0 && (sub & 1) == 0 && live) {
            const float KINV = __half2float(__ushort_as_half(0x1eee));
            const float off = PW16_KOFFC * sx;   // chunk Σx belongs to every column once
            float* dst = &t[(size_t)slot * n + zsel * tzoff + tn_i * 16 + (sub >> 1)];
            const float v0 = fmaf(KINV, a0, off), v1 = fmaf(KINV, a1, off);
            if (nky > 1) { atomicAdd(dst, v0); atomicAdd(dst + 8, v1); } else { dst[0] = v0; dst[8] = v1; }
        }
        return;
    }
    const int tn_i = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (tn_i >= tn) return;
    float a0 = 0.f, a1 = 0.f;
    switch (kk) {
        case 3:  sgemv_run<1, 1>(tb, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
        case 4:  sgemv_run<2, 0>(tb, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
        case 5:  sgemv_run<2, 1>(tb, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
        case 6:  sgemv_run<3, 0>(tb, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
        case 7:  sgemv_run<3, 1>(tb, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
        case 8:  sgemv_run<4, 0>(tb, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
        case 10: sgemv_run<5, 0>(tb, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
        case 12: sgemv_run<6, 0>(tb, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
        default: __trap();
    }
    a0 += __shfl_xor_sync(0xffffffffu, a0, 1); a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
    a0 += __shfl_xor_sync(0xffffffffu, a0, 2); a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
    const int lane = threadIdx.x & 31;
    if ((lane & 3) == 0) {
        const float KINV = __half2float(__ushort_as_half(0x1eee));
        const float KOFF = 1024.f * KINV + __half2float(__ushort_as_half(0xc931));
        const float off = KOFF * sx;   // whole-k-range Σx belongs to every column once
        float* dst = &t[(size_t)slot * n + zsel * tzoff + tn_i * 16 + (lane >> 2)];
        const float v0 = fmaf(KINV, a0, off), v1 = fmaf(KINV, a1, off);
        if (nky > 1) { atomicAdd(dst, v0); atomicAdd(dst + 8, v1); } else { dst[0] = v0; dst[8] = v1; }
    }
}

// Dense fused GEMV variant whose K=3/3.5/4 streams use the CH2 core.
// It is loaded only from the patched build-time module; K=5 deliberately keeps
// the shipped stream core because the unpaired K5 CH2 path is not exact.
__global__ void __launch_bounds__(256) inkwell_exl3_gemv_sf_ch2(
                                       const uint32_t* __restrict__ trel,
                                       const float* __restrict__ xh,
                                       const uint16_t* __restrict__ svh,
                                       float* __restrict__ y,
                                       float* __restrict__ t,
                                       int* __restrict__ ctr,
                                       int tk, int tn, int ka, int halfk, int pw16) {
    const int n = tn * 16;
    const int tkc = (tk + gridDim.y - 1) / gridDim.y;
    const int tk_lo = blockIdx.y * tkc;
    const int tk_hi = min(tk_lo + tkc, tk);
    const int kk = ka * 2 + halfk;
    constexpr bool pw = false;   // validated driver module: shipped scalar layout only
    (void)pw16;
    __shared__ __align__(16) float xs[SGEMV_DENSE_MAXK];
    __shared__ float red[8];
    __shared__ unsigned int ticket;
    __shared__ float strip[128];
    const int e_lo = tk_lo * 16, e_hi = tk_hi * 16;
    // prologue: stage this block's k-range of x and its Sigma_x (pw16 permutes lanes)
    float sxl = 0.f;
    for (int e = e_lo + threadIdx.x; e < e_hi; e += 256) {
        const float v = xh[e];
        sxl += v;
        if (pw) { const int r = e & 15; xs[(e & ~15) + ((r & 4) ? 8 : 0) + ((r & 8) ? 4 : 0) + (r & 3)] = v; }
        else if (kk >= 6 && kk <= 8) { const int r = e & 15; xs[(e & ~15) + ((r & 7) >> 1) * 4 + (r & 1) + ((r & 8) ? 2 : 0)] = v; }
        else xs[e] = v;
    }
#pragma unroll
    for (int s = 16; s; s >>= 1) sxl += __shfl_xor_sync(0xffffffffu, sxl, s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sxl;
    __syncthreads();
    float sx = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sx += red[i];
    const int part = threadIdx.x >> 7;
    const int t_in_blk = (threadIdx.x & 127) >> 4;
    const int sub = threadIdx.x & 15;
    const int tn_i = blockIdx.x * 8 + (pw ? t_in_blk : (threadIdx.x >> 5));
    const bool live = tn_i < tn;
    float a0 = 0.f, a1 = 0.f;
    if (pw) {
        const int span = tk_hi - tk_lo;
        const int a_lo = tk_lo + ((part * span) >> 1);
        const int a_hi = tk_lo + (((part + 1) * span) >> 1);
        if (live && span > 0) {
            switch (kk) {
                case 3:  pw16_run<1, 1>(trel, tn, tn_i, a_lo, a_hi, xs, a0, a1); break;
                case 4:  pw16_run<2, 0>(trel, tn, tn_i, a_lo, a_hi, xs, a0, a1); break;
                case 5:  pw16_run<2, 1>(trel, tn, tn_i, a_lo, a_hi, xs, a0, a1); break;
                case 6:  pw16_run<3, 0>(trel, tn, tn_i, a_lo, a_hi, xs, a0, a1); break;
                case 7:  pw16_run<3, 1>(trel, tn, tn_i, a_lo, a_hi, xs, a0, a1); break;
                case 8:  pw16_run<4, 0>(trel, tn, tn_i, a_lo, a_hi, xs, a0, a1); break;
                case 10: pw16_run<5, 0>(trel, tn, tn_i, a_lo, a_hi, xs, a0, a1); break;
                default: __trap();
            }
        }
        pw16_reduce(part, t_in_blk, sub, live, xs, a0, a1);
    } else if (tk_hi > tk_lo && tn_i < tn) {
        switch (kk) {
            case 3:  sgemv_run<1, 1>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            case 4:  sgemv_run<2, 0>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            case 5:  sgemv_run<2, 1>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            case 6:  ch2_run_impl<3, 0, 0, false>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            case 7:  ch2_run_impl<3, 1, 0, false>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            case 8:  ch2_run_impl<4, 0, 0, false>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            case 10: sgemv_run<5, 0>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            case 12: sgemv_run<6, 0>(trel, tn, tn_i, tk_lo, tk_hi, xs, a0, a1); break;
            default: __trap();
        }
    }
    if (!pw) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, 1); a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
        a0 += __shfl_xor_sync(0xffffffffu, a0, 2); a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
    }
    const int lane = threadIdx.x & 31;
    const float KINV = __half2float(__ushort_as_half(0x1eee));
    const float KOFF = pw ? PW16_KOFFC
                          : 1024.f * KINV + __half2float(__ushort_as_half(0xc931));
    const float off = KOFF * sx;
    const bool wr = live && (pw ? (part == 0 && (sub & 1) == 0) : ((lane & 3) == 0));
    const int scol = (pw ? t_in_blk : (threadIdx.x >> 5)) * 16 + (pw ? (sub >> 1) : (lane >> 2));
    if (gridDim.y == 1) {
        // single-k-block: strip lives in smem only; zero first so columns
        // >= n contribute 0 to the butterfly exactly like had_out's v=0.
        if (threadIdx.x < 128) strip[threadIdx.x] = 0.f;
        __syncthreads();
        if (wr) {
            strip[scol]     = fmaf(KINV, a0, off);
            strip[scol + 8] = fmaf(KINV, a1, off);
        }
        __syncthreads();
    } else {
        if (wr) {
            float* dst = &t[(size_t)blockIdx.y * n + blockIdx.x * 128 + scol];
            dst[0] = fmaf(KINV, a0, off); dst[8] = fmaf(KINV, a1, off);
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) ticket = atomicAdd(&ctr[blockIdx.x], 1u);
        __syncthreads();
        if (ticket != gridDim.y - 1) return;   // not last: done
        __threadfence();
        if (threadIdx.x == 0) ctr[blockIdx.x] = 0;   // self-reset for next launch
        const int c = blockIdx.x * 128 + threadIdx.x;
        if (threadIdx.x < 128) {
            float v = 0.f;
            if (c < n) for (int z = 0; z < (int)gridDim.y; ++z) v += __ldcg(&t[(size_t)z * n + c]);   // L2: written by other blocks
            strip[threadIdx.x] = v;
        }
        __syncthreads();
    }
    // shared epilogue: strip[128] = partial sums -> H128 * svh -> y (had_out
    // clone). Only the last block per strip (or every block when nky==1)
    // reaches this; barriers stay uniform across all 256 threads.
    {
        const int c = blockIdx.x * 128 + threadIdx.x;
        const bool live = threadIdx.x < 128;
        for (int s = 1; s < 128; s <<= 1) {
            const float u = !live ? 0.f
                          : (threadIdx.x & s) ? strip[threadIdx.x - s] - strip[threadIdx.x]
                                              : strip[threadIdx.x] + strip[threadIdx.x + s];
            __syncthreads();
            if (live) strip[threadIdx.x] = u;
            __syncthreads();
        }
        if (live && c < n) y[c] = strip[threadIdx.x] * 0.08838834764831845f
                                * __half2float(__ushort_as_half(svh[c]));
    }
}

// Multi-projection dense fused GEMV.  Every projection keeps its own
// split-K factor/chunking and its own scratch/counters, so each output is
// bit-identical to a separate inkwell_exl3_gemv_sf_ch2 launch; the launch
// itself is shared to fill the small-projection occupancy tails.
#define GEMV_SF_BATCH_MAXP 8
#define GEMV_SF_BATCH_MAXB 512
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
__global__ void __launch_bounds__(256) inkwell_exl3_gemv_batchf(const GemvSfBatchArgs a) {
    if (blockIdx.x >= (unsigned)a.total) return;
    const unsigned int m = a.map[blockIdx.x];
    const int pi = (int)(m >> 20), ky = (int)((m >> 16) & 15), bx = (int)(m & 0xffff);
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
    __shared__ float strip[128];
    const int e_lo = tk_lo * 16, e_hi = tk_hi * 16;
    float sxl = 0.f;
    for (int e = e_lo + threadIdx.x; e < e_hi; e += 256) {
        const float v = xh[e];
        sxl += v;
        if (kk >= 6 && kk <= 8) { const int r = e & 15; xs[(e & ~15) + ((r & 7) >> 1) * 4 + (r & 1) + ((r & 8) ? 2 : 0)] = v; }
        else xs[e] = v;
    }
#pragma unroll
    for (int s = 16; s; s >>= 1) sxl += __shfl_xor_sync(0xffffffffu, sxl, s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sxl;
    __syncthreads();
    float sx = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sx += red[i];
    const int tn_i = bx * 8 + (threadIdx.x >> 5);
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
            // K=6 (kk==12) is routed to the runtime-linked kernel by
            // `inkwell_dense_batchf_launch` so this kernel stays at STACK:0
            // for `ch2/compact_sm61.py`.
            default: __trap();
        }
    }
    a0 += __shfl_xor_sync(0xffffffffu, a0, 1); a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
    a0 += __shfl_xor_sync(0xffffffffu, a0, 2); a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
    const int lane = threadIdx.x & 31;
    const float KINV = __half2float(__ushort_as_half(0x1eee));
    const float KOFF = 1024.f * KINV + __half2float(__ushort_as_half(0xc931));
    const float off = KOFF * sx;
    const bool wr = live && ((lane & 3) == 0);
    const int scol = (threadIdx.x >> 5) * 16 + (lane >> 2);
    if (nky == 1) {
        if (threadIdx.x < 128) strip[threadIdx.x] = 0.f;
        __syncthreads();
        if (wr) {
            strip[scol]     = fmaf(KINV, a0, off);
            strip[scol + 8] = fmaf(KINV, a1, off);
        }
        __syncthreads();
    } else {
        if (wr) {
            float* dst = &t[(size_t)ky * n + bx * 128 + scol];
            dst[0] = fmaf(KINV, a0, off); dst[8] = fmaf(KINV, a1, off);
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) ticket = atomicAdd(&ctr[bx], 1u);
        __syncthreads();
        if (ticket != (unsigned)nky - 1) return;
        __threadfence();
        if (threadIdx.x == 0) ctr[bx] = 0;
        const int c = bx * 128 + threadIdx.x;
        if (threadIdx.x < 128) {
            float v = 0.f;
            if (c < n) for (int z = 0; z < nky; ++z) v += __ldcg(&t[(size_t)z * n + c]);
            strip[threadIdx.x] = v;
        }
        __syncthreads();
    }
    {
        const int c = bx * 128 + threadIdx.x;
        const bool live128 = threadIdx.x < 128;
        for (int s = 1; s < 128; s <<= 1) {
            const float u = !live128 ? 0.f
                          : (threadIdx.x & s) ? strip[threadIdx.x - s] - strip[threadIdx.x]
                                              : strip[threadIdx.x] + strip[threadIdx.x + s];
            __syncthreads();
            if (live128) strip[threadIdx.x] = u;
            __syncthreads();
        }
        if (live128 && c < n) y[c] = strip[threadIdx.x] * 0.08838834764831845f
                                * __half2float(__ushort_as_half(svh[c]));
    }
}




// ---- optional build-generated CH2 NOP-deleted module (driver API) ----
extern "C" {
extern const unsigned char ink_ch2nopless_cubin_start[];
extern const unsigned char ink_ch2nopless_cubin_end[];
}

struct Ch2NpState {
    CUmodule mod = nullptr;
    CUfunction fn = nullptr;
    CUfunction fn_sf_ch2 = nullptr;   // dense gemv_sf_ch2 (nvcc patched nopless)
    CUfunction fn_batchf = nullptr;   // dense gemv_batchf (nvcc patched nopless)
    int state = 0;   // 0 uninitialised, 1 enabled, 2 disabled/unavailable
    size_t bytes = 0;
    double selftest_ms = 0.0;
};
static Ch2NpState g_ch2np;

static int ch2np_requested() {
    if (getenv("INKWELL_NO_CH2NOPLESS")) return 0;
    if (getenv("INKWELL_NO_CH3B")) return 0;
    const char* e = getenv("INKWELL_CH2NOPLESS");
    return e ? atoi(e) != 0 : 1;   // accepted; the NO_* variables remain killswitches
}

static CUresult ch2np_driver_launch(CUfunction f, dim3 grid,
                                    const uint64_t* descs, const uint64_t* descs2,
                                    const int* ids, const float* xh, const float* xh2, int xh2s,
                                    float* t, int tslot, int tzoff,
                                    int tk, int tn, int k, int n, int nky,
                                    const int* missf, int skipmode, int pw16,
                                    cudaStream_t stream) {
    void* args[] = {&descs, &descs2, &ids, &xh, &xh2, &xh2s, &t, &tslot, &tzoff,
                    &tk, &tn, &k, &n, &nky, &missf, &skipmode, &pw16};
    return cuLaunchKernel(f, grid.x, grid.y, grid.z, 256, 1, 1, 0, (CUstream)stream, args, nullptr);
}

static uint32_t ch2np_rs = 777001u;
static uint32_t ch2np_rnd() {
    ch2np_rs ^= ch2np_rs << 13; ch2np_rs ^= ch2np_rs >> 17; ch2np_rs ^= ch2np_rs << 5;
    return ch2np_rs;
}

// One small single-projection case per optimized K. The runtime-linked kernel
// (pw16=0, shipped scalar core) is the reference; the module uses bit 30 (CH2).
static bool ch2np_selftest(CUfunction f) {
    constexpr int KMAX = 144 * 16, NMAX = 144 * 16;
    constexpr size_t MAXW = (size_t)144 * 72 * 40;
    uint32_t* trel = nullptr;
    uint64_t* desc = nullptr;
    int* ids = nullptr;
    float* x = nullptr;
    float* out_ref = nullptr;
    float* out_new = nullptr;
    uint32_t* hw = nullptr;
    bool ok = false;
    float hx[KMAX], ha[NMAX], hb[NMAX];
    const int cases[7][2] = {{1,1},{2,0},{2,1},{3,0},{3,1},{4,0},{5,0}};
    const int shapes[2][2] = {{144,72},{72,144}};

    hw = (uint32_t*)malloc(MAXW * 4);
    if (!hw) goto done;
    // trel in pinned HOST memory: the engine's zero-copy path serves missed
    // experts from pinned blobs, so validate the patched kernel against that
    // access pattern, not just cudaMalloc device memory.
    if (cudaMallocHost((void**)&trel, MAXW * 4) != cudaSuccess) goto done;
    if (cudaMalloc((void**)&desc, 4 * 8) != cudaSuccess) goto done;
    if (cudaMalloc((void**)&ids, 4) != cudaSuccess) goto done;
    if (cudaMalloc((void**)&x, KMAX * 4) != cudaSuccess) goto done;
    if (cudaMalloc((void**)&out_ref, NMAX * 4) != cudaSuccess) goto done;
    if (cudaMalloc((void**)&out_new, NMAX * 4) != cudaSuccess) goto done;

    for (int i = 0; i < KMAX; ++i) hx[i] = ((int)(ch2np_rnd() % 2001) - 1000) / 512.f;
    if (cudaMemcpy(x, hx, KMAX * 4, cudaMemcpyHostToDevice) != cudaSuccess) goto done;
    {
        int hi = 0;
        if (cudaMemcpy(ids, &hi, 4, cudaMemcpyHostToDevice) != cudaSuccess) goto done;
    }

    for (int ci = 0; ci < 6; ++ci) {
        const int ka = cases[ci][0], hk = cases[ci][1];
        for (int si = 0; si < 2; ++si) {
            const int tk = shapes[si][0], tn = shapes[si][1];
            const int k = tk * 16, n = tn * 16;
            const int nw = 8 * ka + 4 * hk;
            const size_t words = (size_t)tk * tn * nw;
            for (size_t i = 0; i < words; ++i) hw[i] = ch2np_rnd();
            if (cudaMemcpy(trel, hw, words * 4, cudaMemcpyHostToDevice) != cudaSuccess) goto done;
            const uint64_t hd[4] = {(uint64_t)(uintptr_t)trel, 0, 0, (uint64_t)(ka | (hk << 8))};
            if (cudaMemcpy(desc, hd, sizeof hd, cudaMemcpyHostToDevice) != cudaSuccess) goto done;
            if (cudaMemset(out_ref, 0, n * 4) != cudaSuccess) goto done;
            if (cudaMemset(out_new, 0, n * 4) != cudaSuccess) goto done;

            dim3 grid((tn + 7) / 8, 1, 1);
            inkwell_exl3_gemv_moe_s<<<grid, 256, 0, nullptr>>>(desc, nullptr, ids, x, nullptr, 0,
                out_ref, n, 0, tk, tn, k, n, 1, nullptr, 0, 0);
            CUresult cr = ch2np_driver_launch(f, grid, desc, nullptr, ids, x, nullptr, 0,
                out_new, n, 0, tk, tn, k, n, 1, nullptr, 0, 1 << 30, nullptr);
            if (cr != CUDA_SUCCESS) goto done;
            if (cudaDeviceSynchronize() != cudaSuccess) goto done;
            if (cudaMemcpy(ha, out_ref, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) goto done;
            if (cudaMemcpy(hb, out_new, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) goto done;
            if (memcmp(ha, hb, n * 4) != 0) goto done;
        }
    }

    // Phase 2: the engine's real gu launch shape — 8 slots, fused gate+up
    // (descs + descs2, z=2), distinct nonzero ids, mixed kk rates, gy=8.
    {
        constexpr int NS = 8;
        const int kks[NS] = {3, 4, 5, 6, 7, 8, 4, 6};   // gu tk/tn fixed (144, 72)
        uint32_t* trel2[NS];
        uint64_t* dgate = nullptr;
        uint64_t* dup = nullptr;
        int* ids2 = nullptr;
        float* x2 = nullptr;
        float* o2a = nullptr;
        float* o2b = nullptr;
        bool ok2 = true;
        for (int s = 0; s < NS; ++s) trel2[s] = nullptr;
        if (cudaMalloc(&dgate, NS * 4 * 8) != cudaSuccess) ok2 = false;
        if (ok2 && cudaMalloc(&dup, NS * 4 * 8) != cudaSuccess) ok2 = false;
        if (ok2 && cudaMalloc(&ids2, NS * 4) != cudaSuccess) ok2 = false;
        if (ok2 && cudaMalloc(&x2, NS * KMAX * 4) != cudaSuccess) ok2 = false;
        if (ok2 && cudaMalloc(&o2a, NS * 2 * NMAX * 4) != cudaSuccess) ok2 = false;
        if (ok2 && cudaMalloc(&o2b, NS * 2 * NMAX * 4) != cudaSuccess) ok2 = false;
        for (int s = 0; ok2 && s < NS; ++s)
            if (cudaMalloc(&trel2[s], MAXW * 4) != cudaSuccess) ok2 = false;
        if (ok2) {
            uint64_t hg[NS * 4], hu[NS * 4];
            int hid[NS];
            float hx2[NS * KMAX];
            for (int s = 0; s < NS; ++s) {
                const int ka = kks[s] / 2, hk = kks[s] % 2;
                const size_t words = (size_t)144 * 72 * (8 * ka + 4 * hk);
                for (size_t i = 0; i < words; ++i) hw[i] = ch2np_rnd();
                if (cudaMemcpy(trel2[s], hw, words * 4, cudaMemcpyHostToDevice) != cudaSuccess) { ok2 = false; break; }
                hid[s] = (s * 37 + 11) % NS;   // nonzero, permuted ids
                hg[s * 4 + 0] = (uint64_t)(uintptr_t)trel2[s];
                hg[s * 4 + 3] = (uint64_t)(ka | (hk << 8));
                for (size_t i = 0; i < words; ++i) hw[i] = ch2np_rnd();
                if (cudaMemcpy(trel2[s], hw, words * 4, cudaMemcpyHostToDevice) != cudaSuccess) { ok2 = false; break; }
                hu[s * 4 + 0] = (uint64_t)(uintptr_t)trel2[s];
                hu[s * 4 + 3] = (uint64_t)(ka | (hk << 8));
                for (int i = 0; i < KMAX; ++i) hx2[s * KMAX + i] = ((int)(ch2np_rnd() % 2001) - 1000) / 512.f;
            }
            if (ok2 && cudaMemcpy(dgate, hg, sizeof hg, cudaMemcpyHostToDevice) != cudaSuccess) ok2 = false;
            if (ok2 && cudaMemcpy(dup, hu, sizeof hu, cudaMemcpyHostToDevice) != cudaSuccess) ok2 = false;
            if (ok2 && cudaMemcpy(ids2, hid, sizeof hid, cudaMemcpyHostToDevice) != cudaSuccess) ok2 = false;
            if (ok2 && cudaMemcpy(x2, hx2, sizeof hx2, cudaMemcpyHostToDevice) != cudaSuccess) ok2 = false;
            if (ok2) {
                dim3 grid(9, NS, 2);
                cudaMemset(o2a, 0, NS * 2 * NMAX * 4);
                cudaMemset(o2b, 0, NS * 2 * NMAX * 4);
                inkwell_exl3_gemv_moe_s<<<grid, 256, 0, nullptr>>>(dgate, dup, ids2, x2,
                    x2, KMAX, o2a, NMAX, NMAX / 2, 144, 72, 2304, 2304, 1, nullptr, 0, 0);
                CUresult cr = ch2np_driver_launch(f, grid, dgate, dup, ids2, x2, x2, KMAX,
                    o2b, NMAX, NMAX / 2, 144, 72, 2304, 2304, 1, nullptr, 0, 1 << 30, nullptr);
                if (cr == CUDA_SUCCESS && cudaDeviceSynchronize() == cudaSuccess) {
                    for (int s = 0; ok2 && s < NS * 2; ++s) {
                        if (cudaMemcpy(ha, o2a + (size_t)s * NMAX, NMAX * 4,
                                       cudaMemcpyDeviceToHost) != cudaSuccess) { ok2 = false; break; }
                        if (cudaMemcpy(hb, o2b + (size_t)s * NMAX, NMAX * 4,
                                       cudaMemcpyDeviceToHost) != cudaSuccess) { ok2 = false; break; }
                        if (memcmp(ha, hb, NMAX * 4) != 0) {
                            fprintf(stderr, "ch2nopless: phase-2 (8-slot fused) self-test mismatch (plane %d)\n", s);
                            ok2 = false;
                        }
                    }
                } else ok2 = false;
            }
        }
        for (int s = 0; s < NS; ++s) if (trel2[s]) cudaFree(trel2[s]);
        if (dgate) cudaFree(dgate);
        if (dup) cudaFree(dup);
        if (ids2) cudaFree(ids2);
        if (x2) cudaFree(x2);
        if (o2a) cudaFree(o2a);
        if (o2b) cudaFree(o2b);
        if (!ok2) ok = false;
    }

    ok = cudaGetLastError() == cudaSuccess;
done:
    free(hw);
    if (trel) cudaFreeHost(trel);
    if (desc) cudaFree(desc);
    if (ids) cudaFree(ids);
    if (x) cudaFree(x);
    if (out_ref) cudaFree(out_ref);
    if (out_new) cudaFree(out_new);
    return ok;
}

extern "C" int ink_device_info(int* major, int* minor, char* name, int name_cap) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 0;
    if (major) *major = prop.major;
    if (minor) *minor = prop.minor;
    if (name && name_cap > 0) {
        snprintf(name, (size_t)name_cap, "%s", prop.name);
    }
    return 1;
}

extern "C" int ink_ch2nopless_startup() {
    if (g_ch2np.state) return g_ch2np.state == 1;
    g_ch2np.state = 2;
    if (!ch2np_requested()) return 0;
    const size_t bytes = (size_t)(ink_ch2nopless_cubin_end - ink_ch2nopless_cubin_start);
    if (bytes == 0) return 0;

    int maj = 0, min = 0;
    if (!ink_device_info(&maj, &min, nullptr, 0) || maj != 6 || min != 1) return 0;

    cudaFree(0);   // ensure the runtime primary context exists before module load
    cuInit(0);
    CUresult r = cuModuleLoadData(&g_ch2np.mod, (const void*)ink_ch2nopless_cubin_start);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "ch2nopless: disabled: cuModuleLoadData error %d\n", (int)r);
        return 0;
    }
    static const char* name = "_Z23inkwell_exl3_gemv_moe_sPKmS0_PKiPKfS4_iPfiiiiiiiS2_ii";
    r = cuModuleGetFunction(&g_ch2np.fn, g_ch2np.mod, name);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "ch2nopless: disabled: cuModuleGetFunction error %d\n", (int)r);
        cuModuleUnload(g_ch2np.mod);
        g_ch2np.mod = nullptr;
        return 0;
    }
    // dense sf_ch2 & batchf ride in the same patched nopless module;
    // optional: the dense path falls back to the runtime-linked kernels
    static const char* sf_name = "_Z24inkwell_exl3_gemv_sf_ch2PKjPKfPKtPfS5_Piiiiii";
    if (cuModuleGetFunction(&g_ch2np.fn_sf_ch2, g_ch2np.mod, sf_name) != CUDA_SUCCESS)
        g_ch2np.fn_sf_ch2 = nullptr;
    static const char* bf_name = "_Z24inkwell_exl3_gemv_batchf15GemvSfBatchArgs";
    if (cuModuleGetFunction(&g_ch2np.fn_batchf, g_ch2np.mod, bf_name) != CUDA_SUCCESS)
        g_ch2np.fn_batchf = nullptr;
    timespec ts0{}, ts1{};
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    const bool exact = ch2np_selftest(g_ch2np.fn);
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    g_ch2np.selftest_ms = (ts1.tv_sec - ts0.tv_sec) * 1000.0 + (ts1.tv_nsec - ts0.tv_nsec) * 1e-6;
    g_ch2np.bytes = bytes;
    if (!exact) {
        fprintf(stderr, "ch2nopless: disabled: bitwise self-test failed\n");
        cuModuleUnload(g_ch2np.mod);
        g_ch2np.mod = nullptr;
        g_ch2np.fn = nullptr;
        return 0;
    }
    g_ch2np.state = 1;
    fprintf(stderr, "ch2nopless: enabled cubin=%zu bytes selftest=%.2f ms\n", bytes, g_ch2np.selftest_ms);
    return 1;
}

extern "C" int ink_ch2nopless_enabled() { return g_ch2np.state == 1; }

static bool ch2np_try_launch(dim3 grid, cudaStream_t st,
                             const uint64_t* descs, const uint64_t* descs2,
                             const int* ids, const float* xh, const float* xh2, int xh2s,
                             float* t, int tslot, int tzoff,
                             int tk, int tn, int k, int n, int nky,
                             const int* missf, int skipmode, int pw16) {
    if (g_ch2np.state == 0) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone)
            ink_ch2nopless_startup();
    }
    if (g_ch2np.state != 1) return false;
    const CUresult r = ch2np_driver_launch(g_ch2np.fn, grid, descs, descs2, ids, xh, xh2, xh2s,
        t, tslot, tzoff, tk, tn, k, n, nky, missf, skipmode, pw16 | (1 << 30), st);
    if (r == CUDA_SUCCESS) return true;
    fprintf(stderr, "ch2nopless: disabled: cuLaunchKernel error %d\n", (int)r);
    g_ch2np.state = 2;
    return false;
}

// Shared dispatcher: use the validated module when present, otherwise the
// ---- V0.2 entry points ----

// Eager init so the first captured visit never tries to start the module up
// mid-capture (the selftest synchronizes and allocates). Returns 1 when the
// patched module is loaded and validated.
extern "C" int inkwell_moe_ch2_init() {
    return ink_ch2nopless_startup();
}

// One moe gemv stage through the patched module. Returns 1 when launched,
// 0 when the caller must fall back to the runtime-linked kernel.
extern "C" int inkwell_moe_ch2_launch(
        const uint64_t* descs, const uint64_t* descs2, const int* ids,
        const float* xh, const float* xh2, int xh2s,
        float* t, int tslot, int tzoff,
        int tk, int tn, int k, int n, int nky,
        unsigned int gx, unsigned int gy, unsigned int gz, void* stream) {
    dim3 grid(gx, gy, gz);
    return ch2np_try_launch(grid, (cudaStream_t)stream, descs, descs2, ids,
                            xh, xh2, xh2s, t, tslot, tzoff, tk, tn, k, n,
                            nky, nullptr, 0, ink_pw16_mask()) ? 1 : 0;
}

// Dense single-projection sf_ch2 through the patched nopless module.
// Returns 1 when launched, 0 when the caller must fall back to the
// runtime-linked clang kernel.
extern "C" int inkwell_dense_sf_ch2_launch(const uint32_t* trel, const float* xh,
                                           const uint16_t* svh, float* y, float* t,
                                           int* ctr, int tk, int tn, int ka, int halfk,
                                           int nky, void* stream) {
    if (g_ch2np.state != 1 || g_ch2np.fn_sf_ch2 == nullptr) return 0;
    int pw16 = 0;
    void* kp[11] = {&trel, &xh, &svh, &y, &t, &ctr, &tk, &tn, &ka, &halfk, &pw16};
    const unsigned int nb = static_cast<unsigned int>((tn + 7) / 8);
    const CUresult r = cuLaunchKernel(g_ch2np.fn_sf_ch2, nb, static_cast<unsigned int>(nky), 1,
                                      256, 1, 1, 0, (CUstream)stream, kp, nullptr);
    if (r == CUDA_SUCCESS) return 1;
    static int warned = 0;
    if (!warned) {
        warned = 1;
        fprintf(stderr, "ch2nopless: dense sf_ch2 disabled: cuLaunchKernel error %d\n", (int)r);
    }
    return 0;
}

// Dense multi-projection batchf through the module (nvcc codegen). `args`
// points at the caller's GemvSfBatchArgs value (the kernel takes it by
// value, so the param pointer is the struct address). Returns 1 when
// launched, 0 when the caller must fall back to the runtime-linked kernel.
extern "C" int inkwell_dense_batchf_launch(const void* args, unsigned int total,
                                           void* stream) {
    if (g_ch2np.state != 1 || g_ch2np.fn_batchf == nullptr) return 0;
    const GemvSfBatchArgs* ba = static_cast<const GemvSfBatchArgs*>(args);
    if (ba == nullptr || ba->np < 0 || ba->np > GEMV_SF_BATCH_MAXP) return 0;
    // The compacted sm_61 module omits case 12 (K=6) in gemv_batchf to keep
    // its stack frame at 0 bytes; fall back to the runtime-linked kernel.
    for (int i = 0; i < ba->np; ++i) {
        if (ba->p[i].ka * 2 + ba->p[i].halfk == 12) return 0;
    }
    void* kp[1] = {const_cast<void*>(args)};
    const CUresult r = cuLaunchKernel(g_ch2np.fn_batchf, total, 1, 1, 256, 1, 1,
                                      0, (CUstream)stream, kp, nullptr);
    if (r == CUDA_SUCCESS) return 1;
    static int warned = 0;
    if (!warned) {
        warned = 1;
        fprintf(stderr, "ch2nopless: dense batchf disabled: cuLaunchKernel error %d\n", (int)r);
    }
    return 0;
}

