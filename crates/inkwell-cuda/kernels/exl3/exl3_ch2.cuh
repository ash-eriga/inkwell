// Stream-decode CH2 GEMV core, shared by the dense-projection fuse
// (exl3_dense_fuse.cu) and the multi-expert MoE gemv (inkling_moe.cu).
// Ported from origin/master 2127b21's kernels.cu (:6448-6640): one warp per
// 16-wide tile column, 3 __ldg words per tile row, windows extracted from a
// 64-bit register stream, per-window byte-sum products via the 16-bit XMAD
// pairs. `ch2_run` covers the 3-bit-class rates (kk 3..8); `sgemv_run` is the
// shipped stream core for the rest.
//
// The cubin's SASS patcher retires the low-half XMAD of U*0x83dc; this C++
// `ch2_mul16_hi` masks the garbage low half instead, staying bit-exact with
// `sgemv_run`'s mul16.

#include <cstdint>
#include <cuda_runtime.h>

#include "exl3_common.cuh"

namespace exl3ch2 {

// (w & 0xffff) * 0x83DCD12D mod 2^32, both half products kept.
__device__ __forceinline__ uint32_t ch2_mul16_lo(uint32_t U) {
    uint32_t r;
    asm("{\n\t.reg .u16 lo, hi;\n\t.reg .u32 t, p;\n\tmov.b32 {lo, hi}, %1;\n\tmul.wide.u16 t, lo, 0xd12d;\n\tmul.wide.u16 p, lo, 0x83dc;\n\tmov.b32 p, {0, p};\n\tadd.u32 %0, p, t;\n\t}"
        : "=r"(r)
        : "r"(U));
    return r;
}

__device__ __forceinline__ uint32_t ch2_mul16_hi(uint32_t U) {
    uint32_t t;
    asm("{\n\t.reg .u16 lo, hi;\n\tmov.b32 {lo, hi}, %1;\n\tmul.wide.u16 %0, hi, 0xd12d;\n\t}"
        : "=r"(t)
        : "r"(U));
    // The cubin's SASS patcher retires the low-half XMAD of U*0x83dc; without
    // it the garbage low half pollutes the product through carries, so mask
    // it here to stay bit-exact with sgemv_run's mul16.
    return (U & 0xffff0000u) * 0x83dcu + t;
}

__device__ __forceinline__ float ch2_bs_f32(uint32_t p) {
    return static_cast<float>(static_cast<int>(exl3::bytesum_u32(p, 0u)));
}

// Stream position of window j aligned to the TOP 16 bits.
template <int D>
__device__ __forceinline__ uint32_t ch2_view(uint32_t hi, uint32_t lo) {
    if constexpr (D == 0) return hi;
    else if constexpr (D < 32) return __funnelshift_l(lo, hi, D);
    else if constexpr (D == 32) return lo;
    else return lo << (D - 32);
}

template <int D>
__device__ __forceinline__ uint32_t sgemv_win(uint32_t hi, uint32_t lo) {
    if constexpr (D <= 16) return hi >> (16 - D);
    else return __funnelshift_r(lo, hi, 48 - D);
}

__device__ __forceinline__ uint32_t sgemv_mul16(uint32_t w) {
    return ch2_mul16_lo(w);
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
    const int t = static_cast<int>(threadIdx.x) & 31;
    constexpr int R = 32 * NW;
    int B = (H ? (8 * t + 1) * KA + ((8 * t + 1) >> 1) : (8 * t + 1) * KA) - 16;
    if (B < 0) B += R;
    const int w0 = B >> 5, o = B & 31;
    const int w1 = (w0 + 1 == NW) ? 0 : w0 + 1;
    const int w2 = (w1 + 1 == NW) ? 0 : w1 + 1;
    const size_t stride = static_cast<size_t>(TN ? TN : tn) * NW;
    const uint32_t* p = tb + static_cast<size_t>(tn_i) * NW;
#define SG_D(j) ((j) * KA + H * (((j) + 1) >> 1))
#define CH2_ACCUM8() do { \
        const float4 xv = *reinterpret_cast<const float4*>(&xs[kb]); \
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
            const uint32_t* rp0 = p + static_cast<size_t>(tk_lo) * stride + w0;
            const uint32_t* rp1 = p + static_cast<size_t>(tk_lo) * stride + w1;
#pragma unroll 4
            for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride, rp1 += stride) {
                const int kb = a * 16 + (t & 3) * 4;
                const uint32_t W0 = TN ? __ldg(rp0) : __ldg(p + static_cast<size_t>(a) * stride + w0);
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
            const uint32_t* rp0 = p + static_cast<size_t>(tk_lo) * stride + w0;
            const uint32_t* rp1 = p + static_cast<size_t>(tk_lo) * stride + w1;
#pragma unroll 4
            for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride, rp1 += stride) {
                const int kb = a * 16 + (t & 3) * 4;
                const uint32_t W0 = TN ? __ldg(rp0) : __ldg(p + static_cast<size_t>(a) * stride + w0);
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
        const uint32_t* rp0 = p + static_cast<size_t>(tk_lo) * stride + w0;
        const uint32_t* rp1 = p + static_cast<size_t>(tk_lo) * stride + w1;
#pragma unroll 4
        for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride, rp1 += stride) {
            const int kb = a * 16 + (t & 3) * 4;
            const uint32_t W0 = TN ? __ldg(rp0) : __ldg(p + static_cast<size_t>(a) * stride + w0);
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
        const uint32_t* rp0 = p + static_cast<size_t>(tk_lo) * stride + w0;
        const uint32_t* rp1 = p + static_cast<size_t>(tk_lo) * stride + w1;
        const uint32_t* rp2 = p + static_cast<size_t>(tk_lo) * stride + w2;
#pragma unroll 4
        for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride, rp1 += stride, rp2 += stride) {
            const int kb = a * 16 + (t & 3) * 4;
            const uint32_t W0 = TN ? __ldg(rp0) : __ldg(p + static_cast<size_t>(a) * stride + w0);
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

// Dual-row KA=4 (4-bit) stream-decode core for the LoopCD unembed pair: the
// trellis words and byte-sum windows are decoded once per K tile and feed two
// input rows, so each output row keeps the exact arithmetic order of
// ch2_run_impl<4,0,0,false>.
template <int TN = 0>
__device__ __forceinline__ void ch2_run_dual_ka4(const uint32_t* __restrict__ tb, int tn, int tn_i,
                                                 int tk_lo, int tk_hi,
                                                 const float* __restrict__ xs0,
                                                 const float* __restrict__ xs1,
                                                 float& a0, float& a1,
                                                 float& b0, float& b1) {
    constexpr int KA = 4;
    constexpr int NW = 8 * KA;
    const int t = static_cast<int>(threadIdx.x) & 31;
    constexpr int R = 32 * NW;
    int B = (8 * t + 1) * KA - 16;
    if (B < 0) B += R;
    const int w0 = B >> 5;
    const size_t stride = static_cast<size_t>(TN ? TN : tn) * NW;
    const uint32_t* p = tb + static_cast<size_t>(tn_i) * NW;
    const uint32_t* rp0 = p + static_cast<size_t>(tk_lo) * stride + w0;
#pragma unroll 4
    for (int a = tk_lo; a < tk_hi; ++a, rp0 += stride) {
        const int kb = a * 16 + (t & 3) * 4;
        const uint32_t W0 = __ldg(rp0);
        const uint32_t W1 = __shfl_sync(0xffffffffu, W0, (t + 1) & 31);
        const uint32_t u04 = __funnelshift_l(W1, W0, 20);
        const uint32_t u26 = __funnelshift_l(W1, W0, 28);
        const uint32_t p15 = __byte_perm(W0, W1, 0x0765u);
        const float f0 = ch2_bs_f32(ch2_mul16_hi(u04));
        const float f1 = ch2_bs_f32(ch2_mul16_hi(p15));
        const float f2 = ch2_bs_f32(ch2_mul16_hi(u26));
        const float f3 = ch2_bs_f32(ch2_mul16_hi(W1));
        const float f4 = ch2_bs_f32(ch2_mul16_lo(u04));
        const float f5 = ch2_bs_f32(ch2_mul16_lo(p15));
        const float f6 = ch2_bs_f32(ch2_mul16_lo(u26));
        const float f7 = ch2_bs_f32(ch2_mul16_lo(W1));
        const float4 xv0 = *reinterpret_cast<const float4*>(&xs0[kb]);
        const float4 xv1 = *reinterpret_cast<const float4*>(&xs1[kb]);
        a0 = fmaf(xv0.x, f0, a0); a0 = fmaf(xv0.y, f1, a0); a0 = fmaf(xv0.z, f2, a0); a0 = fmaf(xv0.w, f3, a0);
        a1 = fmaf(xv0.x, f4, a1); a1 = fmaf(xv0.y, f5, a1); a1 = fmaf(xv0.z, f6, a1); a1 = fmaf(xv0.w, f7, a1);
        b0 = fmaf(xv1.x, f0, b0); b0 = fmaf(xv1.y, f1, b0); b0 = fmaf(xv1.z, f2, b0); b0 = fmaf(xv1.w, f3, b0);
        b1 = fmaf(xv1.x, f4, b1); b1 = fmaf(xv1.y, f5, b1); b1 = fmaf(xv1.z, f6, b1); b1 = fmaf(xv1.w, f7, b1);
    }
}

// TN dispatch: the fused-kernel callers see tn 72 (n=1152) or 144 (n=2304);
// the compile-time stride keeps the row pointers exact-constant offset form.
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
#pragma unroll 4
    for (int a = tk_lo; a < tk_hi; ++a) {
        const uint32_t* q = p + static_cast<size_t>(a) * stride;
        const int kb = a * 16 + r0;
        const uint32_t W0 = __ldg(q + w0), W1 = __ldg(q + w1), W2 = __ldg(q + w2);
        const uint32_t hi = __funnelshift_l(W1, W0, o), lo = __funnelshift_l(W2, W1, o);
        uint32_t pp[8];
#define SG_D2(j) ((j) * KA + H * (((j) + 1) >> 1))
        pp[0] = sgemv_mul16(sgemv_win<SG_D2(0)>(hi, lo)); pp[1] = sgemv_mul16(sgemv_win<SG_D2(1)>(hi, lo));
        pp[2] = sgemv_mul16(sgemv_win<SG_D2(2)>(hi, lo)); pp[3] = sgemv_mul16(sgemv_win<SG_D2(3)>(hi, lo));
        pp[4] = sgemv_mul16(sgemv_win<SG_D2(4)>(hi, lo)); pp[5] = sgemv_mul16(sgemv_win<SG_D2(5)>(hi, lo));
        pp[6] = sgemv_mul16(sgemv_win<SG_D2(6)>(hi, lo)); pp[7] = sgemv_mul16(sgemv_win<SG_D2(7)>(hi, lo));
#undef SG_D2
        const float2 xa = *reinterpret_cast<const float2*>(&xs[kb]);
        const float2 xc = *reinterpret_cast<const float2*>(&xs[kb + 8]);
        float f[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) f[j] = static_cast<float>(static_cast<int>(exl3::bytesum_u32(pp[j], 0u)));
        a0 = fmaf(xa.x, f[0], a0); a0 = fmaf(xa.y, f[1], a0); a0 = fmaf(xc.x, f[2], a0); a0 = fmaf(xc.y, f[3], a0);
        a1 = fmaf(xa.x, f[4], a1); a1 = fmaf(xa.y, f[5], a1); a1 = fmaf(xc.x, f[6], a1); a1 = fmaf(xc.y, f[7], a1);
    }
}

}  // namespace exl3ch2
