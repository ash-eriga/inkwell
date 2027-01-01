// Shared device helpers for the Inkling kernel group: the FP16/E4M3 KV ring
// index, the E4M3 converter, and the four-column KV row loaders the decode
// and prefill kernels share.
//
// Ported from Inkwell HEAD kernels.cu (`InkKvQSlot`, `ink_fp8_e4m3*`), with
// the INT8/E5M2/K8V4 branches dropped: those formats are not ported.

#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "inkling.h"

namespace ink {

// Ring row of a token. SWA caches wrap at `cap`, so token `pos` overwrites
// `pos - cap`; a compact cache keeps `pos` itself. Every append and every
// read path goes through this one function so the two can never disagree.
__device__ __forceinline__ int ring_row(const InkKvSlot& slot, int pos) {
    return slot.is_swa ? (pos % slot.cap) : pos;
}

// E4M3 (e4m3fn: no inf, NaN encoded as 0x7f/0xff) encode, round-to-nearest
// even. Saturated at the format maximum 448 for anything larger, and at zero
// below half the smallest subnormal. `-0.f` keeps its sign.
__device__ __forceinline__ unsigned char e4m3_encode(float x) {
    const unsigned int xb = __float_as_uint(x);
    const unsigned int sign = (xb >> 24) & 0x80u;
    const float ax = fabsf(x);
    // NaN fails the first test and saturates to the finite maximum, matching
    // the format's satfinite conversion rather than the canonical NaN.
    if (!(ax < 448.f)) return (unsigned char)(sign | 0x7eu);
    if (ax < 0.0009765625f) return (unsigned char)sign;
    if (ax < 0.015625f) {
        const int q = (int)nearbyintf(ax * 512.f);
        return (unsigned char)(sign | (unsigned int)min(15, q));
    }
    const unsigned int ib = __float_as_uint(ax);
    int e = (int)((ib >> 23) & 0xffu) - 127 + 7;
    int mant = (int)((ib >> 20) & 7u);
    const unsigned int rem = ib & 0xfffffu;
    mant += rem > 0x80000u || (rem == 0x80000u && (mant & 1));
    if (mant == 8) {
        mant = 0;
        ++e;
    }
    if (e > 15 || (e == 15 && mant >= 7)) return (unsigned char)(sign | 0x7eu);
    return (unsigned char)(sign | ((unsigned int)e << 3) | (unsigned int)mant);
}

// E4M3 decode. Subnormals are `m * 2^-9`; normals are assembled as an fp16
// whose exponent range covers e4m3 exactly, so the widen is bit-exact.
__device__ __forceinline__ float e4m3_decode(unsigned char b) {
    if ((b & 0x7fu) == 0x7fu) return __uint_as_float(0x7fc00000u);
    const float sign = (b & 0x80u) ? -1.f : 1.f;
    const int e = (b >> 3) & 15;
    const int m = b & 7;
    if (e == 0) return sign * (float)m * 0.001953125f;
    const int hb = ((b & 0x80u) << 8) | ((e + 8) << 10) | (m << 7);
    return __half2float(__ushort_as_half((unsigned short)hb));
}

// Conversion direction for the templated helpers below.
enum { kF16 = INK_KV_F16, kE4M3 = INK_KV_E4M3 };

// Store one KV element pair into a row at column `d`, converting to the slot
// format. Kept as templates rather than a runtime switch so the append inner
// loop compiles to one store per format.
template <int FMT>
__device__ __forceinline__ void store_pair(unsigned char* krow,
                                           unsigned char* vrow, int d, float k,
                                           float v) {
    if (FMT == kE4M3) {
        krow[d] = e4m3_encode(k);
        vrow[d] = e4m3_encode(v);
    } else {
        ((__half*)krow)[d] = __float2half_rn(k);
        ((__half*)vrow)[d] = __float2half_rn(v);
    }
}

// Load four consecutive head dimensions of one KV row. Each lane of a warp
// covers four columns, so a warp reads 128 f32 values in one 8-byte (fp16) or
// 4-byte (E4M3) request and the decode loop needs no shfl to widen.
template <int FMT>
__device__ __forceinline__ void load4(const char* row, int lane, float out[4]) {
    if (FMT == kE4M3) {
        const unsigned int w = __ldcs((const unsigned int*)(row + lane * 4));
        out[0] = e4m3_decode((unsigned char)(w & 0xffu));
        out[1] = e4m3_decode((unsigned char)((w >> 8) & 0xffu));
        out[2] = e4m3_decode((unsigned char)((w >> 16) & 0xffu));
        out[3] = e4m3_decode((unsigned char)((w >> 24) & 0xffu));
    } else {
        const uint2 p = __ldcs((const uint2*)(row + lane * 8));
        const __half2 h01 = *(__half2*)&p.x;
        const __half2 h23 = *(__half2*)&p.y;
        out[0] = __low2float(h01);
        out[1] = __high2float(h01);
        out[2] = __low2float(h23);
        out[3] = __high2float(h23);
    }
}

// bf16 (the top 16 bits of f32) -> f32, exact. Spelled out instead of using
// `__nv_bfloat16` so the kernels build for sm_61 without the bf16 headers'
// software-emulation detours.
__device__ __forceinline__ float bf16_to_float(unsigned short b) {
    return __uint_as_float((unsigned int)b << 16);
}

// Deterministic IEEE/FMA helpers shared by B=1 `ink_attn_splitw` (clang++)
// and B=2..4 `ink_spec_attn_splitw_b2` / `spec_attn_splitw_causal_b*`
// (nvcc/clang++). Explicit intrinsics guarantee identical rounding across TUs.
__device__ __forceinline__ float dot4_rn(float q0, float q1, float q2, float q3,
                                         const float k[4]) {
    return fmaf(q3, k[3], fmaf(q2, k[2], fmaf(q1, k[1], __fmul_rn(q0, k[0]))));
}

__device__ __forceinline__ float score_rn(float dot, float scale, float bias, float mk) {
    return __fadd_rn(fmaf(dot, scale, bias), mk);
}

__device__ __forceinline__ void online_update_rn(
        float sc, float e, const float vval[4],
        float& m, float& l, float& ax, float& ay, float& az, float& aw) {
    if (sc > -1e29f) {
        if (sc > m) {
            m = sc;
            l = fmaf(l, e, 1.f);
            ax = fmaf(ax, e, vval[0]);
            ay = fmaf(ay, e, vval[1]);
            az = fmaf(az, e, vval[2]);
            aw = fmaf(aw, e, vval[3]);
        } else {
            l = __fadd_rn(l, e);
            ax = fmaf(e, vval[0], ax);
            ay = fmaf(e, vval[1], ay);
            az = fmaf(e, vval[2], az);
            aw = fmaf(e, vval[3], aw);
        }
    }
}

__device__ __forceinline__ void merge_partial2_rn(
        float* pb, float m0, float l0, const float* a0,
        float m1, float l1, float ax, float ay, float az, float aw,
        int lane, int d0) {
    const float mx = fmaxf(m0, m1);
    const float w0 = expf(__fsub_rn(m0, mx));
    const float w1 = expf(__fsub_rn(m1, mx));
    if (lane == 0) {
        pb[0] = mx;
        pb[1] = fmaf(l1, w1, __fmul_rn(l0, w0));
    }
    pb[2 + d0 + 0] = fmaf(ax, w1, __fmul_rn(a0[d0 + 0], w0));
    pb[2 + d0 + 1] = fmaf(ay, w1, __fmul_rn(a0[d0 + 1], w0));
    pb[2 + d0 + 2] = fmaf(az, w1, __fmul_rn(a0[d0 + 2], w0));
    pb[2 + d0 + 3] = fmaf(aw, w1, __fmul_rn(a0[d0 + 3], w0));
}

}  // namespace ink
