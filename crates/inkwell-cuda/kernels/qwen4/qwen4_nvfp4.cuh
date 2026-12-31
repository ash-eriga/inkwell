#pragma once
#include <cuda_runtime.h>
#include <math.h>

namespace q4_nvfp4 {

constexpr int cell_bytes = 576;
constexpr int id_stride = 2056;
constexpr int channels = 512;

static __device__ __constant__ float scales[128] = {
    0.f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.f, 2.25f, 2.5f, 2.75f, 3.f, 3.25f, 3.5f, 3.75f,
    4.f, 4.5f, 5.f, 5.5f, 6.f, 6.5f, 7.f, 7.5f,
    8.f, 9.f, 10.f, 11.f, 12.f, 13.f, 14.f, 15.f,
    16.f, 18.f, 20.f, 22.f, 24.f, 26.f, 28.f, 30.f,
    32.f, 36.f, 40.f, 44.f, 48.f, 52.f, 56.f, 60.f,
    64.f, 72.f, 80.f, 88.f, 96.f, 104.f, 112.f, 120.f,
    128.f, 144.f, 160.f, 176.f, 192.f, 208.f, 224.f, 240.f,
    256.f, 288.f, 320.f, 352.f, 384.f, 416.f, 448.f, 0.f,
};

__device__ __forceinline__ float scale(unsigned x) {
    return x < 128 ? scales[x] : 0.f;
}

// E4M3FN decode for the attention staging paths, where lanes hit many distinct
// scale bytes and a divergent constant-cache lookup serialises per address.
__device__ __forceinline__ float scale_fast(unsigned b) {
    if (b == 0u || b >= 127u) return 0.f;
    const unsigned e = b >> 3;
    const unsigned m = b & 7u;
    if (e == 0u) return float(m) * (1.0f / 512.0f);
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ unsigned encode_scale(float x) {
    if (!(x > 0.f)) return 0;
    if (x >= 448.f) return 126;
    unsigned lo = 0, hi = 126;
    while (lo + 1 < hi) {
        const unsigned mid = (lo + hi) >> 1;
        if (scales[mid] < x) lo = mid;
        else hi = mid;
    }
    const float d_lo = x - scales[lo], d_hi = scales[hi] - x;
    const unsigned nearest = d_lo < d_hi || (d_lo == d_hi && !(lo & 1)) ? lo : hi;
    return nearest ? nearest : 1;
}

__device__ __forceinline__ unsigned encode(float v, float s) {
    if (s == 0.f) return 0;
    const float x = __fdiv_rn(fabsf(v), s);
    const unsigned mag = (x > .25f) + (x >= .75f) + (x > 1.25f) +
        (x >= 1.75f) + (x > 2.5f) + (x >= 3.5f) + (x > 5.f);
    return mag ? mag | (v < 0.f ? 8u : 0u) : 0u;
}

__device__ __forceinline__ float decode(unsigned nibble, float s) {
    const unsigned mag = nibble & 7;
    const float a = 0.5f * float((0xc8643210u >> (mag * 4)) & 15u);
    return (nibble & 8) && a != 0.f ? -a * s : a * s;
}

__device__ __forceinline__ float load(const unsigned char* cell, int head, int d, bool value) {
    const int at = head * 256 + d;
    const unsigned code = __ldg(cell + (value ? 256 : 0) + at / 2);
    const unsigned sc = __ldg(cell + (value ? 544 : 512) + at / 16);
    return decode((code >> ((at & 1) * 4)) & 15, scale(sc));
}

}  // namespace q4_nvfp4
