// Warp-level Hadamard and Q8 activation helpers shared by the prefill kernels
// (exl3_prefill_k.cuh, exl3_grouped.cuh and inkling_prefill_rows.cu).
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr float PF_INV_SQRT128 = 0.08838834764831845f;

// 128-dim Hadamard via four in-register elements per lane plus five warp
// shuffle levels; same butterfly order as the smem version.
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

// Scales a transformed segment by 1/sqrt(128) and stores it as Q8 words plus
// one {scale, scale * sum} pair per 32 elements.
__device__ __forceinline__ void store_q8_warp(float (&v)[4], size_t at, int lane,
    int* q, float2* scales) {
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __fmul_rn(v[i], PF_INV_SQRT128);
        amax = fmaxf(amax, fabsf(v[i]));
    }
#pragma unroll
    for (int mask = 1; mask <= 4; mask <<= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    const float inv = amax > 0.f ? 127.f / amax : 0.f;
    unsigned word = 0;
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int qi = max(-127, min(127, __float2int_rn(v[i] * inv)));
        word |= (static_cast<unsigned>(qi) & 255u) << (8*i);
        sum += qi;
    }
    q[at / 4] = static_cast<int>(word);
#pragma unroll
    for (int mask = 1; mask <= 4; mask <<= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, mask);
    if ((lane & 7) == 0) {
        const float scale = amax / 127.f;
        scales[at / 32] = make_float2(scale, scale * static_cast<float>(sum));
    }
}

}  // namespace
