// Shared device helpers for the Qwen4 kernel group (DeltaNet, attention, QSA,
// hyper-connections, Engram/PLE, MoE router).
//
// The arithmetic here is the reference's, not an approximation of it: f64
// reductions are spelled in ordered PTX because clang's `__fadd_rn` family is
// float-only (it silently narrows a double) and a plain `a * b + c` is fused by
// `-ffp-contract=fast` into one rounding where the host takes two.
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float q4_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float q4_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// Block sum/max. `scratch` needs 33 floats: slots 0..31 take the per-warp
// partials, slot 32 broadcasts the total.
__device__ __forceinline__ float q4_block_sum(float v, float* scratch) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = (blockDim.x + 31) >> 5;
    v = q4_warp_sum(v);
    if (lane == 0) {
        scratch[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        float total = (lane < n_warps) ? scratch[lane] : 0.0f;
        total = q4_warp_sum(total);
        if (lane == 0) {
            scratch[32] = total;
        }
    }
    __syncthreads();
    return scratch[32];
}

__device__ __forceinline__ float q4_block_max(float v, float* scratch) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = (blockDim.x + 31) >> 5;
    v = q4_warp_max(v);
    if (lane == 0) {
        scratch[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        float total = (lane < n_warps) ? scratch[lane] : -INFINITY;
        total = q4_warp_max(total);
        if (lane == 0) {
            scratch[32] = total;
        }
    }
    __syncthreads();
    return scratch[32];
}

__device__ __forceinline__ float q4_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// The host's sigmoid: `1 / (1 + exp(-x))` with `exp` in double rounded once.
// CUDA's `expf` is a different function and moves a gate by a ulp on ~12% of
// inputs, which is enough to break a bit-exact comparison against the host.
__device__ __forceinline__ float q4_sigmoid_host(float x) {
    return 1.0f / (1.0f + (float)exp(-(double)x));
}

// Exact f64 round-to-nearest, in PTX.
__device__ __forceinline__ double q4_dadd(double a, double b) {
    double r;
    asm("add.rn.f64 %0, %1, %2;" : "=d"(r) : "d"(a), "d"(b));
    return r;
}

__device__ __forceinline__ double q4_dmul(double a, double b) {
    double r;
    asm("mul.rn.f64 %0, %1, %2;" : "=d"(r) : "d"(a), "d"(b));
    return r;
}

__device__ __forceinline__ double q4_ddiv(double a, double b) {
    double r;
    asm("div.rn.f64 %0, %1, %2;" : "=d"(r) : "d"(a), "d"(b));
    return r;
}

// The square of an f32 is exact in f64, so this rounds exactly where the host's
// mul-then-add does, in one dependent instruction.
__device__ __forceinline__ double q4_dfma(double a, double b, double c) {
    double r;
    asm("fma.rn.f64 %0, %1, %2, %3;" : "=d"(r) : "d"(a), "d"(b), "d"(c));
    return r;
}

__device__ __forceinline__ double q4_dsqrt(double a) {
    double r;
    asm("sqrt.rn.f64 %0, %1;" : "=d"(r) : "d"(a));
    return r;
}

// Q8_0 KV cell: fp16 scale then 32 int8 values (the ggml block layout).
struct __align__(2) q4_kv_q8_block {
    __half d;
    signed char qs[32];
};
