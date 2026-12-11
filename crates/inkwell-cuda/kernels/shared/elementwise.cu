// Foundational shared kernels (DESIGN §5, group 4).
//
// f32 math throughout; no fast-math flags are in force (-ffp-contract=fast
// only), so NaN/Inf propagate exactly like host f32.

#include "inkwell_cuda.h"

#include <cuda_runtime.h>

#include <cmath>

namespace {

// One block per row: 256 threads stride the row, block-reduce the sum of
// squares in shared memory, then scale. Matches the f64 refop within the
// parity gates: the reduction accumulates in f32 over at most ~8k squares,
// which the suite's SQNR gate covers.
constexpr int RMSNORM_THREADS = 256;

__global__ void rmsnorm_f32_kernel(const float* __restrict__ x,
                                   const float* __restrict__ w,
                                   float* __restrict__ y, int n, float eps) {
    __shared__ float sh[RMSNORM_THREADS / 32];
    const int row = blockIdx.x;
    const float* xr = x + (size_t)row * n;
    float* yr = y + (size_t)row * n;

    float acc = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i];
        acc += v * v;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if ((threadIdx.x & 31) == 0) {
        sh[threadIdx.x >> 5] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int i = 0; i < blockDim.x / 32; ++i) {
            total += sh[i];
        }
        sh[0] = rsqrtf(total / (float)n + eps);
    }
    __syncthreads();
    const float inv = sh[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        yr[i] = xr[i] * inv * w[i];
    }
}

__global__ void add_f32_kernel(const float* __restrict__ x,
                               const float* __restrict__ y,
                               float* __restrict__ z, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        z[i] = x[i] + y[i];
    }
}

__global__ void silu_mul_f32_kernel(const float* __restrict__ x,
                                    const float* __restrict__ y,
                                    float* __restrict__ z, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = x[i];
        // expf saturates like IEEE f32 exp at the extremes; no fast-math.
        z[i] = g / (1.0f + expf(-g)) * y[i];
    }
}

// One thread per rotary pair. Positions come from pos_offset + row (decode
// and prefill both address a contiguous position window).
__global__ void rope_partial_f32_kernel(float* __restrict__ x, int dim,
                                        int n_rot, float log2_base,
                                        int pos_offset) {
    const int row = blockIdx.x;
    const int pair = threadIdx.x;
    if (pair >= n_rot) {
        return;
    }
    // theta = pos * base^(-2*pair/n_rot); exp2f/log2f keep ~1-ulp accuracy
    // without any fast-math approximation (__powf is deliberately avoided).
    const float inv_freq =
        exp2f(-(2.0f * (float)pair / (float)n_rot) * log2_base);
    const float theta = (float)(pos_offset + row) * inv_freq;
    const float c = cosf(theta);
    const float s = sinf(theta);
    float* r = x + (size_t)row * dim;
    const float a = r[2 * pair];
    const float b = r[2 * pair + 1];
    r[2 * pair] = a * c - b * s;
    r[2 * pair + 1] = a * s + b * c;
}

}  // namespace

extern "C" {

void inkwell_rmsnorm_f32(const float* x, const float* w, float* y, int rows,
                         int n, float eps, void* stream) {
    const dim3 grid(rows);
    rmsnorm_f32_kernel<<<grid, RMSNORM_THREADS, 0, (cudaStream_t)stream>>>(
        x, w, y, n, eps);
}

void inkwell_add_f32(const float* x, const float* y, float* z, int n,
                     void* stream) {
    const int block = 256;
    const int grid = (n + block - 1) / block;
    add_f32_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(x, y, z, n);
}

void inkwell_silu_mul_f32(const float* x, const float* y, float* z, int n,
                          void* stream) {
    const int block = 256;
    const int grid = (n + block - 1) / block;
    silu_mul_f32_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(x, y, z, n);
}

void inkwell_rope_partial_f32(float* x, int rows, int n_rot, float base,
                              int pos_offset, void* stream) {
    const dim3 grid(rows);
    const int block = 32 * ((n_rot + 31) / 32);
    const float log2_base = log2f(base);
    rope_partial_f32_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        x, 2 * n_rot, n_rot, log2_base, pos_offset);
}

}  // extern "C"
