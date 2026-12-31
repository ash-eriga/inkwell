// Unmerged LoRA delta: y += scale * B * (A * xv), f32 throughout.
//
// The adapter stays separate from the EXL3 weight, so its precision never
// passes through the trellis quantizer. `xv` is `x`, or `x * sigmoid(gate)`
// for the gated attention output (the same rounding order as
// had_in_gated_kernel in exl3/exl3_had.cu).
//
// Both kernels are plain launches on the caller's stream with caller-owned
// scratch: no host sync and no allocation, so they are graph-capture safe.

#include "inkwell_cuda.h"

#include <cuda_runtime.h>

#include <cmath>

namespace {

constexpr int LORA_DOWN_THREADS = 128;
constexpr int LORA_DOWN_WARPS = LORA_DOWN_THREADS / 32;
constexpr int LORA_UP_THREADS = 256;

// tmp[row][p] = sum_i a[p][i] * xv[row][i]; one block per (p, row).
template <bool GATED>
__global__ void lora_down_f32_kernel(const float* __restrict__ x,
                                     const float* __restrict__ gate,
                                     const float* __restrict__ a,
                                     float* __restrict__ tmp, int k, int r) {
    __shared__ float part[LORA_DOWN_WARPS];
    const int p = blockIdx.x;
    const int row = blockIdx.y;
    const float* ar = a + static_cast<size_t>(p) * k;
    const float* xr = x + static_cast<size_t>(row) * k;
    const float* gr = GATED ? gate + static_cast<size_t>(row) * k : nullptr;

    float acc = 0.f;
    for (int i = threadIdx.x; i < k; i += LORA_DOWN_THREADS) {
        float v = xr[i];
        if (GATED) {
            const float sig = 1.f / (1.f + expf(-gr[i]));
            v = __fmul_rn(v, sig);
        }
        acc = fmaf(__ldg(&ar[i]), v, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if ((threadIdx.x & 31) == 0) {
        part[threadIdx.x >> 5] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        tmp[static_cast<size_t>(row) * r + p] =
            (part[0] + part[1]) + (part[2] + part[3]);
    }
}

// y[row][j] += scale * sum_p b[j][p] * tmp[row][p]; one thread per (row, j).
__global__ void lora_up_add_f32_kernel(const float* __restrict__ b,
                                       const float* __restrict__ tmp,
                                       float* __restrict__ y, int n, int r,
                                       float scale) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) {
        return;
    }
    const int row = blockIdx.y;
    const float* br = b + static_cast<size_t>(j) * r;
    const float* tr = tmp + static_cast<size_t>(row) * r;
    float acc = 0.f;
    for (int p = 0; p < r; ++p) {
        acc = fmaf(__ldg(&br[p]), tr[p], acc);
    }
    float* out = y + static_cast<size_t>(row) * n + j;
    *out = fmaf(scale, acc, *out);
}

}  // namespace

extern "C" void inkwell_lora_add_f32(const float* x, const float* gate,
                                     const float* a, const float* b, float* tmp,
                                     float* y, int m, int k, int n, int r,
                                     float scale, void* stream) {
    if (scale == 0.0f || m <= 0 || k <= 0 || n <= 0 || r <= 0) {
        return;
    }
    const auto st = static_cast<cudaStream_t>(stream);
    const dim3 down(static_cast<unsigned>(r), static_cast<unsigned>(m));
    if (gate != nullptr) {
        lora_down_f32_kernel<true><<<down, LORA_DOWN_THREADS, 0, st>>>(
            x, gate, a, tmp, k, r);
    } else {
        lora_down_f32_kernel<false><<<down, LORA_DOWN_THREADS, 0, st>>>(
            x, gate, a, tmp, k, r);
    }
    const dim3 up((static_cast<unsigned>(n) + LORA_UP_THREADS - 1) / LORA_UP_THREADS,
                  static_cast<unsigned>(m));
    lora_up_add_f32_kernel<<<up, LORA_UP_THREADS, 0, st>>>(b, tmp, y, n, r, scale);
}
