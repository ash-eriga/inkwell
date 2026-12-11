// Inkling loop glue that is not already in kernels/shared/elementwise.cu:
// the logit softcap, the two clip variants, and the short-conv K/V
// projection.
//
// Ported from Inkwell HEAD kernels.cu `inkwell_softcap` (:77), `inkwell_clip`
// (:42), `inkwell_clip_l2` (:8555) and `inkwell_kv_sconv_batched` (:8706).
// rmsnorm / add / silu_mul / rope_partial live in the shared group; the MoE
// expert epilogues (situ_pair / swiglu_pair / expert_wsum) live in the EXL3
// group (src/exl3.rs) and are not duplicated here.

#include <cstdint>
#include <cuda_runtime.h>

#include "inkling.h"
#include "inkling_common.cuh"

namespace {

constexpr int kReduce = 256;

// y = cap * tanh(x / cap), in place. tanhf has no fast-math sibling in play
// here (-ffp-contract=fast only), so +-inf maps to +-cap and NaN stays NaN.
__global__ void ink_softcap(float* __restrict__ x, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

// Row clip: optional per-channel scale, then scale the whole row down to the
// threshold L2 norm. The 1e-6 keeps an all-zero row from dividing by zero.
__global__ void ink_clip(float* __restrict__ x, const float* __restrict__ scale,
                         int dim, int n_rows, float threshold) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    float* row = x + (size_t)r * dim;
    const int t = threadIdx.x;
    __shared__ float sm[kReduce];
    if (scale != nullptr) {
        for (int i = t; i < dim; i += blockDim.x) row[i] *= scale[i];
    }
    __syncthreads();
    float acc = 0.f;
    for (int i = t; i < dim; i += blockDim.x) acc += row[i] * row[i];
    sm[t] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) sm[t] += sm[t + s];
        __syncthreads();
    }
    const float norm = sqrtf(sm[0]);
    const float f = fminf(threshold / (norm + 1e-6f), 1.f);
    for (int i = t; i < dim; i += blockDim.x) row[i] *= f;
}

// Per-column clip: y = (x * w) * min(1, thr / (|x * w|[col] + 1e-6)).
// The donor kernel gave each thread one element, so it silently dropped
// columns longer than the block; the strided loop here covers any `d` while
// keeping the same reduction order for `d <= blockDim.x`.
__global__ void ink_clip_l2(const float* __restrict__ x,
                            const float* __restrict__ w, float* __restrict__ y,
                            int d, float thr) {
    const int h = blockIdx.x;
    const int i = threadIdx.x;
    const float* xr = x + (size_t)h * d;
    __shared__ float red[kReduce / 32];
    __shared__ float fshr;
    float v = 0.f;
    for (int k = i; k < d; k += blockDim.x) {
        float c = xr[k];
        if (w != nullptr) c *= w[(size_t)h * d + k];
        v += c * c;
    }
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if ((i & 31) == 0) red[i >> 5] = v;
    __syncthreads();
    if (i == 0) {
        float n = red[0];
        for (int j = 1; j < int(kReduce / 32); ++j) n += red[j];
        fshr = fminf(1.f, thr / (sqrtf(n) + 1e-6f));
    }
    __syncthreads();
    const float f = fshr;
    for (int k = i; k < d; k += blockDim.x) {
        float c = xr[k];
        if (w != nullptr) c *= w[(size_t)h * d + k];
        y[(size_t)h * d + k] = c * f;
    }
}

// Short-conv projection: dst[r] = sum_c bf16(w[r][c]) * input[c] over the
// 2 * ncols2 interleaved columns, one block per row, one launch for K and V
// (blockIdx.y). Reduction order is the donor's: 256 strided lanes, then a
// warp shuffle tree, then one cross-warp pass.
__global__ void ink_kv_sconv(const unsigned short* __restrict__ wk,
                             const unsigned short* __restrict__ wv,
                             const float* __restrict__ xk,
                             const float* __restrict__ xv,
                             float* __restrict__ dk, float* __restrict__ dv,
                             int nrows, int ncols2) {
    const unsigned short* wrow = blockIdx.y ? wv : wk;
    const float* y = blockIdx.y ? xv : xk;
    float* dst = blockIdx.y ? dv : dk;
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    __shared__ float buf[32];
    if (tid < 32) buf[tid] = 0.f;
    __syncthreads();

    const float2* y2 = (const float2*)y;
    const unsigned int* w2 = (const unsigned int*)wrow;
    float sum = 0.f;
    if (r < nrows) {
        const size_t base = (size_t)r * ncols2;
        for (int col2 = tid; col2 < ncols2; col2 += kReduce) {
            const float2 xy = __ldg(&y2[col2]);
            const unsigned int tw = __ldg(&w2[base + col2]);
            sum += ink::bf16_to_float((unsigned short)(tw & 0xffffu)) * xy.x;
            sum += ink::bf16_to_float((unsigned short)(tw >> 16)) * xy.y;
        }
    }
    for (int m = 16; m > 0; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
    if (lane == 0) buf[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = buf[lane];
        for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
        if (lane == 0 && r < nrows) dst[r] = v;
    }
}

}  // namespace

extern "C" {

void inkwell_softcap(float* x, int n, float cap, void* stream) {
    const int block = 256;
    const int grid = (n + block - 1) / block;
    ink_softcap<<<grid, block, 0, (cudaStream_t)stream>>>(x, n, cap);
}

void inkwell_clip(float* x, const float* scale, int dim, int n_rows,
                  float threshold, void* stream) {
    ink_clip<<<dim3((unsigned)n_rows), kReduce, 0, (cudaStream_t)stream>>>(
        x, scale, dim, n_rows, threshold);
}

void inkwell_clip_l2(const float* x, const float* w, float* y, int d, int h,
                     float threshold, void* stream) {
    ink_clip_l2<<<dim3((unsigned)h), kReduce, 0, (cudaStream_t)stream>>>(x, w, y, d,
                                                                        threshold);
}

void inkwell_kv_sconv(const void* wk, const void* wv, const float* xk,
                      const float* xv, float* dk, float* dv, int nrows,
                      int ncols2, void* stream) {
    const dim3 g((unsigned)nrows, 2);
    ink_kv_sconv<<<g, kReduce, 0, (cudaStream_t)stream>>>(
        (const unsigned short*)wk, (const unsigned short*)wv, xk, xv, dk, dv, nrows,
        ncols2);
}

}  // extern "C"
