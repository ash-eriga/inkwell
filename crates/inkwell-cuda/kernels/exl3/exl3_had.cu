// EXL3 Hadamard in/out transforms (DESIGN §5, group 1).
//
// Ported from Inkwell HEAD kernels.cu. The 128-point butterfly runs in f32
// shared memory in the exact pairwise order of the f64 reference, scaled by
// 1/sqrt(128) on both sides (the Sylvester H_128 factor of the mul1 format).
// Batched variants (grid.y = m) serve the M=4 verify path: x/xh are [m][k]
// contiguous with one shared suh, and t holds [nky][m][n] with y [m][n].

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr float INV_SQRT128 = 0.08838834764831845f;

__device__ __forceinline__ void had128_butterfly(float* sm, int t) {
#pragma unroll
    for (int s = 1; s < 128; s <<= 1) {
        const float u = (t & s) ? sm[t - s] - sm[t] : sm[t] + sm[t + s];
        __syncthreads();
        sm[t] = u;
        __syncthreads();
    }
}

// xh[row] = H128 * (suh .* x[row]) / sqrt(128); one block per 128-block.
__global__ void had_in_b_kernel(const float* __restrict__ x, const uint16_t* __restrict__ suh,
                                float* __restrict__ xh, int k, int m) {
    extern __shared__ float sm[];
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    const int t = threadIdx.x;
    const int base = blk * 128;
    const int e = base + t;
    float v = 0.f;
    if (e < k) v = x[static_cast<size_t>(row) * k + e] * __half2float(__ushort_as_half(suh[e]));
    sm[t] = v;
    __syncthreads();
    had128_butterfly(sm, t);
    if (e < k) xh[static_cast<size_t>(row) * k + e] = sm[t] * INV_SQRT128;
}

// Gated attention-output input Hadamard (M=1): the elementwise gate product is
// rounding-bound before the suh multiply, matching unary_gated_op + had_in.
__global__ void had_in_gated_kernel(const float* __restrict__ a, const float* __restrict__ gate,
                                    const uint16_t* __restrict__ suh, float* __restrict__ xh,
                                    int k) {
    extern __shared__ float sm[];
    const int blk = blockIdx.x;
    const int t = threadIdx.x;
    const int base = blk * 128;
    const int i = base + t;
    float v = 0.f;
    if (i < k) {
        const float sig = 1.f / (1.f + expf(-gate[i]));
        const float xg = __fmul_rn(a[i], sig);
        v = __fmul_rn(xg, __half2float(__ushort_as_half(suh[i])));
    }
    sm[t] = v;
    __syncthreads();
    had128_butterfly(sm, t);
    if (i < k) xh[i] = sm[t] * INV_SQRT128;
}

// y[row] = svh .* (H128 * (sum_z t[z][row])) / sqrt(128); t partials are
// [nky][m][n] with `tstride` = m*n between z slices.
__global__ void had_out_b_kernel(const float* __restrict__ t, const uint16_t* __restrict__ svh,
                                 float* __restrict__ y, int n, int nky, int tstride, int m) {
    extern __shared__ float sm[];
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    const int th = threadIdx.x;
    const int base = blk * 128;
    const int c = base + th;
    float v = 0.f;
    if (c < n) {
        const float* tz = t + static_cast<size_t>(row) * n + c;
        for (int z = 0; z < nky; ++z) v += tz[static_cast<size_t>(z) * tstride];
    }
    sm[th] = v;
    __syncthreads();
    had128_butterfly(sm, th);
    if (c < n)
        y[static_cast<size_t>(row) * n + c] =
            sm[th] * INV_SQRT128 * __half2float(__ushort_as_half(svh[c]));
}

}  // namespace

extern "C" void inkwell_exl3_had_in(const void* x, const void* suh, void* xh, int k, void* stream) {
    const dim3 grid(static_cast<unsigned>((k + 127) / 128), 1);
    had_in_b_kernel<<<grid, 128, 512, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(x), static_cast<const uint16_t*>(suh),
        static_cast<float*>(xh), k, 1);
}

extern "C" void inkwell_exl3_had_in_b(const void* x, const void* suh, void* xh, int k, int m,
                                      void* stream) {
    const dim3 grid(static_cast<unsigned>((k + 127) / 128), static_cast<unsigned>(m));
    had_in_b_kernel<<<grid, 128, 512, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(x), static_cast<const uint16_t*>(suh),
        static_cast<float*>(xh), k, m);
}

extern "C" void inkwell_exl3_had_in_gated(const void* a, const void* gate, const void* suh,
                                          void* xh, int k, void* stream) {
    const dim3 grid(static_cast<unsigned>(k / 128));
    had_in_gated_kernel<<<grid, 128, 512, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(a), static_cast<const float*>(gate),
        static_cast<const uint16_t*>(suh), static_cast<float*>(xh), k);
}

extern "C" void inkwell_exl3_had_out(const void* t, const void* svh, void* y, int n, int nky,
                                     int tstride, void* stream) {
    const dim3 grid(static_cast<unsigned>((n + 127) / 128), 1);
    had_out_b_kernel<<<grid, 128, 512, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(t), static_cast<const uint16_t*>(svh),
        static_cast<float*>(y), n, nky, tstride, 1);
}

extern "C" void inkwell_exl3_had_out_b(const void* t, const void* svh, void* y, int n, int nky,
                                       int tstride, int m, void* stream) {
    const dim3 grid(static_cast<unsigned>((n + 127) / 128), static_cast<unsigned>(m));
    had_out_b_kernel<<<grid, 128, 512, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(t), static_cast<const uint16_t*>(svh),
        static_cast<float*>(y), n, nky, tstride, m);
}
