// EXL3 Hadamard in/out transforms (DESIGN §5, group 1).
//
// The 128-point butterfly runs in the exact pairwise order of the f64
// reference, scaled by 1/sqrt(128) on both sides (the Sylvester H_128 factor
// of the mul1 format). One WARP owns each 128-block: four in-register
// elements per lane plus five shuffle levels replace the 14-__syncthreads
// shared-memory butterfly (measured 1.2-2.2x on the decode shapes, and
// bit-identical: every stage pairs element e with e^s in the same add/sub
// order as the smem version). Batched variants (grid.y = m) serve the M=4
// verify path: x/xh are [m][k] contiguous with one shared suh, and t holds
// [nky][m][n] with y [m][n].

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr float INV_SQRT128 = 0.08838834764831845f;

// 128-point butterfly across the warp's 128 elements (4 per lane): stages
// 1..3 pair elements inside the lane's registers, stages 4..64 pair across
// lanes (shuffle distance s/4 keeps element e meeting e^s).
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

// xh[row] = H128 * (suh .* x[row]) / sqrt(128); one warp per 128-block.
__global__ void had_in_b_kernel(const float* __restrict__ x, const uint16_t* __restrict__ suh,
                                float* __restrict__ xh, int k, int m) {
    const int seg = blockIdx.x * (blockDim.x >> 5) + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = blockIdx.y;
    const int base = seg * 128;
    if (row >= m || base >= k) return;
    const int e0 = base + lane * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = e0 + i;
        v[i] = (e < k) ? x[static_cast<size_t>(row) * k + e]
                            * __half2float(__ushort_as_half(suh[e]))
                       : 0.f;
    }
    had128_warp(v, lane * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = e0 + i;
        if (e < k) xh[static_cast<size_t>(row) * k + e] = v[i] * INV_SQRT128;
    }
}

// Gated attention-output input Hadamard (M=1): the elementwise gate product is
// rounding-bound before the suh multiply, matching unary_gated_op + had_in.
__global__ void had_in_gated_kernel(const float* __restrict__ a, const float* __restrict__ gate,
                                    const uint16_t* __restrict__ suh, float* __restrict__ xh,
                                    int k) {
    const int seg = blockIdx.x * (blockDim.x >> 5) + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int base = seg * 128;
    if (base >= k) return;
    const int e0 = base + lane * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = e0 + i;
        if (e < k) {
            const float sig = 1.f / (1.f + expf(-gate[e]));
            const float xg = __fmul_rn(a[e], sig);
            v[i] = __fmul_rn(xg, __half2float(__ushort_as_half(suh[e])));
        } else {
            v[i] = 0.f;
        }
    }
    had128_warp(v, lane * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = e0 + i;
        if (e < k) xh[e] = v[i] * INV_SQRT128;
    }
}

// y[row] = svh .* (H128 * (sum_z t[z][row])) / sqrt(128); t partials are
// [nky][m][n] with `tstride` = m*n between z slices. svh is read as uint2
// pairs (8 B aligned: every svh offset in the format is 256 B aligned).
__global__ void had_out_b_kernel(const float* __restrict__ t, const uint16_t* __restrict__ svh,
                                 float* __restrict__ y, int n, int nky, int tstride, int m) {
    const int seg = blockIdx.x * (blockDim.x >> 5) + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = blockIdx.y;
    const int base = seg * 128;
    if (row >= m || base >= n) return;
    const int e0 = base + lane * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = e0 + i;
        float a = 0.f;
        if (e < n) {
            const float* tz = t + static_cast<size_t>(row) * n + e;
            for (int z = 0; z < nky; ++z) a += tz[static_cast<size_t>(z) * tstride];
        }
        v[i] = a;
    }
    had128_warp(v, lane * 4);
    if (e0 >= n) return;
    const bool full = e0 + 3 < n;
    const uint2 sv = full ? *reinterpret_cast<const uint2*>(svh + e0) : make_uint2(0, 0);
    const float hs[4] = {
        __half2float(__ushort_as_half(static_cast<uint16_t>(sv.x & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(sv.x >> 16))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(sv.y & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(sv.y >> 16))),
    };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = e0 + i;
        if (e < n)
            y[static_cast<size_t>(row) * n + e] =
                __fmul_rn(__fmul_rn(v[i], INV_SQRT128),
                    full ? hs[i] : __half2float(__ushort_as_half(svh[e])));
    }
}

}  // namespace

extern "C" void inkwell_exl3_had_in(const void* x, const void* suh, void* xh, int k, void* stream) {
    const dim3 grid(static_cast<unsigned>((k + 511) / 512), 1);
    had_in_b_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(x), static_cast<const uint16_t*>(suh),
        static_cast<float*>(xh), k, 1);
}

extern "C" void inkwell_exl3_had_in_b(const void* x, const void* suh, void* xh, int k, int m,
                                      void* stream) {
    const dim3 grid(static_cast<unsigned>((k + 511) / 512), static_cast<unsigned>(m));
    had_in_b_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(x), static_cast<const uint16_t*>(suh),
        static_cast<float*>(xh), k, m);
}

extern "C" void inkwell_exl3_had_in_gated(const void* a, const void* gate, const void* suh,
                                          void* xh, int k, void* stream) {
    const dim3 grid(static_cast<unsigned>((k + 511) / 512));
    had_in_gated_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(a), static_cast<const float*>(gate),
        static_cast<const uint16_t*>(suh), static_cast<float*>(xh), k);
}

extern "C" void inkwell_exl3_had_out(const void* t, const void* svh, void* y, int n, int nky,
                                     int tstride, void* stream) {
    const dim3 grid(static_cast<unsigned>((n + 511) / 512), 1);
    had_out_b_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(t), static_cast<const uint16_t*>(svh),
        static_cast<float*>(y), n, nky, tstride, 1);
}

extern "C" void inkwell_exl3_had_out_b(const void* t, const void* svh, void* y, int n, int nky,
                                       int tstride, int m, void* stream) {
    const dim3 grid(static_cast<unsigned>((n + 511) / 512), static_cast<unsigned>(m));
    had_out_b_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(t), static_cast<const uint16_t*>(svh),
        static_cast<float*>(y), n, nky, tstride, m);
}
