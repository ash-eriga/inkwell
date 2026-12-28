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
// 1..2 pair elements inside the lane's registers, stages 4..64 pair across
// lanes (shuffle distance s/4 keeps element e meeting e^s). Since ebase is
// lane*4, the sign bit for s>=4 is identical across all 4 elements.
__device__ __forceinline__ void had128_warp(float* __restrict__ v, int lane) {
    {
        const float a0 = __fadd_rn(v[0], v[1]), a1 = __fsub_rn(v[0], v[1]);
        const float a2 = __fadd_rn(v[2], v[3]), a3 = __fsub_rn(v[2], v[3]);
        v[0] = __fadd_rn(a0, a2);
        v[1] = __fadd_rn(a1, a3);
        v[2] = __fsub_rn(a0, a2);
        v[3] = __fsub_rn(a1, a3);
    }
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool neg = (lane & mask) != 0;
        const float o0 = __shfl_xor_sync(0xffffffffu, v[0], mask);
        const float o1 = __shfl_xor_sync(0xffffffffu, v[1], mask);
        const float o2 = __shfl_xor_sync(0xffffffffu, v[2], mask);
        const float o3 = __shfl_xor_sync(0xffffffffu, v[3], mask);
        v[0] = neg ? __fsub_rn(o0, v[0]) : __fadd_rn(v[0], o0);
        v[1] = neg ? __fsub_rn(o1, v[1]) : __fadd_rn(v[1], o1);
        v[2] = neg ? __fsub_rn(o2, v[2]) : __fadd_rn(v[2], o2);
        v[3] = neg ? __fsub_rn(o3, v[3]) : __fadd_rn(v[3], o3);
    }
}

__device__ __forceinline__ void unpack_u2_f16(const uint2 w, float (&s)[4]) {
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
    s[0] = lo.x; s[1] = lo.y; s[2] = hi.x; s[3] = hi.y;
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
    const size_t at = static_cast<size_t>(row) * k + e0;
    if ((k & 3) == 0 && base + 128 <= k
        && ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(xh)) & 15u) == 0
        && (reinterpret_cast<uintptr_t>(suh) & 7u) == 0) {
        const float4 in = __ldg(reinterpret_cast<const float4*>(x + at));
        const uint2 sw = __ldg(reinterpret_cast<const uint2*>(suh + e0));
        float s[4];
        unpack_u2_f16(sw, s);
        float v[4] = {
            __fmul_rn(in.x, s[0]),
            __fmul_rn(in.y, s[1]),
            __fmul_rn(in.z, s[2]),
            __fmul_rn(in.w, s[3]),
        };
        had128_warp(v, lane);
        *reinterpret_cast<float4*>(xh + at) = make_float4(
            __fmul_rn(v[0], INV_SQRT128), __fmul_rn(v[1], INV_SQRT128),
            __fmul_rn(v[2], INV_SQRT128), __fmul_rn(v[3], INV_SQRT128));
        return;
    }
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = e0 + i;
        v[i] = (e < k) ? __fmul_rn(x[static_cast<size_t>(row) * k + e],
                                   __half2float(__ushort_as_half(suh[e])))
                       : 0.f;
    }
    had128_warp(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = e0 + i;
        if (e < k) xh[static_cast<size_t>(row) * k + e] = __fmul_rn(v[i], INV_SQRT128);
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
    if ((k & 3) == 0 && base + 128 <= k
        && ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(gate)
             | reinterpret_cast<uintptr_t>(xh)) & 15u) == 0
        && (reinterpret_cast<uintptr_t>(suh) & 7u) == 0) {
        const float4 av = __ldg(reinterpret_cast<const float4*>(a + e0));
        const float4 gv = __ldg(reinterpret_cast<const float4*>(gate + e0));
        const uint2 sw = __ldg(reinterpret_cast<const uint2*>(suh + e0));
        float s[4];
        unpack_u2_f16(sw, s);
        const float af[4] = {av.x, av.y, av.z, av.w};
        const float gf[4] = {gv.x, gv.y, gv.z, gv.w};
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float sig = 1.f / (1.f + expf(-gf[i]));
            const float xg = __fmul_rn(af[i], sig);
            v[i] = __fmul_rn(xg, s[i]);
        }
        had128_warp(v, lane);
        *reinterpret_cast<float4*>(xh + e0) = make_float4(
            __fmul_rn(v[0], INV_SQRT128), __fmul_rn(v[1], INV_SQRT128),
            __fmul_rn(v[2], INV_SQRT128), __fmul_rn(v[3], INV_SQRT128));
        return;
    }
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
    had128_warp(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = e0 + i;
        if (e < k) xh[e] = __fmul_rn(v[i], INV_SQRT128);
    }
}

// y[row] = svh .* (H128 * (sum_z t[z][row])) / sqrt(128); t partials are
// [nky][m][n] with `tstride` = m*n between z slices.
__global__ void had_out_b_kernel(const float* __restrict__ t, const uint16_t* __restrict__ svh,
                                 float* __restrict__ y, int n, int nky, int tstride, int m) {
    const int seg = blockIdx.x * (blockDim.x >> 5) + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = blockIdx.y;
    const int base = seg * 128;
    if (row >= m || base >= n) return;
    const int e0 = base + lane * 4;
    if ((n & 3) == 0 && (tstride & 3) == 0 && base + 128 <= n
        && ((reinterpret_cast<uintptr_t>(t) | reinterpret_cast<uintptr_t>(y)) & 15u) == 0
        && (reinterpret_cast<uintptr_t>(svh) & 7u) == 0) {
        const size_t at = static_cast<size_t>(row) * n + e0;
        const float* tz = t + at;
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int z = 0; z < nky; ++z) {
            const float4 tv = __ldg(reinterpret_cast<const float4*>(tz + static_cast<size_t>(z) * tstride));
            v[0] += tv.x;
            v[1] += tv.y;
            v[2] += tv.z;
            v[3] += tv.w;
        }
        had128_warp(v, lane);
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + e0));
        float hs[4];
        unpack_u2_f16(sv, hs);
        *reinterpret_cast<float4*>(y + at) = make_float4(
            __fmul_rn(__fmul_rn(v[0], INV_SQRT128), hs[0]),
            __fmul_rn(__fmul_rn(v[1], INV_SQRT128), hs[1]),
            __fmul_rn(__fmul_rn(v[2], INV_SQRT128), hs[2]),
            __fmul_rn(__fmul_rn(v[3], INV_SQRT128), hs[3]));
        return;
    }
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
    had128_warp(v, lane);
    if (e0 >= n) return;
    const bool full = e0 + 3 < n;
    const uint2 sv = full ? *reinterpret_cast<const uint2*>(svh + e0) : make_uint2(0, 0);
    float hs[4];
    unpack_u2_f16(sv, hs);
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
    const dim3 grid(static_cast<unsigned>((k + 255) / 256), 1);
    had_in_b_kernel<<<grid, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(x), static_cast<const uint16_t*>(suh),
        static_cast<float*>(xh), k, 1);
}

extern "C" void inkwell_exl3_had_in_b(const void* x, const void* suh, void* xh, int k, int m,
                                      void* stream) {
    const dim3 grid(static_cast<unsigned>((k + 255) / 256), static_cast<unsigned>(m));
    had_in_b_kernel<<<grid, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(x), static_cast<const uint16_t*>(suh),
        static_cast<float*>(xh), k, m);
}

extern "C" void inkwell_exl3_had_in_gated(const void* a, const void* gate, const void* suh,
                                          void* xh, int k, void* stream) {
    const dim3 grid(static_cast<unsigned>((k + 255) / 256));
    had_in_gated_kernel<<<grid, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(a), static_cast<const float*>(gate),
        static_cast<const uint16_t*>(suh), static_cast<float*>(xh), k);
}

extern "C" void inkwell_exl3_had_out(const void* t, const void* svh, void* y, int n, int nky,
                                     int tstride, void* stream) {
    const dim3 grid(static_cast<unsigned>((n + 255) / 256), 1);
    had_out_b_kernel<<<grid, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(t), static_cast<const uint16_t*>(svh),
        static_cast<float*>(y), n, nky, tstride, 1);
}

extern "C" void inkwell_exl3_had_out_b(const void* t, const void* svh, void* y, int n, int nky,
                                       int tstride, int m, void* stream) {
    const dim3 grid(static_cast<unsigned>((n + 255) / 256), static_cast<unsigned>(m));
    had_out_b_kernel<<<grid, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(t), static_cast<const uint16_t*>(svh),
        static_cast<float*>(y), n, nky, tstride, m);
}
