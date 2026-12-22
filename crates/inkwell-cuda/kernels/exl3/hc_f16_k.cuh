#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace q4_hc {

template <int ROWS, bool HC_ACT = false, int OUT = 1, int FIXED_K = 0>
__device__ __forceinline__ void gemv_f16_vec_body(const unsigned short* __restrict__ w,
                                                  const float* __restrict__ x,
                                                  float* __restrict__ y, int n, int k) {
    const int col = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * OUT;
    const int lane = threadIdx.x & 31;
    if (col >= n) return;
    const int kk = FIXED_K ? FIXED_K : k;
    const auto* weights = reinterpret_cast<const uint4*>(w + static_cast<size_t>(col) * kk);
    float acc[OUT][ROWS] = {};
    const auto dot = [&](int c) {
        float2 wv[OUT][4];
#pragma unroll
        for (int o = 0; o < OUT; ++o) {
            const uint4 pack = __ldg(weights + o * (kk / 8) + c / 8);
            const uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
#pragma unroll
            for (int j = 0; j < 4; ++j)
                wv[o][j] = __half22float2(__halves2half2(__ushort_as_half(words[j] & 65535u),
                                                       __ushort_as_half(words[j] >> 16)));
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const auto* at = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * kk + c);
            const float4 a = __ldg(at), b = __ldg(at + 1);
#pragma unroll
            for (int o = 0; o < OUT; ++o) {
                acc[o][r] = fmaf(wv[o][0].x, a.x, acc[o][r]);
                acc[o][r] = fmaf(wv[o][0].y, a.y, acc[o][r]);
                acc[o][r] = fmaf(wv[o][1].x, a.z, acc[o][r]);
                acc[o][r] = fmaf(wv[o][1].y, a.w, acc[o][r]);
                acc[o][r] = fmaf(wv[o][2].x, b.x, acc[o][r]);
                acc[o][r] = fmaf(wv[o][2].y, b.y, acc[o][r]);
                acc[o][r] = fmaf(wv[o][3].x, b.z, acc[o][r]);
                acc[o][r] = fmaf(wv[o][3].y, b.w, acc[o][r]);
            }
        }
    };
    const int full = kk & ~255;
    if (kk == 256) {
        dot(lane * 8);
    } else {
        for (int base = 0; base < full; base += 256) dot(base + lane * 8);
        if (full + lane * 8 < kk) dot(full + lane * 8);
    }
    if constexpr (FIXED_K == 0) {
#pragma unroll
        for (int o = 0; o < OUT; ++o) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    acc[o][r] += __shfl_xor_sync(0xffffffffu, acc[o][r], off);
                if (lane == 0) {
                    float v = acc[o][r];
                    if constexpr (HC_ACT) {
                        v *= 0.25f;
                        v = v / (1.0f + expf(-v));
                    }
                    y[static_cast<size_t>(r) * n + col + o] = v;
                }
            }
        }
        return;
    }
#pragma unroll
    for (int o = 0; o < OUT; ++o)
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                acc[o][r] += __shfl_xor_sync(0xffffffffu, acc[o][r], off);
            // Preserve the serial epilogue's lane-zero result even for NaNs.
            acc[o][r] = __shfl_sync(0xffffffffu, acc[o][r], 0);
        }
    float v = 0.0f;
#pragma unroll
    for (int o = 0; o < OUT; ++o)
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
            v = (lane == o * ROWS + r) ? acc[o][r] : v;
    if (lane < OUT * ROWS) {
        const int o = lane / ROWS;
        const int r = lane - o * ROWS;
        if constexpr (HC_ACT) {
            v *= 0.25f;
            v = v / (1.0f + expf(-v));
        }
        y[static_cast<size_t>(r) * n + col + o] = v;
    }
}

template <int ROWS, bool HC_ACT = false, int OUT = 1, int FIXED_K = 0>
__global__ void gemv_f16_vec_kernel(const unsigned short* __restrict__ w,
                                   const float* __restrict__ x,
                                   float* __restrict__ y, int n, int k) {
    gemv_f16_vec_body<ROWS, HC_ACT, OUT, FIXED_K>(w, x, y, n, k);
}

// Narrow launches need more CTAs without changing the per-lane sum or xor tree.
template <int ROWS, int K>
__device__ __forceinline__ void gemv_f16_rowsplit_body(const unsigned short* __restrict__ w,
                                                       const float* __restrict__ x,
                                                       float* __restrict__ y, int n, int k) {
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int col = idx / ROWS;
    const int row = idx - col * ROWS;
    if (col >= n) return;
    const auto* weights = reinterpret_cast<const uint4*>(w + static_cast<size_t>(col) * K);
    const auto* xr = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * K);
    float acc = 0.0f;
#pragma unroll
    for (int it = 0; it < K / 256; ++it) {
        const uint4 pack = __ldg(weights + it * 32 + lane);
        const uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
        float2 wv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            wv[j] = __half22float2(__halves2half2(__ushort_as_half(words[j] & 65535u),
                                                 __ushort_as_half(words[j] >> 16)));
        const int q = it * 64 + lane * 2;
        const float4 a = __ldg(xr + q);
        const float4 b = __ldg(xr + q + 1);
        acc = fmaf(wv[0].x, a.x, acc);
        acc = fmaf(wv[0].y, a.y, acc);
        acc = fmaf(wv[1].x, a.z, acc);
        acc = fmaf(wv[1].y, a.w, acc);
        acc = fmaf(wv[2].x, b.x, acc);
        acc = fmaf(wv[2].y, b.y, acc);
        acc = fmaf(wv[3].x, b.z, acc);
        acc = fmaf(wv[3].y, b.w, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) y[static_cast<size_t>(row) * n + col] = acc;
}

template <int ROWS, int K>
__global__ void gemv_f16_rowsplit(const unsigned short* __restrict__ w,
                                  const float* __restrict__ x,
                                  float* __restrict__ y, int n, int k) {
    gemv_f16_rowsplit_body<ROWS, K>(w, x, y, n, k);
}

__device__ __forceinline__ void hc_up_unpack_w(const uint4& pack, float2 wt[4]) {
    const uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
#pragma unroll
    for (int j = 0; j < 4; ++j)
        wt[j] = __half22float2(__halves2half2(__ushort_as_half(words[j] & 65535u),
                                             __ushort_as_half(words[j] >> 16)));
}

__device__ __forceinline__ float hc_up_dot8(const float2 wt[4], const float4& a, const float4& b) {
    float v = fmaf(wt[0].x, a.x, 0.0f);
    v = fmaf(wt[0].y, a.y, v);
    v = fmaf(wt[1].x, a.z, v);
    v = fmaf(wt[1].y, a.w, v);
    v = fmaf(wt[2].x, b.x, v);
    v = fmaf(wt[2].y, b.y, v);
    v = fmaf(wt[3].x, b.z, v);
    v = fmaf(wt[3].y, b.w, v);
    return v;
}

// Shared staging slots are padded from 2 to 3 float4 per lane so the 8 lanes
// of a reduction group hit disjoint banks.
template <int M>
__device__ __forceinline__ void hc_up_stage(float4* staged, const float* __restrict__ lo) {
    for (int j = threadIdx.x; j < M * 64; j += blockDim.x) {
        const int r = j >> 6;
        const int rem = j & 63;
        staged[r * 96 + (rem >> 1) * 3 + (rem & 1)] = reinterpret_cast<const float4*>(lo)[j];
    }
}

// Each column is owned by 8 lanes, one per bit-3..4 reduction group. Lanes
// g..g+24 form the same xor tree as the 32-lane reduction, then the last
// three shuffles combine lanes g = 0..7.
template <int M>
__device__ __forceinline__ void hc_up_pre_fused_body(const unsigned short* __restrict__ w,
    const float* __restrict__ lo, const float* __restrict__ xn, float* __restrict__ mixed) {
    __shared__ float4 staged[M * 96];
    hc_up_stage<M>(staged, lo);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
    // The 256-thread launch owns 32 consecutive columns per CTA.
    __shared__ float4 xn_sh[M * 32];
    for (int k = threadIdx.x; k < M * 32; k += blockDim.x) {
        const int seg = k >> 3;
        const int chunk = k & 7;
        const size_t off = (size_t)(seg >> 2) * 8192 + (size_t)(seg & 3) * 2048
            + (size_t)blockIdx.x * 32 + chunk * 4;
        xn_sh[k] = __ldg(reinterpret_cast<const float4*>(xn + off));
    }
    const float* xns = reinterpret_cast<const float*>(xn_sh);
#endif
    __syncthreads();
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int g = lane & 7;
    const int warp = tid >> 5;
    const int wib = blockDim.x >> 5;
    const int i = ((blockIdx.x * wib + warp) << 2) + (lane >> 3);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
    const int ilocal = i - blockIdx.x * 32;
#endif
    const auto* colbase = reinterpret_cast<const uint4*>(w) + static_cast<size_t>(i) * 32;
    float acc = 0.0f;
#pragma unroll
    for (int sp = 0; sp < 2; ++sp) {
        const int s0 = 2 * sp;
        const int s1 = s0 + 1;
        float a0[M], b0[M], a1[M], b1[M];
        {
            const uint4 p0 = __ldg(colbase + g + s0 * 65536);
            const uint4 p1 = __ldg(colbase + g + s1 * 65536);
            float2 w0[4], w1[4];
            hc_up_unpack_w(p0, w0);
            hc_up_unpack_w(p1, w1);
#pragma unroll
            for (int r = 0; r < M; ++r) {
                const float4 x = staged[r * 96 + g * 3];
                const float4 y = staged[r * 96 + g * 3 + 1];
                a0[r] = hc_up_dot8(w0, x, y);
                b0[r] = hc_up_dot8(w1, x, y);
            }
        }
        {
            const int l = g + 16;
            const uint4 p0 = __ldg(colbase + l + s0 * 65536);
            const uint4 p1 = __ldg(colbase + l + s1 * 65536);
            float2 w0[4], w1[4];
            hc_up_unpack_w(p0, w0);
            hc_up_unpack_w(p1, w1);
#pragma unroll
            for (int r = 0; r < M; ++r) {
                const float4 x = staged[r * 96 + l * 3];
                const float4 y = staged[r * 96 + l * 3 + 1];
                a0[r] = a0[r] + hc_up_dot8(w0, x, y);
                b0[r] = b0[r] + hc_up_dot8(w1, x, y);
            }
        }
        {
            const int l = g + 8;
            const uint4 p0 = __ldg(colbase + l + s0 * 65536);
            const uint4 p1 = __ldg(colbase + l + s1 * 65536);
            float2 w0[4], w1[4];
            hc_up_unpack_w(p0, w0);
            hc_up_unpack_w(p1, w1);
#pragma unroll
            for (int r = 0; r < M; ++r) {
                const float4 x = staged[r * 96 + l * 3];
                const float4 y = staged[r * 96 + l * 3 + 1];
                a1[r] = hc_up_dot8(w0, x, y);
                b1[r] = hc_up_dot8(w1, x, y);
            }
        }
        {
            const int l = g + 24;
            const uint4 p0 = __ldg(colbase + l + s0 * 65536);
            const uint4 p1 = __ldg(colbase + l + s1 * 65536);
            float2 w0[4], w1[4];
            hc_up_unpack_w(p0, w0);
            hc_up_unpack_w(p1, w1);
#pragma unroll
            for (int r = 0; r < M; ++r) {
                const float4 x = staged[r * 96 + l * 3];
                const float4 y = staged[r * 96 + l * 3 + 1];
                a1[r] = a1[r] + hc_up_dot8(w0, x, y);
                b1[r] = b1[r] + hc_up_dot8(w1, x, y);
            }
        }
#pragma unroll
        for (int r = 0; r < M; ++r) {
            float v = a0[r] + a1[r];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            a0[r] = v;
        }
        float logit0 = a0[0];
#pragma unroll
        for (int r = 1; r < M; ++r) logit0 = (g == r) ? a0[r] : logit0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
        {
            const float gate = 1.0f / (1.0f + expf(-logit0));
            if (g < M) acc += xns[(g * 4 + s0) * 32 + ilocal] * gate;
        }
#else
        if (g < M) {
            const float gate = 1.0f / (1.0f + expf(-logit0));
            acc += xn[g * 8192 + s0 * 2048 + i] * gate;
        }
#endif
#pragma unroll
        for (int r = 0; r < M; ++r) {
            float v = b0[r] + b1[r];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            b0[r] = v;
        }
        float logit1 = b0[0];
#pragma unroll
        for (int r = 1; r < M; ++r) logit1 = (g == r) ? b0[r] : logit1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
        {
            const float gate = 1.0f / (1.0f + expf(-logit1));
            if (g < M) acc += xns[(g * 4 + s1) * 32 + ilocal] * gate;
        }
#else
        if (g < M) {
            const float gate = 1.0f / (1.0f + expf(-logit1));
            acc += xn[g * 8192 + s1 * 2048 + i] * gate;
        }
#endif
    }
    if (g < M) mixed[g * 2048 + i] = acc * 0.25f;
}

template <int M>
__global__ void q4_hc_up_pre_fused(const unsigned short* __restrict__ w,
    const float* __restrict__ lo, const float* __restrict__ xn, float* __restrict__ mixed) {
    hc_up_pre_fused_body<M>(w, lo, xn, mixed);
}

}  // namespace q4_hc
