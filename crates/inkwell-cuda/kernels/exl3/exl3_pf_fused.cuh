// Fused EXL3 trellis decode + staged-q8 prefill GEMM for sm_61.
//
// The staged path used to run exl3_dequant_to_q8_kernel into a global q8
// plane and then exl3_q8_gemm_wide_kernel over it. Decoding the 16x16 trellis
// tiles straight into the GEMM's shared weight panels removes that global
// round trip and the separate dequant launch. The decoded byte values and the
// DP4A/FMA accumulation order match the two-kernel path exactly, so the output
// is bitwise identical.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#include "exl3_common.cuh"

namespace exl3_pf {

__device__ __forceinline__ unsigned q8_fast(unsigned st) {
    // Same map as exl3::q8_weight(exl3::bytesum_u32((st & 0xffff) * MUL, 0)),
    // with the -510 bias folded into the dp4a addend and the round-to-even
    // division folded to shifts. Verified against all 65536 16-bit states.
    const unsigned u = exl3::bytesum_u32(exl3::mul16_low(st), 0xFFFFFE02u);
    const int v = static_cast<int>(u);
    const int q = (v + 1 + ((v >> 2) & 1)) >> 2;
    return static_cast<unsigned>(max(-127, min(127, q))) & 255u;
}

// Compile-time geometry of the four windows of column c in window group p.
// For paired rates (ka <= 5, hk == 0) the offsets below the extraction top are
// j*ka, so only the word pair and shift need computing.
template <int KA>
__device__ __forceinline__ void geo(int c, int p, int& m0, int& m1, int& d) {
    static_assert(exl3::pairable_ka(KA, 0), "paired rates only");
    constexpr int RB = 256 * KA;
    constexpr int NW = exl3::words_of(KA, 0);
    const int i0 = 32 * (c & 7) + 8 * p + 4 * (c >> 3);
    const int s_i = (i0 + 1) * KA;
    const int b = s_i - 16 + (s_i < 16 ? RB : 0);
    m0 = b >> 5;
    m1 = (m0 + 1 == NW) ? 0 : m0 + 1;
    d = b & 31;
}

// Same q8 output layout as exl3_dequant_to_q8_kernel (16-row tiles packed per
// 32-K block), with compile-time ring geometry.
template <int KA>
__global__ void dequant_q8(
    const uint32_t* __restrict__ trel, uint4* __restrict__ w, int tn) {
    constexpr int WORDS = exl3::words_of(KA, 0);
    const int col = blockIdx.x * 64 + (threadIdx.x >> 1);
    const int half = threadIdx.x & 1;
    const int by = blockIdx.y;
    const int kb = by * 2 + half;
    const unsigned tile = static_cast<unsigned>(kb) * static_cast<unsigned>(tn)
        + static_cast<unsigned>(col >> 4);
    const uint32_t* ring = trel + tile * WORDS;
    unsigned v[4][4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int m0, m1, d;
        geo<KA>(col & 15, p, m0, m1, d);
        const unsigned a = __funnelshift_l(__ldg(ring + m1), __ldg(ring + m0), d);
        constexpr int S1 = KA, S2 = 2 * KA, S3 = 3 * KA;
        v[p][0] = q8_fast(a >> 16);
        v[p][1] = q8_fast(a >> (16 - S1));
        v[p][2] = q8_fast(a >> (16 - S2));
        v[p][3] = q8_fast(a >> (16 - S3));
    }
    const auto pack = [&](int p, int i) {
        return v[p][i] | (v[p][i + 1] << 8) | (v[p + 1][i] << 16) | (v[p + 1][i + 1] << 24);
    };
    uint4* wb = w + static_cast<size_t>(by) * (tn * 16) * 2;
    wb[col * 2 + half] = make_uint4(pack(0, 0), pack(2, 0), pack(0, 2), pack(2, 2));
}

// BM=128, NTHR=256, BN=64; one (col, half, p-pair) decode thread per block,
// 8 weights per 32-K step. Layout and arithmetic follow the two-kernel path.
template <int KA>
__device__ __forceinline__ void fused_wide_128_body(
    const uint32_t* __restrict__ trel, const int8_t* __restrict__ x,
    const float2* __restrict__ dx, float* __restrict__ out, int n, int k, int m) {
#if __CUDA_ARCH__ >= 610
    constexpr int BM = 128, BN = 64, RM = 4, RN = 8;
    constexpr int SW = BN + 4, SX = BM + 4;
    constexpr int WORDS = exl3::words_of(KA, 0);
    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    const float residual = fmaf(510.f, kinv, koff);
    float input_sum[4] = {};
    __shared__ __align__(16) uint32_t sw[2][8][SW];
    __shared__ __align__(16) uint32_t sx[2][8][SX];
    __shared__ float2 sdx[2][BM];
    const int tid = threadIdx.x;
    const int ty = tid >> 3;
    const int tx = tid & 7;
    const int c0 = blockIdx.x * BN;
    const int r0 = blockIdx.y * BM;
    const int nblk = k >> 5;
    const int tn = n >> 4;
    const int dcol = tid & 63;
    const int dhalf = (tid >> 6) & 1;
    const int dpair = tid >> 7;
    const int wcol = (dcol & 7) + (dcol >> 3) * 4 + ((dcol & 4) ? 28 : 0);
    int m0a, m1a, da, m0b, m1b, db;
    geo<KA>(dcol & 15, 2 * dpair, m0a, m1a, da);
    geo<KA>(dcol & 15, 2 * dpair + 1, m0b, m1b, db);
    const size_t ring_stride = static_cast<size_t>(2) * tn * WORDS;
    const uint32_t* ring_ptr =
        trel + (static_cast<size_t>(dhalf) * tn + (c0 + dcol) / 16) * WORDS;
    const int gr = r0 + (tid >> 1);
    const int src = gr < m ? gr : r0;
    const uint4* x_ptr = reinterpret_cast<const uint4*>(x) + static_cast<size_t>(src) * 2 + (tid & 1);
    const size_t x_stride = static_cast<size_t>(m) * 2;
    const bool dx_load = tid < BM;
    const int dx_g = r0 + tid;
    const bool dx_valid = dx_load && dx_g < m;
    const float2* dx_ptr = dx + (dx_valid ? dx_g : 0);
    unsigned rw0[2], rw1[2];
    uint4 px;
    float2 dxr;
    float acc[RM][RN];
    int iacc[RM][RN];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            acc[i][j] = 0.f;
            iacc[i][j] = 0;
        }
    auto stage = [&]() {
        rw0[0] = __ldg(ring_ptr + m0a);
        rw0[1] = __ldg(ring_ptr + m1a);
        rw1[0] = __ldg(ring_ptr + m0b);
        rw1[1] = __ldg(ring_ptr + m1b);
        px = __ldg(x_ptr);
        if (dx_load) dxr = dx_valid ? __ldg(dx_ptr) : make_float2(0.f, 0.f);
        ring_ptr += ring_stride;
        x_ptr += x_stride;
        dx_ptr += m;
    };
    auto decode = [&](const unsigned (&r)[2], int d, unsigned (&v)[4]) {
        const unsigned a = __funnelshift_l(r[1], r[0], d);
        constexpr int S1 = KA, S2 = 2 * KA, S3 = 3 * KA;
        v[0] = q8_fast(a >> 16);
        v[1] = q8_fast(a >> (16 - S1));
        v[2] = q8_fast(a >> (16 - S2));
        v[3] = q8_fast(a >> (16 - S3));
    };
    auto store = [&](int slot) {
        unsigned v0[4], v1[4];
        decode(rw0, da, v0);
        decode(rw1, db, v1);
        const unsigned wa = v0[0] | (v0[1] << 8) | (v1[0] << 16) | (v1[1] << 24);
        const unsigned wb = v0[2] | (v0[3] << 8) | (v1[2] << 16) | (v1[3] << 24);
        const int rowA = dhalf * 4 + (dpair ? 1 : 0);
        const int rowB = dhalf * 4 + (dpair ? 3 : 2);
        sw[slot][rowA][wcol] = wa;
        sw[slot][rowB][wcol] = wb;
        const uint32_t v[4] = {px.x, px.y, px.z, px.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) sx[slot][4 * (tid & 1) + q][tid >> 1] = v[q];
        if (dx_load) sdx[slot][tid] = dxr;
    };

    stage();
    store(0);
    __syncthreads();
    for (int b = 0; b < nblk; ++b) {
        const int cur = b & 1;
        const bool more = b + 1 < nblk;
        if (more) stage();
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int4 xv4 = *(const int4*)&sx[cur][q][ty * RM];
            const int xv[RM] = {xv4.x, xv4.y, xv4.z, xv4.w};
            const int4 wa4 = *(const int4*)&sw[cur][q][tx * 4];
            const int4 wb4 = *(const int4*)&sw[cur][q][32 + tx * 4];
            const uint32_t wv[RN] = {(uint32_t)wa4.x, (uint32_t)wa4.y, (uint32_t)wa4.z,
                                     (uint32_t)wa4.w, (uint32_t)wb4.x, (uint32_t)wb4.y,
                                     (uint32_t)wb4.z, (uint32_t)wb4.w};
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j)
                    iacc[i][j] = __dp4a(static_cast<int>(wv[j]), xv[i], iacc[i][j]);
        }
#pragma unroll
        for (int i = 0; i < RM; ++i) {
            const float2 dxv = sdx[cur][ty * RM + i];
            input_sum[i] += dxv.y;
#pragma unroll
            for (int j = 0; j < RN; ++j) {
                acc[i][j] = fmaf(static_cast<float>(iacc[i][j]), dxv.x, acc[i][j]);
                iacc[i][j] = 0;
            }
        }
        if (more) store(cur ^ 1);
        __syncthreads();
    }
    const float s4 = 4.f * kinv;
    const bool fast_store = (c0 + BN <= n) && ((n & 3) == 0)
        && (((uintptr_t)out & 15u) == 0);
    if (fast_store) {
#pragma unroll
        for (int i = 0; i < RM; ++i) {
            const int gr = r0 + ty * RM + i;
            if (gr >= m) continue;
            const float bias = residual * input_sum[i];
            float* o = out + static_cast<size_t>(gr) * n + c0 + tx * RN;
            *reinterpret_cast<float4*>(o) = make_float4(
                fmaf(s4, acc[i][0], bias), fmaf(s4, acc[i][1], bias),
                fmaf(s4, acc[i][2], bias), fmaf(s4, acc[i][3], bias));
            *reinterpret_cast<float4*>(o + 4) = make_float4(
                fmaf(s4, acc[i][4], bias), fmaf(s4, acc[i][5], bias),
                fmaf(s4, acc[i][6], bias), fmaf(s4, acc[i][7], bias));
        }
    } else {
#pragma unroll
        for (int i = 0; i < RM; ++i) {
            const int gr = r0 + ty * RM + i;
            if (gr >= m) continue;
            const float bias = residual * input_sum[i];
#pragma unroll
            for (int j = 0; j < RN; ++j) {
                const int gc = c0 + tx * RN + j;
                if (gc < n)
                    out[(size_t)gr * n + gc] = fmaf(s4, acc[i][j], bias);
            }
        }
    }
#endif
}

template <int KA>
__global__ void __launch_bounds__(256, 2) fused_wide_128(
    const uint32_t* __restrict__ trel, const int8_t* __restrict__ x,
    const float2* __restrict__ dx, float* __restrict__ out, int n, int k, int m) {
    fused_wide_128_body<KA>(trel, x, dx, out, n, k, m);
}

template <int KA>
static void launch_fused(const uint32_t* trel, const int8_t* x, const float2* dx, float* t,
                         int m, int n, int k, int tn, cudaStream_t st) {
    const int gy = (m + 127) / 128;
    fused_wide_128<KA><<<dim3(static_cast<unsigned>(tn / 4), static_cast<unsigned>(gy)),
                          256, 0, st>>>(trel, x, dx, t, n, k, m);
}

}  // namespace exl3_pf
