#pragma once

#include "exl3_common.cuh"
#include "exl3_grouped_geom.cuh"

namespace exl3_grouped_k2 {
__device__ __forceinline__ unsigned grouped_k2_q8(unsigned state) {
    // Fold the -510 bias into the dp4a addend (0xFFFFFE02u), matching exl3_pf::q8_fast.
    const int v = static_cast<int>(exl3::bytesum_u32(exl3::mul16_low(state), 0xFFFFFE02u));
    // The parity bit implements ties-to-even at a half-integer.
    const int q = (v + 1 + ((v >> 2) & 1)) >> 2;
    return static_cast<unsigned>(max(-127,min(127,q))) & 255u;
}

// 64-thread (2-warp) narrow K2 body for R=8 (RM=2, dot[2][4]) and
// R=16 (RM=4, dot[4][4], 2.0 dp4a/LDS vs 1.33 at 128 threads).
// Each thread decodes both K-halves of column c in 64-column tile.
template<bool Down, int R, int RM>
__device__ __forceinline__ void grouped_moe_dp4a_narrow_k2_body(
    const char* __restrict__ bank, const int* __restrict__ descs,
    const char* __restrict__ xh, float* __restrict__ out, GroupedGeom geom) {
#if __CUDA_ARCH__ >= 610
    constexpr int K = Down ? 512 : 2048, N = Down ? 2048 : 512;
    constexpr int NBLK = K / 32;
    constexpr int TN = N / 16;
    constexpr int WORDS = 16;
    const int tile = blockIdx.z, p = Down ? 2 : blockIdx.y;
    const int* desc = descs + static_cast<size_t>(tile) * (R + 2);
    const GroupedProj proj = Down ? geom.p[2] : (blockIdx.y ? geom.p[1] : geom.p[0]);
    const auto* trel = reinterpret_cast<const uint32_t*>(grouped_bank(bank, desc, geom) + proj.trel);
    const int* q = reinterpret_cast<const int*>(xh + static_cast<size_t>(tile) * (R * 5120)
        + static_cast<size_t>(Down ? 0 : p) * (R * 2560));
    const auto* scales = reinterpret_cast<const float2*>(q + R * K / 4);
    out += Down ? static_cast<size_t>(tile) * R * N
                 : (static_cast<size_t>(tile) * 2 + static_cast<size_t>(p)) * R * N;
    const int tid = threadIdx.x, c = tid;
    const int col = blockIdx.x * 64 + c;
    const int rm = (tid >> 4) * RM, rn = (tid & 15) * 4;
    const int m = desc[1];
    const bool warp_active = ((tid >> 5) * (2 * RM)) < m;
    const int b0 = ((c & 7) * 64 + (c & 8) + 498) & 511;
    const int word = b0 >> 5, sh = b0 & 31;
    const int w1 = (word + 1) & 15, w2 = (word + 2) & 15, w3 = (word + 3) & 15;
    const size_t ring_stride = static_cast<size_t>(2 * TN * WORDS);
    const uint32_t* ring_base0 = trel + static_cast<size_t>(col >> 4) * WORDS;
    const uint32_t* ring_base1 = ring_base0 + static_cast<size_t>(TN) * WORDS;
    const int xr0 = tid >> 3, xj = tid & 7;
    __shared__ __align__(16) int w[2][8][68], x[2][8][R + 4];
    __shared__ float2 sx[2][R];
    float acc[RM][4] = {}, input_sum[RM] = {};

    auto decode_half = [&](int stage, int half, unsigned ra, unsigned rb, unsigned rc, unsigned rd) {
        const unsigned v0 = __funnelshift_l(rb, ra, sh);
        const unsigned v1 = __funnelshift_l(rc, rb, sh);
        const unsigned v2 = __funnelshift_l(rd, rc, sh);
        const unsigned h0 = (v0 << 16) | (v1 >> 16);
        const unsigned h1 = (v1 << 16) | (v2 >> 16);
        w[stage][half * 4][c] = static_cast<int>(
            grouped_k2_q8(v0 >> 16) | (grouped_k2_q8(v0 >> 14) << 8)
            | (grouped_k2_q8(h0 >> 16) << 16) | (grouped_k2_q8(h0 >> 14) << 24));
        w[stage][half * 4 + 2][c] = static_cast<int>(
            grouped_k2_q8(v0 >> 12) | (grouped_k2_q8(v0 >> 10) << 8)
            | (grouped_k2_q8(h0 >> 12) << 16) | (grouped_k2_q8(h0 >> 10) << 24));
        w[stage][half * 4 + 1][c] = static_cast<int>(
            grouped_k2_q8(v1 >> 16) | (grouped_k2_q8(v1 >> 14) << 8)
            | (grouped_k2_q8(h1 >> 16) << 16) | (grouped_k2_q8(h1 >> 14) << 24));
        w[stage][half * 4 + 3][c] = static_cast<int>(
            grouped_k2_q8(v1 >> 12) | (grouped_k2_q8(v1 >> 10) << 8)
            | (grouped_k2_q8(h1 >> 12) << 16) | (grouped_k2_q8(h1 >> 10) << 24));
    };

    for (int b = -1; b < NBLK; ++b) {
        const int next = b + 1;
        unsigned ra0 = 0u, rb0 = 0u, rc0 = 0u, rd0 = 0u;
        unsigned ra1 = 0u, rb1 = 0u, rc1 = 0u, rd1 = 0u;
        int xreg0 = 0, xreg1 = 0;
        float2 sreg0 = make_float2(0.f, 0.f), sreg1 = make_float2(0.f, 0.f);
        if (next < NBLK) {
            const uint32_t* r0 = ring_base0 + static_cast<size_t>(next) * ring_stride;
            const uint32_t* r1 = ring_base1 + static_cast<size_t>(next) * ring_stride;
            ra0 = __ldg(r0 + word); rb0 = __ldg(r0 + w1); rc0 = __ldg(r0 + w2); rd0 = __ldg(r0 + w3);
            ra1 = __ldg(r1 + word); rb1 = __ldg(r1 + w1); rc1 = __ldg(r1 + w2); rd1 = __ldg(r1 + w3);
            if (xr0 < m) {
                xreg0 = __ldg(q + (next * R + xr0) * 8 + xj);
                if (!xj) sreg0 = __ldg(scales + next * R + xr0);
            }
            if (R > 8) {
                const int xr1 = (R > 8) ? (xr0 + 8) : 0;
                if (xr1 < m) {
                    xreg1 = __ldg(q + (next * R + xr1) * 8 + xj);
                    if (!xj) sreg1 = __ldg(scales + next * R + xr1);
                }
            }
        }
        if (b >= 0 && warp_active) {
            const int cur = b & 1;
            int dot[RM][4] = {};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int4 wv = *reinterpret_cast<const int4*>(&w[cur][j][rn]);
                const int weight[4] = {wv.x, wv.y, wv.z, wv.w};
                int a[RM];
#pragma unroll
                for (int r = 0; r < RM; ++r) a[r] = x[cur][j][rm + r];
#pragma unroll
                for (int r = 0; r < RM; ++r)
#pragma unroll
                    for (int k = 0; k < 4; ++k) dot[r][k] = __dp4a(a[r], weight[k], dot[r][k]);
            }
#pragma unroll
            for (int r = 0; r < RM; ++r) {
                const float2 scale = sx[cur][rm + r];
                input_sum[r] += scale.y;
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[r][k] = fmaf(static_cast<float>(dot[r][k]), scale.x, acc[r][k]);
            }
        }
        if (next < NBLK) {
            const int stage = next & 1;
            decode_half(stage, 0, ra0, rb0, rc0, rd0);
            decode_half(stage, 1, ra1, rb1, rc1, rd1);
            x[stage][xj][xr0] = xreg0;
            if (!xj) sx[stage][xr0] = sreg0;
            if (R > 8) {
                const int xr1 = (R > 8) ? (xr0 + 8) : 0;
                x[stage][xj][xr1] = xreg1;
                if (!xj) sx[stage][xr1] = sreg1;
            }
        }
        __syncthreads();
    }
    if (warp_active) {
        float kinv, koff;
        exl3::affine_consts(kinv, koff);
        const float res = fmaf(510.f, kinv, koff);
        const float s4 = 4.f * kinv;
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            if (rm + r >= m) continue;
            const float bias = res * input_sum[r];
            *reinterpret_cast<float4*>(&out[(rm + r) * N + blockIdx.x * 64 + rn]) = make_float4(
                fmaf(s4, acc[r][0], bias), fmaf(s4, acc[r][1], bias),
                fmaf(s4, acc[r][2], bias), fmaf(s4, acc[r][3], bias));
        }
    }
#endif
}

template<bool Down>
__device__ __forceinline__ void grouped_moe_dp4a_k2_body(
    const char* __restrict__ bank, const int* __restrict__ descs,
    const char* __restrict__ xh, float* __restrict__ out, GroupedGeom geom) {
    grouped_moe_dp4a_narrow_k2_body<Down, 16, 4>(bank, descs, xh, out, geom);
}

// 128-thread (4-warp) mid K2 body for R=32 (dot[4][4], exact same density as R=64).
template<bool Down>
__device__ __forceinline__ void grouped_moe_dp4a_r32_k2_body(
    const char* __restrict__ bank, const int* __restrict__ descs,
    const char* __restrict__ xh, float* __restrict__ out, GroupedGeom geom) {
#if __CUDA_ARCH__ >= 610
    constexpr int K = Down ? 512 : 2048, N = Down ? 2048 : 512;
    constexpr int BM = 32;
    const int tile = blockIdx.z, p = Down ? 2 : blockIdx.y;
    const int* desc = descs + static_cast<size_t>(tile) * (BM + 2);
    const GroupedProj proj = Down ? geom.p[2] : (blockIdx.y ? geom.p[1] : geom.p[0]);
    const auto* trel = reinterpret_cast<const uint32_t*>(grouped_bank(bank, desc, geom) + proj.trel);
    const int* xq = reinterpret_cast<const int*>(xh + static_cast<size_t>(tile) * (BM * 5120)
        + static_cast<size_t>(Down ? 0 : p) * (BM * 2560));
    const auto* xs = reinterpret_cast<const float2*>(xq + BM * K / 4);
    out += Down ? static_cast<size_t>(tile) * BM * N
                 : (static_cast<size_t>(tile) * 2 + static_cast<size_t>(p)) * BM * N;
    const int m = desc[1], tk = K / 16, tn = N / 16;
    __shared__ __align__(16) int wx[2][8][68], xx[2][8][BM + 4];
    __shared__ float2 sx[2][BM];
    const int tid = threadIdx.x, col = tid & 63;
    const int half = tid >> 6;
    const int col0 = blockIdx.x * 64;
    const int rm = (tid >> 4) * 4, rn = (tid & 15) * 4;
    const bool warp_active = ((tid >> 5) * 8) < m;
    const int blocks = tk / 2, n = tn * 16;
    const int b0 = ((col & 7) * 64 + (col & 8) + 498) & 511;
    const int word = b0 >> 5, sh = b0 & 31;
    const int w1 = (word + 1) & 15, w2 = (word + 2) & 15, w3 = (word + 3) & 15;
    const size_t ring_stride = static_cast<size_t>(2 * tn * 16);
    const uint32_t* ring_base = trel + (static_cast<size_t>(half) * tn + (col0 + col) / 16) * 16;
    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    const float residual = fmaf(510.f, kinv, koff);
    float acc[4][4] = {};
    float input_sum[4] = {};
    for (int b = -1; b < blocks; ++b) {
        const int cur = b & 1, next = b + 1;
        unsigned ra = 0u, rb = 0u, rc = 0u, rd = 0u;
        int4 xreg = make_int4(0, 0, 0, 0);
        float2 scale_reg = make_float2(0.f, 0.f);
        if (next < blocks) {
            const uint32_t* ring = ring_base + static_cast<size_t>(next) * ring_stride;
            ra = __ldg(ring + word);
            rb = __ldg(ring + w1);
            rc = __ldg(ring + w2);
            rd = __ldg(ring + w3);
            if (tid < 64) {
                const int r = tid & 31;
                const size_t at = static_cast<size_t>(next) * BM + r;
                xreg = r < m ? __ldg(reinterpret_cast<const int4*>(xq + at * 8 + (tid >> 5) * 4))
                             : make_int4(0, 0, 0, 0);
                if (tid < BM) scale_reg = r < m ? __ldg(xs + at) : make_float2(0.f, 0.f);
            }
        }
        if (b >= 0 && warp_active) {
            int dot[4][4] = {};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int4 xv = *reinterpret_cast<const int4*>(&xx[cur][k][rm]);
                const int4 wv = *reinterpret_cast<const int4*>(&wx[cur][k][rn]);
                const int x[4] = {xv.x, xv.y, xv.z, xv.w};
                const int w[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) dot[i][j] = __dp4a(x[i], w[j], dot[i][j]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 scale = sx[cur][rm + i];
                input_sum[i] += scale.y;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(static_cast<float>(dot[i][j]), scale.x, acc[i][j]);
            }
        }
        if (next < blocks) {
            const int stage = next & 1;
            const unsigned v0 = __funnelshift_l(rb, ra, sh);
            const unsigned v1 = __funnelshift_l(rc, rb, sh);
            const unsigned v2 = __funnelshift_l(rd, rc, sh);
            const unsigned h0 = (v0 << 16) | (v1 >> 16);
            const unsigned h1 = (v1 << 16) | (v2 >> 16);
            wx[stage][half * 4][col] = static_cast<int>(
                grouped_k2_q8(v0 >> 16) | (grouped_k2_q8(v0 >> 14) << 8)
                | (grouped_k2_q8(h0 >> 16) << 16) | (grouped_k2_q8(h0 >> 14) << 24));
            wx[stage][half * 4 + 2][col] = static_cast<int>(
                grouped_k2_q8(v0 >> 12) | (grouped_k2_q8(v0 >> 10) << 8)
                | (grouped_k2_q8(h0 >> 12) << 16) | (grouped_k2_q8(h0 >> 10) << 24));
            wx[stage][half * 4 + 1][col] = static_cast<int>(
                grouped_k2_q8(v1 >> 16) | (grouped_k2_q8(v1 >> 14) << 8)
                | (grouped_k2_q8(h1 >> 16) << 16) | (grouped_k2_q8(h1 >> 14) << 24));
            wx[stage][half * 4 + 3][col] = static_cast<int>(
                grouped_k2_q8(v1 >> 12) | (grouped_k2_q8(v1 >> 10) << 8)
                | (grouped_k2_q8(h1 >> 12) << 16) | (grouped_k2_q8(h1 >> 10) << 24));
            if (tid < 64) {
                const int r = tid & 31, j = (tid >> 5) * 4;
                xx[stage][j][r] = xreg.x; xx[stage][j + 1][r] = xreg.y;
                xx[stage][j + 2][r] = xreg.z; xx[stage][j + 3][r] = xreg.w;
                if (tid < BM) sx[stage][r] = scale_reg;
            }
        }
        __syncthreads();
    }
    if (warp_active) {
        const float s4 = 4.f * kinv;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (rm + i >= m) continue;
            const float bias = residual * input_sum[i];
            *reinterpret_cast<float4*>(&out[static_cast<size_t>(rm + i) * n + col0 + rn]) = make_float4(
                fmaf(s4, acc[i][0], bias), fmaf(s4, acc[i][1], bias),
                fmaf(s4, acc[i][2], bias), fmaf(s4, acc[i][3], bias));
        }
    }
#endif
}

template<bool Down>
__device__ __forceinline__ void grouped_moe_dp4a_wide_k2_body(
    const char* __restrict__ bank, const int* __restrict__ descs,
    const char* __restrict__ xh, float* __restrict__ out, GroupedGeom geom) {
#if __CUDA_ARCH__ >= 610
    constexpr int K = Down ? 512 : 2048, N = Down ? 2048 : 512;
    const int tile = blockIdx.z, p = Down ? 2 : blockIdx.y;
    const int* desc = descs + static_cast<size_t>(tile) * 66;
    const GroupedProj proj = Down ? geom.p[2] : (blockIdx.y ? geom.p[1] : geom.p[0]);
    const auto* trel = reinterpret_cast<const uint32_t*>(grouped_bank(bank, desc, geom) + proj.trel);
    const int* xq = reinterpret_cast<const int*>(xh + static_cast<size_t>(tile) * 327680
        + static_cast<size_t>(Down ? 0 : p) * 163840);
    const auto* xs = reinterpret_cast<const float2*>(xq + 64*K/4);
    out += Down ? static_cast<size_t>(tile) * 64 * N
                 : (static_cast<size_t>(tile) * 2 + static_cast<size_t>(p)) * 64 * N;
    const int m = desc[1], tk = K/16, tn = N/16;
    constexpr int BM = 64;
    __shared__ __align__(16) int wx[2][8][68], xx[2][8][BM + 4];
    __shared__ float2 sx[2][BM];
    const int tid = threadIdx.x, col = tid & 63;
    const int half = (tid >> 6) & 1, pair = tid >> 7;
    const int row0 = 0, col0 = blockIdx.x * 64;
    const int rm = (tid >> 4) * 4, rn = (tid & 15) * 4;
    // Warp-uniform guard: warp w owns rows [8*w, 8*w+8), skipping dead warps.
    const bool warp_active = ((tid >> 5) * 8) < m;
    const int blocks = tk / 2, n = tn * 16;
    // K2 uses a circular 512-bit ring; 498 is the wrapped first window start.
    const int b0 = ((col & 7)*64 + (col & 8) + pair*32 + 498) & 511;
    const int word = b0 >> 5, shift = b0 & 31;
    const int w1 = (word + 1) & 15, w2 = (word + 2) & 15;
    const size_t ring_stride = static_cast<size_t>(2 * tn * 16);
    const uint32_t* ring_base = trel + (static_cast<size_t>(half)*tn + (col0 + col)/16)*16;
    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    const float residual = fmaf(510.f, kinv, koff);
    float acc[4][4] = {};
    float input_sum[4] = {};
    // Prefetch into registers before the dot, then commit to the other stage.
    for (int b = -1; b < blocks; ++b) {
        const int cur = b & 1, next = b + 1;
        unsigned ra, rb, rc;
        int4 xreg;
        float2 scale_reg;
        if (next < blocks) {
            const uint32_t* ring = ring_base + static_cast<size_t>(next) * ring_stride;
            ra = __ldg(ring + word);
            rb = __ldg(ring + w1);
            rc = __ldg(ring + w2);
            if (tid < 128) {
                const int r = tid % BM;
                const size_t at = static_cast<size_t>(next)*BM+r;
                xreg = r < m ? __ldg(reinterpret_cast<const int4*>(xq + at*8 + (tid / BM)*4))
                             : make_int4(0, 0, 0, 0);
                if (tid < BM) scale_reg = r < m ? __ldg(xs+at) : make_float2(0.f, 0.f);
            }
        }
        if (b >= 0 && warp_active) {
            int dot[4][4] = {};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int4 xv = *reinterpret_cast<const int4*>(&xx[cur][k][rm]);
                const int4 wv = *reinterpret_cast<const int4*>(&wx[cur][k][rn]);
                const int x[4] = {xv.x, xv.y, xv.z, xv.w};
                const int w[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) dot[i][j] = __dp4a(x[i], w[j], dot[i][j]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 scale = sx[cur][rm+i];
                input_sum[i] += scale.y;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(static_cast<float>(dot[i][j]), scale.x, acc[i][j]);
            }
        }
        if (next < blocks) {
            const int stage = next & 1;
            const unsigned v = __funnelshift_l(rb, ra, shift);
            const unsigned h = __funnelshift_l(rc, rb, shift-16);
            wx[stage][half*4+pair][col] = static_cast<int>(
                grouped_k2_q8(v >> 16) | (grouped_k2_q8(v >> 14) << 8)
                | (grouped_k2_q8(h >> 16) << 16) | (grouped_k2_q8(h >> 14) << 24));
            wx[stage][half*4+pair+2][col] = static_cast<int>(
                grouped_k2_q8(v >> 12) | (grouped_k2_q8(v >> 10) << 8)
                | (grouped_k2_q8(h >> 12) << 16) | (grouped_k2_q8(h >> 10) << 24));
            if (tid < 128) {
                const int r = tid % BM, j = (tid / BM)*4;
                xx[stage][j][r] = xreg.x; xx[stage][j+1][r] = xreg.y;
                xx[stage][j+2][r] = xreg.z; xx[stage][j+3][r] = xreg.w;
                if (tid < BM) sx[stage][r] = scale_reg;
            }
        }
        __syncthreads();
    }
    if (warp_active) {
        const float s4 = 4.f * kinv;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0+rm+i >= m) continue;
            const float bias = residual * input_sum[i];
            *reinterpret_cast<float4*>(&out[static_cast<size_t>(row0+rm+i)*n + col0 + rn]) = make_float4(
                fmaf(s4, acc[i][0], bias), fmaf(s4, acc[i][1], bias),
                fmaf(s4, acc[i][2], bias), fmaf(s4, acc[i][3], bias));
        }
    }
#endif
}

template<bool Down>
__global__ void __launch_bounds__(64, 10) grouped_moe_dp4a_r8_k2(
    const char* bank, const int* descs, const char* xh, float* out, GroupedGeom geom) {
    grouped_moe_dp4a_narrow_k2_body<Down, 8, 2>(bank, descs, xh, out, geom);
}

template<bool Down>
__global__ void __launch_bounds__(64, 10) grouped_moe_dp4a_k2(
    const char* bank, const int* descs, const char* xh, float* out, GroupedGeom geom) {
    grouped_moe_dp4a_k2_body<Down>(bank, descs, xh, out, geom);
}

template<bool Down>
__global__ void __launch_bounds__(128, 6) grouped_moe_dp4a_r32_k2(
    const char* bank, const int* descs, const char* xh, float* out, GroupedGeom geom) {
    grouped_moe_dp4a_r32_k2_body<Down>(bank, descs, xh, out, geom);
}

template<bool Down>
__global__ void __launch_bounds__(256, 3) grouped_moe_dp4a_wide_k2(
    const char* bank, const int* descs, const char* xh, float* out, GroupedGeom geom) {
    grouped_moe_dp4a_wide_k2_body<Down>(bank, descs, xh, out, geom);
}

}  // namespace exl3_grouped_k2
