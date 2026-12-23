#pragma once

__device__ __forceinline__ void had_out_warp(float* dst, const float* src, const uint16_t* scales) {
    const int lane = threadIdx.x & 31;
    float v[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) v[q] = src[q * 32 + lane];
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[q], s);
            v[q] = (lane & s) ? peer - v[q] : v[q] + peer;
        }
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float lo = (q & 1) ? v[0] - v[1] : v[0] + v[1];
        const float hi = (q & 1) ? v[2] - v[3] : v[2] + v[3];
        const int e = q * 32 + lane;
        dst[e] = ((q & 2) ? lo - hi : lo + hi) * kInvSqrt128
            * __half2float(__ushort_as_half(scales[e]));
    }
}

template <int NP, int BLOCK, int KA>
__global__ void __launch_bounds__(BLOCK, 1024 / BLOCK) gate_split(
    const uint8_t* __restrict__ bank, long long slot_bytes,
    const int* __restrict__ item_slot, const int* __restrict__ item_pairs,
    const int* __restrict__ item_np, const int* __restrict__ seg,
    const float* __restrict__ x,
    float* __restrict__ gu, float*, int, int n_use,
    int, int, int, int, long long off_gt, long long off_gs,
    long long off_gv, long long off_ut, long long off_us, long long off_uv) {
    constexpr int K = 2048, N = 512, HALF = K / 2;
    constexpr int TILES = BLOCK / 64;
    extern __shared__ __align__(16) float xs[];
    __shared__ float red[2][NP][8];
    __shared__ float part[2][NP][128];
    const int index = blockIdx.x;
    if (index >= seg[2 * (NP - 1) + 1]) return;
    const int item = seg[2 * (NP - 1)] + index;
    const int np = item_np[item];
    if (np == 0) return;
    const int* pairs = item_pairs + item * 5;
    const bool up = blockIdx.y != 0;
    const uint8_t* slot = bank + static_cast<long long>(item_slot[item]) * slot_bytes;
    const auto* trel = reinterpret_cast<const uint32_t*>(slot + (up ? off_ut : off_gt));
    const auto* suh = reinterpret_cast<const uint16_t*>(slot + (up ? off_us : off_gs));
    const auto* svh = reinterpret_cast<const uint16_t*>(slot + (up ? off_uv : off_gv));
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    // Gate and up carry distinct input scales, so their Hadamards cannot share results.
    if (threadIdx.x < 256) had_in_pairs(x, pairs, n_use, suh, xs, K, NP);
    __syncthreads();

    for (int idx = threadIdx.x; idx < 512; idx += BLOCK) {
        const int z = idx >> 8;
#pragma unroll
        for (int j = 0; j < NP; ++j) {
            const float4 v = reinterpret_cast<const float4*>(xs + j * K)[idx];
            float s = 0.f + ((v.x + v.y) + (v.z + v.w));
#pragma unroll
            for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) red[z][j][(idx >> 5) & 7] = s;
        }
    }
    __syncthreads();

    // Give each of the original K halves its own warps. Add the affine
    // results in the original order before the output Hadamard.
    const int z = warp / TILES;
    float sx[NP];
#pragma unroll
    for (int j = 0; j < NP; ++j) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += red[z][j][w];
        sx[j] = s;
    }
    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    const int cpb = 4 / static_cast<int>(gridDim.z);
    const int chunk_base = static_cast<int>(blockIdx.z) * cpb;
    for (int c = 0; c < cpb; ++c) {
        const int chunk_tile = chunk_base + c;
#pragma unroll 1
        for (int t = warp % TILES; t < 8; t += TILES) {
            float a0[NP] = {}, a1[NP] = {};
            exl3::sgemv::run_ptr<KA, 0, NP>(trel, N / 16, chunk_tile * 8 + t,
                z * (HALF / 16), (z + 1) * (HALF / 16), xs, K, z * HALF, a0, a1);
#pragma unroll
            for (int j = 0; j < NP; ++j) {
                a0[j] += __shfl_xor_sync(0xffffffffu, a0[j], 1);
                a1[j] += __shfl_xor_sync(0xffffffffu, a1[j], 1);
                a0[j] += __shfl_xor_sync(0xffffffffu, a0[j], 2);
                a1[j] += __shfl_xor_sync(0xffffffffu, a1[j], 2);
                if ((lane & 3) == 0) {
                    const float bias = koff * sx[j];
                    part[z][j][t * 16 + (lane >> 2)] = fmaf(kinv, a0[j], bias);
                    part[z][j][t * 16 + (lane >> 2) + 8] = fmaf(kinv, a1[j], bias);
                }
            }
        }
        __syncthreads();
        if (warp < np) {
            const int chunk = chunk_tile * 128;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int e = q * 32 + lane;
                part[0][warp][e] = (0.f + part[0][warp][e]) + part[1][warp][e];
            }
            had_out_warp(gu + static_cast<size_t>(pairs[warp]) * (2 * N) + up * N + chunk,
                             part[0][warp], svh + chunk);
        }
        if (c + 1 < cpb) __syncthreads();
    }
}

template <int NP, int KA>
__global__ void __launch_bounds__(256, 4) down_specialized(
    const uint8_t* __restrict__ bank, long long slot_bytes,
    const int* __restrict__ item_slot, const int* __restrict__ item_pairs,
    const int* __restrict__ item_np, const int* __restrict__ seg,
    const float* __restrict__ act,
    float* __restrict__ dn, int, int, int k, int n, int,
    int, long long off_t, long long off_suh, long long off_svh) {
    extern __shared__ __align__(16) float xs[];
    __shared__ float red[8 * NP];
    __shared__ float tstage[NP][128];
    const int index = blockIdx.x;
    if (index >= seg[2 * (NP - 1) + 1]) return;
    const int item = seg[2 * (NP - 1)] + index;
    const int np = item_np[item];
    if (np == 0) return;
    const int* pairs = item_pairs + item * 5;
    const uint8_t* slot = bank + static_cast<long long>(item_slot[item]) * slot_bytes;
    const auto* trel = reinterpret_cast<const uint32_t*>(slot + off_t);
    const auto* suh = reinterpret_cast<const uint16_t*>(slot + off_suh);
    const auto* svh = reinterpret_cast<const uint16_t*>(slot + off_svh);
    had_in_pairs(act, pairs, 1, suh, xs, k, NP);
    __syncthreads();
    const int tk = k / 16;
    float sx0[NP], sx[NP][2], kinv, koff;
    exl3::affine_consts(kinv, koff);
    exl3::block_sum_rows<NP>(xs, k, 0, tk * 4, red, sx0);
#pragma unroll
    for (int j = 0; j < NP; ++j) {
        sx[j][0] = sx0[j];
        sx[j][1] = 0.f;
    }
    const int cpb = 16 / static_cast<int>(gridDim.y);
    const int chunk_base = static_cast<int>(blockIdx.y) * cpb;
    const int warp = threadIdx.x >> 5;
    for (int c = 0; c < cpb; ++c) {
        const int chunk_tile = chunk_base + c;
        const int chunk = chunk_tile * 128;
        sgemv_rounds<NP, KA, true>(trel, xs, &tstage[0][0], 128, n / 16, tk, KA, 0,
                            1, chunk_tile * 8, 1, tk, sx, kinv, koff);
        __syncthreads();
        if (warp < np) had_out_warp(dn + static_cast<size_t>(pairs[warp]) * n + chunk, tstage[warp], svh + chunk);
        if (c + 1 < cpb) __syncthreads();
    }
}

#define G(NP, BLOCK, KA) \
template __global__ void gate_split<NP, BLOCK, KA>(const uint8_t*, long long, \
    const int*, const int*, const int*, const int*, const float*, float*, float*, \
    int, int, int, int, int, int, long long, long long, long long, long long, long long, long long)
#define D(NP, KA) \
template __global__ void down_specialized<NP, KA>(const uint8_t*, long long, \
    const int*, const int*, const int*, const int*, const float*, float*, \
    int, int, int, int, int, int, long long, long long, long long)
G(1, 512, 2); G(2, 512, 2); G(3, 512, 2); G(4, 512, 2); G(5, 512, 2);
G(1, 512, 4); G(2, 512, 4); G(3, 512, 4); G(4, 512, 4); G(5, 512, 4);
D(1, 2); D(2, 2); D(3, 2); D(4, 2); D(5, 2);
D(1, 4); D(2, 4); D(3, 4); D(4, 4); D(5, 4);
#undef G
#undef D
