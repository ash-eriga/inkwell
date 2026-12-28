#pragma once

// One warp transforms one H128 block, lane t holding elements 4t..4t+3. The
// first two stages stay in registers and the last five are shuffles, so the
// stage order (1, 2, 4, ..., 64) matches had_in_pairs and butterfly128.
__device__ __forceinline__ float4 h128_lanes(const float4 in) {
    const int lane = threadIdx.x & 31;
    const float a = in.x + in.y, b = in.x - in.y;
    const float c = in.z + in.w, d = in.z - in.w;
    float v[4] = {a + c, b + d, a - c, b - d};
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[q], s);
            v[q] = (lane & s) ? peer - v[q] : v[q] + peer;
        }
    }
    return make_float4(__fmul_rn(v[0], kInvSqrt128), __fmul_rn(v[1], kInvSqrt128),
                       __fmul_rn(v[2], kInvSqrt128), __fmul_rn(v[3], kInvSqrt128));
}

// Four adjacent half scales starting at p (8-byte aligned).
__device__ __forceinline__ float4 load_scales4(const uint16_t* p) {
    const uint2 w = __ldg(reinterpret_cast<const uint2*>(p));
    return make_float4(__half2float(__ushort_as_half(static_cast<uint16_t>(w.x & 0xffffu))),
                       __half2float(__ushort_as_half(static_cast<uint16_t>(w.x >> 16))),
                       __half2float(__ushort_as_half(static_cast<uint16_t>(w.y & 0xffffu))),
                       __half2float(__ushort_as_half(static_cast<uint16_t>(w.y >> 16))));
}

// Products round before the butterfly (no fma contraction into stage 1).
__device__ __forceinline__ float4 scale4(const float4 v, const float4 c) {
    return make_float4(__fmul_rn(v.x, c.x), __fmul_rn(v.y, c.y),
                       __fmul_rn(v.z, c.z), __fmul_rn(v.w, c.w));
}

// Input Hadamard of block `blk` for all NP rows by the calling warp. Each
// lane adds its four staged outputs to r[j]; h128_reduce finishes the sum.
template <int NP>
__device__ __forceinline__ void had_in_block_sum(const float* x, const int* pairs,
                                                 int n_use, const uint16_t* suh,
                                                 float* out, int k, int blk,
                                                 float (&r)[NP]) {
    const int e = blk * 128 + static_cast<int>(threadIdx.x & 31) * 4;
    const float4 c = load_scales4(suh + e);
#pragma unroll
    for (int j = 0; j < NP; ++j) {
        const float* xr = x + static_cast<size_t>(pairs[j] / n_use) * k;
        const float4 o = h128_lanes(scale4(__ldg(reinterpret_cast<const float4*>(xr + e)), c));
        *reinterpret_cast<float4*>(out + j * k + e) = o;
        r[j] += (o.x + o.y) + (o.z + o.w);
    }
}

// Warp-reduce r[] into this warp's row of the block-wide partial sums. Same
// float4 grouping and shuffle order as exl3::block_sum_rows, without
// re-reading the staged plane or a second barrier.
template <int NP>
__device__ __forceinline__ void h128_reduce(float (&r)[NP], float (*red)[NP]) {
#pragma unroll
    for (int j = 0; j < NP; ++j) {
#pragma unroll
        for (int o = 16; o; o >>= 1) r[j] += __shfl_xor_sync(0xffffffffu, r[j], o);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5][j] = r[j];
    }
}

// Output Hadamard of one 128-column chunk; `in` is this lane's four columns.
__device__ __forceinline__ void had_out_warp(float* dst, const float4 in, const uint16_t* scales) {
    const int e = static_cast<int>(threadIdx.x & 31) * 4;
    *reinterpret_cast<float4*>(dst + e) = scale4(h128_lanes(in), load_scales4(scales + e));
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
    static_assert(BLOCK * 4 == K, "each warp owns exactly one input H128 block");
    extern __shared__ __align__(16) float xs[];
    __shared__ float red[BLOCK / 32][NP];
    __shared__ __align__(16) float part[2][NP][128];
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
    // Warp w stages block w and its partial sum; warps 0..7 cover K half 0.
    {
        float r[NP] = {};
        had_in_block_sum<NP>(x, pairs, n_use, suh, xs, K, warp, r);
        h128_reduce<NP>(r, red);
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
        for (int w = 0; w < 8; ++w) s += red[z * 8 + w][j];
        sx[j] = s;
    }
    float kinv, koff;
    exl3::affine_consts(kinv, koff);
#pragma unroll 1
    for (int t = warp % TILES; t < 8; t += TILES) {
        float a0[NP] = {}, a1[NP] = {};
        exl3::sgemv::run_ptr<KA, 0, NP>(trel, N / 16, blockIdx.z * 8 + t,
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
        const int chunk = blockIdx.z * 128;
        const float4 p0 = reinterpret_cast<const float4*>(part[0][warp])[lane];
        const float4 p1 = reinterpret_cast<const float4*>(part[1][warp])[lane];
        had_out_warp(gu + static_cast<size_t>(pairs[warp]) * (2 * N) + up * N + chunk,
                     make_float4((0.f + p0.x) + p1.x, (0.f + p0.y) + p1.y,
                                 (0.f + p0.z) + p1.z, (0.f + p0.w) + p1.w),
                     svh + chunk);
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
    __shared__ float red[8][NP];
    __shared__ __align__(16) float tstage[NP][128];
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
    const int warp = threadIdx.x >> 5;
    {
        // Warps past the last block store a zero partial sum.
        float r[NP] = {};
        for (int blk = warp; blk < (k >> 7); blk += 8)
            had_in_block_sum<NP>(act, pairs, 1, suh, xs, k, blk, r);
        h128_reduce<NP>(r, red);
    }
    __syncthreads();
    const int tk = k / 16;
    float sx[NP][2], kinv, koff;
    exl3::affine_consts(kinv, koff);
#pragma unroll
    for (int j = 0; j < NP; ++j) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += red[w][j];
        sx[j][0] = s;
        sx[j][1] = 0.f;
    }
    sgemv_rounds<NP, KA, true>(trel, xs, &tstage[0][0], 128, n / 16, tk, KA, 0,
                        1, blockIdx.y * 8, 1, tk, sx, kinv, koff);
    __syncthreads();
    const int chunk = blockIdx.y * 128;
    if (warp < np)
        had_out_warp(dn + static_cast<size_t>(pairs[warp]) * n + chunk,
                     reinterpret_cast<const float4*>(tstage[warp])[threadIdx.x & 31], svh + chunk);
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
