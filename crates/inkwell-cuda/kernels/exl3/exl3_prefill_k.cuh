// Batched prefill EXL3 kernels shared by the clang runtime build and the
// nvcc q4 cubin module (cubin/exl3_q4_cubin.cu). Extracted verbatim from
// exl3_prefill.cu; the .cu keeps only the launchers.

// Every output accumulates tk-tile outer, r inner in the reference order; the
// decode reuses exl3_common.cuh, including the K=6 pair path. Shapes: M in
// 16..128 (narrow BM=32 / wide BM=64 tiles, both guard M tails), k and n
// multiples of 128 (the Hadamard block size the format guarantees).

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "exl3_common.cuh"

#ifdef INKWELL_Q4_EXTERN_C
#define INKWELL_Q4_KERNEL extern "C"
#else
#define INKWELL_Q4_KERNEL
#endif

namespace {

constexpr float PF_INV_SQRT128 = 0.08838834764831845f;

// 128-dim Hadamard via four in-register elements per lane plus five warp
// shuffle levels; same butterfly order as the smem version.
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

__device__ __forceinline__ void store_q8_warp(float (&v)[4], size_t at, int lane,
    int* q, float2* scales) {
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __fmul_rn(v[i], PF_INV_SQRT128);
        amax = fmaxf(amax, fabsf(v[i]));
    }
#pragma unroll
    for (int mask = 1; mask <= 4; mask <<= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    const float inv = amax > 0.f ? 127.f / amax : 0.f;
    unsigned word = 0;
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int qi = max(-127, min(127, __float2int_rn(v[i] * inv)));
        word |= (static_cast<unsigned>(qi) & 255u) << (8*i);
        sum += qi;
    }
    q[at / 4] = static_cast<int>(word);
#pragma unroll
    for (int mask = 1; mask <= 4; mask <<= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, mask);
    if ((lane & 7) == 0) {
        const float scale = amax / 127.f;
        scales[at / 32] = make_float2(scale, scale * static_cast<float>(sum));
    }
}

// Four independent H128 segments per block, one complete warp per segment.
INKWELL_Q4_KERNEL __global__ void had_in_pf_kernel(const float* __restrict__ x, const uint16_t* __restrict__ suh,
                                 float* __restrict__ xh, int m, int k) {
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int seg = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= m || seg * 128 >= k) return;
    const int e = seg * 128 + lane * 4;
    const size_t at = static_cast<size_t>(row) * k + e;
    if ((k & 3) != 0 || seg * 128 + 128 > k) {
        float v[4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (e + i < k)
                v[i] = __fmul_rn(x[at + i], __half2float(__ushort_as_half(suh[e + i])));
        had128_warp(v, lane * 4);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (e + i < k) xh[at + i] = __fmul_rn(v[i], PF_INV_SQRT128);
        return;
    }
    const float4 in = *reinterpret_cast<const float4*>(x + at);
    const uint2 w = *reinterpret_cast<const uint2*>(suh + e);
    float v[4] = {__fmul_rn(in.x, __half2float(__ushort_as_half(w.x & 0xffffu))),
                  __fmul_rn(in.y, __half2float(__ushort_as_half(w.x >> 16))),
                  __fmul_rn(in.z, __half2float(__ushort_as_half(w.y & 0xffffu))),
                  __fmul_rn(in.w, __half2float(__ushort_as_half(w.y >> 16)))};
    had128_warp(v, lane * 4);
    *reinterpret_cast<float4*>(xh + at) = make_float4(
        __fmul_rn(v[0], PF_INV_SQRT128), __fmul_rn(v[1], PF_INV_SQRT128),
        __fmul_rn(v[2], PF_INV_SQRT128), __fmul_rn(v[3], PF_INV_SQRT128));
}

__global__ void had_in_pf_kernel_q8(const float* __restrict__ x, const uint16_t* __restrict__ suh,
                                 int* q, float2* scales, int m, int k, bool staged) {
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int seg = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= m || seg >= k / 128) return;
    const int e = seg * 128 + lane * 4;
    const size_t at = static_cast<size_t>(row) * k + e;
    const float4 in = *reinterpret_cast<const float4*>(x + at);
    const uint2 w = *reinterpret_cast<const uint2*>(suh + e);
    float v[4] = {__fmul_rn(in.x, __half2float(__ushort_as_half(w.x & 0xffffu))),
                  __fmul_rn(in.y, __half2float(__ushort_as_half(w.x >> 16))),
                  __fmul_rn(in.z, __half2float(__ushort_as_half(w.y & 0xffffu))),
                  __fmul_rn(in.w, __half2float(__ushort_as_half(w.y >> 16)))};
    had128_warp(v, lane * 4);
    const size_t dst = staged ? (static_cast<size_t>(e / 32) * m + row) * 32 + e % 32 : at;
    store_q8_warp(v, dst, lane, q, scales);
}

// y[row] = svh .* (H128 * t[row]) / sqrt(128); four float4 lanes per warp.
INKWELL_Q4_KERNEL __global__ void had_out_pf_kernel(const float* __restrict__ tmat, const uint16_t* __restrict__ svh,
                                  float* __restrict__ y, int m, int n) {
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int seg = blockIdx.x * (blockDim.x >> 5) + wid;
    const int base = seg * 128;
    if (row >= m || seg >= n / 128) return;
    const int e0 = base + lane * 4;
    const float4 tv = *reinterpret_cast<const float4*>(tmat + static_cast<size_t>(row) * n + e0);
    float v[4] = {tv.x, tv.y, tv.z, tv.w};
    had128_warp(v, lane * 4);
    const uint2 sv = *reinterpret_cast<const uint2*>(svh + e0);
    *reinterpret_cast<float4*>(y + static_cast<size_t>(row) * n + e0) = make_float4(
        __fmul_rn(__fmul_rn(v[0], PF_INV_SQRT128), __half2float(__ushort_as_half(static_cast<uint16_t>(sv.x & 0xffffu)))),
        __fmul_rn(__fmul_rn(v[1], PF_INV_SQRT128), __half2float(__ushort_as_half(static_cast<uint16_t>(sv.x >> 16)))),
        __fmul_rn(__fmul_rn(v[2], PF_INV_SQRT128), __half2float(__ushort_as_half(static_cast<uint16_t>(sv.y & 0xffffu)))),
        __fmul_rn(__fmul_rn(v[3], PF_INV_SQRT128), __half2float(__ushort_as_half(static_cast<uint16_t>(sv.y >> 16)))));
}

__global__ void had_out_swiglu_had_in_kernel(
    const float* gt, const float* ut, const uint16_t* gs, const uint16_t* us,
    const uint16_t* ds, float* xh) {
    const int lane = threadIdx.x & 31;
    const int col = (threadIdx.x >> 5) * 128 + lane * 4;
    const size_t at = static_cast<size_t>(blockIdx.x) * 512 + col;
    const float4 gv = *reinterpret_cast<const float4*>(gt + at);
    const float4 uv = *reinterpret_cast<const float4*>(ut + at);
    float g[4] = {gv.x, gv.y, gv.z, gv.w};
    float u[4] = {uv.x, uv.y, uv.z, uv.w};
    had128_warp(g, lane * 4);
    had128_warp(u, lane * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gate = __fmul_rn(__fmul_rn(g[i], PF_INV_SQRT128),
                                     __half2float(__ushort_as_half(gs[col + i])));
        const float up = __fmul_rn(__fmul_rn(u[i], PF_INV_SQRT128),
                                   __half2float(__ushort_as_half(us[col + i])));
        const float act = __fmul_rn(gate / (1.f + expf(-gate)), up);
        g[i] = __fmul_rn(act, __half2float(__ushort_as_half(ds[col + i])));
    }
    had128_warp(g, lane * 4);
    *reinterpret_cast<float4*>(xh + at) = make_float4(
        g[0] * PF_INV_SQRT128, g[1] * PF_INV_SQRT128,
        g[2] * PF_INV_SQRT128, g[3] * PF_INV_SQRT128);
}

__global__ void had_out_swiglu_had_in_kernel_q8(
    const float* gt, const float* ut, const uint16_t* gs, const uint16_t* us,
    const uint16_t* ds, int* q, float2* scales, int m, bool staged) {
    const int lane = threadIdx.x & 31;
    const int col = (threadIdx.x >> 5) * 128 + lane * 4;
    const size_t at = static_cast<size_t>(blockIdx.x) * 512 + col;
    const float4 gv = *reinterpret_cast<const float4*>(gt + at);
    const float4 uv = *reinterpret_cast<const float4*>(ut + at);
    float g[4] = {gv.x, gv.y, gv.z, gv.w};
    float u[4] = {uv.x, uv.y, uv.z, uv.w};
    had128_warp(g, lane * 4);
    had128_warp(u, lane * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gate = __fmul_rn(__fmul_rn(g[i], PF_INV_SQRT128),
                                     __half2float(__ushort_as_half(gs[col + i])));
        const float up = __fmul_rn(__fmul_rn(u[i], PF_INV_SQRT128),
                                   __half2float(__ushort_as_half(us[col + i])));
        const float act = __fmul_rn(gate / (1.f + expf(-gate)), up);
        g[i] = __fmul_rn(act, __half2float(__ushort_as_half(ds[col + i])));
    }
    had128_warp(g, lane * 4);
    const size_t dst = staged
        ? (static_cast<size_t>(col / 32) * m + blockIdx.x) * 32 + col % 32 : at;
    store_q8_warp(g, dst, lane, q, scales);
}

// Decode a lane's four weights from already-loaded ring words (two words per
// extraction; the second pair is only read on the K=6 path).
__device__ __forceinline__ void decode4_words(uint32_t r0, uint32_t r1, uint32_t r0b, uint32_t r1b,
                                              const exl3::WinGeo& geo, bool paired, float (&f)[4]) {
    if (paired) {
        const uint32_t x = __funnelshift_l(r1, r0, geo.d);
        f[0] = exl3::bs_f32(x >> 16);
        f[1] = exl3::bs_f32((x >> (16 - geo.s1)) & 0xffffu);
        f[2] = exl3::bs_f32((x >> (16 - geo.s2)) & 0xffffu);
        f[3] = exl3::bs_f32((x >> (16 - geo.s3)) & 0xffffu);
    } else {
        const uint32_t xa = __funnelshift_l(r1, r0, geo.d);
        const uint32_t xb = __funnelshift_l(r1b, r0b, geo.d2);
        f[0] = exl3::bs_f32(xa >> 16);
        f[1] = exl3::bs_f32((xa >> (16 - geo.s1)) & 0xffffu);
        f[2] = exl3::bs_f32(xb >> 16);
        f[3] = exl3::bs_f32((xb >> (16 - geo.s1)) & 0xffffu);
    }
}

// A warp quantizes one contiguous activation block. This plane can be
// reused by every output-column CTA.
__global__ void exl3_quant_f32_to_q8_k32(const float* x, int* packed, float2* scales,
                                        int blocks) {
    const int block = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (block >= blocks) return;
    const float v = x[static_cast<size_t>(block) * 32 + lane];
    float amax = fabsf(v);
    for (int mask = 16; mask != 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    }
    const float scale = amax / 127.f;
    const float inv_scale = amax > 0.f ? 127.f / amax : 0.f;
    const int q = max(-127, min(127, __float2int_rn(v * inv_scale)));
    unsigned word = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned part = __shfl_sync(0xffffffffu, q, (lane & ~3) + i);
        word |= (part & 255u) << (i * 8);
    }
    if ((lane & 3) == 0) packed[static_cast<size_t>(block) * 8 + lane / 4] = static_cast<int>(word);
    int sum = q;
    for (int mask = 16; mask != 0; mask >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, mask);
    if (lane == 0) scales[block] = make_float2(scale, scale * static_cast<float>(sum));
}

// BM=32/BN=64 dense-tile core, 128 threads, 4x4 register tile. The strided
// column map keeps each shared-memory scalar load contiguous across adjacent
// lanes; the reference reduction order is preserved for every output.
INKWELL_Q4_KERNEL __global__ void __launch_bounds__(128) gemm_narrow_kernel(const uint32_t* __restrict__ trel,
                                                          const float* __restrict__ x,
                                                          float* __restrict__ y, int M, int tk,
                                                          int tn, int ka, int hk) {
    constexpr int BM = 32, BN = 64, RM = 4, RN = 4;
    constexpr int NTILE = BN / 16;
    const bool paired = exl3::pairable_ka(ka, hk);
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM;
    const int tn0 = blockIdx.x * NTILE;
    const int w = exl3::words_of(ka, hk);
    const float KINV = __half2float(__ushort_as_half(0x1eee));
    const float KOFF = 1024.f * KINV + __half2float(__ushort_as_half(0xc931));

    __shared__ float Ws[16][BN + 1];
    __shared__ float Xs[16][BM + 1];

    const int dtile = tid >> 5;
    const int du = tid & 31;
    const int dc = du >> 1;
    const int dm = du & 1;
    exl3::WinGeo plan[2];
#pragma unroll
    for (int z = 0; z < 2; ++z) plan[z] = exl3::win_geo(dc, dm + 2 * z, ka, hk);

    const int ty = tid >> 4;
    const int tx = tid & 15;
    float acc[RM][RN];
    float sx[RM];
#pragma unroll
    for (int im = 0; im < RM; ++im) {
        sx[im] = 0.f;
#pragma unroll
        for (int in = 0; in < RN; ++in) acc[im][in] = 0.f;
    }

    for (int tk_i = 0; tk_i < tk; ++tk_i) {
        const int tn_i = tn0 + dtile;
        const uint32_t* tile_ring = trel + (static_cast<size_t>(tk_i) * tn + tn_i) * static_cast<size_t>(w);
        for (int idx = tid; idx < 16 * BM; idx += 128) {
            const int mm = idx >> 4;
            const int rr = idx & 15;
            const int gm = m0 + mm;
            Xs[rr][mm] = (gm < M) ? x[static_cast<size_t>(gm) * tk * 16 + tk_i * 16 + rr] : 0.f;
        }
        if (tn_i < tn) {
            const int col = dtile * 16 + dc;
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                const int dmz = dm + 2 * z;
                float f[4];
                if (paired) {
                    decode4_words(__ldg(tile_ring + plan[z].m0), __ldg(tile_ring + plan[z].m1), 0u,
                                  0u, plan[z], true, f);
                } else {
                    decode4_words(__ldg(tile_ring + plan[z].m0), __ldg(tile_ring + plan[z].m1),
                                  __ldg(tile_ring + plan[z].m0b), __ldg(tile_ring + plan[z].m1b),
                                  plan[z], false, f);
                }
                Ws[2 * dmz][col] = f[0];
                Ws[2 * dmz + 1][col] = f[1];
                Ws[2 * dmz + 8][col] = f[2];
                Ws[2 * dmz + 9][col] = f[3];
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            float xv[RM];
#pragma unroll
            for (int im = 0; im < RM; ++im) {
                xv[im] = Xs[r][ty * RM + im];
                sx[im] += xv[im];
            }
            float wv[RN];
            for (int in = 0; in < RN; ++in) wv[in] = Ws[r][tx + in * 16];
#pragma unroll
            for (int im = 0; im < RM; ++im)
#pragma unroll
                for (int in = 0; in < RN; ++in) acc[im][in] = fmaf(xv[im], wv[in], acc[im][in]);
        }
        __syncthreads();
    }

    const int N = tn * 16;
#pragma unroll
    for (int im = 0; im < RM; ++im) {
        const int gm = m0 + ty * RM + im;
        if (gm < M) {
            const float off = KOFF * sx[im];
#pragma unroll
            for (int in = 0; in < RN; ++in) {
                const int gn = tn0 * 16 + tx + in * 16;
                if (gn < N) y[static_cast<size_t>(gm) * N + gn] = fmaf(KINV, acc[im][in], off);
            }
        }
    }
}

// BM=64/BN=64 dense-tile core, 128 threads, 4x8 register tile, double-buffered
// smem; the strided column map makes each shared-memory scalar load contiguous
// across adjacent lanes and preserves the reference reduction order.
INKWELL_Q4_KERNEL __global__ void __launch_bounds__(128) gemm_wide_kernel(const uint32_t* __restrict__ trel,
                                                        const float* __restrict__ x,
                                                        float* __restrict__ y, int M, int tk,
                                                        int tn, int ka, int hk) {
    constexpr int BM = 64, BN = 64, RM = 4, RN = 8;
    constexpr int NTILE = BN / 16;
    const bool paired = exl3::pairable_ka(ka, hk);
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM;
    const int tn0 = blockIdx.x * NTILE;
    const int w = exl3::words_of(ka, hk);
    const float KINV = __half2float(__ushort_as_half(0x1eee));
    const float KOFF = 1024.f * KINV + __half2float(__ushort_as_half(0xc931));

    __shared__ __align__(16) float Ws[2][16][BN + 4];
    __shared__ __align__(16) float Xs[2][16][BM + 4];

    const int dtile = tid >> 5;
    const int du = tid & 31;
    const int dc = du >> 1;
    const int dm = du & 1;
    exl3::WinGeo plan[2];
#pragma unroll
    for (int z = 0; z < 2; ++z) plan[z] = exl3::win_geo(dc, dm + 2 * z, ka, hk);

    const int ty = tid >> 3;
    const int tx = tid & 7;
    float acc[RM][RN];
    float sx[RM];
#pragma unroll
    for (int im = 0; im < RM; ++im) {
        sx[im] = 0.f;
#pragma unroll
        for (int in = 0; in < RN; ++in) acc[im][in] = 0.f;
    }

    float4 xreg[2];
    uint32_t rw[2][4];
    auto load_tile = [&](int tk_i) {
        const int tn_i = tn0 + dtile;
#pragma unroll
        for (int ii = 0; ii < 2; ++ii) {
            const int idx = tid + ii * 128;
            const int mm = idx >> 2;
            const int rq = idx & 3;
            const int gm = m0 + mm;
            xreg[ii] = (gm < M)
                ? *reinterpret_cast<const float4*>(x + static_cast<size_t>(gm) * tk * 16 + tk_i * 16 + rq * 4)
                : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (tn_i < tn) {
            const uint32_t* tile_ring = trel + (static_cast<size_t>(tk_i) * tn + tn_i) * static_cast<size_t>(w);
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                rw[z][0] = __ldg(tile_ring + plan[z].m0);
                rw[z][1] = __ldg(tile_ring + plan[z].m1);
                if (!paired) {
                    rw[z][2] = __ldg(tile_ring + plan[z].m0b);
                    rw[z][3] = __ldg(tile_ring + plan[z].m1b);
                }
            }
        }
    };
    auto store_tile = [&](int tk_i, int buf) {
        const int tn_i = tn0 + dtile;
#pragma unroll
        for (int ii = 0; ii < 2; ++ii) {
            const int idx = tid + ii * 128;
            const int mm = idx >> 2;
            const int rq = idx & 3;
            Xs[buf][rq * 4][mm] = xreg[ii].x;
            Xs[buf][rq * 4 + 1][mm] = xreg[ii].y;
            Xs[buf][rq * 4 + 2][mm] = xreg[ii].z;
            Xs[buf][rq * 4 + 3][mm] = xreg[ii].w;
        }
        if (tn_i < tn) {
            const int col = dtile * 16 + dc;
            const int wcol = (col & 7) + (col >> 3) * 4 + ((col & 4) ? 28 : 0);
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                const int dmz = dm + 2 * z;
                float f[4];
                if (paired) {
                    decode4_words(rw[z][0], rw[z][1], 0u, 0u, plan[z], true, f);
                } else {
                    decode4_words(rw[z][0], rw[z][1], rw[z][2], rw[z][3], plan[z], false, f);
                }
                Ws[buf][2 * dmz][wcol] = f[0];
                Ws[buf][2 * dmz + 1][wcol] = f[1];
                Ws[buf][2 * dmz + 8][wcol] = f[2];
                Ws[buf][2 * dmz + 9][wcol] = f[3];
            }
        }
    };

    load_tile(0);
    store_tile(0, 0);
    __syncthreads();
    for (int tk_i = 0; tk_i < tk; ++tk_i) {
        const int cur = tk_i & 1;
        const bool have_next = tk_i + 1 < tk;
        if (have_next) load_tile(tk_i + 1);
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const float4 xv4 = *reinterpret_cast<const float4*>(&Xs[cur][r][ty * RM]);
            const float xv[RM] = {xv4.x, xv4.y, xv4.z, xv4.w};
#pragma unroll
            for (int im = 0; im < RM; ++im) sx[im] += xv[im];
            const float4 wa4 = *reinterpret_cast<const float4*>(&Ws[cur][r][tx * 4]);
            const float4 wb4 = *reinterpret_cast<const float4*>(&Ws[cur][r][32 + tx * 4]);
            const float wv[RN] = {wa4.x, wa4.y, wa4.z, wa4.w, wb4.x, wb4.y, wb4.z, wb4.w};
#pragma unroll
            for (int im = 0; im < RM; ++im)
#pragma unroll
                for (int in = 0; in < RN; ++in) acc[im][in] = fmaf(xv[im], wv[in], acc[im][in]);
        }
        if (have_next) store_tile(tk_i + 1, cur ^ 1);
        __syncthreads();
    }

    const int N = tn * 16;
#pragma unroll
    for (int im = 0; im < RM; ++im) {
        const int gm = m0 + ty * RM + im;
        if (gm < M) {
            const float off = KOFF * sx[im];
#pragma unroll
            for (int in = 0; in < RN; ++in) {
                const int gn = tn0 * 16 + tx * RN + in;
                if (gn < N) y[static_cast<size_t>(gm) * N + gn] = fmaf(KINV, acc[im][in], off);
            }
        }
    }
}


// Each warp reads two neighboring trellis rings and writes one [16][32B] span.
__global__ void exl3_dequant_to_q8_kernel(
    const uint32_t* trel, uint4* w, int tn, int ka, int hk) {
    const int col = blockIdx.x * 64 + (threadIdx.x >> 1);
    const int half = threadIdx.x & 1;
    const int kb = blockIdx.y * 2 + half;
    const auto* ring = trel + (static_cast<size_t>(kb) * tn + col / 16)
        * exl3::words_of(ka, hk);
    const bool paired = exl3::pairable_ka(ka, hk);
    unsigned v[4][4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const auto g = exl3::win_geo(col & 15, p, ka, hk);
        const unsigned a = __funnelshift_l(__ldg(ring + g.m1), __ldg(ring + g.m0), g.d);
        const unsigned b = paired ? a : __funnelshift_l(
            __ldg(ring + g.m1b), __ldg(ring + g.m0b), g.d2);
        const unsigned state[4] = {a >> 16, a >> (16 - g.s1),
            paired ? a >> (16 - g.s2) : b >> 16,
            paired ? a >> (16 - g.s3) : b >> (16 - g.s1)};
#pragma unroll
        for (int i = 0; i < 4; ++i)
            v[p][i] = exl3::q8_weight(exl3::bytesum_u32(exl3::mul16_low(state[i]), 0u));
    }
    const auto pack = [&](int p, int i) {
        return v[p][i] | (v[p][i+1] << 8) | (v[p+1][i] << 16) | (v[p+1][i+1] << 24);
    };
    w[(static_cast<size_t>(blockIdx.y) * (tn * 16) + col) * 2 + half] =
        make_uint4(pack(0, 0), pack(2, 0), pack(0, 2), pack(2, 2));
}

// Register tile and double-buffered staging adapted from Prometheus prefill_gemm.cu.
template <int BM, int NTHR>
__launch_bounds__(NTHR, 2) __global__ void exl3_q8_gemm_wide_kernel(
    const uint4* __restrict__ w, const int8_t* __restrict__ x,
    const float2* __restrict__ dx, float* __restrict__ out, int n, int k, int m) {
#if __CUDA_ARCH__ >= 610
    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    const float residual = fmaf(510.f, kinv, koff);
    float input_sum[4] = {};
    constexpr int BN = 64, RM = 4, RN = 8;
    constexpr int SW = BN + 4, SX = BM + 4;
    __shared__ __align__(16) uint32_t sw[2][8][SW];
    __shared__ __align__(16) uint32_t sx[2][8][SX];
    __shared__ float2 sdx[2][BM];

    const int tid = threadIdx.x;
    const int ty = tid >> 3;
    const int tx = tid & 7;
    const int c0 = blockIdx.x * BN;
    const int r0 = blockIdx.y * BM;
    const int nblk = k >> 5;

    float acc[RM][RN];
    int iacc[RM][RN];
#pragma unroll
    for (int i = 0; i < RM; ++i) {
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            acc[i][j] = 0.0f;
            iacc[i][j] = 0;
        }
    }

    // Staging registers: one `uint4` per thread per row half (the split quants plane is
    // contiguous, so a 32-value block is two LDG.E.128). `PW` counts `uint4`s; the smem
    // store scatters each one's four words to the same slots the old scalar-`u32` staging
    // filled, so the compute-side panels (and their conflict-free LDS.128 reads) are
    // unchanged.
    constexpr int PW = (BN * 2 + NTHR - 1) / NTHR;
    constexpr int PX = 2 * BM / NTHR;
    uint4 pw[PW];
    uint4 px[PX];
    auto stage = [&](int b) {
#pragma unroll
        for (int i = 0; i < PW; ++i) {
            const int t = tid + i * NTHR;
            if (t < BN * 2) {
                const int gc = c0 + (t >> 1);
                const int src = gc < n ? gc : c0;
                pw[i] = w[(static_cast<size_t>(b) * n + src) * 2 + (t & 1)];
            }
        }
        // One uint4 per thread: thread tid stages half (tid&1) of row (tid>>1).
#pragma unroll
        for (int i = 0; i < PX; ++i) {
            const int t = tid + i * NTHR;
            const int gr = r0 + (t >> 1);
            const int src = gr < m ? gr : r0;
            px[i] = reinterpret_cast<const uint4*>(x)[
                (static_cast<size_t>(b) * m + src) * 2 + (t & 1)];
        }
    };
    auto store = [&](int b) {
        const int slot = b & 1;
#pragma unroll
        for (int i = 0; i < PW; ++i) {
            const int t = tid + i * NTHR;
            if (t < BN * 2) {
                const int col = t >> 1;
                const uint32_t v[4] = {pw[i].x, pw[i].y, pw[i].z, pw[i].w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int wcol = (col & 7) + (col >> 3) * 4 + ((col & 4) ? 28 : 0);
                    sw[slot][(t & 1) * 4 + q][wcol] = v[q];
                }
            }
        }
#pragma unroll
        for (int i = 0; i < PX; ++i) {
            const int t = tid + i * NTHR;
            const uint32_t v[4] = {px[i].x, px[i].y, px[i].z, px[i].w};
#pragma unroll
            for (int q = 0; q < 4; ++q) sx[slot][4 * (t & 1) + q][t >> 1] = v[q];
        }
        if (tid < BM) {
            const int gr = r0 + tid;
            sdx[slot][tid] = gr < m ? __ldg(dx + (size_t)b * m + gr) : make_float2(0.f, 0.f);
        }
    };

    stage(0);
    store(0);
    __syncthreads();

    for (int b = 0; b < nblk; ++b) {
        const int cur = b & 1;
        const bool more = b + 1 < nblk;
        if (more) stage(b + 1);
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
            for (int i = 0; i < RM; ++i) {
#pragma unroll
                for (int j = 0; j < RN; ++j) {
                    iacc[i][j] = __dp4a(static_cast<int>(wv[j]), xv[i], iacc[i][j]);
                }
            }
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
        if (more) store(b + 1);
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < RM; ++i) {
        const int gr = r0 + ty * RM + i;
        if (gr >= m) continue;
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            const int gc = c0 + tx * RN + j;
            if (gc < n) out[(size_t)gr * n + gc] = fmaf(4.f * kinv, acc[i][j], residual * input_sum[i]);
        }
    }
#endif
}

__global__ void __launch_bounds__(256, 2) exl3_gemm_pf_dp4a(
    const uint32_t* trel, const int* xq, const float2* xs, float* out,
    int m, int tk, int tn, int ka, int hk) {
#if __CUDA_ARCH__ >= 610
    constexpr int BM = 64;
    __shared__ __align__(16) int wx[2][8][68], xx[2][8][BM + 4];
    __shared__ float2 sx[2][BM];
    const int tid = threadIdx.x, col = tid & 63;
    const int half = (tid >> 6) & 1, pair = tid >> 7;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * 64;
    const int rm = (tid >> 4) * 4, rn = (tid & 15) * 4;
    const int blocks = tk / 2, n = tn * 16;
    const int words = exl3::words_of(ka, hk);
    const bool paired = exl3::pairable_ka(ka, hk);
    const auto geo0 = exl3::win_geo(col & 15, 2 * pair, ka, hk);
    const auto geo1 = exl3::win_geo(col & 15, 2 * pair + 1, ka, hk);
    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    const float residual = fmaf(510.f, kinv, koff);
    unsigned rw[2][4];
    int4 xreg;
    float2 scale_reg;
    auto prefetch = [&](int b) {
        if (tid < 256) {
            const auto* ring = trel + (static_cast<size_t>(2*b+half)*tn
                + col0/16 + col/16)*words;
            auto get = [&](const exl3::WinGeo& geo, unsigned (&r)[4]) {
                r[0] = __ldg(ring+geo.m0); r[1] = __ldg(ring+geo.m1);
                if (!paired) { r[2] = __ldg(ring+geo.m0b); r[3] = __ldg(ring+geo.m1b); }
            };
            get(geo0, rw[0]); get(geo1, rw[1]);
        }
        const int lane = tid;
        if (lane < 128) {
            const int r = lane % BM;
            const size_t at = static_cast<size_t>(row0+r)*blocks+b;
            xreg = row0+r < m
                ? __ldg(reinterpret_cast<const int4*>(xq + at*8 + (lane / BM)*4))
                : make_int4(0, 0, 0, 0);
            if (lane < BM) scale_reg = row0+r < m ? __ldg(xs+at) : make_float2(0.f, 0.f);
        }
    };
    auto commit = [&](int stage) {
      if (tid < 256) {
        auto decode = [&](const exl3::WinGeo& geo, const unsigned (&r)[4], unsigned (&f)[4]) {
            const unsigned a = __funnelshift_l(r[1], r[0], geo.d);
            const unsigned b = paired ? a : __funnelshift_l(
                r[3], r[2], geo.d2);
            const auto q = [](unsigned v) {
                return exl3::q8_weight(exl3::bytesum_u32(exl3::mul16_low(v), 0u));
            };
            f[0] = q(a >> 16);
            f[1] = q(a >> (16-geo.s1));
            f[2] = q(paired ? a >> (16-geo.s2) : b >> 16);
            f[3] = q(paired ? a >> (16-geo.s3) : b >> (16-geo.s1));
        };
        unsigned f[4], g[4];
        decode(geo0, rw[0], f);
        decode(geo1, rw[1], g);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned packed = f[2*j] | (f[2*j+1] << 8)
                | (g[2*j] << 16) | (g[2*j+1] << 24);
            wx[stage][half*4 + pair + 2*j][col] = static_cast<int>(packed);
        }
      }
        const int lane = tid;
        if (lane < 128) {
            const int r = lane % BM, j = (lane / BM)*4;
            {
                xx[stage][j][r] = xreg.x; xx[stage][j+1][r] = xreg.y;
                xx[stage][j+2][r] = xreg.z; xx[stage][j+3][r] = xreg.w;
                if (lane < BM) sx[stage][r] = scale_reg;
            }
        }
    };
    float acc[4][4] = {};
    float input_sum[4] = {};
    prefetch(0);
    commit(0);
    __syncthreads();
    for (int b = 0; b < blocks; ++b) {
        const int cur = b & 1;
        if (b+1 < blocks) prefetch(b+1);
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
        if (b+1 < blocks) commit(cur ^ 1);
        __syncthreads();
    }
    for (int i = 0; i < 4 && row0+rm+i < m; ++i)
        for (int j = 0; j < 4; ++j)
            out[static_cast<size_t>(row0+rm+i)*n+col0+rn+j] =
                fmaf(4.f * kinv, acc[i][j], residual * input_sum[i]);
#endif
}

__global__ void __launch_bounds__(512, 1) exl3_gemm_pf_dp4a_bm128(
    const uint32_t* trel, const int* xq, const float2* xs, float* out,
    int m, int tk, int tn, int ka, int hk) {
#if __CUDA_ARCH__ >= 610
    constexpr int BM = 128;
    __shared__ __align__(16) int wx[2][8][68], xx[2][8][BM + 4];
    __shared__ float2 sx[2][BM];
    const int tid = threadIdx.x, col = tid & 63;
    const int half = (tid >> 6) & 1, pair = tid >> 7;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * 64;
    const int rm = (tid >> 4) * 4, rn = (tid & 15) * 4;
    const int blocks = tk / 2, n = tn * 16;
    const int words = exl3::words_of(ka, hk);
    const bool paired = exl3::pairable_ka(ka, hk);
    const auto geo0 = exl3::win_geo(col & 15, 2 * pair, ka, hk);
    const auto geo1 = exl3::win_geo(col & 15, 2 * pair + 1, ka, hk);
    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    const float residual = fmaf(510.f, kinv, koff);
    unsigned rw[2][4];
    int4 xreg;
    float2 scale_reg;
    auto prefetch = [&](int b) {
        if (tid < 256) {
            const auto* ring = trel + (static_cast<size_t>(2*b+half)*tn
                + col0/16 + col/16)*words;
            auto get = [&](const exl3::WinGeo& geo, unsigned (&r)[4]) {
                r[0] = __ldg(ring+geo.m0); r[1] = __ldg(ring+geo.m1);
                if (!paired) { r[2] = __ldg(ring+geo.m0b); r[3] = __ldg(ring+geo.m1b); }
            };
            get(geo0, rw[0]); get(geo1, rw[1]);
        }
        const int lane = BM == 128 ? tid - 256 : tid;
        if (lane >= 0) {
            const int r = lane % BM;
            const size_t at = static_cast<size_t>(row0+r)*blocks+b;
            xreg = row0+r < m
                ? __ldg(reinterpret_cast<const int4*>(xq + at*8 + (lane / BM)*4))
                : make_int4(0, 0, 0, 0);
            if (lane < BM) scale_reg = row0+r < m ? __ldg(xs+at) : make_float2(0.f, 0.f);
        }
    };
    auto commit = [&](int stage) {
      if (tid < 256) {
        auto decode = [&](const exl3::WinGeo& geo, const unsigned (&r)[4], unsigned (&f)[4]) {
            const unsigned a = __funnelshift_l(r[1], r[0], geo.d);
            const unsigned b = paired ? a : __funnelshift_l(
                r[3], r[2], geo.d2);
            const auto q = [](unsigned v) {
                return exl3::q8_weight(exl3::bytesum_u32(exl3::mul16_low(v), 0u));
            };
            f[0] = q(a >> 16);
            f[1] = q(a >> (16-geo.s1));
            f[2] = q(paired ? a >> (16-geo.s2) : b >> 16);
            f[3] = q(paired ? a >> (16-geo.s3) : b >> (16-geo.s1));
        };
        unsigned f[4], g[4];
        decode(geo0, rw[0], f);
        decode(geo1, rw[1], g);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned packed = f[2*j] | (f[2*j+1] << 8)
                | (g[2*j] << 16) | (g[2*j+1] << 24);
            wx[stage][half*4 + pair + 2*j][col] = static_cast<int>(packed);
        }
      }
        const int lane = BM == 128 ? tid - 256 : tid;
        if (lane >= 0) {
            const int r = lane % BM, j = (lane / BM)*4;
            {
                xx[stage][j][r] = xreg.x; xx[stage][j+1][r] = xreg.y;
                xx[stage][j+2][r] = xreg.z; xx[stage][j+3][r] = xreg.w;
                if (lane < BM) sx[stage][r] = scale_reg;
            }
        }
    };
    float acc[4][4] = {};
    float input_sum[4] = {};
    prefetch(0);
    commit(0);
    __syncthreads();
    for (int b = 0; b < blocks; ++b) {
        const int cur = b & 1;
        if (b+1 < blocks) prefetch(b+1);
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
        if (b+1 < blocks) commit(cur ^ 1);
        __syncthreads();
    }
    for (int i = 0; i < 4 && row0+rm+i < m; ++i)
        for (int j = 0; j < 4; ++j)
            out[static_cast<size_t>(row0+rm+i)*n+col0+rn+j] =
                fmaf(4.f * kinv, acc[i][j], residual * input_sum[i]);
#endif
}

}  // namespace

#undef INKWELL_Q4_KERNEL
