// Batched prefill EXL3 mul1 tiled GEMM (DESIGN §5, group 1).
//
// Ported from Inkwell HEAD prefill.cu: the exact fp32 cores only. The INT8
// activation (dp4a/tc) prefill variants are deliberately NOT ported — they
// trade ~10% output error for speed and violate the V0.2 accuracy contract
// (DESIGN §6: exact prefill by default).
//
// Every output accumulates tk-tile outer, r inner in the reference order; the
// decode reuses exl3_common.cuh, including the K=6 pair path. Shapes: M in
// 16..128 (narrow BM=32 / wide BM=64 tiles, both guard M tails), k and n
// multiples of 128 (the Hadamard block size the format guarantees).

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "exl3_common.cuh"

namespace {

constexpr float PF_INV_SQRT128 = 0.08838834764831845f;

// xh[row] = H128 * (suh .* x[row]) / sqrt(128); one block per 128-block.
__global__ void had_in_pf_kernel(const float* __restrict__ x, const uint16_t* __restrict__ suh,
                                 float* __restrict__ xh, int m, int k) {
    __shared__ float sm[128];
    const int row = blockIdx.y;
    const int base = blockIdx.x * 128;
    const int t = threadIdx.x;
    const int e = base + t;
    sm[t] = (row < m && e < k)
                ? x[static_cast<size_t>(row) * k + e] * __half2float(__ushort_as_half(suh[e]))
                : 0.f;
    __syncthreads();
#pragma unroll
    for (int s = 1; s < 128; s <<= 1) {
        const float u = (t & s) ? sm[t - s] - sm[t] : sm[t] + sm[t + s];
        __syncthreads();
        sm[t] = u;
        __syncthreads();
    }
    if (row < m && e < k) xh[static_cast<size_t>(row) * k + e] = sm[t] * PF_INV_SQRT128;
}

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

// y[row] = svh .* (H128 * t[row]) / sqrt(128); four float4 lanes per warp.
__global__ void had_out_pf_kernel(const float* __restrict__ tmat, const uint16_t* __restrict__ svh,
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

// BM=32/BN=64 dense-tile core, 128 threads, 4x4 register tile. The strided
// column map keeps each shared-memory scalar load contiguous across adjacent
// lanes; the reference reduction order is preserved for every output.
__global__ void __launch_bounds__(128) gemm_narrow_kernel(const uint32_t* __restrict__ trel,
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
__global__ void __launch_bounds__(128) gemm_wide_kernel(const uint32_t* __restrict__ trel,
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

}  // namespace

extern "C" void inkwell_exl3_had_in_pf(const void* x, const void* suh, void* xh, int m, int k,
                                       void* stream) {
    const dim3 grid(static_cast<unsigned>(k / 128), static_cast<unsigned>(m));
    had_in_pf_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(x), static_cast<const uint16_t*>(suh), static_cast<float*>(xh), m,
        k);
}

extern "C" void inkwell_exl3_had_out_pf(const void* t, const void* svh, void* y, int m, int n,
                                        void* stream) {
    const dim3 grid(static_cast<unsigned>((n / 128 + 3) / 4), static_cast<unsigned>(m));
    had_out_pf_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(t), static_cast<const uint16_t*>(svh), static_cast<float*>(y), m,
        n);
}

// One prefill GEMM stage: t = xh @ dec(W) with the affine epilogue. xh is
// [M, k] after had_in_pf; t is [M, n] before had_out_pf.
extern "C" void inkwell_exl3_gemm_pf(const void* trel, const void* xh, void* t, int m, int tk,
                                     int tn, int ka, int halfk, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3 g(static_cast<unsigned>(tn + 3) / 4,
                 static_cast<unsigned>((m + 31) / 32));
    if (m <= 32) {
        gemm_narrow_kernel<<<g, 128, 0, st>>>(static_cast<const uint32_t*>(trel),
                                              static_cast<const float*>(xh),
                                              static_cast<float*>(t), m, tk, tn, ka, halfk);
    } else {
        const dim3 gw(static_cast<unsigned>(tn + 3) / 4, static_cast<unsigned>((m + 63) / 64));
        gemm_wide_kernel<<<gw, 128, 0, st>>>(static_cast<const uint32_t*>(trel),
                                             static_cast<const float*>(xh),
                                             static_cast<float*>(t), m, tk, tn, ka, halfk);
    }
}
