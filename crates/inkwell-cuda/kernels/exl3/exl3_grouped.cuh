// One descriptor per 16-row tile: bank slot, valid rows, then pair IDs.
#include "exl3_grouped_geom.cuh"
namespace {
template<int R>
__global__ void grouped_had_in_q8(const float* __restrict__ x, const char* __restrict__ bank,
    const int* __restrict__ descs, char* __restrict__ xh, GroupedGeom geom, int n_use) {
    const int p = blockIdx.z & 1, tile = blockIdx.z >> 1, k = 2048;
    const int* desc = descs + static_cast<size_t>(tile) * (R + 2);
    const int m = __ldg(desc + 1);
    const int row0 = blockIdx.y * 4;
    const int lane = threadIdx.x & 31;
    const int seg = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row0 >= m || seg >= k / 128) return;
    const auto* suh = reinterpret_cast<const uint16_t*>(grouped_bank(bank, desc, geom) + geom.p[p].suh);
    auto* q = reinterpret_cast<int*>(xh + static_cast<size_t>(tile) * (R * 5120)
                                            + static_cast<size_t>(p) * (R * 2560));
    auto* scales = reinterpret_cast<float2*>(q + R * 512);
    const int e = seg * 128 + lane * 4;
    const uint2 w = __ldg(reinterpret_cast<const uint2*>(suh + e));
    const float s0 = __half2float(__ushort_as_half(static_cast<uint16_t>(w.x & 0xffffu)));
    const float s1 = __half2float(__ushort_as_half(static_cast<uint16_t>(w.x >> 16)));
    const float s2 = __half2float(__ushort_as_half(static_cast<uint16_t>(w.y & 0xffffu)));
    const float s3 = __half2float(__ushort_as_half(static_cast<uint16_t>(w.y >> 16)));
    const size_t dst_base = static_cast<size_t>(e / 32) * R * 32 + (e % 32);
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + r;
        if (row >= m) break;
        const size_t at = static_cast<size_t>(__ldg(desc + 2 + row) / n_use) * k + e;
        const float4 in = __ldg(reinterpret_cast<const float4*>(x + at));
        float v[4] = {__fmul_rn(in.x, s0), __fmul_rn(in.y, s1),
                      __fmul_rn(in.z, s2), __fmul_rn(in.w, s3)};
        had128_warp(v, lane * 4);
        store_q8_warp(v, dst_base + static_cast<size_t>(row) * 32, lane, q, scales);
    }
}
template<int R>
__global__ void grouped_swiglu_q8(const float* __restrict__ gu, const char* __restrict__ bank,
    const int* __restrict__ descs, char* __restrict__ xh, GroupedGeom geom) {
    const int tile = blockIdx.y, row0 = blockIdx.x * 4;
    const int* desc = descs + static_cast<size_t>(tile) * (R + 2);
    const int m = __ldg(desc + 1);
    if (row0 >= m) return;
    const char* base = grouped_bank(bank, desc, geom);
    const auto* gs = reinterpret_cast<const uint16_t*>(base + geom.p[0].svh);
    const auto* us = reinterpret_cast<const uint16_t*>(base + geom.p[1].svh);
    const auto* ds = reinterpret_cast<const uint16_t*>(base + geom.p[2].suh);
    const float* gt = gu + static_cast<size_t>(tile) * R * 1024;
    const float* ut = gt + R * 512;
    auto* q = reinterpret_cast<int*>(xh + static_cast<size_t>(tile) * (R * 5120));
    auto* scales = reinterpret_cast<float2*>(q + R * 128);
    const int lane = threadIdx.x & 31;
    const int col = (threadIdx.x >> 5) * 128 + lane * 4;
    const uint2 gw = __ldg(reinterpret_cast<const uint2*>(gs + col));
    const uint2 uw = __ldg(reinterpret_cast<const uint2*>(us + col));
    const uint2 dw = __ldg(reinterpret_cast<const uint2*>(ds + col));
    const float g_s[4] = {
        __half2float(__ushort_as_half(static_cast<uint16_t>(gw.x & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(gw.x >> 16))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(gw.y & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(gw.y >> 16)))};
    const float u_s[4] = {
        __half2float(__ushort_as_half(static_cast<uint16_t>(uw.x & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(uw.x >> 16))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(uw.y & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(uw.y >> 16)))};
    const float d_s[4] = {
        __half2float(__ushort_as_half(static_cast<uint16_t>(dw.x & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(dw.x >> 16))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(dw.y & 0xffffu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(dw.y >> 16)))};
    const size_t dst_base = static_cast<size_t>(col / 32) * R * 32 + (col % 32);
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + r;
        if (row >= m) break;
        const size_t at = static_cast<size_t>(row) * 512 + col;
        const float4 gv = __ldg(reinterpret_cast<const float4*>(gt + at));
        const float4 uv = __ldg(reinterpret_cast<const float4*>(ut + at));
        float g[4] = {gv.x, gv.y, gv.z, gv.w};
        float u[4] = {uv.x, uv.y, uv.z, uv.w};
        had128_warp(g, lane * 4);
        had128_warp(u, lane * 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float gate = __fmul_rn(__fmul_rn(g[i], PF_INV_SQRT128), g_s[i]);
            const float up = __fmul_rn(__fmul_rn(u[i], PF_INV_SQRT128), u_s[i]);
            const float act = __fmul_rn(gate / (1.f + expf(-gate)), up);
            g[i] = __fmul_rn(act, d_s[i]);
        }
        had128_warp(g, lane * 4);
        store_q8_warp(g, dst_base + static_cast<size_t>(row) * 32, lane, q, scales);
    }
}
template<int R>
__global__ void grouped_had_out_scatter(const float* __restrict__ raw, float* __restrict__ y,
    const char* __restrict__ bank, const int* __restrict__ descs, GroupedGeom geom) {
    const int tile = blockIdx.z, n = 2048;
    const int* desc = descs + static_cast<size_t>(tile) * (R + 2);
    const int m = __ldg(desc + 1);
    const int row0 = blockIdx.y * 4;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int seg = blockIdx.x * (blockDim.x >> 5) + wid;
    const int base = seg * 128;
    if (row0 >= m || seg >= n / 128) return;
    const float* tmat = raw + static_cast<size_t>(tile) * R * n;
    const auto* svh = reinterpret_cast<const uint16_t*>(grouped_bank(bank, desc, geom) + geom.p[2].svh);
    const int e0 = base + lane * 4;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + e0));
    const float s0 = __half2float(__ushort_as_half(static_cast<uint16_t>(sv.x & 0xffffu)));
    const float s1 = __half2float(__ushort_as_half(static_cast<uint16_t>(sv.x >> 16)));
    const float s2 = __half2float(__ushort_as_half(static_cast<uint16_t>(sv.y & 0xffffu)));
    const float s3 = __half2float(__ushort_as_half(static_cast<uint16_t>(sv.y >> 16)));
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + r;
        if (row >= m) break;
        const float4 tv = __ldg(reinterpret_cast<const float4*>(tmat + static_cast<size_t>(row) * n + e0));
        float v[4] = {tv.x, tv.y, tv.z, tv.w};
        had128_warp(v, lane * 4);
        *reinterpret_cast<float4*>(y + static_cast<size_t>(__ldg(desc + 2 + row)) * n + e0) = make_float4(
            __fmul_rn(__fmul_rn(v[0], PF_INV_SQRT128), s0),
            __fmul_rn(__fmul_rn(v[1], PF_INV_SQRT128), s1),
            __fmul_rn(__fmul_rn(v[2], PF_INV_SQRT128), s2),
            __fmul_rn(__fmul_rn(v[3], PF_INV_SQRT128), s3));
    }
}

template<bool Down>
__global__ void __launch_bounds__(128) grouped_moe_dp4a(const char* bank, const int* descs,
    const char* xh, float* out, GroupedGeom geom) {
#if __CUDA_ARCH__ >= 610
    constexpr int K = Down ? 512 : 2048, N = Down ? 2048 : 512;
    const int tile = blockIdx.z, p = Down ? 2 : blockIdx.y;
    const int* desc = descs + static_cast<size_t>(tile) * 18;
    const auto proj = geom.p[p];
    const auto* trel = reinterpret_cast<const uint32_t*>(grouped_bank(bank, desc, geom) + proj.trel);
    const int* q = reinterpret_cast<const int*>(xh + static_cast<size_t>(tile) * GX
        + static_cast<size_t>(Down ? 0 : p) * 40960);
    const auto* scales = reinterpret_cast<const float2*>(q + GR*K/4);
    out += Down ? static_cast<size_t>(tile) * GR * N
                 : (static_cast<size_t>(tile) * 2 + static_cast<size_t>(p)) * GR * N;
    const int tid = threadIdx.x, col = blockIdx.x * 128 + tid;
    const int rm = (tid >> 5)*4, rn = (tid & 31)*4;
    const int words = exl3::words_of(proj.ka, proj.hk);
    const bool paired = exl3::pairable_ka(proj.ka, proj.hk);
    __shared__ __align__(16) int w[2][8][132], x[2][8][20];
    __shared__ float2 sx[2][GR];
    const int m = desc[1];
    float acc[4][4] = {}, input_sum[4] = {};
    // Iteration -1 primes shared memory before the first dot product.
    for (int b=-1; b<K/32; ++b) {
        const int next = b+1, stage = next & 1;
        if (next < K/32) {
            #pragma unroll
            for (int j=0; j<8; ++j) {
                const int half = j / 4, pair = j & 1, chunk = (j & 3) / 2;
                const auto* ring = trel + ((2*next+half)*(N/16) + col/16)*words;
                unsigned packed = 0;
                #pragma unroll
                for (int g=0; g<2; ++g) {
                    const auto geo = exl3::win_geo(col & 15, 2*pair+g, proj.ka, proj.hk);
                    const unsigned a = __funnelshift_l(ring[geo.m1], ring[geo.m0], geo.d);
                    const unsigned bb = paired ? a : __funnelshift_l(ring[geo.m1b], ring[geo.m0b], geo.d2);
                    const unsigned v0 = chunk == 0 ? a >> 16 : paired ? a >> (16-geo.s2) : bb >> 16;
                    const unsigned v1 = chunk == 0 ? a >> (16-geo.s1) : paired ? a >> (16-geo.s3) : bb >> (16-geo.s1);
                    packed |= exl3::q8_weight(exl3::bytesum_u32(exl3::mul16_low(v0),0u)) << (16*g);
                    packed |= exl3::q8_weight(exl3::bytesum_u32(exl3::mul16_low(v1),0u)) << (16*g+8);
                }
                w[stage][j][tid] = static_cast<int>(packed);
            }
            const int r = tid / 8, j = tid & 7;
            x[stage][j][r] = r < m ? q[(next*GR+r)*8+j] : 0;
            if (!j) sx[stage][r] = r < m ? scales[next*GR+r] : make_float2(0.f,0.f);
        }
        if (b >= 0) {
            const int cur = b & 1;
            int dot[4][4] = {};
            #pragma unroll
            for (int j=0; j<8; ++j) {
                #pragma unroll
                for (int r=0; r<4; ++r)
                    #pragma unroll
                    for (int c=0; c<4; ++c)
                        dot[r][c] = __dp4a(x[cur][j][rm+r],w[cur][j][rn+c],dot[r][c]);
            }
            #pragma unroll
            for (int r=0; r<4; ++r) {
                const float2 scale = sx[cur][rm+r];
                input_sum[r] += scale.y;
                #pragma unroll
                for (int c=0; c<4; ++c) acc[r][c] = fmaf(static_cast<float>(dot[r][c]),scale.x,acc[r][c]);
            }
        }
        __syncthreads();
    }
    float kinv,koff;
    exl3::affine_consts(kinv,koff);
    const float res = fmaf(510.f,kinv,koff);
    #pragma unroll
    for (int r=0; r<4; ++r) {
        if (rm+r >= m) continue;
        #pragma unroll
        for (int c=0; c<4; ++c)
            out[(rm+r)*N+blockIdx.x*128+rn+c] = fmaf(4.f*kinv,acc[r][c],res*input_sum[r]);
    }
#endif
}
#if __CUDA_ARCH__ >= 610
__device__ __forceinline__ uint4 grouped_fetch_windows(
    const uint32_t* ring, const exl3::WinGeo& geo, bool paired) {
    return make_uint4(__ldg(ring+geo.m0), __ldg(ring+geo.m1),
        paired ? 0u : __ldg(ring+geo.m0b), paired ? 0u : __ldg(ring+geo.m1b));
}

__device__ __forceinline__ unsigned grouped_q8_window(unsigned state) {
    return exl3::q8_weight(exl3::bytesum_u32(exl3::mul16_low(state), 0u));
}

__device__ __forceinline__ uint2 grouped_unpack_windows(
    uint4 rw, const exl3::WinGeo& geo, bool paired) {
    const unsigned a = __funnelshift_l(rw.y, rw.x, geo.d);
    const unsigned b = paired ? a : __funnelshift_l(rw.w, rw.z, geo.d2);
    return make_uint2(
        grouped_q8_window(a >> 16) | (grouped_q8_window(a >> (16-geo.s1)) << 8),
        grouped_q8_window(paired ? a >> (16-geo.s2) : b >> 16)
            | (grouped_q8_window(paired ? a >> (16-geo.s3) : b >> (16-geo.s1)) << 8));
}
#endif

template<bool Down>
__global__ void __launch_bounds__(256, 2) grouped_moe_dp4a_wide(
    const char* bank, const int* descs, const char* xh, float* out, GroupedGeom geom) {
#if __CUDA_ARCH__ >= 610
    constexpr int K = Down ? 512 : 2048, N = Down ? 2048 : 512;
    const int tile = blockIdx.z, p = Down ? 2 : blockIdx.y;
    const int* desc = descs + static_cast<size_t>(tile) * 66;
    const auto proj = geom.p[p];
    const auto* trel = reinterpret_cast<const uint32_t*>(grouped_bank(bank, desc, geom) + proj.trel);
    const int* xq = reinterpret_cast<const int*>(xh + static_cast<size_t>(tile) * 327680
        + static_cast<size_t>(Down ? 0 : p) * 163840);
    const auto* xs = reinterpret_cast<const float2*>(xq + 64*K/4);
    out += Down ? static_cast<size_t>(tile) * 64 * N
                 : (static_cast<size_t>(tile) * 2 + static_cast<size_t>(p)) * 64 * N;
    const int m = desc[1], tk = K/16, tn = N/16, ka = proj.ka, hk = proj.hk;
    constexpr int BM = 64;
    __shared__ __align__(16) int wx[2][8][68], xx[2][8][BM + 4];
    __shared__ float2 sx[2][BM];
    const int tid = threadIdx.x, col = tid & 63;
    const int half = (tid >> 6) & 1, pair = tid >> 7;
    const int row0 = 0, col0 = blockIdx.x * 64;
    const int rm = (tid >> 4) * 4, rn = (tid & 15) * 4;
    const int blocks = tk / 2, n = tn * 16;
    const int words = exl3::words_of(ka, hk);
    const bool paired = exl3::pairable_ka(ka, hk);
    const auto geo0 = exl3::win_geo(col & 15, 2 * pair, ka, hk);
    const auto geo1 = exl3::win_geo(col & 15, 2 * pair + 1, ka, hk);
    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    const float residual = fmaf(510.f, kinv, koff);
    float acc[4][4] = {};
    float input_sum[4] = {};
    // Prefetch into registers before the dot, then commit to the other stage.
    for (int b = -1; b < blocks; ++b) {
        const int cur = b & 1, next = b + 1;
        uint4 rw0, rw1;
        int4 xreg;
        float2 scale_reg;
        if (next < blocks) {
            const auto* ring = trel + (static_cast<size_t>(2*next+half)*tn
                + col0/16 + col/16)*words;
            rw0 = grouped_fetch_windows(ring, geo0, paired);
            rw1 = grouped_fetch_windows(ring, geo1, paired);
            if (tid < 128) {
                const int r = tid % BM;
                const size_t at = static_cast<size_t>(next)*BM+r;
                xreg = r < m ? __ldg(reinterpret_cast<const int4*>(xq + at*8 + (tid / BM)*4))
                             : make_int4(0, 0, 0, 0);
                if (tid < BM) scale_reg = r < m ? __ldg(xs+at) : make_float2(0.f, 0.f);
            }
        }
        if (b >= 0) {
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
            const uint2 f = grouped_unpack_windows(rw0, geo0, paired);
            const uint2 g = grouped_unpack_windows(rw1, geo1, paired);
            wx[stage][half*4 + pair][col] = static_cast<int>(f.x | (g.x << 16));
            wx[stage][half*4 + pair + 2][col] = static_cast<int>(f.y | (g.y << 16));
            if (tid < 128) {
                const int r = tid % BM, j = (tid / BM)*4;
                xx[stage][j][r] = xreg.x; xx[stage][j+1][r] = xreg.y;
                xx[stage][j+2][r] = xreg.z; xx[stage][j+3][r] = xreg.w;
                if (tid < BM) sx[stage][r] = scale_reg;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (row0+rm+i >= m) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            out[static_cast<size_t>(row0+rm+i)*n+col0+rn+j] =
                fmaf(4.f * kinv, acc[i][j], residual * input_sum[i]);
    }
#endif
}
}
