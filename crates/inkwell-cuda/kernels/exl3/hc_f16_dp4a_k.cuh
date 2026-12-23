#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace q4_hc_dp4a {

template <int BM, int NTHR>
__device__ __forceinline__ void gemm_q8_dp4a_f16_body(
    const uint4* __restrict__ w, const uint4* __restrict__ x,
    const float* __restrict__ dx, const float* __restrict__ dw,
    float* __restrict__ out, int n, int k, int m) {
#if __CUDA_ARCH__ >= 610
    if constexpr (BM == 64 || __CUDA_ARCH__ != 610) {
        constexpr int BN = 64, RM = 4, RN = 8;
        constexpr int SW = BN + 4, SX = BM + 4;
        __shared__ __align__(16) uint32_t sw[2][8][SW];
        __shared__ __align__(16) uint32_t sx[2][8][SX];
        __shared__ float sdx[2][BM], sdw[2][BN];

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
                    pw[i] = __ldg(&w[(static_cast<size_t>(b) * n + src) * 2 + (t & 1)]);
                }
            }
            // One uint4 per thread: thread tid stages half (tid&1) of row (tid>>1).
#pragma unroll
            for (int i = 0; i < PX; ++i) {
                const int t = tid + i * NTHR;
                const int gr = r0 + (t >> 1);
                const int src = gr < m ? gr : r0;
                px[i] = __ldg(&x[
                    (static_cast<size_t>(b) * m + src) * 2 + (t & 1)]);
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
            if (tid < BN) {
                const int gc = c0 + tid;
                sdw[slot][tid] = gc < n ? __ldg(dw + (size_t)b * n + gc) : 0.f;
            }
            if (tid < BM) {
                const int gr = r0 + tid;
                sdx[slot][tid] = gr < m ? __ldg(dx + (size_t)b * m + gr) : 0.f;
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
            float sdwv[RN];
#pragma unroll
            for (int j = 0; j < RN; ++j) sdwv[j] = sdw[cur][tx * RN + j];
#pragma unroll
            for (int i = 0; i < RM; ++i) {
                const float dxv = sdx[cur][ty * RM + i];
#pragma unroll
                for (int j = 0; j < RN; ++j) {
                    acc[i][j] = fmaf(static_cast<float>(iacc[i][j]), dxv * sdwv[j], acc[i][j]);
                    iacc[i][j] = 0;
                }
            }
            if (more) store(b + 1);
            __syncthreads();
        }

        const bool fast_store = (c0 + BN <= n) && ((n & 3) == 0)
            && (((uintptr_t)out & 15u) == 0);
        if (fast_store) {
#pragma unroll
            for (int i = 0; i < RM; ++i) {
                const int gr = r0 + ty * RM + i;
                if (gr >= m) continue;
                float* o = out + static_cast<size_t>(gr) * n + c0 + tx * RN;
                *reinterpret_cast<float4*>(o) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                *reinterpret_cast<float4*>(o + 4) = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
            }
        } else {
#pragma unroll
            for (int i = 0; i < RM; ++i) {
                const int gr = r0 + ty * RM + i;
                if (gr >= m) continue;
#pragma unroll
                for (int j = 0; j < RN; ++j) {
                    const int gc = c0 + tx * RN + j;
                    if (gc < n) out[(size_t)gr * n + gc] = acc[i][j];
                }
            }
        }
    } else {
        constexpr int BN = 64, RM = 4, RN = 8;
        constexpr int SW = BN + 4, SX = BM + 4;
        __shared__ __align__(16) uint32_t sw[2][8][SW];
        __shared__ __align__(16) uint32_t sx[2][8][SX];
        __shared__ float sdx[2][BM], sdw[2][BN];

        const int tid = threadIdx.x;
        const int ty = tid >> 3;
        const int tx = tid & 7;
        const int c0 = blockIdx.x * BN;
        const int r0 = blockIdx.y * BM;
        const int nblk = k >> 5;
        const int m_local = m - r0;
        const int warp = tid >> 5;
        const bool warp_active = (warp * (4 * RM)) < m_local;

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

        const int w_col = tid >> 1;
        const int w_half = tid & 1;
        const bool w_load = tid < BN * 2;
        const int w_gc = c0 + w_col;
        const int w_src = w_gc < n ? w_gc : c0;
        size_t windex = static_cast<size_t>(w_src) * 2 + w_half;
        const ptrdiff_t wstride = static_cast<ptrdiff_t>(n) * 2;
        const int w_wcol = (w_col & 7) + (w_col >> 3) * 4 + ((w_col & 4) ? 28 : 0);

        const int x_row = tid >> 1;
        const bool x_load = warp_active;
        const int x_gr = r0 + x_row;
        const int x_src = x_gr < m ? x_gr : r0;
        size_t xindex = static_cast<size_t>(x_src) * 2 + (tid & 1);
        const ptrdiff_t xstride = static_cast<ptrdiff_t>(m) * 2;

        const bool dw_load = tid < BN;
        const int dw_gc = c0 + tid;
        const bool dw_valid = dw_gc < n;
        size_t dwindex = dw_valid ? dw_gc : c0;
        const ptrdiff_t dwstride = n;

        const bool dx_load = tid < BM;
        const int dx_gr = r0 + tid;
        const bool dx_valid = dx_gr < m;
        size_t dxindex = dx_valid ? dx_gr : 0;
        const ptrdiff_t dxstride = m;

        uint4 pw = make_uint4(0, 0, 0, 0), px = make_uint4(0, 0, 0, 0);
        float dwv = 0.0f, dxv = 0.0f;
        auto load_panel = [&]() {
            if (w_load) pw = __ldg(&w[windex]);
            if (x_load) px = __ldg(&x[xindex]);
            if (dw_load) dwv = dw_valid ? __ldg(dw+dwindex) : 0.0f;
            if (dx_load) dxv = dx_valid ? __ldg(dx+dxindex) : 0.0f;
            windex += wstride;
            xindex += xstride;
            dwindex += dwstride;
            dxindex += dxstride;
        };
        auto store_panel = [&](int slot) {
            if (w_load) {
                const uint32_t v[4] = {pw.x, pw.y, pw.z, pw.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) sw[slot][w_half*4+q][w_wcol] = v[q];
            }
            if (x_load) {
                const uint32_t v[4] = {px.x, px.y, px.z, px.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) sx[slot][(tid & 1)*4+q][x_row] = v[q];
            }
            if (dw_load) sdw[slot][tid] = dwv;
            if (dx_load) sdx[slot][tid] = dxv;
        };

        load_panel();
        store_panel(0);
        __syncthreads();

        for (int b = 0; b < nblk; ++b) {
            const int cur = b & 1;
            const bool more = b + 1 < nblk;
            if (more) load_panel();
            if (warp_active) {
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
                float sdwv[RN];
#pragma unroll
                for (int j = 0; j < RN; ++j) sdwv[j] = sdw[cur][tx * RN + j];
#pragma unroll
                for (int i = 0; i < RM; ++i) {
                    const float dxv = sdx[cur][ty * RM + i];
#pragma unroll
                    for (int j = 0; j < RN; ++j) {
                        acc[i][j] = fmaf(static_cast<float>(iacc[i][j]), dxv * sdwv[j], acc[i][j]);
                        iacc[i][j] = 0;
                    }
                }
            }
            if (more) store_panel(cur ^ 1);
            __syncthreads();
        }

        if (warp_active) {
            const bool fast_store = (c0 + BN <= n) && ((n & 3) == 0)
                && (((uintptr_t)out & 15u) == 0);
            if (fast_store) {
#pragma unroll
                for (int i = 0; i < RM; ++i) {
                    const int gr = r0 + ty * RM + i;
                    if (gr >= m) continue;
                    float* o = out + static_cast<size_t>(gr) * n + c0 + tx * RN;
                    *reinterpret_cast<float4*>(o) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                    *reinterpret_cast<float4*>(o + 4) = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < RM; ++i) {
                    const int gr = r0 + ty * RM + i;
                    if (gr >= m) continue;
#pragma unroll
                    for (int j = 0; j < RN; ++j) {
                        const int gc = c0 + tx * RN + j;
                        if (gc < n) out[static_cast<size_t>(gr) * n + gc] = acc[i][j];
                    }
                }
            }
        }
    }
#endif
}

}  // namespace q4_hc_dp4a
