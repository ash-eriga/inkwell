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

// One group of four consecutive trellis windows. The primary template covers
// the paired rates (KA 2..5, hk == 0) with compile-time geometry; all four
// windows come out of one funnel shift.
template <int KA>
struct Window {
    static constexpr int NW = 2;
    int m0, m1, d;
    __device__ __forceinline__ static int words(int, int) { return exl3::words_of(KA, 0); }
    __device__ __forceinline__ void init(int c, int p, int, int) { geo<KA>(c, p, m0, m1, d); }
    __device__ __forceinline__ void load(const uint32_t* ring, unsigned (&r)[NW]) const {
        r[0] = __ldg(ring + m0);
        r[1] = __ldg(ring + m1);
    }
    __device__ __forceinline__ void decode(const unsigned (&r)[NW], int, int,
                                           unsigned (&v)[4]) const {
        const unsigned a = __funnelshift_l(r[1], r[0], d);
        v[0] = q8_fast(a >> 16);
        v[1] = q8_fast(a >> (16 - KA));
        v[2] = q8_fast(a >> (16 - 2 * KA));
        v[3] = q8_fast(a >> (16 - 3 * KA));
    }
};

// Runtime-rate fallback (hk == 1 or ka == 6). Groups start at a multiple of
// four, so the windows sit at column-independent offsets 0, ka+hk, 2ka+hk and
// 3ka+2hk below the group top. The group spans at most 36 bits, hence three
// circular ring words always cover it; windows 2,3 use a second funnel shift.
template <>
struct Window<0> {
    static constexpr int NW = 3;
    int m0, m1, m2, d;
    __device__ __forceinline__ static int words(int ka, int hk) { return exl3::words_of(ka, hk); }
    __device__ __forceinline__ void init(int c, int p, int ka, int hk) {
        const int nw = exl3::words_of(ka, hk);
        const int b = exl3::bstart(32 * (c & 7) + 8 * p + 4 * (c >> 3), ka, hk, nw * 32);
        m0 = b >> 5;
        m1 = m0 + 1 == nw ? 0 : m0 + 1;
        m2 = m1 + 1 == nw ? 0 : m1 + 1;
        d = b & 31;
    }
    __device__ __forceinline__ void load(const uint32_t* ring, unsigned (&r)[NW]) const {
        r[0] = __ldg(ring + m0);
        r[1] = __ldg(ring + m1);
        r[2] = __ldg(ring + m2);
    }
    __device__ __forceinline__ void decode(const unsigned (&r)[NW], int ka, int hk,
                                           unsigned (&v)[4]) const {
        const int s1 = ka + hk;
        const int e = d + 2 * ka + hk;
        const bool next = e >= 32;
        const unsigned a = __funnelshift_l(r[1], r[0], d);
        const unsigned b = __funnelshift_l(next ? r[2] : r[1], next ? r[1] : r[0], e & 31);
        v[0] = q8_fast(a >> 16);
        v[1] = q8_fast(a >> (16 - s1));
        v[2] = q8_fast(b >> 16);
        v[3] = q8_fast(b >> (16 - s1));
    }
};

// Fused trellis decode + DP4A GEMM over the row-major q8 plane (`xq` is
// [m][tk/2][8] words, `xs` is [m][tk/2] {scale, scale * sum}).
//
// Four warps of 4x8 lanes; a warp owns BM/4 rows by all 64 columns and a lane
// owns RM x 8 outputs (8x8 at BM=128, 4x8 at BM=64). Every LDS.128 of a warp
// covers each bank with one address: X rows are contiguous, and the W panel
// keeps column quads {8t..8t+3} at 4t and {8t+4..8t+7} at 48+4t. The offset of
// 48 (not 32) also makes the 32-column staging stores conflict-free.
//
// `trel` ring rate: KA != 0 fixes (KA, hk = 0); KA == 0 reads (ka, hk).
// `out` must be 16-byte aligned with n = 16 * tn a multiple of 64.
template <int BM, int KA>
__device__ __forceinline__ void gemm_tile_q8_body(
    const uint32_t* __restrict__ trel, const int* __restrict__ xq,
    const float2* __restrict__ xs, float* __restrict__ out,
    int m, int tk, int tn, int ka, int hk) {
#if __CUDA_ARCH__ >= 610
    static_assert(BM == 64 || BM == 128, "one or two X words per thread");
    constexpr int RM = BM / 16, RN = 8, NX = BM / 64, HI = 48;
    // Integer dot products accumulate on top of the bits of 1.5 * 2^23. A
    // 32-element block stays within 32 * 127 * 127 < 2^22, so reinterpreting
    // and subtracting the bias converts to float exactly.
    constexpr int MAGIC_I = 0x4B400000;
    constexpr float MAGIC_F = 12582912.f;
    using Win = Window<KA>;
    __shared__ __align__(16) int sw[2][8][HI + 32];
    __shared__ __align__(16) int sx[2][8][BM];
    __shared__ __align__(16) float sscale[2][BM];
    __shared__ __align__(16) float ssum[2][BM];

    const int tid = threadIdx.x;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * 64;
    const int blocks = tk / 2, n = tn * 16;

    // Weight staging: one column and window pair, both 16-row tiles of a block.
    const int col = tid & 63, pair = tid >> 6;
    const int wslot = (col >> 3) * 4 + (col & 3) + ((col & 4) ? HI : 0);
    const int words = Win::words(ka, hk);
    const int tile_row = tn * words;
    const uint32_t* ring = trel + (col0 + col) / 16 * words;
    Win win[2];
    win[0].init(col & 15, 2 * pair, ka, hk);
    win[1].init(col & 15, 2 * pair + 1, ka, hk);
    unsigned rw[2][2][Win::NW];

    // Activation staging: NX int4s of one row per thread.
    const int srow = tid & (BM - 1);
    const int xhalf = BM == 128 ? 0 : tid >> 6;
    const bool row_live = row0 + srow < m;
    const size_t xat = static_cast<size_t>(row0 + srow) * blocks;
    const int4* xp = reinterpret_cast<const int4*>(xq + xat * 8) + xhalf;
    const float2* sp = xs + xat;
    int4 xreg[NX];
#pragma unroll
    for (int i = 0; i < NX; ++i) xreg[i] = make_int4(0, 0, 0, 0);
    float2 sreg = make_float2(0.f, 0.f);

    auto prefetch = [&]() {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            win[0].load(ring + h * tile_row, rw[h][0]);
            win[1].load(ring + h * tile_row, rw[h][1]);
        }
        ring += 2 * tile_row;
        if (row_live) {
#pragma unroll
            for (int i = 0; i < NX; ++i) xreg[i] = __ldg(xp + i);
            if (tid < BM) sreg = __ldg(sp);
        }
        xp += 2;
        ++sp;
    };
    auto commit = [&](int slot) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            unsigned f[4], g[4];
            win[0].decode(rw[h][0], ka, hk, f);
            win[1].decode(rw[h][1], ka, hk, g);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                sw[slot][h * 4 + pair + 2 * j][wslot] = static_cast<int>(
                    f[2 * j] | (f[2 * j + 1] << 8) | (g[2 * j] << 16) | (g[2 * j + 1] << 24));
        }
#pragma unroll
        for (int i = 0; i < NX; ++i) {
            const int q = (xhalf + i) * 4;
            sx[slot][q][srow] = xreg[i].x;
            sx[slot][q + 1][srow] = xreg[i].y;
            sx[slot][q + 2][srow] = xreg[i].z;
            sx[slot][q + 3][srow] = xreg[i].w;
        }
        if (tid < BM) {
            sscale[slot][srow] = sreg.x;
            ssum[slot][srow] = sreg.y;
        }
    };

    const int wrow = (tid >> 5) * (BM / 4);
    const int rm = wrow + ((tid >> 3) & 3) * RM;
    const int rn = tid & 7;
    // Uniform per warp: a warp entirely past the M tail only helps staging.
    const bool warp_live = row0 + wrow < m;
    float acc[RM][RN];
    float input_sum[RM];
#pragma unroll
    for (int i = 0; i < RM; ++i) {
        input_sum[i] = 0.f;
#pragma unroll
        for (int j = 0; j < RN; ++j) acc[i][j] = 0.f;
    }

    prefetch();
    commit(0);
    __syncthreads();
    for (int b = 0; b < blocks; ++b) {
        const int cur = b & 1;
        const bool more = b + 1 < blocks;
        if (more) prefetch();
        if (warp_live) {
            int dot[RM][RN];
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j) dot[i][j] = MAGIC_I;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                int x[RM];
#pragma unroll
                for (int i = 0; i < RM; i += 4) {
                    const int4 v = *reinterpret_cast<const int4*>(&sx[cur][q][rm + i]);
                    x[i] = v.x; x[i + 1] = v.y; x[i + 2] = v.z; x[i + 3] = v.w;
                }
                const int4 wa = *reinterpret_cast<const int4*>(&sw[cur][q][rn * 4]);
                const int4 wb = *reinterpret_cast<const int4*>(&sw[cur][q][HI + rn * 4]);
                const int w[RN] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                for (int i = 0; i < RM; ++i)
#pragma unroll
                    for (int j = 0; j < RN; ++j) dot[i][j] = __dp4a(x[i], w[j], dot[i][j]);
            }
#pragma unroll
            for (int i = 0; i < RM; i += 4) {
                const float4 sv = *reinterpret_cast<const float4*>(&sscale[cur][rm + i]);
                const float4 uv = *reinterpret_cast<const float4*>(&ssum[cur][rm + i]);
                const float scale[4] = {sv.x, sv.y, sv.z, sv.w};
                const float sum[4] = {uv.x, uv.y, uv.z, uv.w};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    input_sum[i + r] += sum[r];
#pragma unroll
                    for (int j = 0; j < RN; ++j)
                        acc[i + r][j] = fmaf(__fsub_rn(__int_as_float(dot[i + r][j]), MAGIC_F),
                                             scale[r], acc[i + r][j]);
                }
            }
        }
        if (more) commit(cur ^ 1);
        __syncthreads();
    }

    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    const float residual = fmaf(510.f, kinv, koff);
    const float s4 = 4.f * kinv;
#pragma unroll
    for (int i = 0; i < RM; ++i) {
        const int gr = row0 + rm + i;
        if (gr < m) {
            const float bias = residual * input_sum[i];
            float4* o = reinterpret_cast<float4*>(
                out + static_cast<size_t>(gr) * n + col0 + rn * RN);
            o[0] = make_float4(fmaf(s4, acc[i][0], bias), fmaf(s4, acc[i][1], bias),
                               fmaf(s4, acc[i][2], bias), fmaf(s4, acc[i][3], bias));
            o[1] = make_float4(fmaf(s4, acc[i][4], bias), fmaf(s4, acc[i][5], bias),
                               fmaf(s4, acc[i][6], bias), fmaf(s4, acc[i][7], bias));
        }
    }
#endif
}

template <int BM, int KA>
__global__ void __launch_bounds__(128, BM == 128 ? 2 : 3) gemm_tile_q8(
    const uint32_t* __restrict__ trel, const int* __restrict__ xq,
    const float2* __restrict__ xs, float* __restrict__ out,
    int m, int tk, int tn, int ka, int hk) {
    gemm_tile_q8_body<BM, KA>(trel, xq, xs, out, m, tk, tn, ka, hk);
}

// One row tile (m <= BM rows) of one weight matrix in a grouped launch.
struct TileDesc {
    const uint32_t* trel;
    const int* xq;
    const float2* xs;
    float* out;
    int m, ka, hk, pad;
};
static_assert(sizeof(TileDesc) == 48, "TileDesc is built byte for byte by the host");

// Same GEMM over many (matrix, row tile) pairs of one shape: blockIdx.z picks
// the descriptor, so short batches of different experts fill the device
// together instead of draining it between launches. The grid must have y = 1.
template <int BM, int KA>
__global__ void __launch_bounds__(128, BM == 128 ? 2 : 3) gemm_tile_q8_grouped(
    const TileDesc* __restrict__ descs, int tk, int tn) {
    const TileDesc d = descs[blockIdx.z];
    gemm_tile_q8_body<BM, KA>(d.trel, d.xq, d.xs, d.out, d.m, tk, tn, d.ka, d.hk);
}

template <int KA>
static void launch_gemm_tile(const uint32_t* trel, const int* xq, const float2* xs, float* t,
                             int m, int tk, int tn, int ka, int hk, cudaStream_t st) {
    const unsigned gx = static_cast<unsigned>(tn / 4);
    // A remainder of at most 64 rows runs as one BM=64 tile: a BM=128 tile
    // would stage the whole weight panel with most of its warps idle.
    const int rem = m % 128;
    const int wide = rem > 64 ? m : m - rem;
    if (wide > 0) {
        gemm_tile_q8<128, KA><<<dim3(gx, static_cast<unsigned>((wide + 127) / 128)), 128, 0, st>>>(
            trel, xq, xs, t, wide, tk, tn, ka, hk);
    }
    if (wide < m) {
        const size_t blocks = static_cast<size_t>(wide) * (tk / 2);
        gemm_tile_q8<64, KA><<<dim3(gx, 1), 128, 0, st>>>(
            trel, xq + blocks * 8, xs + blocks, t + static_cast<size_t>(wide) * tn * 16,
            m - wide, tk, tn, ka, hk);
    }
}

}  // namespace exl3_pf
