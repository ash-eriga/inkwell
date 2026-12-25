// Shared EXL3 mul1 trellis decode + GEMV pipeline pieces (DESIGN §5, group 1).
//
// Ported from Inkwell HEAD `exl3_gemv_pascal.cuh` (namespace exl3v2), the
// device-proven stock ExLlamaV3 v1.7.1 `mul1` stream kernels. One lane owns
// four consecutive ring windows (rows 2m, 2m+1, 2m+8, 2m+9 of one column);
// they are consecutive bit ranges of one ring word pair, so 2 LDS + 1 funnel
// shift + 4 masks decode 4 weights. The M>=2 batched kernels reuse the exact
// same per-row fp32 arithmetic, so batched rows are bitwise equal to serial
// M=1 rows (gate: <= 1e-5, measured 0).
//
// K=6 support (Qwen4 `lm_head`, `head_bits: 6`): four consecutive windows no
// longer fit one 32-bit extraction (16 + 3*ka > 32), so those rates decode
// through two funnel shifts, one per adjacent window PAIR. Word indices stay
// circular (mod ring words), which keeps wrapped windows correct.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace exl3 {

// Quantize a centered integer bytesum to the nearest even multiple of four.
__device__ __forceinline__ unsigned q8_weight(int raw) {
    const int v = raw - 510;
    const int base = v >> 2;
    const int rem = v & 3;
    const int q = base + (rem > 2 || (rem == 2 && (base & 1)));
    return static_cast<unsigned>(max(-127, min(127, q))) & 255u;
}

// Ring words per 16x16 trellis tile.
__host__ __device__ constexpr int words_of(int ka, int halfk) {
    return (halfk ? 256 * ka + 128 : 256 * ka) / 32;
}

// True when four consecutive windows fit one 32-bit funnel-shift extraction
// (ka <= 5). ka = 6 (K = 6 bpw) takes the two-extraction pair path.
__host__ __device__ constexpr bool pairable_ka(int ka, int halfk) {
    return 3 * ka + (halfk ? 1 : 0) + 16 <= 32 && words_of(ka, halfk) % 4 == 0;
}

// Sum of the four bytes of p (dp4a with a 0x01 splat; exact, no fp math).
__device__ __forceinline__ uint32_t bytesum_u32(uint32_t p, uint32_t add) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    uint32_t r;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(p), "r"(0x01010101u), "r"(add));
    return r;
#else
    const uint32_t s = (p & 0x00FF00FFu) + ((p >> 8) & 0x00FF00FFu);
    return ((s + (s >> 16)) & 0xFFFFu) + add;
#endif
}

// Low 16 bits * 0x83DCD12D mod 2^32. On Turing+ (sm_75+), integer multiply
// is a single full-rate IMAD; on Pascal (sm_61), two mul.wide.u16 products
// plus a wrapped left shift and add fold to 2 XMAD + 1 LEA instead of the
// 3-XMAD 32x32 constant multiply. Bit-exact for every 16-bit input; the upper
// 16 bits of `u` are ignored.
__device__ __forceinline__ uint32_t mul16_low(uint32_t u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    return (u & 0xffffu) * 0x83DCD12Du;
#else
    uint32_t p;
    asm("{\n\t.reg .u16 w, hi;\n\t.reg .u32 t, h;\n\t"
        "mov.b32 {w, hi}, %1;\n\t"
        "mul.wide.u16 t, w, 0xd12d;\n\t"
        "mul.wide.u16 h, w, 0x83dc;\n\t"
        "shf.l.wrap.b32 h, 0, h, 16;\n\t"
        "add.u32 %0, h, t;\n\t}"
        : "=r"(p) : "r"(u));
    return p;
#endif
}

// bytesum((w16 & 0xffff) * MUL) as float; the affine decode (KINV * bs + KOFF)
// is applied around the dot product so sum(x) hoists out of the inner loop.
// On sm_61+, fold the IEEE-754 2^23 bias into dp4a's free addend and subtract
// 8388608.0f: exact (0 ULP, since bytesum in [0, 1020] has no carry into the
// exponent), replacing 1/4-rate I2F with full-rate FADD.
__device__ __forceinline__ float bs_f32_from_mul(uint32_t p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    const uint32_t r = bytesum_u32(p, 0x4b000000u);
    return __fsub_rn(__uint_as_float(r), 8388608.0f);
#else
    return static_cast<float>(bytesum_u32(p, 0u));
#endif
}

__device__ __forceinline__ float bs_f32(uint32_t w16) {
    return bs_f32_from_mul(mul16_low(w16));
}

__device__ __forceinline__ void affine_consts(float& kinv, float& koff) {
    kinv = __half2float(__ushort_as_half(0x1eee));
    koff = 1024.f * kinv + __half2float(__ushort_as_half(0xc931));
}

// Inclusive-prefix end of window i's bit range inside the (circular) ring.
__device__ __forceinline__ int bstart(int i, int ka, int halfk, int r_bits) {
    const int s_i = (i + 1) * ka + (halfk ? (i + 1) >> 1 : 0);
    return s_i - 16 + (s_i < 16 ? r_bits : 0);
}

// Geometry of the four windows a lane decodes. When `pairable`, windows
// 0..3 all live in the 32 bits starting at window 0 (offsets s1,s2,s3 below
// its top); otherwise (ka = 6) windows 0,1 come from one extraction and
// windows 2,3 from a second one starting at `b2`.
struct WinGeo {
    int m0, m1, d;      // first extraction: word pair + shift
    int m0b, m1b, d2;   // second extraction (pair path only)
    int s1, s2, s3;     // window offsets below the extraction top
};

__device__ __forceinline__ WinGeo win_geo(int c, int m, int ka, int halfk) {
    const int r_bits = halfk ? 256 * ka + 128 : 256 * ka;
    const int nw = r_bits >> 5;
    const int i0 = 32 * (c & 7) + 8 * m + 4 * (c >> 3);
    WinGeo g;
    const int b = bstart(i0, ka, halfk, r_bits);
    g.m0 = b >> 5;
    g.m1 = (g.m0 + 1 == nw) ? 0 : g.m0 + 1;
    g.d = b & 31;
    // A window wrapping the ring end gets its own +r_bits, hence the modulo.
    g.s1 = (bstart(i0 + 1, ka, halfk, r_bits) - b + r_bits) % r_bits;
    g.s2 = (bstart(i0 + 2, ka, halfk, r_bits) - b + r_bits) % r_bits;
    g.s3 = (bstart(i0 + 3, ka, halfk, r_bits) - b + r_bits) % r_bits;
    if (!pairable_ka(ka, halfk)) {
        // Pair path: the second extraction covers windows 2 and 3; word
        // indices wrap modulo nw so a pair crossing the ring end still reads
        // the right circular bits.
        const int b2 = bstart(i0 + 2, ka, halfk, r_bits);
        g.m0b = b2 >> 5;
        g.m1b = (g.m0b + 1 == nw) ? 0 : g.m0b + 1;
        g.d2 = b2 & 31;
    }
    return g;
}

// Decode the lane's four weights to their bytesum floats. With -ffp-contract
// only, the products are the same fp32 values the v1 kernels produced.
__device__ __forceinline__ void decode4(const uint32_t* __restrict__ ring,
                                        const WinGeo& geo, bool paired,
                                        float (&f)[4]) {
    const uint32_t x = __funnelshift_l(ring[geo.m1], ring[geo.m0], geo.d);
    if (paired) {
        f[0] = bs_f32(x >> 16);
        f[1] = bs_f32((x >> (16 - geo.s1)) & 0xffffu);
        f[2] = bs_f32((x >> (16 - geo.s2)) & 0xffffu);
        f[3] = bs_f32((x >> (16 - geo.s3)) & 0xffffu);
    } else {
        // K=6 pair path: windows 0,1 from the first extraction, 2,3 from the
        // second (offset s1 of the second pair spans one ka-wide window).
        const uint32_t x2 = __funnelshift_l(ring[geo.m1b], ring[geo.m0b], geo.d2);
        f[0] = bs_f32(x >> 16);
        f[1] = bs_f32((x >> (16 - geo.s1)) & 0xffffu);
        f[2] = bs_f32(x2 >> 16);
        f[3] = bs_f32((x2 >> (16 - geo.s1)) & 0xffffu);
    }
}

// ---- shared GEMV pipeline ----------------------------------------------------
// Each thread owns NS uint4 slots of a batch: uint4 index u = tid + 256*j of
// the batch's 4 tile-groups x TB rows x (w/4) uint4s. Slot geometry depends on
// the runtime w, so it is resolved once (integer division) at kernel start.
template <int TB, int WM>
struct Slots {
    static constexpr int NS = (4 * TB * (WM / 4) + 255) / 256;
    int g[NS], r[NS], q[NS];
    __device__ void init(int tid, int w) {
        const int w4 = w >> 2, per_tile = TB * w4, total = 4 * per_tile;
#pragma unroll
        for (int j = 0; j < NS; ++j) {
            const int u = tid + 256 * j;
            g[j] = -1;
            r[j] = 0;
            q[j] = 0;
            if (u < total) {
                g[j] = u / per_tile;
                const int v = u - g[j] * per_tile;
                r[j] = v / w4;
                q[j] = v - r[j] * w4;
            }
        }
    }
};

// 2-stage smem ring of tile words.
template <int TB, int WM>
struct Ring {
    uint32_t rg[2][4][TB][WM];
    template <int NS>
    __device__ void store(int st, const Slots<TB, WM>& sl, const uint4 (&src)[NS]) {
#pragma unroll
        for (int j = 0; j < NS; ++j)
            if (sl.g[j] >= 0) *reinterpret_cast<uint4*>(&rg[st][sl.g[j]][sl.r[j]][sl.q[j] * 4]) = src[j];
    }
    __device__ const uint32_t* row(int st, int g, int r) const { return &rg[st][g][r][0]; }
};

// Cooperative sum: out[tt] = sum over `n4` float4s at x[tt*xstride/4 + base4..]
// (red = 8*NTOK floats of scratch; two __syncthreads).
template <int NTOK>
__device__ __forceinline__ void block_sum_rows(const float* __restrict__ x, long long xstride,
                                               int base4, int n4, float* red_s, float (&out)[NTOK]) {
    const int tid = threadIdx.x;
    float r[NTOK];
#pragma unroll
    for (int tt = 0; tt < NTOK; ++tt) r[tt] = 0.f;
    for (int i = tid; i < n4; i += 256) {
#pragma unroll
        for (int tt = 0; tt < NTOK; ++tt) {
            const float4 v = *reinterpret_cast<const float4*>(x + static_cast<size_t>(tt) * xstride + base4 + i * 4);
            r[tt] += (v.x + v.y) + (v.z + v.w);
        }
    }
#pragma unroll
    for (int tt = 0; tt < NTOK; ++tt) {
#pragma unroll
        for (int o = 16; o; o >>= 1) r[tt] += __shfl_xor_sync(0xffffffffu, r[tt], o);
        if ((tid & 31) == 0) red_s[(tid >> 5) * NTOK + tt] = r[tt];
    }
    __syncthreads();
#pragma unroll
    for (int tt = 0; tt < NTOK; ++tt) {
        float a = 0.f;
#pragma unroll
        for (int wp = 0; wp < 8; ++wp) a += red_s[wp * NTOK + tt];
        out[tt] = a;
    }
    __syncthreads();
}

// One tile row for NC rows of x: 4 weights from one funnel shift; the lane's
// four x values come from the batch's permuted smem stage as ONE float4 (rows
// 2m, 2m+1, 2m+8, 2m+9 packed at slot 4m). The decode is shared across all NC
// rows: batching amortizes it 5 -> 1.25 ops/weight.
template <int NC>
__device__ __forceinline__ void tile_row(const uint32_t* __restrict__ ring, const WinGeo& geo,
                                         bool paired, const float* xsb, int xstride, int r16,
                                         int m, float (&s)[NC]) {
    float f[4];
    decode4(ring, geo, paired, f);
#pragma unroll
    for (int tt = 0; tt < NC; ++tt) {
        const float4 v = *reinterpret_cast<const float4*>(xsb + tt * xstride + r16 * 16 + 4 * m);
        s[tt] += (v.x * f[0] + v.y * f[1]) + (v.z * f[2] + v.w * f[3]);
    }
}

// A full batch of TB tile rows (r16 = row within the staged batch).
template <int NC, int TB, int WM>
__device__ __forceinline__ void batch_full(const Ring<TB, WM>& ring, int st, int g, const WinGeo& geo,
                                           bool paired, const float* xsb, int xstride, int m,
                                           float (&s)[NC]) {
#pragma unroll
    for (int r = 0; r < TB; ++r) tile_row<NC>(ring.row(st, g, r), geo, paired, xsb, xstride, r, m, s);
}

// Last batch with `nrows` valid rows.
template <int NC, int TB, int WM>
__device__ __forceinline__ void batch_tail(const Ring<TB, WM>& ring, int st, int g, const WinGeo& geo,
                                           bool paired, const float* xsb, int xstride, int m,
                                           float (&s)[NC], int nrows) {
    for (int r = 0; r < nrows; ++r) tile_row<NC>(ring.row(st, g, r), geo, paired, xsb, xstride, r, m, s);
}

// 4-way lane reduce (lanes with equal c differ in m = lane & 3) + affine
// epilogue: out = KINV * sum(xh * bytesum) + KOFF * sum(xh).
template <int NC>
__device__ __forceinline__ void finish(float (&s)[NC], const float (&sx)[NC],
                                       const float& kinv, const float& koff) {
#pragma unroll
    for (int tt = 0; tt < NC; ++tt) {
        s[tt] += __shfl_xor_sync(0xffffffffu, s[tt], 1);
        s[tt] += __shfl_xor_sync(0xffffffffu, s[tt], 2);
        s[tt] = fmaf(kinv, s[tt], koff * sx[tt]);
    }
}

// ---- batched mul1 GEMV (M = 1..4) --------------------------------------------
// t[z][tt][n] (n = tn*16) = affine( sum_k xh[tt][k] * bytesum(w[k][n]) ); xh
// holds NM rows of tk*16 floats. The K range splits over gridDim.y (z); the
// caller's had_out sums the z slices in ascending order. Grid
// (ceil(tn/4), nky), block 256 = 4 tiles x 64 lanes. Weights: tk x tn tiles of
// `w = words_of(ka, halfk)` u32 (w <= 48, w % 4 == 0 for every shipped rate).
template <int NC, bool PAIRED>
__global__ void __launch_bounds__(256) gemv_batch(const uint32_t* __restrict__ trel,
                                                  const float* __restrict__ xh,
                                                  float* __restrict__ t,
                                                  int tk, int tn, int ka, int halfk) {
    constexpr int TB = 8, WM = 48, DEPTH = 2;
    constexpr int XSTRIDE = TB * 16;
    using SL = Slots<TB, WM>;
    __shared__ Ring<TB, WM> ring;
    // Double-buffered permuted x stage for the current weight batch:
    // xs[buf][tt][row*16 + 4m + j] = xh[tt][row*16 + 2m + j + (j >= 2 ? 6 : 0)]
    // so lane m reads its four rows as one float4.
    __shared__ float xs[2][NC][XSTRIDE];
    __shared__ float red[8 * NC];
    const int tid = threadIdx.x;
    const int g = tid >> 6, c = (tid & 63) >> 2, m = tid & 3;
    const int tile = blockIdx.x * 4 + g;
    const bool live = tile < tn;
    const int w = words_of(ka, halfk);
    const int tkc = (tk + gridDim.y - 1) / gridDim.y;
    const int tk_lo = blockIdx.y * tkc, tk_hi = min(tk_lo + tkc, tk);
    const WinGeo geo = win_geo(c, m, ka, halfk);
    float kinv, koff;
    affine_consts(kinv, koff);
    SL sl;
    sl.init(tid, w);

    float sx[NC];
    block_sum_rows<NC>(xh, static_cast<long long>(tk) * 16, tk_lo * 16, (tk_hi - tk_lo) * 4, red, sx);

    // Cooperative permuted x stage for batch `bi` into buffer `buf`.
    const auto stage_x = [&](int bi, int buf) {
        for (int idx = tid; idx < NC * XSTRIDE; idx += 256) {
            const int tt = idx / XSTRIDE;
            const int rem = idx % XSTRIDE;
            const int r16 = rem >> 4;
            const int r = rem & 15;
            const int slot = 4 * ((r & 7) >> 1) + (r & 1) + ((r & 8) ? 2 : 0);
            const int g_row = tk_lo + bi * TB + r16;
            xs[buf][tt][r16 * 16 + slot] =
                (g_row < tk_hi) ? xh[static_cast<size_t>(tt) * tk * 16 + g_row * 16 + r] : 0.f;
        }
    };

    float s[NC];
#pragma unroll
    for (int tt = 0; tt < NC; ++tt) s[tt] = 0.f;
    const int nb = (tk_hi - tk_lo + TB - 1) / TB;
    uint4 pf[DEPTH][SL::NS];
    const auto load = [&](int bi, uint4 (&dst)[SL::NS]) {
#pragma unroll
        for (int j = 0; j < SL::NS; ++j) {
            dst[j] = make_uint4(0u, 0u, 0u, 0u);
            if (sl.g[j] >= 0) {
                const int row = tk_lo + bi * TB + sl.r[j];
                // Liveness follows the SLOT's tile group, not the thread's:
                // with WM = 48 a thread's two slots can sit in different
                // groups, and guarding by the thread's own tile zeroed live
                // rows whenever tn % 4 != 0.
                const int gtile = blockIdx.x * 4 + sl.g[j];
                if (gtile < tn && row < tk_hi)
                    dst[j] = *reinterpret_cast<const uint4*>(
                        trel + (static_cast<size_t>(row) * tn + gtile) * static_cast<size_t>(w) + sl.q[j] * 4);
            }
        }
    };
    // Batch b lives in pf[b % DEPTH] and xs[b & 1]: at iteration bi slot jj is
    // free (batch bi is already staged), so batch bi + DEPTH loads there and
    // lands DEPTH-1 compute iterations before its store — all with
    // compile-time slot indices.
    if (nb > 0) stage_x(0, 0);
#pragma unroll
    for (int jj = 0; jj < DEPTH; ++jj)
        if (jj < nb) load(jj, pf[jj]);
    ring.store<SL::NS>(0, sl, pf[0]);
    __syncthreads();
    for (int b0 = 0; b0 < nb; b0 += DEPTH) {
#pragma unroll
        for (int jj = 0; jj < DEPTH; ++jj) {
            const int bi = b0 + jj;
            if (bi >= nb) break;
            if (bi + DEPTH < nb) load(bi + DEPTH, pf[jj]);
            if (live) {
                const int nrows = tk_hi - tk_lo - bi * TB;
                if (nrows >= TB) batch_full<NC, TB, WM>(ring, bi & 1, g, geo, PAIRED, &xs[bi & 1][0][0], XSTRIDE, m, s);
                else batch_tail<NC, TB, WM>(ring, bi & 1, g, geo, PAIRED, &xs[bi & 1][0][0], XSTRIDE, m, s, nrows);
            }
            if (bi + 1 < nb) {
                stage_x(bi + 1, (bi + 1) & 1);
                ring.store<SL::NS>((bi + 1) & 1, sl, pf[(jj + 1) % DEPTH]);
                __syncthreads();
            }
        }
    }
    finish<NC>(s, sx, kinv, koff);
    if (live && m == 0) {
#pragma unroll
        for (int tt = 0; tt < NC; ++tt)
            t[(static_cast<size_t>(blockIdx.y) * NC + tt) * static_cast<size_t>(tn * 16)
              + static_cast<size_t>(tile) * 16 + c] = s[tt];
    }
}

}  // namespace exl3
