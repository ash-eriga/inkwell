// Native sm_61 dp4a FlashAttention kernel for Inkling K8V4 prefill (GQA-3,
// head_dim = 128, causal + SWA ring, zero-logit sink, relative position bias,
// optional H128 Q/K/V rotations, and optional factored PatternKV-V4).
//
// One CTA = one KV head x 64 query rows, 128 threads (4 warps), 2 CTAs/SM. Rows
// interleave the 3 query heads of the group: q_linear = token * 3 + local_head.
// Each k0 step handles a tile of 128 keys. Both GEMMs share one 8x8 micro-kernel
// on a 4x8 lane grid (lr = lane >> 3, lc = lane & 7):
//
//   warp w:  rh = w & 1  -> query rows rh*32 + lr*8 + {0..7}        (A side)
//            bh = w >> 1 -> columns bh*64 + {0,32} + lc*4 + {0..3}  (B side)
//   Q*K^T :  A = Q int8,  B = K int8, columns are keys, reduce over 32 dim words
//   P*V   :  A = P uint8, B = V int8, columns are dims, reduce over 32 key words
//
// so a warp accumulates output for the same rows it scores, and each lane does
// 64 dp4a per 4 LDS.128 (2048 per GEMM per tile).
//
// Register budget: the 64 output accumulators are always live, so at most ~100
// more array values may be. The second Q*K^T dim group therefore runs as two 4x8
// halves next to the 64 partial logits, and V is loaded only once the softmax
// weights are dead.
//
// Loop policy: register arrays (O, sc, idot, ...) are indexed only by fully
// unrolled constants. Loops that walk shared or global memory (GEMM steps, K/V/Q
// loads, epilogue) stay real loops: their back edges stop ptxas from hoisting
// loads across steps and keep the code small enough for the instruction cache.
// The compiler hoists per-row addresses out of the tile loop and spills a few of
// them (~56 B stack). That is intended: forcing a 0 B frame by recomputing them
// per tile was part of a variant that measured slower on GTX 1060.
//
// Shared memory banks: the int4 column index of every A/B buffer is XORed with
// (step & 7). Within one step this permutes the bank groups (reads stay
// conflict-free), while across steps it spreads the transposing writes over all
// 32 banks (4 passes per STS.128, the minimum for 32 lanes x 16 B).
//
// Quantized P*V: with peff = p * vsc and V' = 16 * (v - 8) held as int8,
//   sum p * (v * vsc + vmn) = sum peff * V' / 16 + sum p * (vmn + 8 * vsc).
// The first sum uses uint8 peff (scaled by its per-row tile max) and dp4a.u32.s32;
// the second stays in FP32. All logits are kept in log2 units for ex2.approx.
//
// Tile phases (each "|" is a __syncthreads):
//   load K, meta | Q*K^T, row max | online softmax | quantize P, load V | P*V |
//
// Conditional 16-bit P_lo residual (attention sinks): pass 0 checks whether
// uint8 rounding of peff = p * vsc changes any row's warp sum by > 1/64 and
// > 8.0 P units (via __syncthreads_or, zero extra shared memory). If flagged,
// the tile repeats for pass 1 (positive residuals * 510) and pass 2 (negative
// residuals * 510), reusing the exact same Q*K^T, load_v, and uint8 gemm.
//
// Shared memory: 44,816 B, or 49,024 B with PatternKV (limit 49,152 B).

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "inkling_k8v4.cuh"

namespace ink_k8v4_flash {

constexpr int kHd = 128;
constexpr int kGqa = 3;        // query heads per KV head
constexpr int kBq = 64;        // query rows (token x local head) per CTA
constexpr int kBk = 128;       // keys per tile
constexpr int kThreads = 128;
// GEMM steps per loop iteration (1, 2, 4, or 8). The 4x8 halves run next to 128
// live values, so they have less room for loads in flight than the 8x8 tiles.
// kUnroll8x8 = 2 and kLoadQuads = 2 both measured faster than 4 on GTX 1060.
constexpr int kUnroll8x8 = 2;
constexpr int kUnroll4x8 = 2;
constexpr int kLoadQuads = 2;  // 4-key groups in flight per K/V load iteration
constexpr int kRelExtent = 1024;
constexpr int kBiasStride = 1025;
constexpr float kMasked = -1e30f;
constexpr float kLog2E = 1.4426950408889634f;
// 1.5 * 2^23: adding an integer |n| < 2^22 to these bits yields float(magic + n).
constexpr int kMagicBits = 0x4B400000;
constexpr float kMagic = 12582912.f;
// Residual units are within +-0.5 P_hi LSB, so +-0.5 -> 255 fills uint8.
constexpr float kResidualScale = 510.f;

// ---- Scalar primitives ----------------------------------------------------

// c + dot(a, b), with a = 4 x (u8 or s8) and b = 4 x s8.
template <bool A_UNSIGNED>
__device__ __forceinline__ int ink_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    int d;
    if (A_UNSIGNED) {
        asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    } else {
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    }
    return d;
#else
    for (int i = 0; i < 32; i += 8) {
        const int ub = (int)(((unsigned int)a >> i) & 0xffu);
        const int ai = A_UNSIGNED ? ub : (int)(signed char)ub;
        c += ai * (int)(signed char)(((unsigned int)b >> i) & 0xffu);
    }
    return c;
#endif
}

__device__ __forceinline__ float ink_fast_exp2(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 300
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float ink_fast_rcp(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 300
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return 1.f / x;
#endif
}

__device__ __forceinline__ float ink_rcp_nr(float x) {
    const float y = ink_fast_rcp(x);
    return y * fmaf(-x, y, 2.f);
}

// Exact int -> float for an accumulator that was initialized to kMagicBits.
__device__ __forceinline__ float magic_to_float(int acc) {
    return __int_as_float(acc) - kMagic;
}

// Strict round-to-nearest add (prevents fusing or cancelling kMagic).
__device__ __forceinline__ float ink_fadd_rn(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 200
    float d;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
#else
    return a + b;
#endif
}

// True if rounding peff = p * vsc to uint8 changes any row's warp sum by more
// than 1/64 (1.56%) and more than 8.0 P units (> 3.1% of the tile's >= 255 peak).
// Each ds packs two 16-bit fields plus kMagicBits: (rsum - sum(q_hi)) * 128 in
// [31:16] and rsum * 0.5 in [15:0]. Across 8 lanes (64 keys): |sum diff| <= 4096
// (int16) and sum half <= 8160 (uint16).
__device__ __forceinline__ bool row_is_lossy(const unsigned int (&ds)[8], int lc) {
    const bool b4 = (lc & 4) != 0, b2 = (lc & 2) != 0, b1 = (lc & 1) != 0;
    unsigned int a[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        a[i] = (b4 ? ds[i + 4] : ds[i]) + __shfl_xor_sync(0xffffffffu, b4 ? ds[i] : ds[i + 4], 4);
    unsigned int c[2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
        c[i] = (b2 ? a[i + 2] : a[i]) + __shfl_xor_sync(0xffffffffu, b2 ? a[i] : a[i + 2], 2);
    unsigned int t = (b1 ? c[1] : c[0]) + __shfl_xor_sync(0xffffffffu, b1 ? c[0] : c[1], 1);
    t -= 8u * (unsigned int)kMagicBits;
    const int diff = (int)t >> 16;
    const int half = (int)(t & 0xffffu);
    return abs(diff) > 4 * half && abs(diff) > 1024;
}

struct OpMax {
    __device__ __forceinline__ static float apply(float a, float b) { return fmaxf(a, b); }
};
struct OpAdd {
    __device__ __forceinline__ static float apply(float a, float b) { return a + b; }
};

// Reduce v[0..7] across the 8 lanes sharing lr; lane lc receives row lc only.
// Recursive halving: 7 shuffles for 8 rows. Lane (lr, lc) thus "owns" warp row
// lr*8 + lc, i.e. row == lane.
template <class Op, int HALF>
__device__ __forceinline__ void halve_rows(float (&v)[8], int lc) {
    const bool upper = (lc & HALF) != 0;
#pragma unroll
    for (int t = 0; t < HALF; ++t) {
        const float keep = upper ? v[t + HALF] : v[t];
        const float send = upper ? v[t] : v[t + HALF];
        v[t] = Op::apply(keep, __shfl_xor_sync(0xffffffffu, send, HALF));
    }
}

template <class Op>
__device__ __forceinline__ float reduce_scatter8(float (&v)[8], int lc) {
    halve_rows<Op, 4>(v, lc);
    halve_rows<Op, 2>(v, lc);
    halve_rows<Op, 1>(v, lc);
    return v[0];
}

// Two conflict-free LDS.128: v[0..3] = p[0..3], v[4..7] = p[gap..gap+3].
// gap = 4 for a lane's 8 rows (p at lr*8), gap = 32 for its 8 columns.
__device__ __forceinline__ void load8(const float* p, int gap, float (&v)[8]) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + gap);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

// ---- 8x8 dp4a micro-kernel ------------------------------------------------

template <bool A_UNSIGNED>
__device__ __forceinline__ void dp4a_row8(int a, const int4& b0, const int4& b1, int (&c)[8]) {
    c[0] = ink_dp4a<A_UNSIGNED>(a, b0.x, c[0]);
    c[1] = ink_dp4a<A_UNSIGNED>(a, b0.y, c[1]);
    c[2] = ink_dp4a<A_UNSIGNED>(a, b0.z, c[2]);
    c[3] = ink_dp4a<A_UNSIGNED>(a, b0.w, c[3]);
    c[4] = ink_dp4a<A_UNSIGNED>(a, b1.x, c[4]);
    c[5] = ink_dp4a<A_UNSIGNED>(a, b1.y, c[5]);
    c[6] = ink_dp4a<A_UNSIGNED>(a, b1.z, c[6]);
    c[7] = ink_dp4a<A_UNSIGNED>(a, b1.w, c[7]);
}

// acc = kMagicBits + sum over steps [S0, S1) of A(rows, step) * B(step, cols),
// for the NH row quads starting at quad IH of the lane's 8 rows (NH = 2 is the
// full 8x8 tile, NH = 1 a 4x8 half).
// a_idx = rh*8 + lr*2 and b_idx = bh*16 + lc are unswizzled int4 indices.
template <bool A_UNSIGNED, int S0, int S1, int IH, int NH>
__device__ __forceinline__ void gemm(
        const int4 (&A)[32][16], const int4 (&B)[32][32],
        int a_idx, int b_idx, int (&acc)[NH * 4][8]) {
#pragma unroll
    for (int i = 0; i < NH * 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = kMagicBits;

    constexpr int kUnroll = (NH == 2) ? kUnroll8x8 : kUnroll4x8;
    static_assert(S0 % kUnroll == 0 && S1 % kUnroll == 0 && 8 % kUnroll == 0,
                  "GEMM steps must split into whole unrolled groups");
#pragma unroll 1
    for (int s = S0; s < S1; s += kUnroll) {
        // Step s + d has swizzle z = zs ^ d, where only zs is a runtime value.
        const int zs = s & (8 - kUnroll);
#pragma unroll
        for (int d = 0; d < kUnroll; ++d) {
            const int ib = b_idx ^ zs ^ d;
            const int4 b0 = B[s + d][ib];
            const int4 b1 = B[s + d][ib + 8];
            // a_idx is even: (a_idx + q) ^ z == (a_idx ^ (z & 6)) + (q ^ (z & 1)).
            // z & 1 is written so that it folds to a constant for unrolls >= 2.
            const int ia = a_idx ^ (zs & 6) ^ (d & 6);
            const int odd = (kUnroll > 1) ? (d & 1) : (zs & 1);
#pragma unroll
            for (int n = 0; n < NH; ++n) {
                const int4 a = A[s + d][ia + ((IH + n) ^ odd)];
                dp4a_row8<A_UNSIGNED>(a.x, b0, b1, acc[n * 4 + 0]);
                dp4a_row8<A_UNSIGNED>(a.y, b0, b1, acc[n * 4 + 1]);
                dp4a_row8<A_UNSIGNED>(a.z, b0, b1, acc[n * 4 + 2]);
                dp4a_row8<A_UNSIGNED>(a.w, b0, b1, acc[n * 4 + 3]);
            }
        }
    }
}

// ---- Shared memory --------------------------------------------------------

// Optional PatternKV-V4 state: per-row pattern weights and the tile's ids.
template <bool HAS_PKV>
struct PkvSmem {
    float weight[INK_PKV_MAX_PAT][kBq];
    unsigned char pid[kBk];

    __device__ __forceinline__ void init(int tid) {
        if (tid < kBq) {
#pragma unroll
            for (int p = 0; p < INK_PKV_MAX_PAT; ++p) weight[p][tid] = 0.f;
        }
    }

    __device__ __forceinline__ void load_pid(int key, const unsigned char* src) {
        pid[key] = __ldg(src);
    }

    // weight[pat][row] = weight * alpha + sum of p over this warp's matching
    // keys. The two warps sharing a row must call this in different phases.
    __device__ __forceinline__ void accumulate(
            const float (&p)[8][8], int row, int key0, int lc, float alpha) {
        int id[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) id[j] = pid[key0 + (j >> 2) * 32 + (j & 3)];
#pragma unroll 1
        for (int pat = 0; pat < INK_PKV_MAX_PAT; ++pat) {
            float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (id[j] == pat) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) v[i] += p[i][j];
                }
            }
            const float sum = reduce_scatter8<OpAdd>(v, lc);
            weight[pat][row] = fmaf(weight[pat][row], alpha, sum);
        }
    }

    __device__ __forceinline__ void apply(
            int row, const float* pat_d0, float (&o)[4]) const {
#pragma unroll 1
        for (int p = 0; p < INK_PKV_MAX_PAT; ++p) {
            const float pw = weight[p][row];
            if (pw != 0.f) {
                const float* src = pat_d0 + p * kHd;
#pragma unroll
                for (int f = 0; f < 4; ++f) o[f] = fmaf(pw, __ldg(src + f), o[f]);
            }
        }
    }
};

template <>
struct PkvSmem<false> {
    unsigned int unused;

    __device__ __forceinline__ void init(int) {}
    __device__ __forceinline__ void load_pid(int, const unsigned char*) {}
    __device__ __forceinline__ void accumulate(const float (&)[8][8], int, int, int, float) {}
    __device__ __forceinline__ void apply(int, const float*, float (&)[4]) const {}
};

struct TileBuf {
    int4 b[32][32];             // K [dim word][key/4], then V' [key word][dim/4]
    union {
        int4 p[2][32][16];      // uint8 peff [V group][key word][row/4]
        float mx[4][32];        // per-warp row max; dead before p is written
    };
};

union BodyBuf {
    TileBuf tile;
    float out[kBq][kHd];        // epilogue only
};

struct RowScratch {
    float pmax[4][32];          // per-warp max of peff, read across warps
    float tmp[4][32];           // warp-private broadcast of per-row values
};

struct TileMeta {
    union {
        float ksc[2][kBk];
        RowScratch row;         // used once Q*K^T has consumed ksc
    };
    float vsc[2][kBk];
    float veff[2][kBk];         // vmn + 8 * vsc
};

union alignas(16) MetaBuf {
    TileMeta tile;
    float fin[3][4][32];        // epilogue only: partial L, vadd0, vadd1
};

// Maps CTA query rows to (token, query head). Rows past the last token alias
// token C-1 so that every load stays in bounds; their output is never stored.
struct QueryRows {
    int q0, C, nh, kv_h;

    __device__ __forceinline__ bool valid(int row) const { return q0 + row < C * kGqa; }
    __device__ __forceinline__ int tok(int row) const {
        return min((int)((unsigned int)(q0 + row) / (unsigned int)kGqa), C - 1);
    }
    // Row index into the [token][head] arrays Q, bias, and out.
    __device__ __forceinline__ size_t index(int row) const {
        const int local_h = (int)((unsigned int)(q0 + row) % (unsigned int)kGqa);
        return (size_t)tok(row) * nh + (kv_h * kGqa + local_h);
    }
};

template <bool HAS_PKV>
struct alignas(16) FlashSmem {
    BodyBuf body;
    int4 q[32][16];             // int8 Q [dim word][row/4]
    MetaBuf meta;
    float qsc[2][kBq];          // Q scale * attention scale * log2(e)
    float bfar[kBq];            // bias at dist >= kRelExtent, log2 units
    PkvSmem<HAS_PKV> pkv;
};

static_assert(sizeof(FlashSmem<false>) <= 48 * 1024, "K8V4 flash smem must fit 2 CTAs/SM");
static_assert(sizeof(FlashSmem<true>) <= 48 * 1024, "K8V4 PKV flash smem must fit 2 CTAs/SM");

// ---- Tile loads -----------------------------------------------------------

// One head's cache plus the current tile. Keys past the last valid one are
// clamped to it: their logits are masked, so they only need finite contents.
struct KvTile {
    size_t base;                // first row of this KV head
    int slot0, kcnt, cap;

    // WRAP = false is the fast path for tiles that do not cross the ring end.
    template <bool WRAP>
    __device__ __forceinline__ size_t row(int key) const {
        const int s = slot0 + min(key, kcnt - 1);
        return base + (size_t)(WRAP ? (s % cap) : s);
    }
};

template <bool WRAP>
__device__ __forceinline__ void load_k(
        const signed char* K, const KvTile& kt, int w, int lane, int4 (&dst)[32][32]) {
    static_assert(8 % kLoadQuads == 0, "each warp loads 8 key quads");
#pragma unroll 1
    for (int k4 = w * 8; k4 < w * 8 + 8; k4 += kLoadQuads) {
        int kw[kLoadQuads * 4];
#pragma unroll
        for (int e = 0; e < kLoadQuads * 4; ++e) {
            kw[e] = __ldg(reinterpret_cast<const int*>(
                K + kt.row<WRAP>(k4 * 4 + e) * kHd + lane * 4));
        }
#pragma unroll
        for (int u = 0; u < kLoadQuads; ++u) {
            dst[lane][(k4 + u) ^ (lane & 7)] =
                make_int4(kw[4 * u], kw[4 * u + 1], kw[4 * u + 2], kw[4 * u + 3]);
        }
    }
}

template <bool WRAP, bool HAS_PKV>
__device__ __forceinline__ void load_meta(
        const __half* meta, const unsigned char* pkv_idx, const KvTile& kt,
        int key, FlashSmem<HAS_PKV>& s) {
    const size_t row = kt.row<WRAP>(key);
    const __half* m = meta + row * 6;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const float ksc = __half2float(__ldg(m + g));
        const float vsc = fmaxf(0.f, __half2float(__ldg(m + 2 + 2 * g)));
        const float vmn = __half2float(__ldg(m + 3 + 2 * g));
        s.meta.tile.ksc[g][key] = ksc;
        s.meta.tile.vsc[g][key] = vsc;
        s.meta.tile.veff[g][key] = fmaf(8.f, vsc, vmn);
    }
    if (HAS_PKV) s.pkv.load_pid(key, pkv_idx + row);
}

// Loads 4 dims x 32 keys per lane and transposes nibbles so that each word
// holds one dim of 4 consecutive keys as signed bytes 16 * (v - 8).
template <bool WRAP>
__device__ __forceinline__ void load_v(
        const unsigned char* V, const KvTile& kt, int w, int lane, int4 (&dst)[32][32]) {
    constexpr unsigned int kHi = 0xF0F0F0F0u;
    constexpr unsigned int kSign = 0x80808080u;
#pragma unroll 1
    for (int k4 = w * 8; k4 < w * 8 + 8; k4 += kLoadQuads) {
        unsigned int vw[kLoadQuads * 4];
#pragma unroll
        for (int e = 0; e < kLoadQuads * 4; ++e) {
            vw[e] = __ldg(reinterpret_cast<const unsigned short*>(
                V + kt.row<WRAP>(k4 * 4 + e) * 64 + lane * 2));
        }
#pragma unroll
        for (int u = 0; u < kLoadQuads; ++u) {
            const unsigned int v02 = __byte_perm(vw[4 * u], vw[4 * u + 2], 0x5410u);
            const unsigned int v13 = __byte_perm(vw[4 * u + 1], vw[4 * u + 3], 0x5410u);
            const unsigned int even02 = ((v02 << 4) & kHi) ^ kSign;  // dims 0 and 2
            const unsigned int even13 = ((v13 << 4) & kHi) ^ kSign;
            const unsigned int odd02 = (v02 & kHi) ^ kSign;          // dims 1 and 3
            const unsigned int odd13 = (v13 & kHi) ^ kSign;
            dst[k4 + u][lane ^ ((k4 + u) & 7)] = make_int4(
                (int)__byte_perm(even02, even13, 0x6240u),
                (int)__byte_perm(odd02, odd13, 0x6240u),
                (int)__byte_perm(even02, even13, 0x7351u),
                (int)__byte_perm(odd02, odd13, 0x7351u));
        }
    }
}

// ---- Kernel ---------------------------------------------------------------

// Load 16 query rows per warp, optionally H128-rotate them, and quantize to
// symmetric int8 per 64-dim group. Rows past C become zero.
template <bool HAS_PKV>
__device__ __forceinline__ void load_q(
        const float* Q, const QueryRows& rows, float scale, int hk_rot,
        int w, int lane, FlashSmem<HAS_PKV>& s) {
    const bool aligned = (((uintptr_t)Q) & 15u) == 0u;
#pragma unroll 1
    for (int row = w * 16; row < w * 16 + 16; ++row) {
        unsigned int word = 0u;
        float qsc = 0.f;
        if (rows.valid(row)) {
            const float* src = Q + rows.index(row) * kHd + lane * 4;
            float qv[4];
            if (aligned) {
                const float4 q4 = __ldg(reinterpret_cast<const float4*>(src));
                qv[0] = q4.x; qv[1] = q4.y; qv[2] = q4.z; qv[3] = q4.w;
            } else {
                qv[0] = src[0]; qv[1] = src[1]; qv[2] = src[2]; qv[3] = src[3];
            }
            if (hk_rot != 0) ink_had128_lane4(qv, lane);
            float mx = fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])),
                             fmaxf(fabsf(qv[2]), fabsf(qv[3])));
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            }
            const bool nz = mx > 1e-30f;
            const float inv = nz ? (127.f * ink_fast_rcp(mx)) : 0.f;
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int qi = max(-127, min(127, __float2int_rn(qv[f] * inv)));
                word |= ((unsigned int)qi & 0xffu) << (8 * f);
            }
            qsc = nz ? ((mx * (1.f / 127.f)) * (scale * kLog2E)) : 0.f;
        }
        reinterpret_cast<int*>(&s.q[lane][(row >> 2) ^ (lane & 7)])[row & 3] = (int)word;
        if ((lane & 15) == 0) s.qsc[lane >> 4][row] = qsc;
    }
}

// Add dims 64..127 to the partial logits of row quad IH (rows IH*4 .. IH*4+3)
// and apply both Q scales. On entry sc holds dot(dims 0..63) * ksc0. For `far`
// tiles the saturated-distance bias shared by all keys is folded in for free.
template <int IH, bool HAS_PKV>
__device__ __forceinline__ void add_dim_group1(
        const FlashSmem<HAS_PKV>& s, int a_idx, int b_idx, int row0, int col0,
        bool far, float (&sc)[8][8]) {
    int idot[4][8];
    gemm<false, 16, 32, IH, 1>(s.q, s.body.tile.b, a_idx, b_idx, idot);
    float ksc[8];
    load8(&s.meta.tile.ksc[1][col0], 32, ksc);
#pragma unroll
    for (int z = 0; z < 4; ++z) {
        const int i = IH * 4 + z;
        const float qsc0 = s.qsc[0][row0 + i];
        const float qsc1 = s.qsc[1][row0 + i];
        const float b = far ? s.bfar[row0 + i] : 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float dot1 = magic_to_float(idot[z][j]) * ksc[j];
            sc[i][j] = fmaf(dot1, qsc1, fmaf(sc[i][j], qsc0, b));
        }
    }
}

template <bool HAS_PKV>
__global__ void __launch_bounds__(kThreads, 2) ink_k8v4_flash_kernel(
        const signed char* __restrict__ K,
        const unsigned char* __restrict__ V,
        const __half* __restrict__ meta,
        const float* __restrict__ Q,
        const float* __restrict__ bias,
        float* __restrict__ out,
        int C, int pos0, int nh, int kv_cap, int swa_win,
        float scale, int hk_rot, int hv_rot,
        const float* __restrict__ pkv_pat,
        const unsigned char* __restrict__ pkv_idx) {
    __shared__ FlashSmem<HAS_PKV> s;

    QueryRows rows;
    rows.q0 = (int)(gridDim.y - 1 - blockIdx.y) * kBq;
    rows.C = C;
    rows.nh = nh;
    rows.kv_h = (int)blockIdx.x;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int lr = lane >> 3;
    const int lc = lane & 7;
    const int rh = w & 1;                      // query-row half
    const int bh = w >> 1;                     // key half (QK) / dim group (PV)
    const int row0 = rh * 32 + lr * 8;         // first of this lane's 8 rows
    const int col0 = bh * 64 + lc * 4;         // first of this lane's 8 columns
    const int a_idx = row0 >> 2;
    const int b_idx = col0 >> 2;

    load_q(Q, rows, scale, hk_rot, w, lane, s);
    if (tid < kBq) {
        s.bfar[tid] = kLog2E * __ldg(bias + rows.index(tid) * kBiasStride + kRelExtent);
    }
    s.pkv.init(tid);

    // Persistent state: 64 output accumulators for rows row0..+7 x dims col0..,
    // plus the online softmax state of the single row owned by this lane.
    // The unit-weight zero-logit sink seeds M = 0 and L = 1 (key half 0 only).
    float O[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int f = 0; f < 8; ++f) O[i][f] = 0.f;
    float own_m = 0.f;
    float own_l = (bh == 0) ? 1.f : 0.f;
    float own_vadd[2] = {0.f, 0.f};

    // Token positions are monotonic in the row index.
    const bool warp_used = rows.valid(rh * 32);
    const int qp_first = pos0 + rows.tok(rh * 32);
    const int qp_last = pos0 + rows.tok(rh * 32 + 31);
    const int win = (swa_win > 0) ? swa_win : 0x7fffffff;

    const int min_kpos = (swa_win > 0) ? max(0, pos0 + rows.tok(0) - swa_win + 1) : 0;
    const int k_end = pos0 + rows.tok(kBq - 1) + 1;

    int pass = 0;  // 0: uint8 P_hi; 1/2: cold positive/negative P_lo residuals
    for (int k0 = (min_kpos / kBk) * kBk; k0 < k_end; ) {
        KvTile kt;
        kt.base = (size_t)rows.kv_h * (size_t)kv_cap;
        kt.slot0 = (swa_win > 0) ? (k0 % kv_cap) : k0;
        kt.kcnt = min(kBk, k_end - k0);
        kt.cap = kv_cap;
        const bool wrap = (swa_win > 0) && (kt.slot0 + kt.kcnt > kv_cap);
        // Both warps sharing a row half agree on `live`, so they pair up below.
        const bool live = warp_used && (qp_last >= k0) && (qp_first - (k0 + kBk - 1) < win);

        // ---- Load K and per-key metadata (one key per thread) ----
        if (wrap) {
            load_k<true>(K, kt, w, lane, s.body.tile.b);
            load_meta<true>(meta, pkv_idx, kt, tid, s);
        } else {
            load_k<false>(K, kt, w, lane, s.body.tile.b);
            load_meta<false>(meta, pkv_idx, kt, tid, s);
        }
        __syncthreads();

        bool need_lo = false;
        {  // Scope of sc: it must be dead before load_v and P * V.
        // ---- Q * K^T, relative bias, causal/SWA mask, warp row max ----
        float sc[8][8];  // logits, then softmax weights
        float row_max = kMasked;
        if (live) {
            {
                int idot[8][8];
                gemm<false, 0, 16, 0, 2>(s.q, s.body.tile.b, a_idx, b_idx, idot);
                float ksc[8];
                load8(&s.meta.tile.ksc[0][col0], 32, ksc);
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) sc[i][j] = magic_to_float(idot[i][j]) * ksc[j];
            }
            // Far tiles: every key is live at a saturated distance.
            const bool far = (qp_first - (k0 + kBk - 1) >= kRelExtent) && (qp_last - k0 < win);
            add_dim_group1<0>(s, a_idx, b_idx, row0, col0, far, sc);
            add_dim_group1<1>(s, a_idx, b_idx, row0, col0, far, sc);

            if (!far) {
                // One branch per row pair: skips pairs whose keys all lie in the
                // future, and bounds how many bias loads ptxas can keep in flight.
#pragma unroll
                for (int ip = 0; ip < 8; ip += 2) {
                    const bool any_past = pos0 + rows.tok(row0 + ip + 1) >= k0 + col0;
                    if (any_past) {
#pragma unroll
                        for (int i = ip; i < ip + 2; ++i) {
                            const float* brow = bias + rows.index(row0 + i) * kBiasStride;
                            const int dist0 = pos0 + rows.tok(row0 + i) - (k0 + col0);
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                // Future keys wrap to huge unsigned distances: they
                                // load the clamped entry and are then masked.
                                const unsigned int dist =
                                    (unsigned int)(dist0 - ((j >> 2) * 32 + (j & 3)));
                                const float b = __ldg(brow + min(dist, (unsigned int)kRelExtent));
                                sc[i][j] = (dist < (unsigned int)win)
                                    ? fmaf(b, kLog2E, sc[i][j]) : kMasked;
                            }
                        }
                    } else {
#pragma unroll
                        for (int i = ip; i < ip + 2; ++i)
#pragma unroll
                            for (int j = 0; j < 8; ++j) sc[i][j] = kMasked;
                    }
                }
            }

            float mx[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                mx[i] = sc[i][0];
#pragma unroll
                for (int j = 1; j < 8; ++j) mx[i] = fmaxf(mx[i], sc[i][j]);
            }
            row_max = reduce_scatter8<OpMax>(mx, lc);
            s.body.tile.mx[w][lane] = row_max;
        }
        __syncthreads();  // K and ksc are dead from here on.

        // ---- Online softmax: rescale state, weights, L, FP32 vmn term ----
        if (live) {
            RowScratch& rs = s.meta.tile.row;
            float alpha = 1.f;
            bool rescale = false;
            if (pass == 0) {
                const float new_m = fmaxf(own_m, fmaxf(row_max, s.body.tile.mx[w ^ 2][lane]));
                alpha = ink_fast_exp2(own_m - new_m);
                rescale = __any_sync(0xffffffffu, new_m > own_m) != 0;
                own_m = new_m;
            }

            rs.tmp[w][lane] = own_m;
            __syncwarp();
            {
                float m[8];
                load8(&rs.tmp[w][lr * 8], 4, m);
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) sc[i][j] = ink_fast_exp2(sc[i][j] - m[i]);
            }
            if (pass == 0) {
                __syncwarp();
                if (rescale) {
                    rs.tmp[w][lane] = alpha;
                    __syncwarp();
                    float al[8];
                    load8(&rs.tmp[w][lr * 8], 4, al);
#pragma unroll
                    for (int i = 0; i < 8; ++i)
#pragma unroll
                        for (int f = 0; f < 8; ++f) O[i][f] *= al[i];
                }

                {
                    float sum[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        sum[i] = sc[i][0];
#pragma unroll
                        for (int j = 1; j < 8; ++j) sum[i] += sc[i][j];
                    }
                    own_l = fmaf(own_l, alpha, reduce_scatter8<OpAdd>(sum, lc));
                }
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    float veff[8], sum[8];
                    load8(&s.meta.tile.veff[g][col0], 32, veff);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        sum[i] = sc[i][0] * veff[0];
#pragma unroll
                        for (int j = 1; j < 8; ++j) sum[i] = fmaf(sc[i][j], veff[j], sum[i]);
                    }
                    own_vadd[g] = fmaf(own_vadd[g], alpha, reduce_scatter8<OpAdd>(sum, lc));
                }
            }
            {
                float vsc0[8], vsc1[8], pm[8];
                load8(&s.meta.tile.vsc[0][col0], 32, vsc0);
                load8(&s.meta.tile.vsc[1][col0], 32, vsc1);
#pragma unroll
                for (int j = 0; j < 8; ++j) vsc0[j] = fmaxf(vsc0[j], vsc1[j]);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    pm[i] = sc[i][0] * vsc0[0];
#pragma unroll
                    for (int j = 1; j < 8; ++j) pm[i] = fmaxf(pm[i], sc[i][j] * vsc0[j]);
                }
                rs.pmax[w][lane] = reduce_scatter8<OpMax>(pm, lc);
            }
            if (HAS_PKV && bh == 0 && pass == 0) s.pkv.accumulate(sc, rh * 32 + lane, col0, lc, alpha);
        }
        __syncthreads();  // Both key halves have published pmax.

        // ---- Quantize peff = p * vsc to uint8; each lane packs its own keys ----
        if (live) {
            if (HAS_PKV && bh == 1 && pass == 0) s.pkv.accumulate(sc, rh * 32 + lane, col0, lc, 1.f);
            const RowScratch& rs = s.meta.tile.row;
            float inv[8], other[8];
            load8(&rs.pmax[w][lr * 8], 4, inv);
            load8(&rs.pmax[w ^ 2][lr * 8], 4, other);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float pm = fmaxf(inv[i], other[i]);
                inv[i] = (pm > 1e-30f) ? (255.f * ink_fast_rcp(pm)) : 0.f;
                // Last use of the weights: fold in the row scale for both groups.
#pragma unroll
                for (int j = 0; j < 8; ++j) sc[i][j] *= inv[i];
            }
            if (__builtin_expect(pass == 0, 1)) {
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    float vsc[8];
                    load8(&s.meta.tile.vsc[g][col0], 32, vsc);
                    unsigned int ds[8];
#pragma unroll
                    for (int ih = 0; ih < 2; ++ih) {
                        // Two independent accumulators cut the 8-deep serial FFMA chain in half.
                        float rsum_a[4] = {0.f, 0.f, 0.f, 0.f};
                        float rsum_b[4] = {0.f, 0.f, 0.f, 0.f};
                        int qsum[4] = {0, 0, 0, 0};
#pragma unroll
                        for (int jh = 0; jh < 2; ++jh) {
                            unsigned int word[4];
#pragma unroll
                            for (int z = 0; z < 4; ++z) {
                                const int i = ih * 4 + z;
                                unsigned int qb[4];
                                // sc * vsc = peff * inv <= 255 up to rounding, so the
                                // low byte of the magic sum is the rounded uint8.
#pragma unroll
                                for (int e = 0; e < 4; ++e) {
                                    const int j = jh * 4 + e;
                                    qb[e] = __float_as_uint(fmaf(sc[i][j], vsc[j], kMagic));
                                    float& rdst = (e & 1) ? rsum_b[z] : rsum_a[z];
                                    rdst = fmaf(sc[i][j], vsc[j], rdst);
                                }
                                word[z] = __byte_perm(__byte_perm(qb[0], qb[1], 0x0040u),
                                                      __byte_perm(qb[2], qb[3], 0x0040u), 0x5410u);
                                qsum[z] = ink_dp4a<true>((int)word[z], (int)0x80808080u, qsum[z]);
                            }
                            const int k4 = b_idx + jh * 8;  // k4 & 7 == lc
                            s.body.tile.p[g][k4][(a_idx + ih) ^ lc] = make_int4(
                                (int)word[0], (int)word[1], (int)word[2], (int)word[3]);
                        }
#pragma unroll
                        for (int z = 0; z < 4; ++z) {
                            const float rsum = rsum_a[z] + rsum_b[z];
                            const int w_diff = __float_as_int(fmaf(rsum, 128.f, kMagic)) + qsum[z];
                            const unsigned int h_rs =
                                (unsigned int)__float_as_int(fmaf(rsum, 0.5f, kMagic));
                            ds[ih * 4 + z] = ((unsigned int)w_diff << 16) + h_rs;
                        }
                    }
                    need_lo = need_lo || row_is_lossy(ds, lc);
                }
            } else {
                const float rscale = (pass == 1) ? kResidualScale : -kResidualScale;
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    float vsc[8];
                    load8(&s.meta.tile.vsc[g][col0], 32, vsc);
#pragma unroll
                    for (int ih = 0; ih < 2; ++ih) {
#pragma unroll
                        for (int jh = 0; jh < 2; ++jh) {
                            unsigned int word[4];
#pragma unroll
                            for (int z = 0; z < 4; ++z) {
                                const int i = ih * 4 + z;
                                unsigned int qb[4];
#pragma unroll
                                for (int e = 0; e < 4; ++e) {
                                    const int j = jh * 4 + e;
                                    const float qm = fmaf(sc[i][j], vsc[j], kMagic);
                                    const float q_hi = ink_fadd_rn(qm, -kMagic);
                                    const float err = fmaf(sc[i][j], vsc[j], -q_hi);
                                    const float r = fminf(fmaxf(err * rscale, 0.f), 255.f);
                                    qb[e] = __float_as_uint(ink_fadd_rn(r, kMagic));
                                }
                                word[z] = __byte_perm(__byte_perm(qb[0], qb[1], 0x0040u),
                                                      __byte_perm(qb[2], qb[3], 0x0040u), 0x5410u);
                            }
                            const int k4 = b_idx + jh * 8;  // k4 & 7 == lc
                            s.body.tile.p[g][k4][(a_idx + ih) ^ lc] = make_int4(
                                (int)word[0], (int)word[1], (int)word[2], (int)word[3]);
                        }
                    }
                }
            }
        }
        }  // sc

        if (wrap) {
            load_v<true>(V, kt, w, lane, s.body.tile.b);
        } else {
            load_v<false>(V, kt, w, lane, s.body.tile.b);
        }
        if (pass == 1) need_lo = true;
        const bool any_lo = (__syncthreads_or(need_lo ? 1 : 0) != 0);  // P and V are ready.

        // ---- P * V for this warp's rows and dim group ----
        if (live) {
            int uacc[8][8];
            gemm<true, 0, 32, 0, 2>(s.body.tile.p[bh], s.body.tile.b, a_idx, b_idx, uacc);
            const RowScratch& rs = s.meta.tile.row;
            const float psc_k = (pass == 0) ? (1.f / (255.f * 16.f))
                              : (pass == 1) ? (1.f / (255.f * 16.f * kResidualScale))
                                            : (-1.f / (255.f * 16.f * kResidualScale));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float pm = fmaxf(rs.pmax[w][lr * 8 + i], rs.pmax[w ^ 2][lr * 8 + i]);
                const float psc = pm * psc_k;
#pragma unroll
                for (int f = 0; f < 8; ++f) {
                    O[i][f] = fmaf(magic_to_float(uacc[i][f]), psc, O[i][f]);
                }
            }
        }
        __syncthreads();  // Tile buffers may be overwritten.
        if (__builtin_expect(any_lo, 0)) {
            pass += 1;
        } else {
            pass = 0;
            k0 += kBk;
        }
    }

    // ---- Epilogue: regroup rows, normalize, PatternKV, H128, store ----
    s.meta.fin[0][w][lane] = own_l;
    s.meta.fin[1][w][lane] = own_vadd[0];
    s.meta.fin[2][w][lane] = own_vadd[1];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float* dst = &s.body.out[row0 + i][col0];
        *reinterpret_cast<float4*>(dst) = make_float4(O[i][0], O[i][1], O[i][2], O[i][3]);
        *reinterpret_cast<float4*>(dst + 32) = make_float4(O[i][4], O[i][5], O[i][6], O[i][7]);
    }
    __syncthreads();

    const bool out_aligned = (((uintptr_t)out) & 15u) == 0u;
    const float* pat_d0 = HAS_PKV
        ? (pkv_pat + (size_t)rows.kv_h * INK_PKV_MAX_PAT * kHd + lane * 4) : nullptr;
    const int g = lane >> 4;
#pragma unroll 1
    for (int row = w * 16; row < w * 16 + 16; ++row) {
        if (!rows.valid(row)) break;
        const int half = row >> 5;
        const int r = row & 31;
        const float l_tot = s.meta.fin[0][half][r] + s.meta.fin[0][half + 2][r];
        const float vadd = s.meta.fin[1 + g][half][r] + s.meta.fin[1 + g][half + 2][r];
        const float4 acc = *reinterpret_cast<const float4*>(&s.body.out[row][lane * 4]);
        float o[4] = {acc.x + vadd, acc.y + vadd, acc.z + vadd, acc.w + vadd};
        s.pkv.apply(row, pat_d0, o);
        const float inv_l = ink_rcp_nr(l_tot);
#pragma unroll
        for (int f = 0; f < 4; ++f) o[f] *= inv_l;
        if (hv_rot != 0) ink_had128_lane4(o, lane);
        float* dst = out + rows.index(row) * kHd + lane * 4;
        if (out_aligned) {
            *reinterpret_cast<float4*>(dst) = make_float4(o[0], o[1], o[2], o[3]);
        } else {
#pragma unroll
            for (int f = 0; f < 4; ++f) dst[f] = o[f];
        }
    }
}

// Requires nh == kGqa * n_kv_head (checked by inkwell_prefill_attn).
inline void launch(
        const void* k, const void* v, const __half* meta, const float* q,
        const float* bias, float* out, int C, int pos0, int nh, int n_kv_head,
        int kv_cap, int swa_win, float scale, int hk_rot, int hv_rot,
        const float* pkv_pat, const unsigned char* pkv_idx,
        cudaStream_t stream) {
    const dim3 grid((unsigned)n_kv_head, (unsigned)((C * kGqa + kBq - 1) / kBq));
    if (pkv_pat != nullptr && pkv_idx != nullptr) {
        ink_k8v4_flash_kernel<true><<<grid, kThreads, 0, stream>>>(
            (const signed char*)k, (const unsigned char*)v, meta, q, bias, out,
            C, pos0, nh, kv_cap, swa_win, scale, hk_rot, hv_rot, pkv_pat, pkv_idx);
    } else {
        ink_k8v4_flash_kernel<false><<<grid, kThreads, 0, stream>>>(
            (const signed char*)k, (const unsigned char*)v, meta, q, bias, out,
            C, pos0, nh, kv_cap, swa_win, scale, hk_rot, hv_rot, nullptr, nullptr);
    }
}

}  // namespace ink_k8v4_flash
