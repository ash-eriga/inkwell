// Qwen4 prefill attention on int8 `dp4a` (sm_61): 16 q heads : 2 kv heads of 256
// dims, out = gate * softmax(q k^T / 16) v, over FP16 or NVFP4 KV cells.
//
//   dense  rows [0, dense)     causal cells 0..pos0+row, tiled 16 queries x 64 keys
//   sparse rows [dense, rows)  per-row QSA cell lists, 8 q heads x 16 keys
//
// Q and K are quantized per vector and V per 32-channel block of a key tile, all
// symmetric to +-127. Softmax weights are quantized to u8 relative to the TILE
// maximum, and the tile then enters the running state with its own float weight,
// so an attention sink in one tile cannot flush the others to zero. Inside the
// sink's own tile the small weights do round away; when the u8 weights lose more
// than `kResidualTol` of the tile's mass, the rounding residuals go through a
// second signed pass and the exact mass is used for the normalizer.
//
// These kernels approximate `q4_attn_online_*` in qwen4_attn.cu, which remain the
// FP32 reference path (INKWELL_Q4_ATTN_DP4A=0).

#include "qwen4.h"
#include "qwen4_nvfp4.cuh"
#include "qwen4_common.cuh"

namespace q4_dp4a {

constexpr int DH = 256;
constexpr int GQA = 8;
constexpr int N_KVH = 2;
constexpr int ROW_ELEMS = N_KVH * GQA * DH;
constexpr int ID_STRIDE = q4_nvfp4::id_stride;

constexpr float kScale = 0.0625f;
constexpr float kLog2E = 1.4426950409f;
constexpr float kMasked = -1e30f;
constexpr float kResidualTol = 0.005f;
constexpr float kResidualScale = 254.0f;
constexpr float kInv127 = 1.0f / 127.0f;
constexpr float kInv255 = 1.0f / 255.0f;

// Adding 1.5 * 2^23 leaves the rounded integer in the low mantissa bits, so a
// float->int round is one FMA and an int->float is one FADD, both full rate on
// Pascal where F2I and I2F are quarter rate. Valid for |value| < 2^22, which
// covers the largest sum here: 256 * 127 * 127 = 4129024 < 4194304.
constexpr float kMagicF = 12582912.0f;
constexpr int kMagicI = 0x4b400000;

__device__ __forceinline__ int magic_mul_round(float x, float s) {
    return __float_as_int(fmaf(x, s, kMagicF));
}

// `u` carries the kMagicI bias: accumulators start at kMagicI instead of 0.
__device__ __forceinline__ float magic_i2f(int u) { return __int_as_float(u) - kMagicF; }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610

__device__ __forceinline__ int dp4a_s32(int a, int b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ int dp4a_u8s8(unsigned a, int b, int c) {
    int r;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ unsigned dp4a_u32(unsigned a, unsigned b, unsigned c) {
    unsigned r;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

#else  // same integers without the instruction, for older targets and the host pass

__device__ __forceinline__ int dp4a_s32(int a, int b, int c) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        c += static_cast<int>(static_cast<signed char>(a >> (8 * i))) *
             static_cast<int>(static_cast<signed char>(b >> (8 * i)));
    }
    return c;
}

__device__ __forceinline__ int dp4a_u8s8(unsigned a, int b, int c) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        c += static_cast<int>((a >> (8 * i)) & 255u) *
             static_cast<int>(static_cast<signed char>(b >> (8 * i)));
    }
    return c;
}

__device__ __forceinline__ unsigned dp4a_u32(unsigned a, unsigned b, unsigned c) {
#pragma unroll
    for (int i = 0; i < 4; ++i) c += ((a >> (8 * i)) & 255u) * ((b >> (8 * i)) & 255u);
    return c;
}

#endif

#if defined(__CUDA_ARCH__)

// 2^x; x = 0 gives exactly 1 and x <= -127 flushes to 0.
__device__ __forceinline__ float ex2_approx(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float rcp_approx(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Default-mode PRMT: selector bit 3 replicates the selected byte's sign bit,
// which `__byte_perm` does not document.
__device__ __forceinline__ unsigned prmt_b32(unsigned a, unsigned b, unsigned sel) {
    unsigned r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

#else  // host pass only: these are never executed

__device__ __forceinline__ float ex2_approx(float x) { return exp2f(x); }
__device__ __forceinline__ float rcp_approx(float x) { return 1.0f / x; }
__device__ __forceinline__ unsigned prmt_b32(unsigned a, unsigned b, unsigned sel) {
    return __byte_perm(a, b, sel);
}

#endif

// Low bytes of a, b, c, d in ascending byte order.
__device__ __forceinline__ int pack4_i8(int a, int b, int c, int d) {
    const unsigned lo = __byte_perm(static_cast<unsigned>(a), static_cast<unsigned>(b), 0x0040u);
    const unsigned hi = __byte_perm(static_cast<unsigned>(c), static_cast<unsigned>(d), 0x0040u);
    return static_cast<int>(__byte_perm(lo, hi, 0x5410u));
}

// w[key] holds four channels; r[channel] receives four keys.
__device__ __forceinline__ void transpose4(const unsigned (&w)[4], int (&r)[4]) {
    const unsigned a = __byte_perm(w[0], w[1], 0x5140u);
    const unsigned b = __byte_perm(w[2], w[3], 0x5140u);
    const unsigned c = __byte_perm(w[0], w[1], 0x7362u);
    const unsigned d = __byte_perm(w[2], w[3], 0x7362u);
    r[0] = static_cast<int>(__byte_perm(a, b, 0x5410u));
    r[1] = static_cast<int>(__byte_perm(a, b, 0x7632u));
    r[2] = static_cast<int>(__byte_perm(c, d, 0x5410u));
    r[3] = static_cast<int>(__byte_perm(c, d, 0x7632u));
}

// Butterfly reductions over aligned groups of 2 * TOP lanes. Every lane of a
// group ends with the same bits, so branches on the result are warp-uniform.
template <int TOP>
__device__ __forceinline__ float lane_max(float v) {
#pragma unroll
    for (int off = TOP; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

template <int TOP>
__device__ __forceinline__ float lane_sum(float v) {
#pragma unroll
    for (int off = TOP; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

template <int TOP>
__device__ __forceinline__ int lane_sum_int(int v) {
#pragma unroll
    for (int off = TOP; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float max4(float4 v) {
    return fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
}

__device__ __forceinline__ float amax4(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

// 127 / amax, or 0 for a plane with no usable magnitude.
__device__ __forceinline__ float quant_inv(float amax) {
    return amax > 1e-30f ? 127.0f * rcp_approx(amax) : 0.0f;
}

__device__ __forceinline__ int quant_f4(float4 v, float inv) {
    return pack4_i8(magic_mul_round(v.x, inv), magic_mul_round(v.y, inv),
                    magic_mul_round(v.z, inv), magic_mul_round(v.w, inv));
}

// Nonfinite logits drop out of the softmax, as in the FP32 kernels.
__device__ __forceinline__ float finite_or_masked(float s) {
    return fabsf(s) <= 1e29f ? s : kMasked;
}

__device__ __forceinline__ float2 half2_to_float2(unsigned w) {
    __half2_raw pair;
    pair.x = static_cast<unsigned short>(w);
    pair.y = static_cast<unsigned short>(w >> 16);
    return __half22float2(__half2(pair));
}

// Half magnitudes order like their integer bits.
__device__ __forceinline__ unsigned half_amax(unsigned m, unsigned w) {
    const unsigned lo = w & 0x7fffu;
    const unsigned hi = (w >> 16) & 0x7fffu;
    m = m > lo ? m : lo;
    return m > hi ? m : hi;
}

// ---------------------------------------------------------------------------
// KV cell access. A Quad / Oct / Block is the raw storage of 4 / 8 / 16
// consecutive channels of one head's K or V. `amax` bounds |value| from above
// (tightly for a packed cell: its block maximum always takes the top code), and
// the pack functions emit round(value * inv) as int8.
// ---------------------------------------------------------------------------
template <bool NVFP4>
struct Cell;

// [K0 | K1 | V0 | V1], 256 halves each.
template <>
struct Cell<false> {
    enum { BYTES = 2048 };
    struct Quad { uint2 w; };
    struct Oct { uint4 w; };
    struct Block { uint4 lo, hi; };

    static __device__ __forceinline__ const unsigned char* at(const unsigned char* kv, int slot,
                                                              int kh, bool value, int d) {
        return kv + static_cast<long long>(slot) * BYTES + ((value ? 1024 : 0) + kh * 512 + d * 2);
    }
    static __device__ __forceinline__ Quad quad(const unsigned char* kv, int slot, int kh,
                                                bool value, int i) {
        Quad r;
        r.w = __ldg(reinterpret_cast<const uint2*>(at(kv, slot, kh, value, i * 4)));
        return r;
    }
    static __device__ __forceinline__ Oct oct(const unsigned char* kv, int slot, int kh,
                                              bool value, int i) {
        Oct r;
        r.w = __ldg(reinterpret_cast<const uint4*>(at(kv, slot, kh, value, i * 8)));
        return r;
    }
    static __device__ __forceinline__ Block block(const unsigned char* kv, int slot, int kh,
                                                  bool value, int i) {
        const uint4* p = reinterpret_cast<const uint4*>(at(kv, slot, kh, value, i * 16));
        Block r;
        r.lo = __ldg(p);
        r.hi = __ldg(p + 1);
        return r;
    }

    static __device__ __forceinline__ unsigned amax_bits(unsigned m, uint4 w) {
        return half_amax(half_amax(half_amax(half_amax(m, w.x), w.y), w.z), w.w);
    }
    static __device__ __forceinline__ float amax(const Quad& q) {
        return half2_to_float2(half_amax(half_amax(0u, q.w.x), q.w.y)).x;
    }
    static __device__ __forceinline__ float amax(const Block& b) {
        return half2_to_float2(amax_bits(amax_bits(0u, b.lo), b.hi)).x;
    }

    static __device__ __forceinline__ int pack_words(unsigned w0, unsigned w1, float inv) {
        const float2 a = half2_to_float2(w0);
        const float2 b = half2_to_float2(w1);
        return quant_f4(make_float4(a.x, a.y, b.x, b.y), inv);
    }
    static __device__ __forceinline__ int pack(const Quad& q, float inv) {
        return pack_words(q.w.x, q.w.y, inv);
    }
    static __device__ __forceinline__ int4 pack(const Block& b, float inv) {
        return make_int4(pack_words(b.lo.x, b.lo.y, inv), pack_words(b.lo.z, b.lo.w, inv),
                         pack_words(b.hi.x, b.hi.y, inv), pack_words(b.hi.z, b.hi.w, inv));
    }

    // Two channels of four keys -> one word per channel.
    static __device__ __forceinline__ void pack_pair(unsigned k0, unsigned k1, unsigned k2,
                                                     unsigned k3, float inv, int& c0, int& c1) {
        const float2 a = half2_to_float2(k0);
        const float2 b = half2_to_float2(k1);
        const float2 c = half2_to_float2(k2);
        const float2 d = half2_to_float2(k3);
        c0 = quant_f4(make_float4(a.x, b.x, c.x, d.x), inv);
        c1 = quant_f4(make_float4(a.y, b.y, c.y, d.y), inv);
    }
    static __device__ __forceinline__ void pack_keys(const Quad (&v)[4], float inv,
                                                     int (&r)[4]) {
        pack_pair(v[0].w.x, v[1].w.x, v[2].w.x, v[3].w.x, inv, r[0], r[1]);
        pack_pair(v[0].w.y, v[1].w.y, v[2].w.y, v[3].w.y, inv, r[2], r[3]);
    }
    static __device__ __forceinline__ void pack_keys(const Oct (&v)[4], float inv,
                                                     int (&lo)[4], int (&hi)[4]) {
        pack_pair(v[0].w.x, v[1].w.x, v[2].w.x, v[3].w.x, inv, lo[0], lo[1]);
        pack_pair(v[0].w.y, v[1].w.y, v[2].w.y, v[3].w.y, inv, lo[2], lo[3]);
        pack_pair(v[0].w.z, v[1].w.z, v[2].w.z, v[3].w.z, inv, hi[0], hi[1]);
        pack_pair(v[0].w.w, v[1].w.w, v[2].w.w, v[3].w.w, inv, hi[2], hi[3]);
    }

    // max |V| of the lane's 32-channel block (lane >> 2) over this warp's 16 keys
    // of the 64-key tile at t0.
    static __device__ __forceinline__ float tile_vmax(const unsigned char* kv, int t0, int last,
                                                      int kh, int warp, int lane) {
        unsigned m = 0;
#pragma unroll 4
        for (int i = 0; i < 16; ++i) {
            m = amax_bits(m, oct(kv, min(t0 + warp * 16 + i, last), kh, true, lane).w);
        }
        return lane_max<2>(half2_to_float2(m).x);
    }
};

// 576 B: 256 B K codes | 256 B V codes | 32 K scales | 32 V scales.
template <>
struct Cell<true> {
    enum { BYTES = q4_nvfp4::cell_bytes };
    struct Quad { unsigned code, sc; };
    struct Oct { unsigned code, sc; };
    struct Block { uint2 code; unsigned sc; };

    static __device__ __forceinline__ const unsigned char* codes(const unsigned char* kv, int slot,
                                                                 int kh, bool value, int d) {
        return kv + static_cast<long long>(slot) * BYTES + ((value ? 256 : 0) + kh * 128 + d / 2);
    }
    static __device__ __forceinline__ const unsigned char* scales(const unsigned char* kv,
                                                                  int slot, int kh, bool value,
                                                                  int d) {
        return kv + static_cast<long long>(slot) * BYTES + ((value ? 544 : 512) + kh * 16 + d / 16);
    }
    static __device__ __forceinline__ Quad quad(const unsigned char* kv, int slot, int kh,
                                                bool value, int i) {
        Quad r;
        r.code = __ldg(reinterpret_cast<const unsigned short*>(codes(kv, slot, kh, value, i * 4)));
        r.sc = __ldg(scales(kv, slot, kh, value, i * 4));
        return r;
    }
    static __device__ __forceinline__ Oct oct(const unsigned char* kv, int slot, int kh,
                                              bool value, int i) {
        Oct r;
        r.code = __ldg(reinterpret_cast<const unsigned*>(codes(kv, slot, kh, value, i * 8)));
        r.sc = __ldg(scales(kv, slot, kh, value, i * 8));
        return r;
    }
    static __device__ __forceinline__ Block block(const unsigned char* kv, int slot, int kh,
                                                  bool value, int i) {
        Block r;
        r.code = __ldg(reinterpret_cast<const uint2*>(codes(kv, slot, kh, value, i * 16)));
        r.sc = __ldg(scales(kv, slot, kh, value, i * 16));
        return r;
    }

    static __device__ __forceinline__ float amax(const Quad& q) {
        return 6.0f * q4_nvfp4::scale(q.sc);
    }
    static __device__ __forceinline__ float amax(const Block& b) {
        return 6.0f * q4_nvfp4::scale(b.sc);
    }

    // The eight magnitudes of one scale block, already requantized to int8.
    struct Table { unsigned lo, hi; };
    static __device__ __forceinline__ Table table(unsigned sc, float inv) {
        const float r = q4_nvfp4::scale(sc) * inv;
        Table t;
        t.lo = static_cast<unsigned>(pack4_i8(0, magic_mul_round(0.5f, r),
                                              magic_mul_round(1.0f, r),
                                              magic_mul_round(1.5f, r)));
        t.hi = static_cast<unsigned>(pack4_i8(magic_mul_round(2.0f, r), magic_mul_round(3.0f, r),
                                              magic_mul_round(4.0f, r),
                                              magic_mul_round(6.0f, r)));
        return t;
    }
    // Four sign-magnitude nibbles (low 16 bits of `code`) -> four int8. Nibbles
    // are PRMT selectors as they stand; the negation is bytewise, with the carry
    // out of a negated zero suppressed.
    static __device__ __forceinline__ unsigned lookup(const Table& t, unsigned code) {
        const unsigned mag = __byte_perm(t.lo, t.hi, code & 0x7777u);
        const unsigned sign = code & 0x8888u;
        const unsigned neg = prmt_b32(0x00008000u, 0u, sign | (sign >> 3));
        const unsigned x = mag ^ neg;
        return ((x & 0x7f7f7f7fu) + (neg & 0x01010101u)) ^ (x & 0x80808080u);
    }

    static __device__ __forceinline__ int pack(const Quad& q, float inv) {
        return static_cast<int>(lookup(table(q.sc, inv), q.code));
    }
    static __device__ __forceinline__ int4 pack(const Block& b, float inv) {
        const Table t = table(b.sc, inv);
        return make_int4(static_cast<int>(lookup(t, b.code.x)),
                         static_cast<int>(lookup(t, b.code.x >> 16)),
                         static_cast<int>(lookup(t, b.code.y)),
                         static_cast<int>(lookup(t, b.code.y >> 16)));
    }
    static __device__ __forceinline__ void pack_keys(const Quad (&v)[4], float inv,
                                                     int (&r)[4]) {
        unsigned w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = lookup(table(v[k].sc, inv), v[k].code);
        transpose4(w, r);
    }
    static __device__ __forceinline__ void pack_keys(const Oct (&v)[4], float inv,
                                                     int (&lo)[4], int (&hi)[4]) {
        unsigned a[4], b[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const Table t = table(v[k].sc, inv);
            a[k] = lookup(t, v[k].code);
            b[k] = lookup(t, v[k].code >> 16);
        }
        transpose4(a, lo);
        transpose4(b, hi);
    }

    // As the FP16 form, but the scale bytes alone carry the maximum: the four
    // lanes of a block split the warp's 16 keys, two scale bytes per key.
    static __device__ __forceinline__ float tile_vmax(const unsigned char* kv, int t0, int last,
                                                      int kh, int warp, int lane) {
        float m = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int slot = min(t0 + warp * 16 + i * 4 + (lane & 3), last);
            const unsigned two = __ldg(reinterpret_cast<const unsigned short*>(
                scales(kv, slot, kh, true, (lane >> 2) * 32)));
            m = fmaxf(m, fmaxf(q4_nvfp4::scale(two & 255u), q4_nvfp4::scale(two >> 8)));
        }
        return lane_max<2>(6.0f * m);
    }
};

// One step of a butterfly reduce-scatter: each lane keeps the half of d[] whose
// key index matches its own HALF bit and hands the other half to its partner.
template <int HALF>
__device__ __forceinline__ void scatter_sum(int (&d)[16], int lane) {
    const bool upper = (lane & HALF) != 0;
#pragma unroll
    for (int i = 0; i < HALF; ++i) {
        const int keep = upper ? d[i + HALF] : d[i];
        const int send = upper ? d[i] : d[i + HALF];
        d[i] = keep + __shfl_xor_sync(0xffffffffu, send, HALF);
    }
}

// Folds one tile's softmax into the running (max, mass) state. Exactly one of
// the old state and the new tile is scaled down, so one ex2 serves both.
struct Merge { float corr, wt; };
__device__ __forceinline__ Merge merge_tile(float& m, float tile_m) {
    const float delta = tile_m - m;
    const float e = ex2_approx(-fabsf(delta));
    const bool up = delta > 0.0f;
    Merge r;
    r.corr = up ? e : 1.0f;
    r.wt = up ? 1.0f : e;
    m = up ? tile_m : m;
    return r;
}

// round((255 p - u) * 254): what the u8 weight `u` (kMagicI-biased) left behind.
__device__ __forceinline__ int residual_i8(float p, int u) {
    return magic_mul_round(fmaf(p, 255.0f, -magic_i2f(u)), kResidualScale);
}

}  // namespace q4_dp4a

// ---------------------------------------------------------------------------
// Dense causal prefill. One block owns a kv head and two query rows: 16 queries
// read one staged tile of 64 keys, K first and then V in the same buffer.
//
//   warp w   queries (row r0 + (w >> 1), q heads (w & 1) * 4 .. + 3)
//   lane     QxK^T: keys 2*lane, 2*lane+1     PxV: channels 8*lane .. 8*lane+7
//
// Shared: 4096 (Q) + 16896 (K/V) + 1024 (P) + 256 + 128 = 22400 B.
// ---------------------------------------------------------------------------
template <bool NVFP4>
__global__ void __launch_bounds__(128, 3) q4_attn_dp4a_dense_kernel(
    const unsigned char* __restrict__ kv, const float* __restrict__ q,
    const float* __restrict__ gate, float* __restrict__ out, int pos0, int dense, int slots) {
    using namespace q4_dp4a;
    using C = Cell<NVFP4>;
    constexpr int BN = 64;
    constexpr int WORDS = DH / 4;
    // Each lane stores one K word per row, so a 64-word pitch would put a whole
    // warp on one bank. 66 spreads it over 16 and keeps the int2 loads aligned.
    constexpr int K_PITCH = BN + 2;

    __shared__ __align__(16) int s_q[WORDS * 16];
    __shared__ __align__(16) int s_kv[WORDS * K_PITCH];
    __shared__ __align__(16) int s_p[4 * (BN / 4) * 4];
    __shared__ __align__(16) float s_ksc[BN];
    __shared__ __align__(16) float s_vmax[8 * 4];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int kh = blockIdx.y;
    const int r0 = blockIdx.x * 2;
    // An odd last row is computed twice and written once.
    const int row_raw = r0 + (warp >> 1);
    const int row = min(row_raw, dense - 1);
    const int q_end = min(pos0 + row + 1, slots);
    const int max_end = min(pos0 + min(r0 + 1, dense - 1) + 1, slots);
    const int h0 = kh * GQA + (warp & 1) * 4;

    float qs[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float4* src = reinterpret_cast<const float4*>(q + row * ROW_ELEMS + (h0 + r) * DH +
                                                            lane * 8);
        const float4 a = __ldg(src);
        const float4 b = __ldg(src + 1);
        const float amax = lane_max<16>(fmaxf(amax4(a), amax4(b)));
        const float inv = quant_inv(amax);
        s_q[(lane * 2) * 16 + warp * 4 + r] = quant_f4(a, inv);
        s_q[(lane * 2 + 1) * 16 + warp * 4 + r] = quant_f4(b, inv);
        qs[r] = amax * (kInv127 * kScale * kLog2E);
    }

    float O[4][8];
    float m[4];
    float l[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        m[r] = kMasked;
        l[r] = 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) O[r][d] = 0.0f;
    }

    for (int t0 = 0; t0 < max_end; t0 += BN) {
        // Phase A: 16 keys of K per warp, and this warp's share of the V maxima.
        // Keys past the end reload the last live cell; the causal mask drops them.
#pragma unroll 1
        for (int b = 0; b < 16; b += 4) {
            typename C::Quad lo[4], hi[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int slot = min(t0 + warp * 16 + b + i, max_end - 1);
                lo[i] = C::quad(kv, slot, kh, false, lane);
                hi[i] = C::quad(kv, slot, kh, false, lane + 32);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float amax = lane_max<16>(fmaxf(C::amax(lo[i]), C::amax(hi[i])));
                const float inv = quant_inv(amax);
                const int key = warp * 16 + b + i;
                s_kv[lane * K_PITCH + key] = C::pack(lo[i], inv);
                s_kv[(lane + 32) * K_PITCH + key] = C::pack(hi[i], inv);
                if (lane == 0) s_ksc[key] = amax * kInv127;
            }
        }
        const float warp_vmax = C::tile_vmax(kv, t0, max_end - 1, kh, warp, lane);
        if ((lane & 3) == 0) s_vmax[(lane >> 2) * 4 + warp] = warp_vmax;
        __syncthreads();

        // Phase B: Q x K^T, then the tile softmax of each query.
        int dot[4][2];
#pragma unroll
        for (int r = 0; r < 4; ++r) dot[r][0] = dot[r][1] = kMagicI;
#pragma unroll 8
        for (int w = 0; w < WORDS; ++w) {
            const int4 q4 = *reinterpret_cast<const int4*>(&s_q[w * 16 + warp * 4]);
            const int2 k2 = *reinterpret_cast<const int2*>(&s_kv[w * K_PITCH + lane * 2]);
            const int qw[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                dot[r][0] = dp4a_s32(qw[r], k2.x, dot[r][0]);
                dot[r][1] = dp4a_s32(qw[r], k2.y, dot[r][1]);
            }
        }

        const float2 k_sc = *reinterpret_cast<const float2*>(&s_ksc[lane * 2]);
        const bool live0 = t0 + lane * 2 < q_end;
        const bool live1 = t0 + lane * 2 + 1 < q_end;
        const int half_shift = (lane & 1) * 16;
        float corr[4], psc[4];
        unsigned p_hi[4], p_lo[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float s0 =
                live0 ? finite_or_masked(magic_i2f(dot[r][0]) * (qs[r] * k_sc.x)) : kMasked;
            const float s1 =
                live1 ? finite_or_masked(magic_i2f(dot[r][1]) * (qs[r] * k_sc.y)) : kMasked;
            const float tile_m = lane_max<16>(fmaxf(s0, s1));
            const float p0 = s0 > kMasked ? ex2_approx(s0 - tile_m) : 0.0f;
            const float p1 = s1 > kMasked ? ex2_approx(s1 - tile_m) : 0.0f;
            const int u0 = magic_mul_round(p0, 255.0f);
            const int u1 = magic_mul_round(p1, 255.0f);
            const unsigned two = (static_cast<unsigned>(u0) & 255u) |
                                 ((static_cast<unsigned>(u1) & 255u) << 8);
            const float sum_f = lane_sum<16>(p0 + p1);
            const int sum_u = lane_sum_int<16>(static_cast<int>(dp4a_u32(two, 0x01010101u, 0u)));
            const float sum_q = magic_i2f(sum_u + kMagicI);
            const bool need_lo = fabsf(sum_f - sum_q * kInv255) > kResidualTol * sum_f;

            const Merge g = merge_tile(m[r], tile_m);
            corr[r] = g.corr;
            psc[r] = g.wt * kInv255;
            l[r] = fmaf(l[r], g.corr, need_lo ? g.wt * sum_f : psc[r] * sum_q);

            // Lanes 2g and 2g+1 hold the two halves of key quad g.
            const unsigned hi_half = two << half_shift;
            p_hi[r] = hi_half | __shfl_xor_sync(0xffffffffu, hi_half, 1);
            p_lo[r] = 0u;
            if (need_lo) {
                const unsigned res = (static_cast<unsigned>(residual_i8(p0, u0)) & 255u) |
                                     ((static_cast<unsigned>(residual_i8(p1, u1)) & 255u) << 8);
                const unsigned lo_half = res << half_shift;
                p_lo[r] = lo_half | __shfl_xor_sync(0xffffffffu, lo_half, 1);
            }
        }
        // s_p rows are private to a warp, so only this warp's own order matters.
        int4* const p_out = reinterpret_cast<int4*>(&s_p[warp * BN + (lane >> 1) * 4]);
        if ((lane & 1) == 0) {
            *p_out = make_int4(static_cast<int>(p_hi[0]), static_cast<int>(p_hi[1]),
                               static_cast<int>(p_hi[2]), static_cast<int>(p_hi[3]));
        }

        // Phase B2: K is spent; restage the buffer as V, key quads by channel.
        const float vmax = max4(*reinterpret_cast<const float4*>(&s_vmax[(lane >> 2) * 4]));
        const float v_inv = quant_inv(vmax);
        const float v_sc = vmax * kInv127;
        __syncthreads();
#pragma unroll 1
        for (int i = 0; i < 4; ++i) {
            const int g = warp * 4 + i;
            typename C::Oct v[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                v[k] = C::oct(kv, min(t0 + g * 4 + k, max_end - 1), kh, true, lane);
            }
            int a[4], b[4];
            C::pack_keys(v, v_inv, a, b);
            int4* const dst = reinterpret_cast<int4*>(&s_kv[g * DH + lane * 8]);
            dst[0] = make_int4(a[0], a[1], a[2], a[3]);
            dst[1] = make_int4(b[0], b[1], b[2], b[3]);
        }
        __syncthreads();

        // Phase C: P x V, plus the residual pass when some query asked for it.
        {
            int acc[4][8];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int d = 0; d < 8; ++d) acc[r][d] = kMagicI;
#pragma unroll 4
            for (int g = 0; g < BN / 4; ++g) {
                const int4 p = *reinterpret_cast<const int4*>(&s_p[warp * BN + g * 4]);
                const int4* src = reinterpret_cast<const int4*>(&s_kv[g * DH + lane * 8]);
                const int4 a = src[0];
                const int4 b = src[1];
                const int pw[4] = {p.x, p.y, p.z, p.w};
                const int vw[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        acc[r][d] = dp4a_u8s8(static_cast<unsigned>(pw[r]), vw[d], acc[r][d]);
                    }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float sc = psc[r] * v_sc;
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    O[r][d] = fmaf(magic_i2f(acc[r][d]), sc, O[r][d] * corr[r]);
                }
            }
        }
        if (__any_sync(0xffffffffu, (p_lo[0] | p_lo[1] | p_lo[2] | p_lo[3]) != 0u)) {
            __syncwarp();
            if ((lane & 1) == 0) {
                *p_out = make_int4(static_cast<int>(p_lo[0]), static_cast<int>(p_lo[1]),
                                   static_cast<int>(p_lo[2]), static_cast<int>(p_lo[3]));
            }
            __syncwarp();
            int acc[4][8];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int d = 0; d < 8; ++d) acc[r][d] = kMagicI;
#pragma unroll 4
            for (int g = 0; g < BN / 4; ++g) {
                const int4 p = *reinterpret_cast<const int4*>(&s_p[warp * BN + g * 4]);
                const int4* src = reinterpret_cast<const int4*>(&s_kv[g * DH + lane * 8]);
                const int4 a = src[0];
                const int4 b = src[1];
                const int pw[4] = {p.x, p.y, p.z, p.w};
                const int vw[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int d = 0; d < 8; ++d) acc[r][d] = dp4a_s32(pw[r], vw[d], acc[r][d]);
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float sc = psc[r] * (v_sc * (1.0f / kResidualScale));
#pragma unroll
                for (int d = 0; d < 8; ++d) O[r][d] = fmaf(magic_i2f(acc[r][d]), sc, O[r][d]);
            }
        }
        __syncthreads();
    }

    if (row_raw >= dense) return;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int at = row * ROW_ELEMS + (h0 + r) * DH + lane * 8;
        // `gate` already holds sigmoid(gate): qk_prep wrote it.
        const float4* g = reinterpret_cast<const float4*>(gate + at);
        const float4 g0 = __ldg(g);
        const float4 g1 = __ldg(g + 1);
        const float inv_l = l[r] > 0.0f ? rcp_approx(l[r]) : 0.0f;
        float4* const dst = reinterpret_cast<float4*>(out + at);
        dst[0] = make_float4(O[r][0] * inv_l * g0.x, O[r][1] * inv_l * g0.y,
                             O[r][2] * inv_l * g0.z, O[r][3] * inv_l * g0.w);
        dst[1] = make_float4(O[r][4] * inv_l * g1.x, O[r][5] * inv_l * g1.y,
                             O[r][6] * inv_l * g1.z, O[r][7] * inv_l * g1.w);
    }
}

// ---------------------------------------------------------------------------
// Sparse QSA rows. One block owns (row, kv head); warp w is q head kh * 8 + w and
// a lane owns channels 8*lane .. 8*lane+7. All 256 threads stage a tile of 16
// listed cells:
//
//   K  key tid >> 4, channels 16 * (tid & 15) .. + 15 (one NVFP4 scale block)
//   V  key quad tid >> 6, channels 4 * (tid & 63) .. + 3
//
// so both planes are written as whole int4s without bank conflicts, and a thread
// needs only the four ids of its own key quad.
//
// Two blocks per SM, not four: the 64-register cap of (256, 4) spills on sm_61.
// ---------------------------------------------------------------------------
template <bool NVFP4>
__global__ void __launch_bounds__(256, 2) q4_attn_dp4a_sparse_kernel(
    const unsigned char* __restrict__ kv, const int* __restrict__ ids,
    const int* __restrict__ counts, const float* __restrict__ q, const float* __restrict__ gate,
    float* __restrict__ out, int pos0, int slots) {
    using namespace q4_dp4a;
    using C = Cell<NVFP4>;
    constexpr int TILE = 16;
    constexpr int WORDS = DH / 4;

    __shared__ __align__(16) int s_k[TILE * WORDS];
    __shared__ __align__(16) int s_v[(TILE / 4) * DH];
    __shared__ float s_ksc[TILE];
    __shared__ int s_valid[TILE];
    __shared__ __align__(16) float s_vmax[8 * 4];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int row = blockIdx.x;
    const int kh = blockIdx.y;
    const int h = kh * GQA + (tid >> 5);
    const int quad = tid >> 6;
    const int v_at = tid & 63;
    const int k_key = tid >> 4;
    const int k_blk = tid & 15;

    // Slab slots are placement, not position, so only an FP16 list is causal here.
    const int end_limit = NVFP4 ? slots : min(pos0 + row + 1, slots);
    const int T = max(0, min(counts[row], ID_STRIDE));
    const int* ids_row = ids + row * ID_STRIDE;
    const int at = row * ROW_ELEMS + h * DH + lane * 8;

    const float4* q_src = reinterpret_cast<const float4*>(q + at);
    const float4 q_a = __ldg(q_src);
    const float4 q_b = __ldg(q_src + 1);
    const float q_amax = lane_max<16>(fmaxf(amax4(q_a), amax4(q_b)));
    const float q_inv = quant_inv(q_amax);
    const int q0 = quant_f4(q_a, q_inv);
    const int q1 = quant_f4(q_b, q_inv);
    const float qs = q_amax * (kInv127 * kScale * kLog2E);

    float O[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) O[d] = 0.0f;
    float m = kMasked;
    float l = 0.0f;

    // The four slots of this thread's key quad, -1 where nothing is attended.
    const auto fetch = [&](int j) -> int4 {
        int4 r = make_int4(-1, -1, -1, -1);
        if (j < T) {
            const int4 v = __ldg(reinterpret_cast<const int4*>(ids_row + j));
            const auto keep = [&](int slot, int i) -> int {
                return j + i < T && slot >= 0 && slot < end_limit ? slot : -1;
            };
            r = make_int4(keep(v.x, 0), keep(v.y, 1), keep(v.z, 2), keep(v.w, 3));
        }
        return r;
    };

    int4 cur = fetch(quad * 4);
    for (int j0 = 0; j0 < T; j0 += TILE) {
        // Next tile's ids travel with this tile's cells: one round trip, not two.
        const int4 next = fetch(j0 + TILE + quad * 4);

        // A hole loads cell 0 to keep the loads unconditional. It cannot leak: its
        // score is masked, and it is kept out of the V maxima.
        const int i = k_key & 3;
        const int k_slot = i < 2 ? (i == 0 ? cur.x : cur.y) : (i == 2 ? cur.z : cur.w);
        const typename C::Block kb = C::block(kv, max(k_slot, 0), kh, false, k_blk);
        const int v_slot[4] = {cur.x, cur.y, cur.z, cur.w};
        typename C::Quad vq[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) vq[k] = C::quad(kv, max(v_slot[k], 0), kh, true, v_at);

        const float k_amax = lane_max<8>(C::amax(kb));
        *reinterpret_cast<int4*>(&s_k[k_key * WORDS + k_blk * 4]) =
            C::pack(kb, quant_inv(k_amax));
        if (k_blk == 0) {
            s_ksc[k_key] = k_amax * kInv127;
            s_valid[k_key] = k_slot >= 0;
        }
        float v_amax = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v_amax = fmaxf(v_amax, v_slot[k] >= 0 ? C::amax(vq[k]) : 0.0f);
        }
        v_amax = lane_max<4>(v_amax);
        if ((tid & 7) == 0) s_vmax[(v_at >> 3) * 4 + quad] = v_amax;
        __syncthreads();

        const float load_vmax = max4(*reinterpret_cast<const float4*>(&s_vmax[(v_at >> 3) * 4]));
        const float v_sc =
            max4(*reinterpret_cast<const float4*>(&s_vmax[(lane >> 2) * 4])) * kInv127;
        int vw[4];
        C::pack_keys(vq, quant_inv(load_vmax), vw);
        *reinterpret_cast<int4*>(&s_v[quad * DH + v_at * 4]) =
            make_int4(vw[0], vw[1], vw[2], vw[3]);
        __syncthreads();

        // Q x K^T: 16 partial dots per lane, reduce-scattered so lane k (and its
        // twin k + 16) ends with the whole dot of key k.
        int dot[TILE];
#pragma unroll
        for (int k = 0; k < TILE; ++k) {
            const int2 kw = *reinterpret_cast<const int2*>(&s_k[k * WORDS + lane * 2]);
            dot[k] = dp4a_s32(q1, kw.y, dp4a_s32(q0, kw.x, 0));
        }
        scatter_sum<8>(dot, lane);
        scatter_sum<4>(dot, lane);
        scatter_sum<2>(dot, lane);
        scatter_sum<1>(dot, lane);
        const int full = dot[0] + __shfl_xor_sync(0xffffffffu, dot[0], 16);
        const int key = lane & 15;
        const float s = s_valid[key]
            ? finite_or_masked(magic_i2f(full + kMagicI) * (qs * s_ksc[key])) : kMasked;
        const float tile_m = lane_max<8>(s);

        if (tile_m > kMasked) {
            const float p = s > kMasked ? ex2_approx(s - tile_m) : 0.0f;
            const int u = magic_mul_round(p, 255.0f);
            const float sum_f = lane_sum<8>(p);

            // Lanes 4g .. 4g+3 merge their bytes into key quad g, then every lane
            // collects all four quads.
            const int byte_shift = (key & 3) * 8;
            unsigned pw = (static_cast<unsigned>(u) & 255u) << byte_shift;
            pw |= __shfl_xor_sync(0xffffffffu, pw, 1);
            pw |= __shfl_xor_sync(0xffffffffu, pw, 2);
            unsigned p_hi[4];
            unsigned sum_u = 0u;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                p_hi[g] = __shfl_sync(0xffffffffu, pw, g * 4);
                sum_u = dp4a_u32(p_hi[g], 0x01010101u, sum_u);
            }
            const float sum_q = magic_i2f(static_cast<int>(sum_u) + kMagicI);
            const bool need_lo = fabsf(sum_f - sum_q * kInv255) > kResidualTol * sum_f;

            const Merge w = merge_tile(m, tile_m);
            const float psc = w.wt * kInv255;
            l = fmaf(l, w.corr, need_lo ? w.wt * sum_f : psc * sum_q);

            {
                int acc[8];
#pragma unroll
                for (int d = 0; d < 8; ++d) acc[d] = kMagicI;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int4* src = reinterpret_cast<const int4*>(&s_v[g * DH + lane * 8]);
                    const int4 a = src[0];
                    const int4 b = src[1];
                    const int v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                    for (int d = 0; d < 8; ++d) acc[d] = dp4a_u8s8(p_hi[g], v[d], acc[d]);
                }
                const float sc = psc * v_sc;
#pragma unroll
                for (int d = 0; d < 8; ++d) O[d] = fmaf(magic_i2f(acc[d]), sc, O[d] * w.corr);
            }
            if (need_lo) {
                unsigned rw = (static_cast<unsigned>(residual_i8(p, u)) & 255u) << byte_shift;
                rw |= __shfl_xor_sync(0xffffffffu, rw, 1);
                rw |= __shfl_xor_sync(0xffffffffu, rw, 2);
                int acc[8];
#pragma unroll
                for (int d = 0; d < 8; ++d) acc[d] = kMagicI;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int p_lo = static_cast<int>(__shfl_sync(0xffffffffu, rw, g * 4));
                    const int4* src = reinterpret_cast<const int4*>(&s_v[g * DH + lane * 8]);
                    const int4 a = src[0];
                    const int4 b = src[1];
                    const int v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                    for (int d = 0; d < 8; ++d) acc[d] = dp4a_s32(p_lo, v[d], acc[d]);
                }
                const float sc = psc * (v_sc * (1.0f / kResidualScale));
#pragma unroll
                for (int d = 0; d < 8; ++d) O[d] = fmaf(magic_i2f(acc[d]), sc, O[d]);
            }
        }
        __syncthreads();
        cur = next;
    }

    // `gate` already holds sigmoid(gate): qk_prep wrote it.
    const float4* g = reinterpret_cast<const float4*>(gate + at);
    const float4 g0 = __ldg(g);
    const float4 g1 = __ldg(g + 1);
    const float inv_l = l > 0.0f ? rcp_approx(l) : 0.0f;
    float4* const dst = reinterpret_cast<float4*>(out + at);
    dst[0] = make_float4(O[0] * inv_l * g0.x, O[1] * inv_l * g0.y, O[2] * inv_l * g0.z,
                         O[3] * inv_l * g0.w);
    dst[1] = make_float4(O[4] * inv_l * g1.x, O[5] * inv_l * g1.y, O[6] * inv_l * g1.z,
                         O[7] * inv_l * g1.w);
}

template <bool NVFP4>
static void q4_attn_dp4a_launch(const void* kv, const int* ids, const int* counts, const float* q,
                                const float* gate, float* out, int pos0, int dense, int rows,
                                int slots, void* stream) {
    const unsigned char* cells = static_cast<const unsigned char*>(kv);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (dense > 0) {
        q4_attn_dp4a_dense_kernel<NVFP4><<<dim3((dense + 1) / 2, q4_dp4a::N_KVH), 128, 0, st>>>(
            cells, q, gate, out, pos0, dense, slots);
    }
    const int sparse = rows - dense;
    if (sparse > 0) {
        const size_t skip = static_cast<size_t>(dense) * q4_dp4a::ROW_ELEMS;
        q4_attn_dp4a_sparse_kernel<NVFP4><<<dim3(sparse, q4_dp4a::N_KVH), 256, 0, st>>>(
            cells, ids + static_cast<size_t>(dense) * q4_dp4a::ID_STRIDE, counts + dense, q + skip,
            gate + skip, out + skip, pos0 + dense, slots);
    }
}

extern "C" {

void inkwell_qwen4_attn_dp4a_nvfp4_rows(const void* slab, const int* ids, const int* counts,
                                        const float* q, const float* gate, float* out, int pos0,
                                        int dense, int rows, int slots, void* stream) {
    q4_attn_dp4a_launch<true>(slab, ids, counts, q, gate, out, pos0, dense, rows, slots, stream);
}

void inkwell_qwen4_attn_dp4a_fp16_rows(const void* kv, const int* ids, const int* counts,
                                       const float* q, const float* gate, float* out, int pos0,
                                       int dense, int rows, int slots, void* stream) {
    q4_attn_dp4a_launch<false>(kv, ids, counts, q, gate, out, pos0, dense, rows, slots, stream);
}

}  // extern "C"
