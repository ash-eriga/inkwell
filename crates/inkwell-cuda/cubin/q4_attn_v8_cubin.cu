// Qwen4 PascalAttention v8 nvcc module (sm_61):
//   1. Dense causal prefill (FP16 flat KV & 576-byte NVFP4 slab):
//      PackV5<256> prepack + 2-slot KV Ring (BM=32 = 4 rows x 8 GQA, BN=256,
//      HEAD_DIM=256, 128 threads, MIN_BLOCKS=2, 48 KiB SharedV6Ring, 0 spills),
//      conditional 16-bit P_lo sink residual, fused `* gate` epilogue.
//   2. NVFP4 decode (M=1) & MTP verify (M=2..8):
//      2x2 Q+D Quad-Split __dp4a + conditional P_lo sink residual (256 threads,
//      MIN_BLOCKS=4, 0 spills) over Inkwell's 576-byte NVFP4 slab with explicit
//      slot_ids[rows * 2056], counts[rows], Split-K combine, fused `* gate`.
//
// Compiled WITHOUT --use_fast_math. Fail-closed: returns 0 if unavailable or
// when INKWELL_NO_Q4_ATTN_V8=1 so callers fall back to TASK-96 / FP32 kernels.

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>

namespace q4v8 {

static constexpr int HEAD_DIM = 256;
static constexpr int N_HEAD = 16;
static constexpr int N_HEAD_KV = 2;
static constexpr int GQA = 8;
static constexpr int ROW_ELEMS = N_HEAD * HEAD_DIM; // 4096
static constexpr int ID_STRIDE = 2056;
static constexpr int NVFP4_CELL_BYTES = 576;
static constexpr int FP16_CELL_BYTES = 2048;
static constexpr float ATTN_SCALE = 0.0625f;

static constexpr float kLog2E = 1.4426950408889634f;
static constexpr float kLn2 = 0.6931471805599453f;
static constexpr float kLog2_255 = 7.994353437f;
static constexpr int kMagicI = 0x4B400000;
static constexpr float kMagicF = 12582912.0f;
static constexpr float kResidualScale = 510.0f;
static constexpr float kRefHeadroom = 32.0f;

// ----------------------------------------------------------------------------
// Device numeric & sm_61 instruction helpers
// ----------------------------------------------------------------------------

__device__ __forceinline__ int dp4a_s32(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    int sum = c;
    for (int i = 0; i < 4; ++i)
        sum += static_cast<int>(static_cast<int8_t>((a >> (8 * i)) & 0xFF)) *
               static_cast<int>(static_cast<int8_t>((b >> (8 * i)) & 0xFF));
    return sum;
#endif
}

__device__ __forceinline__ uint32_t dp4a_u32(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    uint32_t sum = c;
    for (int i = 0; i < 4; ++i)
        sum += ((a >> (8 * i)) & 0xFFu) * ((b >> (8 * i)) & 0xFFu);
    return sum;
#endif
}

__device__ __forceinline__ int dp4a_u8s8(uint32_t a_u8, int b_s8, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    int d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a_u8), "r"(b_s8), "r"(c));
    return d;
#else
    int sum = c;
    for (int i = 0; i < 4; ++i)
        sum += static_cast<int>((a_u8 >> (8 * i)) & 0xFFu) *
               static_cast<int>(static_cast<int8_t>((b_s8 >> (8 * i)) & 0xFF));
    return sum;
#endif
}

__device__ __forceinline__ float ex2_approx(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 200)
    float res;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(res) : "f"(x));
    return res;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float fadd_strict(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 200)
    float res;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(res) : "f"(a), "f"(b));
    return res;
#else
    return a + b;
#endif
}

__device__ __forceinline__ float magic_i2f(int biased) {
    return fadd_strict(__int_as_float(biased), -kMagicF);
}

__device__ __forceinline__ int magic_mul_round(float a, float b) {
    return __float_as_int(fmaf(a, b, kMagicF));
}

__device__ __forceinline__ int pack4_i8(int a, int b, int c, int d) {
    uint32_t ab = __byte_perm(static_cast<uint32_t>(a), static_cast<uint32_t>(b), 0x0040u);
    uint32_t cd = __byte_perm(static_cast<uint32_t>(c), static_cast<uint32_t>(d), 0x0040u);
    return static_cast<int>(__byte_perm(ab, cd, 0x5410u));
}

__device__ __forceinline__ void transpose_4x4_bytes(
    int v0, int v1, int v2, int v3,
    int& vt0, int& vt1, int& vt2, int& vt3) {
    int t0 = static_cast<int>(__byte_perm(static_cast<uint32_t>(v0), static_cast<uint32_t>(v1), 0x5140u));
    int t1 = static_cast<int>(__byte_perm(static_cast<uint32_t>(v2), static_cast<uint32_t>(v3), 0x5140u));
    int t2 = static_cast<int>(__byte_perm(static_cast<uint32_t>(v0), static_cast<uint32_t>(v1), 0x7362u));
    int t3 = static_cast<int>(__byte_perm(static_cast<uint32_t>(v2), static_cast<uint32_t>(v3), 0x7362u));
    vt0 = static_cast<int>(__byte_perm(static_cast<uint32_t>(t0), static_cast<uint32_t>(t1), 0x5410u));
    vt1 = static_cast<int>(__byte_perm(static_cast<uint32_t>(t0), static_cast<uint32_t>(t1), 0x7632u));
    vt2 = static_cast<int>(__byte_perm(static_cast<uint32_t>(t2), static_cast<uint32_t>(t3), 0x5410u));
    vt3 = static_cast<int>(__byte_perm(static_cast<uint32_t>(t2), static_cast<uint32_t>(t3), 0x7632u));
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float2 half2_to_float2(uint32_t w) {
    __half2_raw pair;
    pair.x = static_cast<unsigned short>(w);
    pair.y = static_cast<unsigned short>(w >> 16);
    return __half22float2(__half2(pair));
}

__device__ __forceinline__ uint32_t half_amax(uint32_t m, uint32_t w) {
    const uint32_t lo = w & 0x7FFFu;
    const uint32_t hi = (w >> 16) & 0x7FFFu;
    m = m > lo ? m : lo;
    return m > hi ? m : hi;
}

// Branchless UE4M3FN decode matching qwen4_nvfp4::scale (codes >= 127 -> 0.f).
__device__ __forceinline__ float ue4m3_q4(uint32_t code) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 200)
    const uint32_t u = code & 0xFFu;
    const uint32_t m = (u < 127u) ? u : 0u;
    const float tiny = __uint_as_float(m << 20);
    float x;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(x) : "f"(tiny), "f"(1.329227995784916e+36f));
    return x;
#else
    const uint32_t u = code & 0xFFu;
    if (u == 0u || u >= 127u) return 0.0f;
    const uint32_t exp = (u >> 3) & 0xFu;
    const uint32_t mant = u & 7u;
    if (exp == 0u) return static_cast<float>(mant) * (1.0f / 512.0f);
    return __uint_as_float(((exp + 120u) << 23) | (mant << 20));
#endif
}

struct E2M1Lut { uint32_t lo, hi; };

__device__ __forceinline__ uint32_t lut_or_zero_v4(const E2M1Lut& lut, uint32_t sel) {
    uint32_t r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 200)
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lut.lo), "r"(lut.hi), "r"(sel));
#else
    r = 0u;
    for (int i = 0; i < 4; ++i) {
        const uint32_t n = (sel >> (4 * i)) & 0xFu;
        const uint32_t b = (((n & 4u) ? lut.hi : lut.lo) >> (8u * (n & 3u))) & 0xFFu;
        if (n < 8u) r |= b << (8 * i);
    }
#endif
    return r;
}

// Interleaved nibble decode matching qwen4_nvfp4:
//   raw byte 0 low/high -> dim 0, 1; byte 1 low/high -> dim 2, 3; etc.
__device__ __forceinline__ void lookup_e2m1_v4(uint32_t raw, const E2M1Lut& lut, int& b01, int& b23) {
    constexpr uint32_t BIAS = 0x80808080u;
    const uint32_t inv = raw ^ 0x88888888u;
    b01 = static_cast<int>(((lut_or_zero_v4(lut, raw) + BIAS) - lut_or_zero_v4(lut, inv)) ^ BIAS);
    b23 = static_cast<int>(((lut_or_zero_v4(lut, raw >> 16) + BIAS) - lut_or_zero_v4(lut, inv >> 16)) ^ BIAS);
}

// Decode 8 interleaved E2M1 nibbles to exact signed int8 = 2 * E2M1 in channel order.
__device__ __forceinline__ void unpack_e2m1_x2_8(uint32_t raw, int& b01, int& b23) {
    const E2M1Lut lut = {0x03020100u, 0x0C080604u};
    lookup_e2m1_v4(raw, lut, b01, b23);
}

__device__ __forceinline__ E2M1Lut make_e2m1_lut_v4(uint32_t m) {
    constexpr uint32_t RND = 0x00800080u;
    const uint32_t m12 = m + (m << 17);
    const uint32_t e02 = (m << 17) + RND;
    const uint32_t e13 = e02 + (m + (m << 16));
    const uint32_t e48 = (m12 << 2) + RND;
    const uint32_t e6c = e48 + (m12 << 1);
    E2M1Lut lut;
    lut.lo = __byte_perm(e02, e13, 0x7351u);
    lut.hi = __byte_perm(e48, e6c, 0x7351u);
    return lut;
}

__device__ __forceinline__ void lane_fence_v6() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    asm volatile("" : : : "memory");
#else
    __syncwarp();
#endif
}

__device__ __forceinline__ int pin_v6(int x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 200)
    int r;
    asm volatile("mov.b32 %0, %1;" : "=r"(r) : "r"(x));
    return r;
#else
    return x;
#endif
}

__device__ __forceinline__ int4 lds_quad_v5(const int* p) {
    return *reinterpret_cast<const int4*>(p);
}

__device__ __forceinline__ void lds_float4_v6(const int* p, float (&v)[4]) {
    const float4 q = *reinterpret_cast<const float4*>(p);
    v[0] = q.x; v[1] = q.y; v[2] = q.z; v[3] = q.w;
}

__device__ __forceinline__ void lds_float8_v5(const float* p, float (&v)[8]) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

__device__ __forceinline__ int masked_score_v5() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 200)
    int x;
    asm volatile("mov.b32 %0, 0xFF7FFFFF;" : "=r"(x));
    return x;
#else
    return __float_as_int(-FLT_MAX);
#endif
}

// ============================================================================
// PART 1: PackV5<256> + Prepack Kernels + 2-Slot KV Ring Kernel
// ============================================================================

struct PackV5_256 {
    static constexpr int NTHREADS   = 128;
    static constexpr int BN         = 256;
    static constexpr int K_PHASES   = 2;
    static constexpr int K_PH_WORDS = 32;
    static constexpr int K_WORDS    = 8192;
    static constexpr int V_PH_TOKS  = 64;
    static constexpr int V_PHASES   = 4;
    static constexpr int V_GRPS     = 16;
    static constexpr int V_WORDS    = 4096;
    static constexpr int KV_WORDS   = 16384;
    static constexpr int V_SC_WORDS = 64;
    static constexpr int K_IMG      = BN + V_SC_WORDS; // 320
    static constexpr int V_IMG      = K_IMG + KV_WORDS; // 16704
    static constexpr int TILE_WORDS = V_IMG + KV_WORDS; // 33088
};

template <int N>
__device__ __forceinline__ void copy_in_quads_v5(int* dst_tid, const int* src_tid) {
    constexpr int CHUNK = 4;
    int4* const d = reinterpret_cast<int4*>(dst_tid);
    const int4* const p = reinterpret_cast<const int4*>(src_tid);
#pragma unroll
    for (int c = 0; c < N; c += CHUNK) {
        int4 buf[CHUNK];
#pragma unroll
        for (int n = 0; n < CHUNK; ++n)
            if (c + n < N) buf[n] = __ldg(p + (c + n) * 128);
#pragma unroll
        for (int n = 0; n < CHUNK; ++n)
            if (c + n < N) d[(c + n) * 128] = buf[n];
    }
}

template <int N>
__device__ __forceinline__ void copy_out_v_quads_v5(int* dst, const int* src, int tid) {
    int4* const d = reinterpret_cast<int4*>(dst);
    const int4* const p = reinterpret_cast<const int4*>(src);
#pragma unroll
    for (int n = 0; n < N; ++n) {
        const int quad = tid + n * 128;
        const int g = quad / (HEAD_DIM / 4);
        d[quad] = p[quad ^ (g & 3)];
    }
}

__device__ __forceinline__ const uint8_t* fp16_vec_ptr(const uint8_t* kv, int slot, int kh, bool value) {
    return kv + static_cast<size_t>(slot) * FP16_CELL_BYTES + (value ? 1024 : 0) + kh * 512;
}

__device__ __forceinline__ const uint8_t* nvfp4_codes_ptr(const uint8_t* slab, int slot, int kh, bool value) {
    return slab + static_cast<size_t>(slot) * NVFP4_CELL_BYTES + (value ? 256 : 0) + kh * 128;
}

__device__ __forceinline__ const uint8_t* nvfp4_scales_ptr(const uint8_t* slab, int slot, int kh, bool value) {
    return slab + static_cast<size_t>(slot) * NVFP4_CELL_BYTES + (value ? 544 : 512) + kh * 16;
}

// Requantize flat FP16 KV [slot][K/V][2][256] into PackV5<256> tiles.
// V_PAIR=2: V phases (0,1) and (2,3) share block maxima (8 blocks of 32 dims).
extern "C" __global__ void __launch_bounds__(128, 3)
q4v8_prepack_fp16(const uint8_t* __restrict__ kv, int* __restrict__ pack, int T) {
    using L = PackV5_256;
    constexpr int BN = L::BN;
    constexpr int N_VBLKS = 8; // block size 32
    constexpr int V_GRPS = L::V_GRPS;

    __shared__ __align__(16) int s_buf[L::V_WORDS];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile = blockIdx.x;
    const int kh = blockIdx.y;
    const int t0 = tile * BN;

    int* const out = pack + (static_cast<size_t>(kh) * gridDim.x + tile) * L::TILE_WORDS;
    float* const out_ksc = reinterpret_cast<float*>(out);
    float* const out_vsc = out_ksc + BN;

    // K: 2 tokens per thread, 100% coalesced STG.32 writes
#pragma unroll 1
    for (int j = 0; j < 2; ++j) {
        const int tok = j * 128 + tid;
        const int slot = min(t0 + tok, T - 1);
        const uint4* const src = reinterpret_cast<const uint4*>(fp16_vec_ptr(kv, slot, kh, false));
        uint32_t m = 0u;
#pragma unroll 4
        for (int i = 0; i < 32; ++i) {
            const uint4 q = __ldg(src + i);
            m = half_amax(half_amax(half_amax(half_amax(m, q.x), q.y), q.z), q.w);
        }
        const float amax = half2_to_float2(m).x;
        const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        out_ksc[tok] = amax * (1.0f / 127.0f);

        int* const k_dst = out + L::K_IMG + tok;
#pragma unroll 4
        for (int i = 0; i < 32; ++i) {
            const uint4 q = __ldg(src + i);
            const float2 a0 = half2_to_float2(q.x);
            const float2 a1 = half2_to_float2(q.y);
            const float2 a2 = half2_to_float2(q.z);
            const float2 a3 = half2_to_float2(q.w);
            k_dst[(i * 2 + 0) * BN] = pack4_i8(
                magic_mul_round(a0.x, inv), magic_mul_round(a0.y, inv),
                magic_mul_round(a1.x, inv), magic_mul_round(a1.y, inv));
            k_dst[(i * 2 + 1) * BN] = pack4_i8(
                magic_mul_round(a2.x, inv), magic_mul_round(a2.y, inv),
                magic_mul_round(a3.x, inv), magic_mul_round(a3.y, inv));
        }
    }

    // V: 4 phases of 64 tokens; V_PAIR=2 shares max across (0,1) and (2,3)
    const int v_g = lane & 15;
    const int v_blk32 = warp * 2 + (lane >> 4); // 0..7
    int perm[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) perm[q] = (q ^ (v_g & 3)) * 4;

    float pair_amax = 0.0f;
#pragma unroll 1
    for (int vp = 0; vp < L::V_PHASES; ++vp) {
        const int t_first = t0 + vp * L::V_PH_TOKS + v_g * 4;
        if ((vp & 1) == 0) {
            uint32_t m = 0u;
#pragma unroll
            for (int ph = 0; ph < 2; ++ph) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int slot = min(t_first + ph * L::V_PH_TOKS + u, T - 1);
                    const uint4* const p = reinterpret_cast<const uint4*>(
                        fp16_vec_ptr(kv, slot, kh, true) + v_blk32 * 64);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint4 q = __ldg(p + i);
                        m = half_amax(half_amax(half_amax(half_amax(m, q.x), q.y), q.z), q.w);
                    }
                }
            }
            float am = half2_to_float2(m).x;
#pragma unroll
            for (int d = V_GRPS / 2; d > 0; d >>= 1)
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, d));
            pair_amax = am;
        }
        const float inv = (pair_amax > 1e-30f) ? (127.0f / pair_amax) : 0.0f;
        if (v_g == 0) out_vsc[vp * N_VBLKS + v_blk32] = pair_amax * (1.0f / 127.0f);

        int* const dst = s_buf + v_g * HEAD_DIM + v_blk32 * 32;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4 r[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int slot = min(t_first + u, T - 1);
                r[u] = __ldg(reinterpret_cast<const uint4*>(
                    fp16_vec_ptr(kv, slot, kh, true) + v_blk32 * 64 + i * 16));
            }
            int w[8];
            const auto pair_pack = [&](uint32_t k0, uint32_t k1, uint32_t k2, uint32_t k3, int& c0, int& c1) {
                const float2 a = half2_to_float2(k0);
                const float2 b = half2_to_float2(k1);
                const float2 c = half2_to_float2(k2);
                const float2 d = half2_to_float2(k3);
                c0 = pack4_i8(magic_mul_round(a.x, inv), magic_mul_round(b.x, inv),
                              magic_mul_round(c.x, inv), magic_mul_round(d.x, inv));
                c1 = pack4_i8(magic_mul_round(a.y, inv), magic_mul_round(b.y, inv),
                              magic_mul_round(c.y, inv), magic_mul_round(d.y, inv));
            };
            pair_pack(r[0].x, r[1].x, r[2].x, r[3].x, w[0], w[1]);
            pair_pack(r[0].y, r[1].y, r[2].y, r[3].y, w[2], w[3]);
            pair_pack(r[0].z, r[1].z, r[2].z, r[3].z, w[4], w[5]);
            pair_pack(r[0].w, r[1].w, r[2].w, r[3].w, w[6], w[7]);
            *reinterpret_cast<int4*>(dst + (i >> 1) * 16 + perm[(i & 1) * 2 + 0]) =
                make_int4(w[0], w[1], w[2], w[3]);
            *reinterpret_cast<int4*>(dst + (i >> 1) * 16 + perm[(i & 1) * 2 + 1]) =
                make_int4(w[4], w[5], w[6], w[7]);
        }
        __syncthreads();
        copy_out_v_quads_v5<L::V_WORDS / 512>(out + L::V_IMG + vp * L::V_WORDS, s_buf, tid);
        if (vp + 1 < L::V_PHASES) __syncthreads();
    }
}

// Requantize Inkwell 576-byte NVFP4 slab into PackV5<256> tiles.
// Each K/V vector (128B nibbles + 16B scales) is 16B aligned; nibbles are interleaved.
extern "C" __global__ void __launch_bounds__(128, 3)
q4v8_prepack_nvfp4(const uint8_t* __restrict__ slab, int* __restrict__ pack, int T) {
    using L = PackV5_256;
    constexpr int BN = L::BN;
    constexpr int N_VBLKS = 16; // block size 16
    constexpr int V_GRPS = L::V_GRPS;
    constexpr float kFix = 256.0f * 127.0f / 12.0f;
    constexpr float kUnit = 6.0f / 127.0f;

    __shared__ __align__(16) int s_buf[L::V_WORDS];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile = blockIdx.x;
    const int kh = blockIdx.y;
    const int t0 = tile * BN;

    int* const out = pack + (static_cast<size_t>(kh) * gridDim.x + tile) * L::TILE_WORDS;
    float* const out_ksc = reinterpret_cast<float*>(out);
    float* const out_vsc = out_ksc + BN;

    const auto max_u4_scale = [](const uint4& s) -> uint32_t {
        const uint32_t ws[4] = {s.x, s.y, s.z, s.w};
        uint32_t best = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t c = (ws[i] >> (8 * b)) & 0xFFu;
                if (c < 127u && c > best) best = c;
            }
        }
        return best;
    };

    // K: 2 tokens per thread
#pragma unroll 1
    for (int j = 0; j < 2; ++j) {
        const int tok = j * 128 + tid;
        const int slot = min(t0 + tok, T - 1);
        const uint4 sc4 = __ldg(reinterpret_cast<const uint4*>(nvfp4_scales_ptr(slab, slot, kh, false)));
        const uint32_t sc_words[4] = {sc4.x, sc4.y, sc4.z, sc4.w};
        const float smax = ue4m3_q4(max_u4_scale(sc4));
        const float k_mult = (smax > 0.0f) ? (kFix / smax) : 0.0f;
        out_ksc[tok] = smax * kUnit;

        const uint4* const csrc = reinterpret_cast<const uint4*>(nvfp4_codes_ptr(slab, slot, kh, false));
        int* const k_dst = out + L::K_IMG + tok;
#pragma unroll
        for (int g4 = 0; g4 < 8; ++g4) {
            const uint4 raw = __ldg(csrc + g4);
            const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w};
            const uint32_t sc_pair = sc_words[g4 >> 1] >> ((g4 & 1) * 16);
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const uint32_t sc_b = (sc_pair >> (blk * 8)) & 0xFFu;
                const E2M1Lut lut = make_e2m1_lut_v4(
                    static_cast<uint32_t>(magic_mul_round(ue4m3_q4(sc_b), k_mult) - kMagicI));
                int a0, a1, a2, a3;
                lookup_e2m1_v4(rw[blk * 2 + 0], lut, a0, a1);
                lookup_e2m1_v4(rw[blk * 2 + 1], lut, a2, a3);
                const int w0 = (g4 * 2 + blk) * 4;
                k_dst[(w0 + 0) * BN] = a0;
                k_dst[(w0 + 1) * BN] = a1;
                k_dst[(w0 + 2) * BN] = a2;
                k_dst[(w0 + 3) * BN] = a3;
            }
        }
    }

    // V: 4 phases of 64 tokens; V_PAIR=2 shares max across (0,1) and (2,3)
    const int v_g = lane & 15;
    const int v_blk32 = warp * 2 + (lane >> 4); // 0..7
    int perm[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) perm[q] = (q ^ (v_g & 3)) * 4;

    uint32_t pair_cmax[2] = {0u, 0u};
#pragma unroll 1
    for (int vp = 0; vp < L::V_PHASES; ++vp) {
        const int t_first = t0 + vp * L::V_PH_TOKS + v_g * 4;
        uint32_t cur_sc[2][4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int slot = min(t_first + u, T - 1);
            const uint16_t two = __ldg(reinterpret_cast<const uint16_t*>(
                nvfp4_scales_ptr(slab, slot, kh, true) + v_blk32 * 2));
            cur_sc[0][u] = two & 0xFFu;
            cur_sc[1][u] = two >> 8;
        }
        if ((vp & 1) == 0) {
            uint32_t cmax[2] = {0u, 0u};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int slot_n = min(t_first + L::V_PH_TOKS + u, T - 1);
                const uint16_t two_n = __ldg(reinterpret_cast<const uint16_t*>(
                    nvfp4_scales_ptr(slab, slot_n, kh, true) + v_blk32 * 2));
                const uint32_t n0 = two_n & 0xFFu, n1 = two_n >> 8;
                if (cur_sc[0][u] < 127u && cur_sc[0][u] > cmax[0]) cmax[0] = cur_sc[0][u];
                if (cur_sc[1][u] < 127u && cur_sc[1][u] > cmax[1]) cmax[1] = cur_sc[1][u];
                if (n0 < 127u && n0 > cmax[0]) cmax[0] = n0;
                if (n1 < 127u && n1 > cmax[1]) cmax[1] = n1;
            }
#pragma unroll
            for (int b = 0; b < 2; ++b) {
#pragma unroll
                for (int d = V_GRPS / 2; d > 0; d >>= 1) {
                    const uint32_t x = __shfl_xor_sync(0xffffffffu, cmax[b], d);
                    if (x > cmax[b]) cmax[b] = x;
                }
                pair_cmax[b] = cmax[b];
            }
        }
        float v_mult[2];
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const float vmax = ue4m3_q4(pair_cmax[b]);
            v_mult[b] = (vmax > 0.0f) ? (kFix / vmax) : 0.0f;
            if (v_g == 0) out_vsc[vp * N_VBLKS + v_blk32 * 2 + b] = vmax * kUnit;
        }

        uint4 raw_v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int slot = min(t_first + u, T - 1);
            raw_v[u] = __ldg(reinterpret_cast<const uint4*>(
                nvfp4_codes_ptr(slab, slot, kh, true) + v_blk32 * 16));
        }

        int* const dst = s_buf + v_g * HEAD_DIM + v_blk32 * 32;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            int o0[4], o1[4], o2[4], o3[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const E2M1Lut lut = make_e2m1_lut_v4(
                    static_cast<uint32_t>(magic_mul_round(ue4m3_q4(cur_sc[b][u]), v_mult[b]) - kMagicI));
                const uint32_t w0 = (b == 0) ? raw_v[u].x : raw_v[u].z;
                const uint32_t w1 = (b == 0) ? raw_v[u].y : raw_v[u].w;
                lookup_e2m1_v4(w0, lut, o0[u], o1[u]);
                lookup_e2m1_v4(w1, lut, o2[u], o3[u]);
            }
            int4 s0, s1, s2, s3;
            transpose_4x4_bytes(o0[0], o0[1], o0[2], o0[3], s0.x, s0.y, s0.z, s0.w);
            transpose_4x4_bytes(o1[0], o1[1], o1[2], o1[3], s1.x, s1.y, s1.z, s1.w);
            transpose_4x4_bytes(o2[0], o2[1], o2[2], o2[3], s2.x, s2.y, s2.z, s2.w);
            transpose_4x4_bytes(o3[0], o3[1], o3[2], o3[3], s3.x, s3.y, s3.z, s3.w);
            *reinterpret_cast<int4*>(dst + b * 16 + perm[0]) = s0;
            *reinterpret_cast<int4*>(dst + b * 16 + perm[1]) = s1;
            *reinterpret_cast<int4*>(dst + b * 16 + perm[2]) = s2;
            *reinterpret_cast<int4*>(dst + b * 16 + perm[3]) = s3;
        }
        __syncthreads();
        copy_out_v_quads_v5<L::V_WORDS / 512>(out + L::V_IMG + vp * L::V_WORDS, s_buf, tid);
        if (vp + 1 < L::V_PHASES) __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// Shared helpers for the 2-slot KV Ring kernel
// ----------------------------------------------------------------------------

template <bool US, bool FIRST, bool COL_ORDER>
__device__ __forceinline__ void outer8x8_v6(
    const int4& a0, const int4& a1, const int4& b0, const int4& b1, int (&acc)[8][8]) {
    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const int b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
    for (int x = 0; x < 64; ++x) {
        const int i = COL_ORDER ? (x & 7) : (x >> 3);
        const int j = COL_ORDER ? (x >> 3) : (x & 7);
        const int c = FIRST ? kMagicI : acc[i][j];
        acc[i][j] = US ? dp4a_u8s8(static_cast<uint32_t>(a[i]), b[j], c) : dp4a_s32(a[i], b[j], c);
    }
}

template <bool US, bool COL_ORDER, int OA, int OB>
__device__ __forceinline__ void outer8x8_load_v6(
    const int4& a0, const int4& a1, const int4& b0, const int4& b1, int (&acc)[8][8],
    const int* pa, const int* pb, int4& la0, int4& la1, int4& lb0, int4& lb1) {
    la0 = lds_quad_v5(pa);
    la1 = lds_quad_v5(pa + OA);
    lb0 = lds_quad_v5(pb);
    lb1 = lds_quad_v5(pb + OB);
    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const int b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
    for (int x = 0; x < 64; ++x) {
        const int i = COL_ORDER ? (x & 7) : (x >> 3);
        const int j = COL_ORDER ? (x >> 3) : (x & 7);
        acc[i][j] = US ? dp4a_u8s8(static_cast<uint32_t>(a[i]), b[j], acc[i][j]) : dp4a_s32(a[i], b[j], acc[i][j]);
    }
}

template <bool US, bool FIRST, bool COL_ORDER, int SA, int OA>
__device__ __forceinline__ void ring_step_v6(
    const int* a, const int* b, int n_pairs, const int* src_tid, int* dst_tid, int (&acc)[8][8]) {
    constexpr int SB = HEAD_DIM;
    constexpr int OB = HEAD_DIM / 2;
    int4 pf[8];
#pragma unroll
    for (int n = 0; n < 8; ++n)
        pf[n] = __ldg(reinterpret_cast<const int4*>(src_tid) + n * 128);

    int4 a0 = lds_quad_v5(a), a1 = lds_quad_v5(a + OA);
    int4 b0 = lds_quad_v5(b), b1 = lds_quad_v5(b + OB);
    int4 na0 = lds_quad_v5(a + SA), na1 = lds_quad_v5(a + SA + OA);
    int4 nb0 = lds_quad_v5(b + SB), nb1 = lds_quad_v5(b + SB + OB);
    outer8x8_v6<US, FIRST, COL_ORDER>(a0, a1, b0, b1, acc);
#pragma unroll 1
    for (int n = n_pairs; n > 0; --n) {
        a += 2 * SA;
        b += 2 * SB;
        outer8x8_load_v6<US, COL_ORDER, OA, OB>(na0, na1, nb0, nb1, acc, a, b, a0, a1, b0, b1);
        outer8x8_load_v6<US, COL_ORDER, OA, OB>(a0, a1, b0, b1, acc, a + SA, b + SB, na0, na1, nb0, nb1);
    }
    outer8x8_v6<US, false, COL_ORDER>(na0, na1, nb0, nb1, acc);

#pragma unroll
    for (int n = 0; n < 8; ++n)
        reinterpret_cast<int4*>(dst_tid)[n * 128] = pf[n];
}

__device__ __forceinline__ void finish_scores_v6(const int4& k0, const int4& k1, int (&acc)[8][8]) {
    const int kr[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float ks = __int_as_float(kr[j]);
        const float kb = -kMagicF * ks;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            acc[i][j] = __float_as_int(fmaf(__int_as_float(acc[i][j]), ks, kb));
    }
}

__device__ __forceinline__ float max8_v6(const int (&s)[8]) {
    const float m03 = fmaxf(fmaxf(__int_as_float(s[0]), __int_as_float(s[1])),
                            fmaxf(__int_as_float(s[2]), __int_as_float(s[3])));
    const float m47 = fmaxf(fmaxf(__int_as_float(s[4]), __int_as_float(s[5])),
                            fmaxf(__int_as_float(s[6]), __int_as_float(s[7])));
    return fmaxf(m03, m47);
}

__device__ __forceinline__ float warp_row_max_v6(const int (&acc)[8][8], bool b4, bool b2, bool b1) {
    float kept[4], recv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float lo = max8_v6(acc[i]);
        const float hi = max8_v6(acc[i + 4]);
        kept[i] = b4 ? hi : lo;
        recv[i] = __shfl_xor_sync(0xffffffffu, b4 ? lo : hi, 4);
    }
    float a[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) a[i] = fmaxf(kept[i], recv[i]);
    float c[2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
        c[i] = fmaxf(b2 ? a[i + 2] : a[i], __shfl_xor_sync(0xffffffffu, b2 ? a[i] : a[i + 2], 2));
    return fmaxf(b1 ? c[1] : c[0], __shfl_xor_sync(0xffffffffu, b1 ? c[0] : c[1], 1));
}

__device__ __forceinline__ void bcast_rows_v6(float v, float (&out)[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = __shfl_sync(0xffffffffu, v, i, 32);
}

template <int NB>
__device__ __forceinline__ void rescale_rows_v6(
    bool raise, float mt, float& own_psc,
    float& st_m, float (&st_bias)[NB], float (&st_l)[8], float (&O_acc)[8][8]) {
    const float corr = raise ? ex2_approx(st_m - mt) : 1.0f;
    if (raise) {
        st_m = mt;
        own_psc = 1.0f / 255.0f;
    }
#pragma unroll
    for (int k = 0; k < NB; ++k) st_bias[k] *= corr;
    float c[8];
    bcast_rows_v6(corr, c);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        st_l[i] *= c[i];
#pragma unroll
        for (int j = 0; j < 8; ++j) O_acc[i][j] *= c[i];
    }
}

__device__ __forceinline__ void row_exponents_v6(const int (&score)[8], float q, float o, float (&x)[8]) {
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = fmaf(__int_as_float(score[j]), q, o);
}

__device__ __forceinline__ float exp2_units_v6(float x, int& q) {
    const float e = ex2_approx(x);
    q = __float_as_int(fadd_strict(e, kMagicF));
    return e;
}

// Quantizes 8 weights to u8 in pw[0..1], returns the quantized sum in lq,
// and packs (rs - lq) * 128 | (rs / 2) into ds for the sink-loss detector.
__device__ __forceinline__ void quantize_row_v6(const float (&x)[8], int (&pw)[2], float& lq_out, uint32_t& ds) {
    int q[8];
    float e[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) e[j] = exp2_units_v6(x[j], q[j]);
    pw[0] = pack4_i8(q[0], q[1], q[2], q[3]);
    pw[1] = pack4_i8(q[4], q[5], q[6], q[7]);
    const float rs = ((e[0] + e[1]) + (e[2] + e[3])) + ((e[4] + e[5]) + (e[6] + e[7]));

    uint32_t l_u = dp4a_u32(static_cast<uint32_t>(pw[0]), 0x01010101u, 0u);
    l_u = dp4a_u32(static_cast<uint32_t>(pw[1]), 0x01010101u, l_u);
    lq_out = magic_i2f(kMagicI + static_cast<int>(l_u));

    int w = magic_mul_round(rs, 128.0f);
    w = dp4a_u8s8(static_cast<uint32_t>(pw[0]), static_cast<int>(0x80808080u), w);
    w = dp4a_u8s8(static_cast<uint32_t>(pw[1]), static_cast<int>(0x80808080u), w);
    ds = (static_cast<uint32_t>(w) << 16) + static_cast<uint32_t>(magic_mul_round(rs, 0.5f));
}

__device__ __forceinline__ bool row_is_lossy_v6(const uint32_t (&ds)[8], bool b4, bool b2, bool b1) {
    uint32_t a[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        a[i] = (b4 ? ds[i + 4] : ds[i]) + __shfl_xor_sync(0xffffffffu, b4 ? ds[i] : ds[i + 4], 4);
    uint32_t c[2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
        c[i] = (b2 ? a[i + 2] : a[i]) + __shfl_xor_sync(0xffffffffu, b2 ? a[i] : a[i + 2], 2);
    uint32_t t = (b1 ? c[1] : c[0]) + __shfl_xor_sync(0xffffffffu, b1 ? c[0] : c[1], 1);
    t += __shfl_xor_sync(0xffffffffu, t, 8);
    t += __shfl_xor_sync(0xffffffffu, t, 16);
    t -= 32u * static_cast<uint32_t>(kMagicI);
    const int diff = static_cast<int>(t) >> 16;
    const int half = static_cast<int>(t & 0xFFFFu);
    return abs(diff) > 4 * half; // |rs - lq| > rs / 64
}

template <int OG>
__device__ __forceinline__ void store_p_rows_v6(const int (&pw)[4][2], int* p_dst) {
#pragma unroll
    for (int jh = 0; jh < 2; ++jh)
        *reinterpret_cast<int4*>(p_dst + jh * OG) = make_int4(pw[0][jh], pw[1][jh], pw[2][jh], pw[3][jh]);
}

template <int I0, int OG>
__device__ __forceinline__ void quantize_4rows_v6(
    const int (&acc)[8][8], const float (&qk)[8], const float (&off)[4], int* p_dst,
    float (&lq)[4], uint32_t (&ds)[8]) {
    int pw[4][2];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        float x[8];
        row_exponents_v6(acc[I0 + n], qk[I0 + n], off[n], x);
        quantize_row_v6(x, pw[n], lq[n], ds[I0 + n]);
    }
    store_p_rows_v6<OG>(pw, p_dst);
}

template <int I0, int OG, bool ACC_DIFF>
__device__ __forceinline__ void residual_4rows_v6(
    const int (&acc)[8][8], const float (&qk)[8], const float (&off)[4], float scale, int* p_dst,
    float (&d_sum)[4]) {
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        float x[8];
        int r[8];
        row_exponents_v6(acc[I0 + n], qk[I0 + n], off[n], x);
        float ds = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q;
            const float e = exp2_units_v6(x[j], q);
            const float d = e - magic_i2f(q);
            if (ACC_DIFF) ds += d;
            r[j] = __float_as_int(fadd_strict(fmaxf(d * scale, 0.0f), kMagicF));
        }
        d_sum[n] = ds;
        p_dst[n] = pack4_i8(r[0], r[1], r[2], r[3]);
        p_dst[OG + n] = pack4_i8(r[4], r[5], r[6], r[7]);
    }
}

// PascalAttention v8 2-slot KV Ring kernel specialized for Qwen4-35B-A3B:
// BM=32 (4 query rows x 8 GQA heads), BN=256, HEAD_DIM=256, 128 threads, MIN_BLOCKS=2.
// Queries, gate (already sigmoided), and output are [rows][16][256] f32.
template <bool NVFP4>
__device__ __forceinline__ void q4v8_ring_body(
    const float* __restrict__ Q,
    const float* __restrict__ gate,
    const int* __restrict__ pack,
    float* __restrict__ O,
    int pos0, int dense, int T_kv) {
    using L = PackV5_256;
    constexpr int NWARPS = 4;
    constexpr int RM = 8;
    constexpr int CM = 8;
    constexpr int BM = 32;
    constexpr int BN = L::BN;
    constexpr int CH = 4096;
    constexpr int CH_ROWS = 16;
    constexpr int K_CH = 4;
    constexpr int V_CH = 4;
    constexpr int V_TOKS = 64;
    constexpr int V_PAIR = 2;
    constexpr int V_SHIFT = NVFP4 ? 4 : 5;
    constexpr int N_VBLKS = HEAD_DIM >> V_SHIFT; // 16 or 8
    constexpr int NB_HALF = N_VBLKS / 8;         // 2 or 1
    constexpr int NB_OWN = 2 * NB_HALF;          // 4 or 2
    constexpr int ROW_INVALID = -2;

    constexpr int P_WARP = 512;
    constexpr int P_OH = 256;
    constexpr int P_SG = 4;
    constexpr int P_OG = 128;

    constexpr int SCR_BASE = P_OH;
    constexpr int SCR_OFF = 0;
    constexpr int SCR_ST = 0;
    constexpr int SCR_LIM = 24;
    constexpr int SCR_QSC = 32;

    struct SharedV6Ring {
        int Q[HEAD_DIM / 4][BM];
        int ring[2][CH];
        int P[NWARPS][P_WARP];
    };
    static_assert(sizeof(SharedV6Ring) == 49152, "SharedV6Ring must be exactly 48 KiB");
    __shared__ __align__(16) SharedV6Ring s;

    constexpr int W_RING = (HEAD_DIM / 4) * BM;
    constexpr int W_P = W_RING + 2 * CH;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lc = lane;
    const int own = lc & 7;
    const int rm = warp * RM;
    const int col0 = lc * 4;

    const int kh = blockIdx.y;
    const int m_blk = static_cast<int>(gridDim.x - 1u - blockIdx.x); // Causal LJF
    const int min_q_in_cta = m_blk * BM;

    int* const W = reinterpret_cast<int*>(&s);
    char* const W8 = reinterpret_cast<char*>(&s);
    int* const w_tid = W + W_RING + tid * 4;
    const int* const w_col = W + W_RING + col0;
    const int* const w_rm = W + rm;
    int* const w_p = W + W_P + warp * P_WARP;
    const int scr = W_P + warp * P_WARP + SCR_BASE;
    int* const w_scr = reinterpret_cast<int*>(W8 + pin_v6(4 * scr));
    int* const w_own = reinterpret_cast<int*>(W8 + pin_v6(4 * (scr + own)));

    const bool owner = (lc < 8);
    const bool lc_b4 = (lc & 4) != 0, lc_b2 = (lc & 2) != 0, lc_b1 = (lc & 1) != 0;

    int t_end = T_kv;
    int fast_end;

    // Step 1: Quantize BM=32 queries (4 rows x 8 GQA heads) into s.Q
    {
        const int nq_total = dense * GQA;
        int max_q_in_cta = min_q_in_cta + (BM - 1);
        if (max_q_in_cta >= nq_total) max_q_in_cta = nq_total - 1;
        const int cta_causal_end = pos0 + (max_q_in_cta / GQA) + 1;
        if (cta_causal_end < t_end) t_end = cta_causal_end;
        fast_end = t_end;
        const int first_row_end = pos0 + (min_q_in_cta / GQA) + 1;
        if (first_row_end < fast_end) fast_end = first_row_end;
        if (min_q_in_cta + BM > nq_total) fast_end = -1;

        const float q_scale_factor = ATTN_SCALE * kLog2E;

#pragma unroll 1
        for (int r = warp; r < BM; r += NWARPS) {
            const int q_linear = min_q_in_cta + r;
            const int m = q_linear / GQA;
            const int local_head = q_linear & 7;
            const bool valid = (m < dense);

            int qw[2] = {0, 0};
            float sc = 0.0f;
            if (valid) {
                const int h_q = kh * GQA + local_head;
                const float* q_ptr = Q + static_cast<size_t>(m) * ROW_ELEMS + h_q * HEAD_DIM + lane * 8;
                float qf[8];
                float amax = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    qf[e] = __ldg(&q_ptr[e]);
                    amax = fmaxf(amax, fabsf(qf[e]));
                }
                amax = warp_reduce_max(amax);
                const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                sc = fmaxf((amax * (1.0f / 127.0f)) * q_scale_factor, 1e-30f);
                qw[0] = pack4_i8(magic_mul_round(qf[0], inv_s), magic_mul_round(qf[1], inv_s),
                                 magic_mul_round(qf[2], inv_s), magic_mul_round(qf[3], inv_s));
                qw[1] = pack4_i8(magic_mul_round(qf[4], inv_s), magic_mul_round(qf[5], inv_s),
                                 magic_mul_round(qf[6], inv_s), magic_mul_round(qf[7], inv_s));
            }
            W[(lane * 2 + 0) * BM + r] = qw[0];
            W[(lane * 2 + 1) * BM + r] = qw[1];

            if (lane == 0) {
                int lim = min(pos0 + m, T_kv - 1);
                if (lim < -1) lim = -1;
                int* const dst = W + W_P + (r / RM) * P_WARP + SCR_BASE + (r & (RM - 1));
                dst[SCR_LIM] = valid ? lim : ROW_INVALID;
                dst[SCR_QSC] = __float_as_int(sc);
            }
        }
    }

    float O_acc[RM][CM];
    float st_l[RM];
#pragma unroll
    for (int i = 0; i < RM; ++i) {
        st_l[i] = 0.0f;
#pragma unroll
        for (int j = 0; j < CM; ++j) O_acc[i][j] = 0.0f;
    }
    float st_m = -FLT_MAX;
    float st_bias[NB_OWN];
#pragma unroll
    for (int k = 0; k < NB_OWN; ++k) st_bias[k] = 0.0f;

    const int n_tiles = (T_kv + BN - 1) / BN;
    const int* tile = pack + static_cast<size_t>(kh) * n_tiles * L::TILE_WORDS;
    const bool has_tiles = (0 < t_end);

    if (has_tiles) copy_in_quads_v5<8>(w_tid, tile + (L::K_IMG + tid * 4));
    __syncthreads();

    float qsc[RM];
    lds_float8_v5(reinterpret_cast<const float*>(w_scr + SCR_QSC), qsc);
    const float own_qsc = __int_as_float(w_own[SCR_QSC]);
    const int own_lim = w_own[SCR_LIM];

    const int vb0 = (lc >> 3) * NB_HALF;
    const int vsub = (col0 >> V_SHIFT) - vb0;

    // Step 2: 2-Slot Ring tile loop
    if (has_tiles) {
        int t0 = 0;
        int pass = 0;
        float p_sc[RM];
        float own_psc;
        float mt;
        bool raise;
        bool any_raise;
        bool lossy;
        float l03[4];
        float rs[4];

#pragma unroll 1
        for (;;) {
            {
                int acc[RM][CM];
                const int4 ksc0 = __ldg(reinterpret_cast<const int4*>(tile + col0));
                const int4 ksc1 = __ldg(reinterpret_cast<const int4*>(tile + (col0 + 128)));
#pragma unroll
                for (int i = 0; i < RM; ++i)
#pragma unroll
                    for (int j = 0; j < CM; ++j) acc[i][j] = kMagicI;
#pragma unroll 1
                for (int kc = 0; kc < K_CH; ++kc) {
                    const int slot = (kc & 1) * CH;
                    __syncthreads();
                    ring_step_v6<false, false, false, BM, 4>(
                        w_rm + kc * (CH_ROWS * BM), w_col + slot, CH_ROWS / 2 - 1,
                        tile + (L::K_IMG + (kc + 1) * CH + tid * 4), w_tid + (CH - slot), acc);
                }
                finish_scores_v6(ksc0, ksc1, acc);

                // Causal masking
                if (t0 + BN > fast_end) {
                    if (owner) w_own[SCR_LIM] = own_lim;
                    __syncwarp();
                    const int4 l0 = lds_quad_v5(w_scr + SCR_LIM);
                    const int4 l1 = lds_quad_v5(w_scr + SCR_LIM + 4);
                    const int lim[RM] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
                    const int masked = masked_score_v5();
#pragma unroll
                    for (int i = 0; i < RM; ++i) {
                        const int rel = ((lim[i] < t_end - 1) ? lim[i] : (t_end - 1)) - (t0 + col0);
#pragma unroll
                        for (int j = 0; j < CM; ++j)
                            if ((j >> 2) * 128 + (j & 3) > rel) acc[i][j] = masked;
                    }
                }

                float mraw = warp_row_max_v6(acc, lc_b4, lc_b2, lc_b1);
                mraw = fmaxf(mraw, __shfl_xor_sync(0xffffffffu, mraw, 8));
                mraw = fmaxf(mraw, __shfl_xor_sync(0xffffffffu, mraw, 16));
                const bool vis = (mraw > -1e20f);
                mraw = vis ? mraw : 0.0f;

                const float own_off = fmaf(-mraw, own_qsc, kLog2_255);
                if (owner) w_own[SCR_OFF] = __float_as_int(own_off);
                lane_fence_v6();
                float off03[4], off47[4];
                lds_float4_v6(w_scr + SCR_OFF, off03);
                lds_float4_v6(w_scr + SCR_OFF + 4, off47);
                lane_fence_v6();

                mt = mraw * own_qsc;
                const float above = vis ? (mt - st_m) : -1000.0f;
                own_psc = ex2_approx(above) * (1.0f / 255.0f);
                raise = (above > kRefHeadroom);
                any_raise = (__any_sync(0xffffffffu, raise) != 0);

                int* const p_dst = w_p + lc * P_SG;
                uint32_t ds[RM];
                if (__builtin_expect(pass != 0, 0)) {
                    const float sgn = (pass == 1) ? 1.0f : -1.0f;
                    if (pass == 1) {
                        residual_4rows_v6<0, P_OG, true>(acc, qsc, off03, sgn * kResidualScale, p_dst, l03);
                        residual_4rows_v6<4, P_OG, true>(acc, qsc, off47, sgn * kResidualScale, p_dst + P_OH, rs);
                    } else {
                        residual_4rows_v6<0, P_OG, false>(acc, qsc, off03, sgn * kResidualScale, p_dst, l03);
                        residual_4rows_v6<4, P_OG, false>(acc, qsc, off47, sgn * kResidualScale, p_dst + P_OH, rs);
                    }
                    lossy = (pass == 1);
                } else {
                    quantize_4rows_v6<0, P_OG>(acc, qsc, off03, p_dst, l03, ds);
                    quantize_4rows_v6<4, P_OG>(acc, qsc, off47, p_dst + P_OH, rs, ds);
                    lossy = row_is_lossy_v6(ds, lc_b4, lc_b2, lc_b1);
                }
            }

            if (__builtin_expect(any_raise, 0)) goto rescale_cold;
        after_rescale:
            bcast_rows_v6(own_psc, p_sc);
            if (__builtin_expect(pass != 2, 1)) {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    st_l[n] = fmaf(p_sc[n], l03[n], st_l[n]);
                    st_l[4 + n] = fmaf(p_sc[4 + n], rs[n], st_l[4 + n]);
                }
            }
            if (__builtin_expect(pass != 0, 0)) {
                const float unit = ((pass == 1) ? 1.0f : -1.0f) * (1.0f / kResidualScale);
                own_psc *= unit;
#pragma unroll
                for (int i = 0; i < RM; ++i) p_sc[i] *= unit;
            }

            pass = (__syncthreads_or(lossy ? 1 : 0) != 0) ? (pass + 1) : 0;
            const bool redo = (pass != 0);

            const bool last_tile = (t0 + BN >= t_end);
            const int n_vch = (redo || t0 + BN <= t_end)
                ? V_CH : ((t_end - t0 + V_TOKS - 1) / V_TOKS);
#pragma unroll 1
            for (int vc0 = 0; vc0 < n_vch; vc0 += V_PAIR) {
                float vs[NB_OWN];
                int pv[RM][CM];
#pragma unroll
                for (int i = 0; i < RM; ++i)
#pragma unroll
                    for (int j = 0; j < CM; ++j) pv[i][j] = kMagicI;
#pragma unroll 1
                for (int c = 0; c < V_PAIR; ++c) {
                    const int vc = vc0 + c;
                    if (c > 0 && vc >= n_vch) break;
                    const int slot = ((K_CH + vc) & 1) * CH;
                    if (vc > 0) __syncthreads();
                    if (c == 0) {
#pragma unroll
                        for (int k = 0; k < NB_HALF; ++k) {
                            const int* const v = tile + (BN + vc * N_VBLKS + vb0 + k);
                            vs[k] = __int_as_float(__ldg(v));
                            vs[NB_HALF + k] = __int_as_float(__ldg(v + N_VBLKS / 2));
                        }
                    }
                    const int next = (vc + 1 < V_CH) ? ((K_CH + vc + 1) * CH)
                                   : redo            ? 0
                                   : last_tile       ? ((K_CH + vc) * CH) : static_cast<int>(L::TILE_WORDS);
                    const int toks = t_end - (t0 + vc * V_TOKS);
                    const int n_pairs = (((toks < V_TOKS) ? toks : V_TOKS) + 7) / 8 - 1;
                    const int* const p_rows = w_p + vc * (CH_ROWS * P_SG);
                    const int* const src_tid = tile + (L::K_IMG + next + tid * 4);
                    ring_step_v6<true, false, true, P_SG, P_OH>(
                        p_rows, w_col + slot, n_pairs, src_tid, w_tid + (CH - slot), pv);
                }

                const float vsc0 = (vsub == 0) ? vs[0] : vs[NB_HALF - 1];
                const float vsc1 = (vsub == 0) ? vs[NB_HALF] : vs[2 * NB_HALF - 1];
#pragma unroll
                for (int i = 0; i < RM; ++i) {
                    const float psc0 = p_sc[i] * vsc0;
                    const float psc1 = p_sc[i] * vsc1;
#pragma unroll
                    for (int j = 0; j < CM; ++j)
                        O_acc[i][j] = fmaf(__int_as_float(pv[i][j]), (j < 4) ? psc0 : psc1, O_acc[i][j]);
                }
#pragma unroll
                for (int k = 0; k < NB_OWN; ++k) st_bias[k] = fmaf(own_psc, vs[k], st_bias[k]);
            }

            if (redo) continue;
            if (last_tile) break;
            tile += L::TILE_WORDS;
            t0 += BN;
        }
        goto tiles_done;

    rescale_cold:
        rescale_rows_v6<NB_OWN>(raise, mt, own_psc, st_m, st_bias, st_l, O_acc);
        goto after_rescale;

    tiles_done: ;
    }

    // Step 3: Coalesced float4 Epilogue with fused `* gate` (gate is already sigmoided)
    {
        __syncwarp();
        int* const w_bias = W + W_P + warp * P_WARP;
        {
            const int q_linear = min_q_in_cta + rm + own;
            const int m = q_linear / GQA;
            const int local_head = q_linear & 7;
            const int row_off = (m < dense) ? (m * ROW_ELEMS + (kh * GQA + local_head) * HEAD_DIM) : -1;
            if (owner) *reinterpret_cast<int2*>(w_scr + SCR_ST + own * 2) = make_int2(__float_as_int(st_m), row_off);
#pragma unroll
            for (int k = 0; k < NB_HALF; ++k) {
                int* const dst = w_bias + own * N_VBLKS + vb0 + k;
                dst[0] = __float_as_int(st_bias[k]);
                dst[N_VBLKS / 2] = __float_as_int(st_bias[NB_HALF + k]);
            }
        }
        __syncwarp();

#pragma unroll 1
        for (int i = 0; i < RM; ++i) {
            float l_sum = st_l[0];
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) l_sum += __shfl_xor_sync(0xffffffffu, l_sum, d);

            const int2 row = *reinterpret_cast<const int2*>(w_scr + SCR_ST + i * 2);
            if (row.y >= 0) {
                const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                const float4 g0 = __ldg(reinterpret_cast<const float4*>(gate + row.y + col0));
                const float4 g1 = __ldg(reinterpret_cast<const float4*>(gate + row.y + col0 + 128));
                const float bias0 = __int_as_float(w_bias[i * N_VBLKS + (col0 >> V_SHIFT)]);
                const float bias1 = __int_as_float(w_bias[i * N_VBLKS + (col0 >> V_SHIFT) + (N_VBLKS / 2)]);
                float4* const dst = reinterpret_cast<float4*>(O + row.y + col0);
                dst[0] = make_float4(
                    fmaf(-kMagicF, bias0, O_acc[0][0]) * inv_l * g0.x,
                    fmaf(-kMagicF, bias0, O_acc[0][1]) * inv_l * g0.y,
                    fmaf(-kMagicF, bias0, O_acc[0][2]) * inv_l * g0.z,
                    fmaf(-kMagicF, bias0, O_acc[0][3]) * inv_l * g0.w);
                dst[32] = make_float4(
                    fmaf(-kMagicF, bias1, O_acc[0][4]) * inv_l * g1.x,
                    fmaf(-kMagicF, bias1, O_acc[0][5]) * inv_l * g1.y,
                    fmaf(-kMagicF, bias1, O_acc[0][6]) * inv_l * g1.z,
                    fmaf(-kMagicF, bias1, O_acc[0][7]) * inv_l * g1.w);
            }

#pragma unroll
            for (int k = 0; k + 1 < RM; ++k) {
                st_l[k] = st_l[k + 1];
#pragma unroll
                for (int j = 0; j < CM; ++j) O_acc[k][j] = O_acc[k + 1][j];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 2)
q4v8_ring_fp16(const float* __restrict__ Q, const float* __restrict__ gate,
               const int* __restrict__ pack, float* __restrict__ O,
               int pos0, int dense, int T_kv) {
    q4v8_ring_body<false>(Q, gate, pack, O, pos0, dense, T_kv);
}

extern "C" __global__ void __launch_bounds__(128, 2)
q4v8_ring_nvfp4(const float* __restrict__ Q, const float* __restrict__ gate,
                const int* __restrict__ pack, float* __restrict__ O,
                int pos0, int dense, int T_kv) {
    q4v8_ring_body<true>(Q, gate, pack, O, pos0, dense, T_kv);
}

// ============================================================================
// PART 2: NVFP4 Decode (M=1) & MTP Verify (M=2..8) — 2x2 Q+D Quad-Split + P_lo
// ============================================================================

__device__ __forceinline__ void load_vt_8tok_128d_q4(
    const uint8_t* vbuf, int lane_v, int (&vt0)[4], int (&vt1)[4]) {
    constexpr int CELL_BYTES = 144; // 128B nibbles + 16B scales
    const int byte_off = lane_v * 2; // 4 consecutive dims = 2 interleaved bytes
    int vw[4];
    int off = byte_off;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const uint32_t pair = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(vbuf + off));
        int dummy;
        unpack_e2m1_x2_8(pair, vw[u], dummy);
        off += CELL_BYTES;
    }
    transpose_4x4_bytes(vw[0], vw[1], vw[2], vw[3], vt0[0], vt0[1], vt0[2], vt0[3]);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const uint32_t pair = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(vbuf + off));
        int dummy;
        unpack_e2m1_x2_8(pair, vw[u], dummy);
        off += CELL_BYTES;
    }
    transpose_4x4_bytes(vw[0], vw[1], vw[2], vw[3], vt1[0], vt1[1], vt1[2], vt1[3]);
}

__device__ __forceinline__ void pv_dp4a_query_128d_q4_plo(
    float p_src, int q_in_grp, int sub_idx, int blk_idx,
    float v_sc0, float v_sc1,
    const int (&vt0)[4], const int (&vt1)[4], float (&acc_q)[4]) {
    const float w0 = __shfl_sync(0xffffffffu, p_src, q_in_grp * 8 + sub_idx) * v_sc0;
    const float w1 = __shfl_sync(0xffffffffu, p_src, q_in_grp * 8 + 4 + sub_idx) * v_sc1;
    float w_max = fmaxf(w0, w1);
    w_max = fmaxf(w_max, __shfl_xor_sync(0xffffffffu, w_max, 1));
    w_max = fmaxf(w_max, __shfl_xor_sync(0xffffffffu, w_max, 2));
    const float inv_w = (w_max > 0.0f) ? (255.0f / w_max) : 0.0f;
    const float q0_f = w0 * inv_w;
    const float q1_f = w1 * inv_w;
    const uint32_t q0 = min(__float2uint_rn(q0_f), 255u);
    const uint32_t q1 = min(__float2uint_rn(q1_f), 255u);

    const uint32_t q0_n1 = __shfl_xor_sync(0xffffffffu, q0, 1);
    const uint32_t p0_01 = __byte_perm(q0, q0_n1, 0x0040u);
    const uint32_t p0_23 = __shfl_xor_sync(0xffffffffu, p0_01, 2);
    const uint32_t pw0_own = __byte_perm(p0_01, p0_23, 0x5410u);

    const uint32_t q1_n1 = __shfl_xor_sync(0xffffffffu, q1, 1);
    const uint32_t p1_01 = __byte_perm(q1, q1_n1, 0x0040u);
    const uint32_t p1_23 = __shfl_xor_sync(0xffffffffu, p1_01, 2);
    const uint32_t pw1_own = __byte_perm(p1_01, p1_23, 0x5410u);

    const uint32_t pw0 = __shfl_sync(0xffffffffu, pw0_own, blk_idx * 4);
    const uint32_t pw1 = __shfl_sync(0xffffffffu, pw1_own, blk_idx * 4);
    const float w_sc = w_max * (0.5f / 255.0f);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int id = dp4a_u8s8(pw0, vt0[e], dp4a_u8s8(pw1, vt1[e], 0));
        acc_q[e] = fmaf(static_cast<float>(id), w_sc, acc_q[e]);
    }

    // Conditional signed 8-bit P_lo residual when u8 rounding drops > 0.1% mass.
    float sum_f = q0_f + q1_f;
    float sum_q = static_cast<float>(q0 + q1);
    sum_f += __shfl_xor_sync(0xffffffffu, sum_f, 1);
    sum_f += __shfl_xor_sync(0xffffffffu, sum_f, 2);
    sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 1);
    sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 2);
    const bool need_lo = (sum_f > 0.0f) && (fabsf(sum_f - sum_q) > 0.001f * sum_f);
    if (__builtin_expect(__any_sync(0xffffffffu, need_lo) != 0, 0)) {
        const int r0 = magic_mul_round(q0_f - static_cast<float>(q0), 254.0f);
        const int r1 = magic_mul_round(q1_f - static_cast<float>(q1), 254.0f);
        const uint32_t r0_b = static_cast<uint32_t>(r0) & 0xFFu;
        const uint32_t r1_b = static_cast<uint32_t>(r1) & 0xFFu;
        const uint32_t r0_n1 = __shfl_xor_sync(0xffffffffu, r0_b, 1);
        const uint32_t rp0_01 = __byte_perm(r0_b, r0_n1, 0x0040u);
        const uint32_t rp0_23 = __shfl_xor_sync(0xffffffffu, rp0_01, 2);
        const int rw0_own = static_cast<int>(__byte_perm(rp0_01, rp0_23, 0x5410u));

        const uint32_t r1_n1 = __shfl_xor_sync(0xffffffffu, r1_b, 1);
        const uint32_t rp1_01 = __byte_perm(r1_b, r1_n1, 0x0040u);
        const uint32_t rp1_23 = __shfl_xor_sync(0xffffffffu, rp1_01, 2);
        const int rw1_own = static_cast<int>(__byte_perm(rp1_01, rp1_23, 0x5410u));

        const int rw0 = __shfl_sync(0xffffffffu, rw0_own, blk_idx * 4);
        const int rw1 = __shfl_sync(0xffffffffu, rw1_own, blk_idx * 4);
        const float r_sc = w_sc * (1.0f / 254.0f);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int id = dp4a_s32(rw0, vt0[e], dp4a_s32(rw1, vt1[e], 0));
            acc_q[e] = fmaf(static_cast<float>(id), r_sc, acc_q[e]);
        }
    }
}

// 2x2 Q+D Quad-Split over Inkwell's 576-byte NVFP4 slab.
// grid = (rows, 2, split_cap), block = 256 (2 quads x 4 warps).
extern "C" __global__ void __launch_bounds__(256, 4)
q4v8_decode_nvfp4_dsplit(
    const uint8_t* __restrict__ slab,
    const int* __restrict__ slot_ids,
    const int* __restrict__ counts,
    const float* __restrict__ Q,
    const float* __restrict__ gate,
    float* __restrict__ out,
    float* __restrict__ partial,
    int slots, int split_cap) {
    constexpr int G_CT = 8;
    constexpr int G_LOCAL = 4;
    constexpr int E_LOCAL = 4;
    constexpr int TOKS = 8;
    constexpr int CELL_BYTES = 144;    // 128B codes + 16B scales (9 uint4)
    constexpr int BUF_STRIDE = 1152;   // TOKS * CELL_BYTES (72 uint4)
    constexpr int STRIDE_T = 16;

    const int row = blockIdx.x;
    const int kh = blockIdx.y;
    const int split_id = blockIdx.z;

    const int raw_count = counts[row];
    const bool dense = raw_count < 0;
    const int n_ids = dense ? min(-raw_count, slots) : max(0, min(raw_count, ID_STRIDE));
    const int n_splits = max(1, min(split_cap, (n_ids + 31) / 32));
    if (split_id >= n_splits) return;
    const int* const ids_row = dense ? nullptr : (slot_ids + static_cast<long long>(row) * ID_STRIDE);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int quad = warp >> 2;
    const int w_in_q = warp & 3;
    const int w_q = w_in_q >> 1;
    const int w_d = w_in_q & 1;
    const int tid_q = (w_in_q << 5) | lane;
    const int lane_v = (w_d << 5) | lane;

    const int tokens_per_split = ((n_ids + n_splits - 1) / n_splits + TOKS - 1) / TOKS * TOKS;
    const int t_start = split_id * tokens_per_split;
    const int t_end = min(t_start + tokens_per_split, n_ids);

    __shared__ int sq[G_CT][8][8];
    __shared__ float sq_sc[G_CT][8];
    __shared__ float s_score[2][2][2][G_CT][TOKS];
    __shared__ int s_valid[2][2][TOKS];

    union SharedStage {
        struct {
            uint8_t k[2][BUF_STRIDE];
            uint8_t v[2][2][BUF_STRIDE];
        } buf;
        struct {
            float m[2][2][2];
            float l[2][2][2];
            float acc[2][2][2][E_LOCAL][32];
        } merge;
    };
    __shared__ __align__(16) SharedStage s_stage;

    // Step 1: Quantize all 8 GQA query heads for (row, kh).
    // K is unpacked as 2 * E2M1 signed int8, so fold 0.5f into q_scale_factor.
    const float q_scale_factor = ATTN_SCALE * 0.5f * kLog2E;
    const int q_blk32 = lane >> 2;
    const int q_lane_in_blk = lane & 3;
    {
        const int q = warp;
        const int h_q = kh * GQA + q;
        const float* q_ptr = Q + static_cast<size_t>(row) * ROW_ELEMS + h_q * HEAD_DIM + lane * 8;
        float qf[8];
        float amax = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            qf[e] = __ldg(&q_ptr[e]);
            amax = fmaxf(amax, fabsf(qf[e]));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const float sc = (amax * (1.0f / 127.0f)) * q_scale_factor;
        sq[q][q_lane_in_blk * 2 + 0][q_blk32] = pack4_i8(
            magic_mul_round(qf[0], inv_s), magic_mul_round(qf[1], inv_s),
            magic_mul_round(qf[2], inv_s), magic_mul_round(qf[3], inv_s));
        sq[q][q_lane_in_blk * 2 + 1][q_blk32] = pack4_i8(
            magic_mul_round(qf[4], inv_s), magic_mul_round(qf[5], inv_s),
            magic_mul_round(qf[6], inv_s), magic_mul_round(qf[7], inv_s));
        if (q_lane_in_blk == 0) sq_sc[q][q_blk32] = sc;
    }
    __syncthreads();

    float m_g = -FLT_MAX;
    float l_g = 0.0f;
    float acc[G_LOCAL][E_LOCAL];
#pragma unroll
    for (int q = 0; q < G_LOCAL; ++q)
#pragma unroll
        for (int e = 0; e < E_LOCAL; ++e) acc[q][e] = 0.0f;

    const int q_base = w_q * G_LOCAL;
    const int tok_k = lane >> 2;
    const int blk_local = lane & 3;
    const int blk_k = w_d * 4 + blk_local;
    const int g_lane = lane >> 3;
    const int u_tok = lane & 7;
    const int bar_id = quad + 1;
    const int pv_blk_idx = lane >> 2;
    const int pv_sub_idx = lane & 3;

    uint8_t* const kbuf = s_stage.buf.k[quad];
    uint4* const kbuf4 = reinterpret_cast<uint4*>(kbuf);

    int t_base = t_start + quad * TOKS;
    int cur = 0;

    // Precompute staging coordinates: 72 threads = 8 tokens x 9 uint4
    const int st_tok = tid_q / 9;
    const int st_u4 = tid_q - st_tok * 9;
    const bool st_is_sc = (st_u4 == 8);

#pragma unroll 1
    for (; t_base < t_end; t_base += STRIDE_T) {
        uint8_t* const vbuf = s_stage.buf.v[quad][cur];
        uint4* const vbuf4 = reinterpret_cast<uint4*>(vbuf);

        if (tid_q < 72) {
            const int t_idx = t_base + st_tok;
            const int slot = (t_idx < t_end) ? (dense ? t_idx : __ldg(ids_row + t_idx)) : -1;
            const bool live = (slot >= 0 && slot < slots);
            if (live) {
                const uint4* const ksrc = st_is_sc
                    ? reinterpret_cast<const uint4*>(nvfp4_scales_ptr(slab, slot, kh, false))
                    : reinterpret_cast<const uint4*>(nvfp4_codes_ptr(slab, slot, kh, false)) + st_u4;
                const uint4* const vsrc = st_is_sc
                    ? reinterpret_cast<const uint4*>(nvfp4_scales_ptr(slab, slot, kh, true))
                    : reinterpret_cast<const uint4*>(nvfp4_codes_ptr(slab, slot, kh, true)) + st_u4;
                kbuf4[tid_q] = __ldg(ksrc);
                vbuf4[tid_q] = __ldg(vsrc);
            } else {
                kbuf4[tid_q] = make_uint4(0u, 0u, 0u, 0u);
                vbuf4[tid_q] = make_uint4(0u, 0u, 0u, 0u);
            }
            if (st_u4 == 0) s_valid[quad][cur][st_tok] = live ? 1 : 0;
        }
        asm volatile("bar.sync %0, 128;" :: "r"(bar_id) : "memory");

        // Q x K^T: 32 dims (16B codes + 2B scales) per lane
        const int k_off = tok_k * CELL_BYTES;
        const uint32_t* const kp = reinterpret_cast<const uint32_t*>(kbuf + k_off + blk_k * 16);
        const uint16_t ksc_two = *reinterpret_cast<const uint16_t*>(kbuf + k_off + 128 + blk_k * 2);
        const float kd0 = ue4m3_q4(ksc_two & 0xFFu);
        const float kd1 = ue4m3_q4(ksc_two >> 8);
        int k_w[8];
        unpack_e2m1_x2_8(kp[0], k_w[0], k_w[1]);
        unpack_e2m1_x2_8(kp[1], k_w[2], k_w[3]);
        unpack_e2m1_x2_8(kp[2], k_w[4], k_w[5]);
        unpack_e2m1_x2_8(kp[3], k_w[6], k_w[7]);

#pragma unroll
        for (int ql = 0; ql < G_LOCAL; ++ql) {
            const int q = q_base + ql;
            int dot0 = 0, dot1 = 0;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                dot0 = dp4a_s32(sq[q][w][blk_k], k_w[w], dot0);
                dot1 = dp4a_s32(sq[q][w + 4][blk_k], k_w[w + 4], dot1);
            }
            float partial = sq_sc[q][blk_k] * (static_cast<float>(dot0) * kd0 + static_cast<float>(dot1) * kd1);
            partial += __shfl_xor_sync(0xffffffffu, partial, 1);
            partial += __shfl_xor_sync(0xffffffffu, partial, 2);
            if (blk_local == 0) s_score[quad][cur][w_d][q][tok_k] = partial;
        }
        asm volatile("bar.sync %0, 128;" :: "r"(bar_id) : "memory");

        // Scalar base-2 softmax + hole/nonfinite mask
        const int q_lane = q_base + g_lane;
        const bool live_u = (s_valid[quad][cur][u_tok] != 0);
        float s_val = live_u
            ? (s_score[quad][cur][0][q_lane][u_tok] + s_score[quad][cur][1][q_lane][u_tok])
            : -FLT_MAX;
        if (!isfinite(s_val)) s_val = -FLT_MAX;

        float m_tile = s_val;
        m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));
        m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 2));
        m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 4));

        const bool grp_active = (m_tile > -1e20f);
        const bool need_rescale = grp_active && (m_tile > m_g);
        const bool any_rescale = (__any_sync(0xffffffffu, need_rescale) != 0);
        const float m_new_g = need_rescale ? m_tile : m_g;
        const float p_lane = (grp_active && s_val > -1e20f) ? ex2_approx(s_val - m_new_g) : 0.0f;

        float l_tile = p_lane;
        l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 1);
        l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 2);
        l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 4);

        if (any_rescale) {
            const float corr_lane = need_rescale
                ? ((m_g > -1e20f) ? ex2_approx(m_g - m_new_g) : 0.0f)
                : 1.0f;
            if (grp_active) {
                m_g = m_new_g;
                l_g = l_g * corr_lane + l_tile;
            }
#pragma unroll
            for (int ql = 0; ql < G_LOCAL; ++ql) {
                const float cr = __shfl_sync(0xffffffffu, corr_lane, ql * TOKS);
#pragma unroll
                for (int e = 0; e < E_LOCAL; ++e) acc[ql][e] *= cr;
            }
        } else if (grp_active) {
            l_g += l_tile;
        }

        if (__any_sync(0xffffffffu, grp_active) != 0) {
            int vt0[4], vt1[4];
            load_vt_8tok_128d_q4(vbuf, lane_v, vt0, vt1);
            const int b16_off = 128 + (w_d * 8 + pv_blk_idx);
            const float v_sc0 = ue4m3_q4(vbuf[pv_sub_idx * CELL_BYTES + b16_off]);
            const float v_sc1 = ue4m3_q4(vbuf[(pv_sub_idx + 4) * CELL_BYTES + b16_off]);
#pragma unroll
            for (int ql = 0; ql < G_LOCAL; ++ql) {
                pv_dp4a_query_128d_q4_plo(p_lane, ql, pv_sub_idx, pv_blk_idx, v_sc0, v_sc1, vt0, vt1, acc[ql]);
            }
        }
        cur ^= 1;
    }

    // Step 3: Cross-quad softmax merge
    __syncthreads();
    for (int ql = 0; ql < G_LOCAL; ++ql) {
        const int q = q_base + ql;
        const int src = ql * TOKS;
        const float mq = __shfl_sync(0xffffffffu, m_g, src);
        const float lq = __shfl_sync(0xffffffffu, l_g, src);
        if (lane == 0) {
            s_stage.merge.m[w_q][w_d][quad] = mq;
            s_stage.merge.l[w_q][w_d][quad] = lq;
        }
#pragma unroll
        for (int e = 0; e < E_LOCAL; ++e)
            s_stage.merge.acc[w_q][w_d][quad][e][lane] = acc[ql][e];
        __syncthreads();

        if (quad == 0) {
            const float m_cta = fmaxf(s_stage.merge.m[w_q][w_d][0], s_stage.merge.m[w_q][w_d][1]);
            float l_cta = 0.0f;
            float acc_cta[E_LOCAL] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (m_cta > -1e20f) {
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const float lp = s_stage.merge.l[w_q][w_d][p];
                    if (lp > 0.0f) {
                        const float sp = ex2_approx(s_stage.merge.m[w_q][w_d][p] - m_cta);
                        l_cta += sp * lp;
#pragma unroll
                        for (int e = 0; e < E_LOCAL; ++e)
                            acc_cta[e] = fmaf(sp, s_stage.merge.acc[w_q][w_d][p][e][lane], acc_cta[e]);
                    }
                }
            }
            const int h_q = kh * GQA + q;
            const int d_off = w_d * 128 + lane * E_LOCAL;
            if (n_splits == 1) {
                const float inv_l = (l_cta > 0.0f) ? (1.0f / l_cta) : 0.0f;
                const size_t at = static_cast<size_t>(row) * ROW_ELEMS + h_q * HEAD_DIM + d_off;
#pragma unroll
                for (int e = 0; e < E_LOCAL; ++e)
                    out[at + e] = acc_cta[e] * inv_l * __ldg(&gate[at + e]);
            } else {
                const size_t p_idx = (static_cast<size_t>(row) * N_HEAD + h_q) * split_cap + split_id;
                float* const p = partial + p_idx * (HEAD_DIM + 2);
                if (w_d == 0 && lane == 0) {
                    p[0] = (m_cta > -1e20f) ? (m_cta * kLn2) : -FLT_MAX;
                    p[1] = l_cta;
                }
#pragma unroll
                for (int e = 0; e < E_LOCAL; ++e)
                    p[2 + d_off + e] = acc_cta[e];
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void
q4v8_decode_nvfp4_combine(const float* __restrict__ partial, const float* __restrict__ gate,
                          float* __restrict__ out, const int* __restrict__ counts,
                          int slots, int split_cap) {
    const int h_q = blockIdx.x;
    const int row = blockIdx.y;
    const int raw_count = counts[row];
    const int n_ids = (raw_count < 0) ? min(-raw_count, slots) : max(0, min(raw_count, ID_STRIDE));
    const int n_splits = max(1, min(split_cap, (n_ids + 31) / 32));
    if (n_splits == 1) return;

    const float* const base = partial + (static_cast<size_t>(row) * N_HEAD + h_q) * split_cap * (HEAD_DIM + 2);
    float m_all = -FLT_MAX;
    for (int s = 0; s < n_splits; ++s)
        m_all = fmaxf(m_all, base[s * (HEAD_DIM + 2)]);
    float l_all = 0.0f;
    if (m_all > -1e20f) {
        for (int s = 0; s < n_splits; ++s) {
            const float* const p = base + s * (HEAD_DIM + 2);
            if (p[1] > 0.0f && p[0] > -1e20f) l_all += p[1] * expf(p[0] - m_all);
        }
    }
    const int d = threadIdx.x;
    if (d < HEAD_DIM) {
        float tot = 0.0f;
        if (m_all > -1e20f) {
            for (int s = 0; s < n_splits; ++s) {
                const float* const p = base + s * (HEAD_DIM + 2);
                if (p[1] > 0.0f && p[0] > -1e20f) tot = fmaf(p[2 + d], expf(p[0] - m_all), tot);
            }
        }
        const float res = (l_all > 0.0f) ? (tot / l_all) : 0.0f;
        const size_t at = static_cast<size_t>(row) * ROW_ELEMS + h_q * HEAD_DIM + d;
        out[at] = res * gate[at];
    }
}

// ============================================================================
// PART 3: Pool-Major Multi-Query Sparse Prefill Attention (G=16, TILE_P=16)
//   - Groups G=16 consecutive sparse rows (16 warps = 512 threads, <= 128 regs,
//     0 B stack, 0 B spills) over their deduplicated union of 4-cell pools.
//   - Supports BOTH identity slabs AND arbitrary remapped kv_ram slab slots by
//     storing exact int4 (s0, s1, s2, s3) per unique pool.
//   - Falls back cleanly per-group (zero host sync!) if a group exceeds PM_MAX_U
//     or contains malformed/non-pool-aligned/colliding entries.
//   - Compiled without --use_fast_math or __expf; uses explicit PTX
//     ex2.approx.ftz.f32 and rcp.approx.ftz.f32 (matching Parts 1-2 above).
// ============================================================================

static constexpr int PM_G = 16;
static constexpr int PM_TILE_P = 16;
static constexpr int PM_MAX_U = 3584;
static constexpr int PM_HT_SIZE = 4096;

__device__ __forceinline__ float pm_rcp_approx(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 200)
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return 1.0f / x;
#endif
}

__device__ __forceinline__ unsigned pm_prmt_b32(unsigned a, unsigned b, unsigned sel) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 200)
    unsigned r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
#else
    return __byte_perm(a, b, sel);
#endif
}

__device__ __forceinline__ float pm_amax4(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

template <int TOP>
__device__ __forceinline__ float pm_lane_max(float v) {
#pragma unroll
    for (int off = TOP; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

template <int TOP>
__device__ __forceinline__ float pm_lane_sum(float v) {
#pragma unroll
    for (int off = TOP; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float pm_quant_inv(float amax) {
    return amax > 1e-30f ? 127.0f * pm_rcp_approx(amax) : 0.0f;
}

__device__ __forceinline__ int pm_quant_f4(float4 v, float inv) {
    return pack4_i8(magic_mul_round(v.x, inv), magic_mul_round(v.y, inv),
                    magic_mul_round(v.z, inv), magic_mul_round(v.w, inv));
}

__device__ __forceinline__ float pm_finite_or_masked(float s) {
    return fabsf(s) <= 1e29f ? s : -1e30f;
}

template <int N, int HALF>
__device__ __forceinline__ void pm_scatter_sum_i(int (&d)[N], int lane) {
    const bool upper = (lane & HALF) != 0;
#pragma unroll
    for (int i = 0; i < HALF; ++i) {
        const int keep = upper ? d[i + HALF] : d[i];
        const int send = upper ? d[i] : d[i + HALF];
        d[i] = keep + __shfl_xor_sync(0xffffffffu, send, HALF);
    }
}

__device__ __forceinline__ unsigned pm_nvfp4_req_byte4(unsigned code, float r) {
    const unsigned tlo = static_cast<unsigned>(pack4_i8(
        0, magic_mul_round(0.5f, r), magic_mul_round(1.0f, r), magic_mul_round(1.5f, r)));
    const unsigned thi = static_cast<unsigned>(pack4_i8(
        magic_mul_round(2.0f, r), magic_mul_round(3.0f, r),
        magic_mul_round(4.0f, r), magic_mul_round(6.0f, r)));
    const unsigned mag = __byte_perm(tlo, thi, code & 0x7777u);
    const unsigned sign = code & 0x8888u;
    const unsigned neg = pm_prmt_b32(0x00008000u, 0u, sign | (sign >> 3));
    const unsigned x = mag ^ neg;
    return ((x & 0x7f7f7f7fu) + (neg & 0x01010101u)) ^ (x & 0x80808080u);
}

__device__ __forceinline__ void pm_transpose4(const unsigned (&w)[4], int (&r)[4]) {
    transpose_4x4_bytes(
        static_cast<int>(w[0]), static_cast<int>(w[1]),
        static_cast<int>(w[2]), static_cast<int>(w[3]),
        r[0], r[1], r[2], r[3]);
}

extern "C" __global__ void __launch_bounds__(256, 1)
q4v8_sparse_pm_build(
    const int* __restrict__ ids,
    const int* __restrict__ counts,
    int4* __restrict__ u_slots,
    uint16_t* __restrict__ u_mask,
    int* __restrict__ u_count,
    int* __restrict__ u_overflow,
    int rows, int slots) {
    __shared__ int ht_key[PM_HT_SIZE];
    __shared__ uint32_t ht_val[PM_HT_SIZE];
    __shared__ int s_cnt;
    __shared__ int s_ovf;

    const int grp = blockIdx.x;
    const int r0 = grp * PM_G;
    const int tid = threadIdx.x;
    for (int i = tid; i < PM_HT_SIZE; i += blockDim.x) {
        ht_key[i] = -1;
        ht_val[i] = 0u;
    }
    if (tid == 0) {
        s_cnt = 0;
        s_ovf = 0;
    }
    __syncthreads();

    const int n_rows = min(PM_G, rows - r0);
    for (int it = tid; it < n_rows * 512; it += blockDim.x) {
        const int lr = it >> 9;
        const int p = it & 511;
        const int row = r0 + lr;
        const int raw_c = counts[row];
        if (raw_c < 0) {
            atomicExch(&s_ovf, 1);
            continue;
        }
        const int T = min(raw_c, ID_STRIDE);
        if ((p + 1) * 4 > T) continue;
        const int4 s4 = __ldg(reinterpret_cast<const int4*>(ids + static_cast<long long>(row) * ID_STRIDE + p * 4));
        if (s4.x < 0 || s4.x >= slots || s4.y < 0 || s4.y >= slots ||
            s4.z < 0 || s4.z >= slots || s4.w < 0 || s4.w >= slots) {
            atomicExch(&s_ovf, 1);
            continue;
        }
        const unsigned h = (static_cast<unsigned>(s4.x) * 2654435761u) >> 20;
        bool placed = false;
        for (int probe = 0; probe < 128; ++probe) {
            const unsigned slot = (h + probe) & (PM_HT_SIZE - 1);
            const int cur = ht_key[slot];
            if (cur == s4.x) {
                const unsigned bit = 1u << lr;
                if (atomicOr(&ht_val[slot], bit) & bit) atomicExch(&s_ovf, 1);
                placed = true;
                break;
            }
            if (cur == -1) {
                const int old = atomicCAS(&ht_key[slot], -1, s4.x);
                if (old == -1 || old == s4.x) {
                    const unsigned bit = 1u << lr;
                    if (atomicOr(&ht_val[slot], bit) & bit) atomicExch(&s_ovf, 1);
                    placed = true;
                    break;
                }
            }
        }
        if (!placed) atomicExch(&s_ovf, 1);
    }
    __syncthreads();

    if (s_ovf) {
        if (tid == 0) {
            u_count[grp] = 0;
            u_overflow[grp] = 1;
        }
        return;
    }

    int4* const dst_s = u_slots + static_cast<size_t>(grp) * PM_MAX_U;
    uint16_t* const dst_m = u_mask + static_cast<size_t>(grp) * PM_MAX_U;
    for (int i = tid; i < PM_HT_SIZE; i += blockDim.x) {
        const int key = ht_key[i];
        if (key >= 0) {
            const int out_i = atomicAdd(&s_cnt, 1);
            if (out_i < PM_MAX_U) {
                dst_m[out_i] = static_cast<uint16_t>(ht_val[i]);
                dst_s[out_i] = make_int4(key, -1, -1, -1);
                ht_val[i] = static_cast<uint32_t>(out_i);
            } else {
                atomicExch(&s_ovf, 1);
            }
        }
    }
    __syncthreads();

    if (s_ovf) {
        if (tid == 0) {
            u_count[grp] = 0;
            u_overflow[grp] = 1;
        }
        return;
    }

    // Pass 2: populate and verify exact (y, z, w) slots for every pool entry (race-free).
    for (int it = tid; it < n_rows * 512; it += blockDim.x) {
        const int lr = it >> 9;
        const int p = it & 511;
        const int row = r0 + lr;
        const int T = min(counts[row], ID_STRIDE);
        if ((p + 1) * 4 > T) continue;
        const int4 s4 = __ldg(reinterpret_cast<const int4*>(ids + static_cast<long long>(row) * ID_STRIDE + p * 4));
        const unsigned h = (static_cast<unsigned>(s4.x) * 2654435761u) >> 20;
        for (int probe = 0; probe < 128; ++probe) {
            const unsigned slot = (h + probe) & (PM_HT_SIZE - 1);
            if (ht_key[slot] == s4.x) {
                const uint32_t idx = ht_val[slot];
                const int oy = atomicCAS(&dst_s[idx].y, -1, s4.y);
                const int oz = atomicCAS(&dst_s[idx].z, -1, s4.z);
                const int ow = atomicCAS(&dst_s[idx].w, -1, s4.w);
                if ((oy != -1 && oy != s4.y) || (oz != -1 && oz != s4.z) || (ow != -1 && ow != s4.w)) {
                    atomicExch(&s_ovf, 1);
                }
                break;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        u_overflow[grp] = s_ovf;
        u_count[grp] = s_ovf ? 0 : s_cnt;
    }
}

extern "C" __global__ void __launch_bounds__(PM_G * 32, 1)
q4v8_sparse_pm_nvfp4(
    const uint8_t* __restrict__ kv,
    const int* __restrict__ ids,
    const int* __restrict__ counts,
    const int4* __restrict__ u_slots,
    const uint16_t* __restrict__ u_mask,
    const int* __restrict__ u_count,
    const int* __restrict__ u_overflow,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int rows, int slots) {
    constexpr int TILE_P = PM_TILE_P;
    constexpr int TILE_K = TILE_P * 4;
    constexpr int WORDS = HEAD_DIM / 4;
    constexpr int N_THREADS = PM_G * 32;
    constexpr float kMasked = -1e30f;
    constexpr float kResidualTol = 0.005f;
    constexpr float kPmResScale = 254.0f;
    constexpr float kInv127 = 1.0f / 127.0f;
    constexpr float kInv255 = 1.0f / 255.0f;

    __shared__ __align__(16) int s_k[TILE_K * WORDS];
    __shared__ __align__(16) int s_v[TILE_P * HEAD_DIM];
    __shared__ __align__(16) float s_ksc[TILE_K];
    __shared__ __align__(16) float s_vsc[TILE_P * 16];
    __shared__ uint16_t s_pmask[TILE_P];
    __shared__ float s_qs[PM_G * GQA];

    const int grp = blockIdx.x;
    const int kh = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = grp * PM_G + warp;
    const bool row_valid = (row < rows);
    if (u_overflow[grp]) return;

    const int U = u_count[grp];
    const int4* const g_slots = u_slots + static_cast<size_t>(grp) * PM_MAX_U;
    const uint16_t* const g_mask = u_mask + static_cast<size_t>(grp) * PM_MAX_U;

    int q0[GQA], q1[GQA];
    const float q_factor = kInv127 * ATTN_SCALE * kLog2E;
    if (row_valid) {
#pragma unroll
        for (int h = 0; h < GQA; ++h) {
            const float4* src = reinterpret_cast<const float4*>(
                q + static_cast<size_t>(row) * ROW_ELEMS + (kh * GQA + h) * HEAD_DIM + lane * 8);
            const float4 qa = __ldg(src);
            const float4 qb = __ldg(src + 1);
            const float amax = pm_lane_max<16>(fmaxf(pm_amax4(qa), pm_amax4(qb)));
            const float inv = pm_quant_inv(amax);
            q0[h] = pm_quant_f4(qa, inv);
            q1[h] = pm_quant_f4(qb, inv);
            if (lane == 0) s_qs[warp * GQA + h] = amax * q_factor;
        }
    }
    float O[GQA][8];
#pragma unroll
    for (int h = 0; h < GQA; ++h)
#pragma unroll
        for (int d = 0; d < 8; ++d) O[h][d] = 0.0f;

    float m_own = kMasked;
    float l_own = 0.0f;
    __syncthreads();

    const unsigned warp_bit = 1u << warp;
    const int k_blk_lane = lane >> 1;
    const int h_own = lane >> 2;
    const float qs_h = row_valid ? s_qs[warp * GQA + h_own] : 0.0f;
    const int bshift = (lane & 3) * 8;

    for (int p0 = 0; p0 < U; p0 += TILE_P) {
        const int np = min(TILE_P, U - p0);
        if (tid < TILE_P) s_pmask[tid] = (tid < np) ? __ldg(g_mask + p0 + tid) : 0;

        // Stage K (per-key requantized int8, unconditional warp max reduction)
        for (int it = tid; it < TILE_K * 16; it += N_THREADS) {
            const int key = it >> 4;
            const int blk = it & 15;
            const int pool = key >> 2;
            const bool live = (pool < np);
            unsigned sc = 0u;
            uint2 c = make_uint2(0u, 0u);
            if (live) {
                const int4 sl4 = __ldg(g_slots + p0 + pool);
                const int k_in_p = key & 3;
                const int sl = k_in_p < 2 ? (k_in_p == 0 ? sl4.x : sl4.y) : (k_in_p == 2 ? sl4.z : sl4.w);
                c = __ldg(reinterpret_cast<const uint2*>(nvfp4_codes_ptr(kv, sl, kh, false) + blk * 8));
                sc = __ldg(nvfp4_scales_ptr(kv, sl, kh, false) + blk);
            }
            unsigned smax = (sc < 127u) ? sc : 0u;
            smax = max(smax, __shfl_xor_sync(0xffffffffu, smax, 8));
            smax = max(smax, __shfl_xor_sync(0xffffffffu, smax, 4));
            smax = max(smax, __shfl_xor_sync(0xffffffffu, smax, 2));
            smax = max(smax, __shfl_xor_sync(0xffffffffu, smax, 1));
            if (live) {
                const float amax = 6.0f * ue4m3_q4(smax);
                const float r = ue4m3_q4(sc) * pm_quant_inv(amax);
                *reinterpret_cast<int4*>(&s_k[key * WORDS + blk * 4]) = make_int4(
                    static_cast<int>(pm_nvfp4_req_byte4(c.x, r)),
                    static_cast<int>(pm_nvfp4_req_byte4(c.x >> 16, r)),
                    static_cast<int>(pm_nvfp4_req_byte4(c.y, r)),
                    static_cast<int>(pm_nvfp4_req_byte4(c.y >> 16, r)));
                if (blk == 0) s_ksc[key] = amax * kInv127;
            }
        }

        // Single-pass transposed V staging with per-pool per-16-dim block scales
        // (4-key blast radius prevents unattended sink/outlier cells from crushing normal V values).
        for (int it = tid; it < TILE_P * 64; it += N_THREADS) {
            const int pool = it >> 6;
            const int v_at = it & 63;
            const int blk = v_at >> 2;
            if (pool < np) {
                const int4 sl4 = __ldg(g_slots + p0 + pool);
                const int sarr[4] = {sl4.x, sl4.y, sl4.z, sl4.w};
                unsigned sc4[4], code4[4];
                unsigned smax = 0u;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    code4[k] = __ldg(reinterpret_cast<const unsigned short*>(
                        nvfp4_codes_ptr(kv, sarr[k], kh, true) + v_at * 2));
                    sc4[k] = __ldg(nvfp4_scales_ptr(kv, sarr[k], kh, true) + blk);
                    if (sc4[k] < 127u && sc4[k] > smax) smax = sc4[k];
                }
                const float vmax = 6.0f * ue4m3_q4(smax);
                const float inv = pm_quant_inv(vmax);
                unsigned w[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    w[k] = pm_nvfp4_req_byte4(code4[k], ue4m3_q4(sc4[k]) * inv);
                }
                int vw[4];
                pm_transpose4(w, vw);
                *reinterpret_cast<int4*>(&s_v[pool * HEAD_DIM + v_at * 4]) =
                    make_int4(vw[0], vw[1], vw[2], vw[3]);
                if ((v_at & 3) == 0) s_vsc[pool * 16 + blk] = vmax * kInv127;
            }
        }
        __syncthreads();

        unsigned my_mask = 0u;
        if (row_valid) {
#pragma unroll
            for (int p = 0; p < TILE_P; ++p) {
                if (s_pmask[p] & warp_bit) my_mask |= (1u << p);
            }
        }

        while (my_mask != 0u) {
            const int p = __ffs(my_mask) - 1;
            my_mask &= (my_mask - 1u);
            const int key0 = p * 4;
            int2 kw[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                kw[k] = *reinterpret_cast<const int2*>(&s_k[(key0 + k) * WORDS + lane * 2]);
            }

            int dot[GQA * 4];
#pragma unroll
            for (int h = 0; h < GQA; ++h) {
                const int qa = q0[h], qb = q1[h];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    dot[h * 4 + k] = dp4a_s32(qb, kw[k].y, dp4a_s32(qa, kw[k].x, 0));
                }
            }
            pm_scatter_sum_i<32, 16>(dot, lane);
            pm_scatter_sum_i<32, 8>(dot, lane);
            pm_scatter_sum_i<32, 4>(dot, lane);
            pm_scatter_sum_i<32, 2>(dot, lane);
            pm_scatter_sum_i<32, 1>(dot, lane);

            const float s = pm_finite_or_masked(
                magic_i2f(dot[0] + kMagicI) * (s_ksc[key0 + (lane & 3)] * qs_h));
            const float tile_m = pm_lane_max<2>(s);
            if (__builtin_expect(__any_sync(0xffffffffu, tile_m > kMasked) == 0, 0)) continue;

            const float p_val = (s > kMasked) ? ex2_approx(s - tile_m) : 0.0f;
            const int u = magic_mul_round(p_val, 255.0f);
            const float sum_f = pm_lane_sum<2>(p_val);
            unsigned pw = (static_cast<unsigned>(u) & 255u) << bshift;
            pw |= __shfl_xor_sync(0xffffffffu, pw, 1);
            pw |= __shfl_xor_sync(0xffffffffu, pw, 2);
            const unsigned sum_u = dp4a_u32(pw, 0x01010101u, 0u);
            const float sum_q = magic_i2f(static_cast<int>(sum_u) + kMagicI);
            const bool need_lo = (sum_f > 0.0f) && (fabsf(sum_f - sum_q * kInv255) > kResidualTol * sum_f);

            const float m_prev = __shfl_sync(0xffffffffu, m_own, h_own * 4);
            const bool live_h = (tile_m > kMasked);
            const float delta = tile_m - m_prev;
            const float e = ex2_approx(-fabsf(delta));
            const bool up = live_h && (delta > 0.0f);
            const float cr = up ? e : 1.0f;
            const float wt = live_h ? (up ? 1.0f : e) : 0.0f;
            const float psc = wt * kInv255;
            if ((lane & 3) == 0) {
                m_own = up ? tile_m : m_own;
                l_own = fmaf(l_own, cr, need_lo ? wt * sum_f : psc * sum_q);
            }
            const bool any_up = (__any_sync(0xffffffffu, up) != 0);
            const bool any_lo = (__any_sync(0xffffffffu, need_lo) != 0);
            unsigned rw = 0u;
            if (__builtin_expect(any_lo, 0)) {
                if (need_lo) {
                    const int ri = magic_mul_round(fmaf(p_val, 255.0f, -magic_i2f(u)), kPmResScale);
                    rw = (static_cast<unsigned>(ri) & 255u) << bshift;
                }
                rw |= __shfl_xor_sync(0xffffffffu, rw, 1);
                rw |= __shfl_xor_sync(0xffffffffu, rw, 2);
            }
            const int4* const vsrc = reinterpret_cast<const int4*>(&s_v[p * HEAD_DIM + lane * 8]);
            const int4 va = vsrc[0], vb = vsrc[1];
            const int vw[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
            const float v_sc = s_vsc[p * 16 + k_blk_lane];
#pragma unroll
            for (int h = 0; h < GQA; ++h) {
                const int sl = h * 4;
                const unsigned ph = __shfl_sync(0xffffffffu, pw, sl);
                const float hsc = __shfl_sync(0xffffffffu, psc, sl) * v_sc;
                int acc[8];
#pragma unroll
                for (int d = 0; d < 8; ++d) acc[d] = dp4a_u8s8(ph, vw[d], kMagicI);
                if (__builtin_expect(any_up, 0)) {
                    const float hc = __shfl_sync(0xffffffffu, cr, sl);
#pragma unroll
                    for (int d = 0; d < 8; ++d) O[h][d] = fmaf(magic_i2f(acc[d]), hsc, O[h][d] * hc);
                } else {
#pragma unroll
                    for (int d = 0; d < 8; ++d) O[h][d] = fmaf(magic_i2f(acc[d]), hsc, O[h][d]);
                }
            }
            if (__builtin_expect(any_lo, 0)) {
#pragma unroll
                for (int h = 0; h < GQA; ++h) {
                    const int sl = h * 4;
                    if (__shfl_sync(0xffffffffu, need_lo ? 1 : 0, sl)) {
                        const int pr = static_cast<int>(__shfl_sync(0xffffffffu, rw, sl));
                        const float rsc = __shfl_sync(0xffffffffu, psc, sl) * (v_sc * (1.0f / kPmResScale));
#pragma unroll
                        for (int d = 0; d < 8; ++d) {
                            O[h][d] = fmaf(magic_i2f(dp4a_s32(pr, vw[d], kMagicI)), rsc, O[h][d]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row_valid) {
        const int T = max(0, min(counts[row], ID_STRIDE));
        const int base_tail = min((T / 4) * 4, 512 * 4);
        for (int idx = base_tail; idx < T; ++idx) {
            const int sl = __ldg(ids + static_cast<long long>(row) * ID_STRIDE + idx);
            if (sl < 0 || sl >= slots) continue;
            const unsigned kc = __ldg(reinterpret_cast<const unsigned*>(
                nvfp4_codes_ptr(kv, sl, kh, false) + lane * 4));
            const float ksc = ue4m3_q4(__ldg(nvfp4_scales_ptr(kv, sl, kh, false) + k_blk_lane));
            const unsigned vc = __ldg(reinterpret_cast<const unsigned*>(
                nvfp4_codes_ptr(kv, sl, kh, true) + lane * 4));
            const float vsc = ue4m3_q4(__ldg(nvfp4_scales_ptr(kv, sl, kh, true) + k_blk_lane));
            int kw0, kw1, vw0, vw1;
            unpack_e2m1_x2_8(kc, kw0, kw1);
            unpack_e2m1_x2_8(vc, vw0, vw1);
            float vf[8];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                vf[b] = static_cast<float>(static_cast<signed char>((vw0 >> (b * 8)) & 0xFF)) * (0.5f * vsc);
                vf[b + 4] = static_cast<float>(static_cast<signed char>((vw1 >> (b * 8)) & 0xFF)) * (0.5f * vsc);
            }
#pragma unroll
            for (int h = 0; h < GQA; ++h) {
                const float qsh = s_qs[warp * GQA + h] * 0.5f;
                const float s = pm_finite_or_masked(pm_lane_sum<16>(
                    magic_i2f(dp4a_s32(q1[h], kw1, dp4a_s32(q0[h], kw0, kMagicI))) * (ksc * qsh)));
                if (s > kMasked) {
                    const float mp = __shfl_sync(0xffffffffu, m_own, h * 4);
                    const float delta = s - mp;
                    const float e = ex2_approx(-fabsf(delta));
                    const bool up = (delta > 0.0f);
                    const float cr = up ? e : 1.0f;
                    const float wt = up ? 1.0f : e;
                    if (lane == h * 4) {
                        m_own = up ? s : m_own;
                        l_own = fmaf(l_own, cr, wt);
                    }
#pragma unroll
                    for (int d = 0; d < 8; ++d) O[h][d] = fmaf(vf[d], wt, O[h][d] * cr);
                }
            }
        }
#pragma unroll
        for (int h = 0; h < GQA; ++h) {
            const size_t at = static_cast<size_t>(row) * ROW_ELEMS + (kh * GQA + h) * HEAD_DIM + lane * 8;
            const float4* const g = reinterpret_cast<const float4*>(gate + at);
            const float4 g0 = __ldg(g);
            const float4 g1 = __ldg(g + 1);
            const float lv = __shfl_sync(0xffffffffu, l_own, h * 4);
            const float inv_l = lv > 0.0f ? pm_rcp_approx(lv) : 0.0f;
            float4* const dst = reinterpret_cast<float4*>(out + at);
            dst[0] = make_float4(O[h][0] * inv_l * g0.x, O[h][1] * inv_l * g0.y,
                                 O[h][2] * inv_l * g0.z, O[h][3] * inv_l * g0.w);
            dst[1] = make_float4(O[h][4] * inv_l * g1.x, O[h][5] * inv_l * g1.y,
                                 O[h][6] * inv_l * g1.z, O[h][7] * inv_l * g1.w);
        }
    }
}

// Per-row exact fallback for any group flagged with u_overflow[grp] != 0.
// Exits immediately on normal (non-overflow) groups with zero host sync.
extern "C" __global__ void __launch_bounds__(256, 2)
q4v8_sparse_pm_fallback(
    const uint8_t* __restrict__ kv,
    const int* __restrict__ ids,
    const int* __restrict__ counts,
    const int* __restrict__ u_overflow,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int slots) {
    const int row = blockIdx.x;
    if (!u_overflow[row / PM_G]) return;
    const int kh = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int h = kh * GQA + (tid >> 5);
    const int raw_c = counts[row];
    const int T = (raw_c < 0) ? min(-raw_c, slots) : max(0, min(raw_c, ID_STRIDE));
    const bool dense = (raw_c < 0);
    const int* const ids_row = dense ? nullptr : (ids + static_cast<long long>(row) * ID_STRIDE);

    const size_t at = static_cast<size_t>(row) * ROW_ELEMS + h * HEAD_DIM + lane * 8;
    const float4* const q_src = reinterpret_cast<const float4*>(q + at);
    const float4 qa = __ldg(q_src);
    const float4 qb = __ldg(q_src + 1);
    const float q_amax = pm_lane_max<16>(fmaxf(pm_amax4(qa), pm_amax4(qb)));
    const float q_inv = pm_quant_inv(q_amax);
    const int q0 = pm_quant_f4(qa, q_inv);
    const int q1 = pm_quant_f4(qb, q_inv);
    const float qs = q_amax * ((1.0f / 127.0f) * ATTN_SCALE * 0.5f * kLog2E);
    const int k_blk_lane = lane >> 1;

    float O[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -1e30f;
    float l = 0.0f;
    for (int i = 0; i < T; ++i) {
        const int sl = dense ? i : __ldg(ids_row + i);
        if (sl < 0 || sl >= slots) continue;
        const unsigned kc = __ldg(reinterpret_cast<const unsigned*>(
            nvfp4_codes_ptr(kv, sl, kh, false) + lane * 4));
        const float ksc = ue4m3_q4(__ldg(nvfp4_scales_ptr(kv, sl, kh, false) + k_blk_lane));
        const unsigned vc = __ldg(reinterpret_cast<const unsigned*>(
            nvfp4_codes_ptr(kv, sl, kh, true) + lane * 4));
        const float vsc = ue4m3_q4(__ldg(nvfp4_scales_ptr(kv, sl, kh, true) + k_blk_lane));
        int kw0, kw1, vw0, vw1;
        unpack_e2m1_x2_8(kc, kw0, kw1);
        unpack_e2m1_x2_8(vc, vw0, vw1);
        const float s = pm_finite_or_masked(pm_lane_sum<16>(
            magic_i2f(dp4a_s32(q1, kw1, dp4a_s32(q0, kw0, kMagicI))) * (ksc * qs)));
        if (s > -1e30f) {
            const float delta = s - m;
            const float e = ex2_approx(-fabsf(delta));
            const bool up = (delta > 0.0f);
            const float cr = up ? e : 1.0f;
            const float wt = up ? 1.0f : e;
            m = up ? s : m;
            l = fmaf(l, cr, wt);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float v0 = static_cast<float>(static_cast<signed char>((vw0 >> (b * 8)) & 0xFF)) * (0.5f * vsc);
                const float v1 = static_cast<float>(static_cast<signed char>((vw1 >> (b * 8)) & 0xFF)) * (0.5f * vsc);
                O[b] = fmaf(v0, wt, O[b] * cr);
                O[b + 4] = fmaf(v1, wt, O[b + 4] * cr);
            }
        }
    }
    const float4* const g = reinterpret_cast<const float4*>(gate + at);
    const float4 g0 = __ldg(g);
    const float4 g1 = __ldg(g + 1);
    const float inv_l = l > 0.0f ? pm_rcp_approx(l) : 0.0f;
    float4* const dst = reinterpret_cast<float4*>(out + at);
    dst[0] = make_float4(O[0] * inv_l * g0.x, O[1] * inv_l * g0.y, O[2] * inv_l * g0.z, O[3] * inv_l * g0.w);
    dst[1] = make_float4(O[4] * inv_l * g1.x, O[5] * inv_l * g1.y, O[6] * inv_l * g1.z, O[7] * inv_l * g1.w);
}

} // namespace q4v8

// ============================================================================
// Module Runtime & Workspace Cache (fail-closed)
// ============================================================================

extern "C" {
extern const unsigned char ink_q4attnv8_cubin_start[];
extern const unsigned char ink_q4attnv8_cubin_end[];
}

static const int Q4V8_MAX_WS = 32;

struct Q4V8Workspace {
    bool used;
    bool in_flight;
    bool has_event;
    bool retired;
    int dev;
    cudaStream_t stream;
    int* ptr;
    cudaEvent_t done;
    size_t bytes;
};

struct Q4V8State {
    CUmodule mod = nullptr;
    CUfunction prepack_fp16 = nullptr;
    CUfunction prepack_nvfp4 = nullptr;
    CUfunction ring_fp16 = nullptr;
    CUfunction ring_nvfp4 = nullptr;
    CUfunction decode_nvfp4 = nullptr;
    CUfunction combine_nvfp4 = nullptr;
    CUfunction sparse_pm_build = nullptr;
    CUfunction sparse_pm_nvfp4 = nullptr;
    CUfunction sparse_pm_fallback = nullptr;
    int state = 0; // 0 uninit, 1 enabled, 2 disabled
    Q4V8Workspace ws[Q4V8_MAX_WS] = {};
    Q4V8Workspace pm_ws[Q4V8_MAX_WS] = {};
};

static Q4V8State g_v8;
static int g_ws_live = 0;
static pthread_mutex_t g_init_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_ws_mu = PTHREAD_MUTEX_INITIALIZER;

static bool env_disabled(const char* name) {
    const char* v = getenv(name);
    return v != nullptr && v[0] != '\0' && strcmp(v, "0") != 0;
}

static int init_locked() {
    int st = __atomic_load_n(&g_v8.state, __ATOMIC_RELAXED);
    if (st != 0) return st == 1;
    if (env_disabled("INKWELL_NO_Q4_ATTN_V8")) {
        __atomic_store_n(&g_v8.state, 2, __ATOMIC_RELEASE);
        return 0;
    }
    const size_t bytes = static_cast<size_t>(ink_q4attnv8_cubin_end - ink_q4attnv8_cubin_start);
    if (bytes == 0) {
        __atomic_store_n(&g_v8.state, 2, __ATOMIC_RELEASE);
        return 0;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        __atomic_store_n(&g_v8.state, 2, __ATOMIC_RELEASE);
        return 0;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || prop.major != 6) {
        __atomic_store_n(&g_v8.state, 2, __ATOMIC_RELEASE);
        return 0;
    }
    cudaFree(0);
    cuInit(0);
    CUresult r = cuModuleLoadData(&g_v8.mod, static_cast<const void*>(ink_q4attnv8_cubin_start));
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "q4attnv8: disabled: cuModuleLoadData error %d\n", static_cast<int>(r));
        __atomic_store_n(&g_v8.state, 2, __ATOMIC_RELEASE);
        return 0;
    }
    bool ok = true;
    ok &= cuModuleGetFunction(&g_v8.prepack_fp16, g_v8.mod, "q4v8_prepack_fp16") == CUDA_SUCCESS;
    ok &= cuModuleGetFunction(&g_v8.prepack_nvfp4, g_v8.mod, "q4v8_prepack_nvfp4") == CUDA_SUCCESS;
    ok &= cuModuleGetFunction(&g_v8.ring_fp16, g_v8.mod, "q4v8_ring_fp16") == CUDA_SUCCESS;
    ok &= cuModuleGetFunction(&g_v8.ring_nvfp4, g_v8.mod, "q4v8_ring_nvfp4") == CUDA_SUCCESS;
    ok &= cuModuleGetFunction(&g_v8.decode_nvfp4, g_v8.mod, "q4v8_decode_nvfp4_dsplit") == CUDA_SUCCESS;
    ok &= cuModuleGetFunction(&g_v8.combine_nvfp4, g_v8.mod, "q4v8_decode_nvfp4_combine") == CUDA_SUCCESS;
    ok &= cuModuleGetFunction(&g_v8.sparse_pm_build, g_v8.mod, "q4v8_sparse_pm_build") == CUDA_SUCCESS;
    ok &= cuModuleGetFunction(&g_v8.sparse_pm_nvfp4, g_v8.mod, "q4v8_sparse_pm_nvfp4") == CUDA_SUCCESS;
    ok &= cuModuleGetFunction(&g_v8.sparse_pm_fallback, g_v8.mod, "q4v8_sparse_pm_fallback") == CUDA_SUCCESS;
    if (!ok) {
        fprintf(stderr, "q4attnv8: disabled: cuModuleGetFunction failed\n");
        cuModuleUnload(g_v8.mod);
        g_v8.mod = nullptr;
        __atomic_store_n(&g_v8.state, 2, __ATOMIC_RELEASE);
        return 0;
    }
    __atomic_store_n(&g_v8.state, 1, __ATOMIC_RELEASE);
    if (getenv("INKWELL_Q4_MEMDBG") != nullptr)
        fprintf(stderr, "q4attnv8: enabled cubin=%zu bytes\n", bytes);
    return 1;
}

extern "C" int inkwell_q4_attn_v8_init() {
    const int st = __atomic_load_n(&g_v8.state, __ATOMIC_ACQUIRE);
    if (st != 0) return st == 1;
    pthread_mutex_lock(&g_init_mu);
    const int rc = init_locked();
    pthread_mutex_unlock(&g_init_mu);
    return rc;
}

static void free_slot_locked(Q4V8Workspace& w) {
    if (w.ptr != nullptr) {
        cudaFree(w.ptr);
        w.ptr = nullptr;
        __atomic_sub_fetch(&g_ws_live, 1, __ATOMIC_RELEASE);
    }
    if (w.done != nullptr) {
        cudaEventDestroy(w.done);
        w.done = nullptr;
    }
    w.used = false;
    w.in_flight = false;
    w.has_event = false;
    w.retired = false;
    w.dev = -1;
    w.stream = nullptr;
    w.bytes = 0;
}

static void reclaim_retired_locked(Q4V8Workspace* table, int dev) {
    for (int i = 0; i < Q4V8_MAX_WS; ++i) {
        Q4V8Workspace& w = table[i];
        if (!w.used || !w.retired || w.dev != dev) continue;
        if (!w.in_flight || (w.has_event && cudaEventQuery(w.done) == cudaSuccess)) {
            free_slot_locked(w);
        }
    }
}

static bool stream_is_capturing(cudaStream_t st) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone;
}

static Q4V8Workspace* get_workspace_locked(Q4V8Workspace* table, int dev, size_t need,
                                           cudaStream_t st, bool capturing) {
    // Never bind stream-table scratch pointers into a CUDA graph: a later
    // uncaptured launch on the same stream can grow and cudaFree them, and
    // callers must also avoid event queries / frees / allocs during capture.
    if (capturing) return nullptr;
    reclaim_retired_locked(table, dev);
    Q4V8Workspace* free_slot = nullptr;
    Q4V8Workspace* recycle_slot = nullptr;
    for (int i = 0; i < Q4V8_MAX_WS; ++i) {
        Q4V8Workspace& w = table[i];
        if (!w.used) {
            if (free_slot == nullptr) free_slot = &w;
            continue;
        }
        if (w.retired || w.dev != dev) continue;
        if (w.stream == st) {
            if (w.bytes >= need) return &w;
            if (w.in_flight) {
                cudaError_t err = w.has_event
                    ? cudaEventSynchronize(w.done)
                    : cudaStreamSynchronize(st);
                if (err != cudaSuccess) return nullptr;
            }
            cudaFree(w.ptr);
            w.ptr = nullptr;
            w.bytes = 0;
            w.in_flight = false;
            w.has_event = false;
            w.used = false;
            __atomic_sub_fetch(&g_ws_live, 1, __ATOMIC_RELEASE);
            int* fresh = nullptr;
            if (cudaMalloc(&fresh, need) != cudaSuccess || fresh == nullptr) {
                free_slot_locked(w);
                return nullptr;
            }
            if (w.done == nullptr &&
                cudaEventCreateWithFlags(&w.done, cudaEventDisableTiming) != cudaSuccess) {
                cudaFree(fresh);
                free_slot_locked(w);
                return nullptr;
            }
            w.used = true;
            w.ptr = fresh;
            w.bytes = need;
            __atomic_add_fetch(&g_ws_live, 1, __ATOMIC_RELEASE);
            return &w;
        }
        if (!w.in_flight || (w.has_event && cudaEventQuery(w.done) == cudaSuccess)) {
            if (recycle_slot == nullptr ||
                (recycle_slot->bytes < need && w.bytes >= need)) {
                recycle_slot = &w;
            }
        }
    }
    // Check capacity and recycle completed slots BEFORE calling cudaMalloc.
    Q4V8Workspace* target = (free_slot != nullptr) ? free_slot : recycle_slot;
    if (target == nullptr) return nullptr;
    if (target->used && target->ptr != nullptr) {
        if (target->bytes >= need) {
            target->stream = st;
            target->in_flight = false;
            target->has_event = false;
            target->retired = false;
            return target;
        }
        cudaFree(target->ptr);
        target->ptr = nullptr;
        target->bytes = 0;
        target->in_flight = false;
        target->has_event = false;
        target->stream = nullptr;
        target->retired = false;
        target->used = false;
        __atomic_sub_fetch(&g_ws_live, 1, __ATOMIC_RELEASE);
    }
    int* fresh = nullptr;
    if (cudaMalloc(&fresh, need) != cudaSuccess || fresh == nullptr) {
        free_slot_locked(*target);
        return nullptr;
    }
    if (target->done == nullptr &&
        cudaEventCreateWithFlags(&target->done, cudaEventDisableTiming) != cudaSuccess) {
        cudaFree(fresh);
        free_slot_locked(*target);
        return nullptr;
    }
    target->used = true;
    target->in_flight = false;
    target->has_event = false;
    target->retired = false;
    target->dev = dev;
    target->stream = st;
    target->ptr = fresh;
    target->bytes = need;
    __atomic_add_fetch(&g_ws_live, 1, __ATOMIC_RELEASE);
    return target;
}

static void release_stream_table_locked(Q4V8Workspace* table, int dev, cudaStream_t st) {
    reclaim_retired_locked(table, dev);
    for (int i = 0; i < Q4V8_MAX_WS; ++i) {
        Q4V8Workspace& w = table[i];
        if (!w.used || w.retired || w.dev != dev || w.stream != st) continue;
        if (!w.in_flight) {
            free_slot_locked(w);
        } else if (w.has_event) {
            if (cudaEventQuery(w.done) == cudaSuccess) {
                free_slot_locked(w);
            } else {
                // Keep scratch alive until its completion event signals; clear
                // stream so a reused cudaStream_t pointer cannot alias it.
                w.retired = true;
                w.stream = nullptr;
            }
        } else if (cudaStreamSynchronize(st) == cudaSuccess) {
            free_slot_locked(w);
        } else {
            w.retired = true;
            w.stream = nullptr;
        }
    }
}

extern "C" void inkwell_q4_attn_v8_release_stream(void* stream) {
    if (stream == nullptr) return;
    if (__atomic_load_n(&g_ws_live, __ATOMIC_ACQUIRE) == 0) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    pthread_mutex_lock(&g_ws_mu);
    release_stream_table_locked(g_v8.ws, dev, st);
    release_stream_table_locked(g_v8.pm_ws, dev, st);
    pthread_mutex_unlock(&g_ws_mu);
}

static int launch_ring(bool nvfp4, const void* kv, const float* q, const float* gate,
                       float* out, int pos0, int dense, int slots, void* stream) {
    if (!inkwell_q4_attn_v8_init()) return 0;
    if (dense < 1 || pos0 < 0 || slots < 1) return 0;
    const int T_kv = (pos0 + dense < slots) ? (pos0 + dense) : slots;
    if (T_kv <= 0) return 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    const size_t n_tiles = static_cast<size_t>((T_kv + 255) / 256);
    const size_t need = static_cast<size_t>(q4v8::N_HEAD_KV) * n_tiles
        * q4v8::PackV5_256::TILE_WORDS * sizeof(int);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    // Hold the cache lock across both launches and event recording so neither
    // a same-stream grow nor a concurrent stream can free or alias in-flight scratch.
    pthread_mutex_lock(&g_ws_mu);
    const bool capturing = stream_is_capturing(st);
    Q4V8Workspace* ws = get_workspace_locked(g_v8.ws, dev, need, st, capturing);
    if (ws == nullptr) {
        pthread_mutex_unlock(&g_ws_mu);
        return 0;
    }
    int* pack = ws->ptr;

    const unsigned int n_tiles_u = static_cast<unsigned int>(n_tiles);
    const unsigned int n_m_blocks = static_cast<unsigned int>((dense + 3) / 4);

    CUfunction f_pack = nvfp4 ? g_v8.prepack_nvfp4 : g_v8.prepack_fp16;
    CUfunction f_ring = nvfp4 ? g_v8.ring_nvfp4 : g_v8.ring_fp16;
    int t_arg = T_kv;
    void* kp_pack[3] = {&kv, &pack, &t_arg};
    int ok = cuLaunchKernel(f_pack, n_tiles_u, q4v8::N_HEAD_KV, 1, 128, 1, 1, 0,
                            reinterpret_cast<CUstream>(st), kp_pack, nullptr) == CUDA_SUCCESS;
    if (ok) {
        ws->in_flight = true;
        void* kp_ring[7] = {&q, &gate, &pack, &out, &pos0, &dense, &t_arg};
        ok = cuLaunchKernel(f_ring, n_m_blocks, q4v8::N_HEAD_KV, 1, 128, 1, 1, 0,
                            reinterpret_cast<CUstream>(st), kp_ring, nullptr) == CUDA_SUCCESS;
        ws->has_event = !capturing && (cudaEventRecord(ws->done, st) == cudaSuccess);
    }
    pthread_mutex_unlock(&g_ws_mu);
    return ok ? 1 : 0;
}

extern "C" int inkwell_q4_attn_v8_dense_fp16(const void* kv, const float* q, const float* gate,
                                             float* out, int pos0, int dense, int slots, void* stream) {
    return launch_ring(false, kv, q, gate, out, pos0, dense, slots, stream);
}

extern "C" int inkwell_q4_attn_v8_dense_nvfp4(const void* slab, const float* q, const float* gate,
                                              float* out, int pos0, int dense, int slots, void* stream) {
    return launch_ring(true, slab, q, gate, out, pos0, dense, slots, stream);
}

extern "C" int inkwell_q4_attn_v8_decode_nvfp4(const void* slab, const int* slot_ids, const int* counts,
                                               const float* q, const float* gate, float* out,
                                               float* partial, int slots, int rows, int split_cap,
                                               void* stream) {
    if (!inkwell_q4_attn_v8_init()) return 0;
    if (rows < 1 || rows > 8 || (split_cap != 4 && split_cap != 8 && split_cap != 32)) return 0;
    const CUstream st = reinterpret_cast<CUstream>(stream);
    void* kp_dec[9] = {&slab, &slot_ids, &counts, &q, &gate, &out, &partial, &slots, &split_cap};
    if (cuLaunchKernel(g_v8.decode_nvfp4, static_cast<unsigned int>(rows), q4v8::N_HEAD_KV,
                       static_cast<unsigned int>(split_cap), 256, 1, 1, 0, st, kp_dec, nullptr) != CUDA_SUCCESS)
        return 0;
    void* kp_cmb[6] = {&partial, &gate, &out, &counts, &slots, &split_cap};
    if (cuLaunchKernel(g_v8.combine_nvfp4, q4v8::N_HEAD, static_cast<unsigned int>(rows), 1,
                       256, 1, 1, 0, st, kp_cmb, nullptr) != CUDA_SUCCESS)
        return 0;
    return 1;
}

extern "C" int inkwell_q4_attn_v8_sparse_pm_nvfp4(const void* slab, const int* slot_ids,
                                                  const int* counts, const float* q,
                                                  const float* gate, float* out,
                                                  int rows, int slots, void* stream) {
    if (!inkwell_q4_attn_v8_init()) return 0;
    if (rows < 16 || rows > 256 || slots < 1) return 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    const int n_grp = (rows + q4v8::PM_G - 1) / q4v8::PM_G;
    const size_t slots_bytes = static_cast<size_t>(n_grp) * q4v8::PM_MAX_U * sizeof(int4);
    const size_t mask_bytes = (static_cast<size_t>(n_grp) * q4v8::PM_MAX_U * sizeof(uint16_t) + 15u) & ~size_t(15u);
    const size_t meta_bytes = static_cast<size_t>(n_grp) * sizeof(int);
    const size_t need = slots_bytes + mask_bytes + 2u * meta_bytes;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);

    pthread_mutex_lock(&g_ws_mu);
    const bool capturing = stream_is_capturing(st);
    Q4V8Workspace* ws = get_workspace_locked(g_v8.pm_ws, dev, need, st, capturing);
    if (ws == nullptr) {
        pthread_mutex_unlock(&g_ws_mu);
        return 0;
    }
    char* const base = reinterpret_cast<char*>(ws->ptr);
    int4* u_slots = reinterpret_cast<int4*>(base);
    uint16_t* u_mask = reinterpret_cast<uint16_t*>(base + slots_bytes);
    int* u_count = reinterpret_cast<int*>(base + slots_bytes + mask_bytes);
    int* u_overflow = reinterpret_cast<int*>(base + slots_bytes + mask_bytes + meta_bytes);

    void* kp_build[8] = {&slot_ids, &counts, &u_slots, &u_mask, &u_count, &u_overflow, &rows, &slots};
    int ok = cuLaunchKernel(g_v8.sparse_pm_build, static_cast<unsigned int>(n_grp), 1, 1,
                            256, 1, 1, 0, reinterpret_cast<CUstream>(st), kp_build, nullptr) == CUDA_SUCCESS;
    if (ok) {
        ws->in_flight = true;
        void* kp_pm[12] = {&slab, &slot_ids, &counts, &u_slots, &u_mask, &u_count, &u_overflow,
                           &q, &gate, &out, &rows, &slots};
        ok = cuLaunchKernel(g_v8.sparse_pm_nvfp4, static_cast<unsigned int>(n_grp), q4v8::N_HEAD_KV, 1,
                            q4v8::PM_G * 32, 1, 1, 0, reinterpret_cast<CUstream>(st), kp_pm, nullptr) == CUDA_SUCCESS;
    }
    if (ok) {
        void* kp_fb[8] = {&slab, &slot_ids, &counts, &u_overflow, &q, &gate, &out, &slots};
        ok = cuLaunchKernel(g_v8.sparse_pm_fallback, static_cast<unsigned int>(rows), q4v8::N_HEAD_KV, 1,
                            256, 1, 1, 0, reinterpret_cast<CUstream>(st), kp_fb, nullptr) == CUDA_SUCCESS;
    }
    if (ws->in_flight) {
        ws->has_event = !capturing && (cudaEventRecord(ws->done, st) == cudaSuccess);
    }
    pthread_mutex_unlock(&g_ws_mu);
    return ok ? 1 : 0;
}
