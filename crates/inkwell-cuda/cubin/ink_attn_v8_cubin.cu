// Dedicated nvcc sm_61 PascalAttention v8 __dp4a + P_lo residual cubin for
// Inkling-2-Mini FP16/SWA prefill attention (D=128, GQA=3:1, causal + optional
// SWA window, relative position bias[C][nh][1025], zero-logit sink m=0, l=1).
//
// Compiled WITHOUT --use_fast_math via build.rs (exact pattern of
// exl3_aux_cubin.cu). Fail-closed: returns 0 when unavailable, unsupported, or
// disabled via INKWELL_INK_ATTN_DP4A=0, letting callers fall back cleanly to
// exact FP32 pf_attn_wide_kernel.
//
// Architecture (2 CTAs/SM on GTX 1060 sm_61, 128 threads, 48 KiB smem, 0 B spills):
//   - Prepack: FP16 K/V [n_kv_head][kv_cap][128] -> PackTile (per-token int8 K
//     with float ksc[128], per-token int8 V with float vsc[128], only tiles in
//     [tile_start, tile_end) for SWA) so partial tail tiles never depend on k_end.
//   - Attention: BM=64 interleaved GQA-3 query rows (q_linear = token*3 + lh)
//     sharing one BN=128 K/V tile in a 2-slot 16 KiB ring buffer (2 barriers
//     per tile), 4 warps x 16 rows x 128 cols (LC=16, LR=2, 8x8 __dp4a per
//     lane), far-tile saturated-bias fast path, zero-logit sink (m=0, l=1),
//     and unconditional 16-bit P_lo positive/negative residual passes so a
//     row's P approximation never depends on CTA neighbours or chunk boundaries.
//
// Entry points: inkwell_attn_v8_init, inkwell_attn_v8_launch.

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <pthread.h>

namespace {

constexpr int kHd = 128;
constexpr int kGqa = 3;
constexpr int kBm = 64;
constexpr int kBn = 128;
constexpr int kBiasStride = 1025;
constexpr int kRelExtent = 1024;
constexpr int kMagicI = 0x4B400000;
constexpr float kMagicF = 12582912.0f;  // 1.5 * 2^23
constexpr float kLog2E = 1.4426950408889634f;
// Slightly below true log2(255) = 7.9943534368... so ex2.approx never wraps past 255.
constexpr float kLog2_255 = 7.9943534f;
constexpr float kRefHeadroom = 32.0f;
constexpr float kResidualScale = 510.0f;
// Strictly below 255 so peff * (kPeffMax / pm) never rounds up to 256 and wraps uint8.
constexpr float kPeffMax = 254.99974f;
constexpr float kInvPeffMax = 1.0f / kPeffMax;

// Packed tile layout in 32-bit words (16B aligned):
//   [0, 128)             float k_sc[128]      (per-token K scale)
//   [128, 256)           float v_sc[128]      (per-token V scale)
//   [256, 256 + 4096)    int8x4 K[32][128]    (16 KiB)
//   [4352, 4352 + 4096)  int8x4 V[32][128]    (16 KiB)
constexpr int kCh = 4096;
constexpr int kChRows = 32;
constexpr int kVScWords = kBn;
constexpr int kKImg = kBn + kVScWords;    // 256
constexpr int kVImg = kKImg + kCh;        // 4352
constexpr int kTileWords = kVImg + kCh;   // 8448 (33,792 B)
static_assert(kKImg % 4 == 0 && kVImg % 4 == 0 && kTileWords % 4 == 0,
              "PackTile sections must be 16B aligned");
static_assert(kHd * 127 * 128 < (1 << 22), "QxK^T exceeds magic-number range");
static_assert(kBn * 255 * 127 < (1 << 22), "PxV exceeds magic-number range");

#ifndef INK_V8_PREFETCH_QUADS
#define INK_V8_PREFETCH_QUADS 4
#endif

// ---- Primitives ------------------------------------------------------------

__device__ __forceinline__ int dp4a_s32(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    int d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    int sum = c;
    for (int i = 0; i < 4; ++i) {
        const int8_t ba = static_cast<int8_t>((a >> (8 * i)) & 0xFF);
        const int8_t bb = static_cast<int8_t>((b >> (8 * i)) & 0xFF);
        sum += static_cast<int>(ba) * static_cast<int>(bb);
    }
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
    for (int i = 0; i < 4; ++i) {
        const uint32_t ba = (a_u8 >> (8 * i)) & 0xFFu;
        const int8_t bb = static_cast<int8_t>((b_s8 >> (8 * i)) & 0xFF);
        sum += static_cast<int>(ba) * static_cast<int>(bb);
    }
    return sum;
#endif
}

__device__ __forceinline__ float ex2_approx(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 200)
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float fadd_strict(float a, float b) {
    return __fadd_rn(a, b);
}

__device__ __forceinline__ int magic_mul_round(float a, float b) {
    return __float_as_int(fmaf(a, b, kMagicF));
}

__device__ __forceinline__ float magic_i2f(int q) {
    return __fsub_rn(__int_as_float(q), kMagicF);
}

__device__ __forceinline__ int pack4_i8(int a, int b, int c, int d) {
    const uint32_t ab = __byte_perm(static_cast<uint32_t>(a), static_cast<uint32_t>(b), 0x0040u);
    const uint32_t cd = __byte_perm(static_cast<uint32_t>(c), static_cast<uint32_t>(d), 0x0040u);
    return static_cast<int>(__byte_perm(ab, cd, 0x5410u));
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ void lane_fence_v8() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    asm volatile("" : : : "memory");
#else
    __syncwarp();
#endif
}

__device__ __forceinline__ int pin_v8(int x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 200)
    int r;
    asm volatile("mov.b32 %0, %1;" : "=r"(r) : "r"(x));
    return r;
#else
    return x;
#endif
}

__device__ __forceinline__ int masked_score_v8() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 200)
    int x;
    asm volatile("mov.b32 %0, 0xFF7FFFFF;" : "=r"(x));
    return x;
#else
    return __float_as_int(-3.402823466e+38f);
#endif
}

// Exact integer division by 3 for 0 <= q < 2^30.
__device__ __forceinline__ int div3_u30(int q) {
    return static_cast<int>(__umulhi(static_cast<uint32_t>(q), 0x55555556u));
}

__device__ __forceinline__ int4 lds_quad(const int* p) {
    return *reinterpret_cast<const int4*>(p);
}

__device__ __forceinline__ void lds_float4(const int* p, float (&v)[4]) {
    const float4 q = *reinterpret_cast<const float4*>(p);
    v[0] = q.x; v[1] = q.y; v[2] = q.z; v[3] = q.w;
}

__device__ __forceinline__ void lds_float8(const float* p, float (&v)[8]) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

template <int N0, int N1, int SZ>
__device__ __forceinline__ void fetch_quads(const int* src_tid, int4 (&buf)[SZ]) {
#pragma unroll
    for (int n = N0; n < N1; ++n) {
        buf[n - N0] = __ldg(reinterpret_cast<const int4*>(src_tid) + n * 128);
    }
}

template <int N0, int N1, int SZ>
__device__ __forceinline__ void store_quads(int* dst_tid, const int4 (&buf)[SZ]) {
#pragma unroll
    for (int n = N0; n < N1; ++n) {
        reinterpret_cast<int4*>(dst_tid)[n * 128] = buf[n - N0];
    }
}

template <int N>
__device__ __forceinline__ void copy_in_quads(int* dst_tid, const int* src_tid) {
    int4* const d = reinterpret_cast<int4*>(dst_tid);
    const int4* const p = reinterpret_cast<const int4*>(src_tid);
#pragma unroll
    for (int c = 0; c < N; c += 4) {
        int4 buf[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            if (c + n < N) buf[n] = __ldg(p + (c + n) * 128);
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            if (c + n < N) d[(c + n) * 128] = buf[n];
        }
    }
}

template <bool US, bool FIRST, bool COL_ORDER>
__device__ __forceinline__ void outer8x8(
        const int4& a0, const int4& a1, const int4& b0, const int4& b1, int (&acc)[8][8]) {
    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const int b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
    for (int x = 0; x < 64; ++x) {
        const int i = COL_ORDER ? (x & 7) : (x >> 3);
        const int j = COL_ORDER ? (x >> 3) : (x & 7);
        const int c = FIRST ? kMagicI : acc[i][j];
        acc[i][j] = US ? dp4a_u8s8(static_cast<uint32_t>(a[i]), b[j], c)
                       : dp4a_s32(a[i], b[j], c);
    }
}

template <bool US, bool COL_ORDER, int OA, int OB>
__device__ __forceinline__ void outer8x8_load(
        const int4& a0, const int4& a1, const int4& b0, const int4& b1, int (&acc)[8][8],
        const int* pa, const int* pb, int4& la0, int4& la1, int4& lb0, int4& lb1) {
    la0 = lds_quad(pa);
    la1 = lds_quad(pa + OA);
    lb0 = lds_quad(pb);
    lb1 = lds_quad(pb + OB);
    outer8x8<US, false, COL_ORDER>(a0, a1, b0, b1, acc);
}

template <bool US, bool FIRST, bool COL_ORDER, int SA, int OA>
__device__ __forceinline__ void ring_step(
        const int* a, const int* b, int n_pairs, const int* src_tid, int* dst_tid,
        int (&acc)[8][8]) {
    constexpr int SB = kHd;
    constexpr int OB = kHd / 2;
    constexpr int PF = INK_V8_PREFETCH_QUADS;
    constexpr int CHUNK_QUADS = 8;
    static_assert(PF >= 0 && PF <= CHUNK_QUADS, "INK_V8_PREFETCH_QUADS must be 0..8");

    int4 pf[(PF > 0) ? PF : 1];
    fetch_quads<0, PF>(src_tid, pf);

    int4 a0 = lds_quad(a), a1 = lds_quad(a + OA);
    int4 b0 = lds_quad(b), b1 = lds_quad(b + OB);
    int4 na0 = lds_quad(a + SA), na1 = lds_quad(a + SA + OA);
    int4 nb0 = lds_quad(b + SB), nb1 = lds_quad(b + SB + OB);
    outer8x8<US, FIRST, COL_ORDER>(a0, a1, b0, b1, acc);
#pragma unroll 1
    for (int n = n_pairs; n > 0; --n) {
        a += 2 * SA;
        b += 2 * SB;
        outer8x8_load<US, COL_ORDER, OA, OB>(na0, na1, nb0, nb1, acc, a, b, a0, a1, b0, b1);
        outer8x8_load<US, COL_ORDER, OA, OB>(a0, a1, b0, b1, acc, a + SA, b + SB, na0, na1, nb0, nb1);
    }
    outer8x8<US, false, COL_ORDER>(na0, na1, nb0, nb1, acc);

    store_quads<0, PF>(dst_tid, pf);
    if (PF < CHUNK_QUADS) {
        copy_in_quads<CHUNK_QUADS - PF>(dst_tid + PF * 512, src_tid + PF * 512);
    }
}

__device__ __forceinline__ void finish_scores(const int4& k0, const int4& k1, int (&acc)[8][8]) {
    const int kr[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float ks = __int_as_float(kr[j]);
        const float kb = -kMagicF * ks;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i][j] = __float_as_int(fmaf(__int_as_float(acc[i][j]), ks, kb));
        }
    }
}

__device__ __forceinline__ float max8(const int (&s)[8]) {
    const float m03 = fmaxf(fmaxf(__int_as_float(s[0]), __int_as_float(s[1])),
                            fmaxf(__int_as_float(s[2]), __int_as_float(s[3])));
    const float m47 = fmaxf(fmaxf(__int_as_float(s[4]), __int_as_float(s[5])),
                            fmaxf(__int_as_float(s[6]), __int_as_float(s[7])));
    return fmaxf(m03, m47);
}

__device__ __forceinline__ float warp_row_max(const int (&acc)[8][8], bool b4, bool b2, bool b1) {
    float kept[4], recv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float lo = max8(acc[i]);
        const float hi = max8(acc[i + 4]);
        kept[i] = b4 ? hi : lo;
        recv[i] = __shfl_xor_sync(0xffffffffu, b4 ? lo : hi, 4);
    }
    float a[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) a[i] = fmaxf(kept[i], recv[i]);
    float c[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        c[i] = fmaxf(b2 ? a[i + 2] : a[i], __shfl_xor_sync(0xffffffffu, b2 ? a[i] : a[i + 2], 2));
    }
    return fmaxf(b1 ? c[1] : c[0], __shfl_xor_sync(0xffffffffu, b1 ? c[0] : c[1], 1));
}

__device__ __forceinline__ void bcast_rows16(float v, float (&out)[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = __shfl_sync(0xffffffffu, v, i, 16);
}

__device__ __forceinline__ void rescale_rows(
        bool raise, float mt, float& own_psc,
        float& st_m, float (&st_l)[8], float (&O_acc)[8][8]) {
    const float corr = raise ? ex2_approx(st_m - mt) : 1.0f;
    if (raise) {
        st_m = mt;
        own_psc = 1.0f / 255.0f;
    }
    float c[8];
    bcast_rows16(corr, c);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        st_l[i] *= c[i];
#pragma unroll
        for (int j = 0; j < 8; ++j) O_acc[i][j] *= c[i];
    }
}

template <int OG>
__device__ __forceinline__ void store_p_rows(const int (&pw)[4][2], int* p_dst) {
#pragma unroll
    for (int jh = 0; jh < 2; ++jh) {
        *reinterpret_cast<int4*>(p_dst + jh * OG) =
            make_int4(pw[0][jh], pw[1][jh], pw[2][jh], pw[3][jh]);
    }
}

template <int I0, int OG>
__device__ __forceinline__ void quantize_peff_4rows(
        const int (&peff)[8][8], const float (&pinv)[4], int* p_dst) {
    int pw[4][2];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        int q[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float s = __int_as_float(peff[I0 + n][j]) * pinv[n];
            q[j] = __float_as_int(fadd_strict(s, kMagicF));
        }
        pw[n][0] = pack4_i8(q[0], q[1], q[2], q[3]);
        pw[n][1] = pack4_i8(q[4], q[5], q[6], q[7]);
    }
    store_p_rows<OG>(pw, p_dst);
}

template <int I0, int OG>
__device__ __forceinline__ void residual_peff_4rows(
        const int (&peff)[8][8], const float (&pinv)[4], float rscale, int* p_dst) {
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        int r[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float s = __int_as_float(peff[I0 + n][j]) * pinv[n];
            const int q = __float_as_int(fadd_strict(s, kMagicF));
            const float err = (s - magic_i2f(q)) * rscale;
            r[j] = __float_as_int(fadd_strict(fminf(fmaxf(err, 0.0f), 255.0f), kMagicF));
        }
        p_dst[n] = pack4_i8(r[0], r[1], r[2], r[3]);
        p_dst[OG + n] = pack4_i8(r[4], r[5], r[6], r[7]);
    }
}

template <bool HAS_BIAS>
__device__ __forceinline__ void attn_v8_body(
        const float* __restrict__ Q,
        const float* __restrict__ bias,
        const int* __restrict__ pack,
        float* __restrict__ out,
        int C, int pos0, int nh, int swa_win, int tile_start, int k_end, int n_tiles,
        float scale) {
    constexpr int NWARPS = 4;
    constexpr int RM = 8;
    constexpr int CM = 8;
    constexpr int LR = 2;
    constexpr int WARP_ROWS = 16;
    constexpr int OB = 64;
    constexpr int N_VBLKS = 4;
    constexpr int P_WARP = 512;
    constexpr int P_OH = 256;
    constexpr int P_SG = 8;
    constexpr int P_OG = 128;

    constexpr int SCR_BASE = P_OH;
    constexpr int SCR_STRIDE = 48;
    constexpr int SCR_OFF = 0;
    constexpr int SCR_PSC = 8;
    constexpr int SCR_PINV = 16;
    constexpr int SCR_ST = 0;
    constexpr int SCR_LIM = 24;
    constexpr int SCR_QSC = 32;
    static_assert(SCR_QSC + RM <= SCR_STRIDE && LR * SCR_STRIDE <= P_WARP - SCR_BASE,
                  "ink_attn_v8 scratch overflow");
    static_assert(LR * RM * N_VBLKS <= SCR_BASE, "ink_attn_v8 bias scratch overflow");

    struct alignas(16) SharedInkV8 {
        int Q[kHd / 4][kBm];
        int ring[2][kCh];
        int P[NWARPS][P_WARP];
    };
    static_assert(sizeof(SharedInkV8) == 49152, "ink_attn_v8 must use exactly 48 KiB smem");
    __shared__ __align__(16) SharedInkV8 s;

    constexpr int W_RING = (kHd / 4) * kBm;
    constexpr int W_P = W_RING + 2 * kCh;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lr = lane >> 4;
    const int lc = lane & 15;
    const int own = lc & 7;
    const int rm = warp * WARP_ROWS + lr * RM;
    const int col0 = lc * 4;

    const int bh_kv = static_cast<int>(blockIdx.x);
    // Longest-job-first ordering over causal query blocks.
    const int m_blk = static_cast<int>(gridDim.y - 1u - blockIdx.y);
    const int min_q_in_cta = m_blk * kBm;
    const int nq_total = C * kGqa;

    int* const W = reinterpret_cast<int*>(&s);
    char* const W8 = reinterpret_cast<char*>(&s);
    int* const w_tid = W + W_RING + tid * 4;
    const int* const w_col = W + W_RING + col0;
    const int* const w_rm = W + rm;
    int* const w_p = W + W_P + warp * P_WARP + lr * 4;
    const int scr = W_P + warp * P_WARP + SCR_BASE + lr * SCR_STRIDE;
    int* const w_scr = reinterpret_cast<int*>(W8 + pin_v8(4 * scr));
    int* const w_own = reinterpret_cast<int*>(W8 + pin_v8(4 * (scr + own)));

    const bool owner = (lc < 8);
    const bool lc_b4 = (lc & 4) != 0, lc_b2 = (lc & 2) != 0, lc_b1 = (lc & 1) != 0;

    // Step 1: quantize BM=64 interleaved GQA-3 query rows into s.Q (scale*log2(e) folded).
    {
        const float q_scale_factor = scale * kLog2E;
#pragma unroll 1
        for (int r = warp; r < kBm; r += NWARPS) {
            const int q_linear = min_q_in_cta + r;
            const int gq = div3_u30(q_linear);
            const int local_head = q_linear - gq * kGqa;
            const bool valid = (gq < C);

            int qw = 0;
            float sc = 0.0f;
            if (valid) {
                const int h = bh_kv * kGqa + local_head;
                const float4 q4 = __ldg(reinterpret_cast<const float4*>(
                    Q + (static_cast<size_t>(gq) * nh + h) * kHd + lane * 4));
                const float amax = warp_reduce_max(
                    fmaxf(fmaxf(fabsf(q4.x), fabsf(q4.y)), fmaxf(fabsf(q4.z), fabsf(q4.w))));
                const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                sc = (amax > 0.0f) ? ((amax * (1.0f / 127.0f)) * q_scale_factor) : 0.0f;
                qw = pack4_i8(magic_mul_round(q4.x, inv_s), magic_mul_round(q4.y, inv_s),
                              magic_mul_round(q4.z, inv_s), magic_mul_round(q4.w, inv_s));
            }
            W[lane * kBm + r] = qw;
            if (lane == 0) {
                int* const dst = W + W_P + (r / WARP_ROWS) * P_WARP + SCR_BASE
                               + ((r / RM) & 1) * SCR_STRIDE + (r & (RM - 1));
                dst[SCR_LIM] = valid ? ((gq << 2) | local_head) : -1;
                dst[SCR_QSC] = __float_as_int(sc);
            }
        }
    }

    const int min_q_tok = div3_u30(min_q_in_cta);
    const int max_q_tok = min(div3_u30(min_q_in_cta + kBm - 1), C - 1);
    const int min_kpos = (swa_win > 0) ? max(0, pos0 + min_q_tok - swa_win + 1) : 0;
    const int t_start = (min_kpos / kBn) * kBn;
    const int t_end = min(k_end, pos0 + max_q_tok + 1);
    const int win = (swa_win > 0) ? swa_win : 0x7fffffff;

    const int warp_q0 = min_q_in_cta + warp * WARP_ROWS;
    const bool warp_all_valid = (warp_q0 + WARP_ROWS <= nq_total);
    const int qp_first = pos0 + div3_u30(warp_q0);
    const int qp_last = pos0 + min(div3_u30(warp_q0 + WARP_ROWS - 1), C - 1);

    // Zero-logit sink initial online softmax state: m = 0.0, l = 1.0 (only lane lc == 0 adds 1.0).
    float O_acc[RM][CM];
    float st_l[RM];
    const float l_init = (lc == 0) ? 1.0f : 0.0f;
#pragma unroll
    for (int i = 0; i < RM; ++i) {
        st_l[i] = l_init;
#pragma unroll
        for (int j = 0; j < CM; ++j) O_acc[i][j] = 0.0f;
    }
    float st_m = 0.0f;

    const bool has_tiles = (t_start < t_end);
    const int* tile = pack
        + (static_cast<size_t>(bh_kv) * n_tiles + (t_start / kBn - tile_start)) * kTileWords;
    if (has_tiles) copy_in_quads<8>(w_tid, tile + (kKImg + tid * 4));
    __syncthreads();

    float qsc[RM];
    lds_float8(reinterpret_cast<const float*>(w_scr + SCR_QSC), qsc);
    const int own_meta = w_own[SCR_LIM];

    if (has_tiles) {
        int t0 = t_start;
        int pass = 0;  // 0: P_hi, 1: P_lo+, 2: P_lo-
        float p_sc[RM];
        float own_psc;
        float mt;
        float pm;
        bool raise;
        bool any_raise;
        float l03[4];
        float rs[4];

#pragma unroll 1
        for (;;) {
            {
                int acc[RM][CM];
                const int4 ksc0 = __ldg(reinterpret_cast<const int4*>(tile + col0));
                const int4 ksc1 = __ldg(reinterpret_cast<const int4*>(tile + (col0 + OB)));
                __syncthreads();
                ring_step<false, true, false, kBm, 4>(
                    w_rm, w_col, kChRows / 2 - 1, tile + (kKImg + kCh + tid * 4), w_tid + kCh, acc);
                finish_scores(ksc0, ksc1, acc);

                // Phase 2a: apply qsc, relative position bias, and causal/SWA mask.
                {
                    if (owner) w_own[SCR_LIM] = own_meta;
                    __syncwarp();
                    const int4 m0 = lds_quad(w_scr + SCR_LIM);
                    const int4 m1 = lds_quad(w_scr + SCR_LIM + 4);
                    const int meta[RM] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
                    const bool far = warp_all_valid
                                     && (t0 + kBn <= t_end)
                                     && (qp_first - (t0 + kBn - 1) >= kRelExtent)
                                     && (qp_last - t0 < win);
                    const bool interior_near = HAS_BIAS
                                               && warp_all_valid
                                               && (t0 + kBn <= t_end)
                                               && (qp_first >= t0 + kBn - 1)
                                               && (qp_last - t0 < win)
                                               && (qp_last - t0 <= kRelExtent);
                    if (far) {
#pragma unroll
                        for (int i = 0; i < RM; ++i) {
                            const float qi = qsc[i];
                            const float bi = HAS_BIAS
                                ? (kLog2E * __ldg(bias
                                      + (static_cast<size_t>(meta[i] >> 2) * nh
                                         + (bh_kv * kGqa + (meta[i] & 3))) * kBiasStride
                                      + kRelExtent))
                                : 0.0f;
#pragma unroll
                            for (int j = 0; j < CM; ++j) {
                                acc[i][j] = __float_as_int(fmaf(__int_as_float(acc[i][j]), qi, bi));
                            }
                        }
                    } else if (interior_near) {
                        // Every key in this tile is live with 0 <= dist <= kRelExtent:
                        // branchless, clamp-free pipelined contiguous bias loads.
#pragma unroll
                        for (int i = 0; i < RM; ++i) {
                            const int mi = meta[i];
                            const int gq = mi >> 2;
                            const int h = bh_kv * kGqa + (mi & 3);
                            const float qi = qsc[i];
                            const float* const brow = bias + (static_cast<size_t>(gq) * nh + h) * kBiasStride;
                            const int dist0 = (pos0 + gq) - (t0 + col0);
                            const float* const p0 = brow + dist0;
                            const float* const p1 = p0 - OB;
                            const float b0 = __ldg(p0);
                            const float b1 = __ldg(p0 - 1);
                            const float b2 = __ldg(p0 - 2);
                            const float b3 = __ldg(p0 - 3);
                            const float b4 = __ldg(p1);
                            const float b5 = __ldg(p1 - 1);
                            const float b6 = __ldg(p1 - 2);
                            const float b7 = __ldg(p1 - 3);
                            acc[i][0] = __float_as_int(fmaf(__int_as_float(acc[i][0]), qi, b0 * kLog2E));
                            acc[i][1] = __float_as_int(fmaf(__int_as_float(acc[i][1]), qi, b1 * kLog2E));
                            acc[i][2] = __float_as_int(fmaf(__int_as_float(acc[i][2]), qi, b2 * kLog2E));
                            acc[i][3] = __float_as_int(fmaf(__int_as_float(acc[i][3]), qi, b3 * kLog2E));
                            acc[i][4] = __float_as_int(fmaf(__int_as_float(acc[i][4]), qi, b4 * kLog2E));
                            acc[i][5] = __float_as_int(fmaf(__int_as_float(acc[i][5]), qi, b5 * kLog2E));
                            acc[i][6] = __float_as_int(fmaf(__int_as_float(acc[i][6]), qi, b6 * kLog2E));
                            acc[i][7] = __float_as_int(fmaf(__int_as_float(acc[i][7]), qi, b7 * kLog2E));
                        }
                    } else {
                        const int masked = masked_score_v8();
#pragma unroll
                        for (int i = 0; i < RM; ++i) {
                            const int mi = meta[i];
                            if (mi < 0) {
#pragma unroll
                                for (int j = 0; j < CM; ++j) acc[i][j] = masked;
                            } else {
                                const int gq = mi >> 2;
                                const int h = bh_kv * kGqa + (mi & 3);
                                const float qi = qsc[i];
                                const float* const brow = HAS_BIAS
                                    ? (bias + (static_cast<size_t>(gq) * nh + h) * kBiasStride)
                                    : nullptr;
                                const int dist0 = (pos0 + gq) - (t0 + col0);
#pragma unroll
                                for (int j = 0; j < CM; ++j) {
                                    const int k_off = (j >> 2) * OB + (j & 3);
                                    const int gk = t0 + col0 + k_off;
                                    const int dist = dist0 - k_off;
                                    const bool live = (gk < t_end) && (dist >= 0) && (dist < win);
                                    if (live) {
                                        const float b = HAS_BIAS
                                            ? (kLog2E * __ldg(brow + min(dist, kRelExtent)))
                                            : 0.0f;
                                        acc[i][j] = __float_as_int(
                                            fmaf(__int_as_float(acc[i][j]), qi, b));
                                    } else {
                                        acc[i][j] = masked;
                                    }
                                }
                            }
                        }
                    }
                }

                // Phase 2b: base-2 online softmax + per-token-V-scaled uint8 P_hi (or P_lo+/P_lo-).
                float mraw = warp_row_max(acc, lc_b4, lc_b2, lc_b1);
                mraw = fmaxf(mraw, __shfl_xor_sync(0xffffffffu, mraw, 8));
                const bool vis = (mraw > -1e20f);
                mt = vis ? mraw : 0.0f;
                const float own_off = kLog2_255 - mt;
                if (owner) w_own[SCR_OFF] = __float_as_int(own_off);
                lane_fence_v8();
                float off03[4], off47[4];
                lds_float4(w_scr + SCR_OFF, off03);
                lds_float4(w_scr + SCR_OFF + 4, off47);
                lane_fence_v8();

                const int4 vsc0 = __ldg(reinterpret_cast<const int4*>(tile + kBn + col0));
                const int4 vsc1 = __ldg(reinterpret_cast<const int4*>(tile + kBn + col0 + OB));
                const float vsc[CM] = {
                    __int_as_float(vsc0.x), __int_as_float(vsc0.y),
                    __int_as_float(vsc0.z), __int_as_float(vsc0.w),
                    __int_as_float(vsc1.x), __int_as_float(vsc1.y),
                    __int_as_float(vsc1.z), __int_as_float(vsc1.w),
                };

                // Convert scores -> e in place (0 extra regs), accumulate exact row sums for st_l,
                // then scale e -> peff = e * vsc in place so P quantization is chunk-independent.
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < CM; ++j) {
                        const float e = ex2_approx(fadd_strict(__int_as_float(acc[n][j]), off03[n]));
                        acc[n][j] = __float_as_int(e * vsc[j]);
                        s += e;
                    }
                    l03[n] = (pass == 0) ? s : 0.0f;
                }
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < CM; ++j) {
                        const float e = ex2_approx(fadd_strict(__int_as_float(acc[4 + n][j]), off47[n]));
                        acc[4 + n][j] = __float_as_int(e * vsc[j]);
                        s += e;
                    }
                    rs[n] = (pass == 0) ? s : 0.0f;
                }

                pm = warp_row_max(acc, lc_b4, lc_b2, lc_b1);
                pm = fmaxf(pm, __shfl_xor_sync(0xffffffffu, pm, 8));
                const float own_pinv = (pm > 1e-30f) ? (kPeffMax / pm) : 0.0f;
                if (owner) w_own[SCR_PINV] = __float_as_int(own_pinv);
                lane_fence_v8();
                float pinv03[4], pinv47[4];
                lds_float4(w_scr + SCR_PINV, pinv03);
                lds_float4(w_scr + SCR_PINV + 4, pinv47);
                lane_fence_v8();

                const float above = vis ? (mt - st_m) : -1000.0f;
                own_psc = ex2_approx(above) * (1.0f / 255.0f);
                raise = (above > kRefHeadroom);
                any_raise = (__any_sync(0xffffffffu, raise) != 0);
                if (owner) w_own[SCR_PSC] = __float_as_int(own_psc);

                int* const p_dst = w_p + lc * P_SG;
                if (__builtin_expect(pass != 0, 0)) {
                    const float rscale = (pass == 1) ? kResidualScale : -kResidualScale;
                    residual_peff_4rows<0, P_OG>(acc, pinv03, rscale, p_dst);
                    lane_fence_v8();
                    lds_float8(reinterpret_cast<const float*>(w_scr + SCR_PSC), p_sc);
                    lane_fence_v8();
                    residual_peff_4rows<4, P_OG>(acc, pinv47, rscale, p_dst + P_OH);
                } else {
                    quantize_peff_4rows<0, P_OG>(acc, pinv03, p_dst);
                    lane_fence_v8();
                    lds_float8(reinterpret_cast<const float*>(w_scr + SCR_PSC), p_sc);
                    lane_fence_v8();
                    quantize_peff_4rows<4, P_OG>(acc, pinv47, p_dst + P_OH);
                }
            }

            if (__builtin_expect(any_raise, 0)) goto rescale_cold;
        after_rescale:
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                st_l[n] = fmaf(p_sc[n], l03[n], st_l[n]);
                st_l[4 + n] = fmaf(p_sc[4 + n], rs[n], st_l[4 + n]);
            }

            float pm_row[RM];
            bcast_rows16(pm * kInvPeffMax, pm_row);
            const float pass_unit = (pass == 0) ? 1.0f
                                  : ((pass == 1) ? (1.0f / kResidualScale) : (-1.0f / kResidualScale));

            // Always run both P_lo residual passes (matching ink_k8v4_flash):
            // skipping them via a CTA-wide vote makes a row's P approximation
            // depend on its CTA neighbours, which shifts across chunk boundaries.
            __syncthreads();
            pass = (pass < 2) ? (pass + 1) : 0;
            const bool redo = (pass != 0);
            const bool last_tile = (t0 + kBn >= t_end);

            // Phase 3: 8x8 P x V (1 chunk for D=128).
            const int next = redo ? 0 : (last_tile ? kCh : kTileWords);
            const int toks = t_end - t0;
            const int n_pairs = (((toks < kBn) ? toks : kBn) + 7) / 8 - 1;
            int pv[RM][CM];
            ring_step<true, true, true, P_SG, P_OH>(
                w_p, w_col + kCh, n_pairs, tile + (kKImg + next + tid * 4), w_tid, pv);

#pragma unroll
            for (int i = 0; i < RM; ++i) {
                const float vpsc = (p_sc[i] * pm_row[i]) * pass_unit;
#pragma unroll
                for (int j = 0; j < CM; ++j) {
                    O_acc[i][j] = fmaf(magic_i2f(pv[i][j]), vpsc, O_acc[i][j]);
                }
            }

            if (redo) continue;
            if (last_tile) break;
            tile += kTileWords;
            t0 += kBn;
        }
        goto tiles_done;

    rescale_cold:
        rescale_rows(raise, mt, own_psc, st_m, st_l, O_acc);
        bcast_rows16(own_psc, p_sc);
        goto after_rescale;

    tiles_done:;
    }

    // Step 3: epilogue (divide by l_sum, store float4).
    {
        __syncwarp();
        {
            const int gq = (own_meta >= 0) ? (own_meta >> 2) : C;
            const int row_idx = (own_meta >= 0) ? (gq * nh + bh_kv * kGqa + (own_meta & 3)) : -1;
            if (owner) {
                *reinterpret_cast<int2*>(w_scr + SCR_ST + own * 2) =
                    make_int2(__float_as_int(st_m), row_idx);
            }
        }
        __syncwarp();

#pragma unroll 1
        for (int i = 0; i < RM; ++i) {
            float l_sum = st_l[0];
            l_sum += __shfl_xor_sync(0xffffffffu, l_sum, 8);
            l_sum += __shfl_xor_sync(0xffffffffu, l_sum, 4);
            l_sum += __shfl_xor_sync(0xffffffffu, l_sum, 2);
            l_sum += __shfl_xor_sync(0xffffffffu, l_sum, 1);

            const int2 row = *reinterpret_cast<const int2*>(w_scr + SCR_ST + i * 2);
            if (row.y >= 0) {
                const float out_sc = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                float* const o_ptr = out + static_cast<size_t>(row.y) * kHd + col0;
#pragma unroll
                for (int jh = 0; jh < 2; ++jh) {
                    *reinterpret_cast<float4*>(o_ptr + jh * OB) = make_float4(
                        O_acc[0][jh * 4 + 0] * out_sc,
                        O_acc[0][jh * 4 + 1] * out_sc,
                        O_acc[0][jh * 4 + 2] * out_sc,
                        O_acc[0][jh * 4 + 3] * out_sc);
                }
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

}  // namespace

// ---- Prepack kernel: FP16 K/V -> PackTile (symmetric int8 K/V + scales) ----
extern "C" __global__ void __launch_bounds__(128, 2)
ink_prepack_fp16_v8_kernel(
        const __half* __restrict__ K,
        const __half* __restrict__ V,
        int* __restrict__ pack,
        int kv_cap, int tile_start, int k_end, int n_tiles, int swa_win) {
    struct alignas(16) SharedPrepack {
        union {
            int k[32][129];      // 16,512 B (bank-conflict-free transpose)
            __half v[kBn][kHd];  // 32,768 B (coalesced uint4 staging)
        };
        float vinv[kBn];         // 512 B (per-token inverse V scale)
    };
    static_assert(sizeof(SharedPrepack) <= 49152, "SharedPrepack exceeds 48 KiB");
    __shared__ __align__(16) SharedPrepack s;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int local_tile = static_cast<int>(blockIdx.x);
    const int bh_kv = static_cast<int>(blockIdx.y);
    const int t0 = (tile_start + local_tile) * kBn;
    const int last_valid = (k_end > 0) ? (k_end - 1) : 0;

    const size_t head_off = static_cast<size_t>(bh_kv) * kv_cap * kHd;
    const __half* const Kh = K + head_off;
    const __half* const Vh = V + head_off;
    int* const out = pack + (static_cast<size_t>(bh_kv) * n_tiles + local_tile) * kTileWords;
    float* const out_ksc = reinterpret_cast<float*>(out);
    float* const out_vsc = out_ksc + kBn;

    // 1. Pack K: 1 warp per token (32 lanes x 4 halves = 256B coalesced load).
    for (int g = warp; g < kBn; g += 4) {
        const int gk = min(t0 + g, last_valid);
        const int slot = (swa_win > 0) ? (gk % kv_cap) : gk;
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
            Kh + static_cast<size_t>(slot) * kHd + lane * 4));
        const float f0 = __half2float(__ushort_as_half(static_cast<unsigned short>(raw.x & 0xFFFFu)));
        const float f1 = __half2float(__ushort_as_half(static_cast<unsigned short>(raw.x >> 16)));
        const float f2 = __half2float(__ushort_as_half(static_cast<unsigned short>(raw.y & 0xFFFFu)));
        const float f3 = __half2float(__ushort_as_half(static_cast<unsigned short>(raw.y >> 16)));
        const float amax = warp_reduce_max(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (lane == 0) out_ksc[g] = amax * (1.0f / 127.0f);
        s.k[lane][g] = pack4_i8(magic_mul_round(f0, inv), magic_mul_round(f1, inv),
                                magic_mul_round(f2, inv), magic_mul_round(f3, inv));
    }
    __syncthreads();
    for (int w = warp; w < 32; w += 4) {
#pragma unroll
        for (int g = 0; g < kBn; g += 32) {
            out[kKImg + w * kBn + g + lane] = s.k[w][g + lane];
        }
    }
    __syncthreads();

    // 2. Stage V as FP16 in shared memory while computing per-token amax.
    // 16 threads per token x 8 halves = all 128 dims of token `gk`.
    // Per-token v_sc ensures partial tail tiles never alter earlier tokens'
    // INT8 quantization across chunk boundaries.
    const int lane_d = tid & 15;
    const int g0 = tid >> 4;
#pragma unroll 1
    for (int g = g0; g < kBn; g += 8) {
        const int gk = min(t0 + g, last_valid);
        const int slot = (swa_win > 0) ? (gk % kv_cap) : gk;
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
            Vh + static_cast<size_t>(slot) * kHd + lane_d * 8));
        *reinterpret_cast<uint4*>(&s.v[g][lane_d * 8]) = raw;
        const unsigned int w4[4] = {raw.x, raw.y, raw.z, raw.w};
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = fabsf(__half2float(__ushort_as_half(static_cast<unsigned short>(w4[i] & 0xFFFFu))));
            const float b = fabsf(__half2float(__ushort_as_half(static_cast<unsigned short>(w4[i] >> 16))));
            amax = fmaxf(amax, fmaxf(a, b));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        if (lane_d == 0) {
            out_vsc[g] = amax * (1.0f / 127.0f);
            s.vinv[g] = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        }
    }
    __syncthreads();

    // 3. Quantize & transpose 4 consecutive tokens -> int8x4[32][128], coalesced STG.32.
#pragma unroll 1
    for (int gq = 0; gq < 32; ++gq) {
        const float v0 = __half2float(s.v[gq * 4 + 0][tid]);
        const float v1 = __half2float(s.v[gq * 4 + 1][tid]);
        const float v2 = __half2float(s.v[gq * 4 + 2][tid]);
        const float v3 = __half2float(s.v[gq * 4 + 3][tid]);
        out[kVImg + gq * kHd + tid] = pack4_i8(
            magic_mul_round(v0, s.vinv[gq * 4 + 0]),
            magic_mul_round(v1, s.vinv[gq * 4 + 1]),
            magic_mul_round(v2, s.vinv[gq * 4 + 2]),
            magic_mul_round(v3, s.vinv[gq * 4 + 3]));
    }
}

extern "C" __global__ void __launch_bounds__(128, 2)
ink_attn_v8_bias_kernel(
        const float* __restrict__ Q,
        const float* __restrict__ bias,
        const int* __restrict__ pack,
        float* __restrict__ out,
        int C, int pos0, int nh, int swa_win, int tile_start, int k_end, int n_tiles,
        float scale) {
    attn_v8_body<true>(Q, bias, pack, out, C, pos0, nh, swa_win, tile_start, k_end, n_tiles, scale);
}

extern "C" __global__ void __launch_bounds__(128, 2)
ink_attn_v8_nobias_kernel(
        const float* __restrict__ Q,
        const float* __restrict__ bias,
        const int* __restrict__ pack,
        float* __restrict__ out,
        int C, int pos0, int nh, int swa_win, int tile_start, int k_end, int n_tiles,
        float scale) {
    attn_v8_body<false>(Q, bias, pack, out, C, pos0, nh, swa_win, tile_start, k_end, n_tiles, scale);
}

// ---- Driver API runtime loader (fail-closed) -------------------------------

extern "C" {
extern const unsigned char ink_inkattnv8_cubin_start[];
extern const unsigned char ink_inkattnv8_cubin_end[];
}

struct AttnV8State {
    CUmodule mod = nullptr;
    CUfunction prepack = nullptr;
    CUfunction attn_bias = nullptr;
    CUfunction attn_nobias = nullptr;
    int state = 0;  // 0 uninit, 1 enabled, 2 unavailable
};
static AttnV8State g_v8;
static pthread_mutex_t g_v8_mu = PTHREAD_MUTEX_INITIALIZER;

// Packing scratch is owned per (device, stream) so concurrent launches on
// different streams never overwrite each other's packed KV. Each slot carries
// a disable-timing completion event recorded after its launches so retired
// streams (via CudaStream::drop) and completed entries can be reclaimed or
// recycled safely without calling cudaStreamQuery on a destroyed handle.
constexpr int kMaxWorkspaces = 64;
struct AttnV8Workspace {
    int device = -1;
    cudaStream_t stream = nullptr;
    int* ptr = nullptr;
    cudaEvent_t done = nullptr;
    size_t words = 0;
    bool in_flight = false;
    bool has_event = false;
    bool retired = false;
};
static AttnV8Workspace g_v8_workspaces[kMaxWorkspaces];
static int g_v8_live_workspaces = 0;

static int init_locked(bool verbose) {
    if (g_v8.state != 0) return g_v8.state == 1;
    g_v8.state = 2;
    const size_t bytes = static_cast<size_t>(ink_inkattnv8_cubin_end - ink_inkattnv8_cubin_start);
    if (bytes == 0) return 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 0;
    if (prop.major < 6 || (prop.major == 6 && prop.minor < 1)) return 0;
    cudaFree(0);
    cuInit(0);
    CUresult r = cuModuleLoadData(&g_v8.mod, static_cast<const void*>(ink_inkattnv8_cubin_start));
    if (r != CUDA_SUCCESS) {
        if (verbose) {
            fprintf(stderr, "inkattnv8: disabled: cuModuleLoadData error %d\n", static_cast<int>(r));
        }
        return 0;
    }
    bool ok = true;
    ok &= cuModuleGetFunction(&g_v8.prepack, g_v8.mod, "ink_prepack_fp16_v8_kernel") == CUDA_SUCCESS;
    ok &= cuModuleGetFunction(&g_v8.attn_bias, g_v8.mod, "ink_attn_v8_bias_kernel") == CUDA_SUCCESS;
    ok &= cuModuleGetFunction(&g_v8.attn_nobias, g_v8.mod, "ink_attn_v8_nobias_kernel") == CUDA_SUCCESS;
    if (!ok) {
        if (verbose) fprintf(stderr, "inkattnv8: disabled: cuModuleGetFunction failed\n");
        cuModuleUnload(g_v8.mod);
        g_v8.mod = nullptr;
        return 0;
    }
    g_v8.state = 1;
    if (verbose) fprintf(stderr, "inkattnv8: enabled cubin=%zu bytes\n", bytes);
    return 1;
}

static bool env_dp4a_disabled() {
    const char* v = getenv("INKWELL_INK_ATTN_DP4A");
    return v != nullptr && v[0] == '0' && v[1] == '\0';
}

static void free_slot_locked(AttnV8Workspace& w) {
    if (w.ptr != nullptr) {
        (void)cudaFree(w.ptr);
        w.ptr = nullptr;
        __atomic_sub_fetch(&g_v8_live_workspaces, 1, __ATOMIC_RELEASE);
    }
    if (w.done != nullptr) {
        (void)cudaEventDestroy(w.done);
        w.done = nullptr;
    }
    w.device = -1;
    w.stream = nullptr;
    w.words = 0;
    w.in_flight = false;
    w.has_event = false;
    w.retired = false;
}

static void reclaim_retired_locked(int device) {
    for (int i = 0; i < kMaxWorkspaces; ++i) {
        AttnV8Workspace& w = g_v8_workspaces[i];
        if (w.ptr == nullptr || !w.retired || w.device != device) continue;
        if (!w.in_flight || (w.has_event && cudaEventQuery(w.done) == cudaSuccess)) {
            free_slot_locked(w);
        }
    }
}

// Caller holds g_v8_mu, which stays held until both kernels for this launch
// are enqueued and the completion event is recorded: a concurrent resize or
// recycle then cannot free or overwrite a buffer before its work is queued.
static AttnV8Workspace* ensure_workspace_locked(size_t need_words, cudaStream_t stream, int device) {
    reclaim_retired_locked(device);
    AttnV8Workspace* free_slot = nullptr;
    AttnV8Workspace* recycle_slot = nullptr;
    for (int i = 0; i < kMaxWorkspaces; ++i) {
        AttnV8Workspace& w = g_v8_workspaces[i];
        if (w.ptr == nullptr) {
            if (free_slot == nullptr) free_slot = &w;
            continue;
        }
        if (w.retired || w.device != device) continue;
        if (w.stream == stream) {
            if (w.words >= need_words) return &w;
            if (w.in_flight) {
                cudaError_t err = w.has_event
                    ? cudaEventSynchronize(w.done)
                    : cudaStreamSynchronize(stream);
                if (err != cudaSuccess) return nullptr;
            }
            (void)cudaFree(w.ptr);
            w.ptr = nullptr;
            w.words = 0;
            w.in_flight = false;
            w.has_event = false;
            __atomic_sub_fetch(&g_v8_live_workspaces, 1, __ATOMIC_RELEASE);
            int* p = nullptr;
            if (cudaMalloc(&p, need_words * sizeof(int)) != cudaSuccess || p == nullptr) {
                free_slot_locked(w);
                return nullptr;
            }
            if (w.done == nullptr &&
                cudaEventCreateWithFlags(&w.done, cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaFree(p);
                w.done = nullptr;
                return nullptr;
            }
            w.ptr = p;
            w.words = need_words;
            __atomic_add_fetch(&g_v8_live_workspaces, 1, __ATOMIC_RELEASE);
            return &w;
        }
        if (!w.in_flight || (w.has_event && cudaEventQuery(w.done) == cudaSuccess)) {
            if (recycle_slot == nullptr ||
                (recycle_slot->words < need_words && w.words >= need_words)) {
                recycle_slot = &w;
            }
        }
    }
    AttnV8Workspace* target = (free_slot != nullptr) ? free_slot : recycle_slot;
    if (target == nullptr) return nullptr;
    if (target->ptr != nullptr) {
        if (target->words >= need_words) {
            target->stream = stream;
            target->in_flight = false;
            target->has_event = false;
            target->retired = false;
            return target;
        }
        (void)cudaFree(target->ptr);
        target->ptr = nullptr;
        target->words = 0;
        target->in_flight = false;
        target->has_event = false;
        target->stream = nullptr;
        target->retired = false;
        __atomic_sub_fetch(&g_v8_live_workspaces, 1, __ATOMIC_RELEASE);
    }
    int* p = nullptr;
    if (cudaMalloc(&p, need_words * sizeof(int)) != cudaSuccess || p == nullptr) {
        free_slot_locked(*target);
        return nullptr;
    }
    if (target->done == nullptr &&
        cudaEventCreateWithFlags(&target->done, cudaEventDisableTiming) != cudaSuccess) {
        (void)cudaFree(p);
        target->done = nullptr;
        return nullptr;
    }
    target->device = device;
    target->stream = stream;
    target->ptr = p;
    target->words = need_words;
    target->in_flight = false;
    target->has_event = false;
    target->retired = false;
    __atomic_add_fetch(&g_v8_live_workspaces, 1, __ATOMIC_RELEASE);
    return target;
}

extern "C" void inkwell_attn_v8_release_stream(void* stream) {
    if (stream == nullptr) return;
    if (__atomic_load_n(&g_v8_live_workspaces, __ATOMIC_ACQUIRE) == 0) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    pthread_mutex_lock(&g_v8_mu);
    reclaim_retired_locked(dev);
    for (int i = 0; i < kMaxWorkspaces; ++i) {
        AttnV8Workspace& w = g_v8_workspaces[i];
        if (w.ptr == nullptr || w.retired || w.device != dev || w.stream != st) continue;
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
    pthread_mutex_unlock(&g_v8_mu);
}

extern "C" int inkwell_attn_v8_init() {
    if (env_dp4a_disabled()) return 0;
    pthread_mutex_lock(&g_v8_mu);
    const int ok = init_locked(true);
    pthread_mutex_unlock(&g_v8_mu);
    return ok;
}

extern "C" int inkwell_attn_v8_launch_ex(
        const void* k, const void* v, const float* q, const float* bias, float* out,
        int C, int pos0, int nh, int kv_cap, int swa_win, float scale,
        int ignore_env, void* stream) {
    if (!ignore_env && env_dp4a_disabled()) return 0;
    if (g_v8.state == 0) {
        pthread_mutex_lock(&g_v8_mu);
        (void)init_locked(false);
        pthread_mutex_unlock(&g_v8_mu);
    }
    if (g_v8.state != 1) return 0;
    if (C <= 0 || kv_cap <= 0 || pos0 < 0 || nh <= 0 || (nh % kGqa) != 0) return 0;
    if (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(out)) & 15u) != 0u) return 0;

    const int n_kv_head = nh / kGqa;
    int k_end = (swa_win > 0) ? (pos0 + C) : ((pos0 + C < kv_cap) ? (pos0 + C) : kv_cap);
    if (k_end <= 0) return 0;
    const int min_kpos = (swa_win > 0 && pos0 - swa_win + 1 > 0) ? (pos0 - swa_win + 1) : 0;
    if (swa_win > 0 && k_end - min_kpos > kv_cap) return 0;
    int tile_start = min_kpos / kBn;
    int n_tiles = (k_end - tile_start * kBn + kBn - 1) / kBn;
    if (n_tiles <= 0) return 0;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    const size_t need_words = static_cast<size_t>(n_kv_head) * n_tiles * kTileWords;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    pthread_mutex_lock(&g_v8_mu);
    AttnV8Workspace* ws = ensure_workspace_locked(need_words, st, dev);
    if (ws == nullptr) {
        pthread_mutex_unlock(&g_v8_mu);
        return 0;
    }
    int* pack = ws->ptr;

    const __half* kh = static_cast<const __half*>(k);
    const __half* vh = static_cast<const __half*>(v);
    void* kp_pack[8] = {&kh, &vh, &pack, &kv_cap, &tile_start, &k_end, &n_tiles, &swa_win};
    CUresult r = cuLaunchKernel(
        g_v8.prepack,
        static_cast<unsigned int>(n_tiles),
        static_cast<unsigned int>(n_kv_head),
        1u,
        128u, 1u, 1u,
        0u, static_cast<CUstream>(stream), kp_pack, nullptr);
    if (r != CUDA_SUCCESS) {
        pthread_mutex_unlock(&g_v8_mu);
        return 0;
    }
    ws->in_flight = true;

    const unsigned int gy = static_cast<unsigned int>((C * kGqa + kBm - 1) / kBm);
    void* kp_attn[12] = {
        &q, &bias, &pack, &out,
        &C, &pos0, &nh, &swa_win, &tile_start, &k_end, &n_tiles, &scale
    };
    CUfunction fn = (bias != nullptr) ? g_v8.attn_bias : g_v8.attn_nobias;
    r = cuLaunchKernel(
        fn,
        static_cast<unsigned int>(n_kv_head),
        gy,
        1u,
        128u, 1u, 1u,
        0u, static_cast<CUstream>(stream), kp_attn, nullptr);
    ws->has_event = (cudaEventRecord(ws->done, st) == cudaSuccess);
    pthread_mutex_unlock(&g_v8_mu);
    return (r == CUDA_SUCCESS) ? 1 : 0;
}

extern "C" int inkwell_attn_v8_launch(
        const void* k, const void* v, const float* q, const float* bias, float* out,
        int C, int pos0, int nh, int kv_cap, int swa_win, float scale, void* stream) {
    return inkwell_attn_v8_launch_ex(k, v, q, bias, out, C, pos0, nh, kv_cap, swa_win, scale, 0, stream);
}
