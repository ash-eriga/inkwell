// Native Pascal sm_61 __dp4a FlashAttention kernels for Qwen4-35B-A3B (Round 3).
//
// Single-byte int8 __dp4a architecture (2.3x-4.0x vs FP32 on GTX 1060 sm_61):
//   - Single-byte int8 Q quantized once per CTA into shared memory (`sq`),
//     freeing Q registers for 4 CTAs/SM occupancy.
//   - TILE = 16 tokens (4 groups of 4 tokens):
//     * Warps 0..3 stage V with register-only `__byte_perm` 4x4 byte transpose
//       and 100% conflict-free STS.32 into `sv_t[4][8][32]`.
//     * Warps 4..7 stage K in block-per-lane layout (LDG.128 for NVFP4,
//       align-2 LDG.16 for Q8_0) with 100% conflict-free STS.32 into `sk[4][8][32]`.
//   - Block-per-lane Q x K^T: 4 KV tokens processed in parallel per warp,
//     8 consecutive __dp4a per lane, only 3 shuffles (`xor 1, 2, 4`) for all
//     4 tokens at once.
//   - Online softmax once per 16 tokens + single-byte int8 __dp4a P x V:
//     4 consecutive __dp4a per output dim `e = 0..7` followed by ONE `fmaf`.

#pragma once

#include "qwen4_common.cuh"
#include "qwen4_nvfp4.cuh"

// ---------------------------------------------------------------------------
// __dp4a, packing, E2M1, and 4x4 __byte_perm transpose helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ int q4_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int a0 = static_cast<signed char>(a & 0xff);
    const int a1 = static_cast<signed char>((a >> 8) & 0xff);
    const int a2 = static_cast<signed char>((a >> 16) & 0xff);
    const int a3 = static_cast<signed char>((a >> 24) & 0xff);
    const int b0 = static_cast<signed char>(b & 0xff);
    const int b1 = static_cast<signed char>((b >> 8) & 0xff);
    const int b2 = static_cast<signed char>((b >> 16) & 0xff);
    const int b3 = static_cast<signed char>((b >> 24) & 0xff);
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}

__device__ __forceinline__ int q4_dp4a_pack4_i8(int a0, int a1, int a2, int a3) {
    return static_cast<int>(
        (static_cast<unsigned>(a0) & 0xffu) |
        ((static_cast<unsigned>(a1) & 0xffu) << 8) |
        ((static_cast<unsigned>(a2) & 0xffu) << 16) |
        ((static_cast<unsigned>(a3) & 0xffu) << 24));
}

// Exact 2 * E2M1 signed integer in [-12, +12] from a 4-bit NVFP4 nibble.
__device__ __forceinline__ int q4_e2m1_2x_i8(unsigned nib) {
    const int m = static_cast<int>((0xc8643210u >> ((nib & 7u) * 4u)) & 15u);
    return (nib & 8u) ? -m : m;
}

__device__ __forceinline__ int q4_e2m1_pack4(unsigned nib4) {
    return q4_dp4a_pack4_i8(
        q4_e2m1_2x_i8(nib4 & 15u),
        q4_e2m1_2x_i8((nib4 >> 4) & 15u),
        q4_e2m1_2x_i8((nib4 >> 8) & 15u),
        q4_e2m1_2x_i8((nib4 >> 12) & 15u));
}

// Alignment-safe 32-bit __ldg from 2-byte aligned pointer (Q8_0 blocks).
__device__ __forceinline__ int q4_load_i32_align2(const void* ptr) {
    const unsigned short* p = reinterpret_cast<const unsigned short*>(ptr);
    const unsigned lo = static_cast<unsigned>(__ldg(p));
    const unsigned hi = static_cast<unsigned>(__ldg(p + 1));
    return static_cast<int>(lo | (hi << 16));
}

// Register-only 4x4 byte matrix transpose via 8 single-cycle __byte_perm ops.
__device__ __forceinline__ void q4_transpose_4x4_bytes(
    int v0, int v1, int v2, int v3,
    int& vt0, int& vt1, int& vt2, int& vt3) {
    const int t0 = static_cast<int>(__byte_perm(static_cast<unsigned>(v0), static_cast<unsigned>(v1), 0x5140u));
    const int t1 = static_cast<int>(__byte_perm(static_cast<unsigned>(v2), static_cast<unsigned>(v3), 0x5140u));
    const int t2 = static_cast<int>(__byte_perm(static_cast<unsigned>(v0), static_cast<unsigned>(v1), 0x7362u));
    const int t3 = static_cast<int>(__byte_perm(static_cast<unsigned>(v2), static_cast<unsigned>(v3), 0x7362u));
    vt0 = static_cast<int>(__byte_perm(static_cast<unsigned>(t0), static_cast<unsigned>(t1), 0x5410u));
    vt1 = static_cast<int>(__byte_perm(static_cast<unsigned>(t0), static_cast<unsigned>(t1), 0x7632u));
    vt2 = static_cast<int>(__byte_perm(static_cast<unsigned>(t2), static_cast<unsigned>(t3), 0x5410u));
    vt3 = static_cast<int>(__byte_perm(static_cast<unsigned>(t2), static_cast<unsigned>(t3), 0x7632u));
}

// Quantize one DH=256 Q vector (held by one warp: 8 elems/lane, 4 lanes/blk32)
// into shared memory sq[q_slot][0..7][blk32] and sq_sc[q_slot][blk32].
// Returns true iff any element of Q in this warp is non-finite.
__device__ __forceinline__ bool q4_quant_q_to_smem(
    const float* __restrict__ q_ptr,
    int sq_slot[8][8],
    float sq_sc_slot[8],
    int lane,
    float q_scale_factor) {
    const int q_blk32 = lane >> 2;        // 0..7
    const int q_lane_in_blk = lane & 3;   // 0..3 (each lane owns 8 elems = 2 int32 words)

    float qf[8];
    float amax = 0.0f;
    bool lane_bad = false;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float v = __ldg(q_ptr + lane * 8 + e);
        qf[e] = v;
        const float a = fabsf(v);
        if (!isfinite(a)) lane_bad = true;
        amax = fmaxf(amax, a);
    }
    const bool warp_bad = (__any_sync(0xffffffffu, lane_bad) != 0);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    if (warp_bad || amax == 0.0f) {
        sq_slot[q_lane_in_blk * 2 + 0][q_blk32] = 0;
        sq_slot[q_lane_in_blk * 2 + 1][q_blk32] = 0;
        if (q_lane_in_blk == 0) sq_sc_slot[q_blk32] = 0.0f;
        return warp_bad;
    }

    const float inv_s = 127.0f / amax;
    const bool use_div = !isfinite(inv_s);
    const float sc = (amax * (1.0f / 127.0f)) * q_scale_factor;
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        int qi[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = qf[w * 4 + j];
            int v = __float2int_rn(use_div ? ((x / amax) * 127.0f) : (x * inv_s));
            qi[j] = max(-127, min(127, v));
        }
        sq_slot[q_lane_in_blk * 2 + w][q_blk32] = q4_dp4a_pack4_i8(qi[0], qi[1], qi[2], qi[3]);
    }
    if (q_lane_in_blk == 0) {
        sq_sc_slot[q_blk32] = sc;
    }
    return false;
}

// Load one 32-element NVFP4 K block (16 bytes via 1x LDG.128 + 2B scales)
// from Inkwell's 576-byte NVFP4 cell into 8 int32 words (2*E2M1 int8).
__device__ __forceinline__ void q4_load_k_nvfp4_blk32(
    const unsigned char* __restrict__ cell,
    int kh, int blk32,
    int k_w[8], float& kd0, float& kd1) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(cell + kh * 128 + blk32 * 16));
    k_w[0] = q4_e2m1_pack4(raw.x & 0xffffu);
    k_w[1] = q4_e2m1_pack4(raw.x >> 16);
    k_w[2] = q4_e2m1_pack4(raw.y & 0xffffu);
    k_w[3] = q4_e2m1_pack4(raw.y >> 16);
    k_w[4] = q4_e2m1_pack4(raw.z & 0xffffu);
    k_w[5] = q4_e2m1_pack4(raw.z >> 16);
    k_w[6] = q4_e2m1_pack4(raw.w & 0xffffu);
    k_w[7] = q4_e2m1_pack4(raw.w >> 16);
    const unsigned sc2 = static_cast<unsigned>(
        __ldg(reinterpret_cast<const unsigned short*>(cell + 512 + kh * 16 + blk32 * 2)));
    kd0 = q4_nvfp4::scales[min(sc2 & 0xffu, 127u)];
    kd1 = q4_nvfp4::scales[min(sc2 >> 8, 127u)];
}

// Load lane's 8 elements of NVFP4 V (2 int32 words of 2*E2M1 int8) + half scale.
__device__ __forceinline__ void q4_load_v_nvfp4_lane(
    const unsigned char* __restrict__ cell,
    int kh, int lane,
    int v_w[2], float& vsc) {
    const unsigned raw = __ldg(reinterpret_cast<const unsigned*>(cell + 256 + kh * 128 + lane * 4));
    v_w[0] = q4_e2m1_pack4(raw & 0xffffu);
    v_w[1] = q4_e2m1_pack4(raw >> 16);
    const unsigned sc_b = static_cast<unsigned>(__ldg(cell + 544 + kh * 16 + (lane >> 1)));
    vsc = 0.5f * q4_nvfp4::scales[min(sc_b, 127u)];
}

// Evaluate one TILE=16 NVFP4 tile (block-per-lane QxK^T + __dp4a PxV) for one query row.
// `valid_mask` bit u (0..15) indicates whether tile slot u is valid for this row.
__device__ __forceinline__ void q4_eval_tile16_nvfp4_row(
    const int sq_slot[8][8],
    const float sq_sc_slot[8],
    const int sk[4][8][32],
    const float sk_sc[16][16],
    const int sv_t[4][8][32],
    const float sv_sc[16][16],
    unsigned valid_mask,
    bool warp_bad,
    int lane,
    float (&acc)[8],
    float& m_val,
    float& l_val) {
    if (valid_mask == 0u || warp_bad) return;

    const int tok_k = lane >> 3;  // 0..3
    const int blk_k = lane & 7;   // 0..7
    const int v_blk = lane >> 1;  // 0..15
    const float qsc_blk = sq_sc_slot[blk_k];

    // 1. Block-per-lane Q x K^T across all 16 tokens (4 groups x 3 shuffles)
    float s[16];
    float m_tile = -INFINITY;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int u_tok = g * 4 + tok_k;
        int dot0 = 0;
        int dot1 = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            dot0 = q4_dp4a(sq_slot[w][blk_k],     sk[g][w][lane],     dot0);
            dot1 = q4_dp4a(sq_slot[w + 4][blk_k], sk[g][w + 4][lane], dot1);
        }
        float partial = qsc_blk * fmaf(static_cast<float>(dot0), sk_sc[u_tok][blk_k * 2],
                                       static_cast<float>(dot1) * sk_sc[u_tok][blk_k * 2 + 1]);
        partial += __shfl_xor_sync(0xffffffffu, partial, 1);
        partial += __shfl_xor_sync(0xffffffffu, partial, 2);
        partial += __shfl_xor_sync(0xffffffffu, partial, 4);
        const float score_tok = ((valid_mask & (1u << u_tok)) != 0u && isfinite(partial))
            ? partial : -INFINITY;
#pragma unroll
        for (int tk = 0; tk < 4; ++tk) {
            const float su = __shfl_sync(0xffffffffu, score_tok, tk * 8);
            s[g * 4 + tk] = su;
            m_tile = fmaxf(m_tile, su);
        }
    }

    if (m_tile == -INFINITY) return;

    // 2. Online softmax over all 16 tokens
    const float m_old = m_val;
    const float m_new = fmaxf(m_old, m_tile);
    if (m_new != m_old) {
        const float corr = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
        l_val *= corr;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] *= corr;
        m_val = m_new;
    }

    float pv[16];
    float l_tile = 0.0f;
    float pv_max = 0.0f;
#pragma unroll
    for (int u = 0; u < 16; ++u) {
        const float pu = (s[u] != -INFINITY) ? expf(s[u] - m_new) : 0.0f;
        l_tile += pu;
        const float pvu = pu * sv_sc[u][v_blk];
        pv[u] = pvu;
        pv_max = fmaxf(pv_max, pvu);
    }
    l_val += l_tile;

    // 3. Single-byte int8 __dp4a P x V (4 __dp4a + 1 fmaf per output dim)
    if (pv_max > 0.0f && isfinite(pv_max)) {
        const float pv_inv = 127.0f / pv_max;
        const float pv_sc = pv_max * (1.0f / 127.0f);
        int p4[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int p0 = min(127, __float2int_rn(pv[g * 4 + 0] * pv_inv));
            const int p1 = min(127, __float2int_rn(pv[g * 4 + 1] * pv_inv));
            const int p2 = min(127, __float2int_rn(pv[g * 4 + 2] * pv_inv));
            const int p3 = min(127, __float2int_rn(pv[g * 4 + 3] * pv_inv));
            p4[g] = q4_dp4a_pack4_i8(p0, p1, p2, p3);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            int vdot = q4_dp4a(p4[0], sv_t[0][e][lane], 0);
            vdot = q4_dp4a(p4[1], sv_t[1][e][lane], vdot);
            vdot = q4_dp4a(p4[2], sv_t[2][e][lane], vdot);
            vdot = q4_dp4a(p4[3], sv_t[3][e][lane], vdot);
            acc[e] = fmaf(static_cast<float>(vdot), pv_sc, acc[e]);
        }
    }
}

// ---------------------------------------------------------------------------
// 1A. Split-K NVFP4 decode & MTP speculative verify (`dim3(rows, 2 * split_cap)`)
//     TILE = 16, 12.25 KiB shmem, 4 CTAs/SM, 100% STS.32, single-byte __dp4a.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) q4_attn_nvfp4_splitk_dp4a_1row_kernel(
    const unsigned char* __restrict__ kv_u8,
    const int* __restrict__ ids,
    const int* __restrict__ counts,
    const float* __restrict__ q,
    float* __restrict__ partial,
    int slots, int split_cap, float scale) {
    constexpr int DH = 256;
    constexpr int TILE = 16;
    constexpr int N_QH = 16;
    constexpr int N_KVH = 2;
    constexpr int RATIO = 8;

    __shared__ int   sq[RATIO][8][8];
    __shared__ float sq_sc[RATIO][8];
    __shared__ int   sk[4][8][32];
    __shared__ float sk_sc[TILE][16];
    __shared__ int   sv_t[4][8][32];
    __shared__ float sv_sc[TILE][16];
    __shared__ unsigned s_valid_mask;

    const int r = blockIdx.x;
    const int bx = blockIdx.y;
    const int count = __ldg(counts + r);
    const bool dense = count < 0;
    const int n_ids = dense ? -count : max(0, min(count, q4_nvfp4::id_stride));
    const int ns = min(split_cap, (n_ids + 31) / 32);
    if (bx >= N_KVH * ns) return;

    const int kvh = bx / ns;
    const int split = bx % ns;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qh = kvh * RATIO + warp;
    const int* ids_r = dense ? nullptr : (ids + static_cast<long long>(r) * q4_nvfp4::id_stride);

    const float* qp = q + (static_cast<long long>(r) * N_QH + qh) * DH;
    const bool warp_bad = q4_quant_q_to_smem(qp, sq[warp], sq_sc[warp], lane, scale * 0.5f);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m = -INFINITY;
    float l = 0.0f;

    const int tok_k = lane >> 3;
    const int blk_k = lane & 7;
    const int v_blk = lane >> 1;
    const bool is_v_sc_lane = (lane & 1) == 0;

    for (int j = 0; split + j * ns < n_ids; j += TILE) {
        if (warp < 4) {
            const int g = warp;
            int vw_tok[4][2];
            unsigned grp_mask = 0u;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int u_tok = g * 4 + u;
                const int t = split + (j + u_tok) * ns;
                const int pos = (t < n_ids) ? (ids_r ? __ldg(ids_r + t) : t) : -1;
                float vsc = 0.0f;
                if (pos >= 0 && pos < slots) {
                    grp_mask |= (1u << u_tok);
                    q4_load_v_nvfp4_lane(
                        kv_u8 + static_cast<long long>(pos) * q4_nvfp4::cell_bytes,
                        kvh, lane, vw_tok[u], vsc);
                } else {
                    vw_tok[u][0] = 0;
                    vw_tok[u][1] = 0;
                }
                if (is_v_sc_lane) sv_sc[u_tok][v_blk] = vsc;
            }
            int vt0, vt1, vt2, vt3;
            q4_transpose_4x4_bytes(vw_tok[0][0], vw_tok[1][0], vw_tok[2][0], vw_tok[3][0],
                                   vt0, vt1, vt2, vt3);
            sv_t[g][0][lane] = vt0;
            sv_t[g][1][lane] = vt1;
            sv_t[g][2][lane] = vt2;
            sv_t[g][3][lane] = vt3;
            q4_transpose_4x4_bytes(vw_tok[0][1], vw_tok[1][1], vw_tok[2][1], vw_tok[3][1],
                                   vt0, vt1, vt2, vt3);
            sv_t[g][4][lane] = vt0;
            sv_t[g][5][lane] = vt1;
            sv_t[g][6][lane] = vt2;
            sv_t[g][7][lane] = vt3;
            if (warp == 0 && lane == 0) {
                // Warp 0 lane 0 computes the full 16-bit valid mask cleanly below.
                unsigned fm = 0u;
#pragma unroll
                for (int u = 0; u < TILE; ++u) {
                    const int t = split + (j + u) * ns;
                    const int pos = (t < n_ids) ? (ids_r ? __ldg(ids_r + t) : t) : -1;
                    if (pos >= 0 && pos < slots) fm |= (1u << u);
                }
                s_valid_mask = fm;
            }
            (void)grp_mask;
        } else {
            const int g = warp - 4;
            const int u_tok = g * 4 + tok_k;
            const int t = split + (j + u_tok) * ns;
            const int pos = (t < n_ids) ? (ids_r ? __ldg(ids_r + t) : t) : -1;
            int k_w[8];
            float kd0 = 0.0f, kd1 = 0.0f;
            if (pos >= 0 && pos < slots) {
                q4_load_k_nvfp4_blk32(
                    kv_u8 + static_cast<long long>(pos) * q4_nvfp4::cell_bytes,
                    kvh, blk_k, k_w, kd0, kd1);
            } else {
#pragma unroll
                for (int w = 0; w < 8; ++w) k_w[w] = 0;
            }
#pragma unroll
            for (int w = 0; w < 8; ++w) sk[g][w][lane] = k_w[w];
            sk_sc[u_tok][blk_k * 2] = kd0;
            sk_sc[u_tok][blk_k * 2 + 1] = kd1;
        }
        __syncthreads();

        q4_eval_tile16_nvfp4_row(sq[warp], sq_sc[warp], sk, sk_sc, sv_t, sv_sc,
                                 s_valid_mask, warp_bad, lane, acc, m, l);
        __syncthreads();
    }

    float* pr = partial + static_cast<long long>(r) * N_QH * split_cap * (DH + 2)
        + static_cast<long long>(qh * ns + split) * (DH + 2);
    if (lane == 0) {
        pr[0] = m;
        pr[1] = l;
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        pr[2 + lane * 8 + e] = acc[e];
    }
}

// ---------------------------------------------------------------------------
// 1B-i. Online NVFP4 prefill (remapped waves / sparse): BM=1, TILE=16
//       12.25 KiB shmem, 4 CTAs/SM, 100% STS.32, single-byte __dp4a.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) q4_attn_online_nvfp4_dp4a_bm1_kernel(
    const unsigned char* __restrict__ kv_u8,
    const int* __restrict__ ids,
    const int* __restrict__ counts,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int end, int rows, float scale) {
    constexpr int DH = 256;
    constexpr int TILE = 16;
    constexpr int N_QH = 16;
    constexpr long long Q_PITCH = static_cast<long long>(N_QH) * DH;

    __shared__ int   sq[8][8][8];
    __shared__ float sq_sc[8][8];
    __shared__ int   sk[4][8][32];
    __shared__ float sk_sc[TILE][16];
    __shared__ int   sv_t[4][8][32];
    __shared__ float sv_sc[TILE][16];
    __shared__ unsigned s_valid_mask;

    const int row = blockIdx.x;
    if (row >= rows) return;
    const int kh = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = kh * 8 + warp;

    const int count = __ldg(counts + row);
    const bool dense = count < 0;
    const int T = dense ? min(-count, end) : max(0, min(count, q4_nvfp4::id_stride));
    const int* ids_r = dense ? nullptr : (ids + static_cast<long long>(row) * q4_nvfp4::id_stride);

    const long long qbase = static_cast<long long>(row) * Q_PITCH + static_cast<long long>(h) * DH;
    const bool warp_bad = q4_quant_q_to_smem(q + qbase, sq[warp], sq_sc[warp], lane, scale * 0.5f);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m = -INFINITY;
    float l = 0.0f;

    const int tok_k = lane >> 3;
    const int blk_k = lane & 7;
    const int v_blk = lane >> 1;
    const bool is_v_sc_lane = (lane & 1) == 0;

    for (int j0 = 0; j0 < T; j0 += TILE) {
        if (warp < 4) {
            const int g = warp;
            int vw_tok[4][2];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int u_tok = g * 4 + u;
                const int j = j0 + u_tok;
                const int pos = (j < T) ? (ids_r ? __ldg(ids_r + j) : j) : -1;
                float vsc = 0.0f;
                if (pos >= 0 && pos < end) {
                    q4_load_v_nvfp4_lane(
                        kv_u8 + static_cast<long long>(pos) * q4_nvfp4::cell_bytes,
                        kh, lane, vw_tok[u], vsc);
                } else {
                    vw_tok[u][0] = 0;
                    vw_tok[u][1] = 0;
                }
                if (is_v_sc_lane) sv_sc[u_tok][v_blk] = vsc;
            }
            int vt0, vt1, vt2, vt3;
            q4_transpose_4x4_bytes(vw_tok[0][0], vw_tok[1][0], vw_tok[2][0], vw_tok[3][0],
                                   vt0, vt1, vt2, vt3);
            sv_t[g][0][lane] = vt0;
            sv_t[g][1][lane] = vt1;
            sv_t[g][2][lane] = vt2;
            sv_t[g][3][lane] = vt3;
            q4_transpose_4x4_bytes(vw_tok[0][1], vw_tok[1][1], vw_tok[2][1], vw_tok[3][1],
                                   vt0, vt1, vt2, vt3);
            sv_t[g][4][lane] = vt0;
            sv_t[g][5][lane] = vt1;
            sv_t[g][6][lane] = vt2;
            sv_t[g][7][lane] = vt3;
            if (warp == 0 && lane == 0) {
                unsigned fm = 0u;
#pragma unroll
                for (int u = 0; u < TILE; ++u) {
                    const int j = j0 + u;
                    const int pos = (j < T) ? (ids_r ? __ldg(ids_r + j) : j) : -1;
                    if (pos >= 0 && pos < end) fm |= (1u << u);
                }
                s_valid_mask = fm;
            }
        } else {
            const int g = warp - 4;
            const int u_tok = g * 4 + tok_k;
            const int j = j0 + u_tok;
            const int pos = (j < T) ? (ids_r ? __ldg(ids_r + j) : j) : -1;
            int k_w[8];
            float kd0 = 0.0f, kd1 = 0.0f;
            if (pos >= 0 && pos < end) {
                q4_load_k_nvfp4_blk32(
                    kv_u8 + static_cast<long long>(pos) * q4_nvfp4::cell_bytes,
                    kh, blk_k, k_w, kd0, kd1);
            } else {
#pragma unroll
                for (int w = 0; w < 8; ++w) k_w[w] = 0;
            }
#pragma unroll
            for (int w = 0; w < 8; ++w) sk[g][w][lane] = k_w[w];
            sk_sc[u_tok][blk_k * 2] = kd0;
            sk_sc[u_tok][blk_k * 2 + 1] = kd1;
        }
        __syncthreads();

        q4_eval_tile16_nvfp4_row(sq[warp], sq_sc[warp], sk, sk_sc, sv_t, sv_sc,
                                 s_valid_mask, warp_bad, lane, acc, m, l);
        __syncthreads();
    }

    const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        out[qbase + lane * 8 + e] = (acc[e] * inv_l) * __ldg(gate + qbase + lane * 8 + e);
    }
}

// ---------------------------------------------------------------------------
// 1B-ii. Online NVFP4 dense prefill: BM=2, TILE=16
//        14.5 KiB shmem, 4 CTAs/SM, 100% STS.32, single-byte __dp4a.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) q4_attn_online_nvfp4_dp4a_bm2_kernel(
    const unsigned char* __restrict__ kv_u8,
    const int* __restrict__ ids,
    const int* __restrict__ counts,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int end, int rows, float scale) {
    constexpr int DH = 256;
    constexpr int TILE = 16;
    constexpr int N_QH = 16;
    constexpr long long Q_PITCH = static_cast<long long>(N_QH) * DH;

    __shared__ int   sq[16][8][8];
    __shared__ float sq_sc[16][8];
    __shared__ int   sk[4][8][32];
    __shared__ float sk_sc[TILE][16];
    __shared__ int   sv_t[4][8][32];
    __shared__ float sv_sc[TILE][16];
    __shared__ int   s_T[2];
    __shared__ int   s_dense[2];
    __shared__ int   s_meta[3];  // [0]=both_dense, [1]=T_min, [2]=T_max
    __shared__ unsigned s_valid_mask;

    const int row0 = blockIdx.x * 2;
    const int kh = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = kh * 8 + warp;

    if (threadIdx.x == 0) {
        const bool v0 = row0 < rows;
        const bool v1 = (row0 + 1) < rows;
        const int c0 = v0 ? __ldg(counts + row0) : 0;
        const int c1 = v1 ? __ldg(counts + row0 + 1) : 0;
        const bool d0 = v0 && c0 < 0;
        const bool d1 = v1 && c1 < 0;
        const int t0 = v0 ? (d0 ? min(-c0, end) : max(0, min(c0, q4_nvfp4::id_stride))) : 0;
        const int t1 = v1 ? (d1 ? min(-c1, end) : max(0, min(c1, q4_nvfp4::id_stride))) : 0;
        s_dense[0] = d0 ? 1 : 0;
        s_dense[1] = d1 ? 1 : 0;
        s_T[0] = t0;
        s_T[1] = t1;
        s_meta[0] = (v0 && v1 && d0 && d1) ? 1 : 0;
        s_meta[1] = min(t0, t1);
        s_meta[2] = max(t0, t1);
    }

    const bool valid0 = row0 < rows;
    const bool valid1 = (row0 + 1) < rows;
    const long long qbase0 = static_cast<long long>(row0) * Q_PITCH + static_cast<long long>(h) * DH;
    const long long qbase1 = qbase0 + Q_PITCH;
    const bool bad0 = valid0 ? q4_quant_q_to_smem(q + qbase0, sq[warp * 2 + 0], sq_sc[warp * 2 + 0], lane, scale * 0.5f) : false;
    const bool bad1 = valid1 ? q4_quant_q_to_smem(q + qbase1, sq[warp * 2 + 1], sq_sc[warp * 2 + 1], lane, scale * 0.5f) : false;

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    __syncthreads();

    const int tok_k = lane >> 3;
    const int blk_k = lane & 7;
    const int v_blk = lane >> 1;
    const bool is_v_sc_lane = (lane & 1) == 0;

    if (s_meta[0] != 0) {
        const int t_min = s_meta[1];
        const int t_max = s_meta[2];
        for (int j0 = 0; j0 < t_max; j0 += TILE) {
            if (warp < 4) {
                const int g = warp;
                int vw_tok[4][2];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int u_tok = g * 4 + u;
                    const int pos = j0 + u_tok;
                    float vsc = 0.0f;
                    if (pos < t_max && pos < end) {
                        q4_load_v_nvfp4_lane(
                            kv_u8 + static_cast<long long>(pos) * q4_nvfp4::cell_bytes,
                            kh, lane, vw_tok[u], vsc);
                    } else {
                        vw_tok[u][0] = 0;
                        vw_tok[u][1] = 0;
                    }
                    if (is_v_sc_lane) sv_sc[u_tok][v_blk] = vsc;
                }
                int vt0, vt1, vt2, vt3;
                q4_transpose_4x4_bytes(vw_tok[0][0], vw_tok[1][0], vw_tok[2][0], vw_tok[3][0],
                                       vt0, vt1, vt2, vt3);
                sv_t[g][0][lane] = vt0;
                sv_t[g][1][lane] = vt1;
                sv_t[g][2][lane] = vt2;
                sv_t[g][3][lane] = vt3;
                q4_transpose_4x4_bytes(vw_tok[0][1], vw_tok[1][1], vw_tok[2][1], vw_tok[3][1],
                                       vt0, vt1, vt2, vt3);
                sv_t[g][4][lane] = vt0;
                sv_t[g][5][lane] = vt1;
                sv_t[g][6][lane] = vt2;
                sv_t[g][7][lane] = vt3;
            } else {
                const int g = warp - 4;
                const int u_tok = g * 4 + tok_k;
                const int pos = j0 + u_tok;
                int k_w[8];
                float kd0 = 0.0f, kd1 = 0.0f;
                if (pos < t_max && pos < end) {
                    q4_load_k_nvfp4_blk32(
                        kv_u8 + static_cast<long long>(pos) * q4_nvfp4::cell_bytes,
                        kh, blk_k, k_w, kd0, kd1);
                } else {
#pragma unroll
                    for (int w = 0; w < 8; ++w) k_w[w] = 0;
                }
#pragma unroll
                for (int w = 0; w < 8; ++w) sk[g][w][lane] = k_w[w];
                sk_sc[u_tok][blk_k * 2] = kd0;
                sk_sc[u_tok][blk_k * 2 + 1] = kd1;
            }
            __syncthreads();

            unsigned mk0 = 0xffffu;
            unsigned mk1 = 0xffffu;
            if (j0 + TILE > t_min) {
                const int rem0 = max(0, min(TILE, min(s_T[0], end) - j0));
                const int rem1 = max(0, min(TILE, min(s_T[1], end) - j0));
                mk0 = (rem0 == 16) ? 0xffffu : ((1u << rem0) - 1u);
                mk1 = (rem1 == 16) ? 0xffffu : ((1u << rem1) - 1u);
            }
            q4_eval_tile16_nvfp4_row(sq[warp * 2 + 0], sq_sc[warp * 2 + 0], sk, sk_sc, sv_t, sv_sc,
                                     mk0, bad0, lane, acc0, m0, l0);
            q4_eval_tile16_nvfp4_row(sq[warp * 2 + 1], sq_sc[warp * 2 + 1], sk, sk_sc, sv_t, sv_sc,
                                     mk1, bad1, lane, acc1, m1, l1);
            __syncthreads();
        }
    } else {
        for (int r = 0; r < 2; ++r) {
            const int gr = row0 + r;
            if (gr >= rows) continue;
            const bool dr = s_dense[r] != 0;
            const int tr = s_T[r];
            const int* ids_r = dr ? nullptr : (ids + static_cast<long long>(gr) * q4_nvfp4::id_stride);
            for (int j0 = 0; j0 < tr; j0 += TILE) {
                if (warp < 4) {
                    const int g = warp;
                    int vw_tok[4][2];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int u_tok = g * 4 + u;
                        const int j = j0 + u_tok;
                        const int pos = (j < tr) ? (ids_r ? __ldg(ids_r + j) : j) : -1;
                        float vsc = 0.0f;
                        if (pos >= 0 && pos < end) {
                            q4_load_v_nvfp4_lane(
                                kv_u8 + static_cast<long long>(pos) * q4_nvfp4::cell_bytes,
                                kh, lane, vw_tok[u], vsc);
                        } else {
                            vw_tok[u][0] = 0;
                            vw_tok[u][1] = 0;
                        }
                        if (is_v_sc_lane) sv_sc[u_tok][v_blk] = vsc;
                    }
                    int vt0, vt1, vt2, vt3;
                    q4_transpose_4x4_bytes(vw_tok[0][0], vw_tok[1][0], vw_tok[2][0], vw_tok[3][0],
                                           vt0, vt1, vt2, vt3);
                    sv_t[g][0][lane] = vt0;
                    sv_t[g][1][lane] = vt1;
                    sv_t[g][2][lane] = vt2;
                    sv_t[g][3][lane] = vt3;
                    q4_transpose_4x4_bytes(vw_tok[0][1], vw_tok[1][1], vw_tok[2][1], vw_tok[3][1],
                                           vt0, vt1, vt2, vt3);
                    sv_t[g][4][lane] = vt0;
                    sv_t[g][5][lane] = vt1;
                    sv_t[g][6][lane] = vt2;
                    sv_t[g][7][lane] = vt3;
                    if (warp == 0 && lane == 0) {
                        unsigned fm = 0u;
#pragma unroll
                        for (int u = 0; u < TILE; ++u) {
                            const int j = j0 + u;
                            const int pos = (j < tr) ? (ids_r ? __ldg(ids_r + j) : j) : -1;
                            if (pos >= 0 && pos < end) fm |= (1u << u);
                        }
                        s_valid_mask = fm;
                    }
                } else {
                    const int g = warp - 4;
                    const int u_tok = g * 4 + tok_k;
                    const int j = j0 + u_tok;
                    const int pos = (j < tr) ? (ids_r ? __ldg(ids_r + j) : j) : -1;
                    int k_w[8];
                    float kd0 = 0.0f, kd1 = 0.0f;
                    if (pos >= 0 && pos < end) {
                        q4_load_k_nvfp4_blk32(
                            kv_u8 + static_cast<long long>(pos) * q4_nvfp4::cell_bytes,
                            kh, blk_k, k_w, kd0, kd1);
                    } else {
#pragma unroll
                        for (int w = 0; w < 8; ++w) k_w[w] = 0;
                    }
#pragma unroll
                    for (int w = 0; w < 8; ++w) sk[g][w][lane] = k_w[w];
                    sk_sc[u_tok][blk_k * 2] = kd0;
                    sk_sc[u_tok][blk_k * 2 + 1] = kd1;
                }
                __syncthreads();

                if (r == 0) {
                    q4_eval_tile16_nvfp4_row(sq[warp * 2 + 0], sq_sc[warp * 2 + 0], sk, sk_sc, sv_t, sv_sc,
                                             s_valid_mask, bad0, lane, acc0, m0, l0);
                } else {
                    q4_eval_tile16_nvfp4_row(sq[warp * 2 + 1], sq_sc[warp * 2 + 1], sk, sk_sc, sv_t, sv_sc,
                                             s_valid_mask, bad1, lane, acc1, m1, l1);
                }
                __syncthreads();
            }
        }
    }

    if (valid0) {
        const float inv_l0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            out[qbase0 + lane * 8 + e] = (acc0[e] * inv_l0) * __ldg(gate + qbase0 + lane * 8 + e);
        }
    }
    if (valid1) {
        const float inv_l1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            out[qbase1 + lane * 8 + e] = (acc1[e] * inv_l1) * __ldg(gate + qbase1 + lane * 8 + e);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Q8_0 paged Split-K attention with block-per-lane __dp4a QxK^T and
//    __byte_perm transposed __dp4a PxV (TILE = 16, 100% STS.32, 4 CTAs/SM).
// ---------------------------------------------------------------------------
template <int NB, int PAGE1, int TILE_UNUSED>
__global__ void __launch_bounds__(256, 4) q4_attn_paged_q8_dp4a_kernel(
    const q4_kv_q8_block* __restrict__ kv,
    const int* __restrict__ block_table, int page_tokens,
    const int* __restrict__ ids, int n_ids, int n_kv,
    const float* __restrict__ q, float* __restrict__ partial,
    int n_kvh, int ratio, int n_splits, float scale) {
    static_assert(NB == 8, "Q8_0 dp4a geometry");
    constexpr int DH = NB * 32;
    constexpr int TILE = 16;

    __shared__ int   sq[8][8][8];
    __shared__ float sq_sc[8][8];
    __shared__ int   sk[4][8][32];
    __shared__ float sk_d[TILE][NB];
    __shared__ int   sv_t[4][8][32];
    __shared__ float sv_d[TILE][NB];
    __shared__ unsigned s_valid_mask;

    const int kvh = blockIdx.x / n_splits;
    const int split = blockIdx.x % n_splits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int nb_tensor = n_kvh * NB;
    const long long k_off = static_cast<long long>(kvh) * NB;
    const long long v_off = k_off + static_cast<long long>(page_tokens) * nb_tensor;

    const int qh = kvh * ratio + warp;
    const bool active = warp < ratio;
    const bool warp_bad = active
        ? q4_quant_q_to_smem(q + static_cast<long long>(qh) * DH, sq[warp], sq_sc[warp], lane, scale)
        : false;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m = -INFINITY;
    float l = 0.0f;

    const int tok_k = lane >> 3;
    const int blk_k = lane & 7;
    const int v_blk = lane >> 2;
    const int v_sub = lane & 3;

    for (int j = 0; split + j * n_splits < n_ids; j += TILE) {
        if (warp < 4) {
            const int g = warp;
            int vw_tok[4][2];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int u_tok = g * 4 + u;
                const int t = split + (j + u_tok) * n_splits;
                const int pos = (t < n_ids) ? __ldg(ids + t) : -1;
                float vd = 0.0f;
                if (pos >= 0 && pos < n_kv) {
                    const q4_kv_q8_block* cell;
                    if (PAGE1) {
                        cell = kv + static_cast<long long>(pos) * (2 * nb_tensor);
                    } else {
                        const int page = __ldg(block_table + pos / page_tokens);
                        const int slot = pos - (pos / page_tokens) * page_tokens;
                        cell = kv + static_cast<long long>(page) * (2LL * page_tokens * nb_tensor)
                                  + static_cast<long long>(slot) * nb_tensor;
                    }
                    const q4_kv_q8_block* vb = cell + v_off + v_blk;
                    const unsigned char* qs = reinterpret_cast<const unsigned char*>(vb) + 2 + v_sub * 8;
                    vw_tok[u][0] = q4_load_i32_align2(qs);
                    vw_tok[u][1] = q4_load_i32_align2(qs + 4);
                    if (v_sub == 0) vd = __half2float(__ldg(&vb->d));
                } else {
                    vw_tok[u][0] = 0;
                    vw_tok[u][1] = 0;
                }
                if (v_sub == 0) sv_d[u_tok][v_blk] = vd;
            }
            int vt0, vt1, vt2, vt3;
            q4_transpose_4x4_bytes(vw_tok[0][0], vw_tok[1][0], vw_tok[2][0], vw_tok[3][0],
                                   vt0, vt1, vt2, vt3);
            sv_t[g][0][lane] = vt0;
            sv_t[g][1][lane] = vt1;
            sv_t[g][2][lane] = vt2;
            sv_t[g][3][lane] = vt3;
            q4_transpose_4x4_bytes(vw_tok[0][1], vw_tok[1][1], vw_tok[2][1], vw_tok[3][1],
                                   vt0, vt1, vt2, vt3);
            sv_t[g][4][lane] = vt0;
            sv_t[g][5][lane] = vt1;
            sv_t[g][6][lane] = vt2;
            sv_t[g][7][lane] = vt3;
            if (warp == 0 && lane == 0) {
                unsigned fm = 0u;
#pragma unroll
                for (int u = 0; u < TILE; ++u) {
                    const int t = split + (j + u) * n_splits;
                    const int pos = (t < n_ids) ? __ldg(ids + t) : -1;
                    if (pos >= 0 && pos < n_kv) fm |= (1u << u);
                }
                s_valid_mask = fm;
            }
        } else {
            const int g = warp - 4;
            const int u_tok = g * 4 + tok_k;
            const int t = split + (j + u_tok) * n_splits;
            const int pos = (t < n_ids) ? __ldg(ids + t) : -1;
            int k_w[8];
            float kd = 0.0f;
            if (pos >= 0 && pos < n_kv) {
                const q4_kv_q8_block* cell;
                if (PAGE1) {
                    cell = kv + static_cast<long long>(pos) * (2 * nb_tensor);
                } else {
                    const int page = __ldg(block_table + pos / page_tokens);
                    const int slot = pos - (pos / page_tokens) * page_tokens;
                    cell = kv + static_cast<long long>(page) * (2LL * page_tokens * nb_tensor)
                              + static_cast<long long>(slot) * nb_tensor;
                }
                const q4_kv_q8_block* kb = cell + k_off + blk_k;
                kd = __half2float(__ldg(&kb->d));
                const unsigned char* qs = reinterpret_cast<const unsigned char*>(kb) + 2;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    k_w[w] = q4_load_i32_align2(qs + w * 4);
                }
            } else {
#pragma unroll
                for (int w = 0; w < 8; ++w) k_w[w] = 0;
            }
#pragma unroll
            for (int w = 0; w < 8; ++w) sk[g][w][lane] = k_w[w];
            sk_d[u_tok][blk_k] = kd;
        }
        __syncthreads();

        const unsigned valid_mask = s_valid_mask;
        if (active && valid_mask != 0u && !warp_bad) {
            const float qsc_blk = sq_sc[warp][blk_k];
            float s[16];
            float m_tile = -INFINITY;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int u_tok = g * 4 + tok_k;
                int dot = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    dot = q4_dp4a(sq[warp][w][blk_k], sk[g][w][lane], dot);
                }
                float partial = static_cast<float>(dot) * (qsc_blk * sk_d[u_tok][blk_k]);
                partial += __shfl_xor_sync(0xffffffffu, partial, 1);
                partial += __shfl_xor_sync(0xffffffffu, partial, 2);
                partial += __shfl_xor_sync(0xffffffffu, partial, 4);
                const float score_tok = ((valid_mask & (1u << u_tok)) != 0u && isfinite(partial))
                    ? partial : -INFINITY;
#pragma unroll
                for (int tk = 0; tk < 4; ++tk) {
                    const float su = __shfl_sync(0xffffffffu, score_tok, tk * 8);
                    s[g * 4 + tk] = su;
                    m_tile = fmaxf(m_tile, su);
                }
            }

            if (m_tile != -INFINITY) {
                const float m_old = m;
                const float m_new = fmaxf(m_old, m_tile);
                if (m_new != m_old) {
                    const float corr = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                    l *= corr;
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[e] *= corr;
                    m = m_new;
                }

                float pv[16];
                float l_tile = 0.0f;
                float pv_max = 0.0f;
#pragma unroll
                for (int u = 0; u < 16; ++u) {
                    const float pu = (s[u] != -INFINITY) ? expf(s[u] - m_new) : 0.0f;
                    l_tile += pu;
                    const float pvu = pu * sv_d[u][v_blk];
                    pv[u] = pvu;
                    pv_max = fmaxf(pv_max, fabsf(pvu));
                }
                l += l_tile;

                if (pv_max > 0.0f && isfinite(pv_max)) {
                    const float pv_inv = 127.0f / pv_max;
                    const float pv_sc = pv_max * (1.0f / 127.0f);
                    int p4[4];
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const int p0 = max(-127, min(127, __float2int_rn(pv[g * 4 + 0] * pv_inv)));
                        const int p1 = max(-127, min(127, __float2int_rn(pv[g * 4 + 1] * pv_inv)));
                        const int p2 = max(-127, min(127, __float2int_rn(pv[g * 4 + 2] * pv_inv)));
                        const int p3 = max(-127, min(127, __float2int_rn(pv[g * 4 + 3] * pv_inv)));
                        p4[g] = q4_dp4a_pack4_i8(p0, p1, p2, p3);
                    }
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        int vdot = q4_dp4a(p4[0], sv_t[0][e][lane], 0);
                        vdot = q4_dp4a(p4[1], sv_t[1][e][lane], vdot);
                        vdot = q4_dp4a(p4[2], sv_t[2][e][lane], vdot);
                        vdot = q4_dp4a(p4[3], sv_t[3][e][lane], vdot);
                        acc[e] = fmaf(static_cast<float>(vdot), pv_sc, acc[e]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active) return;
    float* p = partial + static_cast<long long>(qh * n_splits + split) * (DH + 2);
    if (lane == 0) {
        p[0] = m;
        p[1] = l;
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        p[2 + lane * 8 + e] = acc[e];
    }
}
