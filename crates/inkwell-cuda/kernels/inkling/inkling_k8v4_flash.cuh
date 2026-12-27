// Native sm_61 __dp4a FlashAttention kernel for Inkling K8V4 prefill (GQA-3,
// head_dim = 128, causal + SWA ring, zero-logit sink, relative position bias,
// optional H128 Q/K/V rotations, and optional factored PatternKV-V4).
//
// Architecture (Pascal sm_61, GTX 1060, ~9.8:1 IDP4A:SHFL in Phase 2):
//   * CTA shape: 384 threads (12 warps = 3 GQA query heads x 4 warps/head),
//     Bq = 16 query tokens/CTA (48 effective query rows -> 4 rows/warp),
//     Bk = 64 KV rows/tile (2 keys/lane: key0 = lane, key1 = lane + 32),
//     __launch_bounds__(384, 2) (768 threads/SM, 80 regs/thread; sm_61 ptxas:
//     80 B stack frame non-PKV / 96 B stack frame PKV, ~33% faster than 1-CTA
//     uncapped due to 2-CTA/SM latency hiding).
//   * Register pressure optimization across the k0 loop:
//       - Per-lane `vmn` accumulators live in 0-conflict shared memory
//         `s_vmn_acc[12][4][2][32]` (12 KiB), freeing 8 persistent regs.
//       - `Kh8`/`Vh4`/`Mh`/`bias_base_w` pointers and cheap derived lane IDs
//         are computed locally inside Phase 1 / `!row_far` rather than carried
//         across the loop.
//       - Phase 2a unrolls `d16` by 2 and Phase 2d full tiles (`kcnt == 64`)
//         unroll `k4 = 0..15` by 4 for LDS.128 / IDP4A pipelining.
//   * Pre-folded `vmn_eff = fmaf(7.5f, vsc, vmn)` in Phase 1 removes 32 FP32
//     ops/tile in Phase 2c, combines Half A + Half B into 1 s_vmn_acc RMW per
//     row per 64-key tile, and uses `min(255u, __float2uint_rn(e * inv))`.
//   * Fast base-2 MUFU math (`ex2.approx.ftz.f32`, `rcp.approx.ftz.f32`, and
//     1 Newton-Raphson step for final `1/L`), deferred `L` warp reduction,
//     unified `pmax`, 2x2 `__byte_perm` (`PRMT`) packing (52 SHFL vs 512 IDP4A
//     per 64-key tile), and `if (mx > m_old)` rescale guard.
//   * Shared memory: 43,776 B (42.75 KiB, non-PKV) / 48,512 B (47.375 KiB, PKV),
//     both <= 48 KiB/CTA and fitting 2 CTAs/SM inside GTX 1060's 96 KiB SM smem.

#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "inkling_k8v4.cuh"

namespace ink_k8v4_flash {

constexpr int kHd = 128;
constexpr int kBq = 16;
constexpr int kBk = 64;
constexpr int kRelExtent = 1024;
constexpr int kBiasStride = 1025;
constexpr float kMasked = -1e30f;
constexpr float kLog2E = 1.4426950408889634f;

__device__ __forceinline__ int ink_dp4a_s8(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    int d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    const unsigned int ua = (unsigned int)a;
    const unsigned int ub = (unsigned int)b;
    int d = c;
    d += (int)(signed char)(ua & 0xffu) * (int)(signed char)(ub & 0xffu);
    d += (int)(signed char)((ua >> 8) & 0xffu) * (int)(signed char)((ub >> 8) & 0xffu);
    d += (int)(signed char)((ua >> 16) & 0xffu) * (int)(signed char)((ub >> 16) & 0xffu);
    d += (int)(signed char)((ua >> 24) & 0xffu) * (int)(signed char)((ub >> 24) & 0xffu);
    return d;
#endif
}

__device__ __forceinline__ unsigned int ink_dp4a_u8(
        unsigned int a, unsigned int b, unsigned int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    unsigned int d;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    unsigned int d = c;
    d += (a & 0xffu) * (b & 0xffu);
    d += ((a >> 8) & 0xffu) * ((b >> 8) & 0xffu);
    d += ((a >> 16) & 0xffu) * ((b >> 16) & 0xffu);
    d += ((a >> 24) & 0xffu) * ((b >> 24) & 0xffu);
    return d;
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

__device__ __forceinline__ int ring_slot(
        int slot0, int kr, int kv_cap, int swa_win) {
    int s = slot0 + kr;
    if (swa_win > 0) {
        while (s >= kv_cap) s -= kv_cap;
    }
    return s;
}

__device__ __forceinline__ void pv_dp4a_4x4(
        uint4 pp, uint4 vv, unsigned int uacc[4][4]) {
    uacc[0][0] = ink_dp4a_u8(pp.x, vv.x, uacc[0][0]);
    uacc[0][1] = ink_dp4a_u8(pp.x, vv.y, uacc[0][1]);
    uacc[0][2] = ink_dp4a_u8(pp.x, vv.z, uacc[0][2]);
    uacc[0][3] = ink_dp4a_u8(pp.x, vv.w, uacc[0][3]);

    uacc[1][0] = ink_dp4a_u8(pp.y, vv.x, uacc[1][0]);
    uacc[1][1] = ink_dp4a_u8(pp.y, vv.y, uacc[1][1]);
    uacc[1][2] = ink_dp4a_u8(pp.y, vv.z, uacc[1][2]);
    uacc[1][3] = ink_dp4a_u8(pp.y, vv.w, uacc[1][3]);

    uacc[2][0] = ink_dp4a_u8(pp.z, vv.x, uacc[2][0]);
    uacc[2][1] = ink_dp4a_u8(pp.z, vv.y, uacc[2][1]);
    uacc[2][2] = ink_dp4a_u8(pp.z, vv.z, uacc[2][2]);
    uacc[2][3] = ink_dp4a_u8(pp.z, vv.w, uacc[2][3]);

    uacc[3][0] = ink_dp4a_u8(pp.w, vv.x, uacc[3][0]);
    uacc[3][1] = ink_dp4a_u8(pp.w, vv.y, uacc[3][1]);
    uacc[3][2] = ink_dp4a_u8(pp.w, vv.z, uacc[3][2]);
    uacc[3][3] = ink_dp4a_u8(pp.w, vv.w, uacc[3][3]);
}

// Pack 2 rows x 2 groups of UINT8 weights across 4 consecutive lanes using
// only 3 SHFL.DOWN + 8 __byte_perm (PRMT) instructions and 2 STS.64 stores.
__device__ __forceinline__ void pack_pair_2x2(
        unsigned int pu0_r0, unsigned int pu1_r0,
        unsigned int pu0_r1, unsigned int pu1_r1,
        int lane, uint4* dst_g0, uint4* dst_g1, int pair_idx) {
    const unsigned int u0 = pu0_r0 | (pu1_r0 << 8) | (pu0_r1 << 16) | (pu1_r1 << 24);
    const unsigned int u1 = __shfl_down_sync(0xffffffffu, u0, 1);
    const unsigned int u2 = __shfl_down_sync(0xffffffffu, u0, 2);
    const unsigned int u3 = __shfl_down_sync(0xffffffffu, u0, 3);
    if ((lane & 3) == 0) {
        const unsigned int t0 = __byte_perm(u0, u1, 0x5140u);
        const unsigned int t1 = __byte_perm(u2, u3, 0x5140u);
        const unsigned int t2 = __byte_perm(u0, u1, 0x7362u);
        const unsigned int t3 = __byte_perm(u2, u3, 0x7362u);
        const unsigned int w_r0_g0 = __byte_perm(t0, t1, 0x5410u);
        const unsigned int w_r0_g1 = __byte_perm(t0, t1, 0x7632u);
        const unsigned int w_r1_g0 = __byte_perm(t2, t3, 0x5410u);
        const unsigned int w_r1_g1 = __byte_perm(t2, t3, 0x7632u);
        ((uint2*)dst_g0)[pair_idx] = make_uint2(w_r0_g0, w_r1_g0);
        ((uint2*)dst_g1)[pair_idx] = make_uint2(w_r0_g1, w_r1_g1);
    }
}

// Optional PatternKV-V4 shared storage (4,736 B when enabled, 4 B when off).
template <bool HAS_PKV>
struct PkvSmem {
    float pat_w[12][4][INK_PKV_MAX_PAT];
    float p_tmp[12][32];
    unsigned int pid_mask[2][INK_PKV_MAX_PAT];

    __device__ __forceinline__ void init(int w, int lane) {
        if (lane < INK_PKV_MAX_PAT) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                pat_w[w][r][lane] = 0.f;
            }
        }
    }

    __device__ __forceinline__ void build_mask(int half, int lane, unsigned int my_pid) {
#pragma unroll
        for (int p = 0; p < INK_PKV_MAX_PAT; ++p) {
            const unsigned int m = __ballot_sync(0xffffffffu, my_pid == (unsigned int)p);
            if (lane == 0) pid_mask[half][p] = m;
        }
    }

    __device__ __forceinline__ void accum_row(
            int w, int r, int lane, float p_a, float p_b, float alpha, bool new_max) {
        p_tmp[w][lane] = p_a;
        __syncwarp();
        float acc_p = 0.f;
        if (lane < INK_PKV_MAX_PAT) {
            acc_p = pat_w[w][r][lane];
            if (new_max) acc_p *= alpha;
            unsigned int m0 = pid_mask[0][lane];
            while (m0) {
                const int k = __ffs(m0) - 1;
                acc_p += p_tmp[w][k];
                m0 &= m0 - 1u;
            }
        }
        __syncwarp();
        p_tmp[w][lane] = p_b;
        __syncwarp();
        if (lane < INK_PKV_MAX_PAT) {
            unsigned int m1 = pid_mask[1][lane];
            while (m1) {
                const int k = __ffs(m1) - 1;
                acc_p += p_tmp[w][k];
                m1 &= m1 - 1u;
            }
            pat_w[w][r][lane] = acc_p;
        }
        __syncwarp();
    }

    __device__ __forceinline__ void apply_row(
            int w, int r, int d0, const float* pkv_pat_h, float acc_r[4]) const {
        for (int p = 0; p < INK_PKV_MAX_PAT; ++p) {
            const float pw = pat_w[w][r][p];
            if (pw != 0.f) {
                const float* pp = pkv_pat_h + (size_t)p * kHd + d0;
                acc_r[0] = fmaf(pw, __ldg(pp + 0), acc_r[0]);
                acc_r[1] = fmaf(pw, __ldg(pp + 1), acc_r[1]);
                acc_r[2] = fmaf(pw, __ldg(pp + 2), acc_r[2]);
                acc_r[3] = fmaf(pw, __ldg(pp + 3), acc_r[3]);
            }
        }
    }
};

template <>
struct PkvSmem<false> {
    unsigned int unused;

    __device__ __forceinline__ void init(int, int) {}
    __device__ __forceinline__ void build_mask(int, int, unsigned int) {}
    __device__ __forceinline__ void accum_row(int, int, int, float, float, float, bool) {}
    __device__ __forceinline__ void apply_row(int, int, int, const float*, float[4]) const {}
};

template <bool HAS_PKV>
__global__ void __launch_bounds__(384, 2) ink_k8v4_flash_kernel(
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
    const int q0 = (gridDim.y - 1 - blockIdx.y) * kBq;
    const int hk = blockIdx.x;
    const int w = threadIdx.x >> 5;     // 0..11 (3 GQA heads x 4 warps/head)
    const int lane = threadIdx.x & 31;  // 0..31

    // Shared memory layout (43,776 B non-PKV / 48,512 B PKV <= 48 KiB/CTA,
    // fitting 2 CTAs/SM inside GTX 1060's 96 KiB SM shared memory):
    __shared__ int4 s_Q[12][4][8];
    __shared__ float s_Qsc[12][4][2];
    __shared__ int4 s_K[8][65];
    __shared__ uint4 s_V[16][32];
    __shared__ uint4 s_P[12][16][2];
    __shared__ float s_ksc[2][64];
    __shared__ float s_vsc[2][64];
    __shared__ float s_vmn[2][64];         // pre-folded vmn_eff = vmn + 7.5f * vsc
    __shared__ float s_M[12][4];
    __shared__ float s_bfar[12][4];
    __shared__ float s_psc[12][4];
    __shared__ float s_invp[12][4];
    __shared__ float s_vmn_acc[12][4][2][32];  // 0-conflict per-lane vmn partial sums
    __shared__ PkvSmem<HAS_PKV> s_pkv;

    // Phase 0: Load, optionally H128-rotate (in warp registers), and quantize
    // each warp's 4 Q rows to per-64-dim symmetric INT8 with log2(e) folded in.
    {
        const int h = hk * 3 + (w >> 2);
        const int qr_base = (w & 3) * 4;
        const int g = lane >> 4;
        const int d0 = lane * 4;
        const bool q_aligned16 = ((((uintptr_t)Q) & 15u) == 0u);
        const float q_scale_log2 = scale * kLog2E;
        for (int r = 0; r < 4; ++r) {
            const int gq = q0 + qr_base + r;
            if (gq < C) {
                float qv[4];
                const float* qptr = Q + ((size_t)gq * nh + h) * kHd + d0;
                if (q_aligned16) {
                    const float4 q4 = __ldg((const float4*)qptr);
                    qv[0] = q4.x; qv[1] = q4.y; qv[2] = q4.z; qv[3] = q4.w;
                } else {
                    qv[0] = qptr[0]; qv[1] = qptr[1]; qv[2] = qptr[2]; qv[3] = qptr[3];
                }
                if (hk_rot != 0) {
                    ink_had128_lane4(qv, lane);
                }
                float mx = fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])),
                                 fmaxf(fabsf(qv[2]), fabsf(qv[3])));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
                const bool nz = (mx > 1e-30f);
                const float inv = nz ? (127.f * ink_fast_rcp(mx)) : 0.f;
                const int q0i = max(-127, min(127, __float2int_rn(qv[0] * inv)));
                const int q1i = max(-127, min(127, __float2int_rn(qv[1] * inv)));
                const int q2i = max(-127, min(127, __float2int_rn(qv[2] * inv)));
                const int q3i = max(-127, min(127, __float2int_rn(qv[3] * inv)));
                const unsigned int qpack = ((unsigned int)q0i & 0xffu)
                                         | (((unsigned int)q1i & 0xffu) << 8)
                                         | (((unsigned int)q2i & 0xffu) << 16)
                                         | (((unsigned int)q3i & 0xffu) << 24);
                ((int*)s_Q[w][r])[lane] = (int)qpack;
                if ((lane & 15) == 0) {
                    s_Qsc[w][r][g] = nz ? ((mx * (1.f / 127.f)) * q_scale_log2) : 0.f;
                }
            } else {
                ((int*)s_Q[w][r])[lane] = 0;
                if ((lane & 15) == 0) {
                    s_Qsc[w][r][g] = 0.f;
                }
            }
        }
        if (lane < 4) {
            s_M[w][lane] = 0.f;
            const int gq = q0 + qr_base + lane;
            s_bfar[w][lane] = (gq < C)
                ? (__ldg(&bias[((size_t)gq * nh + h) * kBiasStride + kRelExtent]) * kLog2E)
                : 0.f;
        }
    }
    s_pkv.init(w, lane);

    // Persistent registers across the k0 loop kept strictly minimal:
    // acc[4][4] (16 regs) + l_lane[4] (4 regs) = 20 accumulator regs!
    float acc[4][4];
    float l_lane[4];
    const float sink_init = (lane == 0) ? 1.f : 0.f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        l_lane[r] = sink_init;
        s_vmn_acc[w][r][0][lane] = 0.f;
        s_vmn_acc[w][r][1][lane] = 0.f;
#pragma unroll
        for (int f = 0; f < 4; ++f) acc[r][f] = 0.f;
    }

    const int max_qpos = pos0 + min(q0 + kBq - 1, C - 1);
    const int min_kpos = (swa_win > 0) ? max(0, pos0 + q0 - swa_win + 1) : 0;
    const int k_start = (min_kpos / kBk) * kBk;
    const int k_end = max_qpos + 1;

    for (int k0 = k_start; k0 < k_end; k0 += kBk) {
        const int kcnt = min(kBk, k_end - k0);
        const int k4_end = (kcnt + 3) >> 2;

        // ---- Phase 1: Balanced cooperative load of K8, V4, meta, pkv_idx ----
        {
            const int slot0 = (swa_win > 0) ? (k0 % kv_cap) : k0;
            const size_t hk_base = (size_t)hk * (size_t)kv_cap;
            const int d0 = lane * 4;
            const int vw_id = (w >= 4) ? (w - 4) : (w + 8);

            // All 12 warps load 64 K8 rows into transposed s_K[d16][kr] (5-6 rows/warp).
            for (int kr = w; kr < kBk; kr += 12) {
                int kv_word = 0;
                if (kr < kcnt) {
                    const int kslot = ring_slot(slot0, kr, kv_cap, swa_win);
                    kv_word = __ldg((const int*)(K + (hk_base + (size_t)kslot) * kHd + d0));
                }
                ((int*)&s_K[lane >> 2][kr])[lane & 3] = kv_word;
            }

            // Balanced V4 load + 4x4 nibble transpose into uint4 s_V[k4][lane].
            for (int k4 = vw_id; k4 < k4_end; k4 += 12) {
                const int bkr = k4 * 4;
                unsigned short vb[4] = {0u, 0u, 0u, 0u};
#pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const int kr = bkr + z;
                    if (kr < kcnt) {
                        const int kslot = ring_slot(slot0, kr, kv_cap, swa_win);
                        vb[z] = __ldg((const unsigned short*)(V + (hk_base + (size_t)kslot) * 64 + lane * 2));
                    }
                }
                unsigned int t0 = (unsigned int)vb[0];
                unsigned int t1 = (unsigned int)vb[1];
                unsigned int t2 = (unsigned int)vb[2];
                unsigned int t3 = (unsigned int)vb[3];
                const unsigned int vx = (t0 & 0xfu) | ((t1 & 0xfu) << 8)
                                      | ((t2 & 0xfu) << 16) | ((t3 & 0xfu) << 24);
                t0 >>= 4; t1 >>= 4; t2 >>= 4; t3 >>= 4;
                const unsigned int vy = (t0 & 0xfu) | ((t1 & 0xfu) << 8)
                                      | ((t2 & 0xfu) << 16) | ((t3 & 0xfu) << 24);
                t0 >>= 4; t1 >>= 4; t2 >>= 4; t3 >>= 4;
                const unsigned int vz = (t0 & 0xfu) | ((t1 & 0xfu) << 8)
                                      | ((t2 & 0xfu) << 16) | ((t3 & 0xfu) << 24);
                t0 >>= 4; t1 >>= 4; t2 >>= 4; t3 >>= 4;
                const unsigned int vw = t0 | (t1 << 8) | (t2 << 16) | (t3 << 24);
                s_V[k4][lane] = make_uint4(vx, vy, vz, vw);
            }

            // Warps 8 & 9 load both 32-key halves of meta (pre-folding vmn_eff = vmn + 7.5*vsc)
            // and build 64-bit PatternKV masks in parallel.
            if (w == 8 || w == 9) {
                const int half = w - 8;
                const int kr = half * 32 + lane;
                unsigned int my_pid = 255u;
                if (kr < kcnt) {
                    const int kslot = ring_slot(slot0, kr, kv_cap, swa_win);
                    const __half* m = meta + (hk_base + (size_t)kslot) * 6;
                    const float vsc0 = fmaxf(0.f, __half2float(__ldg(m + 2)));
                    const float vmn0 = __half2float(__ldg(m + 3));
                    const float vsc1 = fmaxf(0.f, __half2float(__ldg(m + 4)));
                    const float vmn1 = __half2float(__ldg(m + 5));
                    s_ksc[0][kr] = __half2float(__ldg(m + 0));
                    s_ksc[1][kr] = __half2float(__ldg(m + 1));
                    s_vsc[0][kr] = vsc0;
                    s_vmn[0][kr] = fmaf(7.5f, vsc0, vmn0);
                    s_vsc[1][kr] = vsc1;
                    s_vmn[1][kr] = fmaf(7.5f, vsc1, vmn1);
                    if (HAS_PKV) {
                        my_pid = (unsigned int)__ldg(pkv_idx + hk_base + (size_t)kslot);
                    }
                } else {
                    s_ksc[0][kr] = 0.f;
                    s_ksc[1][kr] = 0.f;
                    s_vsc[0][kr] = 0.f;
                    s_vmn[0][kr] = 0.f;
                    s_vsc[1][kr] = 0.f;
                    s_vmn[1][kr] = 0.f;
                }
                s_pkv.build_mask(half, lane, my_pid);
            }
        }

        __syncthreads();  // Barrier 1: K, V, meta, and Q are ready.

        // ---- Phase 2: Entirely warp-independent QK -> Softmax -> PV ----
        const int qr_base = (w & 3) * 4;
        const bool tile_live = (q0 + qr_base < C)
                            && (k0 <= pos0 + min(q0 + qr_base + 3, C - 1))
                            && (swa_win <= 0 || (k0 + kcnt - 1) > pos0 + q0 + qr_base - swa_win);

        if (tile_live) {
            // Scoped 2a + 2b + 2c so fdot_a/b never overlap with 2d's uacc[4][4].
            {
                // 2a. Q * K^T via dp4a.s32.s32: 2 keys/lane (lane, lane+32), 8 dp4a/qv.
                float fdot_a[4];
                float fdot_b[4];
                {
                    int idot_a[4] = {0, 0, 0, 0};
                    int idot_b[4] = {0, 0, 0, 0};
#pragma unroll 2
                    for (int d16 = 0; d16 < 4; ++d16) {
                        const int4 kv_a = s_K[d16][lane];
                        const int4 kv_b = s_K[d16][lane + 32];
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int4 qv = s_Q[w][r][d16];
                            idot_a[r] = ink_dp4a_s8(qv.x, kv_a.x, idot_a[r]);
                            idot_a[r] = ink_dp4a_s8(qv.y, kv_a.y, idot_a[r]);
                            idot_a[r] = ink_dp4a_s8(qv.z, kv_a.z, idot_a[r]);
                            idot_a[r] = ink_dp4a_s8(qv.w, kv_a.w, idot_a[r]);
                            idot_b[r] = ink_dp4a_s8(qv.x, kv_b.x, idot_b[r]);
                            idot_b[r] = ink_dp4a_s8(qv.y, kv_b.y, idot_b[r]);
                            idot_b[r] = ink_dp4a_s8(qv.z, kv_b.z, idot_b[r]);
                            idot_b[r] = ink_dp4a_s8(qv.w, kv_b.w, idot_b[r]);
                        }
                    }
                    const float ksc0_a = s_ksc[0][lane];
                    const float ksc0_b = s_ksc[0][lane + 32];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float qsc0 = s_Qsc[w][r][0];
                        fdot_a[r] = (float)idot_a[r] * (qsc0 * ksc0_a);
                        fdot_b[r] = (float)idot_b[r] * (qsc0 * ksc0_b);
                    }
                }
                {
                    int idot_a[4] = {0, 0, 0, 0};
                    int idot_b[4] = {0, 0, 0, 0};
#pragma unroll 2
                    for (int d16 = 4; d16 < 8; ++d16) {
                        const int4 kv_a = s_K[d16][lane];
                        const int4 kv_b = s_K[d16][lane + 32];
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int4 qv = s_Q[w][r][d16];
                            idot_a[r] = ink_dp4a_s8(qv.x, kv_a.x, idot_a[r]);
                            idot_a[r] = ink_dp4a_s8(qv.y, kv_a.y, idot_a[r]);
                            idot_a[r] = ink_dp4a_s8(qv.z, kv_a.z, idot_a[r]);
                            idot_a[r] = ink_dp4a_s8(qv.w, kv_a.w, idot_a[r]);
                            idot_b[r] = ink_dp4a_s8(qv.x, kv_b.x, idot_b[r]);
                            idot_b[r] = ink_dp4a_s8(qv.y, kv_b.y, idot_b[r]);
                            idot_b[r] = ink_dp4a_s8(qv.z, kv_b.z, idot_b[r]);
                            idot_b[r] = ink_dp4a_s8(qv.w, kv_b.w, idot_b[r]);
                        }
                    }
                    const float ksc1_a = s_ksc[1][lane];
                    const float ksc1_b = s_ksc[1][lane + 32];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float qsc1 = s_Qsc[w][r][1];
                        fdot_a[r] = fmaf((float)idot_a[r], qsc1 * ksc1_a, fdot_a[r]);
                        fdot_b[r] = fmaf((float)idot_b[r], qsc1 * ksc1_b, fdot_b[r]);
                    }
                }

                // 2b. Relative bias (cached log2 far-bias fast path) + MUFU.EX2
                // online softmax with deferred L/vmn reductions (10 SHFL/row!).
                {
                    const int h = hk * 3 + (w >> 2);
                    const float vsc_mx_a = fmaxf(s_vsc[0][lane], s_vsc[1][lane]);
                    const float vsc_mx_b = fmaxf(s_vsc[0][lane + 32], s_vsc[1][lane + 32]);
                    const int gk_a = k0 + lane;
                    const int gk_b = gk_a + 32;

#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int gq = q0 + qr_base + r;
                        const int qp = pos0 + gq;
                        const bool row_active = (gq < C);
                        const bool row_all_live = row_active && (kcnt == kBk)
                                               && (k0 + kBk - 1 <= qp)
                                               && (swa_win <= 0 || qp - k0 < swa_win);
                        const bool row_far = (qp - (k0 + kcnt - 1) >= kRelExtent);
                        const float b_far = s_bfar[w][r];

                        bool live_a, live_b;
                        float sc_a, sc_b;
                        if (row_all_live) {
                            live_a = true;
                            live_b = true;
                            if (row_far) {
                                sc_a = fdot_a[r] + b_far;
                                sc_b = fdot_b[r] + b_far;
                            } else {
                                const float* brow = bias + ((size_t)gq * nh + h) * kBiasStride;
                                int da = qp - gk_a;
                                if (da > kRelExtent) da = kRelExtent;
                                int db = qp - gk_b;
                                if (db > kRelExtent) db = kRelExtent;
                                sc_a = fmaf(__ldg(brow + da), kLog2E, fdot_a[r]);
                                sc_b = fmaf(__ldg(brow + db), kLog2E, fdot_b[r]);
                            }
                        } else {
                            live_a = row_active && (lane < kcnt) && (gk_a <= qp)
                                  && (swa_win <= 0 || qp - gk_a < swa_win);
                            live_b = row_active && (lane + 32 < kcnt) && (gk_b <= qp)
                                  && (swa_win <= 0 || qp - gk_b < swa_win);
                            if (row_far) {
                                sc_a = live_a ? (fdot_a[r] + b_far) : kMasked;
                                sc_b = live_b ? (fdot_b[r] + b_far) : kMasked;
                            } else {
                                const float* brow = row_active
                                    ? (bias + ((size_t)gq * nh + h) * kBiasStride) : nullptr;
                                if (live_a) {
                                    int da = qp - gk_a;
                                    if (da > kRelExtent) da = kRelExtent;
                                    sc_a = fmaf(__ldg(brow + da), kLog2E, fdot_a[r]);
                                } else {
                                    sc_a = kMasked;
                                }
                                if (live_b) {
                                    int db = qp - gk_b;
                                    if (db > kRelExtent) db = kRelExtent;
                                    sc_b = fmaf(__ldg(brow + db), kLog2E, fdot_b[r]);
                                } else {
                                    sc_b = kMasked;
                                }
                            }
                        }

                        float mx = fmaxf(sc_a, sc_b);
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) {
                            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                        }

                        if (mx > -1e29f) {
                            const float m_old = s_M[w][r];
                            float mn = m_old;
                            float alpha = 1.f;
                            const bool new_max = (mx > m_old);
                            if (new_max) {
                                mn = mx;
                                alpha = ink_fast_exp2(m_old - mx);
#pragma unroll
                                for (int f = 0; f < 4; ++f) acc[r][f] *= alpha;
                                l_lane[r] *= alpha;
                                s_vmn_acc[w][r][0][lane] *= alpha;
                                s_vmn_acc[w][r][1][lane] *= alpha;
                                if (lane == 0) {
                                    s_M[w][r] = mn;
                                }
                            }
                            const float p_a = live_a ? ink_fast_exp2(sc_a - mn) : 0.f;
                            const float p_b = live_b ? ink_fast_exp2(sc_b - mn) : 0.f;
                            fdot_a[r] = p_a;
                            fdot_b[r] = p_b;
                            l_lane[r] += p_a + p_b;

                            float pm = fmaxf(p_a * vsc_mx_a, p_b * vsc_mx_b);
#pragma unroll
                            for (int o = 16; o > 0; o >>= 1) {
                                pm = fmaxf(pm, __shfl_down_sync(0xffffffffu, pm, o));
                            }
                            if (lane == 0) {
                                s_psc[w][r] = pm;
                            }
                            s_pkv.accum_row(w, r, lane, p_a, p_b, alpha, new_max);
                        } else {
                            fdot_a[r] = 0.f;
                            fdot_b[r] = 0.f;
                            if (lane == 0) {
                                s_psc[w][r] = 0.f;
                            }
                        }
                    }
                }

                // Single MUFU.RCP for all 4 rows (0 SHFL, 0 div slowpath!).
                __syncwarp();
                if (lane < 4) {
                    const float pm = s_psc[w][lane];
                    const bool pnz = (pm > 1e-30f);
                    s_invp[w][lane] = pnz ? (255.f * ink_fast_rcp(pm)) : 0.f;
                    s_psc[w][lane]  = pnz ? (pm * (1.f / 255.f)) : 0.f;
                }
                __syncwarp();

                // 2c. Quantize P_eff to UINT8, 2x2 PRMT-pack into s_P (12 SHFL total),
                // and do 1 RMW per row into s_vmn_acc using pre-folded vmn_eff!
                {
                    const int k4 = lane >> 2;
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int r0 = p * 2;
                        const int r1 = r0 + 1;
                        const float inv0 = s_invp[w][r0];
                        const float inv1 = s_invp[w][r1];
                        const float psc75_0 = -7.5f * s_psc[w][r0];
                        const float psc75_1 = -7.5f * s_psc[w][r1];

                        float dv0_r0, dv1_r0, dv0_r1, dv1_r1;
                        // Half A (keys 0..31 -> s_P[w][0..7])
                        {
                            const float vsc0 = s_vsc[0][lane];
                            const float vsc1 = s_vsc[1][lane];
                            const float vmn0 = s_vmn[0][lane];
                            const float vmn1 = s_vmn[1][lane];

                            const float pa0 = fdot_a[r0];
                            const unsigned int q00 = min(255u, __float2uint_rn((pa0 * vsc0) * inv0));
                            const unsigned int q01 = min(255u, __float2uint_rn((pa0 * vsc1) * inv0));
                            dv0_r0 = fmaf(pa0, vmn0, psc75_0 * (float)q00);
                            dv1_r0 = fmaf(pa0, vmn1, psc75_0 * (float)q01);

                            const float pa1 = fdot_a[r1];
                            const unsigned int q10 = min(255u, __float2uint_rn((pa1 * vsc0) * inv1));
                            const unsigned int q11 = min(255u, __float2uint_rn((pa1 * vsc1) * inv1));
                            dv0_r1 = fmaf(pa1, vmn0, psc75_1 * (float)q10);
                            dv1_r1 = fmaf(pa1, vmn1, psc75_1 * (float)q11);

                            pack_pair_2x2(q00, q01, q10, q11, lane,
                                          &s_P[w][k4][0], &s_P[w][k4][1], p);
                        }
                        // Half B (keys 32..63 -> s_P[w][8..15])
                        {
                            const float vsc0 = s_vsc[0][lane + 32];
                            const float vsc1 = s_vsc[1][lane + 32];
                            const float vmn0 = s_vmn[0][lane + 32];
                            const float vmn1 = s_vmn[1][lane + 32];

                            const float pb0 = fdot_b[r0];
                            const unsigned int q00 = min(255u, __float2uint_rn((pb0 * vsc0) * inv0));
                            const unsigned int q01 = min(255u, __float2uint_rn((pb0 * vsc1) * inv0));
                            dv0_r0 += fmaf(pb0, vmn0, psc75_0 * (float)q00);
                            dv1_r0 += fmaf(pb0, vmn1, psc75_0 * (float)q01);

                            const float pb1 = fdot_b[r1];
                            const unsigned int q10 = min(255u, __float2uint_rn((pb1 * vsc0) * inv1));
                            const unsigned int q11 = min(255u, __float2uint_rn((pb1 * vsc1) * inv1));
                            dv0_r1 += fmaf(pb1, vmn0, psc75_1 * (float)q10);
                            dv1_r1 += fmaf(pb1, vmn1, psc75_1 * (float)q11);

                            pack_pair_2x2(q00, q01, q10, q11, lane,
                                          &s_P[w][k4 + 8][0], &s_P[w][k4 + 8][1], p);
                        }

                        s_vmn_acc[w][r0][0][lane] += dv0_r0;
                        s_vmn_acc[w][r0][1][lane] += dv1_r0;
                        s_vmn_acc[w][r1][0][lane] += dv0_r1;
                        s_vmn_acc[w][r1][1][lane] += dv1_r1;
                    }
                }
            }
            __syncwarp();

            // 2d. Single-pass P * V via dp4a.u32.u32 (256 dp4a, 0 SHFL!).
            {
                const int g = lane >> 4;
                unsigned int uacc[4][4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int f = 0; f < 4; ++f) uacc[i][f] = 0u;

                if (kcnt == kBk) {
#pragma unroll 4
                    for (int k4 = 0; k4 < 16; ++k4) {
                        pv_dp4a_4x4(s_P[w][k4][g], s_V[k4][lane], uacc);
                    }
                } else {
                    for (int k4 = 0; k4 < k4_end; ++k4) {
                        pv_dp4a_4x4(s_P[w][k4][g], s_V[k4][lane], uacc);
                    }
                }

#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float psc = s_psc[w][i];
#pragma unroll
                    for (int f = 0; f < 4; ++f) {
                        acc[i][f] = fmaf((float)uacc[i][f], psc, acc[i][f]);
                    }
                }
            }
        }

        __syncthreads();  // Barrier 2: all warps finished reading K, V, meta.
    }

    // ---- Phase 3: Final deferred L/vmn warp reduction, PatternKV, H128, store ----
    {
        const int qr_base = (w & 3) * 4;
        if (q0 + qr_base < C) {
            const int h = hk * 3 + (w >> 2);
            const int g = lane >> 4;
            const int d0 = lane * 4;
            const bool out_aligned16 = ((((uintptr_t)out) & 15u) == 0u);
            const float* pkv_pat_h = HAS_PKV ? (pkv_pat + (size_t)hk * INK_PKV_MAX_PAT * kHd) : nullptr;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int gq = q0 + qr_base + r;
                if (gq < C) {
                    float l_tot = l_lane[r];
                    float vmn0_tot = s_vmn_acc[w][r][0][lane];
                    float vmn1_tot = s_vmn_acc[w][r][1][lane];
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        l_tot += __shfl_xor_sync(0xffffffffu, l_tot, o);
                        vmn0_tot += __shfl_xor_sync(0xffffffffu, vmn0_tot, o);
                        vmn1_tot += __shfl_xor_sync(0xffffffffu, vmn1_tot, o);
                    }
                    const float vmn_add = (g == 0) ? vmn0_tot : vmn1_tot;
                    const float inv_l = ink_rcp_nr(l_tot);
                    float o[4];
                    o[0] = acc[r][0] + vmn_add;
                    o[1] = acc[r][1] + vmn_add;
                    o[2] = acc[r][2] + vmn_add;
                    o[3] = acc[r][3] + vmn_add;
                    s_pkv.apply_row(w, r, d0, pkv_pat_h, o);
                    o[0] *= inv_l;
                    o[1] *= inv_l;
                    o[2] *= inv_l;
                    o[3] *= inv_l;
                    if (hv_rot != 0) {
                        ink_had128_lane4(o, lane);
                    }
                    float* dst = out + ((size_t)gq * nh + h) * kHd + d0;
                    if (out_aligned16) {
                        *(float4*)dst = make_float4(o[0], o[1], o[2], o[3]);
                    } else {
                        dst[0] = o[0];
                        dst[1] = o[1];
                        dst[2] = o[2];
                        dst[3] = o[3];
                    }
                }
            }
        }
    }
}

inline void launch(
        const void* k, const void* v, const __half* meta, const float* q,
        const float* bias, float* out, int C, int pos0, int nh, int n_kv_head,
        int kv_cap, int swa_win, float scale, int hk_rot, int hv_rot,
        const float* pkv_pat, const unsigned char* pkv_idx,
        cudaStream_t stream) {
    const dim3 grid((unsigned)n_kv_head, (unsigned)((C + kBq - 1) / kBq));
    if (pkv_pat != nullptr && pkv_idx != nullptr) {
        ink_k8v4_flash_kernel<true><<<grid, 384, 0, stream>>>(
            (const signed char*)k, (const unsigned char*)v, meta, q, bias, out,
            C, pos0, nh, kv_cap, swa_win, scale, hk_rot, hv_rot, pkv_pat, pkv_idx);
    } else {
        ink_k8v4_flash_kernel<false><<<grid, 384, 0, stream>>>(
            (const signed char*)k, (const unsigned char*)v, meta, q, bias, out,
            C, pos0, nh, kv_cap, swa_win, scale, hk_rot, hv_rot, nullptr, nullptr);
    }
}

}  // namespace ink_k8v4_flash
