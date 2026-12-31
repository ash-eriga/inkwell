// NVCC-compiled Dual-Row (B2) Inkling verifier split-K attention module.
//
// clang++'s NVPTX backend spills online-softmax accumulator arrays in
// `spec_attn_splitw_causal_b` and `_b2` to local memory (46..228 LDL/STL ops,
// 64..560 B stack frame), halving effective DRAM bandwidth on sm_61.
// Compiling the pure-scalar GQA3 dual-row kernels with nvcc eliminates every
// local-memory op (0 LDL, 0 STL, 0 B stack frame, 0 B spills) while keeping
// strict IEEE FP32 (no --use_fast_math, no __expf) and exact per-row
// accumulation order (0 ULP vs B=1).
//
// Entry points: inkwell_spec_attn_b2_init, inkwell_spec_attn_b2_launch.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <pthread.h>

#include "inkling/inkling_common.cuh"

namespace {

constexpr int SPEC_B2_MAX_QG = 3;
constexpr int SPEC_B2_HD = 128;

__device__ __forceinline__ void b2_unpack_u2_f16(uint2 p, float out[4]) {
    const __half2 h01 = *reinterpret_cast<const __half2*>(&p.x);
    const __half2 h23 = *reinterpret_cast<const __half2*>(&p.y);
    out[0] = __low2float(h01);
    out[1] = __high2float(h01);
    out[2] = __low2float(h23);
    out[3] = __high2float(h23);
}

__device__ __forceinline__ void b2_update_row(
        const float vval[4],
        float e0, float e1, float e2,
        float sc0, float sc1, float sc2,
        float& m0, float& m1, float& m2,
        float& l0, float& l1, float& l2,
        float4& acc0, float4& acc1, float4& acc2) {
    if (sc0 > -1e29f) {
        if (sc0 > m0) {
            m0 = sc0; l0 = l0 * e0 + 1.f;
            acc0.x = acc0.x * e0 + vval[0]; acc0.y = acc0.y * e0 + vval[1];
            acc0.z = acc0.z * e0 + vval[2]; acc0.w = acc0.w * e0 + vval[3];
        } else {
            l0 += e0;
            acc0.x += e0 * vval[0]; acc0.y += e0 * vval[1];
            acc0.z += e0 * vval[2]; acc0.w += e0 * vval[3];
        }
    }
    if (sc1 > -1e29f) {
        if (sc1 > m1) {
            m1 = sc1; l1 = l1 * e1 + 1.f;
            acc1.x = acc1.x * e1 + vval[0]; acc1.y = acc1.y * e1 + vval[1];
            acc1.z = acc1.z * e1 + vval[2]; acc1.w = acc1.w * e1 + vval[3];
        } else {
            l1 += e1;
            acc1.x += e1 * vval[0]; acc1.y += e1 * vval[1];
            acc1.z += e1 * vval[2]; acc1.w += e1 * vval[3];
        }
    }
    if (sc2 > -1e29f) {
        if (sc2 > m2) {
            m2 = sc2; l2 = l2 * e2 + 1.f;
            acc2.x = acc2.x * e2 + vval[0]; acc2.y = acc2.y * e2 + vval[1];
            acc2.z = acc2.z * e2 + vval[2]; acc2.w = acc2.w * e2 + vval[3];
        } else {
            l2 += e2;
            acc2.x += e2 * vval[0]; acc2.y += e2 * vval[1];
            acc2.z += e2 * vval[2]; acc2.w += e2 * vval[3];
        }
    }
}

__device__ __forceinline__ void b2_dot3_smem(
        const float kval[4], const float* __restrict__ qs, int d0,
        const float* __restrict__ Bb, float mk, float scale, int j, int qbase, int b_s2,
        float& sc0, float& sc1, float& sc2) {
    const float4 q0 = *reinterpret_cast<const float4*>(qs + 0 * SPEC_B2_HD + d0);
    const float4 q1 = *reinterpret_cast<const float4*>(qs + 1 * SPEC_B2_HD + d0);
    const float4 q2 = *reinterpret_cast<const float4*>(qs + 2 * SPEC_B2_HD + d0);
    float a0 = q0.x * kval[0] + q0.y * kval[1] + q0.z * kval[2] + q0.w * kval[3];
    float a1 = q1.x * kval[0] + q1.y * kval[1] + q1.z * kval[2] + q1.w * kval[3];
    float a2 = q2.x * kval[0] + q2.y * kval[1] + q2.z * kval[2] + q2.w * kval[3];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, o);
        a1 += __shfl_xor_sync(0xffffffffu, a1, o);
        a2 += __shfl_xor_sync(0xffffffffu, a2, o);
    }
    sc0 = a0 * scale + __ldg(&Bb[j + (qbase + 0) * b_s2]) + mk;
    sc1 = a1 * scale + __ldg(&Bb[j + (qbase + 1) * b_s2]) + mk;
    sc2 = a2 * scale + __ldg(&Bb[j + (qbase + 2) * b_s2]) + mk;
}

__device__ __forceinline__ void b2_epilogue_g3(
        float* __restrict__ sacc, float* __restrict__ smm, float* __restrict__ sml,
        float* __restrict__ Pb, int chunk, int nh, int qbase, int w, int lane, int d0,
        float m0, float m1, float m2, float l0, float l1, float l2,
        float4 acc0, float4 acc1, float4 acc2) {
    if (lane == 0) {
        smm[w * 3 + 0] = m0; smm[w * 3 + 1] = m1; smm[w * 3 + 2] = m2;
        sml[w * 3 + 0] = l0; sml[w * 3 + 1] = l1; sml[w * 3 + 2] = l2;
    }
    if (w > 0) {
        const int base = (w - 1) * 3;
        *reinterpret_cast<float4*>(sacc + (base + 0) * SPEC_B2_HD + d0) = acc0;
        *reinterpret_cast<float4*>(sacc + (base + 1) * SPEC_B2_HD + d0) = acc1;
        *reinterpret_cast<float4*>(sacc + (base + 2) * SPEC_B2_HD + d0) = acc2;
    }
    __syncthreads();
    if (w == 0) {
        auto emit = [&](int g, float mg, float lg, float4 ag) {
            const float mx = fmaxf(fmaxf(mg, smm[3 + g]), fmaxf(smm[6 + g], smm[9 + g]));
            float w_lane = 0.f;
            if (lane < 4) w_lane = expf(smm[lane * 3 + g] - mx);
            const float w0 = __shfl_sync(0xffffffffu, w_lane, 0);
            const float w1 = __shfl_sync(0xffffffffu, w_lane, 1);
            const float w2 = __shfl_sync(0xffffffffu, w_lane, 2);
            const float w3 = __shfl_sync(0xffffffffu, w_lane, 3);
            float* pb = Pb + (static_cast<size_t>(chunk) * nh + qbase + g) * (SPEC_B2_HD + 2);
            if (lane == 0) {
                pb[0] = mx;
                pb[1] = lg * w0 + sml[3 + g] * w1 + sml[6 + g] * w2 + sml[9 + g] * w3;
            }
            const float4 s1 = *reinterpret_cast<const float4*>(sacc + (0 * 3 + g) * SPEC_B2_HD + d0);
            const float4 s2 = *reinterpret_cast<const float4*>(sacc + (1 * 3 + g) * SPEC_B2_HD + d0);
            const float4 s3 = *reinterpret_cast<const float4*>(sacc + (2 * 3 + g) * SPEC_B2_HD + d0);
            pb[2 + d0 + 0] = ag.x * w0 + s1.x * w1 + s2.x * w2 + s3.x * w3;
            pb[2 + d0 + 1] = ag.y * w0 + s1.y * w1 + s2.y * w2 + s3.y * w3;
            pb[2 + d0 + 2] = ag.z * w0 + s1.z * w1 + s2.z * w2 + s3.z * w3;
            pb[2 + d0 + 3] = ag.w * w0 + s1.w * w1 + s2.w * w2 + s3.w * w3;
        };
        emit(0, m0, l0, acc0);
        emit(1, m1, l1, acc1);
        emit(2, m2, l2, acc2);
    }
}

__device__ __forceinline__ int b2_ring_row(int row, int cap) {
    if (cap <= 0) return row;
    const int r = row % cap;
    return r < 0 ? r + cap : r;
}

template <bool CHECK_SWA>
__device__ __forceinline__ void b2_kernel_body(
        const void* __restrict__ K,
        const void* __restrict__ V,
        const float* __restrict__ Q, int q_bstride,
        const float* __restrict__ bias, int b_bstride,
        const float* __restrict__ mask,
        float* __restrict__ part, size_t part_bstride,
        int nh, int n_kv_base,
        const int* __restrict__ d_nkv0,
        const int* __restrict__ d_swa_row0, int swa_win,
        int k_s1, int k_s2, int v_s1, int v_s2, int q_s2, int b_s2,
        float scale, int chunk_len, int bsz) {
    static_assert(sizeof(uint2) * 2 * 9 * 32 <= sizeof(float) * 3 * SPEC_B2_MAX_QG * SPEC_B2_HD,
                  "SWA shift-1 KV tile must fit in sacc");
    extern __shared__ float sw[];
    float* sacc = sw;
    float* smm = sacc + 3 * SPEC_B2_MAX_QG * SPEC_B2_HD;
    float* sml = smm + 4 * SPEC_B2_MAX_QG;
    float* qs0 = sml + 4 * SPEC_B2_MAX_QG;
    float* qs1 = qs0 + SPEC_B2_MAX_QG * SPEC_B2_HD;

    const int r0 = static_cast<int>(blockIdx.z) * 2;
    const int r1 = r0 + 1;
    const bool has_r1 = (r1 < bsz);
    const int base_nkv = d_nkv0 ? d_nkv0[0] : n_kv_base;
    const int n_kv_raw0 = base_nkv + r0;
    const int n_kv_raw1 = base_nkv + r1;
    int n_kv0 = n_kv_raw0;
    int n_kv1 = has_r1 ? n_kv_raw1 : 0;
    int row0_0 = 0;
    int row0_1 = 0;
    if (CHECK_SWA && swa_win > 0) {
        n_kv0 = min(n_kv_raw0, swa_win);
        const int swa_row0 = d_swa_row0 ? (d_swa_row0[0] + r0) : (n_kv_raw0 - 1);
        row0_0 = swa_row0 + 1 - n_kv0;
        if (has_r1) {
            n_kv1 = min(n_kv_raw1, swa_win);
            const int swa_row1 = d_swa_row0 ? (d_swa_row0[0] + r1) : (n_kv_raw1 - 1);
            row0_1 = swa_row1 + 1 - n_kv1;
        }
    }
    const int shift = (CHECK_SWA && has_r1) ? (row0_1 - row0_0) : 0;
    const int ring_cap = (CHECK_SWA && swa_win > 0 && k_s1 > 0) ? k_s2 / k_s1 : 0;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int nw = blockDim.x >> 5;
    const int chunk = static_cast<int>(blockIdx.x);
    const int hk = static_cast<int>(blockIdx.y);
    const int qbase = hk * 3;
    const int j0 = chunk * chunk_len;
    const int n_kv_max = has_r1 ? max(n_kv0, n_kv1) : n_kv0;
    if (j0 >= n_kv_max) return;
    const int j1_0 = (j0 < n_kv0) ? min(n_kv0, j0 + chunk_len) : j0;
    const int j1_1 = (has_r1 && j0 < n_kv1) ? min(n_kv1, j0 + chunk_len) : j0;
    const int j_end = max(j1_0, j1_1);
    const int d0 = lane * 4;

    const float* Qb0 = Q + static_cast<size_t>(r0) * q_bstride;
    const float* Qb1 = Q + static_cast<size_t>(r1) * q_bstride;
    const float* Bb0 = bias + static_cast<size_t>(r0) * b_bstride;
    const float* Bb1 = bias + static_cast<size_t>(r1) * b_bstride;
    float* Pb0 = part + static_cast<size_t>(r0) * part_bstride;
    float* Pb1 = part + static_cast<size_t>(r1) * part_bstride;
    const char* Kh = static_cast<const char*>(K) + static_cast<size_t>(hk) * k_s2;
    const char* Vh = static_cast<const char*>(V) + static_cast<size_t>(hk) * v_s2;

    if (w == 0) {
        *reinterpret_cast<float4*>(qs0 + 0 * SPEC_B2_HD + d0) = *reinterpret_cast<const float4*>(Qb0 + static_cast<size_t>(qbase + 0) * q_s2 + d0);
        *reinterpret_cast<float4*>(qs0 + 1 * SPEC_B2_HD + d0) = *reinterpret_cast<const float4*>(Qb0 + static_cast<size_t>(qbase + 1) * q_s2 + d0);
        *reinterpret_cast<float4*>(qs0 + 2 * SPEC_B2_HD + d0) = *reinterpret_cast<const float4*>(Qb0 + static_cast<size_t>(qbase + 2) * q_s2 + d0);
    } else if (w == 1 && has_r1) {
        *reinterpret_cast<float4*>(qs1 + 0 * SPEC_B2_HD + d0) = *reinterpret_cast<const float4*>(Qb1 + static_cast<size_t>(qbase + 0) * q_s2 + d0);
        *reinterpret_cast<float4*>(qs1 + 1 * SPEC_B2_HD + d0) = *reinterpret_cast<const float4*>(Qb1 + static_cast<size_t>(qbase + 1) * q_s2 + d0);
        *reinterpret_cast<float4*>(qs1 + 2 * SPEC_B2_HD + d0) = *reinterpret_cast<const float4*>(Qb1 + static_cast<size_t>(qbase + 2) * q_s2 + d0);
    }
    __syncthreads();

    float4 a0_0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 a0_1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 a0_2 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 a1_0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 a1_1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 a1_2 = make_float4(0.f, 0.f, 0.f, 0.f);
    float m0_0 = -1e30f, m0_1 = -1e30f, m0_2 = -1e30f;
    float l0_0 = 0.f,    l0_1 = 0.f,    l0_2 = 0.f;
    float m1_0 = -1e30f, m1_1 = -1e30f, m1_2 = -1e30f;
    float l1_0 = 0.f,    l1_1 = 0.f,    l1_2 = 0.f;

    auto pair_step = [&](const float kv0[4], const float vv0[4],
                         const float kv1[4], const float vv1[4],
                         bool do0, bool do1, int j) {
        const float mk = __ldg(&mask[j]);
        float s00 = -1e30f, s01 = -1e30f, s02 = -1e30f;
        float s10 = -1e30f, s11 = -1e30f, s12 = -1e30f;
        if (do0) b2_dot3_smem(kv0, qs0, d0, Bb0, mk, scale, j, qbase, b_s2, s00, s01, s02);
        if (do1) b2_dot3_smem(kv1, qs1, d0, Bb1, mk, scale, j, qbase, b_s2, s10, s11, s12);
        float ev = 0.f;
        if (lane < 6) {
            const float sc_l = (lane == 0) ? s00 : (lane == 1) ? s01 : (lane == 2) ? s02
                             : (lane == 3) ? s10 : (lane == 4) ? s11 : s12;
            const float m_l  = (lane == 0) ? m0_0 : (lane == 1) ? m0_1 : (lane == 2) ? m0_2
                             : (lane == 3) ? m1_0 : (lane == 4) ? m1_1 : m1_2;
            if (sc_l > -1e29f) ev = expf(sc_l > m_l ? (m_l - sc_l) : (sc_l - m_l));
        }
        if (do0) {
            b2_update_row(
                vv0,
                __shfl_sync(0xffffffffu, ev, 0),
                __shfl_sync(0xffffffffu, ev, 1),
                __shfl_sync(0xffffffffu, ev, 2),
                s00, s01, s02, m0_0, m0_1, m0_2, l0_0, l0_1, l0_2, a0_0, a0_1, a0_2);
        }
        if (do1) {
            b2_update_row(
                vv1,
                __shfl_sync(0xffffffffu, ev, 3),
                __shfl_sync(0xffffffffu, ev, 4),
                __shfl_sync(0xffffffffu, ev, 5),
                s10, s11, s12, m1_0, m1_1, m1_2, l1_0, l1_1, l1_2, a1_0, a1_1, a1_2);
        }
    };

    if (!CHECK_SWA || shift == 0) {
        const int j_both = has_r1 ? min(j1_0, j1_1) : j0;
        float kval[4] = {}, vval[4] = {}, knxt[4] = {}, vnxt[4] = {};
        if (j0 + w < j_end) {
            const int row = b2_ring_row(row0_0 + j0 + w, ring_cap);
            ink::load4<ink::kF16>(Kh + static_cast<size_t>(row) * k_s1, lane, kval);
            ink::load4<ink::kF16>(Vh + static_cast<size_t>(row) * v_s1, lane, vval);
        }
        int j = j0 + w;
        (void)j_both;
        // Fast branchless steady-state loop on !CHECK_SWA: both rows live ->
        // interleave LDS.128, FFMA, SHFL, and bias __ldg loads for maximum ILP.
        // Kept off CHECK_SWA so b2_swa stays at 0 B stack / 0 B spill.
        if (!CHECK_SWA) for (; j < j_both; j += nw) {
            const int jn = j + nw;
            if (jn < j_end) {
                ink::load4<ink::kF16>(Kh + static_cast<size_t>(jn) * k_s1, lane, knxt);
                ink::load4<ink::kF16>(Vh + static_cast<size_t>(jn) * v_s1, lane, vnxt);
            }
            const float mk = __ldg(&mask[j]);
            const float4 q00 = *reinterpret_cast<const float4*>(qs0 + 0 * SPEC_B2_HD + d0);
            const float4 q01 = *reinterpret_cast<const float4*>(qs0 + 1 * SPEC_B2_HD + d0);
            const float4 q02 = *reinterpret_cast<const float4*>(qs0 + 2 * SPEC_B2_HD + d0);
            const float4 q10 = *reinterpret_cast<const float4*>(qs1 + 0 * SPEC_B2_HD + d0);
            const float4 q11 = *reinterpret_cast<const float4*>(qs1 + 1 * SPEC_B2_HD + d0);
            const float4 q12 = *reinterpret_cast<const float4*>(qs1 + 2 * SPEC_B2_HD + d0);
            float d00 = q00.x * kval[0] + q00.y * kval[1] + q00.z * kval[2] + q00.w * kval[3];
            float d01 = q01.x * kval[0] + q01.y * kval[1] + q01.z * kval[2] + q01.w * kval[3];
            float d02 = q02.x * kval[0] + q02.y * kval[1] + q02.z * kval[2] + q02.w * kval[3];
            float d10 = q10.x * kval[0] + q10.y * kval[1] + q10.z * kval[2] + q10.w * kval[3];
            float d11 = q11.x * kval[0] + q11.y * kval[1] + q11.z * kval[2] + q11.w * kval[3];
            float d12 = q12.x * kval[0] + q12.y * kval[1] + q12.z * kval[2] + q12.w * kval[3];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                d00 += __shfl_xor_sync(0xffffffffu, d00, o);
                d01 += __shfl_xor_sync(0xffffffffu, d01, o);
                d02 += __shfl_xor_sync(0xffffffffu, d02, o);
                d10 += __shfl_xor_sync(0xffffffffu, d10, o);
                d11 += __shfl_xor_sync(0xffffffffu, d11, o);
                d12 += __shfl_xor_sync(0xffffffffu, d12, o);
            }
            const float b00 = __ldg(&Bb0[j + (qbase + 0) * b_s2]);
            const float b01 = __ldg(&Bb0[j + (qbase + 1) * b_s2]);
            const float b02 = __ldg(&Bb0[j + (qbase + 2) * b_s2]);
            const float b10 = __ldg(&Bb1[j + (qbase + 0) * b_s2]);
            const float b11 = __ldg(&Bb1[j + (qbase + 1) * b_s2]);
            const float b12 = __ldg(&Bb1[j + (qbase + 2) * b_s2]);
            const float s00 = d00 * scale + b00 + mk;
            const float s01 = d01 * scale + b01 + mk;
            const float s02 = d02 * scale + b02 + mk;
            const float s10 = d10 * scale + b10 + mk;
            const float s11 = d11 * scale + b11 + mk;
            const float s12 = d12 * scale + b12 + mk;
            float ev = 0.f;
            if (lane < 6) {
                const float sc_l = (lane == 0) ? s00 : (lane == 1) ? s01 : (lane == 2) ? s02
                                 : (lane == 3) ? s10 : (lane == 4) ? s11 : s12;
                const float m_l  = (lane == 0) ? m0_0 : (lane == 1) ? m0_1 : (lane == 2) ? m0_2
                                 : (lane == 3) ? m1_0 : (lane == 4) ? m1_1 : m1_2;
                if (sc_l > -1e29f) ev = expf(sc_l > m_l ? (m_l - sc_l) : (sc_l - m_l));
            }
            b2_update_row(
                vval,
                __shfl_sync(0xffffffffu, ev, 0),
                __shfl_sync(0xffffffffu, ev, 1),
                __shfl_sync(0xffffffffu, ev, 2),
                s00, s01, s02, m0_0, m0_1, m0_2, l0_0, l0_1, l0_2, a0_0, a0_1, a0_2);
            b2_update_row(
                vval,
                __shfl_sync(0xffffffffu, ev, 3),
                __shfl_sync(0xffffffffu, ev, 4),
                __shfl_sync(0xffffffffu, ev, 5),
                s10, s11, s12, m1_0, m1_1, m1_2, l1_0, l1_1, l1_2, a1_0, a1_1, a1_2);
#pragma unroll
            for (int f = 0; f < 4; ++f) { kval[f] = knxt[f]; vval[f] = vnxt[f]; }
        }
        // Tail: diagonal row (j == n_kv0) or odd row 2 (bsz == 3).
        for (; j < j_end; j += nw) {
            const int jn = j + nw;
            if (jn < j_end) {
                const int row = b2_ring_row(row0_0 + jn, ring_cap);
                ink::load4<ink::kF16>(Kh + static_cast<size_t>(row) * k_s1, lane, knxt);
                ink::load4<ink::kF16>(Vh + static_cast<size_t>(row) * v_s1, lane, vnxt);
            }
            pair_step(kval, vval, kval, vval, j < j1_0, has_r1 && (j < j1_1), j);
#pragma unroll
            for (int f = 0; f < 4; ++f) { kval[f] = knxt[f]; vval[f] = vnxt[f]; }
        }
    } else {
        uint2* sm_k = reinterpret_cast<uint2*>(sacc);
        uint2* sm_v = sm_k + 9 * 32;
        if (w == 0) {
            const int row = b2_ring_row(row0_0 + j0, ring_cap);
            sm_k[lane] = __ldcs(reinterpret_cast<const uint2*>(Kh + static_cast<size_t>(row) * k_s1 + lane * 8));
            sm_v[lane] = __ldcs(reinterpret_cast<const uint2*>(Vh + static_cast<size_t>(row) * v_s1 + lane * 8));
        }
        for (int base = j0; base < j_end; base += 8) {
            const int cnt = min(8, j_end - base);
            for (int r = w; r < cnt; r += nw) {
                const int row = b2_ring_row(row0_0 + base + 1 + r, ring_cap);
                sm_k[(1 + r) * 32 + lane] = __ldcs(reinterpret_cast<const uint2*>(
                    Kh + static_cast<size_t>(row) * k_s1 + lane * 8));
                sm_v[(1 + r) * 32 + lane] = __ldcs(reinterpret_cast<const uint2*>(
                    Vh + static_cast<size_t>(row) * v_s1 + lane * 8));
            }
            __syncthreads();
            for (int r = w; r < cnt; r += nw) {
                const int j = base + r;
                float k0[4] = {}, v0[4] = {}, k1[4] = {}, v1[4] = {};
                if (j < j1_0) {
                    b2_unpack_u2_f16(sm_k[r * 32 + lane], k0);
                    b2_unpack_u2_f16(sm_v[r * 32 + lane], v0);
                }
                if (j < j1_1) {
                    b2_unpack_u2_f16(sm_k[(r + 1) * 32 + lane], k1);
                    b2_unpack_u2_f16(sm_v[(r + 1) * 32 + lane], v1);
                }
                pair_step(k0, v0, k1, v1, j < j1_0, j < j1_1, j);
            }
            __syncthreads();
            if (w == 0 && cnt == 8 && base + 8 < j_end) {
                const int row = b2_ring_row(row0_0 + base + 8, ring_cap);
                sm_k[lane] = __ldcg(reinterpret_cast<const uint2*>(
                    Kh + static_cast<size_t>(row) * k_s1 + lane * 8));
                sm_v[lane] = __ldcg(reinterpret_cast<const uint2*>(
                    Vh + static_cast<size_t>(row) * v_s1 + lane * 8));
            }
        }
    }

    if (j0 < n_kv0) {
        b2_epilogue_g3(sacc, smm, sml, Pb0, chunk, nh, qbase, w, lane, d0,
                       m0_0, m0_1, m0_2, l0_0, l0_1, l0_2, a0_0, a0_1, a0_2);
    }
    if (has_r1 && j0 < n_kv1) {
        if (j0 < n_kv0) __syncthreads();
        b2_epilogue_g3(sacc, smm, sml, Pb1, chunk, nh, qbase, w, lane, d0,
                       m1_0, m1_1, m1_2, l1_0, l1_1, l1_2, a1_0, a1_1, a1_2);
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(128) ink_spec_attn_splitw_b2_full(
        const void* __restrict__ K,
        const void* __restrict__ V,
        const float* __restrict__ Q, int q_bstride,
        const float* __restrict__ bias, int b_bstride,
        const float* __restrict__ mask,
        float* __restrict__ part, size_t part_bstride,
        int nh, int n_kv_base,
        const int* __restrict__ d_nkv0,
        const int* __restrict__ d_swa_row0, int swa_win,
        int k_s1, int k_s2, int v_s1, int v_s2, int q_s2, int b_s2,
        float scale, int chunk_len, int bsz) {
    b2_kernel_body<false>(K, V, Q, q_bstride, bias, b_bstride, mask, part, part_bstride,
                          nh, n_kv_base, d_nkv0, d_swa_row0, swa_win,
                          k_s1, k_s2, v_s1, v_s2, q_s2, b_s2, scale, chunk_len, bsz);
}

extern "C" __global__ void __launch_bounds__(128) ink_spec_attn_splitw_b2_swa(
        const void* __restrict__ K,
        const void* __restrict__ V,
        const float* __restrict__ Q, int q_bstride,
        const float* __restrict__ bias, int b_bstride,
        const float* __restrict__ mask,
        float* __restrict__ part, size_t part_bstride,
        int nh, int n_kv_base,
        const int* __restrict__ d_nkv0,
        const int* __restrict__ d_swa_row0, int swa_win,
        int k_s1, int k_s2, int v_s1, int v_s2, int q_s2, int b_s2,
        float scale, int chunk_len, int bsz) {
    b2_kernel_body<true>(K, V, Q, q_bstride, bias, b_bstride, mask, part, part_bstride,
                         nh, n_kv_base, d_nkv0, d_swa_row0, swa_win,
                         k_s1, k_s2, v_s1, v_s2, q_s2, b_s2, scale, chunk_len, bsz);
}

extern const unsigned char ink_specattnb2_cubin_start[];
extern const unsigned char ink_specattnb2_cubin_end[];

namespace {

struct SpecAttnB2Mod {
    CUmodule mod = nullptr;
    CUfunction fn_full = nullptr;
    CUfunction fn_swa = nullptr;
    int state = 0;  // 0 uninit, 1 ok, -1 disabled
};

pthread_mutex_t g_b2_mu = PTHREAD_MUTEX_INITIALIZER;
SpecAttnB2Mod g_b2;

int init_b2_locked(bool verbose) {
    if (g_b2.state != 0) return g_b2.state == 1 ? 1 : 0;
    g_b2.state = -1;
    const char* v = getenv("INKWELL_INK_SPEC_KV_PAIR");
    if (v != nullptr && v[0] == '0' && v[1] == '\0') return 0;
    const size_t bytes = static_cast<size_t>(ink_specattnb2_cubin_end - ink_specattnb2_cubin_start);
    if (bytes == 0) return 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 0;
    if (prop.major < 6 || (prop.major == 6 && prop.minor < 1)) return 0;
    cudaFree(0);
    cuInit(0);
    CUresult r = cuModuleLoadData(&g_b2.mod, static_cast<const void*>(ink_specattnb2_cubin_start));
    if (r != CUDA_SUCCESS) {
        if (verbose) fprintf(stderr, "specattnb2: disabled: cuModuleLoadData error %d\n", static_cast<int>(r));
        return 0;
    }
    bool ok = true;
    ok &= cuModuleGetFunction(&g_b2.fn_full, g_b2.mod, "ink_spec_attn_splitw_b2_full") == CUDA_SUCCESS;
    ok &= cuModuleGetFunction(&g_b2.fn_swa, g_b2.mod, "ink_spec_attn_splitw_b2_swa") == CUDA_SUCCESS;
    if (!ok) {
        if (verbose) fprintf(stderr, "specattnb2: disabled: cuModuleGetFunction failed\n");
        cuModuleUnload(g_b2.mod);
        g_b2.mod = nullptr;
        return 0;
    }
    g_b2.state = 1;
    if (verbose) fprintf(stderr, "specattnb2: enabled cubin=%zu bytes\n", bytes);
    return 1;
}

}  // namespace

extern "C" int inkwell_spec_attn_b2_init() {
    pthread_mutex_lock(&g_b2_mu);
    const int ok = init_b2_locked(true);
    pthread_mutex_unlock(&g_b2_mu);
    return ok;
}

extern "C" int inkwell_spec_attn_b2_launch(
        const void* k, const void* v,
        const float* q, int q_bstride,
        const float* bias, int b_bstride,
        const float* mask, float* part, size_t part_bstride,
        int nh, int n_kv_head, int n_kv_cap,
        const int* d_nkv0, const int* d_swa_row0, int swa_win,
        int k_s1, int k_s2, int v_s1, int v_s2, int q_s2, int b_s2,
        float scale, int chunk_len, int bsz, void* stream) {
    if (nh / n_kv_head != SPEC_B2_MAX_QG) return 0;
    if (g_b2.state == 0) {
        pthread_mutex_lock(&g_b2_mu);
        init_b2_locked(false);
        pthread_mutex_unlock(&g_b2_mu);
    }
    if (g_b2.state != 1) return 0;
    const int nchunks = (n_kv_cap + chunk_len - 1) / chunk_len;
    const int npairs = (bsz + 1) / 2;
    const unsigned int smw = static_cast<unsigned int>(
        (3 * SPEC_B2_MAX_QG * SPEC_B2_HD + 8 * SPEC_B2_MAX_QG + 2 * SPEC_B2_MAX_QG * SPEC_B2_HD) * sizeof(float));
    CUfunction fn = (swa_win > 0) ? g_b2.fn_swa : g_b2.fn_full;
    void* args[] = {
        &k, &v, &q, &q_bstride, &bias, &b_bstride, &mask, &part, &part_bstride,
        &nh, &n_kv_cap, &d_nkv0, &d_swa_row0, &swa_win,
        &k_s1, &k_s2, &v_s1, &v_s2, &q_s2, &b_s2,
        &scale, &chunk_len, &bsz
    };
    const CUresult r = cuLaunchKernel(
        fn,
        static_cast<unsigned int>(nchunks),
        static_cast<unsigned int>(n_kv_head),
        static_cast<unsigned int>(npairs),
        128u, 1u, 1u,
        smw,
        reinterpret_cast<CUstream>(stream),
        args, nullptr);
    return (r == CUDA_SUCCESS) ? 1 : 0;
}
