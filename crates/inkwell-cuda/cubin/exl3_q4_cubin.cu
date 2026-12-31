// V0.2 Qwen4 nvcc module: the hot decode/prefill kernels whose nvcc codegen
// runs measurably faster than the clang-built runtime-linked copies on sm_61
// (the Inkling aux module measured 1.5-1.6x per kernel for the same move).
// Compiled WITHOUT --use_fast_math: the exact f32/f64 contract (DESIGN §6)
// holds for the module copies just like the clang builds.
//
// Contents (sources shared verbatim with the clang TUs via headers):
//   * EXL3 decode GEMV: exl3_sgemv.cuh's `gemv_s<NC>` and exl3_common.cuh's
//     `gemv_batch<NC, paired>` for M=1 and the M=2..4 batched verify rows;
//   * the fused routed-expert MoE chains (exl3_moe_fused_k.cuh);
//   * the hc `gemv_f16` batched GEMV;
//   * the prefill hadamard pair + tiled GEMM (exl3_prefill_k.cuh).
//
// Fail-closed like the aux module: an empty payload, a foreign GPU major, or
// a failed load/lookup returns 0 from every launcher and the engine falls
// back to the runtime-linked kernels. `INKWELL_NO_Q4_CUBIN=1` disables.

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "../kernels/exl3/exl3_common.cuh"
#include "../kernels/exl3/exl3_sgemv.cuh"
#include "../kernels/exl3/exl3_moe_fused_k.cuh"
#include "../kernels/exl3/exl3_moe_pascal.cuh"
#define INKWELL_Q4_EXTERN_C 1
#include "../kernels/exl3/exl3_prefill_k.cuh"
#undef INKWELL_Q4_EXTERN_C
#include "../kernels/exl3/exl3_pf_fused.cuh"
#include "../kernels/exl3/exl3_grouped_k2.cuh"
#include "../kernels/exl3/hc_f16_dp4a_k.cuh"
#include "../kernels/exl3/hc_f16_k.cuh"

extern "C" __global__ void __launch_bounds__(64, 10) q4c_grouped_r8_k2_gu(
    const char* bank, const int* descs, const char* xh, float* out, GroupedGeom geom) {
    exl3_grouped_k2::grouped_moe_dp4a_narrow_k2_body<false, 8, 2>(bank, descs, xh, out, geom);
}
extern "C" __global__ void __launch_bounds__(64, 10) q4c_grouped_r8_k2_dn(
    const char* bank, const int* descs, const char* xh, float* out, GroupedGeom geom) {
    exl3_grouped_k2::grouped_moe_dp4a_narrow_k2_body<true, 8, 2>(bank, descs, xh, out, geom);
}
extern "C" __global__ void __launch_bounds__(64, 10) q4c_grouped_k2_gu(
    const char* bank, const int* descs, const char* xh, float* out, GroupedGeom geom) {
    exl3_grouped_k2::grouped_moe_dp4a_k2_body<false>(bank, descs, xh, out, geom);
}
extern "C" __global__ void __launch_bounds__(64, 10) q4c_grouped_k2_dn(
    const char* bank, const int* descs, const char* xh, float* out, GroupedGeom geom) {
    exl3_grouped_k2::grouped_moe_dp4a_k2_body<true>(bank, descs, xh, out, geom);
}
extern "C" __global__ void __launch_bounds__(128, 6) q4c_grouped_r32_k2_gu(
    const char* bank, const int* descs, const char* xh, float* out, GroupedGeom geom) {
    exl3_grouped_k2::grouped_moe_dp4a_r32_k2_body<false>(bank, descs, xh, out, geom);
}
extern "C" __global__ void __launch_bounds__(128, 6) q4c_grouped_r32_k2_dn(
    const char* bank, const int* descs, const char* xh, float* out, GroupedGeom geom) {
    exl3_grouped_k2::grouped_moe_dp4a_r32_k2_body<true>(bank, descs, xh, out, geom);
}
extern "C" __global__ void __launch_bounds__(256, 3) q4c_grouped_wide_k2_gu(
    const char* bank, const int* descs, const char* xh, float* out, GroupedGeom geom) {
    exl3_grouped_k2::grouped_moe_dp4a_wide_k2_body<false>(bank, descs, xh, out, geom);
}
extern "C" __global__ void __launch_bounds__(256, 3) q4c_grouped_wide_k2_dn(
    const char* bank, const int* descs, const char* xh, float* out, GroupedGeom geom) {
    exl3_grouped_k2::grouped_moe_dp4a_wide_k2_body<true>(bank, descs, xh, out, geom);
}
extern "C" __global__ void __launch_bounds__(128, 4) q4c_f16_dp4a_64(
    const uint4* __restrict__ w, const uint4* __restrict__ x,
    const float* __restrict__ dx, const float* __restrict__ dw,
    float* __restrict__ out, int n, int k, int m) {
    q4_hc_dp4a::gemm_q8_dp4a_f16_body<64, 128>(w, x, dx, dw, out, n, k, m);
}
extern "C" __global__ void __launch_bounds__(256, 2) q4c_f16_dp4a_128(
    const uint4* __restrict__ w, const uint4* __restrict__ x,
    const float* __restrict__ dx, const float* __restrict__ dw,
    float* __restrict__ out, int n, int k, int m) {
    q4_hc_dp4a::gemm_q8_dp4a_f16_body<128, 256>(w, x, dx, dw, out, n, k, m);
}

#define Q4C_PF_FUSED_WRAPPERS(KA) \
    extern "C" __global__ void __launch_bounds__(256, 2) q4c_pf_fused_k##KA( \
        const uint32_t* __restrict__ trel, const int8_t* __restrict__ x, \
        const float2* __restrict__ dx, float* __restrict__ out, int n, int k, int m) { \
        exl3_pf::fused_wide_128_body<KA>(trel, x, dx, out, n, k, m); \
    }
Q4C_PF_FUSED_WRAPPERS(2)
Q4C_PF_FUSED_WRAPPERS(3)
Q4C_PF_FUSED_WRAPPERS(4)
Q4C_PF_FUSED_WRAPPERS(5)
#undef Q4C_PF_FUSED_WRAPPERS

#define Q4C_HC_WRAPPERS(M) \
    extern "C" __global__ void q4c_hc_down_m##M(const unsigned short* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n, int k) { \
        q4_hc::gemv_f16_vec_body<M, true, 2, 8192>(w, x, y, n, k); \
    } \
    extern "C" __global__ void q4c_hc_up_pre_m##M(const unsigned short* __restrict__ w, const float* __restrict__ lo, const float* __restrict__ xn, float* __restrict__ mixed) { \
        q4_hc::hc_up_pre_fused_body<M>(w, lo, xn, mixed); \
    } \
    extern "C" __global__ void q4c_gemv_f16_vec_m##M(const unsigned short* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n, int k) { \
        q4_hc::gemv_f16_vec_body<M, false, 1, 0>(w, x, y, n, k); \
    } \
    extern "C" __global__ void q4c_gemv_f16_rowsplit_8192_m##M(const unsigned short* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n, int k) { \
        q4_hc::gemv_f16_rowsplit_body<M, 8192>(w, x, y, n, k); \
    } \
    extern "C" __global__ void q4c_gemv_f16_rowsplit_2048_m##M(const unsigned short* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n, int k) { \
        q4_hc::gemv_f16_rowsplit_body<M, 2048>(w, x, y, n, k); \
    }
Q4C_HC_WRAPPERS(1)
Q4C_HC_WRAPPERS(2)
Q4C_HC_WRAPPERS(3)
Q4C_HC_WRAPPERS(4)
Q4C_HC_WRAPPERS(5)
#undef Q4C_HC_WRAPPERS

// hc batched f16 GEMV: copied verbatim from kernels/shared/elementwise.cu
// (one kernel serves m == 1 and the batched rows).
__global__ void gemv_f16_kernel(const unsigned short* __restrict__ w,
                                const float* __restrict__ x,
                                float* __restrict__ y, int m, int n, int k) {
    const int col = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int rbase = blockIdx.y * 4;
    const int lane = threadIdx.x & 31;
    if (col >= n) {
        return;
    }
    const __half2* wr = reinterpret_cast<const __half2*>(w + (size_t)col * k);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (k & 1) {
        for (int c = lane; c < k; c += 32) {
            const float wv =
                __half2float(__ushort_as_half(__ldg(&w[(size_t)col * k + c])));
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (rbase + r >= m) break;
                acc[r] = fmaf(wv, x[(size_t)(rbase + r) * k + c], acc[r]);
            }
        }
    } else {
        const int k2 = k >> 1;
        for (int c = lane; c < k2; c += 32) {
            const float2 wv = __half22float2(__ldg(&wr[c]));
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (rbase + r >= m) break;
                const float2 xv =
                    *reinterpret_cast<const float2*>(&x[(size_t)(rbase + r) * k + 2 * c]);
                acc[r] = fmaf(wv.x, xv.x, acc[r]);
                acc[r] = fmaf(wv.y, xv.y, acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (rbase + r >= m) break;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], off);
        }
        if (lane == 0) {
            y[(size_t)(rbase + r) * n + col] = acc[r];
        }
    }
}

// Explicit instantiations: fix every templated kernel the launchers address
// by name into this module's fatbin (`__restrict__` is part of the parameter
// type). Named-namespace templates mangle deterministically across checkouts.
template __global__ void exl3::sgemv::gemv_s<1>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::sgemv::gemv_s<2>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::sgemv::gemv_s<3>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::sgemv::gemv_s<4>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::sgemv::gemv_s<5>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::gemv_batch<1, true>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::gemv_batch<1, false>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::gemv_batch<2, true>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::gemv_batch<2, false>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::gemv_batch<3, true>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::gemv_batch<3, false>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::gemv_batch<4, true>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::gemv_batch<5, true>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::gemv_batch<4, false>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::gemv_batch<5, false>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
// Deterministic extern "C" entry points for the header kernels that live in
// an unnamed namespace. The embedded fatbin carries SASS and PTX; explicit
// names avoid nvcc's path-dependent anonymous-namespace mangling.
#define Q4C_MOE_WRAPPERS(NP) \
    extern "C" __global__ void __launch_bounds__(256) q4c_moe_gu_np##NP( \
        const unsigned char* __restrict__ bank, long long slot_bytes, \
        const int* __restrict__ item_slot, const int* __restrict__ item_pairs, \
        const int* __restrict__ item_np, const int* __restrict__ seg, \
        const float* __restrict__ x, float* __restrict__ gu, \
        float* __restrict__ xh_buf, int rows, int n_use, int k, int n, \
        int ka, int halfk, long long off_gt, long long off_gs, \
        long long off_gv, long long off_ut, long long off_us, \
        long long off_uv) { \
        q4_moe_gate_up_body<NP, 0>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, \
            x, gu, xh_buf, rows, n_use, k, n, ka, halfk, off_gt, off_gs, off_gv, \
            off_ut, off_us, off_uv); \
    } \
    extern "C" __global__ void __launch_bounds__(256) q4c_moe_dn_np##NP( \
        const unsigned char* __restrict__ bank, long long slot_bytes, \
        const int* __restrict__ item_slot, const int* __restrict__ item_pairs, \
        const int* __restrict__ item_np, const int* __restrict__ seg, \
        const float* __restrict__ act, float* __restrict__ dn, int rows, \
        int n_use, int k, int n, int ka, int halfk, long long off_t, \
        long long off_suh, long long off_svh) { \
        q4_moe_down_body<NP>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, \
            act, dn, rows, n_use, k, n, ka, halfk, off_t, off_suh, off_svh); \
    }
Q4C_MOE_WRAPPERS(1)
Q4C_MOE_WRAPPERS(2)
Q4C_MOE_WRAPPERS(3)
Q4C_MOE_WRAPPERS(4)
Q4C_MOE_WRAPPERS(5)
#undef Q4C_MOE_WRAPPERS

template __global__ void exl3::sgemv::gemv_s_rate<1, 2, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<1, 3, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<1, 4, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<1, 5, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<1, 6, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<2, 2, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<2, 3, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<2, 4, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<2, 5, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<2, 6, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<3, 2, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<3, 3, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<3, 4, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<3, 5, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<3, 6, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<4, 2, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<4, 3, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<4, 4, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<4, 5, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<4, 6, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<5, 2, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<5, 3, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<5, 4, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<5, 5, 0>(const uint32_t*, const float*, float*, int, int);
template __global__ void exl3::sgemv::gemv_s_rate<5, 6, 0>(const uint32_t*, const float*, float*, int, int);

#define Q4C_GEMV_HAD_WRAPPERS(NC) \
    extern "C" __global__ void __launch_bounds__(256, EXL3_MIN_BLOCKS_256((NC) == 1 ? 8 : 4)) q4c_gemv_had_m##NC##_k4( \
        const uint32_t* trel, const float* xh, const uint16_t* svh, float* y, int tk, int tn) { \
        exl3::sgemv::gemv_s_body<NC, 4, 0, true>(trel, xh, y, tk, tn, 4, 0, svh); \
    } \
    extern "C" __global__ void __launch_bounds__(256, EXL3_MIN_BLOCKS_256((NC) == 1 ? 8 : 4)) q4c_gemv_had_m##NC##_k5( \
        const uint32_t* trel, const float* xh, const uint16_t* svh, float* y, int tk, int tn) { \
        exl3::sgemv::gemv_s_body<NC, 5, 0, true>(trel, xh, y, tk, tn, 5, 0, svh); \
    } \
    extern "C" __global__ void __launch_bounds__(256, EXL3_MIN_BLOCKS_256((NC) == 1 ? 8 : 4)) q4c_gemv_had_m##NC##_k6( \
        const uint32_t* trel, const float* xh, const uint16_t* svh, float* y, int tk, int tn) { \
        exl3::sgemv::gemv_s_body<NC, 6, 0, true>(trel, xh, y, tk, tn, 6, 0, svh); \
    }
Q4C_GEMV_HAD_WRAPPERS(1)
Q4C_GEMV_HAD_WRAPPERS(2)
Q4C_GEMV_HAD_WRAPPERS(3)
Q4C_GEMV_HAD_WRAPPERS(4)
Q4C_GEMV_HAD_WRAPPERS(5)
#undef Q4C_GEMV_HAD_WRAPPERS

template __global__ void exl3::q4_moe_gate_up_rate<1, 2>(const uint8_t*, long long, const int*, const int*, const int*, const int*, const float*, float*, float*, int, int, int, int, int, int, long long, long long, long long, long long, long long, long long);
template __global__ void exl3::q4_moe_gate_up_rate<1, 3>(const uint8_t*, long long, const int*, const int*, const int*, const int*, const float*, float*, float*, int, int, int, int, int, int, long long, long long, long long, long long, long long, long long);
template __global__ void exl3::q4_moe_gate_up_rate<1, 4>(const uint8_t*, long long, const int*, const int*, const int*, const int*, const float*, float*, float*, int, int, int, int, int, int, long long, long long, long long, long long, long long, long long);
template __global__ void exl3::q4_moe_gate_up_rate<2, 2>(const uint8_t*, long long, const int*, const int*, const int*, const int*, const float*, float*, float*, int, int, int, int, int, int, long long, long long, long long, long long, long long, long long);
template __global__ void exl3::q4_moe_gate_up_rate<2, 3>(const uint8_t*, long long, const int*, const int*, const int*, const int*, const float*, float*, float*, int, int, int, int, int, int, long long, long long, long long, long long, long long, long long);
template __global__ void exl3::q4_moe_gate_up_rate<2, 4>(const uint8_t*, long long, const int*, const int*, const int*, const int*, const float*, float*, float*, int, int, int, int, int, int, long long, long long, long long, long long, long long, long long);
template __global__ void exl3::q4_moe_gate_up_rate<3, 2>(const uint8_t*, long long, const int*, const int*, const int*, const int*, const float*, float*, float*, int, int, int, int, int, int, long long, long long, long long, long long, long long, long long);
template __global__ void exl3::q4_moe_gate_up_rate<3, 3>(const uint8_t*, long long, const int*, const int*, const int*, const int*, const float*, float*, float*, int, int, int, int, int, int, long long, long long, long long, long long, long long, long long);
template __global__ void exl3::q4_moe_gate_up_rate<3, 4>(const uint8_t*, long long, const int*, const int*, const int*, const int*, const float*, float*, float*, int, int, int, int, int, int, long long, long long, long long, long long, long long, long long);
template __global__ void exl3::q4_moe_gate_up_rate<4, 2>(const uint8_t*, long long, const int*, const int*, const int*, const int*, const float*, float*, float*, int, int, int, int, int, int, long long, long long, long long, long long, long long, long long);
template __global__ void exl3::q4_moe_gate_up_rate<4, 3>(const uint8_t*, long long, const int*, const int*, const int*, const int*, const float*, float*, float*, int, int, int, int, int, int, long long, long long, long long, long long, long long, long long);
template __global__ void exl3::q4_moe_gate_up_rate<4, 4>(const uint8_t*, long long, const int*, const int*, const int*, const int*, const float*, float*, float*, int, int, int, int, int, int, long long, long long, long long, long long, long long, long long);
template __global__ void exl3::q4_moe_gate_up_rate<5, 2>(const uint8_t*, long long, const int*, const int*, const int*, const int*, const float*, float*, float*, int, int, int, int, int, int, long long, long long, long long, long long, long long, long long);
template __global__ void exl3::q4_moe_gate_up_rate<5, 3>(const uint8_t*, long long, const int*, const int*, const int*, const int*, const float*, float*, float*, int, int, int, int, int, int, long long, long long, long long, long long, long long, long long);
template __global__ void exl3::q4_moe_gate_up_rate<5, 4>(const uint8_t*, long long, const int*, const int*, const int*, const int*, const float*, float*, float*, int, int, int, int, int, int, long long, long long, long long, long long, long long, long long);

// ---- module runtime ----

extern "C" {
extern const unsigned char ink_q4c_cubin_start[];
extern const unsigned char ink_q4c_cubin_end[];
}

// Mangled kernel names inside this module's cubin (filled from cuobjdump at
// build time; the instantiations above fix them).
struct Q4cState {
    CUmodule mod = nullptr;
    CUfunction gemv_m1_s = nullptr;
    CUfunction gemv_m1_bp = nullptr;
    CUfunction gemv_m1_bu = nullptr;
    CUfunction gemv_mb_s[4] = {};    // NC 2,3,4
    CUfunction gemv_mb_bp[4] = {};
    CUfunction gemv_mb_bu[4] = {};
    CUfunction moe_gu[5] = {};       // NP 1..5
    CUfunction moe_dn[5] = {};
    CUfunction gemv_rate[5][5] = {};
    CUfunction gemv_had[5][3] = {};
    CUfunction moe_gu_rate[5][3] = {};
    CUfunction moe_gu_split[5][2] = {};
    CUfunction moe_dn_fast[5][2] = {};
    CUfunction f16 = nullptr;
    CUfunction hc_down[5] = {};
    CUfunction hc_up_pre[5] = {};
    CUfunction f16_vec[5] = {};
    CUfunction f16_rs8192[5] = {};
    CUfunction f16_rs2048[5] = {};
    CUfunction had_in_pf = nullptr;
    CUfunction had_out_pf = nullptr;
    CUfunction gemm_narrow = nullptr;
    CUfunction gemm_wide = nullptr;
    CUfunction pf_fused[4] = {};     // KA 2..5
    CUfunction grouped_r8_k2[2] = {};
    CUfunction grouped_k2[2] = {};
    CUfunction grouped_r32_k2[2] = {};
    CUfunction grouped_wide_k2[2] = {};
    CUfunction f16_dp4a_64 = nullptr;
    CUfunction f16_dp4a_128 = nullptr;
    int state = 0;   // 0 uninitialised, 1 enabled, 2 unavailable
};
static Q4cState g_q4c;

static CUfunction find(CUmodule mod, const char* name) {
    CUfunction f = nullptr;
    if (cuModuleGetFunction(&f, mod, name) != CUDA_SUCCESS) return nullptr;
    return f;
}

extern "C" int inkwell_q4c_init() {
    if (g_q4c.state) return g_q4c.state == 1;
    g_q4c.state = 2;
    if (getenv("INKWELL_NO_Q4_CUBIN")) return 0;
    const size_t bytes = (size_t)(ink_q4c_cubin_end - ink_q4c_cubin_start);
    if (bytes == 0) return 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess
        || prop.major < 6 || (prop.major == 6 && prop.minor < 1)) return 0;
    cudaFree(0);
    cuInit(0);
    CUresult r = cuModuleLoadData(&g_q4c.mod, (const void*)ink_q4c_cubin_start);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "q4c: disabled: cuModuleLoadData error %d\n", (int)r);
        return 0;
    }
    bool ok = true;
    ok &= (g_q4c.gemv_m1_s = find(g_q4c.mod, "_ZN4exl35sgemv6gemv_sILi1EEEvPKjPKfPfiiii")) != nullptr;
    ok &= (g_q4c.gemv_m1_bp = find(g_q4c.mod, "_ZN4exl310gemv_batchILi1ELb1EEEvPKjPKfPfiiii")) != nullptr;
    ok &= (g_q4c.gemv_m1_bu = find(g_q4c.mod, "_ZN4exl310gemv_batchILi1ELb0EEEvPKjPKfPfiiii")) != nullptr;
    ok &= (g_q4c.f16 = find(g_q4c.mod, "_Z15gemv_f16_kernelPKtPKfPfiii")) != nullptr;
    static const char* hc_down_names[5] = {"q4c_hc_down_m1", "q4c_hc_down_m2", "q4c_hc_down_m3", "q4c_hc_down_m4", "q4c_hc_down_m5"};
    static const char* hc_up_names[5] = {"q4c_hc_up_pre_m1", "q4c_hc_up_pre_m2", "q4c_hc_up_pre_m3", "q4c_hc_up_pre_m4", "q4c_hc_up_pre_m5"};
    static const char* f16_vec_names[5] = {"q4c_gemv_f16_vec_m1", "q4c_gemv_f16_vec_m2", "q4c_gemv_f16_vec_m3", "q4c_gemv_f16_vec_m4", "q4c_gemv_f16_vec_m5"};
    static const char* f16_rs8_names[5] = {"q4c_gemv_f16_rowsplit_8192_m1", "q4c_gemv_f16_rowsplit_8192_m2", "q4c_gemv_f16_rowsplit_8192_m3", "q4c_gemv_f16_rowsplit_8192_m4", "q4c_gemv_f16_rowsplit_8192_m5"};
    static const char* f16_rs2_names[5] = {"q4c_gemv_f16_rowsplit_2048_m1", "q4c_gemv_f16_rowsplit_2048_m2", "q4c_gemv_f16_rowsplit_2048_m3", "q4c_gemv_f16_rowsplit_2048_m4", "q4c_gemv_f16_rowsplit_2048_m5"};
    for (int i = 0; i < 5; ++i) {
        ok &= (g_q4c.hc_down[i] = find(g_q4c.mod, hc_down_names[i])) != nullptr;
        ok &= (g_q4c.hc_up_pre[i] = find(g_q4c.mod, hc_up_names[i])) != nullptr;
        ok &= (g_q4c.f16_vec[i] = find(g_q4c.mod, f16_vec_names[i])) != nullptr;
        ok &= (g_q4c.f16_rs8192[i] = find(g_q4c.mod, f16_rs8_names[i])) != nullptr;
        ok &= (g_q4c.f16_rs2048[i] = find(g_q4c.mod, f16_rs2_names[i])) != nullptr;
    }
    ok &= (g_q4c.had_in_pf = find(g_q4c.mod, "had_in_pf_kernel")) != nullptr;
    ok &= (g_q4c.had_out_pf = find(g_q4c.mod, "had_out_pf_kernel")) != nullptr;
    ok &= (g_q4c.gemm_narrow = find(g_q4c.mod, "gemm_narrow_kernel")) != nullptr;
    ok &= (g_q4c.gemm_wide = find(g_q4c.mod, "gemm_wide_kernel")) != nullptr;
    static const char* gu_names[5] = {
        "q4c_moe_gu_np1", "q4c_moe_gu_np2", "q4c_moe_gu_np3", "q4c_moe_gu_np4", "q4c_moe_gu_np5"};
    static const char* dn_names[5] = {
        "q4c_moe_dn_np1", "q4c_moe_dn_np2", "q4c_moe_dn_np3", "q4c_moe_dn_np4", "q4c_moe_dn_np5"};
    static const char* mb_s_names[4] = {
        "_ZN4exl35sgemv6gemv_sILi2EEEvPKjPKfPfiiii",
        "_ZN4exl35sgemv6gemv_sILi3EEEvPKjPKfPfiiii",
        "_ZN4exl35sgemv6gemv_sILi4EEEvPKjPKfPfiiii",
        "_ZN4exl35sgemv6gemv_sILi5EEEvPKjPKfPfiiii"};
    static const char* mb_bp_names[4] = {
        "_ZN4exl310gemv_batchILi2ELb1EEEvPKjPKfPfiiii",
        "_ZN4exl310gemv_batchILi3ELb1EEEvPKjPKfPfiiii",
        "_ZN4exl310gemv_batchILi4ELb1EEEvPKjPKfPfiiii",
        "_ZN4exl310gemv_batchILi5ELb1EEEvPKjPKfPfiiii"};
    static const char* mb_bu_names[4] = {
        "_ZN4exl310gemv_batchILi2ELb0EEEvPKjPKfPfiiii",
        "_ZN4exl310gemv_batchILi3ELb0EEEvPKjPKfPfiiii",
        "_ZN4exl310gemv_batchILi4ELb0EEEvPKjPKfPfiiii",
        "_ZN4exl310gemv_batchILi5ELb0EEEvPKjPKfPfiiii"};
    for (int i = 0; i < 5; ++i) {
        ok &= (g_q4c.moe_gu[i] = find(g_q4c.mod, gu_names[i])) != nullptr;
        ok &= (g_q4c.moe_dn[i] = find(g_q4c.mod, dn_names[i])) != nullptr;
    }
    for (int i = 0; i < 4; ++i) {
        ok &= (g_q4c.gemv_mb_s[i] = find(g_q4c.mod, mb_s_names[i])) != nullptr;
        ok &= (g_q4c.gemv_mb_bp[i] = find(g_q4c.mod, mb_bp_names[i])) != nullptr;
        ok &= (g_q4c.gemv_mb_bu[i] = find(g_q4c.mod, mb_bu_names[i])) != nullptr;
    }
    static const char* dense_rate_names[5][5] = {
        {"_ZN4exl35sgemv11gemv_s_rateILi1ELi2ELi0EEEvPKjPKfPfii", "_ZN4exl35sgemv11gemv_s_rateILi1ELi3ELi0EEEvPKjPKfPfii", "_ZN4exl35sgemv11gemv_s_rateILi1ELi4ELi0EEEvPKjPKfPfii", "_ZN4exl35sgemv11gemv_s_rateILi1ELi5ELi0EEEvPKjPKfPfii", "_ZN4exl35sgemv11gemv_s_rateILi1ELi6ELi0EEEvPKjPKfPfii"},
        {"_ZN4exl35sgemv11gemv_s_rateILi2ELi2ELi0EEEvPKjPKfPfii", "_ZN4exl35sgemv11gemv_s_rateILi2ELi3ELi0EEEvPKjPKfPfii", "_ZN4exl35sgemv11gemv_s_rateILi2ELi4ELi0EEEvPKjPKfPfii", "_ZN4exl35sgemv11gemv_s_rateILi2ELi5ELi0EEEvPKjPKfPfii", "_ZN4exl35sgemv11gemv_s_rateILi2ELi6ELi0EEEvPKjPKfPfii"},
        {"_ZN4exl35sgemv11gemv_s_rateILi3ELi2ELi0EEEvPKjPKfPfii", "_ZN4exl35sgemv11gemv_s_rateILi3ELi3ELi0EEEvPKjPKfPfii", "_ZN4exl35sgemv11gemv_s_rateILi3ELi4ELi0EEEvPKjPKfPfii", "_ZN4exl35sgemv11gemv_s_rateILi3ELi5ELi0EEEvPKjPKfPfii", "_ZN4exl35sgemv11gemv_s_rateILi3ELi6ELi0EEEvPKjPKfPfii"},
        {"_ZN4exl35sgemv11gemv_s_rateILi4ELi2ELi0EEEvPKjPKfPfii", "_ZN4exl35sgemv11gemv_s_rateILi4ELi3ELi0EEEvPKjPKfPfii", "_ZN4exl35sgemv11gemv_s_rateILi4ELi4ELi0EEEvPKjPKfPfii", "_ZN4exl35sgemv11gemv_s_rateILi4ELi5ELi0EEEvPKjPKfPfii", "_ZN4exl35sgemv11gemv_s_rateILi4ELi6ELi0EEEvPKjPKfPfii"},
        {"_ZN4exl35sgemv11gemv_s_rateILi5ELi2ELi0EEEvPKjPKfPfii", "_ZN4exl35sgemv11gemv_s_rateILi5ELi3ELi0EEEvPKjPKfPfii", "_ZN4exl35sgemv11gemv_s_rateILi5ELi4ELi0EEEvPKjPKfPfii", "_ZN4exl35sgemv11gemv_s_rateILi5ELi5ELi0EEEvPKjPKfPfii", "_ZN4exl35sgemv11gemv_s_rateILi5ELi6ELi0EEEvPKjPKfPfii"},
    };
    static const char* gate_rate_names[5][3] = {
        {"_ZN4exl319q4_moe_gate_up_rateILi1ELi2EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx", "_ZN4exl319q4_moe_gate_up_rateILi1ELi3EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx", "_ZN4exl319q4_moe_gate_up_rateILi1ELi4EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx"},
        {"_ZN4exl319q4_moe_gate_up_rateILi2ELi2EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx", "_ZN4exl319q4_moe_gate_up_rateILi2ELi3EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx", "_ZN4exl319q4_moe_gate_up_rateILi2ELi4EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx"},
        {"_ZN4exl319q4_moe_gate_up_rateILi3ELi2EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx", "_ZN4exl319q4_moe_gate_up_rateILi3ELi3EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx", "_ZN4exl319q4_moe_gate_up_rateILi3ELi4EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx"},
        {"_ZN4exl319q4_moe_gate_up_rateILi4ELi2EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx", "_ZN4exl319q4_moe_gate_up_rateILi4ELi3EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx", "_ZN4exl319q4_moe_gate_up_rateILi4ELi4EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx"},
        {"_ZN4exl319q4_moe_gate_up_rateILi5ELi2EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx", "_ZN4exl319q4_moe_gate_up_rateILi5ELi3EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx", "_ZN4exl319q4_moe_gate_up_rateILi5ELi4EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx"},
    };
    for (int row = 0; row < 5; ++row)
        for (int rate = 0; rate < 5; ++rate)
            ok &= (g_q4c.gemv_rate[row][rate] = find(g_q4c.mod, dense_rate_names[row][rate])) != nullptr;
    static const char* gemv_had_names[5][3] = {
        {"q4c_gemv_had_m1_k4", "q4c_gemv_had_m1_k5", "q4c_gemv_had_m1_k6"},
        {"q4c_gemv_had_m2_k4", "q4c_gemv_had_m2_k5", "q4c_gemv_had_m2_k6"},
        {"q4c_gemv_had_m3_k4", "q4c_gemv_had_m3_k5", "q4c_gemv_had_m3_k6"},
        {"q4c_gemv_had_m4_k4", "q4c_gemv_had_m4_k5", "q4c_gemv_had_m4_k6"},
        {"q4c_gemv_had_m5_k4", "q4c_gemv_had_m5_k5", "q4c_gemv_had_m5_k6"},
    };
    for (int row = 0; row < 5; ++row)
        for (int idx = 0; idx < 3; ++idx)
            ok &= (g_q4c.gemv_had[row][idx] = find(g_q4c.mod, gemv_had_names[row][idx])) != nullptr;
    for (int row = 0; row < 5; ++row)
        for (int rate = 0; rate < 3; ++rate)
            ok &= (g_q4c.moe_gu_rate[row][rate] = find(g_q4c.mod, gate_rate_names[row][rate])) != nullptr;
    static const char* split_gu_names[5][2] = {
        {"_Z10gate_splitILi1ELi512ELi2EEvPKhxPKiS3_S3_S3_PKfPfS6_iiiiiixxxxxx",
         "_Z10gate_splitILi1ELi512ELi4EEvPKhxPKiS3_S3_S3_PKfPfS6_iiiiiixxxxxx"},
        {"_Z10gate_splitILi2ELi512ELi2EEvPKhxPKiS3_S3_S3_PKfPfS6_iiiiiixxxxxx",
         "_Z10gate_splitILi2ELi512ELi4EEvPKhxPKiS3_S3_S3_PKfPfS6_iiiiiixxxxxx"},
        {"_Z10gate_splitILi3ELi512ELi2EEvPKhxPKiS3_S3_S3_PKfPfS6_iiiiiixxxxxx",
         "_Z10gate_splitILi3ELi512ELi4EEvPKhxPKiS3_S3_S3_PKfPfS6_iiiiiixxxxxx"},
        {"_Z10gate_splitILi4ELi512ELi2EEvPKhxPKiS3_S3_S3_PKfPfS6_iiiiiixxxxxx",
         "_Z10gate_splitILi4ELi512ELi4EEvPKhxPKiS3_S3_S3_PKfPfS6_iiiiiixxxxxx"},
        {"_Z10gate_splitILi5ELi512ELi2EEvPKhxPKiS3_S3_S3_PKfPfS6_iiiiiixxxxxx",
         "_Z10gate_splitILi5ELi512ELi4EEvPKhxPKiS3_S3_S3_PKfPfS6_iiiiiixxxxxx"},
    };
    static const char* fast_dn_names[5][2] = {
        {"_Z16down_specializedILi1ELi2EEvPKhxPKiS3_S3_S3_PKfPfiiiiiixxx",
         "_Z16down_specializedILi1ELi4EEvPKhxPKiS3_S3_S3_PKfPfiiiiiixxx"},
        {"_Z16down_specializedILi2ELi2EEvPKhxPKiS3_S3_S3_PKfPfiiiiiixxx",
         "_Z16down_specializedILi2ELi4EEvPKhxPKiS3_S3_S3_PKfPfiiiiiixxx"},
        {"_Z16down_specializedILi3ELi2EEvPKhxPKiS3_S3_S3_PKfPfiiiiiixxx",
         "_Z16down_specializedILi3ELi4EEvPKhxPKiS3_S3_S3_PKfPfiiiiiixxx"},
        {"_Z16down_specializedILi4ELi2EEvPKhxPKiS3_S3_S3_PKfPfiiiiiixxx",
         "_Z16down_specializedILi4ELi4EEvPKhxPKiS3_S3_S3_PKfPfiiiiiixxx"},
        {"_Z16down_specializedILi5ELi2EEvPKhxPKiS3_S3_S3_PKfPfiiiiiixxx",
         "_Z16down_specializedILi5ELi4EEvPKhxPKiS3_S3_S3_PKfPfiiiiiixxx"},
    };
    if (prop.major * 10 + prop.minor >= 61) {
        static const char* pf_fused_names[4] = {
            "q4c_pf_fused_k2", "q4c_pf_fused_k3", "q4c_pf_fused_k4", "q4c_pf_fused_k5"};
        for (int i = 0; i < 4; ++i) {
            g_q4c.pf_fused[i] = find(g_q4c.mod, pf_fused_names[i]);
        }
        g_q4c.grouped_r8_k2[0] = find(g_q4c.mod, "q4c_grouped_r8_k2_gu");
        g_q4c.grouped_r8_k2[1] = find(g_q4c.mod, "q4c_grouped_r8_k2_dn");
        g_q4c.grouped_k2[0] = find(g_q4c.mod, "q4c_grouped_k2_gu");
        g_q4c.grouped_k2[1] = find(g_q4c.mod, "q4c_grouped_k2_dn");
        g_q4c.grouped_r32_k2[0] = find(g_q4c.mod, "q4c_grouped_r32_k2_gu");
        g_q4c.grouped_r32_k2[1] = find(g_q4c.mod, "q4c_grouped_r32_k2_dn");
        g_q4c.grouped_wide_k2[0] = find(g_q4c.mod, "q4c_grouped_wide_k2_gu");
        g_q4c.grouped_wide_k2[1] = find(g_q4c.mod, "q4c_grouped_wide_k2_dn");
        g_q4c.f16_dp4a_64 = find(g_q4c.mod, "q4c_f16_dp4a_64");
        g_q4c.f16_dp4a_128 = find(g_q4c.mod, "q4c_f16_dp4a_128");
        for (int row = 0; row < 5; ++row) {
            for (int bit = 0; bit < 2; ++bit) {
                g_q4c.moe_gu_split[row][bit] = find(g_q4c.mod, split_gu_names[row][bit]);
                if (const char* name = fast_dn_names[row][bit])
                    g_q4c.moe_dn_fast[row][bit] = find(g_q4c.mod, name);
            }
        }
    }
    if (!ok) {
        fprintf(stderr, "q4c: disabled: cuModuleGetFunction failed\n");
        cuModuleUnload(g_q4c.mod);
        g_q4c.mod = nullptr;
        return 0;
    }
    g_q4c.state = 1;
    if (std::getenv("INKWELL_Q4_MEMDBG") != nullptr) {
        fprintf(stderr, "q4c: enabled cubin=%zu bytes\n", bytes);
    }
    return 1;
}

#define Q4C_READY (g_q4c.state == 1)

// EXL3 decode GEMV, M=1 (mirrors exl3_gemv_m1.cu's core-choice rule).
extern "C" int inkwell_q4c_gemv_m1(const void* trel, const void* xh, void* t,
                                   int tk, int tn, int ka, int halfk, int nky,
                                   void* stream) {
    if (!Q4C_READY) return 0;
    if (exl3::sgemv::decode_dp4a_enabled()) return 0;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int tkc = (tk + nky - 1) / nky;
    if (64LL * tkc + 32 <= 48 * 1024
        && tn >= 32) {
        void* kp[7] = {&trel, &xh, &t, &tk, &tn, &ka, &halfk};
        const dim3 grid(static_cast<unsigned>(tn + 7) / 8, static_cast<unsigned>(nky));
        const int rate = exl3::sgemv::dense_rate_index(ka, halfk);
        const CUfunction f = rate < 0 ? g_q4c.gemv_m1_s : g_q4c.gemv_rate[0][rate];
        return cuLaunchKernel(f, grid.x, grid.y, 1, 256, 1, 1,
                              exl3::sgemv::sgemv_dense_smem_bytes(1, ka, halfk, tk, nky),
                              (CUstream)st, kp, nullptr)
                   == CUDA_SUCCESS ? 1 : 0;
    }
    const dim3 grid(static_cast<unsigned>(tn + 3) / 4, static_cast<unsigned>(nky));
    const CUfunction f = exl3::pairable_ka(ka, halfk) ? g_q4c.gemv_m1_bp : g_q4c.gemv_m1_bu;
    void* kp[7] = {&trel, &xh, &t, &tk, &tn, &ka, &halfk};
    return cuLaunchKernel(f, grid.x, grid.y, 1, 256, 1, 1, 0, (CUstream)st, kp, nullptr)
               == CUDA_SUCCESS ? 1 : 0;
}

// EXL3 batched verify GEMV, M=2..4 (mirrors exl3_gemv_m4.cu).
extern "C" int inkwell_q4c_gemv_mb(const void* trel, const void* xh, void* t, int nm,
                                   int tk, int tn, int ka, int halfk, int nky,
                                   void* stream) {
    if (!Q4C_READY || nm < 2 || nm > 5) return 0;
    if (exl3::sgemv::decode_dp4a_enabled()) return 0;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int i = nm - 2;
    const int tkc = (tk + nky - 1) / nky;
    if (nm * (64LL * tkc + 32) <= 48 * 1024 && tn >= 32) {
        void* kp[7] = {&trel, &xh, &t, &tk, &tn, &ka, &halfk};
        const dim3 grid(static_cast<unsigned>(tn + 7) / 8, static_cast<unsigned>(nky));
        const int rate = exl3::sgemv::dense_rate_index(ka, halfk);
        const CUfunction f = rate < 0 ? g_q4c.gemv_mb_s[i] : g_q4c.gemv_rate[nm - 1][rate];
        return cuLaunchKernel(f, grid.x, grid.y, 1, 256, 1, 1,
                              exl3::sgemv::sgemv_dense_smem_bytes(nm, ka, halfk, tk, nky),
                              (CUstream)st, kp, nullptr)
                   == CUDA_SUCCESS ? 1 : 0;
    }
    const dim3 grid(static_cast<unsigned>(tn + 3) / 4, static_cast<unsigned>(nky));
    const CUfunction f = exl3::pairable_ka(ka, halfk) ? g_q4c.gemv_mb_bp[i] : g_q4c.gemv_mb_bu[i];
    void* kp[7] = {&trel, &xh, &t, &tk, &tn, &ka, &halfk};
    return cuLaunchKernel(f, grid.x, grid.y, 1, 256, 1, 1, 0, (CUstream)st, kp, nullptr)
               == CUDA_SUCCESS ? 1 : 0;
}

// Fused EXL3 decode GEMV + 128-point output Hadamard + svh scale (nky == 1,
// M = 1..5, KA = 4..6, H = 0).
extern "C" int inkwell_q4c_gemv_had(const void* trel, const void* xh, const void* svh, void* y,
                                    int nm, int tk, int tn, int ka, int halfk, void* stream) {
    if (!Q4C_READY || nm < 1 || nm > 5 || halfk != 0 || ka < 4 || ka > 6 || tn < 32) return 0;
    if (exl3::sgemv::decode_dp4a_enabled()) return 0;
    const size_t smem = exl3::sgemv::sgemv_dense_had_smem_bytes(nm, ka, halfk, tk);
    if (smem + static_cast<size_t>(nm) * 32 > 48 * 1024) return 0;
    const CUfunction f = g_q4c.gemv_had[nm - 1][ka - 4];
    if (!f) return 0;
    void* kp[6] = {&trel, &xh, &svh, &y, &tk, &tn};
    const unsigned gx = static_cast<unsigned>((tn + 7) / 8);
    return cuLaunchKernel(f, gx, 1, 1, 256, 1, 1, static_cast<unsigned>(smem),
                          static_cast<CUstream>(stream), kp, nullptr)
               == CUDA_SUCCESS ? 1 : 0;
}

// Fused routed-expert MoE gate/up (mirrors exl3_moe_fused.cu's launch_gu).
extern "C" int inkwell_q4c_moe_gu(const void* bank, long long slot_bytes,
                                  const int* item_slot, const int* item_pairs,
                                  const int* item_np, const int* seg, int np,
                                  const float* x, float* gu, float* xh,
                                  int n_items, int rows, int n_use, int k, int n,
                                  int ka, int halfk, long long ogt, long long ogs,
                                  long long ogv, long long out, long long ous,
                                  long long ouv, void* stream) {
    if (!Q4C_READY || np < 1 || np > 5) return 0;
    const dim3 grid(static_cast<unsigned>(n_items), 2, static_cast<unsigned>(n >> 7));
    void* kp[21] = {&bank, &slot_bytes, &item_slot, &item_pairs, &item_np, &seg,
                    &x, &gu, &xh, &rows, &n_use, &k, &n, &ka, &halfk,
                    &ogt, &ogs, &ogv, &out, &ous, &ouv};
    const int rate = exl3::gate_rate_index(ka, halfk);
    if (k == 2048 && n == 512 && halfk == 0 && (ka == 2 || ka == 4)) {
        const CUfunction split = g_q4c.moe_gu_split[np - 1][ka / 2 - 1];
        const int cpb = (n_items >= 6) ? 4 : (n_items >= 3 ? 2 : 1);
        const unsigned gz = grid.z / static_cast<unsigned>(cpb);
        if (split && cuLaunchKernel(split, grid.x, grid.y, gz, 512, 1, 1,
                                    static_cast<size_t>(np) * k * 4, (CUstream)stream, kp, nullptr)
                         == CUDA_SUCCESS) return 1;
    }
    const CUfunction f = rate < 0 ? g_q4c.moe_gu[np - 1] : g_q4c.moe_gu_rate[np - 1][rate];
    return cuLaunchKernel(f, grid.x, grid.y, grid.z, 256, 1, 1,
                          static_cast<size_t>(np) * k * 4, (CUstream)stream, kp, nullptr)
               == CUDA_SUCCESS ? 1 : 0;
}

// Fused routed-expert MoE down (mirrors launch_dn).
extern "C" int inkwell_q4c_moe_dn(const void* bank, long long slot_bytes,
                                  const int* item_slot, const int* item_pairs,
                                  const int* item_np, const int* seg, int np,
                                  const float* act, float* dn, int n_items,
                                  int rows, int n_use, int k, int n, int ka,
                                  int halfk, long long ot, long long os,
                                  long long ov, void* stream) {
    if (!Q4C_READY || np < 1 || np > 5) return 0;
    const dim3 grid(static_cast<unsigned>(n_items),
                    static_cast<unsigned>(n >> 7));
    void* kp[17] = {&bank, &slot_bytes, &item_slot, &item_pairs, &item_np, &seg,
                    &act, &dn, &rows, &n_use, &k, &n, &ka, &halfk, &ot, &os, &ov};
    if (k == 512 && n == 2048 && halfk == 0 && (ka == 2 || ka == 4)) {
        const CUfunction fast = g_q4c.moe_dn_fast[np - 1][ka / 2 - 1];
        const int cpb = (n_items >= 21) ? 16 : (n_items >= 11 ? 8 : (n_items >= 6 ? 4 : (n_items >= 3 ? 2 : 1)));
        const unsigned gy = grid.y / static_cast<unsigned>(cpb);
        if (fast && cuLaunchKernel(fast, grid.x, gy, 1, 256, 1, 1,
                                   static_cast<size_t>(np) * k * 4, (CUstream)stream, kp, nullptr)
                        == CUDA_SUCCESS) return 1;
    }
    return cuLaunchKernel(g_q4c.moe_dn[np - 1], grid.x, grid.y, 1, 256, 1, 1,
                          static_cast<size_t>(np) * k * 4, (CUstream)stream, kp, nullptr)
               == CUDA_SUCCESS ? 1 : 0;
}

extern "C" int inkwell_q4c_hc_down_m(const void* w, const float* x, float* y, int m, void* stream) {
    if (!Q4C_READY || m < 1 || m > 5) return 0;
    int n = 256, k = 8192;
    void* kp[5] = {&w, &x, &y, &n, &k};
    return cuLaunchKernel(g_q4c.hc_down[m - 1], 128, 1, 1, 32, 1, 1, 0, (CUstream)stream, kp, nullptr)
               == CUDA_SUCCESS ? 1 : 0;
}

extern "C" int inkwell_q4c_hc_up_pre_m(const void* w, const float* lo, const float* xn,
                                       float* mixed, int m, void* stream) {
    if (!Q4C_READY || m < 1 || m > 5) return 0;
    void* kp[4] = {&w, &lo, &xn, &mixed};
    return cuLaunchKernel(g_q4c.hc_up_pre[m - 1], 64, 1, 1, 256, 1, 1, 0, (CUstream)stream, kp, nullptr)
               == CUDA_SUCCESS ? 1 : 0;
}

// hc batched f16 GEMV (mirrors elementwise.cu's inkwell_gemv_f16_b).
extern "C" int inkwell_q4c_gemv_f16_b(const void* w, const float* x, float* y,
                                      int m, int n, int k, void* stream) {
    if (!Q4C_READY) return 0;
    if (m >= 1 && m <= 5 && k > 0 && (k & 7) == 0
        && (reinterpret_cast<uintptr_t>(w) & 15) == 0
        && (reinterpret_cast<uintptr_t>(x) & 15) == 0) {
        void* kp[5] = {&w, &x, &y, &n, &k};
        if (n == 4 && k == 8192) {
            return cuLaunchKernel(g_q4c.f16_rs8192[m - 1], static_cast<unsigned>(4 * m), 1, 1, 32, 1, 1, 0,
                                  (CUstream)stream, kp, nullptr) == CUDA_SUCCESS ? 1 : 0;
        }
        if (n == 1 && k == 2048) {
            return cuLaunchKernel(g_q4c.f16_rs2048[m - 1], static_cast<unsigned>(m), 1, 1, 32, 1, 1, 0,
                                  (CUstream)stream, kp, nullptr) == CUDA_SUCCESS ? 1 : 0;
        }
        return cuLaunchKernel(g_q4c.f16_vec[m - 1], static_cast<unsigned>((n + 7) / 8), 1, 1, 256, 1, 1, 0,
                              (CUstream)stream, kp, nullptr) == CUDA_SUCCESS ? 1 : 0;
    }
    const dim3 grid(static_cast<unsigned>((n + 7) / 8), static_cast<unsigned>((m + 3) / 4));
    void* kp[6] = {&w, &x, &y, &m, &n, &k};
    return cuLaunchKernel(g_q4c.f16, grid.x, grid.y, 1, 256, 1, 1, 0, (CUstream)stream, kp, nullptr)
               == CUDA_SUCCESS ? 1 : 0;
}

// Prefill hadamard in/out (mirrors exl3_prefill.cu's launchers).
extern "C" int inkwell_q4c_had_in_pf(const void* x, const void* suh, void* xh,
                                     int m, int k, void* stream) {
    if (!Q4C_READY) return 0;
    const dim3 grid(static_cast<unsigned>((k / 128 + 3) / 4), static_cast<unsigned>(m));
    void* kp[5] = {&x, &suh, &xh, &m, &k};
    return cuLaunchKernel(g_q4c.had_in_pf, grid.x, grid.y, 1, 128, 1, 1, 0, (CUstream)stream, kp, nullptr)
               == CUDA_SUCCESS ? 1 : 0;
}

extern "C" int inkwell_q4c_had_out_pf(const void* t, const void* svh, void* y,
                                      int m, int n, void* stream) {
    if (!Q4C_READY) return 0;
    const dim3 grid(static_cast<unsigned>((n / 128 + 3) / 4), static_cast<unsigned>(m));
    void* kp[5] = {&t, &svh, &y, &m, &n};
    return cuLaunchKernel(g_q4c.had_out_pf, grid.x, grid.y, 1, 128, 1, 1, 0, (CUstream)stream, kp, nullptr)
               == CUDA_SUCCESS ? 1 : 0;
}

// Prefill tiled GEMM (mirrors exl3_prefill.cu's gemm dispatch).
extern "C" int inkwell_q4c_gemm_pf(const void* trel, const void* xh, void* t,
                                   int m, int tk, int tn, int ka, int halfk,
                                   void* stream) {
    if (!Q4C_READY) return 0;
    const dim3 g(static_cast<unsigned>(tn + 3) / 4,
                 static_cast<unsigned>((m + 31) / 32));
    if (m <= 32) {
        void* kp[8] = {&trel, &xh, &t, &m, &tk, &tn, &ka, &halfk};
        return cuLaunchKernel(g_q4c.gemm_narrow, g.x, g.y, 1, 128, 1, 1, 0, (CUstream)stream, kp, nullptr)
                   == CUDA_SUCCESS ? 1 : 0;
    }
    const dim3 gw(static_cast<unsigned>(tn + 3) / 4, static_cast<unsigned>((m + 63) / 64));
    void* kp[8] = {&trel, &xh, &t, &m, &tk, &tn, &ka, &halfk};
    return cuLaunchKernel(g_q4c.gemm_wide, gw.x, gw.y, 1, 128, 1, 1, 0, (CUstream)stream, kp, nullptr)
               == CUDA_SUCCESS ? 1 : 0;
}

// Fused EXL3 trellis decode + DP4A prefill GEMM (mirrors exl3_pf::launch_fused).
extern "C" int inkwell_q4c_pf_fused(const void* trel, const void* x, const void* dx,
                                    void* t, int m, int n, int k, int tn, int ka,
                                    void* stream) {
    if (!Q4C_READY || ka < 2 || ka > 5) return 0;
    const CUfunction f = g_q4c.pf_fused[ka - 2];
    if (!f) return 0;
    const unsigned gy = static_cast<unsigned>((m + 127) / 128);
    void* kp[7] = {&trel, &x, &dx, &t, &n, &k, &m};
    return cuLaunchKernel(f, static_cast<unsigned>(tn / 4), gy, 1, 256, 1, 1, 0,
                          (CUstream)stream, kp, nullptr)
               == CUDA_SUCCESS ? 1 : 0;
}

// Grouped KA=2 MoE DP4A prefill GEMMs (mirrors exl3_grouped_k2.cuh).
extern "C" int inkwell_q4c_grouped_r8_k2(const void* bank, const void* desc, const void* xh,
                                         void* out, const void* geom, int tiles, int down,
                                         void* stream) {
    if (!Q4C_READY || (down != 0 && down != 1)) return 0;
    const CUfunction f = g_q4c.grouped_r8_k2[down];
    if (!f) return 0;
    GroupedGeom g = *static_cast<const GroupedGeom*>(geom);
    void* kp[5] = {&bank, &desc, &xh, &out, &g};
    return cuLaunchKernel(f, down ? 32u : 8u, down ? 1u : 2u, static_cast<unsigned>(tiles),
                          64, 1, 1, 0, (CUstream)stream, kp, nullptr)
               == CUDA_SUCCESS ? 1 : 0;
}

extern "C" int inkwell_q4c_grouped_k2(const void* bank, const void* desc, const void* xh,
                                      void* out, const void* geom, int tiles, int down,
                                      void* stream) {
    if (!Q4C_READY || (down != 0 && down != 1)) return 0;
    const CUfunction f = g_q4c.grouped_k2[down];
    if (!f) return 0;
    GroupedGeom g = *static_cast<const GroupedGeom*>(geom);
    void* kp[5] = {&bank, &desc, &xh, &out, &g};
    return cuLaunchKernel(f, down ? 32u : 8u, down ? 1u : 2u, static_cast<unsigned>(tiles),
                          64, 1, 1, 0, (CUstream)stream, kp, nullptr)
               == CUDA_SUCCESS ? 1 : 0;
}

extern "C" int inkwell_q4c_grouped_r32_k2(const void* bank, const void* desc, const void* xh,
                                          void* out, const void* geom, int tiles, int down,
                                          void* stream) {
    if (!Q4C_READY || (down != 0 && down != 1)) return 0;
    const CUfunction f = g_q4c.grouped_r32_k2[down];
    if (!f) return 0;
    GroupedGeom g = *static_cast<const GroupedGeom*>(geom);
    void* kp[5] = {&bank, &desc, &xh, &out, &g};
    return cuLaunchKernel(f, down ? 32u : 8u, down ? 1u : 2u, static_cast<unsigned>(tiles),
                          128, 1, 1, 0, (CUstream)stream, kp, nullptr)
               == CUDA_SUCCESS ? 1 : 0;
}

extern "C" int inkwell_q4c_grouped_wide_k2(const void* bank, const void* desc, const void* xh,
                                           void* out, const void* geom, int tiles, int down,
                                           void* stream) {
    if (!Q4C_READY || (down != 0 && down != 1)) return 0;
    const CUfunction f = g_q4c.grouped_wide_k2[down];
    if (!f) return 0;
    GroupedGeom g = *static_cast<const GroupedGeom*>(geom);
    void* kp[5] = {&bank, &desc, &xh, &out, &g};
    return cuLaunchKernel(f, down ? 32u : 8u, down ? 1u : 2u, static_cast<unsigned>(tiles),
                          256, 1, 1, 0, (CUstream)stream, kp, nullptr)
               == CUDA_SUCCESS ? 1 : 0;
}

// HCx4 F16 DP4A prefill GEMM (mirrors elementwise.cu's inkwell_try_gemm_f16_dp4a).
extern "C" int inkwell_q4c_gemm_q8_dp4a_f16(const void* w, const void* x, const void* dx,
                                            const void* dw, void* out, int n, int k, int m,
                                            void* stream) {
    if (!Q4C_READY) return 0;
    // Route narrow outputs (hc_down n=256, router n=256) to BM=64 so m=256
    // launches 16 blocks across 10 SMs instead of 8 blocks (20-60% idle).
    const bool narrow = m <= 64 || (n <= 256 && m >= 128);
    const CUfunction f = narrow ? g_q4c.f16_dp4a_64 : g_q4c.f16_dp4a_128;
    if (!f) return 0;
    const unsigned gx = static_cast<unsigned>((n + 63) / 64);
    const unsigned gy = static_cast<unsigned>((m + (narrow ? 63 : 127)) / (narrow ? 64 : 128));
    void* kp[8] = {&w, &x, &dx, &dw, &out, &n, &k, &m};
    return cuLaunchKernel(f, gx, gy, 1, narrow ? 128u : 256u, 1, 1, 0,
                          (CUstream)stream, kp, nullptr)
               == CUDA_SUCCESS ? 1 : 0;
}
