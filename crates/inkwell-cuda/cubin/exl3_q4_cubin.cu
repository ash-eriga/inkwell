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
#include <cstring>

#include "../kernels/exl3/exl3_common.cuh"
#include "../kernels/exl3/exl3_sgemv.cuh"
#include "../kernels/exl3/exl3_moe_fused_k.cuh"
#include "../kernels/exl3/exl3_moe_pascal.cuh"
#include "../kernels/exl3/exl3_prefill_k.cuh"
#include "../kernels/exl3/hc_f16_k.cuh"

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

// Explicit instantiations: fix every kernel the launchers address by name
// into this module's cubin (the anon-namespace instantiations reopen the
// header's unnamed namespace; `__restrict__` is part of the parameter type).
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
namespace {
#define Q4C_GU_INST(NP) \
    template __global__ void q4_moe_gate_up_kernel<NP>( \
        const uint8_t* __restrict__, long long, const int* __restrict__, \
        const int* __restrict__, const int* __restrict__, const int* __restrict__, \
        const float* __restrict__, float* __restrict__, float* __restrict__, \
        int, int, int, int, int, int, long long, long long, long long, \
        long long, long long, long long);
#define Q4C_DN_INST(NP) \
    template __global__ void q4_moe_down_kernel<NP>( \
        const uint8_t* __restrict__, long long, const int* __restrict__, \
        const int* __restrict__, const int* __restrict__, const int* __restrict__, \
        const float* __restrict__, float* __restrict__, \
        int, int, int, int, int, int, long long, long long, long long);
Q4C_GU_INST(1)
Q4C_GU_INST(2)
Q4C_GU_INST(3)
Q4C_GU_INST(4)
Q4C_GU_INST(5)
Q4C_DN_INST(1)
Q4C_DN_INST(2)
Q4C_DN_INST(3)
Q4C_DN_INST(4)
Q4C_DN_INST(5)
#undef Q4C_GU_INST
#undef Q4C_DN_INST
}  // namespace (reopens the header's unnamed namespace for instantiation)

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
    int state = 0;   // 0 uninitialised, 1 enabled, 2 unavailable
};
static Q4cState g_q4c;

static CUfunction find(CUmodule mod, const char* name) {
    CUfunction f = nullptr;
    if (cuModuleGetFunction(&f, mod, name) != CUDA_SUCCESS) return nullptr;
    return f;
}

static CUfunction find_anon(CUmodule mod, const char* suffix) {
    if (CUfunction f = find(mod, suffix)) return f;
    const size_t slen = strlen(suffix);
    const unsigned char* base = ink_q4c_cubin_start;
    const size_t total = static_cast<size_t>(ink_q4c_cubin_end - ink_q4c_cubin_start);
    const unsigned char* p = base;
    while (p < base + total) {
        const size_t rem = static_cast<size_t>((base + total) - p);
        const void* hit = memchr(p, static_cast<unsigned char>(suffix[0]), rem);
        if (!hit) break;
        const unsigned char* q = static_cast<const unsigned char*>(hit);
        if (static_cast<size_t>((base + total) - q) > slen
            && memcmp(q, suffix, slen) == 0 && q[slen] == 0) {
            const unsigned char* s = q;
            while (s > base && s[-1] != 0) --s;
            if (static_cast<size_t>(q - s) >= 4 && memcmp(s, "_ZN", 3) == 0) {
                if (CUfunction f = find(mod, reinterpret_cast<const char*>(s))) return f;
            }
        }
        p = q + 1;
    }
    return nullptr;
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
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || prop.major != 6) return 0;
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
    ok &= (g_q4c.had_in_pf = find_anon(g_q4c.mod, "16had_in_pf_kernelEPKfPKtPfii")) != nullptr;
    ok &= (g_q4c.had_out_pf = find_anon(g_q4c.mod, "17had_out_pf_kernelEPKfPKtPfii")) != nullptr;
    ok &= (g_q4c.gemm_narrow = find_anon(g_q4c.mod, "18gemm_narrow_kernelEPKjPKfPfiiiii")) != nullptr;
    ok &= (g_q4c.gemm_wide = find_anon(g_q4c.mod, "16gemm_wide_kernelEPKjPKfPfiiiii")) != nullptr;
    static const char* gu_names[5] = {
        "21q4_moe_gate_up_kernelILi1EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx",
        "21q4_moe_gate_up_kernelILi2EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx",
        "21q4_moe_gate_up_kernelILi3EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx",
        "21q4_moe_gate_up_kernelILi4EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx",
        "21q4_moe_gate_up_kernelILi5EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx"};
    static const char* dn_names[5] = {
        "18q4_moe_down_kernelILi1EEEvPKhxPKiS4_S4_S4_PKfPfiiiiiixxx",
        "18q4_moe_down_kernelILi2EEEvPKhxPKiS4_S4_S4_PKfPfiiiiiixxx",
        "18q4_moe_down_kernelILi3EEEvPKhxPKiS4_S4_S4_PKfPfiiiiiixxx",
        "18q4_moe_down_kernelILi4EEEvPKhxPKiS4_S4_S4_PKfPfiiiiiixxx",
        "18q4_moe_down_kernelILi5EEEvPKhxPKiS4_S4_S4_PKfPfiiiiiixxx"};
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
        ok &= (g_q4c.moe_gu[i] = find_anon(g_q4c.mod, gu_names[i])) != nullptr;
        ok &= (g_q4c.moe_dn[i] = find_anon(g_q4c.mod, dn_names[i])) != nullptr;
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
    if (prop.minor == 1) {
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
        if (split && cuLaunchKernel(split, grid.x, grid.y, grid.z, 512, 1, 1,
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
        if (fast && cuLaunchKernel(fast, grid.x, grid.y, 1, 256, 1, 1,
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
