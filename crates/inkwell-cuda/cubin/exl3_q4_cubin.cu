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
#include "../kernels/exl3/exl3_prefill_k.cuh"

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
template __global__ void exl3::gemv_batch<1, true>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::gemv_batch<1, false>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::gemv_batch<2, true>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::gemv_batch<2, false>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::gemv_batch<3, true>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::gemv_batch<3, false>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::gemv_batch<4, true>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
template __global__ void exl3::gemv_batch<4, false>(const uint32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int, int);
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
Q4C_DN_INST(1)
Q4C_DN_INST(2)
Q4C_DN_INST(3)
Q4C_DN_INST(4)
#undef Q4C_GU_INST
#undef Q4C_DN_INST
}  // namespace (reopens the header's unnamed namespace for instantiation)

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
    CUfunction gemv_mb_s[3] = {};    // NC 2,3,4
    CUfunction gemv_mb_bp[3] = {};
    CUfunction gemv_mb_bu[3] = {};
    CUfunction moe_gu[4] = {};       // NP 1..4
    CUfunction moe_dn[4] = {};
    CUfunction f16 = nullptr;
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
    ok &= (g_q4c.had_in_pf = find(g_q4c.mod, "_ZN49_GLOBAL__N__daee1e61_16_exl3_q4_cubin_cu_c1f3ef1216had_in_pf_kernelEPKfPKtPfii")) != nullptr;
    ok &= (g_q4c.had_out_pf = find(g_q4c.mod, "_ZN49_GLOBAL__N__daee1e61_16_exl3_q4_cubin_cu_c1f3ef1217had_out_pf_kernelEPKfPKtPfii")) != nullptr;
    ok &= (g_q4c.gemm_narrow = find(g_q4c.mod, "_ZN49_GLOBAL__N__daee1e61_16_exl3_q4_cubin_cu_c1f3ef1218gemm_narrow_kernelEPKjPKfPfiiiii")) != nullptr;
    ok &= (g_q4c.gemm_wide = find(g_q4c.mod, "_ZN49_GLOBAL__N__daee1e61_16_exl3_q4_cubin_cu_c1f3ef1216gemm_wide_kernelEPKjPKfPfiiiii")) != nullptr;
    static const char* gu_names[4] = {
        "_ZN49_GLOBAL__N__daee1e61_16_exl3_q4_cubin_cu_c1f3ef1221q4_moe_gate_up_kernelILi1EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx",
        "_ZN49_GLOBAL__N__daee1e61_16_exl3_q4_cubin_cu_c1f3ef1221q4_moe_gate_up_kernelILi2EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx",
        "_ZN49_GLOBAL__N__daee1e61_16_exl3_q4_cubin_cu_c1f3ef1221q4_moe_gate_up_kernelILi3EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx",
        "_ZN49_GLOBAL__N__daee1e61_16_exl3_q4_cubin_cu_c1f3ef1221q4_moe_gate_up_kernelILi4EEEvPKhxPKiS4_S4_S4_PKfPfS7_iiiiiixxxxxx"};
    static const char* dn_names[4] = {
        "_ZN49_GLOBAL__N__daee1e61_16_exl3_q4_cubin_cu_c1f3ef1218q4_moe_down_kernelILi1EEEvPKhxPKiS4_S4_S4_PKfPfiiiiiixxx",
        "_ZN49_GLOBAL__N__daee1e61_16_exl3_q4_cubin_cu_c1f3ef1218q4_moe_down_kernelILi2EEEvPKhxPKiS4_S4_S4_PKfPfiiiiiixxx",
        "_ZN49_GLOBAL__N__daee1e61_16_exl3_q4_cubin_cu_c1f3ef1218q4_moe_down_kernelILi3EEEvPKhxPKiS4_S4_S4_PKfPfiiiiiixxx",
        "_ZN49_GLOBAL__N__daee1e61_16_exl3_q4_cubin_cu_c1f3ef1218q4_moe_down_kernelILi4EEEvPKhxPKiS4_S4_S4_PKfPfiiiiiixxx"};
    static const char* mb_s_names[3] = {
        "_ZN4exl35sgemv6gemv_sILi2EEEvPKjPKfPfiiii",
        "_ZN4exl35sgemv6gemv_sILi3EEEvPKjPKfPfiiii",
        "_ZN4exl35sgemv6gemv_sILi4EEEvPKjPKfPfiiii"};
    static const char* mb_bp_names[3] = {
        "_ZN4exl310gemv_batchILi2ELb1EEEvPKjPKfPfiiii",
        "_ZN4exl310gemv_batchILi3ELb1EEEvPKjPKfPfiiii",
        "_ZN4exl310gemv_batchILi4ELb1EEEvPKjPKfPfiiii"};
    static const char* mb_bu_names[3] = {
        "_ZN4exl310gemv_batchILi2ELb0EEEvPKjPKfPfiiii",
        "_ZN4exl310gemv_batchILi3ELb0EEEvPKjPKfPfiiii",
        "_ZN4exl310gemv_batchILi4ELb0EEEvPKjPKfPfiiii"};
    for (int i = 0; i < 4; ++i) {
        ok &= (g_q4c.moe_gu[i] = find(g_q4c.mod, gu_names[i])) != nullptr;
        ok &= (g_q4c.moe_dn[i] = find(g_q4c.mod, dn_names[i])) != nullptr;
    }
    for (int i = 0; i < 3; ++i) {
        ok &= (g_q4c.gemv_mb_s[i] = find(g_q4c.mod, mb_s_names[i])) != nullptr;
        ok &= (g_q4c.gemv_mb_bp[i] = find(g_q4c.mod, mb_bp_names[i])) != nullptr;
        ok &= (g_q4c.gemv_mb_bu[i] = find(g_q4c.mod, mb_bu_names[i])) != nullptr;
    }
    if (!ok) {
        fprintf(stderr, "q4c: disabled: cuModuleGetFunction failed\n");
        cuModuleUnload(g_q4c.mod);
        g_q4c.mod = nullptr;
        return 0;
    }
    g_q4c.state = 1;
    fprintf(stderr, "q4c: enabled cubin=%zu bytes\n", bytes);
    return 1;
}

#define Q4C_READY (g_q4c.state == 1)

// EXL3 decode GEMV, M=1 (mirrors exl3_gemv_m1.cu's core-choice rule).
extern "C" int inkwell_q4c_gemv_m1(const void* trel, const void* xh, void* t,
                                   int tk, int tn, int ka, int halfk, int nky,
                                   void* stream) {
    if (!Q4C_READY) return 0;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int tkc = (tk + nky - 1) / nky;
    const int kk = ka * 2 + halfk;
    if (4LL * tkc * 16 * 4 <= 48 * 1024
        && (tn >= 192 || (kk >= 10 && tn >= 144))) {
        void* kp[7] = {&trel, &xh, &t, &tk, &tn, &ka, &halfk};
        const dim3 grid(static_cast<unsigned>(tn + 7) / 8, static_cast<unsigned>(nky));
        return cuLaunchKernel(g_q4c.gemv_m1_s, grid.x, grid.y, 1, 256, 1, 1,
                              static_cast<size_t>(tkc) * 64, (CUstream)st, kp, nullptr)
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
    if (!Q4C_READY || nm < 2 || nm > 4) return 0;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int i = nm - 2;
    const int tkc = (tk + nky - 1) / nky;
    if (4LL * tkc * 16 * 4 <= 48 * 1024 && tn >= 64) {
        void* kp[7] = {&trel, &xh, &t, &tk, &tn, &ka, &halfk};
        const dim3 grid(static_cast<unsigned>(tn + 7) / 8, static_cast<unsigned>(nky));
        return cuLaunchKernel(g_q4c.gemv_mb_s[i], grid.x, grid.y, 1, 256, 1, 1,
                              static_cast<size_t>(nm) * tkc * 64, (CUstream)st, kp, nullptr)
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
    if (!Q4C_READY || np < 1 || np > 4) return 0;
    const dim3 grid(static_cast<unsigned>(n_items), 2);
    void* kp[21] = {&bank, &slot_bytes, &item_slot, &item_pairs, &item_np, &seg,
                    &x, &gu, &xh, &rows, &n_use, &k, &n, &ka, &halfk,
                    &ogt, &ogs, &ogv, &out, &ous, &ouv};
    return cuLaunchKernel(g_q4c.moe_gu[np - 1], grid.x, grid.y, 1, 256, 1, 1,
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
    if (!Q4C_READY || np < 1 || np > 4) return 0;
    const dim3 grid(static_cast<unsigned>(n_items),
                    static_cast<unsigned>(n >> 7));
    void* kp[17] = {&bank, &slot_bytes, &item_slot, &item_pairs, &item_np, &seg,
                    &act, &dn, &rows, &n_use, &k, &n, &ka, &halfk, &ot, &os, &ov};
    return cuLaunchKernel(g_q4c.moe_dn[np - 1], grid.x, grid.y, 1, 256, 1, 1,
                          static_cast<size_t>(np) * k * 4, (CUstream)stream, kp, nullptr)
               == CUDA_SUCCESS ? 1 : 0;
}

// hc batched f16 GEMV (mirrors elementwise.cu's inkwell_gemv_f16_b).
extern "C" int inkwell_q4c_gemv_f16_b(const void* w, const float* x, float* y,
                                      int m, int n, int k, void* stream) {
    if (!Q4C_READY) return 0;
    const dim3 grid(static_cast<unsigned>((n + 7) / 8), static_cast<unsigned>((m + 3) / 4));
    void* kp[6] = {&w, &x, &y, &m, &n, &k};
    return cuLaunchKernel(g_q4c.f16, grid.x, grid.y, 1, 256, 1, 1, 0, (CUstream)stream, kp, nullptr)
               == CUDA_SUCCESS ? 1 : 0;
}

// Prefill hadamard in/out (mirrors exl3_prefill.cu's launchers).
extern "C" int inkwell_q4c_had_in_pf(const void* x, const void* suh, void* xh,
                                     int m, int k, void* stream) {
    if (!Q4C_READY) return 0;
    const dim3 grid(static_cast<unsigned>(k / 128), static_cast<unsigned>(m));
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
