// V0.2 auxiliary nvcc module: decode mix + rmsnorm_mul3 kernels whose nvcc
// codegen runs ~2x faster than the clang-built runtime-linked copies on
// sm_61. Kept separate from the CH2 nopless patched module because the
// patcher's CuAssembler cannot parse the enlarged cubin; this module is
// loaded unpatched and is fail-closed (callers fall back to the
// runtime-linked kernels when it is absent).
//
// Entry points: inkwell_aux_init, inkwell_mix_launch,
// inkwell_mix_dev_launch, inkwell_rmsnorm_mul3_launch.

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define DF_MIX_NPL 72
#define DF_MIX_MAX_ROWS 9

struct InkMixPtrs {
    const float* p[DF_MIX_MAX_ROWS + 1];
};

// master verbatim (decode_fuse.cuh): Inkling-2-Mini H=2304 variant, query
// strip in shared memory, row strip streamed twice.
__global__ void __launch_bounds__(256) inkwell_mix_fused_ptrs_h2304(InkMixPtrs rows,
        const float* __restrict__ q, float* __restrict__ out,
        int embd, int nrows, float scale) {
    __shared__ float s_q[2304];
    __shared__ float s_rms[64];
    __shared__ float s_p[64];
    const int qc = blockIdx.y;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int i = threadIdx.x; i < embd; i += (int)blockDim.x)
        s_q[i] = q[(size_t)qc * embd + i];
    __syncthreads();
    for (int j = w; j < nrows; j += nw) {
        const float* col = rows.p[j];
        float c[DF_MIX_NPL];
#pragma unroll
        for (int t = 0; t < DF_MIX_NPL; ++t) c[t] = col[lane + 32 * t];
        float ss = 0.f;
#pragma unroll
        for (int t = 0; t < DF_MIX_NPL; ++t) ss += c[t] * c[t];
        for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(~0u, ss, m);
        const float rms = sqrtf(ss / (float)embd + 1e-6f);
        float dp = 0.f;
#pragma unroll
        for (int t = 0; t < DF_MIX_NPL; ++t) dp += c[t] / rms * s_q[lane + 32 * t];
        for (int m = 16; m; m >>= 1) dp += __shfl_xor_sync(~0u, dp, m);
        if (lane == 0) { s_rms[j] = rms; s_p[j] = dp; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = -INFINITY;
        for (int j = 0; j < nrows; ++j) { s_p[j] *= scale; mx = fmaxf(mx, s_p[j]); }
        float d = 0.f;
        for (int j = 0; j < nrows; ++j) { s_p[j] = expf(s_p[j] - mx); d += s_p[j]; }
        for (int j = 0; j < nrows; ++j) s_p[j] /= d;
    }
    __syncthreads();
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < embd; e += (int)gridDim.x * (int)blockDim.x) {
        float a = 0.f;
        for (int j0 = 0; j0 < nrows; j0 += 8) {
            float v[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) v[u] = (j0 + u < nrows) ? rows.p[j0 + u][e] : 0.f;
#pragma unroll
            for (int u = 0; u < 8; ++u) if (j0 + u < nrows) a += v[u] / s_rms[j0 + u] * s_p[j0 + u];
        }
        out[(size_t)qc * embd + e] = a;
    }
}

// Graph-capture variant: row pointer table + live row count come from
// device memory the host refreshes per visit. Row pointers are staged in
// shared memory once per block (the output loop touches every pointer per
// element; repeated global indirections dominate otherwise).
__global__ void __launch_bounds__(256) inkwell_mix_fused_ptrs_h2304_dev(
        const float* const* __restrict__ rows_dev, const int* __restrict__ nrows_dev,
        const float* __restrict__ q, float* __restrict__ out,
        int embd, float scale) {
    __shared__ float s_q[2304];
    __shared__ float s_rms[64];
    __shared__ float s_p[64];
    __shared__ const float* s_rows[DF_MIX_MAX_ROWS];
    for (int j = threadIdx.x; j < DF_MIX_MAX_ROWS; j += (int)blockDim.x)
        s_rows[j] = rows_dev[j];
    __syncthreads();
    const int nrows = min(*nrows_dev, DF_MIX_MAX_ROWS);
    const int qc = blockIdx.y;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int i = threadIdx.x; i < embd; i += (int)blockDim.x)
        s_q[i] = q[(size_t)qc * embd + i];
    __syncthreads();
    for (int j = w; j < nrows; j += nw) {
        const float* col = s_rows[j];
        float c[DF_MIX_NPL];
#pragma unroll
        for (int t = 0; t < DF_MIX_NPL; ++t) c[t] = col[lane + 32 * t];
        float ss = 0.f;
#pragma unroll
        for (int t = 0; t < DF_MIX_NPL; ++t) ss += c[t] * c[t];
        for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(~0u, ss, m);
        const float rms = sqrtf(ss / (float)embd + 1e-6f);
        float dp = 0.f;
#pragma unroll
        for (int t = 0; t < DF_MIX_NPL; ++t) dp += c[t] / rms * s_q[lane + 32 * t];
        for (int m = 16; m; m >>= 1) dp += __shfl_xor_sync(~0u, dp, m);
        if (lane == 0) { s_rms[j] = rms; s_p[j] = dp; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = -INFINITY;
        for (int j = 0; j < nrows; ++j) { s_p[j] *= scale; mx = fmaxf(mx, s_p[j]); }
        float d = 0.f;
        for (int j = 0; j < nrows; ++j) { s_p[j] = expf(s_p[j] - mx); d += s_p[j]; }
        for (int j = 0; j < nrows; ++j) s_p[j] /= d;
    }
    __syncthreads();
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < embd; e += (int)gridDim.x * (int)blockDim.x) {
        float a = 0.f;
        for (int j0 = 0; j0 < nrows; j0 += 8) {
            float v[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) v[u] = (j0 + u < nrows) ? s_rows[j0 + u][e] : 0.f;
#pragma unroll
            for (int u = 0; u < 8; ++u) if (j0 + u < nrows) a += v[u] / s_rms[j0 + u] * s_p[j0 + u];
        }
        out[(size_t)qc * embd + e] = a;
    }
}

struct InkRms3Ptrs {
    const float* x[3];
    const float* w[3];
    float* o[3];
};

// master verbatim (decode_fuse.cuh): three RMS-norm+multiply rows, n=2304.
__global__ void __launch_bounds__(1024) inkwell_rmsnorm_mul3_h2304(InkRms3Ptrs p,
        int n, float eps) {
    __shared__ float s_sum[32];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const int n4 = n >> 2;
    const float4* x4 = (const float4*)p.x[row];
    const float4* w4 = (const float4*)p.w[row];
    float4 xs = make_float4(0.f, 0.f, 0.f, 0.f);
    float tmp = 0.f;
    if (tid < n4) {
        xs = x4[tid];
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) tmp += __shfl_xor_sync(~0u, tmp, off);
    if (lane == 0) s_sum[wid] = tmp;
    __syncthreads();
    tmp = 0.f;
    if (lane < 32) tmp = s_sum[lane];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) tmp += __shfl_xor_sync(~0u, tmp, off);
    const float scale = rsqrtf(tmp / (float)n + eps);
    if (tid < n4) {
        float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
        const float4 m = w4[tid];
        r.x *= m.x;
        r.y *= m.y;
        r.z *= m.z;
        r.w *= m.w;
        ((float4*)p.o[row])[tid] = r;
    }
}

// ---- module runtime ----

extern "C" {
extern const unsigned char ink_ch2aux_cubin_start[];
extern const unsigned char ink_ch2aux_cubin_end[];
}

struct AuxState {
    CUmodule mod = nullptr;
    CUfunction mix = nullptr;
    CUfunction mix_dev = nullptr;
    CUfunction rms3 = nullptr;
    int state = 0;   // 0 uninitialised, 1 enabled, 2 unavailable
};
static AuxState g_aux;

extern "C" int inkwell_aux_init() {
    if (g_aux.state) return g_aux.state == 1;
    g_aux.state = 2;
    if (getenv("INKWELL_NO_AUX_CUBIN")) return 0;
    const size_t bytes = (size_t)(ink_ch2aux_cubin_end - ink_ch2aux_cubin_start);
    if (bytes == 0) return 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess
        || prop.major < 6 || (prop.major == 6 && prop.minor < 1)) return 0;
    cudaFree(0);
    cuInit(0);
    CUresult r = cuModuleLoadData(&g_aux.mod, (const void*)ink_ch2aux_cubin_start);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "ch2aux: disabled: cuModuleLoadData error %d\n", (int)r);
        return 0;
    }
    bool ok = true;
    ok &= cuModuleGetFunction(&g_aux.mix, g_aux.mod,
        "_Z28inkwell_mix_fused_ptrs_h230410InkMixPtrsPKfPfiif") == CUDA_SUCCESS;
    ok &= cuModuleGetFunction(&g_aux.mix_dev, g_aux.mod,
        "_Z32inkwell_mix_fused_ptrs_h2304_devPKPKfPKiS0_Pfif") == CUDA_SUCCESS;
    ok &= cuModuleGetFunction(&g_aux.rms3, g_aux.mod,
        "_Z26inkwell_rmsnorm_mul3_h230411InkRms3Ptrsif") == CUDA_SUCCESS;
    if (!ok) {
        fprintf(stderr, "ch2aux: disabled: cuModuleGetFunction failed\n");
        cuModuleUnload(g_aux.mod);
        g_aux.mod = nullptr;
        return 0;
    }
    g_aux.state = 1;
    fprintf(stderr, "ch2aux: enabled cubin=%zu bytes\n", bytes);
    return 1;
}

// Decode mix through the module. `rows` points at the caller's InkMixPtrs
// value (the kernel takes it by value). Returns 1 when launched, 0 to fall
// back to the runtime-linked kernel.
extern "C" int inkwell_mix_launch(const void* rows, const float* q, float* out,
                                  int embd, int nrows, float scale,
                                  unsigned int xb, unsigned int qcols, void* stream) {
    if (g_aux.state != 1 || g_aux.mix == nullptr) return 0;
    // rows already points at the caller's InkMixPtrs value; the driver
    // copies the struct bytes from it (kernelParams[0] must be the value
    // address, not the address of this pointer variable)
    void* kp[6] = {const_cast<void*>(rows), &q, &out, &embd, &nrows, &scale};
    const CUresult r = cuLaunchKernel(g_aux.mix, xb, qcols, 1, 256, 1, 1,
                                      0, (CUstream)stream, kp, nullptr);
    return r == CUDA_SUCCESS ? 1 : 0;
}

// Decode mix, device row-table variant (graph capture). Returns 1/0.
extern "C" int inkwell_mix_dev_launch(const float* const* rows_dev, const int* nrows_dev,
                                      const float* q, float* out,
                                      int embd, float scale,
                                      unsigned int xb, unsigned int qcols, void* stream) {
    if (g_aux.state != 1 || g_aux.mix_dev == nullptr) return 0;
    void* kp[6] = {&rows_dev, &nrows_dev, &q, &out, &embd, &scale};
    const CUresult r = cuLaunchKernel(g_aux.mix_dev, xb, qcols, 1, 256, 1, 1,
                                      0, (CUstream)stream, kp, nullptr);
    return r == CUDA_SUCCESS ? 1 : 0;
}

// Three-row RMS-norm+multiply through the module. Returns 1/0.
extern "C" int inkwell_rmsnorm_mul3_launch(const float* const* xs, const float* const* ws,
                                           float* const* outs, int rows, int n, float eps, void* stream) {
    if (g_aux.state != 1 || g_aux.rms3 == nullptr) return 0;
    InkRms3Ptrs p{};
    for (int i = 0; i < rows; ++i) { p.x[i] = xs[i]; p.w[i] = ws[i]; p.o[i] = outs[i]; }
    void* kp[3] = {&p, &n, &eps};
    const CUresult r = cuLaunchKernel(g_aux.rms3, rows, 1, 1, 1024, 1, 1,
                                      0, (CUstream)stream, kp, nullptr);
    return r == CUDA_SUCCESS ? 1 : 0;
}
