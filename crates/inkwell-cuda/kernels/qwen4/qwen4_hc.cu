// Qwen4 Hyper-Connections (HCx4) mixing kernels. Ported from Prometheus
// kernels/cuda/qwen4_hc.cu and the row-batched epilogues of prefill_rows.cu.
//
// The residual stream is `hc` (4) parallel copies of the model width, so every
// block input is produced by mixing the streams and every block output is
// scattered back onto them with its own per-stream weight:
//
//   xn[s][e]  = rmsnorm_e(x[s][e]) * gamma[s][e]        inkwell_qwen4_grouped_norm
//   lo, inj   = (W_down_inject @ xn_flat) / hc           (EXL3 GEMV)
//   lo        = silu(lo[..rank])                         inkwell_qwen4_hc_pre_act
//   gate      = W_up @ lo                                (EXL3 GEMV)
//   mixed[e]  = mean_s xn[s][e] * sigmoid(gate[s][e])    inkwell_qwen4_hc_pre
//   block     = the layer's own output                    (per layer)
//   res[s][e] += block[e] * 2*sigmoid(inj[s]/hc)          inkwell_qwen4_hc_post
//
// Everything here is elementwise, so these are launch-latency bound, and each
// takes `rows` (M = 1..4) so a verify batch is one launch per epilogue.

#include "qwen4.h"
#include "qwen4_common.cuh"
#include <cstdint>
#include <cstdlib>

// mixed[r][i] = inv_hc * sum_s xn[r][s][i] * sigmoid(gate[r][s][i]).
__global__ void q4_hc_pre_kernel(const float* __restrict__ xn, const float* __restrict__ gate,
                                 float* __restrict__ mixed, int rows, int n, int hc,
                                 float inv_hc) {
    const long long total = static_cast<long long>(rows) * n;
    for (long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         t < total; t += static_cast<long long>(blockDim.x) * gridDim.x) {
        const long long r = t / n;
        const long long i = t - r * n;
        const float* xb = xn + r * hc * n;
        const float* gb = gate + r * hc * n;
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) {
            acc += xb[static_cast<long long>(s) * n + i] * q4_sigmoid(gb[static_cast<long long>(s) * n + i]);
        }
        mixed[r * n + i] = acc * inv_hc;
    }
}

// In-place `x[r][i] = silu(x[r][i] * inv_hc)` over the low-rank rows only: the
// `hc` inject rows of the same GEMV output stay raw, since `hc_post` scales them.
__global__ void q4_hc_pre_act_kernel(float* __restrict__ x, int rows, int stride, int n,
                                    float inv_hc) {
    const long long total = static_cast<long long>(rows) * n;
    for (long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         t < total; t += static_cast<long long>(blockDim.x) * gridDim.x) {
        const long long r = t / n;
        const long long i = t - r * n;
        float* p = &x[r * stride + i];
        const float v = *p * inv_hc;
        *p = v / (1.0f + expf(-v));
    }
}

// res[r][s][i] += block[r][i] * 2*sigmoid(inject[r][s] * inv_hc).
__global__ void q4_hc_post_kernel(float* __restrict__ res, const float* __restrict__ block,
                                 const float* __restrict__ inject, int rows, int n, int hc,
                                 float inv_hc) {
    const long long total = static_cast<long long>(rows) * n;
    for (long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         t < total; t += static_cast<long long>(blockDim.x) * gridDim.x) {
        const long long r = t / n;
        const long long i = t - r * n;
        const float b = block[r * n + i];
        float* rb = res + r * hc * n + i;
        const float* inj = inject + r * hc;
        for (int s = 0; s < hc; ++s) {
            const float w = 2.0f * q4_sigmoid(inj[s] * inv_hc);
            // `-ffp-contract=fast` would fuse this into an fma; the host's
            // `hc_combine` multiplies and then adds, so the two stay separate.
            rb[(long long)s * n] = __fadd_rn(rb[(long long)s * n], __fmul_rn(b, w));
        }
    }
}

// The same add with the per-stream weights already formed: CUDA's `expf` and
// glibc's differ by a ulp on ~12% of inputs, so a caller that can compute
// `2*sigmoid(inject/hc)` host-side should.
__global__ void q4_hc_post_w_kernel(float* __restrict__ res, const float* __restrict__ block,
                                   const float* __restrict__ w, int rows, int n, int hc) {
    const long long total = static_cast<long long>(rows) * n;
    for (long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         t < total; t += static_cast<long long>(blockDim.x) * gridDim.x) {
        const long long r = t / n;
        const long long i = t - r * n;
        const float b = block[r * n + i];
        float* rb = res + r * hc * n + i;
        const float* wr = w + r * hc;
        for (int s = 0; s < hc; ++s) {
            rb[(long long)s * n] = __fadd_rn(rb[(long long)s * n], __fmul_rn(b, wr[s]));
        }
    }
}

// The widest row the smem-staged norm can hold in one block (8 KiB at 2048).
constexpr int kQwen4NormMaxN = 2048;

// y[r][i] = ((x[r][i] as f64) * inv) as f32 * w[(r % streams)][i], with `inv`
// from an ordered f64 chain: `1 / sqrt(sum(x^2) / n + eps)`.
//
// `PAR` spreads the sum over the block (strided f64 partials, thread 0 combines
// ascending) because a single thread has no memory-level parallelism; it rounds
// differently from the serial chain, which is why the residual stream keeps the
// serial arm. The gamma multiply is a separate f32 rounding in both.
template <bool PAR>
__global__ void q4_grouped_norm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                      float* __restrict__ y, int streams, int n, float eps) {
    extern __shared__ float sh[];
    __shared__ double part[256];
    __shared__ double inv_sh;
    const int r = blockIdx.x;
    if (n > kQwen4NormMaxN) {
        return;
    }
    const float* xr = x + (long long)r * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sh[i] = xr[i];
    }
    __syncthreads();
    if (PAR) {
        double acc = 0.0;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const double v = (double)sh[i];
            acc = q4_dfma(v, v, acc);
        }
        part[threadIdx.x] = acc;
        __syncthreads();
        if (threadIdx.x == 0) {
            double acc2 = 0.0;
            for (int t = 0; t < (int)blockDim.x; ++t) {
                acc2 = q4_dadd(acc2, part[t]);
            }
            const double s = q4_dadd(q4_ddiv(acc2, (double)n), (double)eps);
            inv_sh = q4_ddiv(1.0, q4_dsqrt(s));
        }
    } else if (threadIdx.x == 0) {
        double acc = 0.0;
        for (int i = 0; i < n; ++i) {
            const double v = (double)sh[i];
            acc = q4_dfma(v, v, acc);
        }
        const double s = q4_dadd(q4_ddiv(acc, (double)n), (double)eps);
        inv_sh = q4_ddiv(1.0, q4_dsqrt(s));
    }
    __syncthreads();
    const double inv = inv_sh;
    float* yr = y + (long long)r * n;
    const float* wr = w + (long long)(r % streams) * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float t = (float)q4_dmul((double)sh[i], inv);
        yr[i] = __fmul_rn(t, wr[i]);
    }
}

// One CTA owns a contiguous part of one token row.
template <bool POST>
__global__ void q4_hc_wide_kernel(const float4* __restrict__ x,
    const float* __restrict__ gate, float4* __restrict__ y, int stride, float inv_hc) {
    __shared__ float weights[4];
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (POST) {
        if (threadIdx.x < 4) {
            weights[threadIdx.x] = 2.0f * q4_sigmoid(gate[(long long)r * 4 + threadIdx.x] * inv_hc);
        }
        __syncthreads();
        if (i >= stride) return;
        const float4 b = x[(long long)r * stride + i];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float4& dst = y[((long long)r * 4 + s) * stride + i];
            const float w = weights[s];
            const float4 v = dst;
            dst = make_float4(__fadd_rn(v.x, __fmul_rn(b.x, w)),
                              __fadd_rn(v.y, __fmul_rn(b.y, w)),
                              __fadd_rn(v.z, __fmul_rn(b.z, w)),
                              __fadd_rn(v.w, __fmul_rn(b.w, w)));
        }
    } else {
        if (i >= stride) return;
        const float4* g = reinterpret_cast<const float4*>(gate);
        float4 acc = make_float4(0, 0, 0, 0);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const long long at = ((long long)r * 4 + s) * stride + i;
            const float4 v = x[at], a = g[at];
            acc.x += v.x * q4_sigmoid(a.x);
            acc.y += v.y * q4_sigmoid(a.y);
            acc.z += v.z * q4_sigmoid(a.z);
            acc.w += v.w * q4_sigmoid(a.w);
        }
        y[(long long)r * stride + i] =
            make_float4(acc.x * inv_hc, acc.y * inv_hc, acc.z * inv_hc, acc.w * inv_hc);
    }
}

__global__ void q4_grouped_norm_f32_kernel(const float4* x, const float4* w,
    float4* y, int streams, int n, float eps) {
    __shared__ float partial[4], inv;
    const int r = blockIdx.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float4* xr = x + (long long)r * n;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float4 v = xr[i];
        acc = fmaf(v.x, v.x, acc);
        acc = fmaf(v.y, v.y, acc);
        acc = fmaf(v.z, v.z, acc);
        acc = fmaf(v.w, v.w, acc);
    }
    for (int bit = 16; bit > 0; bit >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, bit);
    if (lane == 0) partial[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        acc = lane < 4 ? partial[lane] : 0.0f;
        for (int bit = 16; bit > 0; bit >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, bit);
        if (lane == 0) inv = 1.0f / sqrtf(acc / (float)(4 * n) + eps);
    }
    __syncthreads();
    const float4* wr = w + (long long)(r % streams) * n;
    float4* yr = y + (long long)r * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float4 v = xr[i], g = wr[i];
        yr[i] = make_float4((v.x * inv) * g.x, (v.y * inv) * g.y,
                            (v.z * inv) * g.z, (v.w * inv) * g.w);
    }
}

static bool q4_aligned16(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & 15) == 0;
}

static int q4_blocks(int n, int threads) { return (n + threads - 1) / threads; }

extern "C" {

void inkwell_qwen4_hc_pre(const float* xn, const float* gate, float* mixed, int rows, int n,
                          int hc, float inv_hc, void* stream) {
    if (xn == nullptr || gate == nullptr || mixed == nullptr || rows <= 0 || n <= 0 || hc <= 0) {
        return;
    }
    const long long total = static_cast<long long>(rows) * n;
    if (rows >= 1 && rows <= 65535 && hc == 4 && n % 4 == 0 &&
        q4_aligned16(xn) && q4_aligned16(gate) && q4_aligned16(mixed)) {
        q4_hc_wide_kernel<false><<<dim3(q4_blocks(n / 4, 128), rows), 128, 0, (cudaStream_t)stream>>>(
            reinterpret_cast<const float4*>(xn), gate, reinterpret_cast<float4*>(mixed), n / 4, inv_hc);
        return;
    }
    q4_hc_pre_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(xn, gate, mixed, rows,
                                                                          n, hc, inv_hc);
}

void inkwell_qwen4_hc_pre_act(float* x, int rows, int stride, int n, float inv_hc, void* stream) {
    if (x == nullptr || rows <= 0 || n <= 0 || stride < n) {
        return;
    }
    const long long total = static_cast<long long>(rows) * n;
    q4_hc_pre_act_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(x, rows, stride, n,
                                                                              inv_hc);
}

void inkwell_qwen4_hc_post(float* res, const float* block, const float* inject, int rows, int n,
                           int hc, float inv_hc, void* stream) {
    if (res == nullptr || block == nullptr || inject == nullptr || rows <= 0 || n <= 0 || hc <= 0) {
        return;
    }
    const long long total = static_cast<long long>(rows) * n;
    if (rows >= 1 && rows <= 65535 && hc == 4 && n % 4 == 0 &&
        q4_aligned16(res) && q4_aligned16(block)) {
        q4_hc_wide_kernel<true><<<dim3(q4_blocks(n / 4, 128), rows), 128, 0, (cudaStream_t)stream>>>(
            reinterpret_cast<const float4*>(block), inject, reinterpret_cast<float4*>(res), n / 4, inv_hc);
        return;
    }
    q4_hc_post_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(res, block, inject,
                                                                           rows, n, hc, inv_hc);
}

void inkwell_qwen4_hc_post_w(float* res, const float* block, const float* w, int rows, int n,
                             int hc, void* stream) {
    if (res == nullptr || block == nullptr || w == nullptr || rows <= 0 || n <= 0 || hc <= 0) {
        return;
    }
    const long long total = static_cast<long long>(rows) * n;
    q4_hc_post_w_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(res, block, w, rows,
                                                                             n, hc);
}

void inkwell_qwen4_grouped_norm(const float* x, const float* w, float* y, int rows, int streams,
                                int n, float eps, int par, void* stream) {
    if (x == nullptr || w == nullptr || y == nullptr || rows <= 0 || streams <= 0 || n <= 0 ||
        n > kQwen4NormMaxN) {
        return;
    }
    const size_t smem = (size_t)n * sizeof(float);
    if ((par & 3) == 3 && streams == 4 && n % 4 == 0 &&
        q4_aligned16(x) && q4_aligned16(w) && q4_aligned16(y)) {
        q4_grouped_norm_f32_kernel<<<rows, 128, 0, (cudaStream_t)stream>>>(
            reinterpret_cast<const float4*>(x), reinterpret_cast<const float4*>(w),
            reinterpret_cast<float4*>(y), streams, n / 4, eps);
        return;
    }
    if ((par & 1) != 0) {
        q4_grouped_norm_kernel<true><<<rows, 128, smem, (cudaStream_t)stream>>>(x, w, y, streams, n,
                                                                              eps);
    } else {
        q4_grouped_norm_kernel<false><<<rows, 256, smem, (cudaStream_t)stream>>>(x, w, y, streams,
                                                                               n, eps);
    }
}

}  // extern "C"
