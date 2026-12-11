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

// mixed[r][i] = inv_hc * sum_s xn[r][s][i] * sigmoid(gate[r][s][i]).
__global__ void q4_hc_pre_kernel(const float* __restrict__ xn, const float* __restrict__ gate,
                                 float* __restrict__ mixed, int rows, int n, int hc,
                                 float inv_hc) {
    const int total = rows * n;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < total; t += blockDim.x * gridDim.x) {
        const int r = t / n;
        const int i = t - r * n;
        const float* xb = xn + (long long)r * hc * n;
        const float* gb = gate + (long long)r * hc * n;
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) {
            acc += xb[s * n + i] * q4_sigmoid(gb[s * n + i]);
        }
        mixed[(long long)r * n + i] = acc * inv_hc;
    }
}

// In-place `x[r][i] = silu(x[r][i] * inv_hc)` over the low-rank rows only: the
// `hc` inject rows of the same GEMV output stay raw, since `hc_post` scales them.
__global__ void q4_hc_pre_act_kernel(float* __restrict__ x, int rows, int stride, int n,
                                    float inv_hc) {
    const int total = rows * n;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < total; t += blockDim.x * gridDim.x) {
        const int r = t / n;
        const int i = t - r * n;
        float* p = &x[(long long)r * stride + i];
        const float v = *p * inv_hc;
        *p = v / (1.0f + expf(-v));
    }
}

// res[r][s][i] += block[r][i] * 2*sigmoid(inject[r][s] * inv_hc).
__global__ void q4_hc_post_kernel(float* __restrict__ res, const float* __restrict__ block,
                                 const float* __restrict__ inject, int rows, int n, int hc,
                                 float inv_hc) {
    const int total = rows * n;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < total; t += blockDim.x * gridDim.x) {
        const int r = t / n;
        const int i = t - r * n;
        const float b = block[(long long)r * n + i];
        float* rb = res + (long long)r * hc * n + i;
        const float* inj = inject + (long long)r * hc;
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
    const int total = rows * n;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < total; t += blockDim.x * gridDim.x) {
        const int r = t / n;
        const int i = t - r * n;
        const float b = block[(long long)r * n + i];
        float* rb = res + (long long)r * hc * n + i;
        const float* wr = w + (long long)r * hc;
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

static int q4_blocks(int n, int threads) { return (n + threads - 1) / threads; }

extern "C" {

void inkwell_qwen4_hc_pre(const float* xn, const float* gate, float* mixed, int rows, int n,
                          int hc, float inv_hc, void* stream) {
    if (xn == nullptr || gate == nullptr || mixed == nullptr || rows <= 0 || n <= 0 || hc <= 0) {
        return;
    }
    const int total = rows * n;
    q4_hc_pre_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(xn, gate, mixed, rows,
                                                                          n, hc, inv_hc);
}

void inkwell_qwen4_hc_pre_act(float* x, int rows, int stride, int n, float inv_hc, void* stream) {
    if (x == nullptr || rows <= 0 || n <= 0 || stride < n) {
        return;
    }
    const int total = rows * n;
    q4_hc_pre_act_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(x, rows, stride, n,
                                                                              inv_hc);
}

void inkwell_qwen4_hc_post(float* res, const float* block, const float* inject, int rows, int n,
                           int hc, float inv_hc, void* stream) {
    if (res == nullptr || block == nullptr || inject == nullptr || rows <= 0 || n <= 0 || hc <= 0) {
        return;
    }
    const int total = rows * n;
    q4_hc_post_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(res, block, inject,
                                                                           rows, n, hc, inv_hc);
}

void inkwell_qwen4_hc_post_w(float* res, const float* block, const float* w, int rows, int n,
                             int hc, void* stream) {
    if (res == nullptr || block == nullptr || w == nullptr || rows <= 0 || n <= 0 || hc <= 0) {
        return;
    }
    const int total = rows * n;
    q4_hc_post_w_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(res, block, w, rows,
                                                                             n, hc);
}

void inkwell_qwen4_grouped_norm(const float* x, const float* w, float* y, int rows, int streams,
                                int n, float eps, int par, void* stream) {
    if (x == nullptr || w == nullptr || y == nullptr || rows <= 0 || streams <= 0 || n <= 0 ||
        n > kQwen4NormMaxN) {
        return;
    }
    const size_t smem = (size_t)n * sizeof(float);
    if (par != 0) {
        q4_grouped_norm_kernel<true><<<rows, 128, smem, (cudaStream_t)stream>>>(x, w, y, streams, n,
                                                                              eps);
    } else {
        q4_grouped_norm_kernel<false><<<rows, 256, smem, (cudaStream_t)stream>>>(x, w, y, streams,
                                                                               n, eps);
    }
}

}  // extern "C"
