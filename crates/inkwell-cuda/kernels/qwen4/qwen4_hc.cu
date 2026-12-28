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

// One CTA owns a contiguous float4 slice of one token row. No shared memory
// and no __syncthreads() in either arm; all reads issue up front for MLP.
template <bool POST>
__global__ void q4_hc_wide_kernel(const float4* __restrict__ x,
                                  const float* __restrict__ gate,
                                  float4* __restrict__ y, int stride, float inv_hc) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stride) return;
    if (POST) {
        const float4 b = x[(long long)r * stride + i];
        float4* rb = y + (long long)r * 4 * stride + i;
        const float4 v0 = rb[0];
        const float4 v1 = rb[stride];
        const float4 v2 = rb[2 * stride];
        const float4 v3 = rb[3 * stride];
        const float* inj = gate + (long long)r * 4;
        const float w0 = 2.0f * q4_sigmoid(__ldg(inj + 0) * inv_hc);
        const float w1 = 2.0f * q4_sigmoid(__ldg(inj + 1) * inv_hc);
        const float w2 = 2.0f * q4_sigmoid(__ldg(inj + 2) * inv_hc);
        const float w3 = 2.0f * q4_sigmoid(__ldg(inj + 3) * inv_hc);
        rb[0] = make_float4(__fadd_rn(v0.x, __fmul_rn(b.x, w0)),
                            __fadd_rn(v0.y, __fmul_rn(b.y, w0)),
                            __fadd_rn(v0.z, __fmul_rn(b.z, w0)),
                            __fadd_rn(v0.w, __fmul_rn(b.w, w0)));
        rb[stride] = make_float4(__fadd_rn(v1.x, __fmul_rn(b.x, w1)),
                                 __fadd_rn(v1.y, __fmul_rn(b.y, w1)),
                                 __fadd_rn(v1.z, __fmul_rn(b.z, w1)),
                                 __fadd_rn(v1.w, __fmul_rn(b.w, w1)));
        rb[2 * stride] = make_float4(__fadd_rn(v2.x, __fmul_rn(b.x, w2)),
                                     __fadd_rn(v2.y, __fmul_rn(b.y, w2)),
                                     __fadd_rn(v2.z, __fmul_rn(b.z, w2)),
                                     __fadd_rn(v2.w, __fmul_rn(b.w, w2)));
        rb[3 * stride] = make_float4(__fadd_rn(v3.x, __fmul_rn(b.x, w3)),
                                     __fadd_rn(v3.y, __fmul_rn(b.y, w3)),
                                     __fadd_rn(v3.z, __fmul_rn(b.z, w3)),
                                     __fadd_rn(v3.w, __fmul_rn(b.w, w3)));
    } else {
        const float4* __restrict__ g = reinterpret_cast<const float4*>(gate);
        const long long base = (long long)r * 4 * stride + i;
        const float4 v0 = x[base];
        const float4 a0 = g[base];
        const float4 v1 = x[base + stride];
        const float4 a1 = g[base + stride];
        const float4 v2 = x[base + 2 * stride];
        const float4 a2 = g[base + 2 * stride];
        const float4 v3 = x[base + 3 * stride];
        const float4 a3 = g[base + 3 * stride];
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        acc.x += v0.x * q4_sigmoid(a0.x);
        acc.y += v0.y * q4_sigmoid(a0.y);
        acc.z += v0.z * q4_sigmoid(a0.z);
        acc.w += v0.w * q4_sigmoid(a0.w);
        acc.x += v1.x * q4_sigmoid(a1.x);
        acc.y += v1.y * q4_sigmoid(a1.y);
        acc.z += v1.z * q4_sigmoid(a1.z);
        acc.w += v1.w * q4_sigmoid(a1.w);
        acc.x += v2.x * q4_sigmoid(a2.x);
        acc.y += v2.y * q4_sigmoid(a2.y);
        acc.z += v2.z * q4_sigmoid(a2.z);
        acc.w += v2.w * q4_sigmoid(a2.w);
        acc.x += v3.x * q4_sigmoid(a3.x);
        acc.y += v3.y * q4_sigmoid(a3.y);
        acc.z += v3.z * q4_sigmoid(a3.z);
        acc.w += v3.w * q4_sigmoid(a3.w);
        y[(long long)r * stride + i] =
            make_float4(acc.x * inv_hc, acc.y * inv_hc, acc.z * inv_hc, acc.w * inv_hc);
    }
}

__global__ void q4_hc_post_w_f4_kernel(float4* __restrict__ res,
                                       const float4* __restrict__ block,
                                       const float* __restrict__ w, int stride) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stride) return;
    const float4 b = block[(long long)r * stride + i];
    float4* rb = res + (long long)r * 4 * stride + i;
    const float4 v0 = rb[0];
    const float4 v1 = rb[stride];
    const float4 v2 = rb[2 * stride];
    const float4 v3 = rb[3 * stride];
    const float* wr = w + (long long)r * 4;
    const float w0 = __ldg(wr + 0);
    const float w1 = __ldg(wr + 1);
    const float w2 = __ldg(wr + 2);
    const float w3 = __ldg(wr + 3);
    rb[0] = make_float4(__fadd_rn(v0.x, __fmul_rn(b.x, w0)),
                        __fadd_rn(v0.y, __fmul_rn(b.y, w0)),
                        __fadd_rn(v0.z, __fmul_rn(b.z, w0)),
                        __fadd_rn(v0.w, __fmul_rn(b.w, w0)));
    rb[stride] = make_float4(__fadd_rn(v1.x, __fmul_rn(b.x, w1)),
                             __fadd_rn(v1.y, __fmul_rn(b.y, w1)),
                             __fadd_rn(v1.z, __fmul_rn(b.z, w1)),
                             __fadd_rn(v1.w, __fmul_rn(b.w, w1)));
    rb[2 * stride] = make_float4(__fadd_rn(v2.x, __fmul_rn(b.x, w2)),
                                 __fadd_rn(v2.y, __fmul_rn(b.y, w2)),
                                 __fadd_rn(v2.z, __fmul_rn(b.z, w2)),
                                 __fadd_rn(v2.w, __fmul_rn(b.w, w2)));
    rb[3 * stride] = make_float4(__fadd_rn(v3.x, __fmul_rn(b.x, w3)),
                                 __fadd_rn(v3.y, __fmul_rn(b.y, w3)),
                                 __fadd_rn(v3.z, __fmul_rn(b.z, w3)),
                                 __fadd_rn(v3.w, __fmul_rn(b.w, w3)));
}

__global__ void q4_hc_pre_act_f4_kernel(float4* __restrict__ x, int rows, int stride4, int n4,
                                        float inv_hc) {
    const int total = rows * n4;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < total; t += blockDim.x * gridDim.x) {
        const int r = t / n4;
        const int i = t - r * n4;
        float4* p = x + (long long)r * stride4 + i;
        const float4 v = *p;
        const float vx = v.x * inv_hc;
        const float vy = v.y * inv_hc;
        const float vz = v.z * inv_hc;
        const float vw = v.w * inv_hc;
        *p = make_float4(vx / (1.0f + expf(-vx)), vy / (1.0f + expf(-vy)),
                         vz / (1.0f + expf(-vz)), vw / (1.0f + expf(-vw)));
    }
}

__global__ void q4_grouped_norm_f32_kernel(const float4* __restrict__ x,
                                           const float4* __restrict__ w,
                                           float4* __restrict__ y, int streams, int n,
                                           float eps) {
    __shared__ float partial[4], inv;
    const int r = blockIdx.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float4* xr = x + (long long)r * n;
    const float4* wr = w + (long long)(r % streams) * n;
    float4* yr = y + (long long)r * n;
    if (n == 512 && blockDim.x == 128) {
        // Model width (n_embd = 2048 -> 512 float4s, 128 threads -> 4 float4s/thread):
        // cache x in registers so it is read from global memory only once.
        const float4 v0 = xr[threadIdx.x];
        const float4 v1 = xr[threadIdx.x + 128];
        const float4 v2 = xr[threadIdx.x + 256];
        const float4 v3 = xr[threadIdx.x + 384];
        float acc = 0.0f;
        acc = fmaf(v0.x, v0.x, acc); acc = fmaf(v0.y, v0.y, acc);
        acc = fmaf(v0.z, v0.z, acc); acc = fmaf(v0.w, v0.w, acc);
        acc = fmaf(v1.x, v1.x, acc); acc = fmaf(v1.y, v1.y, acc);
        acc = fmaf(v1.z, v1.z, acc); acc = fmaf(v1.w, v1.w, acc);
        acc = fmaf(v2.x, v2.x, acc); acc = fmaf(v2.y, v2.y, acc);
        acc = fmaf(v2.z, v2.z, acc); acc = fmaf(v2.w, v2.w, acc);
        acc = fmaf(v3.x, v3.x, acc); acc = fmaf(v3.y, v3.y, acc);
        acc = fmaf(v3.z, v3.z, acc); acc = fmaf(v3.w, v3.w, acc);
        for (int bit = 16; bit > 0; bit >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, bit);
        if (lane == 0) partial[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            acc = lane < 4 ? partial[lane] : 0.0f;
            for (int bit = 16; bit > 0; bit >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, bit);
            if (lane == 0) inv = 1.0f / sqrtf(acc * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        const float s = inv;
        const float4 g0 = wr[threadIdx.x];
        const float4 g1 = wr[threadIdx.x + 128];
        const float4 g2 = wr[threadIdx.x + 256];
        const float4 g3 = wr[threadIdx.x + 384];
        yr[threadIdx.x]       = make_float4((v0.x * s) * g0.x, (v0.y * s) * g0.y,
                                            (v0.z * s) * g0.z, (v0.w * s) * g0.w);
        yr[threadIdx.x + 128] = make_float4((v1.x * s) * g1.x, (v1.y * s) * g1.y,
                                            (v1.z * s) * g1.z, (v1.w * s) * g1.w);
        yr[threadIdx.x + 256] = make_float4((v2.x * s) * g2.x, (v2.y * s) * g2.y,
                                            (v2.z * s) * g2.z, (v2.w * s) * g2.w);
        yr[threadIdx.x + 384] = make_float4((v3.x * s) * g3.x, (v3.y * s) * g3.y,
                                            (v3.z * s) * g3.z, (v3.w * s) * g3.w);
        return;
    }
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
    const int total = rows * n;
    if (rows > 4 && rows <= 65535 && hc == 4 && (n & 3) == 0 &&
        q4_aligned16(xn) && q4_aligned16(gate) && q4_aligned16(mixed)) {
        const int n4 = n >> 2;
        q4_hc_wide_kernel<false><<<dim3(q4_blocks(n4, 128), rows), 128, 0,
                                   (cudaStream_t)stream>>>(
            reinterpret_cast<const float4*>(xn), gate, reinterpret_cast<float4*>(mixed), n4,
            inv_hc);
        return;
    }
    q4_hc_pre_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(xn, gate, mixed, rows,
                                                                          n, hc, inv_hc);
}

void inkwell_qwen4_hc_pre_act(float* x, int rows, int stride, int n, float inv_hc, void* stream) {
    if (x == nullptr || rows <= 0 || n <= 0 || stride < n) {
        return;
    }
    if ((n & 3) == 0 && (stride & 3) == 0 && q4_aligned16(x)) {
        const int n4 = n >> 2;
        const int total4 = rows * n4;
        q4_hc_pre_act_f4_kernel<<<q4_blocks(total4, 128), 128, 0, (cudaStream_t)stream>>>(
            reinterpret_cast<float4*>(x), rows, stride >> 2, n4, inv_hc);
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
    if (rows <= 65535 && hc == 4 && (n & 3) == 0 &&
        q4_aligned16(res) && q4_aligned16(block)) {
        const int n4 = n >> 2;
        const int threads = (rows <= 4) ? 64 : 128;
        q4_hc_wide_kernel<true><<<dim3(q4_blocks(n4, threads), rows), threads, 0,
                                  (cudaStream_t)stream>>>(
            reinterpret_cast<const float4*>(block), inject, reinterpret_cast<float4*>(res), n4,
            inv_hc);
        return;
    }
    q4_hc_post_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(res, block, inject,
                                                                           rows, n, hc, inv_hc);
}

void inkwell_qwen4_hc_post_w(float* res, const float* block, const float* w, int rows, int n,
                             int hc, void* stream) {
    if (res == nullptr || block == nullptr || w == nullptr || rows <= 0 || n <= 0 || hc <= 0) {
        return;
    }
    if (rows <= 65535 && hc == 4 && (n & 3) == 0 &&
        q4_aligned16(res) && q4_aligned16(block)) {
        const int n4 = n >> 2;
        const int threads = (rows <= 4) ? 64 : 128;
        q4_hc_post_w_f4_kernel<<<dim3(q4_blocks(n4, threads), rows), threads, 0,
                                 (cudaStream_t)stream>>>(
            reinterpret_cast<float4*>(res), reinterpret_cast<const float4*>(block), w, n4);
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
