// The Engram (PLE) layer's post-projection arithmetic, on the card. Ported from
// Prometheus kernels/cuda/ple_finish.cu.
//
// The host chain runs per token: three grouped RMSNorms (key, query, gated), a
// per-stream gate dot with a host sigmoid, a depthwise causal conv (4 taps,
// dilation 3, so a 9-deep history) carrying state across tokens, and the
// residual add. Two launches here replace the download/loop/upload round trip.
//
// 1. `ple_norm_gate`: one block per (row, stream) -- the norm's f64 strided
//    partials and thread-0 ascending combine for key and query, the f64 dot of
//    the two normalized streams, the host sigmoid gate, and `gated = value * g`.
// 2. `ple_normed` + `ple_conv` + `ple_res_add`: the conv never leaves the device.
//
// The only freedom taken against the host is the f64 association of the RMS
// sums (strided partials instead of one ascending chain), the same class of
// rounding the chunked prefill's row norms take.

#include "qwen4.h"
#include "qwen4_common.cuh"

// Stage one stream of `n` values into shared and return the row's `inv`:
// `1 / sqrt(sum(x^2)/n + eps)` from ordered f64 strided partials, combined by
// thread 0 in ascending order.
__device__ __forceinline__ double q4_ple_norm_inv(const float* __restrict__ x, float* smem,
                                                  double* part, double* inv_sh, float eps, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        smem[i] = x[i];
    }
    __syncthreads();
    double acc = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const double v = (double)smem[i];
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
        *inv_sh = q4_ddiv(1.0, q4_dsqrt(s));
    }
    __syncthreads();
    return *inv_sh;
}

// One block per (row, stream): normalize the key and query streams, gate
// `value` by the host sigmoid of the scaled dot. Writes `gated` and `qnorm`
// (the conv's input) for the next launch.
__global__ void q4_ple_norm_gate_kernel(const float* __restrict__ res,
                                        const float* __restrict__ key,
                                        const float* __restrict__ val,
                                        const float* __restrict__ gk,
                                        const float* __restrict__ gq, float* __restrict__ gated,
                                        float* __restrict__ qnorm, float eps, float scale,
                                        int n, int hc) {
    extern __shared__ float sh[];
    float* smem = sh;       // the query stream
    float* ksmem = sh + n;  // the key stream, normalized in place
    __shared__ double part[256];
    __shared__ double inv_sh;
    const int row = blockIdx.x / hc;
    const int s = blockIdx.x % hc;
    const float* key_row = key + (long long)row * hc * n + (long long)s * n;
    const float* res_row = res + (long long)row * hc * n + (long long)s * n;
    const float* gk_s = gk + (long long)s * n;
    const float* gq_s = gq + (long long)s * n;

    {
        const double inv = q4_ple_norm_inv(key_row, ksmem, part, &inv_sh, eps, n);
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            ksmem[i] = __fmul_rn((float)q4_dmul((double)ksmem[i], inv), gk_s[i]);
        }
        __syncthreads();
    }
    float* qrow = qnorm + (long long)row * hc * n + (long long)s * n;
    {
        const double inv = q4_ple_norm_inv(res_row, smem, part, &inv_sh, eps, n);
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float t = __fmul_rn((float)q4_dmul((double)smem[i], inv), gq_s[i]);
            qrow[i] = t;
            smem[i] = t;
        }
        __syncthreads();
    }
    // The gate dot: f64 ascending over the normalized streams.
    __shared__ double dot_sh;
    if (threadIdx.x == 0) {
        double acc = 0.0;
        for (int i = 0; i < n; ++i) {
            acc = q4_dfma((double)ksmem[i], (double)smem[i], acc);
        }
        dot_sh = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const float s_dot = (float)dot_sh * scale;
        const float mag = sqrtf(fmaxf(fabsf(s_dot), 1e-6f));
        dot_sh = (double)q4_sigmoid_host(copysignf(mag, s_dot));
    }
    __syncthreads();
    const float g = (float)dot_sh;
    float* grow = gated + (long long)row * hc * n + (long long)s * n;
    const float* vrow = val + (long long)row * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        grow[i] = __fmul_rn(vrow[i], g);
    }
}

// normed = grouped_norm(gated, gc) over `[rows][hc][n]`, the conv's input.
__global__ void q4_ple_normed_kernel(const float* __restrict__ gated,
                                     const float* __restrict__ gc, float* __restrict__ normed,
                                     float eps, int n, int hc) {
    extern __shared__ float sh[];
    __shared__ double part[256];
    __shared__ double inv_sh;
    const int row = blockIdx.x / hc;
    const int s = blockIdx.x % hc;
    const float* grow = gated + (long long)row * hc * n + (long long)s * n;
    const float* gc_s = gc + (long long)s * n;
    const double inv = q4_ple_norm_inv(grow, sh, part, &inv_sh, eps, n);
    float* nrow = normed + (long long)row * hc * n + (long long)s * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        nrow[i] = __fmul_rn((float)q4_dmul((double)sh[i], inv), gc_s[i]);
    }
}

// One block per row, one thread per channel walking the rows in token order: the
// 9-deep history is registers, shifted exactly as the host shifts its buffer,
// and the tap order and f64 accumulation match the host loop tap for tap.
__global__ void q4_ple_conv_kernel(const float* __restrict__ normed,
                                   const float* __restrict__ convw,
                                   const float* __restrict__ hist0, float* __restrict__ conv_out,
                                   float* __restrict__ hist_out, int rows, int channels) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) {
        return;
    }
    float h0 = hist0[ch];
    float h1 = hist0[(long long)channels + ch];
    float h2 = hist0[2 * (long long)channels + ch];
    float h3 = hist0[3 * (long long)channels + ch];
    float h4 = hist0[4 * (long long)channels + ch];
    float h5 = hist0[5 * (long long)channels + ch];
    float h6 = hist0[6 * (long long)channels + ch];
    float h7 = hist0[7 * (long long)channels + ch];
    float h8 = hist0[8 * (long long)channels + ch];
    // conv layout is [channel][tap]: `w.conv[k + 4*ch]`.
    const float w0 = convw[4 * ch + 0];
    const float w1 = convw[4 * ch + 1];
    const float w2 = convw[4 * ch + 2];
    const float w3 = convw[4 * ch + 3];
    for (int t = 0; t < rows; ++t) {
        const float nv = normed[(long long)t * channels + ch];
        double acc = 0.0;
        acc = q4_dfma((double)w0, (double)h0, acc);
        acc = q4_dfma((double)w1, (double)h3, acc);
        acc = q4_dfma((double)w2, (double)h6, acc);
        acc = q4_dfma((double)w3, (double)nv, acc);
        const float a = (float)acc;
        conv_out[(long long)t * channels + ch] = a * q4_sigmoid_host(a);
        // shift: hist[k] = old hist[k+1], newest into slot 8.
        h0 = h1;
        h1 = h2;
        h2 = h3;
        h3 = h4;
        h4 = h5;
        h5 = h6;
        h6 = h7;
        h7 = h8;
        h8 = nv;
    }
    float* ho = hist_out + ch;
    ho[0 * (long long)channels] = h0;
    ho[1 * (long long)channels] = h1;
    ho[2 * (long long)channels] = h2;
    ho[3 * (long long)channels] = h3;
    ho[4 * (long long)channels] = h4;
    ho[5 * (long long)channels] = h5;
    ho[6 * (long long)channels] = h6;
    ho[7 * (long long)channels] = h7;
    ho[8 * (long long)channels] = h8;
}

// res += gated + conv_out: the host association is two f32 adds.
__global__ void q4_ple_res_add_kernel(const float* __restrict__ gated,
                                      const float* __restrict__ conv_out,
                                      float* __restrict__ res, int total) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += blockDim.x * gridDim.x) {
        res[i] = __fadd_rn(res[i], __fadd_rn(gated[i], conv_out[i]));
    }
}

extern "C" {

void inkwell_qwen4_ple_norm_gate(const float* res, const float* key, const float* val,
                                 const float* gk, const float* gq, float* gated, float* qnorm,
                                 float eps, float scale, int rows, int stream_n_embd,
                                 int stream_hc, void* stream) {
    if (res == nullptr || key == nullptr || val == nullptr || gk == nullptr || gq == nullptr ||
        gated == nullptr || qnorm == nullptr || rows <= 0 || stream_n_embd <= 0 ||
        stream_hc <= 0) {
        return;
    }
    const int blocks = rows * stream_hc;
    const size_t smem = (size_t)2 * stream_n_embd * sizeof(float);
    q4_ple_norm_gate_kernel<<<blocks, 128, smem, (cudaStream_t)stream>>>(
        res, key, val, gk, gq, gated, qnorm, eps, scale, stream_n_embd, stream_hc);
}

void inkwell_qwen4_ple_normed(const float* gated, const float* gc, float* normed, float eps,
                              int rows, int stream_n_embd, int stream_hc, void* stream) {
    if (gated == nullptr || gc == nullptr || normed == nullptr || rows <= 0 || stream_n_embd <= 0 ||
        stream_hc <= 0) {
        return;
    }
    const int blocks = rows * stream_hc;
    const size_t smem = (size_t)stream_n_embd * sizeof(float);
    q4_ple_normed_kernel<<<blocks, 128, smem, (cudaStream_t)stream>>>(gated, gc, normed, eps,
                                                                     stream_n_embd, stream_hc);
}

void inkwell_qwen4_ple_conv(const float* normed, const float* convw, const float* hist0,
                            float* conv_out, float* hist_out, int rows, int channels,
                            void* stream) {
    if (normed == nullptr || convw == nullptr || hist0 == nullptr || conv_out == nullptr ||
        hist_out == nullptr || rows <= 0 || channels <= 0) {
        return;
    }
    // One thread per channel, blocks of 1024 (the launch limit); each thread owns
    // its channel for the whole walk.
    q4_ple_conv_kernel<<<(channels + 1023) / 1024, 1024, 0, (cudaStream_t)stream>>>(
        normed, convw, hist0, conv_out, hist_out, rows, channels);
}

void inkwell_qwen4_ple_res_add(const float* gated, const float* conv_out, float* res, int total,
                               void* stream) {
    if (gated == nullptr || conv_out == nullptr || res == nullptr || total <= 0) {
        return;
    }
    q4_ple_res_add_kernel<<<256, 256, 0, (cudaStream_t)stream>>>(gated, conv_out, res, total);
}

}  // extern "C"
