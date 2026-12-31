// DFly2-QSA Qwen4 speculative drafter kernels.
//
// The Q4-g128 matrix products, activation quantizer and fp16 GQA attention
// reuse the zero-spill DFlash kernels in `inkling_spec.cu` and `qwen4_attn.cu`.
// This translation unit owns the drafter's norm/RoPE, residual, confidence,
// slot-0 fusion and target-tap capture primitives. Every kernel compiles to
// zero local-memory stack and spills on sm_61.

#include <cuda_fp16.h>
#include "qwen4.h"
#include "qwen4_nvfp4.cuh"

namespace {

__device__ __forceinline__ float dfly_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

// Double-precision range reduction with a degree-9/10 polynomial: zero stack
// frame (unlike libdevice `sincos`) and float-accurate over the positions the
// drafter sees.
__device__ __forceinline__ void dfly_sincos(double x, float& s_out, float& c_out) {
    constexpr double kInvHalfPi = 0.63661977236758134308;
    constexpr double kHalfPi = 1.57079632679489661923;
    const double q = x * kInvHalfPi;
    long long k = static_cast<long long>(q + (q >= 0.0 ? 0.5 : -0.5));
    const double r = x - static_cast<double>(k) * kHalfPi;
    const double r2 = r * r;
    const double sp = r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0
        + r2 * (-1.0 / 5040.0 + r2 * (1.0 / 362880.0)))));
    const double cp = 1.0 + r2 * (-0.5 + r2 * (1.0 / 24.0
        + r2 * (-1.0 / 720.0 + r2 * (1.0 / 40320.0 + r2 * (-1.0 / 3628800.0)))));
    const unsigned qm = static_cast<unsigned>(k) & 3u;
    float s = static_cast<float>(sp);
    float c = static_cast<float>(cp);
    if (qm == 1u) {
        s = static_cast<float>(cp);
        c = -static_cast<float>(sp);
    } else if (qm == 2u) {
        s = -static_cast<float>(sp);
        c = -static_cast<float>(cp);
    } else if (qm == 3u) {
        s = -static_cast<float>(cp);
        c = static_cast<float>(sp);
    }
    s_out = s;
    c_out = c;
}

// y[r][i] = x[r][i] / sqrt(mean(x^2) + eps) * gamma[i], gamma already folded
// to 1 + w at load.
__global__ void __launch_bounds__(256) dfly2_rmsnorm_k(
        const float* __restrict__ x, const float* __restrict__ gamma,
        float* __restrict__ y, int rows, int n, float eps) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xr = x + static_cast<size_t>(r) * n;
    float* yr = y + static_cast<size_t>(r) * n;
    float ss = 0.0f;
    for (int i = tid; i < n; i += 256) {
        const float v = xr[i];
        ss = fmaf(v, v, ss);
    }
    ss = dfly_warp_sum(ss);
    __shared__ float red[8];
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += red[i];
        red[0] = 1.0f / sqrtf(tot / static_cast<float>(n) + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int i = tid; i < n; i += 256) {
        yr[i] = xr[i] * inv * gamma[i];
    }
}

__global__ void __launch_bounds__(256) dfly2_add_inplace_k(
        float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] += src[i];
}

__global__ void __launch_bounds__(256) dfly2_add3_k(
        float* __restrict__ out, const float* __restrict__ a,
        const float* __restrict__ b, const float* __restrict__ c, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) out[i] = a[i] + b[i] + c[i];
}

// X[0] = emb + gate * fused (linear MTP fusion gate); X[1..S-1] = mask.
__global__ void __launch_bounds__(256) dfly2_mtp_slot0_k(
        const float* __restrict__ emb, const float* __restrict__ fused,
        const float* __restrict__ gate, const float* __restrict__ mask,
        float* __restrict__ x, int n, int slots) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= slots) return;
    float* dst = x + static_cast<size_t>(row) * n;
    if (row == 0) {
        for (int i = static_cast<int>(threadIdx.x); i < n; i += 256) {
            dst[i] = emb[i] + gate[i] * fused[i];
        }
    } else {
        for (int i = static_cast<int>(threadIdx.x); i < n; i += 256) dst[i] = mask[i];
    }
}

// Per-head RMSNorm (folded gamma) + half-split partial RoPE over the first
// n_rot dims. Layout [rows][heads][dh]; the position of row r is pos0 + r.
__global__ void __launch_bounds__(256) dfly2_norm_rope_k(
        const float* __restrict__ x, const float* __restrict__ gamma,
        const double* __restrict__ freq, float* __restrict__ y,
        int rows, int heads, int dh, int n_rot, long long pos0, float eps) {
    if (dh != 256) return;
    const int head = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (row >= rows || head >= heads) return;
    const int tid = static_cast<int>(threadIdx.x);
    const size_t base = (static_cast<size_t>(row) * heads + head) * 256;
    __shared__ float s[256];
    __shared__ float red[8];
    float v = 0.0f;
    if (tid < 256) v = x[base + tid];
    s[tid] = v;
    float ss = v * v;
    ss = dfly_warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += red[i];
        red[0] = 1.0f / sqrtf(tot / 256.0f + eps);
    }
    __syncthreads();
    s[tid] = s[tid] * red[0] * gamma[tid];
    __syncthreads();
    const int pairs = n_rot >> 1;
    if (tid < pairs) {
        const double angle = static_cast<double>(pos0 + row) * freq[tid];
        float sn, cs;
        dfly_sincos(angle, sn, cs);
        const float a = s[tid];
        const float b = s[tid + pairs];
        y[base + tid] = fmaf(-b, sn, a * cs);
        y[base + tid + pairs] = fmaf(b, cs, a * sn);
    } else if (tid >= n_rot) {
        y[base + tid] = s[tid];
    }
}

__global__ void __launch_bounds__(256) dfly2_conf_sigmoid_k(
        const float* __restrict__ x, const float* __restrict__ w,
        const float* __restrict__ b, int n, float* __restrict__ out_prob) {
    const int tid = static_cast<int>(threadIdx.x);
    float s = 0.0f;
    for (int i = tid; i < n; i += 256) s = fmaf(x[i], w[i], s);
    s = dfly_warp_sum(s);
    __shared__ float red[8];
    if ((tid & 31) == 0) red[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = b[0];
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += red[i];
        out_prob[0] = 1.0f / (1.0f + expf(-tot));
    }
}

// Copy selected fp16 cells [n_ids][1024 halfs] from the target fp16 KV arena.
__global__ void __launch_bounds__(256) dfly2_capture_fp16_k(
        const unsigned short* __restrict__ src, const int* __restrict__ ids,
        unsigned short* __restrict__ dst, int n_ids, int src_cells) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_ids) return;
    const int id = __ldg(ids + t);
    if (id < 0 || id >= src_cells) return;
    const unsigned short* s = src + static_cast<size_t>(id) * 1024;
    unsigned short* d = dst + static_cast<size_t>(t) * 1024;
    for (int i = static_cast<int>(threadIdx.x); i < 1024; i += 256) d[i] = __ldg(s + i);
}

__device__ __forceinline__ void dfly2_dequant_cell(
        const unsigned char* __restrict__ cell, unsigned short* __restrict__ out, int tid) {
    for (int idx = tid; idx < 512; idx += 256) {
        const int head = idx >> 8;
        const int d = idx & 255;
        const float k = q4_nvfp4::load(cell, head, d, false);
        const float v = q4_nvfp4::load(cell, head, d, true);
        out[idx] = __half_as_ushort(__float2half_rn(k));
        out[512 + idx] = __half_as_ushort(__float2half_rn(v));
    }
}

// Dequantize selected target NVFP4 cells (576 B each, identity slot == cell)
// into compact fp16 cells ([K 512 halfs][V 512 halfs]).
__global__ void __launch_bounds__(256) dfly2_capture_nvfp4_k(
        const unsigned char* __restrict__ src, const int* __restrict__ ids,
        unsigned short* __restrict__ dst, int n_ids, int src_cells) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_ids) return;
    const int id = __ldg(ids + t);
    if (id < 0 || id >= src_cells) return;
    const unsigned char* cell = src + static_cast<size_t>(id) * q4_nvfp4::cell_bytes;
    unsigned short* out = dst + static_cast<size_t>(t) * 1024;
    dfly2_dequant_cell(cell, out, static_cast<int>(threadIdx.x));
}

// Copy selected target NVFP4 cells (576 B = 36 uint4 each) by resolved
// physical slot id into a compact immutable NVFP4 tap buffer.
// Packs 4 cells per 256-thread block (64 threads/cell, 36 active).
__global__ void __launch_bounds__(256) dfly2_gather_nvfp4_k(
        const unsigned char* __restrict__ src, const int* __restrict__ ids,
        unsigned char* __restrict__ dst, int n_ids, int src_slots) {
    const int tid = static_cast<int>(threadIdx.x);
    const int cell_in_blk = tid >> 6;
    const int w = tid & 63;
    const int t = static_cast<int>(blockIdx.x) * 4 + cell_in_blk;
    if (t >= n_ids || w >= 36) return;
    const int id = __ldg(ids + t);
    if (id < 0 || id >= src_slots) return;
    const uint4* s = reinterpret_cast<const uint4*>(
        src + static_cast<size_t>(id) * q4_nvfp4::cell_bytes);
    uint4* d = reinterpret_cast<uint4*>(
        dst + static_cast<size_t>(t) * q4_nvfp4::cell_bytes);
    d[w] = __ldg(s + w);
}

// Dequantize a contiguous compact NVFP4 tap buffer (576 B/cell) into the
// drafter's fp16 tap cells ([K 512 halfs][V 512 halfs]).
__global__ void __launch_bounds__(256) dfly2_dequant_nvfp4_k(
        const unsigned char* __restrict__ src, unsigned short* __restrict__ dst,
        int n_ids) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_ids) return;
    const unsigned char* cell = src + static_cast<size_t>(t) * q4_nvfp4::cell_bytes;
    unsigned short* out = dst + static_cast<size_t>(t) * 1024;
    dfly2_dequant_cell(cell, out, static_cast<int>(threadIdx.x));
}

// q_proj output layout is [rows][heads][2][dh] = [q | gate] per head.
__global__ void __launch_bounds__(256) dfly2_split_qgate_k(
        const float* __restrict__ qraw, float* __restrict__ q, float* __restrict__ gate,
        int rows, int heads, int dh) {
    const int per_row = heads * 2 * dh;
    const int total = rows * heads * dh;
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < total;
         i += static_cast<int>(gridDim.x * blockDim.x)) {
        const int d = i % dh;
        const int hg = i / dh;
        const int h = hg % heads;
        const int r = hg / heads;
        const int base = r * per_row + h * 2 * dh;
        q[i] = qraw[base + d];
        gate[i] = qraw[base + dh + d];
    }
}

__global__ void __launch_bounds__(256) dfly2_sigmoid_k(
        float* __restrict__ x, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) x[i] = 1.0f / (1.0f + expf(-x[i]));
}

__global__ void __launch_bounds__(256) dfly2_cat2_k(
        float* __restrict__ out, const float* __restrict__ a,
        const float* __restrict__ b, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        out[i] = a[i];
        out[n + i] = b[i];
    }
}

// ---------------------------------------------------------------------------
// Batched drafter attention: all 8 slots query the same [n_ctx + 8] tap cells
// for one KV head. One block owns a KV head and a contiguous KV chunk; its 32
// warps cover all 64 (slot, query head) pairs (2 pairs per warp). KV cells are
// staged once into shared memory for the whole block.
// ---------------------------------------------------------------------------
constexpr int DFLY_ATT_SLOTS = 8;
constexpr int DFLY_ATT_NH = 16;
constexpr int DFLY_ATT_NKV = 2;
constexpr int DFLY_ATT_DH = 256;
constexpr int DFLY_ATT_SPLITS = 4;
constexpr int DFLY_ATT_PAIRS = DFLY_ATT_SLOTS * (DFLY_ATT_NH / DFLY_ATT_NKV);
constexpr int DFLY_ATT_PSTRIDE = DFLY_ATT_DH + 2;

__global__ void __launch_bounds__(1024, 1) dfly2_attn_batch_k(
        const unsigned short* __restrict__ kv, const float* __restrict__ q,
        int total, float* __restrict__ partial) {
    __shared__ float sk[8][DFLY_ATT_DH];
    __shared__ float sv[8][DFLY_ATT_DH];
    const int kvh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int p0 = warp * 2;
    const int p1 = p0 + 1;
    const int r0 = p0 >> 3;
    const int h0 = (p0 & 7) + kvh * 8;
    const int r1 = p1 >> 3;
    const int h1 = (p1 & 7) + kvh * 8;
    float q0[8];
    float q1[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int off = lane + 32 * j;
        q0[j] = q[(r0 * DFLY_ATT_NH + h0) * DFLY_ATT_DH + off];
        q1[j] = q[(r1 * DFLY_ATT_NH + h1) * DFLY_ATT_DH + off];
    }
    float a0[8] = {0.f};
    float a1[8] = {0.f};
    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.f;
    float l1 = 0.f;
    const int chunk = (total + DFLY_ATT_SPLITS - 1) / DFLY_ATT_SPLITS;
    const int start = split * chunk;
    const int end = start + chunk < total ? start + chunk : total;
    for (int base = start; base < end; base += 8) {
        const int nc = end - base < 8 ? end - base : 8;
        for (int idx = tid; idx < 8 * DFLY_ATT_DH; idx += 1024) {
            const int u = idx >> 8;
            const int d = idx & 255;
            if (u < nc) {
                const __half* cell = reinterpret_cast<const __half*>(
                    kv + static_cast<size_t>(base + u) * 1024);
                sk[u][d] = __half2float(cell[kvh * 256 + d]);
                sv[u][d] = __half2float(cell[512 + kvh * 256 + d]);
            }
        }
        __syncthreads();
        for (int u = 0; u < nc; u++) {
            float d0 = 0.f;
            float d1 = 0.f;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float k = sk[u][lane + 32 * j];
                d0 = fmaf(q0[j], k, d0);
                d1 = fmaf(q1[j], k, d1);
            }
            d0 = dfly_warp_sum(d0) * 0.0625f;
            d1 = dfly_warp_sum(d1) * 0.0625f;
            const float nm0 = fmaxf(m0, d0);
            const float al0 = expf(m0 - nm0);
            const float be0 = expf(d0 - nm0);
            l0 = l0 * al0 + be0;
            m0 = nm0;
            const float nm1 = fmaxf(m1, d1);
            const float al1 = expf(m1 - nm1);
            const float be1 = expf(d1 - nm1);
            l1 = l1 * al1 + be1;
            m1 = nm1;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float v = sv[u][lane + 32 * j];
                a0[j] = a0[j] * al0 + be0 * v;
                a1[j] = a1[j] * al1 + be1 * v;
            }
        }
        __syncthreads();
    }
    float* dst0 = partial + ((kvh * DFLY_ATT_SPLITS + split) * DFLY_ATT_PAIRS + p0)
                               * DFLY_ATT_PSTRIDE;
    float* dst1 = partial + ((kvh * DFLY_ATT_SPLITS + split) * DFLY_ATT_PAIRS + p1)
                               * DFLY_ATT_PSTRIDE;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int off = lane + 32 * j;
        dst0[off] = a0[j];
        dst1[off] = a1[j];
    }
    if (lane == 0) {
        dst0[DFLY_ATT_DH] = m0;
        dst0[DFLY_ATT_DH + 1] = l0;
        dst1[DFLY_ATT_DH] = m1;
        dst1[DFLY_ATT_DH + 1] = l1;
    }
}

__global__ void __launch_bounds__(256) dfly2_attn_combine_k(
        const float* __restrict__ partial, const float* __restrict__ gate,
        float* __restrict__ out, int splits) {
    __shared__ float w[8];
    const int pair = static_cast<int>(blockIdx.x);
    const int row = pair >> 4;
    const int qh_all = pair & 15;
    const int kvh = qh_all >> 3;
    const int qh = qh_all & 7;
    const int lpair = row * 8 + qh;
    if (threadIdx.x == 0) {
        float mx = -1e30f;
        for (int s = 0; s < splits; s++) {
            const float* pp = partial + ((kvh * splits + s) * DFLY_ATT_PAIRS + lpair)
                                         * DFLY_ATT_PSTRIDE;
            mx = fmaxf(mx, pp[DFLY_ATT_DH]);
        }
        float den = 0.f;
        for (int s = 0; s < splits; s++) {
            const float* pp = partial + ((kvh * splits + s) * DFLY_ATT_PAIRS + lpair)
                                         * DFLY_ATT_PSTRIDE;
            const float ew = expf(pp[DFLY_ATT_DH] - mx);
            w[s] = ew;
            den += ew * pp[DFLY_ATT_DH + 1];
        }
        const float inv = den > 0.f ? 1.f / den : 0.f;
        for (int s = 0; s < splits; s++) w[s] *= inv;
    }
    __syncthreads();
    const int d = static_cast<int>(threadIdx.x);
    float acc = 0.f;
    for (int s = 0; s < splits; s++) {
        const float* pp = partial + ((kvh * splits + s) * DFLY_ATT_PAIRS + lpair)
                                     * DFLY_ATT_PSTRIDE;
        acc = fmaf(w[s], pp[d], acc);
    }
    out[pair * DFLY_ATT_DH + d] = gate[pair * DFLY_ATT_DH + d] * acc;
}

}  // namespace

extern "C" {

void inkwell_dfly2_rmsnorm_f16g(
        const float* x, const float* gamma, float* y, int rows, int n, float eps, void* stream) {
    dfly2_rmsnorm_k<<<static_cast<unsigned>(rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, gamma, y, rows, n, eps);
}

void inkwell_dfly2_add_inplace(float* dst, const float* src, int n, void* stream) {
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    dfly2_add_inplace_k<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(dst, src, n);
}

void inkwell_dfly2_add3(float* out, const float* a, const float* b, const float* c,
                        int n, void* stream) {
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    dfly2_add3_k<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(out, a, b, c, n);
}

void inkwell_dfly2_mtp_slot0(const float* emb, const float* fused, const float* gate,
                             const float* mask, float* x, int n, int slots, void* stream) {
    dfly2_mtp_slot0_k<<<static_cast<unsigned>(slots), 256, 0,
        static_cast<cudaStream_t>(stream)>>>(emb, fused, gate, mask, x, n, slots);
}

void inkwell_dfly2_norm_rope(const float* x, const float* gamma, const double* freq,
                             float* y, int rows, int heads, int dh, int n_rot,
                             long long pos0, float eps, void* stream) {
    dfly2_norm_rope_k<<<dim3(static_cast<unsigned>(heads), static_cast<unsigned>(rows)), 256, 0,
        static_cast<cudaStream_t>(stream)>>>(
        x, gamma, freq, y, rows, heads, dh, n_rot, pos0, eps);
}

void inkwell_dfly2_conf_sigmoid(const float* x, const float* w, const float* b,
                                int n, float* out_prob, void* stream) {
    dfly2_conf_sigmoid_k<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, w, b, n, out_prob);
}

void inkwell_dfly2_capture_fp16(const void* src, const int* ids, void* dst,
                                int n_ids, int src_cells, void* stream) {
    if (n_ids <= 0) return;
    dfly2_capture_fp16_k<<<static_cast<unsigned>(n_ids), 256, 0,
        static_cast<cudaStream_t>(stream)>>>(
        static_cast<const unsigned short*>(src), ids, static_cast<unsigned short*>(dst),
        n_ids, src_cells);
}

void inkwell_dfly2_capture_nvfp4(const void* src, const int* ids, void* dst,
                                 int n_ids, int src_cells, void* stream) {
    if (n_ids <= 0) return;
    dfly2_capture_nvfp4_k<<<static_cast<unsigned>(n_ids), 256, 0,
        static_cast<cudaStream_t>(stream)>>>(
        static_cast<const unsigned char*>(src), ids, static_cast<unsigned short*>(dst),
        n_ids, src_cells);
}

void inkwell_dfly2_gather_nvfp4(const void* src, const int* ids, void* dst,
                                int n_ids, int src_slots, void* stream) {
    if (n_ids <= 0) return;
    const unsigned blocks = static_cast<unsigned>((n_ids + 3) / 4);
    dfly2_gather_nvfp4_k<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const unsigned char*>(src), ids, static_cast<unsigned char*>(dst),
        n_ids, src_slots);
}

void inkwell_dfly2_dequant_nvfp4_compact(const void* src, void* dst,
                                         int n_ids, void* stream) {
    if (n_ids <= 0) return;
    dfly2_dequant_nvfp4_k<<<static_cast<unsigned>(n_ids), 256, 0,
        static_cast<cudaStream_t>(stream)>>>(
        static_cast<const unsigned char*>(src), static_cast<unsigned short*>(dst),
        n_ids);
}

void inkwell_dfly2_split_qgate(const float* qraw, float* q, float* gate,
                               int rows, int heads, int dh, void* stream) {
    const int total = rows * heads * dh;
    const int blocks = (total + 255) / 256;
    dfly2_split_qgate_k<<<static_cast<unsigned>(blocks), 256, 0,
        static_cast<cudaStream_t>(stream)>>>(qraw, q, gate, rows, heads, dh);
}

void inkwell_dfly2_sigmoid(float* x, int n, void* stream) {
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    dfly2_sigmoid_k<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, n);
}

void inkwell_dfly2_cat2(float* out, const float* a, const float* b, int n, void* stream) {
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    dfly2_cat2_k<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(out, a, b, n);
}

void inkwell_dfly2_attn_batch(const void* kv, const float* q, int total,
                              float* partial, void* stream) {
    dfly2_attn_batch_k<<<dim3(2, DFLY_ATT_SPLITS), 1024, 0,
        static_cast<cudaStream_t>(stream)>>>(
        static_cast<const unsigned short*>(kv), q, total, partial);
}

void inkwell_dfly2_attn_combine(const float* partial, const float* gate,
                                float* out, int rows, void* stream) {
    const int pairs = rows * DFLY_ATT_NH;
    dfly2_attn_combine_k<<<static_cast<unsigned>(pairs), 256, 0,
        static_cast<cudaStream_t>(stream)>>>(partial, gate, out, DFLY_ATT_SPLITS);
}

}  // extern "C"
