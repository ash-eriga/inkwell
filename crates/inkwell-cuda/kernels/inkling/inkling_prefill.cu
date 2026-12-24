// Exact f32-softmax prefill attention for Inkling's GQA3 shape, causal with a
// sliding window.
//
// Ported from Inkwell HEAD prefill.cu:2806 `inkwell_flash_prefill_gqa3`, with
// the pieces Inkwell HEAD itself had stopped using removed: the relative
// position bias tile (`r`, `rel_w`, `sinks`), the fp16 snapshot KV override,
// and the quantized-KV (`PfKvQSlot`) read path. What remains is the exact
// attention: every score is a full fp32 dot, the softmax denominator is the
// fp32 sum of all live exponentials, and K/V are fp16 ring rows.
//
// One CTA owns BQ=32 queries for one KV head and reuses every BK=32 K/V tile
// for the three GQA query heads. QK is a 4x2 register tile per thread; PV is
// a 4x8 register tile, with the column map chosen so every shared-memory
// vector access is bank-conflict free. K and V share one smem tile: K is dead
// as soon as the QK tile is scored.

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "inkling.h"

namespace {

constexpr int kHd = 128;
constexpr int kBq = 32;   // queries per CTA
constexpr int kBk = 32;   // KV rows per tile
constexpr int kPad = 36;  // smem row padding
constexpr float kMasked = -1e30f;

__global__ void __launch_bounds__(128) ink_flash_prefill_gqa3(
        const __half* __restrict__ K, const __half* __restrict__ V,
        const float* __restrict__ Q, float* __restrict__ out, int C, int pos0,
        int nh, int kv_cap, int swa_win, float scale) {
    const int q0 = (gridDim.y - 1 - blockIdx.y) * kBq;
    const int hk = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float Qs[kHd][kPad];    // transposed: [dim][query], vector aligned
    __shared__ __half KVh[kHd][kPad];  // transposed: [dim][key]
    __shared__ float S[kBq][kBk + 1];
    __shared__ float Mstate[kBq], Lstate[kBq], Alpha[kBq];

    const __half* Kh = K + (size_t)hk * kv_cap * kHd;
    const __half* Vh = V + (size_t)hk * kv_cap * kHd;
    const int tx = tid & 15;  // PV: 16 strided column groups
    const int ty = tid >> 4;  // PV: 8 groups of 4 query rows

    const int max_qpos = pos0 + min(q0 + kBq - 1, C - 1);
    const int min_kpos = (swa_win > 0) ? max(0, pos0 + q0 - swa_win + 1) : 0;
    const int k_start = (min_kpos / kBk) * kBk;
    const int k_end = max_qpos + 1;

    for (int hh = 0; hh < 3; ++hh) {
        const int h = hk * 3 + hh;
        for (int idx = tid; idx < kBq * kHd; idx += 128) {
            const int qr = idx >> 7;
            const int d = idx & 127;
            const int gq = q0 + qr;
            Qs[d][qr] = (gq < C) ? Q[((size_t)gq * nh + h) * kHd + d] : 0.f;
        }
        if (tid < kBq) {
            Mstate[tid] = kMasked;
            Lstate[tid] = 0.f;
        }
        __syncthreads();

        float acc[4][8];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;

        for (int k0 = k_start; k0 < k_end; k0 += kBk) {
            const int kcnt = min(kBk, k_end - k0);
            for (int idx = tid; idx < kcnt * 32; idx += 128) {
                const int kr = idx >> 5;
                const int d = (idx & 31) * 4;
                const int logical = k0 + kr;
                const int slot = (swa_win > 0) ? (logical % swa_win) : logical;
                const uint2 packed = *(const uint2*)(Kh + (size_t)slot * kHd + d);
                KVh[d][kr] = __ushort_as_half((unsigned short)(packed.x & 0xffffu));
                KVh[d + 1][kr] = __ushort_as_half((unsigned short)(packed.x >> 16));
                KVh[d + 2][kr] = __ushort_as_half((unsigned short)(packed.y & 0xffffu));
                KVh[d + 3][kr] = __ushort_as_half((unsigned short)(packed.y >> 16));
            }
            __syncthreads();

            // QK tile: 4x2 register tile per thread over 16 key pairs.
            float aqk[4][2];
            {
                const int qtx = tid & 15;
                const int qty = tid >> 4;
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j) aqk[i][j] = 0.f;
#pragma unroll 4
                for (int d = 0; d < kHd; ++d) {
                    const float4 q4 = *(const float4*)&Qs[d][qty * 4];
                    const unsigned int kh = *(const unsigned int*)&KVh[d][qtx * 2];
                    const __half2 k01 = *(__half2*)&kh;
                    const float qv[4] = {q4.x, q4.y, q4.z, q4.w};
                    const float kv[2] = {__low2float(k01), __high2float(k01)};
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 2; ++j)
                            aqk[i][j] = fmaf(qv[i], kv[j], aqk[i][j]);
                }
                // Causal + window mask, written by four threads per query
                // row so the tile is ready before the next barrier.
                const int qr = tid >> 2;
                const int kb = (tid & 3) * 8;
                const int gq = q0 + qr;
                const int qp = pos0 + gq;
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    const int kc = kb + jj;
                    const int gk = k0 + kc;
                    const bool live = gq < C && kc < kcnt && gk <= qp &&
                                      (swa_win <= 0 || qp - gk < swa_win);
                    S[qr][kc] = live ? 0.f : kMasked;
                }
            }
            __syncthreads();

            // Merge QK and mask with the same 2x4 ownership.
            {
                const int qtx = tid & 15;
                const int qty = tid >> 4;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int qr = qty * 4 + i;
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int kc = qtx * 2 + j;
                        const float b = S[qr][kc];
                        S[qr][kc] = (b > -1e29f) ? fmaf(aqk[i][j], scale, b) : b;
                    }
                }
            }
            __syncthreads();

            // K is dead after QK; overwrite the same smem tile with V.
            for (int idx = tid; idx < kcnt * 32; idx += 128) {
                const int kr = idx >> 5;
                const int d = (idx & 31) * 4;
                const int logical = k0 + kr;
                const int slot = (swa_win > 0) ? (logical % swa_win) : logical;
                const uint2 packed = *(const uint2*)(Vh + (size_t)slot * kHd + d);
                KVh[d][kr] = __ushort_as_half((unsigned short)(packed.x & 0xffffu));
                KVh[d + 1][kr] = __ushort_as_half((unsigned short)(packed.x >> 16));
                KVh[d + 2][kr] = __ushort_as_half((unsigned short)(packed.y & 0xffffu));
                KVh[d + 3][kr] = __ushort_as_half((unsigned short)(packed.y >> 16));
            }
            __syncthreads();

            // One thread per query row updates the flash-softmax state and
            // rewrites S in place as probabilities. Row order is fixed, so
            // the f32 sums are reproducible.
            if (tid < kBq) {
                const int qr = tid;
                float mx = kMasked;
                for (int kk = 0; kk < kcnt; ++kk) mx = fmaxf(mx, S[qr][kk]);
                const float mn = fmaxf(Mstate[qr], mx);
                const float alpha = (Mstate[qr] > -1e29f) ? expf(Mstate[qr] - mn) : 0.f;
                float sum = 0.f;
                for (int kk = 0; kk < kcnt; ++kk) {
                    const float sc = S[qr][kk];
                    const float p = (sc > -1e29f) ? expf(sc - mn) : 0.f;
                    S[qr][kk] = p;
                    sum += p;
                }
                Lstate[qr] = Lstate[qr] * alpha + sum;
                Mstate[qr] = mn;
                Alpha[qr] = alpha;
            }
            __syncthreads();

            // PV tile: this thread owns query rows ty*4..+3 and output
            // columns tx + 16*j.
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float al = Alpha[ty * 4 + i];
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] *= al;
            }
            if (kcnt == kBk) {
#pragma unroll
                for (int kr = 0; kr < kBk; kr += 4) {
                    float pv[4][4];
#pragma unroll
                    for (int z = 0; z < 4; ++z)
#pragma unroll
                        for (int i = 0; i < 4; ++i) pv[z][i] = S[ty * 4 + i][kr + z];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int dcol = tx + 16 * j;
                        const uint2 packed = *(const uint2*)&KVh[dcol][kr];
                        const __half2 v01 = *(__half2*)&packed.x;
                        const __half2 v23 = *(__half2*)&packed.y;
                        const float vv[4] = {__low2float(v01), __high2float(v01),
                                             __low2float(v23), __high2float(v23)};
#pragma unroll
                        for (int z = 0; z < 4; ++z)
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                                acc[i][j] = fmaf(pv[z][i], vv[z], acc[i][j]);
                    }
                }
            } else {
                for (int kr = 0; kr < kcnt; ++kr) {
                    float pv[4], vv[8];
#pragma unroll
                    for (int i = 0; i < 4; ++i) pv[i] = S[ty * 4 + i][kr];
#pragma unroll
                    for (int j = 0; j < 8; ++j) vv[j] = __half2float(KVh[tx + 16 * j][kr]);
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            acc[i][j] = fmaf(pv[i], vv[j], acc[i][j]);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int qr = ty * 4 + i;
            const int gq = q0 + qr;
            if (gq < C) {
                const float inv = Lstate[qr] > 0.f ? 1.f / Lstate[qr] : 0.f;
                float* dst = out + ((size_t)gq * nh + h) * kHd;
#pragma unroll
                for (int j = 0; j < 8; ++j) dst[tx + 16 * j] = acc[i][j] * inv;
            }
        }
        __syncthreads();
    }
}

}  // namespace

extern "C" {

void inkwell_flash_prefill_gqa3(const void* k, const void* v, const float* q,
                                float* out, int C, int pos0, int nh,
                                int n_kv_head, int kv_cap, int swa_win,
                                float scale, void* stream) {
    const dim3 g((unsigned)n_kv_head, (unsigned)((C + kBq - 1) / kBq));
    ink_flash_prefill_gqa3<<<g, 128, 0, (cudaStream_t)stream>>>(
        (const __half*)k, (const __half*)v, q, out, C, pos0, nh, kv_cap, swa_win,
        scale);
}

}  // extern "C"
