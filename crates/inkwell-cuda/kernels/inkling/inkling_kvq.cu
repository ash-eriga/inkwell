// KV cache append for the Inkling ring, in both supported formats.
//
// Ported from Inkwell HEAD kernels.cu `inkwell_kvq_append` (:2829) and
// `inkwell_kvq_write_batch` (:2863). What is kept:
//   * the SWA ring write (`row = pos % cap`, so token `pos` overwrites the
//     row that held `pos - cap`) and the compact layout (`row = pos`);
//   * one CTA per KV head with one thread per head dimension, so a head's
//     128 values land in one coalesced 256 B (fp16) / 128 B (E4M3) store;
//   * the `dep` handshake: the last thread publishes 1.0 so a dependent
//     launch can order behind the write without a host sync;
//   * the batch writer walking positions in ascending order per head, which
//     reproduces the single-token ring ordering exactly.
//
// Dropped with the INT8/E5M2/K8V4/K8V6 formats they served: the per-64-dim
// scale reductions, the shared-memory quantization staging, the twinned-row
// (K8V4) tile permutation, and the high-precision-tail eviction path. FP16
// stores are exact (round-to-nearest f32 -> f16); E4M3 stores go through the
// one converter in inkling_common.cuh, which inkwell_kv_quant_e4m3 also
// exposes on its own for the opt-in wiring.

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "inkling.h"
#include "inkling_common.cuh"

namespace {

constexpr int kHeadDim = 128;

// Row base of one KV head. FP16 rows live in a [head][cap][128] half ring,
// E4M3 rows in a [cap][krow] byte table at column `head * 128`.
template <int FMT>
__device__ __forceinline__ unsigned char* key_row(const InkKvSlot& slot, int row,
                                                  int hk) {
    if (FMT == ink::kE4M3) return (unsigned char*)slot.kq + (size_t)row * slot.krow + hk * kHeadDim;
    return (unsigned char*)((__half*)slot.khp + ((size_t)hk * slot.cap + row) * kHeadDim);
}

template <int FMT>
__device__ __forceinline__ unsigned char* val_row(const InkKvSlot& slot, int row,
                                                  int hk) {
    if (FMT == ink::kE4M3) return (unsigned char*)slot.vq + (size_t)row * slot.vrow + hk * kHeadDim;
    return (unsigned char*)((__half*)slot.vhp + ((size_t)hk * slot.cap + row) * kHeadDim);
}

template <int FMT>
__device__ __forceinline__ void append_one(const InkKvSlot& slot, int pos, int hk,
                                           int d, float kk, float vv) {
    const int row = ink::ring_row(slot, pos);
    ink::store_pair<FMT>(key_row<FMT>(slot, row, hk), val_row<FMT>(slot, row, hk), d, kk, vv);
}

template <int FMT>
__global__ void ink_kv_append(const float* __restrict__ kcur,
                              const float* __restrict__ vcur,
                              const int* __restrict__ posp, InkKvSlot slot,
                              float* __restrict__ dep) {
    const int hk = blockIdx.x;
    const int d = threadIdx.x;
    const int pos = posp[0];
    const size_t off = (size_t)hk * kHeadDim + d;
    append_one<FMT>(slot, pos, hk, d, kcur[off], vcur[off]);
    if (hk == 0 && d == 0 && dep != nullptr) dep[0] = 1.f;
}

template <int FMT>
__global__ void ink_kv_write_batch(const float* __restrict__ k,
                                   const float* __restrict__ v, InkKvSlot slot,
                                   int C, int pos0) {
    const int hk = blockIdx.x;
    const int d = threadIdx.x;
    for (int t = 0; t < C; ++t) {
        const size_t src = (size_t)t * slot.n_kv_head * kHeadDim + hk * kHeadDim + d;
        append_one<FMT>(slot, pos0 + t, hk, d, k[src], v[src]);
    }
}

__global__ void ink_kv_quant_e4m3(const float* __restrict__ src,
                                  unsigned char* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = ink::e4m3_encode(src[i]);
}

}  // namespace

extern "C" {

void inkwell_kv_append_f16(const float* kcur, const float* vcur, const int* pos,
                           const InkKvSlot* slot, float* dep, void* stream) {
    ink_kv_append<ink::kF16><<<dim3((unsigned)slot->n_kv_head), kHeadDim, 0,
                               (cudaStream_t)stream>>>(kcur, vcur, pos, *slot, dep);
}

void inkwell_kv_append_e4m3(const float* kcur, const float* vcur, const int* pos,
                            const InkKvSlot* slot, float* dep, void* stream) {
    ink_kv_append<ink::kE4M3><<<dim3((unsigned)slot->n_kv_head), kHeadDim, 0,
                                (cudaStream_t)stream>>>(kcur, vcur, pos, *slot, dep);
}

void inkwell_kv_write_batch_f16(const float* k, const float* v,
                                const InkKvSlot* slot, int C, int pos0,
                                void* stream) {
    ink_kv_write_batch<ink::kF16><<<dim3((unsigned)slot->n_kv_head), kHeadDim, 0,
                                    (cudaStream_t)stream>>>(k, v, *slot, C, pos0);
}

void inkwell_kv_write_batch_e4m3(const float* k, const float* v,
                                 const InkKvSlot* slot, int C, int pos0,
                                 void* stream) {
    ink_kv_write_batch<ink::kE4M3><<<dim3((unsigned)slot->n_kv_head), kHeadDim, 0,
                                     (cudaStream_t)stream>>>(k, v, *slot, C, pos0);
}

void inkwell_kv_quant_e4m3(const float* src, unsigned char* dst, int n,
                           void* stream) {
    const int block = 256;
    const int grid = (n + block - 1) / block;
    ink_kv_quant_e4m3<<<grid, block, 0, (cudaStream_t)stream>>>(src, dst, n);
}

}  // extern "C"
