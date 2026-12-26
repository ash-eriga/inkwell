// K8V4 + H128-V4 KV cache quantization and dequantization helpers for Inkling.
//
// Per 128-dim head row (two 64-dim groups, g = 0, 1):
//   * K: symmetric per-group int8 (range [-127, 127]), scale in fp16.
//   * V: normalized 128-point Walsh-Hadamard transform (H128), then asymmetric
//        per-group uint4 (range [0, 15]) packed two nibbles per byte, with
//        (scale, min) in fp16.
//   * Metadata row: 6 fp16 values [ksc0, ksc1, vsc0, vmn0, vsc1, vmn1].

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define INK_KVQ_H128_SCALE 0.08838834764831845f

// In-place normalized 128-point Walsh-Hadamard transform in shared memory.
// Must be called by every thread in the CTA; threads with !active participate
// in the barriers without reading or writing `s`.
__device__ __forceinline__ void ink_had128_smem(float* s, int tid, bool active) {
    for (int step = 1; step < 128; step <<= 1) {
        float v = 0.f;
        if (active) {
            v = (tid & step) ? (s[tid - step] - s[tid]) : (s[tid] + s[tid + step]);
        }
        __syncthreads();
        if (active) s[tid] = v;
        __syncthreads();
    }
    if (active) s[tid] *= INK_KVQ_H128_SCALE;
    __syncthreads();
}

// Quantize one 128-dim K row in shared memory to 128 signed int8s and
// meta[0..1] = [ksc0, ksc1]. Must be called by every thread in the CTA.
__device__ __forceinline__ void ink_k8v4_quantize_k(
        float* s_k, int tid, signed char* dst_k, __half* dst_m) {
    __shared__ float smx[128];
    __shared__ float sksc[2];
    if (tid < 128) smx[tid] = fabsf(s_k[tid]);
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < 128 && (tid & 63) < s) {
            smx[tid] = fmaxf(smx[tid], smx[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0 || tid == 64) {
        const int g = tid >> 6;
        const __half ksc_h = __float2half_rn(__fdiv_rn(smx[tid], 127.f));
        sksc[g] = __half2float(ksc_h);
    }
    __syncthreads();
    if (tid < 128) {
        const int g = tid >> 6;
        const float ksc = sksc[g];
        const float den = (ksc == 0.f) ? 1.f : ksc;
        dst_k[tid] = (signed char)min(127, max(-127, (int)nearbyintf(__fdiv_rn(s_k[tid], den))));
    }
    if (tid == 0) {
        dst_m[0] = __float2half_rn(sksc[0]);
        dst_m[1] = __float2half_rn(sksc[1]);
    }
}

// Rotate one 128-dim V row in shared memory by H128 in place, then quantize
// to 64 packed nibble bytes and meta[2..5] = [vsc0, vmn0, vsc1, vmn1].
// Must be called by every thread in the CTA.
__device__ __forceinline__ void ink_k8v4_quantize_v(
        float* s_v, int tid, unsigned char* dst_v, __half* dst_m) {
    __shared__ float smn[128];
    __shared__ float smx[128];
    __shared__ float svsc[2];
    __shared__ float svmn[2];
    __shared__ unsigned char qv[128];
    ink_had128_smem(s_v, tid, tid < 128);
    if (tid < 128) {
        smn[tid] = s_v[tid];
        smx[tid] = s_v[tid];
    }
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < 128 && (tid & 63) < s) {
            smn[tid] = fminf(smn[tid], smn[tid + s]);
            smx[tid] = fmaxf(smx[tid], smx[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0 || tid == 64) {
        const int g = tid >> 6;
        const float mn = smn[tid];
        const float mx = smx[tid];
        const __half vsc_h = __float2half_rn(__fdiv_rn(mx - mn, 15.f));
        const __half vmn_h = __float2half_rn(mn);
        svsc[g] = __half2float(vsc_h);
        svmn[g] = __half2float(vmn_h);
    }
    __syncthreads();
    if (tid < 128) {
        const int g = tid >> 6;
        const float vsc = svsc[g];
        const float vmn = svmn[g];
        const float den = (vsc == 0.f) ? 1.f : vsc;
        qv[tid] = (unsigned char)min(15, max(0, (int)nearbyintf(__fdiv_rn(s_v[tid] - vmn, den))));
    }
    __syncthreads();
    if (tid < 64) {
        dst_v[tid] = (unsigned char)(qv[2 * tid] | (qv[2 * tid + 1] << 4));
    }
    if (tid == 0) {
        dst_m[2] = __float2half_rn(svsc[0]);
        dst_m[3] = __float2half_rn(svmn[0]);
        dst_m[4] = __float2half_rn(svsc[1]);
        dst_m[5] = __float2half_rn(svmn[1]);
    }
}

// Load and dequantize four consecutive head dimensions (d0 = lane * 4) of one
// K8V4 K/V/meta row pair into kval[0..3] and (H128-rotated) vval[0..3].
__device__ __forceinline__ void ink_k8v4_load4(
        const void* k_row, const void* v_row, const void* m_row,
        int lane, float kval[4], float vval[4]) {
    const int d0 = lane * 4;
    const int grp = d0 >> 6;
    const unsigned int kb = __ldcs((const unsigned int*)((const unsigned char*)k_row + d0));
    const unsigned short vb = *(const unsigned short*)((const unsigned char*)v_row + lane * 2);
    const __half* mh = (const __half*)m_row;
    const float ksc = __half2float(__ldg(mh + grp));
    const float vsc = __half2float(__ldg(mh + 2 + 2 * grp));
    const float vmn = __half2float(__ldg(mh + 3 + 2 * grp));
    kval[0] = (float)(signed char)(kb & 0xffu) * ksc;
    kval[1] = (float)(signed char)((kb >> 8) & 0xffu) * ksc;
    kval[2] = (float)(signed char)((kb >> 16) & 0xffu) * ksc;
    kval[3] = (float)(signed char)((kb >> 24) & 0xffu) * ksc;
    vval[0] = (float)(vb & 0xfu) * vsc + vmn;
    vval[1] = (float)((vb >> 4) & 0xfu) * vsc + vmn;
    vval[2] = (float)((vb >> 8) & 0xfu) * vsc + vmn;
    vval[3] = (float)((vb >> 12) & 0xfu) * vsc + vmn;
}
