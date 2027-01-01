// K8V4 KV cache quantization and dequantization helpers for Inkling.
//
// Per 128-dim head row (two 64-dim groups, g = 0, 1):
//   * K: optional normalized 128-point Walsh-Hadamard transform (H128, paired
//        with H128 on Q), then symmetric per-group int8 ([-127, 127]), scale
//        in fp16.
//   * V: either H128-V4 (when hv_rot != 0), or PatternKV-V4 (online K-means
//        pattern subtraction with min-max z-test when pkv buffers are active),
//        then asymmetric per-group uint4 ([0, 15]) packed two nibbles per byte,
//        with (scale, min) in fp16.
//   * Metadata row: 6 fp16 values [ksc0, ksc1, vsc0, vmn0, vsc1, vmn1].

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define INK_KVQ_H128_SCALE 0.08838834764831845f
#define INK_PKV_MAX_PAT 16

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

// In-place normalized 128-point Walsh-Hadamard transform across one warp.
// Lane `lane` holds the four contiguous elements [lane*4 + 0..3].
// Matches `ink_had128_smem` butterfly order bit-for-bit.
__device__ __forceinline__ void ink_had128_lane4(float v[4], int lane) {
#pragma unroll
    for (int s = 1; s < 4; s <<= 1) {
        float u[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            u[i] = (i & s) ? (v[i ^ s] - v[i]) : (v[i] + v[i ^ s]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = u[i];
    }
    const int ebase = lane * 4;
#pragma unroll
    for (int s = 4; s < 128; s <<= 1) {
        const int mask = s >> 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = ((ebase + i) & s) ? (o - v[i]) : (v[i] + o);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= INK_KVQ_H128_SCALE;
}

// Quantize one 128-dim K row in shared memory (optionally H128-rotated when
// `hk_rot != 0`) to 128 signed int8s and meta[0..1] = [ksc0, ksc1].
// Must be called by every thread in the CTA.
__device__ __forceinline__ void ink_k8v4_quantize_k(
        float* s_k, int tid, signed char* dst_k, __half* dst_m, int hk_rot) {
    __shared__ float smx[128];
    __shared__ float sksc[2];
    if (hk_rot != 0) {
        ink_had128_smem(s_k, tid, tid < 128);
    }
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

// Transform one 128-dim V row in shared memory (H128 when `hv_rot != 0`, or
// PatternKV-V4 residual subtraction when pattern buffers are live), then
// quantize to 64 packed nibble bytes and meta[2..5] = [vsc0, vmn0, vsc1, vmn1].
// Must be called by every thread in the CTA (at least 128 threads).
__device__ __forceinline__ void ink_k8v4_quantize_v(
        float* s_v, int tid, unsigned char* dst_v, __half* dst_m, int hv_rot,
        const float* pkv_pat_h, unsigned char* pkv_idx_row,
        const int* pkv_npat_h) {
    __shared__ float smn[128];
    __shared__ float smx[128];
    __shared__ float svsc[2];
    __shared__ float svmn[2];
    __shared__ unsigned char qv[128];
    __shared__ float pkv_wmn[4];
    __shared__ float pkv_wmx[4];
    __shared__ float pkv_raw_rng;
    __shared__ float pkv_best_rng;
    __shared__ int pkv_best_p;
    if (hv_rot != 0) {
        ink_had128_smem(s_v, tid, tid < 128);
    } else if (pkv_pat_h != nullptr && pkv_idx_row != nullptr
               && pkv_npat_h != nullptr && pkv_npat_h[0] > 0) {
        const int npat = min(pkv_npat_h[0], INK_PKV_MAX_PAT);
        const int wid = tid >> 5;
        const int lane = tid & 31;
        const float vv = (tid < 128) ? s_v[tid] : 0.f;
        if (tid < 128) {
            float mn = vv, mx = vv;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            }
            if (lane == 0) {
                pkv_wmn[wid] = mn;
                pkv_wmx[wid] = mx;
            }
        }
        __syncthreads();
        if (tid == 0) {
            const float mn = fminf(fminf(pkv_wmn[0], pkv_wmn[1]),
                                   fminf(pkv_wmn[2], pkv_wmn[3]));
            const float mx = fmaxf(fmaxf(pkv_wmx[0], pkv_wmx[1]),
                                   fmaxf(pkv_wmx[2], pkv_wmx[3]));
            pkv_raw_rng = mx - mn;
            pkv_best_rng = pkv_raw_rng;
            pkv_best_p = -1;
        }
        __syncthreads();
        for (int p = 0; p < npat; ++p) {
            if (tid < 128) {
                const float r = vv - __ldg(pkv_pat_h + (size_t)p * 128 + tid);
                float mn = r, mx = r;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                }
                if (lane == 0) {
                    pkv_wmn[wid] = mn;
                    pkv_wmx[wid] = mx;
                }
            }
            __syncthreads();
            if (tid == 0) {
                const float mn = fminf(fminf(pkv_wmn[0], pkv_wmn[1]),
                                       fminf(pkv_wmn[2], pkv_wmn[3]));
                const float mx = fmaxf(fmaxf(pkv_wmx[0], pkv_wmx[1]),
                                       fmaxf(pkv_wmx[2], pkv_wmx[3]));
                const float rng = mx - mn;
                if (rng < pkv_best_rng) {
                    pkv_best_rng = rng;
                    pkv_best_p = p;
                }
            }
            __syncthreads();
        }
        const int best_p = pkv_best_p;
        if (best_p >= 0 && pkv_best_rng <= 0.90f * pkv_raw_rng) {
            if (tid < 128) {
                s_v[tid] = vv - __ldg(pkv_pat_h + (size_t)best_p * 128 + tid);
            }
            if (tid == 0) *pkv_idx_row = (unsigned char)best_p;
        } else if (tid == 0) {
            *pkv_idx_row = 255u;
        }
        __syncthreads();
    } else if (pkv_idx_row != nullptr && tid == 0) {
        *pkv_idx_row = 255u;
    }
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
// K8V4 K/V/meta row pair into kval[0..3] and vval[0..3]. When PatternKV
// buffers are supplied and pkv_idx_h[row] < 16, adds the mined pattern back.
__device__ __forceinline__ void ink_k8v4_load4(
        const void* k_row, const void* v_row, const void* m_row,
        const float* pkv_pat_h, const unsigned char* pkv_idx_h,
        int row, int lane, float kval[4], float vval[4]) {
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
    vval[0] = fmaf((float)(vb & 0xfu), vsc, vmn);
    vval[1] = fmaf((float)((vb >> 4) & 0xfu), vsc, vmn);
    vval[2] = fmaf((float)((vb >> 8) & 0xfu), vsc, vmn);
    vval[3] = fmaf((float)((vb >> 12) & 0xfu), vsc, vmn);
    if (pkv_pat_h != nullptr && pkv_idx_h != nullptr) {
        const unsigned int pid = (unsigned int)__ldg(pkv_idx_h + row);
        if (pid < (unsigned int)INK_PKV_MAX_PAT) {
            const float* pp = pkv_pat_h + (size_t)pid * 128 + d0;
            vval[0] += __ldg(pp + 0);
            vval[1] += __ldg(pp + 1);
            vval[2] += __ldg(pp + 2);
            vval[3] += __ldg(pp + 3);
        }
    }
}

// Bit-exact K8V4 GQA-3 online-softmax step shared by B=1 `ink_attn_splitw`
// and B=2..4 `spec_attn_splitw_k8v4_b2`. Explicit IEEE/FMA intrinsics pin
// rounding identically across TUs compiled with `-ffp-contract=fast`.
__device__ __forceinline__ void ink_k8v4_dot_step(
        const float qr[3][4], const float kval[4], const float vval[4],
        const float* bias_base, int b_s2, int qbase, int gc, int j,
        float scale, float mk, float mst[3], float lst[3], float acc[3][4]) {
    float a[3] = {};
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        if (g < gc) {
            a[g] = fmaf(qr[g][3], kval[3],
                        fmaf(qr[g][2], kval[2],
                             fmaf(qr[g][1], kval[1], __fmul_rn(qr[g][0], kval[0]))));
        }
    }
    for (int g = 0; g < gc; ++g) {
        for (int o = 16; o > 0; o >>= 1) {
            a[g] = __fadd_rn(a[g], __shfl_xor_sync(0xffffffffu, a[g], o));
        }
    }
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        if (g >= gc) continue;
        const float bval = __ldg(&bias_base[static_cast<size_t>(j) + static_cast<size_t>(qbase + g) * b_s2]);
        const float sc = __fadd_rn(fmaf(a[g], scale, bval), mk);
        if (!(sc > -1e29f)) continue;
        const float mold = mst[g];
        if (sc > mold) {
            const float c = expf(__fsub_rn(mold, sc));
            mst[g] = sc;
            lst[g] = fmaf(lst[g], c, 1.f);
#pragma unroll
            for (int f = 0; f < 4; ++f) acc[g][f] = fmaf(acc[g][f], c, vval[f]);
        } else {
            const float p = expf(__fsub_rn(sc, mold));
            lst[g] = __fadd_rn(lst[g], p);
#pragma unroll
            for (int f = 0; f < 4; ++f) acc[g][f] = fmaf(p, vval[f], acc[g][f]);
        }
    }
}

// Bit-exact 2-warp partial merge shared by B=1 `ink_attn_splitw<INK_KV_K8V4>`
// and B=2..4 `spec_attn_splitw_k8v4_b2`.
__device__ __forceinline__ void ink_k8v4_merge_partial(
        float* pb, float m0, float l0, const float* a0,
        float m1, float l1, const float acc1[4], int lane, int d0) {
    const float mx = fmaxf(m0, m1);
    const float w0 = expf(__fsub_rn(m0, mx));
    const float w1 = expf(__fsub_rn(m1, mx));
    if (lane == 0) {
        pb[0] = mx;
        pb[1] = fmaf(l1, w1, __fmul_rn(l0, w0));
    }
#pragma unroll
    for (int f = 0; f < 4; ++f) {
        pb[2 + d0 + f] = fmaf(acc1[f], w1, __fmul_rn(a0[d0 + f], w0));
    }
}
