// Qwen4 DeltaNet (gated linear attention) kernels: 30 of the 40 layers are
// recurrent. Ported from Prometheus kernels/cuda/qwen4_deltanet.cu.
//
// Per layer and token:
//   qkv = silu(conv1d_k4(qkv, ring))            inkwell_qwen4_conv1d_ring
//   g   = -A_log.exp() * softplus(alpha + dt_bias), beta = sigmoid(b)
//                                              inkwell_qwen4_deltanet_gate
//   S   = S * exp(g) + k (x) ((v - S^T k) * beta)
//   out = (S^T q) / sqrt(dk)                    inkwell_qwen4_deltanet_step
//   out = rmsnorm_128(out, ssm_norm) * f(z)     inkwell_qwen4_gated_rmsnorm
//
// Two algebraic identities keep the 128x128 f32 state in registers:
// `S *= exp(g)` is folded into the k/q products instead of a pass over S, and
// `out = S_new^T q` is expanded to `decay*(S_old^T q) + delta*(k.q)`. Both are
// exact; only the f32 summation order differs from the reference.

#include "qwen4.h"
#include "qwen4_common.cuh"
#include <cstdint>
#include <cstdlib>

static inline bool q4_dn_aligned16(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & 15) == 0;
}

__device__ __forceinline__ void q4_warp_sum2(float& a, float& b) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ta = __shfl_xor_sync(0xffffffffu, a, off);
        const float tb = __shfl_xor_sync(0xffffffffu, b, off);
        a += ta;
        b += tb;
    }
}

// ---------------------------------------------------------------------------
// Causal depthwise conv1d over `channels` with the k-1 taps in a ring.
//
// The shift form moves 2 x channels x 4 B of state every call to re-centre
// taps that only ever grow at one end. The ring holds the same values and moves
// nothing: tap `j` (0 = oldest) of token `pos` lives in slot `(pos + j) % taps`,
// and the newest input overwrites the slot whose value just aged out. Same
// ascending `j`, same weights, so the output is bit-identical to the shift form.
// ---------------------------------------------------------------------------
template <bool K4>
__global__ void q4_conv1d_ring_kernel(float* __restrict__ state, const float* __restrict__ x,
                                      const float* __restrict__ w, float* __restrict__ out,
                                      int c_n, int k, unsigned pos) {
    const unsigned taps = K4 ? 3u : (unsigned)(k - 1);
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < c_n; c += blockDim.x * gridDim.x) {
        const float xv = x[c];
        float acc = 0.0f;
        if (K4) {
            const float4 w4 = reinterpret_cast<const float4*>(w)[c];
            const unsigned p0 = pos % 3u;
            const unsigned p1 = (p0 == 2u) ? 0u : (p0 + 1u);
            const unsigned p2 = (p1 == 2u) ? 0u : (p1 + 1u);
            acc = w4.x * state[(int)p0 * c_n + c] + w4.y * state[(int)p1 * c_n + c] +
                  w4.z * state[(int)p2 * c_n + c] + w4.w * xv;
            out[c] = acc / (1.0f + expf(-acc));
            state[(int)p0 * c_n + c] = xv;
        } else {
            for (int j = 0; j < k - 1; ++j) {
                const unsigned slot = (pos + (unsigned)j) % taps;
                acc += w[j + k * c] * state[(int)slot * c_n + c];
            }
            acc += w[(k - 1) + k * c] * xv;
            out[c] = acc / (1.0f + expf(-acc));
            state[(int)(pos % taps) * c_n + c] = xv;
        }
    }
}

// The same conv over a whole chunk: one thread owns one channel and walks the
// rows in token order, so row t gets the bits its own launch would have written.
struct Q4ConvSnaps { float* ptr[4]; };

template <bool SNAP = false, bool K4 = false>
__global__ void q4_conv1d_rows_kernel(float* __restrict__ state, const float* __restrict__ x,
                                      const float* __restrict__ w, float* __restrict__ out,
                                      int c_n, int k, unsigned pos0, int rows,
                                      long long x_pitch, long long o_pitch, Q4ConvSnaps snaps) {
    const unsigned taps = K4 ? 3u : (unsigned)(k - 1);
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < c_n; c += blockDim.x * gridDim.x) {
        if (K4) {
            // Load all 4 taps in one coalesced float4 LDG.128 and keep the 3
            // ring taps live in registers across all rows.
            const float4 w4 = reinterpret_cast<const float4*>(w)[c];
            const unsigned p0 = pos0 % 3u;
            const unsigned p1 = (p0 == 2u) ? 0u : (p0 + 1u);
            const unsigned p2 = (p1 == 2u) ? 0u : (p1 + 1u);
            float t0 = state[(int)p0 * c_n + c];
            float t1 = state[(int)p1 * c_n + c];
            float t2 = state[(int)p2 * c_n + c];
            for (int t = 0; t < rows; ++t) {
                if (SNAP && t > 0) {
                    const unsigned q0 = (pos0 + (unsigned)t) % 3u;
                    const unsigned q1 = (q0 == 2u) ? 0u : (q0 + 1u);
                    const unsigned q2 = (q1 == 2u) ? 0u : (q1 + 1u);
                    float* sp = snaps.ptr[t - 1];
                    sp[(int)q0 * c_n + c] = t0;
                    sp[(int)q1 * c_n + c] = t1;
                    sp[(int)q2 * c_n + c] = t2;
                }
                const float xv = x[(long long)t * x_pitch + c];
                const float acc = w4.x * t0 + w4.y * t1 + w4.z * t2 + w4.w * xv;
                out[(long long)t * o_pitch + c] = acc / (1.0f + expf(-acc));
                t0 = t1;
                t1 = t2;
                t2 = xv;
            }
            const unsigned e0 = (pos0 + (unsigned)rows) % 3u;
            const unsigned e1 = (e0 == 2u) ? 0u : (e0 + 1u);
            const unsigned e2 = (e1 == 2u) ? 0u : (e1 + 1u);
            state[(int)e0 * c_n + c] = t0;
            state[(int)e1 * c_n + c] = t1;
            state[(int)e2 * c_n + c] = t2;
        } else {
            for (int t = 0; t < rows; ++t) {
                if (SNAP && t > 0) {
                    for (unsigned j = 0; j < taps; ++j)
                        snaps.ptr[t - 1][j * c_n + c] = state[j * c_n + c];
                }
                const unsigned pos = pos0 + (unsigned)t;
                const float* xr = x + (long long)t * x_pitch;
                float acc = 0.0f;
                for (int j = 0; j < k - 1; ++j) {
                    const unsigned slot = (pos + (unsigned)j) % taps;
                    acc += w[j + k * c] * state[(int)slot * c_n + c];
                }
                acc += w[(k - 1) + k * c] * xr[c];
                out[(long long)t * o_pitch + c] = acc / (1.0f + expf(-acc));
                state[(int)(pos % taps) * c_n + c] = xr[c];
            }
        }
    }
}

// Ring snapshot / rewind: the whole ring state block, one launch.
__global__ void q4_conv_copy_kernel(float* __restrict__ dst, const float* __restrict__ src,
                                    int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = src[i];
    }
}

__global__ void q4_conv_copy_f4_kernel(float4* __restrict__ dst, const float4* __restrict__ src,
                                       int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        dst[i] = src[i];
    }
}

// ---------------------------------------------------------------------------
// The two per-head scalars of the delta rule, for `rows` tokens:
//   beta[v] = sigmoid(ba[v]),  gate[v] = softplus(ba[n + v] + dt_bias[v]) * a[v]
// The linear branch past 20 keeps the f32 exponent range. The step kernels
// apply exp() to `gate` and take `beta` already sigmoided.
// ---------------------------------------------------------------------------
__global__ void q4_deltanet_gate_rows_kernel(const float* __restrict__ ba,
                                             const float* __restrict__ dt_bias,
                                             const float* __restrict__ a,
                                             float* __restrict__ beta, float* __restrict__ gate,
                                             int n, int rows, long long ba_pitch,
                                             long long g_pitch) {
    const int row = blockIdx.y;
    if (row >= rows) {
        return;
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float* b = ba + (long long)row * ba_pitch;
    beta[(long long)row * g_pitch + i] = 1.0f / (1.0f + expf(-b[i]));
    const float x = b[n + i] + dt_bias[i];
    const float sp = x > 20.0f ? x : log1pf(expf(x));
    gate[(long long)row * g_pitch + i] = sp * a[i];
}

// ---------------------------------------------------------------------------
// out = rmsnorm_dh(x) * w * f(z) per head-block, `SILU` picking silu (the ggml
// DeltaNet convention) over sigmoid (the block norm this model reproduces).
// ---------------------------------------------------------------------------
// Fast float4 warp-per-head gated RMSNorm for the model head width (dh == 128).
// 4 warps (4 heads) per block, zero barriers, single read of x kept in regs.
template <bool SILU>
__global__ void q4_gated_rmsnorm_128_kernel(const float* __restrict__ x,
                                            const float* __restrict__ z,
                                            const float* __restrict__ w,
                                            float* __restrict__ out,
                                            int n_heads, int rows, float eps, int z_off,
                                            long long x_pitch, long long z_pitch,
                                            long long o_pitch) {
    const int idx = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
    if (idx >= n_heads * rows) {
        return;
    }
    const int row = idx / n_heads;
    const int h = idx - row * n_heads;
    const int lane = threadIdx.x & 31;

    const float4 xv =
        reinterpret_cast<const float4*>(x + (long long)row * x_pitch + (long long)h * 128)[lane];
    const float s = q4_warp_sum(fmaf(xv.w, xv.w, fmaf(xv.z, xv.z, fmaf(xv.y, xv.y, xv.x * xv.x))));
    const float inv = rsqrtf(s * (1.0f / 128.0f) + eps);
    const float4 zv = reinterpret_cast<const float4*>(
        z + (long long)row * z_pitch + z_off + (long long)h * 128)[lane];
    const float4 wv = reinterpret_cast<const float4*>(w)[lane];
    const float gx = SILU ? zv.x / (1.0f + expf(-zv.x)) : 1.0f / (1.0f + expf(-zv.x));
    const float gy = SILU ? zv.y / (1.0f + expf(-zv.y)) : 1.0f / (1.0f + expf(-zv.y));
    const float gz = SILU ? zv.z / (1.0f + expf(-zv.z)) : 1.0f / (1.0f + expf(-zv.z));
    const float gw = SILU ? zv.w / (1.0f + expf(-zv.w)) : 1.0f / (1.0f + expf(-zv.w));
    reinterpret_cast<float4*>(out + (long long)row * o_pitch + (long long)h * 128)[lane] =
        make_float4(xv.x * inv * wv.x * gx, xv.y * inv * wv.y * gy,
                    xv.z * inv * wv.z * gz, xv.w * inv * wv.w * gw);
}

template <bool SILU>
__global__ void q4_gated_rmsnorm_kernel(const float* __restrict__ x,
                                        const float* __restrict__ z,
                                        const float* __restrict__ w, float* __restrict__ out,
                                        int n_heads, int dh, int rows, float eps, int z_off,
                                        long long x_pitch, long long z_pitch,
                                        long long o_pitch) {
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    if (h >= n_heads || row >= rows) {
        return;
    }
    const float* xh = x + (long long)row * x_pitch + (long long)h * dh;
    const float* zh = z + (long long)row * z_pitch + z_off + (long long)h * dh;
    float* oh = out + (long long)row * o_pitch + (long long)h * dh;

    __shared__ float red[33];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < dh; i += blockDim.x) {
        const float v = xh[i];
        sum += v * v;
    }
    const float total = q4_block_sum(sum, red);
    const float inv = rsqrtf(total / (float)dh + eps);
    for (int i = threadIdx.x; i < dh; i += blockDim.x) {
        const float zv = zh[i];
        const float g = SILU ? zv / (1.0f + expf(-zv)) : 1.0f / (1.0f + expf(-zv));
        oh[i] = xh[i] * inv * w[i] * g;
    }
}

// ---------------------------------------------------------------------------
// One delta-rule step, state read once instead of twice.
//
// A warp holds one state row in registers across both halves: the dot and the
// rank-1 update see the same values, so the second read of the 64 KiB block is
// not needed, and `delta[j]` is formed from that warp's own `kdot` -- no shared
// arrays, three barriers. Comments in the donor's version record the
// expression-by-expression proof that this is the two-pass kernel's bits.
//
// `COMMIT = false` is the speculator's arm: the update is withheld and its three
// ingredients go to `pending`, so a rejected draft needs no copy to undo. `out`
// never depends on the write-back, so a draft's output is exact either way.
// `inkwell_qwen4_deltanet_fold` applies the withheld update with the same
// expression, which is what keeps a deferred step bit-identical to a committed
// one.
//
// pending layout per slot: `decay[n_vh] | delta[n_vh][dv] | ks[n_kh][dk]`.
// ---------------------------------------------------------------------------
template <int DK, int DV, bool COMMIT>
__global__ void q4_deltanet_step_kernel(float* __restrict__ state, const float* __restrict__ q,
                                        const float* __restrict__ k, const float* __restrict__ v,
                                        const float* __restrict__ gate,
                                        const float* __restrict__ beta, float* __restrict__ out,
                                        float* __restrict__ pending, int n_kh, int n_vh,
                                        float l2_eps) {
    constexpr int WARPS = 8;
    constexpr int ROWS_PER_WARP = DV / WARPS;
    constexpr int DK4 = DK / 4;

    __shared__ __align__(16) float4 qs4[DK4];
    __shared__ __align__(16) float4 ks4[DK4];
    __shared__ float kappa_s;

    const int vh = blockIdx.x;
    // The checkpoint's value heads are grouped in pairs per key head (the HF
    // repeat-interleave order), not tiled: v slot j reads key head j / rep.
    const int kh = vh / (n_vh / n_kh);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // One warp L2-normalises q and k with float4 LDG.128/STS.128 and computes
    // kappa directly in registers: one block barrier total.
    if (warp == 0) {
        const float4 qv = reinterpret_cast<const float4*>(q + (long long)kh * DK)[lane];
        const float4 kv = reinterpret_cast<const float4*>(k + (long long)kh * DK)[lane];
        float sq = fmaf(qv.w, qv.w, fmaf(qv.z, qv.z, fmaf(qv.y, qv.y, qv.x * qv.x)));
        float sk = fmaf(kv.w, kv.w, fmaf(kv.z, kv.z, fmaf(kv.y, kv.y, kv.x * kv.x)));
        q4_warp_sum2(sq, sk);
        const float inv_q = 1.0f / fmaxf(sqrtf(sq), l2_eps);
        const float inv_k = 1.0f / fmaxf(sqrtf(sk), l2_eps);
        const float4 qn = make_float4(qv.x * inv_q, qv.y * inv_q, qv.z * inv_q, qv.w * inv_q);
        const float4 kn = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
        qs4[lane] = qn;
        ks4[lane] = kn;
        const float kp =
            q4_warp_sum(fmaf(kn.w, qn.w, fmaf(kn.z, qn.z, fmaf(kn.y, qn.y, kn.x * qn.x))));
        if (lane == 0) {
            kappa_s = kp;
        }
        if (!COMMIT && blockIdx.y == 0 && vh % (n_vh / n_kh) == 0) {
            float* dst_k = pending + n_vh + n_vh * DV + (long long)kh * DK + lane * 4;
            dst_k[0] = kn.x;
            dst_k[1] = kn.y;
            dst_k[2] = kn.z;
            dst_k[3] = kn.w;
        }
    }
    __syncthreads();

    const float kappa = kappa_s;
    const float decay = expf(gate[vh]);
    const float beta_v = beta[vh];
    const float inv_dk = rsqrtf((float)DK);

    if (!COMMIT && blockIdx.y == 0 && threadIdx.x == 0) {
        pending[vh] = decay;
    }

    const int j0 = (int)(blockIdx.y * WARPS + warp) * ROWS_PER_WARP;
    float4* __restrict__ row4 =
        reinterpret_cast<float4*>(state + ((long long)vh * DV + j0) * DK) + lane;
    float4 s = row4[0];
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        float4 s_next;
        if (r + 1 < ROWS_PER_WARP) {
            s_next = row4[DK4];
        }
        const int j = j0 + r;
        const float4 k4 = ks4[lane];
        const float4 q4 = qs4[lane];
        const float d0 = s.x * decay;
        const float d1 = s.y * decay;
        const float d2 = s.z * decay;
        const float d3 = s.w * decay;
        float ak = fmaf(d3, k4.w, fmaf(d2, k4.z, fmaf(d1, k4.y, d0 * k4.x)));
        float aq = fmaf(d3, q4.w, fmaf(d2, q4.z, fmaf(d1, q4.y, d0 * q4.x)));
        q4_warp_sum2(ak, aq);
        const float dj = (__ldg(v + (long long)vh * DV + j) - ak) * beta_v;
        if (COMMIT) {
            row4[0] = make_float4(fmaf(s.x, decay, k4.x * dj), fmaf(s.y, decay, k4.y * dj),
                                  fmaf(s.z, decay, k4.z * dj), fmaf(s.w, decay, k4.w * dj));
        } else if (lane == 0) {
            pending[n_vh + (long long)vh * DV + j] = dj;
        }
        if (lane == 0) {
            out[(long long)vh * DV + j] = (aq + dj * kappa) * inv_dk;
        }
        row4 += DK4;
        if (r + 1 < ROWS_PER_WARP) {
            s = s_next;
        }
    }
}

// ---------------------------------------------------------------------------
// Up to four verify rows in one pass over the state.
//
// The rows are dependent (row j's dots read the state row j-1 leaves behind) but
// they can share the state traffic. Row 0 commits -- its value is what goes back
// to memory -- and every later row updates the registers (so the next row sees
// it) while staging its own rank-1 update into its own pending slot. The caller
// folds slots 1..=accepted and never touches the rest, which is what a reject
// does today. Every expression is the single-row kernel's, in its order, so M
// rows return the same bits as M sequential launches.
// ---------------------------------------------------------------------------
#define Q4_DN_MAX_ROWS 5

// The rows' 24 pointers ride in one POD launch parameter: no upload buffer and
// no stream ordering to reason about.
struct Q4DnRows {
    const float* q[Q4_DN_MAX_ROWS];
    const float* k[Q4_DN_MAX_ROWS];
    const float* v[Q4_DN_MAX_ROWS];
    const float* gate[Q4_DN_MAX_ROWS];
    const float* beta[Q4_DN_MAX_ROWS];
    float* out[Q4_DN_MAX_ROWS];
};

template <int DK, int DV, int M, bool COMMIT>
__device__ __forceinline__ void q4_deltanet_multi(float* __restrict__ state, const Q4DnRows rows,
                                                  float* __restrict__ pending, int pending_stride,
                                                  int n_kh, int n_vh, float l2_eps) {
    constexpr int WARPS = 8;
    constexpr int ROWS_PER_WARP = DV / WARPS;
    constexpr int DK4 = DK / 4;

    __shared__ __align__(16) float4 qs4[M][DK4];
    __shared__ __align__(16) float4 ks4[M][DK4];
    __shared__ float kappa_s[M];
    __shared__ float decay_s[M];
    __shared__ float beta_s[M];

    const int vh = blockIdx.x;
    // The checkpoint's value heads are grouped in pairs per key head (the HF
    // repeat-interleave order), not tiled: v slot j reads key head j / rep.
    const int kh = vh / (n_vh / n_kh);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // One warp per row normalises q/k in parallel via float4 LDG.128/STS.128
    // and computes kappa in registers: one block barrier total.
    if (warp < M) {
        const float4 qv = reinterpret_cast<const float4*>(rows.q[warp] + (long long)kh * DK)[lane];
        const float4 kv = reinterpret_cast<const float4*>(rows.k[warp] + (long long)kh * DK)[lane];
        float sq = fmaf(qv.w, qv.w, fmaf(qv.z, qv.z, fmaf(qv.y, qv.y, qv.x * qv.x)));
        float sk = fmaf(kv.w, kv.w, fmaf(kv.z, kv.z, fmaf(kv.y, kv.y, kv.x * kv.x)));
        q4_warp_sum2(sq, sk);
        const float inv_q = 1.0f / fmaxf(sqrtf(sq), l2_eps);
        const float inv_k = 1.0f / fmaxf(sqrtf(sk), l2_eps);
        const float4 qn = make_float4(qv.x * inv_q, qv.y * inv_q, qv.z * inv_q, qv.w * inv_q);
        const float4 kn = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
        qs4[warp][lane] = qn;
        ks4[warp][lane] = kn;
        const float kp =
            q4_warp_sum(fmaf(kn.w, qn.w, fmaf(kn.z, qn.z, fmaf(kn.y, qn.y, kn.x * qn.x))));
        const float dec = expf(rows.gate[warp][vh]);
        if (lane == 0) {
            kappa_s[warp] = kp;
            decay_s[warp] = dec;
            beta_s[warp] = rows.beta[warp][vh];
            if (!COMMIT && blockIdx.y == 0 && warp > 0) {
                pending[(long long)(warp - 1) * pending_stride + vh] = dec;
            }
        }
        if (!COMMIT && blockIdx.y == 0 && warp > 0 && vh % (n_vh / n_kh) == 0) {
            float* dst_k = pending + (long long)(warp - 1) * pending_stride + n_vh + n_vh * DV +
                           (long long)kh * DK + lane * 4;
            dst_k[0] = kn.x;
            dst_k[1] = kn.y;
            dst_k[2] = kn.z;
            dst_k[3] = kn.w;
        }
    }
    __syncthreads();

    float decay[M];
    float betav[M];
#pragma unroll
    for (int r = 0; r < M; ++r) {
        decay[r] = decay_s[r];
        betav[r] = beta_s[r];
    }
    const float inv_dk = rsqrtf((float)DK);

    const int j0 = (int)(blockIdx.y * WARPS + warp) * ROWS_PER_WARP;
    float4* __restrict__ row4 =
        reinterpret_cast<float4*>(state + ((long long)vh * DV + j0) * DK) + lane;
    float4 s = row4[0];
    for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
        float4 s_next;
        if (rr + 1 < ROWS_PER_WARP) {
            s_next = row4[DK4];
        }
        const int j = j0 + rr;
        const long long v_idx = (long long)vh * DV + j;
        const long long pend_off = n_vh + v_idx;
#pragma unroll
        for (int r = 0; r < M; ++r) {
            const float dec = decay[r];
            const float4 k4 = ks4[r][lane];
            const float4 q4 = qs4[r][lane];
            const float d0 = s.x * dec;
            const float d1 = s.y * dec;
            const float d2 = s.z * dec;
            const float d3 = s.w * dec;
            float ak = fmaf(d3, k4.w, fmaf(d2, k4.z, fmaf(d1, k4.y, d0 * k4.x)));
            float aq = fmaf(d3, q4.w, fmaf(d2, q4.z, fmaf(d1, q4.y, d0 * q4.x)));
            q4_warp_sum2(ak, aq);
            const float dj = (__ldg(rows.v[r] + v_idx) - ak) * betav[r];
            if (lane == 0) {
                if (!COMMIT && r > 0) {
                    pending[(long long)(r - 1) * pending_stride + pend_off] = dj;
                }
                rows.out[r][v_idx] = (aq + dj * kappa_s[r]) * inv_dk;
            }
            if (COMMIT || r + 1 < M) {
                s.x = fmaf(s.x, dec, k4.x * dj);
                s.y = fmaf(s.y, dec, k4.y * dj);
                s.z = fmaf(s.z, dec, k4.z * dj);
                s.w = fmaf(s.w, dec, k4.w * dj);
            }
            if ((!COMMIT && r == 0) || (COMMIT && r + 1 == M)) {
                row4[0] = s;
            }
        }
        row4 += DK4;
        if (rr + 1 < ROWS_PER_WARP) {
            s = s_next;
        }
    }
}


template <int DK, int DV, int M>
__global__ void q4_deltanet_step_multi_kernel(float* state, Q4DnRows rows,
    float* pending, int pending_stride, int n_kh, int n_vh, float eps) {
    q4_deltanet_multi<DK, DV, M, false>(state, rows, pending, pending_stride, n_kh, n_vh, eps);
}

template <int M>
__device__ __forceinline__ void q4_deltanet_commit_group(float* state, const float* qkv,
    const float* bg, float* out, int base, int n_kh, int n_vh, float eps) {
    Q4DnRows r{};
#pragma unroll
    for (int i = 0; i < M; ++i) {
        const int t = base + i;
        r.q[i] = qkv + (long long)t * (2 * n_kh + n_vh) * 128;
        r.k[i] = r.q[i] + n_kh * 128;
        r.v[i] = r.k[i] + n_kh * 128;
        r.beta[i] = bg + (long long)t * 2 * n_vh;
        r.gate[i] = r.beta[i] + n_vh;
        r.out[i] = out + (long long)t * n_vh * 128;
    }
    q4_deltanet_multi<128, 128, M, true>(state, r, nullptr, 0, n_kh, n_vh, eps);
    // All warps must finish using the shared normalized rows before reuse.
    __syncthreads();
}

__global__ void q4_deltanet_chunk_kernel(float* state, const float* qkv, const float* bg,
    float* out, int rows, int n_kh, int n_vh, float eps) {
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        q4_deltanet_commit_group<4>(state, qkv, bg, out, r, n_kh, n_vh, eps);
    }
    if (rows - r == 3) q4_deltanet_commit_group<3>(state, qkv, bg, out, r, n_kh, n_vh, eps);
    if (rows - r == 2) q4_deltanet_commit_group<2>(state, qkv, bg, out, r, n_kh, n_vh, eps);
}


// Keep four DV rows per warp live across the chunk. The parallel QK dot
// reassociates the grouped kernel's normalized dot, so this path is opt-in.
__global__ void q4_deltanet_resident_kernel(float* state, const float* qkv,
    const float* bg, float* out, int rows, int n_kh, int n_vh, float l2_eps) {
    constexpr int DK = 128;
    constexpr int DV = 128;
    constexpr int ROWS_PER_WARP = 4;
    __shared__ float q_batch[4][DK], k_batch[4][DK];
    __shared__ float kappas[4], decays[4], betas[4];
    const int vh = blockIdx.x;
    const int kh = vh / (n_vh / n_kh);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j0 = (blockIdx.y * 8 + warp) * ROWS_PER_WARP;
    float s[ROWS_PER_WARP][4];
#pragma unroll
    for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
        const float* row = state + ((long long)vh * DV + j0 + rr) * DK;
#pragma unroll
        for (int i = 0; i < 4; ++i) s[rr][i] = row[lane + 32 * i];
    }
    for (int base = 0; base < rows; base += 4) {
        const int batch = min(4, rows - base);
        if (warp < batch) {
            const int t = base + warp;
            const float* q = qkv + (long long)t * (2 * n_kh + n_vh) * DK + kh * DK;
            const float* k = q + n_kh * DK;
            const float* beta = bg + (long long)t * 2 * n_vh;
            float pq = 0.f, pk = 0.f, pqk = 0.f;
            // Preserve the original two-level warp reduction, including the
            // four independent 32-element partials.
#pragma unroll
            for (int stripe = 0; stripe < 4; ++stripe) {
                const float qv = q[stripe * 32 + lane];
                const float kv = k[stripe * 32 + lane];
                const float sq = __shfl_sync(0xffffffffu, q4_warp_sum(qv * qv), 0);
                const float sk = __shfl_sync(0xffffffffu, q4_warp_sum(kv * kv), 0);
                const float sqk = __shfl_sync(0xffffffffu, q4_warp_sum(qv * kv), 0);
                if (lane == stripe) {
                    pq = sq;
                    pk = sk;
                    pqk = sqk;
                }
            }
            const float inv_q = 1.0f / fmaxf(sqrtf(__shfl_sync(0xffffffffu, q4_warp_sum(pq), 0)), l2_eps);
            const float inv_k = 1.0f / fmaxf(sqrtf(__shfl_sync(0xffffffffu, q4_warp_sum(pk), 0)), l2_eps);
            const float kappa = (__shfl_sync(0xffffffffu, q4_warp_sum(pqk), 0) * inv_q) * inv_k;
#pragma unroll
            for (int stripe = 0; stripe < 4; ++stripe) {
                const int at = stripe * 32 + lane;
                q_batch[warp][at] = q[at] * inv_q;
                k_batch[warp][at] = k[at] * inv_k;
            }
            if (lane == 0) {
                kappas[warp] = kappa;
                decays[warp] = expf(beta[n_vh + vh]);
                betas[warp] = beta[vh];
            }
        }
        __syncthreads();
        for (int r = 0; r < batch; ++r) {
            const int t = base + r;
            const float* v = qkv + ((long long)t * (2 * n_kh + n_vh) + 2 * n_kh) * DK;
            float* dst = out + (long long)t * n_vh * DV;
            const float* qs = q_batch[r];
            const float* ks = k_batch[r];
            const float kappa = kappas[r], decay = decays[r], betav = betas[r];
#pragma unroll
            for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
                const int j = j0 + rr;
                float s0 = s[rr][0], s1 = s[rr][1], s2 = s[rr][2], s3 = s[rr][3];
                float acc_k = 0.0f, acc_q = 0.0f;
                const float d0 = s0 * decay;
                const float d1 = s1 * decay;
                const float d2 = s2 * decay;
                const float d3 = s3 * decay;
                acc_k += d0 * ks[lane];
                acc_q += d0 * qs[lane];
                acc_k += d1 * ks[lane + 32];
                acc_q += d1 * qs[lane + 32];
                acc_k += d2 * ks[lane + 64];
                acc_q += d2 * qs[lane + 64];
                acc_k += d3 * ks[lane + 96];
                acc_q += d3 * qs[lane + 96];
                const float ak = q4_warp_sum(acc_k);
                const float aq = q4_warp_sum(acc_q);
                const float dj = (v[(long long)vh * DV + j] - ak) * betav;
                s0 = fmaf(s0, decay, ks[lane] * dj);
                s1 = fmaf(s1, decay, ks[lane + 32] * dj);
                s2 = fmaf(s2, decay, ks[lane + 64] * dj);
                s3 = fmaf(s3, decay, ks[lane + 96] * dj);
                if (lane == 0) {
                    dst[(long long)vh * DV + j] = (aq + dj * kappa) * rsqrtf((float)DK);
                }
                s[rr][0] = s0; s[rr][1] = s1; s[rr][2] = s2; s[rr][3] = s3;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
        float* row = state + ((long long)vh * DV + j0 + rr) * DK;
#pragma unroll
        for (int i = 0; i < 4; ++i) row[lane + 32 * i] = s[rr][i];
    }
}

// ---------------------------------------------------------------------------
// Apply a withheld rank-1 update: state = state * decay + ks (x) delta.
//
// The `fmaf` is the committing step's expression, so folding a deferred step
// leaves the state in exactly the bits that step would have written. Fusing the
// fold into the next step's prologue does not divide out (the next step would
// then dot against a different rounding), which is why this stays a pass.
// ---------------------------------------------------------------------------
template <int DK, int DV>
__global__ void q4_deltanet_fold_kernel(float* __restrict__ state,
                                        const float* __restrict__ pending, int n_vh, int n_kh) {
    constexpr int WARPS = 8;
    constexpr int ROWS_PER_WARP = DV / WARPS;
    constexpr int DK4 = DK / 4;

    const int vh = blockIdx.x;
    // The checkpoint's value heads are grouped in pairs per key head (the HF
    // repeat-interleave order), not tiled: v slot j reads key head j / rep.
    const int kh = vh / (n_vh / n_kh);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // Every warp loads its own float4 of ks once from L1 broadcast: no shared
    // memory and no block barrier.
    const float* kp = pending + n_vh + n_vh * DV + (long long)kh * DK + lane * 4;
    const float4 k4 = make_float4(__ldg(kp + 0), __ldg(kp + 1), __ldg(kp + 2), __ldg(kp + 3));
    const float decay = __ldg(pending + vh);
    const float* dp = pending + n_vh + (long long)vh * DV;

    const int j0 = warp * ROWS_PER_WARP;
    float4* __restrict__ row4 =
        reinterpret_cast<float4*>(state + ((long long)vh * DV + j0) * DK) + lane;
    float4 v = row4[0];
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        float4 v_next;
        if (r + 1 < ROWS_PER_WARP) {
            v_next = row4[DK4];
        }
        const float dj = __ldg(dp + j0 + r);
        row4[0] = make_float4(fmaf(v.x, decay, k4.x * dj), fmaf(v.y, decay, k4.y * dj),
                              fmaf(v.z, decay, k4.z * dj), fmaf(v.w, decay, k4.w * dj));
        row4 += DK4;
        if (r + 1 < ROWS_PER_WARP) {
            v = v_next;
        }
    }
}

static int q4_blocks(int n, int threads) { return (n + threads - 1) / threads; }


// ---------------------------------------------------------------------------
// Fold the accepted prefix of withheld updates across several recurrent layers
// in one pass over each layer's state. Per element and layer, the NS updates are
// chained in ascending slot order with the single-slot fold's exact fmaf
// expression, so the state bits equal NS sequential `q4_deltanet_fold_kernel`
// launches while the state is read and written once instead of NS times.
// ---------------------------------------------------------------------------
#define Q4_DN_MAX_LAYERS 64

struct Q4DnFoldLayer {
    float* state;
    const float* pending;
};

struct Q4DnFoldArgs {
    Q4DnFoldLayer layer[Q4_DN_MAX_LAYERS];
};

template <int DK, int DV, int NS>
__global__ void q4_deltanet_fold_layers_kernel(Q4DnFoldArgs layers, int n_layers,
                                               int pending_stride, int n_vh, int n_kh) {
    constexpr int WARPS = 8;
    constexpr int ROWS_PER_WARP = DV / WARPS;
    constexpr int DK4 = DK / 4;

    const int l = blockIdx.y;
    if (l >= n_layers) {
        return;
    }
    float* __restrict__ state = layers.layer[l].state;
    const float* __restrict__ pending = layers.layer[l].pending;
    const int vh = blockIdx.x;
    // The checkpoint's value heads are grouped in pairs per key head (the HF
    // repeat-interleave order), not tiled: v slot j reads key head j / rep.
    const int kh = vh / (n_vh / n_kh);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // Hoist all NS slots' ks float4 and decay into registers once per warp:
    // zero shared memory, zero barriers, L1-broadcast hit across all warps.
    float4 k4[NS];
    float decay[NS];
#pragma unroll
    for (int s = 0; s < NS; ++s) {
        const float* base = pending + (long long)s * pending_stride;
        const float* kp = base + n_vh + n_vh * DV + (long long)kh * DK + lane * 4;
        k4[s] = make_float4(__ldg(kp + 0), __ldg(kp + 1), __ldg(kp + 2), __ldg(kp + 3));
        decay[s] = __ldg(base + vh);
    }

    const int j0 = warp * ROWS_PER_WARP;
    float4* __restrict__ row4 =
        reinterpret_cast<float4*>(state + ((long long)vh * DV + j0) * DK) + lane;
    float4 v = row4[0];
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        float4 v_next;
        if (r + 1 < ROWS_PER_WARP) {
            v_next = row4[DK4];
        }
        const long long d_off = n_vh + (long long)vh * DV + j0 + r;
#pragma unroll
        for (int s = 0; s < NS; ++s) {
            const float dj = __ldg(pending + (long long)s * pending_stride + d_off);
            const float dec = decay[s];
            v.x = fmaf(v.x, dec, k4[s].x * dj);
            v.y = fmaf(v.y, dec, k4[s].y * dj);
            v.z = fmaf(v.z, dec, k4[s].z * dj);
            v.w = fmaf(v.w, dec, k4[s].w * dj);
        }
        row4[0] = v;
        row4 += DK4;
        if (r + 1 < ROWS_PER_WARP) {
            v = v_next;
        }
    }
}

// ---------------------------------------------------------------------------
// The M = 5 withheld step with float4 contiguous state LDG.128/STG.128,
// float4 LDS.128 for normalized qs/ks, software-pipelined next-row prefetch,
// interleaved warp reductions, and shared-staged v/out so only row4 and pending
// pointers stay live inside the row loop (<= 64 regs/thread, 0 B spills).
// ---------------------------------------------------------------------------
template <int DK, int DV, int M, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
q4_deltanet_step_multi5_kernel(float* __restrict__ state, Q4DnRows rows,
                               float* __restrict__ pending, int pending_stride,
                               int n_kh, int n_vh, float l2_eps) {
    constexpr int ROWS_PER_WARP = DV / WARPS;
    constexpr int DK4 = DK / 4;
    const int vh = blockIdx.x;
    // The checkpoint's value heads are grouped in pairs per key head (the HF
    // repeat-interleave order), not tiled: v slot j reads key head j / rep.
    const int kh = vh / (n_vh / n_kh);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ __align__(16) float4 qs4[M][DK4];
    __shared__ __align__(16) float4 ks4[M][DK4];
    __shared__ float vo_s[WARPS][M][ROWS_PER_WARP];
    __shared__ float kappa_s[M];
    __shared__ float decay_s[M];
    __shared__ float beta_s[M];

    // One warp per row normalises q/k in parallel via float4 LDG.128/STS.128
    // and computes kappa directly in registers: one block barrier total.
    if (warp < M) {
        const float4 qv = reinterpret_cast<const float4*>(rows.q[warp] + (long long)kh * DK)[lane];
        const float4 kv = reinterpret_cast<const float4*>(rows.k[warp] + (long long)kh * DK)[lane];
        float sq = fmaf(qv.w, qv.w, fmaf(qv.z, qv.z, fmaf(qv.y, qv.y, qv.x * qv.x)));
        float sk = fmaf(kv.w, kv.w, fmaf(kv.z, kv.z, fmaf(kv.y, kv.y, kv.x * kv.x)));
        q4_warp_sum2(sq, sk);
        const float inv_q = 1.0f / fmaxf(sqrtf(sq), l2_eps);
        const float inv_k = 1.0f / fmaxf(sqrtf(sk), l2_eps);
        const float4 qn = make_float4(qv.x * inv_q, qv.y * inv_q, qv.z * inv_q, qv.w * inv_q);
        const float4 kn = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
        qs4[warp][lane] = qn;
        ks4[warp][lane] = kn;
        const float kp =
            q4_warp_sum(fmaf(kn.w, qn.w, fmaf(kn.z, qn.z, fmaf(kn.y, qn.y, kn.x * qn.x))));
        const float dec = expf(rows.gate[warp][vh]);
        if (lane == 0) {
            kappa_s[warp] = kp;
            decay_s[warp] = dec;
            beta_s[warp] = rows.beta[warp][vh];
            if (blockIdx.y == 0 && warp > 0) {
                pending[(long long)(warp - 1) * pending_stride + vh] = dec;
            }
        }
        if (blockIdx.y == 0 && warp > 0 && vh % (n_vh / n_kh) == 0) {
            float* dst_k = pending + (long long)(warp - 1) * pending_stride + n_vh + n_vh * DV +
                           (long long)kh * DK + lane * 4;
            dst_k[0] = kn.x;
            dst_k[1] = kn.y;
            dst_k[2] = kn.z;
            dst_k[3] = kn.w;
        }
    }

    const int j0 = (int)(blockIdx.y * WARPS + warp) * ROWS_PER_WARP;
    if (lane < ROWS_PER_WARP) {
        const long long v_idx = (long long)vh * DV + j0 + lane;
#pragma unroll
        for (int r = 0; r < M; ++r) {
            vo_s[warp][r][lane] = rows.v[r][v_idx];
        }
    }
    __syncthreads();

    float decay[M];
    float betav[M];
#pragma unroll
    for (int r = 0; r < M; ++r) {
        decay[r] = decay_s[r];
        betav[r] = beta_s[r];
    }
    const float inv_dk = rsqrtf((float)DK);

    float4* __restrict__ row4 =
        reinterpret_cast<float4*>(state + ((long long)vh * DV + j0) * DK) + lane;
    float4 s = row4[0];
    for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
        float4 s_next;
        if (rr + 1 < ROWS_PER_WARP) {
            s_next = row4[DK4];
        }
        const long long pend_off = n_vh + (long long)vh * DV + j0 + rr;
#pragma unroll
        for (int r = 0; r < M; ++r) {
            const float dec = decay[r];
            const float4 k4 = ks4[r][lane];
            const float4 q4 = qs4[r][lane];
            const float d0 = s.x * dec;
            const float d1 = s.y * dec;
            const float d2 = s.z * dec;
            const float d3 = s.w * dec;
            float ak = fmaf(d3, k4.w, fmaf(d2, k4.z, fmaf(d1, k4.y, d0 * k4.x)));
            float aq = fmaf(d3, q4.w, fmaf(d2, q4.z, fmaf(d1, q4.y, d0 * q4.x)));
            const float vv = vo_s[warp][r][rr];
            q4_warp_sum2(ak, aq);
            const float dj = (vv - ak) * betav[r];
            if (lane == 0) {
                if (r > 0) {
                    pending[(long long)(r - 1) * pending_stride + pend_off] = dj;
                }
                vo_s[warp][r][rr] = (aq + dj * kappa_s[r]) * inv_dk;
            }
            if (r + 1 < M) {
                s.x = fmaf(s.x, dec, k4.x * dj);
                s.y = fmaf(s.y, dec, k4.y * dj);
                s.z = fmaf(s.z, dec, k4.z * dj);
                s.w = fmaf(s.w, dec, k4.w * dj);
            }
            if (r == 0) {
                // Row 0's committed value goes back to DRAM immediately,
                // overlapping STG.128 with rows 1..M-1 and freeing t0..t3.
                row4[0] = s;
            }
        }
        row4 += DK4;
        if (rr + 1 < ROWS_PER_WARP) {
            s = s_next;
        }
    }

    __syncwarp();
    if (lane < ROWS_PER_WARP) {
        const long long out_idx = (long long)vh * DV + j0 + lane;
#pragma unroll
        for (int r = 0; r < M; ++r) {
            rows.out[r][out_idx] = vo_s[warp][r][lane];
        }
    }
}

extern "C" {

void inkwell_qwen4_conv1d_ring(float* state, const float* x, const float* w, float* out,
                               int channels, int k, unsigned pos, void* stream) {
    if (state == nullptr || x == nullptr || w == nullptr || out == nullptr || channels <= 0 ||
        k < 2) {
        return;
    }
    if (k == 4 && q4_dn_aligned16(w)) {
        q4_conv1d_ring_kernel<true><<<q4_blocks(channels, 256), 256, 0, (cudaStream_t)stream>>>(
            state, x, w, out, channels, 4, pos);
        return;
    }
    q4_conv1d_ring_kernel<false><<<q4_blocks(channels, 256), 256, 0, (cudaStream_t)stream>>>(
        state, x, w, out, channels, k, pos);
}

void inkwell_qwen4_conv1d_rows(float* state, const float* x, const float* w, float* out,
                               int channels, int k, unsigned pos0, int rows, long long x_pitch,
                               long long o_pitch, void* stream) {
    if (state == nullptr || x == nullptr || w == nullptr || out == nullptr || channels <= 0 ||
        k < 2 || rows <= 0) {
        return;
    }
    if (k == 4 && q4_dn_aligned16(w)) {
        q4_conv1d_rows_kernel<false, true><<<q4_blocks(channels, 256), 256, 0, (cudaStream_t)stream>>>(
            state, x, w, out, channels, 4, pos0, rows, x_pitch, o_pitch, Q4ConvSnaps{});
        return;
    }
    q4_conv1d_rows_kernel<false, false><<<q4_blocks(channels, 256), 256, 0, (cudaStream_t)stream>>>(
        state, x, w, out, channels, k, pos0, rows, x_pitch, o_pitch, Q4ConvSnaps{});
}

void inkwell_qwen4_conv_verify(float* state, const float* x, const float* w, float* out,
    float* s0, float* s1, float* s2, float* s3, int channels, unsigned pos, void* stream) {
    if (q4_dn_aligned16(w)) {
        q4_conv1d_rows_kernel<true, true><<<q4_blocks(channels, 256), 256, 0, (cudaStream_t)stream>>>(
            state, x, w, out, channels, 4, pos, 5, channels, channels, Q4ConvSnaps{{s0,s1,s2,s3}});
        return;
    }
    q4_conv1d_rows_kernel<true, false><<<q4_blocks(channels, 256), 256, 0, (cudaStream_t)stream>>>(
        state, x, w, out, channels, 4, pos, 5, channels, channels, Q4ConvSnaps{{s0,s1,s2,s3}});
}

void inkwell_qwen4_conv_copy(float* dst, const float* src, int n, void* stream) {
    if (dst == nullptr || src == nullptr || n <= 0) {
        return;
    }
    if ((n & 3) == 0 && q4_dn_aligned16(dst) && q4_dn_aligned16(src)) {
        const int n4 = n >> 2;
        q4_conv_copy_f4_kernel<<<q4_blocks(n4, 256), 256, 0, (cudaStream_t)stream>>>(
            reinterpret_cast<float4*>(dst), reinterpret_cast<const float4*>(src), n4);
        return;
    }
    q4_conv_copy_kernel<<<q4_blocks(n, 256), 256, 0, (cudaStream_t)stream>>>(dst, src, n);
}

void inkwell_qwen4_deltanet_gate(const float* ba, const float* dt_bias, const float* a,
                                 float* beta, float* gate, int n, int rows, long long ba_pitch,
                                 long long g_pitch, void* stream) {
    if (ba == nullptr || dt_bias == nullptr || a == nullptr || beta == nullptr || gate == nullptr ||
        n <= 0 || rows <= 0) {
        return;
    }
    const dim3 grid((unsigned)q4_blocks(n, 32), (unsigned)rows, 1);
    q4_deltanet_gate_rows_kernel<<<grid, 32, 0, (cudaStream_t)stream>>>(ba, dt_bias, a, beta, gate,
                                                                       n, rows, ba_pitch, g_pitch);
}

void inkwell_qwen4_gated_rmsnorm(const float* x, const float* z, const float* w, float* out,
                                 int n_heads, int dh, int rows, float eps, int z_off,
                                 int use_silu, long long x_pitch, long long z_pitch,
                                 long long o_pitch, void* stream) {
    if (x == nullptr || z == nullptr || w == nullptr || out == nullptr || n_heads <= 0 || dh <= 0 ||
        rows <= 0) {
        return;
    }
    if (dh == 128 && (x_pitch & 3) == 0 && (z_pitch & 3) == 0 && (o_pitch & 3) == 0 &&
        (z_off & 3) == 0 && q4_dn_aligned16(x) && q4_dn_aligned16(z) && q4_dn_aligned16(w) &&
        q4_dn_aligned16(out)) {
        const int blocks = (n_heads * rows + 3) >> 2;
        if (use_silu != 0) {
            q4_gated_rmsnorm_128_kernel<true><<<blocks, 128, 0, (cudaStream_t)stream>>>(
                x, z, w, out, n_heads, rows, eps, z_off, x_pitch, z_pitch, o_pitch);
        } else {
            q4_gated_rmsnorm_128_kernel<false><<<blocks, 128, 0, (cudaStream_t)stream>>>(
                x, z, w, out, n_heads, rows, eps, z_off, x_pitch, z_pitch, o_pitch);
        }
        return;
    }
    const dim3 grid((unsigned)n_heads, (unsigned)rows, 1);
    if (use_silu != 0) {
        q4_gated_rmsnorm_kernel<true><<<grid, 128, 0, (cudaStream_t)stream>>>(
            x, z, w, out, n_heads, dh, rows, eps, z_off, x_pitch, z_pitch, o_pitch);
    } else {
        q4_gated_rmsnorm_kernel<false><<<grid, 128, 0, (cudaStream_t)stream>>>(
            x, z, w, out, n_heads, dh, rows, eps, z_off, x_pitch, z_pitch, o_pitch);
    }
}

void inkwell_qwen4_deltanet_step(float* state, const float* q, const float* k, const float* v,
                                 const float* gate, const float* beta, float* out, int n_kh,
                                 int n_vh, int dk, int dv, float l2_eps, void* stream) {
    if (state == nullptr || q == nullptr || k == nullptr || v == nullptr || gate == nullptr ||
        beta == nullptr || out == nullptr || n_kh <= 0 || n_vh <= 0 || n_vh % n_kh != 0) {
        return;
    }
    if (dk != 128 || dv != 128) {
        return;  // the register-resident state is compiled for the model geometry
    }
    q4_deltanet_step_kernel<128, 128, true><<<dim3((unsigned)n_vh, 1), 256, 0, (cudaStream_t)stream>>>(
        state, q, k, v, gate, beta, out, nullptr, n_kh, n_vh, l2_eps);
}

void inkwell_qwen4_deltanet_step_pending(float* state, const float* q, const float* k,
                                         const float* v, const float* gate, const float* beta,
                                         float* out, float* pending, int n_kh, int n_vh, int dk,
                                         int dv, float l2_eps, void* stream) {
    if (state == nullptr || q == nullptr || k == nullptr || v == nullptr || gate == nullptr ||
        beta == nullptr || out == nullptr || pending == nullptr || n_kh <= 0 || n_vh <= 0 ||
        n_vh % n_kh != 0) {
        return;
    }
    if (dk != 128 || dv != 128) {
        return;
    }
    q4_deltanet_step_kernel<128, 128, false><<<dim3((unsigned)n_vh, 1), 256, 0, (cudaStream_t)stream>>>(
        state, q, k, v, gate, beta, out, pending, n_kh, n_vh, l2_eps);
}

void inkwell_qwen4_deltanet_step_multi(float* state, const void* const* ptrs, float* pending,
                                       int pending_stride, int rows, int n_kh, int n_vh, int dk,
                                       int dv, float l2_eps, void* stream) {
    if (state == nullptr || ptrs == nullptr || pending == nullptr || n_kh <= 0 || n_vh <= 0 ||
        n_vh % n_kh != 0) {
        return;
    }
    if (dk != 128 || dv != 128 || rows < 2 || rows > Q4_DN_MAX_ROWS) {
        return;
    }
    if (pending_stride < n_vh + n_vh * dv + n_kh * dk) {
        return;
    }
    // Field-major, four slots each: q[0..4) k[4..8) v[8..12) gate[12..16)
    // beta[16..20) out[20..24).
    Q4DnRows r;
    for (int i = 0; i < Q4_DN_MAX_ROWS; ++i) {
        r.q[i] = (const float*)ptrs[i];
        r.k[i] = (const float*)ptrs[1 * Q4_DN_MAX_ROWS + i];
        r.v[i] = (const float*)ptrs[2 * Q4_DN_MAX_ROWS + i];
        r.gate[i] = (const float*)ptrs[3 * Q4_DN_MAX_ROWS + i];
        r.beta[i] = (const float*)ptrs[4 * Q4_DN_MAX_ROWS + i];
        r.out[i] = (float*)ptrs[5 * Q4_DN_MAX_ROWS + i];
    }
    const dim3 grid((unsigned)n_vh, 1);
    const cudaStream_t s = (cudaStream_t)stream;
    switch (rows) {
        case 2:
            q4_deltanet_step_multi_kernel<128, 128, 2><<<grid, 256, 0, s>>>(
                state, r, pending, pending_stride, n_kh, n_vh, l2_eps);
            break;
        case 3:
            q4_deltanet_step_multi_kernel<128, 128, 3><<<grid, 256, 0, s>>>(
                state, r, pending, pending_stride, n_kh, n_vh, l2_eps);
            break;
        case 4:
            q4_deltanet_step_multi_kernel<128, 128, 4><<<grid, 256, 0, s>>>(
                state, r, pending, pending_stride, n_kh, n_vh, l2_eps);
            break;
        default:
            q4_deltanet_step_multi5_kernel<128, 128, 5, 8><<<grid, 256, 0, s>>>(
                state, r, pending, pending_stride, n_kh, n_vh, l2_eps);
            break;
    }
}

void inkwell_qwen4_deltanet_chunk(float* state, const float* qkv, const float* bg,
    float* out, int rows, int n_kh, int n_vh, float eps, void* stream) {
    const cudaStream_t st = (cudaStream_t)stream;
    const int bulk = rows - (rows % 4 == 1);
    const char* resident = rows > 4 ? std::getenv("INKWELL_Q4_DN_RESIDENT") : nullptr;
    if (rows > 4 && (!resident || (resident[0] == '1' && resident[1] == '\0'))) {
        q4_deltanet_resident_kernel<<<dim3(n_vh, 4), 256, 0, st>>>(state, qkv, bg, out, bulk, n_kh, n_vh, eps);
    } else if (bulk > 0) {
        q4_deltanet_chunk_kernel<<<n_vh, 256, 0, st>>>(state, qkv, bg, out, bulk, n_kh, n_vh, eps);
    }
    if (bulk != rows) {
        const float* q = qkv + (long long)bulk * (2 * n_kh + n_vh) * 128;
        const float* beta = bg + (long long)bulk * 2 * n_vh;
        inkwell_qwen4_deltanet_step(state, q, q + n_kh * 128, q + 2 * n_kh * 128,
            beta + n_vh, beta, out + (long long)bulk * n_vh * 128, n_kh, n_vh, 128, 128, eps, stream);
    }
}

void inkwell_qwen4_deltanet_fold(float* state, const float* pending, int n_kh, int n_vh, int dk,
                                 int dv, void* stream) {
    if (state == nullptr || pending == nullptr || n_kh <= 0 || n_vh <= 0 || n_vh % n_kh != 0) {
        return;
    }
    if (dk != 128 || dv != 128) {
        return;
    }
    q4_deltanet_fold_kernel<128, 128><<<n_vh, 256, 0, (cudaStream_t)stream>>>(state, pending, n_vh,
                                                                             n_kh);
}

void inkwell_qwen4_deltanet_fold_layers(const Q4DnFoldLayer* layers, int n_layers,
                                        int pending_stride, int n_slots, int n_kh, int n_vh,
                                        int dk, int dv, void* stream) {
    if (layers == nullptr || n_layers <= 0 || n_slots <= 0 || n_slots > 4 || n_kh <= 0 ||
        n_vh <= 0 || n_vh % n_kh != 0) {
        return;
    }
    if (dk != 128 || dv != 128) {
        return;
    }
    if (pending_stride < n_vh + n_vh * dv + n_kh * dk) {
        return;
    }
    const cudaStream_t st = (cudaStream_t)stream;
    for (int base = 0; base < n_layers; base += Q4_DN_MAX_LAYERS) {
        const int m = n_layers - base < Q4_DN_MAX_LAYERS ? n_layers - base : Q4_DN_MAX_LAYERS;
        Q4DnFoldArgs a{};
        for (int i = 0; i < m; ++i) {
            if (layers[base + i].state == nullptr || layers[base + i].pending == nullptr) {
                return;
            }
            a.layer[i] = layers[base + i];
        }
        const dim3 grid((unsigned)n_vh, (unsigned)m);
        switch (n_slots) {
            case 1:
                q4_deltanet_fold_layers_kernel<128, 128, 1><<<grid, 256, 0, st>>>(
                    a, m, pending_stride, n_vh, n_kh);
                break;
            case 2:
                q4_deltanet_fold_layers_kernel<128, 128, 2><<<grid, 256, 0, st>>>(
                    a, m, pending_stride, n_vh, n_kh);
                break;
            case 3:
                q4_deltanet_fold_layers_kernel<128, 128, 3><<<grid, 256, 0, st>>>(
                    a, m, pending_stride, n_vh, n_kh);
                break;
            default:
                q4_deltanet_fold_layers_kernel<128, 128, 4><<<grid, 256, 0, st>>>(
                    a, m, pending_stride, n_vh, n_kh);
                break;
        }
    }
}

}  // extern "C"
