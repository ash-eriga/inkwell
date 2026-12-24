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
#include <cstdlib>

// ---------------------------------------------------------------------------
// Causal depthwise conv1d over `channels` with the k-1 taps in a ring.
//
// The shift form moves 2 x channels x 4 B of state every call to re-centre
// taps that only ever grow at one end. The ring holds the same values and moves
// nothing: tap `j` (0 = oldest) of token `pos` lives in slot `(pos + j) % taps`,
// and the newest input overwrites the slot whose value just aged out. Same
// ascending `j`, same weights, so the output is bit-identical to the shift form.
// ---------------------------------------------------------------------------
__global__ void q4_conv1d_ring_kernel(float* __restrict__ state, const float* __restrict__ x,
                                      const float* __restrict__ w, float* __restrict__ out,
                                      int c_n, int k, unsigned pos) {
    const unsigned taps = (unsigned)(k - 1);
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < c_n; c += blockDim.x * gridDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < k - 1; ++j) {
            const unsigned slot = (pos + (unsigned)j) % taps;
            acc += w[j + k * c] * state[(int)slot * c_n + c];
        }
        acc += w[(k - 1) + k * c] * x[c];
        out[c] = acc / (1.0f + expf(-acc));
        state[(int)(pos % taps) * c_n + c] = x[c];
    }
}

// The same conv over a whole chunk: one thread owns one channel and walks the
// rows in token order, so row t gets the bits its own launch would have written.
struct Q4ConvSnaps { float* ptr[4]; };

template<bool SNAP = false>
__global__ void q4_conv1d_rows_kernel(float* __restrict__ state, const float* __restrict__ x,
                                      const float* __restrict__ w, float* __restrict__ out,
                                      int c_n, int k, unsigned pos0, int rows,
                                      long long x_pitch, long long o_pitch, Q4ConvSnaps snaps) {
    const unsigned taps = (unsigned)(k - 1);
    if constexpr (!SNAP) {
        if (k == 4) {
            for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < c_n; c += blockDim.x * gridDim.x) {
                const float w0 = __ldg(&w[4 * c]);
                const float w1 = __ldg(&w[1 + 4 * c]);
                const float w2 = __ldg(&w[2 + 4 * c]);
                const float w3 = __ldg(&w[3 + 4 * c]);
                const unsigned s_idx0 = pos0 % 3u;
                const unsigned s_idx1 = (pos0 + 1u) % 3u;
                const unsigned s_idx2 = (pos0 + 2u) % 3u;
                float s0 = state[(int)s_idx0 * c_n + c];
                float s1 = state[(int)s_idx1 * c_n + c];
                float s2 = state[(int)s_idx2 * c_n + c];
                const float* xp = x + c;
                float* op = out + c;
                for (int t = 0; t < rows; ++t) {
                    const float xv = *xp;
                    float acc = 0.0f;
                    acc += w0 * s0;
                    acc += w1 * s1;
                    acc += w2 * s2;
                    acc += w3 * xv;
                    *op = acc / (1.0f + expf(-acc));
                    s0 = s1;
                    s1 = s2;
                    s2 = xv;
                    xp += x_pitch;
                    op += o_pitch;
                }
                const unsigned end = pos0 + (unsigned)rows;
                state[(int)(end % 3u) * c_n + c] = s0;
                state[(int)((end + 1u) % 3u) * c_n + c] = s1;
                state[(int)((end + 2u) % 3u) * c_n + c] = s2;
            }
            return;
        }
    }
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < c_n; c += blockDim.x * gridDim.x) {
        for (int t = 0; t < rows; ++t) {
            if constexpr (SNAP) {
                if (t > 0) {
                    for (unsigned j = 0; j < taps; ++j)
                        snaps.ptr[t - 1][j * c_n + c] = state[j * c_n + c];
                }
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

// Ring snapshot / rewind: the whole ring state block, one launch.
__global__ void q4_conv_copy_kernel(float* __restrict__ dst, const float* __restrict__ src,
                                    int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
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

    __shared__ float qs[DK];
    __shared__ float ks[DK];
    __shared__ float red_q[33];
    __shared__ float red_k[33];

    const int vh = blockIdx.x;
    // The checkpoint's value heads are grouped in pairs per key head (the HF
    // repeat-interleave order), not tiled: v slot j reads key head j / rep.
    const int kh = vh / (n_vh / n_kh);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const bool owner = threadIdx.x < DK;
    const float qv = owner ? q[(long long)kh * DK + threadIdx.x] : 0.0f;
    const float kv_in = owner ? k[(long long)kh * DK + threadIdx.x] : 0.0f;

    float sq = q4_warp_sum(qv * qv);
    float sk = q4_warp_sum(kv_in * kv_in);
    if (lane == 0) {
        red_q[warp] = sq;
        red_k[warp] = sk;
    }
    __syncthreads();
    if (warp == 0) {
        const int n_warps = (int)((blockDim.x + 31) >> 5);
        float tq = (lane < n_warps) ? red_q[lane] : 0.0f;
        float tk = (lane < n_warps) ? red_k[lane] : 0.0f;
        tq = q4_warp_sum(tq);
        tk = q4_warp_sum(tk);
        if (lane == 0) {
            red_q[32] = tq;
            red_k[32] = tk;
        }
    }
    __syncthreads();

    const float inv_q = 1.0f / fmaxf(sqrtf(red_q[32]), l2_eps);
    const float inv_k = 1.0f / fmaxf(sqrtf(red_k[32]), l2_eps);
    if (owner) {
        qs[threadIdx.x] = qv * inv_q;
        ks[threadIdx.x] = kv_in * inv_k;
    }
    __syncthreads();  // qs/ks published: kappa sums them, every warp reads them

    float kappa = 0.0f;
    if (lane == 0) {
        for (int i = 0; i < DK; ++i) {
            kappa += ks[i] * qs[i];
        }
    }
    kappa = __shfl_sync(0xffffffffu, kappa, 0);

    const float decay = expf(gate[vh]);
    const float beta_v = beta[vh];

    if (!COMMIT) {
        // Every slice block carries the same values; one of them writes.
        if (blockIdx.y == 0 && threadIdx.x == 0) {
            pending[vh] = decay;
        }
        if (blockIdx.y == 0 && threadIdx.x < DK && vh % (n_vh / n_kh) == 0) {
            pending[n_vh + n_vh * DV + (long long)kh * DK + threadIdx.x] = ks[threadIdx.x];
        }
    }

    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int j = (int)(blockIdx.y * WARPS + warp) * ROWS_PER_WARP + r;
        float* row = state + ((long long)vh * DV + j) * DK;
        const float s0 = row[lane];
        const float s1 = row[lane + 32];
        const float s2 = row[lane + 64];
        const float s3 = row[lane + 96];
        const float d0 = s0 * decay;
        const float d1 = s1 * decay;
        const float d2 = s2 * decay;
        const float d3 = s3 * decay;
        float acc_k = 0.0f;
        float acc_q = 0.0f;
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
        const float dj = (v[(long long)vh * DV + j] - ak) * beta_v;
        if (COMMIT) {
            // The `fmaf` spelling is load-bearing: written `s0 * decay + ks * dj`
            // ptxas picks the other legal contraction under `-ffp-contract=fast`
            // and the result moves by 1 ULP against the two-pass kernel.
            row[lane] = fmaf(s0, decay, ks[lane] * dj);
            row[lane + 32] = fmaf(s1, decay, ks[lane + 32] * dj);
            row[lane + 64] = fmaf(s2, decay, ks[lane + 64] * dj);
            row[lane + 96] = fmaf(s3, decay, ks[lane + 96] * dj);
        } else if (lane == 0) {
            pending[n_vh + (long long)vh * DV + j] = dj;
        }
        if (lane == 0) {
            out[(long long)vh * DV + j] = (aq + dj * kappa) * rsqrtf((float)DK);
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

    __shared__ float qs[M][DK];
    __shared__ float ks[M][DK];
    __shared__ float red_q[33];
    __shared__ float red_k[33];

    const int vh = blockIdx.x;
    // The checkpoint's value heads are grouped in pairs per key head (the HF
    // repeat-interleave order), not tiled: v slot j reads key head j / rep.
    const int kh = vh / (n_vh / n_kh);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const bool owner = threadIdx.x < DK;
    const int n_warps = (int)((blockDim.x + 31) >> 5);

    // Prologue: L2-normalise every row's q/k, one row's reduction at a time.
    float kappa[Q4_DN_MAX_ROWS];
    float decay[Q4_DN_MAX_ROWS];
    float betav[Q4_DN_MAX_ROWS];
#pragma unroll
    for (int r = 0; r < M; ++r) {
        const float qv = owner ? rows.q[r][(long long)kh * DK + threadIdx.x] : 0.0f;
        const float kv = owner ? rows.k[r][(long long)kh * DK + threadIdx.x] : 0.0f;
        float sq = q4_warp_sum(qv * qv);
        float sk = q4_warp_sum(kv * kv);
        // The previous row's `red_*[32]` read must land before this reuse.
        __syncthreads();
        if (lane == 0) {
            red_q[warp] = sq;
            red_k[warp] = sk;
        }
        __syncthreads();
        if (warp == 0) {
            float tq = (lane < n_warps) ? red_q[lane] : 0.0f;
            float tk = (lane < n_warps) ? red_k[lane] : 0.0f;
            tq = q4_warp_sum(tq);
            tk = q4_warp_sum(tk);
            if (lane == 0) {
                red_q[32] = tq;
                red_k[32] = tk;
            }
        }
        __syncthreads();
        const float inv_q = 1.0f / fmaxf(sqrtf(red_q[32]), l2_eps);
        const float inv_k = 1.0f / fmaxf(sqrtf(red_k[32]), l2_eps);
        if (owner) {
            qs[r][threadIdx.x] = qv * inv_q;
            ks[r][threadIdx.x] = kv * inv_k;
        }
    }
    __syncthreads();  // every row's qs/ks published before kappa reads them

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < M; ++r) {
            float kp = 0.0f;
            for (int i = 0; i < DK; ++i) {
                kp += ks[r][i] * qs[r][i];
            }
            kappa[r] = kp;
        }
    }
#pragma unroll
    for (int r = 0; r < M; ++r) {
        kappa[r] = __shfl_sync(0xffffffffu, kappa[r], 0);
        decay[r] = expf(rows.gate[r][vh]);
        betav[r] = rows.beta[r][vh];
    }

    // Rows 1..M-1 withhold; slot r-1 holds row r's update.
    if (!COMMIT && blockIdx.y == 0 && threadIdx.x == 0) {
#pragma unroll
        for (int r = 1; r < M; ++r) {
            pending[(long long)(r - 1) * pending_stride + vh] = decay[r];
        }
    }
    if (!COMMIT && blockIdx.y == 0 && threadIdx.x < DK && vh % (n_vh / n_kh) == 0) {
#pragma unroll
        for (int r = 1; r < M; ++r) {
            pending[(long long)(r - 1) * pending_stride + n_vh + n_vh * DV +
                    (long long)kh * DK + threadIdx.x] = ks[r][threadIdx.x];
        }
    }

    for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
        const int j = (int)(blockIdx.y * WARPS + warp) * ROWS_PER_WARP + rr;
        float* row = state + ((long long)vh * DV + j) * DK;
        float s0 = row[lane];
        float s1 = row[lane + 32];
        float s2 = row[lane + 64];
        float s3 = row[lane + 96];

        float acc_k = 0.0f;
        float acc_q = 0.0f;
        {
            // Row 0: dots against the stored row, then the commit in registers.
            const float d0 = s0 * decay[0];
            const float d1 = s1 * decay[0];
            const float d2 = s2 * decay[0];
            const float d3 = s3 * decay[0];
            acc_k += d0 * ks[0][lane];
            acc_q += d0 * qs[0][lane];
            acc_k += d1 * ks[0][lane + 32];
            acc_q += d1 * qs[0][lane + 32];
            acc_k += d2 * ks[0][lane + 64];
            acc_q += d2 * qs[0][lane + 64];
            acc_k += d3 * ks[0][lane + 96];
            acc_q += d3 * qs[0][lane + 96];
            const float ak = q4_warp_sum(acc_k);
            const float aq = q4_warp_sum(acc_q);
            const float dj = (rows.v[0][(long long)vh * DV + j] - ak) * betav[0];
            s0 = fmaf(s0, decay[0], ks[0][lane] * dj);
            s1 = fmaf(s1, decay[0], ks[0][lane + 32] * dj);
            s2 = fmaf(s2, decay[0], ks[0][lane + 64] * dj);
            s3 = fmaf(s3, decay[0], ks[0][lane + 96] * dj);
            if (lane == 0) {
                rows.out[0][(long long)vh * DV + j] = (aq + dj * kappa[0]) * rsqrtf((float)DK);
            }
        }
        // Row 0's committed value is what goes back to memory, whatever the rest do.
        const float t0 = s0;
        const float t1 = s1;
        const float t2 = s2;
        const float t3 = s3;

#pragma unroll
        for (int r = 1; r < M; ++r) {
            const float e0 = s0 * decay[r];
            const float e1 = s1 * decay[r];
            const float e2 = s2 * decay[r];
            const float e3 = s3 * decay[r];
            acc_k = 0.0f;
            acc_q = 0.0f;
            acc_k += e0 * ks[r][lane];
            acc_q += e0 * qs[r][lane];
            acc_k += e1 * ks[r][lane + 32];
            acc_q += e1 * qs[r][lane + 32];
            acc_k += e2 * ks[r][lane + 64];
            acc_q += e2 * qs[r][lane + 64];
            acc_k += e3 * ks[r][lane + 96];
            acc_q += e3 * qs[r][lane + 96];
            const float ak = q4_warp_sum(acc_k);
            const float aq = q4_warp_sum(acc_q);
            const float dj = (rows.v[r][(long long)vh * DV + j] - ak) * betav[r];
            if (lane == 0) {
                if (!COMMIT) pending[(long long)(r - 1) * pending_stride + n_vh + (long long)vh * DV + j] = dj;
                rows.out[r][(long long)vh * DV + j] = (aq + dj * kappa[r]) * rsqrtf((float)DK);
            }
            // The chain must keep going for the next row; for M = 2 it is dead and
            // the compiler drops it, which makes `multi<2>` the pair kernel's schedule.
            if (COMMIT || r + 1 < M) {
                s0 = fmaf(s0, decay[r], ks[r][lane] * dj);
                s1 = fmaf(s1, decay[r], ks[r][lane + 32] * dj);
                s2 = fmaf(s2, decay[r], ks[r][lane + 64] * dj);
                s3 = fmaf(s3, decay[r], ks[r][lane + 96] * dj);
            }
        }

        row[lane] = COMMIT ? s0 : t0;
        row[lane + 32] = COMMIT ? s1 : t1;
        row[lane + 64] = COMMIT ? s2 : t2;
        row[lane + 96] = COMMIT ? s3 : t3;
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
            float qreg[4], kreg[4];
            // Preserve the original two-level warp reduction, including the
            // four independent 32-element partials, while caching q/k in regs.
#pragma unroll
            for (int stripe = 0; stripe < 4; ++stripe) {
                const float qv = q[stripe * 32 + lane];
                const float kv = k[stripe * 32 + lane];
                qreg[stripe] = qv;
                kreg[stripe] = kv;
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
                q_batch[warp][at] = qreg[stripe] * inv_q;
                k_batch[warp][at] = kreg[stripe] * inv_k;
            }
            if (lane == 0) {
                kappas[warp] = kappa;
                decays[warp] = expf(beta[n_vh + vh]);
                betas[warp] = beta[vh];
            }
        }
        __syncthreads();
        const float rsqrt_dk = rsqrtf((float)DK);
        for (int r = 0; r < batch; ++r) {
            const int t = base + r;
            const float* v = qkv + ((long long)t * (2 * n_kh + n_vh) + 2 * n_kh) * DK + (long long)vh * DV;
            float* dst = out + (long long)t * n_vh * DV + (long long)vh * DV;
            const float* qs = q_batch[r];
            const float* ks = k_batch[r];
            const float k0 = ks[lane], k1 = ks[lane + 32], k2 = ks[lane + 64], k3 = ks[lane + 96];
            const float q0 = qs[lane], q1 = qs[lane + 32], q2 = qs[lane + 64], q3 = qs[lane + 96];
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
                acc_k += d0 * k0;
                acc_q += d0 * q0;
                acc_k += d1 * k1;
                acc_q += d1 * q1;
                acc_k += d2 * k2;
                acc_q += d2 * q2;
                acc_k += d3 * k3;
                acc_q += d3 * q3;
                const float ak = q4_warp_sum(acc_k);
                const float aq = q4_warp_sum(acc_q);
                const float dj = (v[j] - ak) * betav;
                s0 = fmaf(s0, decay, k0 * dj);
                s1 = fmaf(s1, decay, k1 * dj);
                s2 = fmaf(s2, decay, k2 * dj);
                s3 = fmaf(s3, decay, k3 * dj);
                if (lane == 0) {
                    dst[j] = (aq + dj * kappa) * rsqrt_dk;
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

    __shared__ float ks[DK];

    const int vh = blockIdx.x;
    // The checkpoint's value heads are grouped in pairs per key head (the HF
    // repeat-interleave order), not tiled: v slot j reads key head j / rep.
    const int kh = vh / (n_vh / n_kh);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (threadIdx.x < DK) {
        ks[threadIdx.x] = pending[n_vh + n_vh * DV + (long long)kh * DK + threadIdx.x];
    }
    __syncthreads();
    const float decay = pending[vh];
    const float* dp = pending + n_vh + (long long)vh * DV;

    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int j = warp * ROWS_PER_WARP + r;
        float* row = state + ((long long)vh * DV + j) * DK;
        const float dj = dp[j];
        for (int i = lane; i < DK; i += 32) {
            row[i] = fmaf(row[i], decay, ks[i] * dj);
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

    __shared__ __align__(16) float ks[NS][DK];

    const int l = blockIdx.y;
    if (l >= n_layers) {
        return;
    }
    float* state = layers.layer[l].state;
    const float* pending = layers.layer[l].pending;
    const int vh = blockIdx.x;
    // The checkpoint's value heads are grouped in pairs per key head (the HF
    // repeat-interleave order), not tiled: v slot j reads key head j / rep.
    const int kh = vh / (n_vh / n_kh);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (threadIdx.x < DK) {
#pragma unroll
        for (int s = 0; s < NS; ++s) {
            ks[s][threadIdx.x] = pending[(long long)s * pending_stride + n_vh + n_vh * DV +
                                         (long long)kh * DK + threadIdx.x];
        }
    }
    __syncthreads();
    float decay[NS];
#pragma unroll
    for (int s = 0; s < NS; ++s) {
        decay[s] = pending[(long long)s * pending_stride + vh];
    }
    const bool vec4 = (DK == 128) && ((reinterpret_cast<uintptr_t>(state) & 15u) == 0u);
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int j = warp * ROWS_PER_WARP + r;
        float* row = state + ((long long)vh * DV + j) * DK;
        float dj[NS];
#pragma unroll
        for (int s = 0; s < NS; ++s) {
            dj[s] = pending[(long long)s * pending_stride + n_vh + (long long)vh * DV + j];
        }
        if (vec4) {
            const int i4 = lane * 4;
            float4 v = reinterpret_cast<float4*>(row)[lane];
#pragma unroll
            for (int s = 0; s < NS; ++s) {
                const float4 kv = *reinterpret_cast<const float4*>(&ks[s][i4]);
                v.x = fmaf(v.x, decay[s], kv.x * dj[s]);
                v.y = fmaf(v.y, decay[s], kv.y * dj[s]);
                v.z = fmaf(v.z, decay[s], kv.z * dj[s]);
                v.w = fmaf(v.w, decay[s], kv.w * dj[s]);
            }
            reinterpret_cast<float4*>(row)[lane] = v;
        } else {
#pragma unroll
            for (int q = 0; q < DK / 32; ++q) {
                const int i = lane + 32 * q;
                float v = row[i];
#pragma unroll
                for (int s = 0; s < NS; ++s) {
                    v = fmaf(v, decay[s], ks[s][i] * dj[s]);
                }
                row[i] = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The M = 5 withheld step with the same rows and arithmetic as
// q4_deltanet_multi<128, 128, 5, false>, but a prologue that keeps the original
// reduction tree while doing each piece once per block instead of once per
// warp:
//   * the four 32-lane q/k partials keep the baseline q4_warp_sum tree, and the
//     final sum folds the four partials with zeros in the remaining lanes;
//   * normalized q/k, kappa, decay and beta live in shared memory (kappa is a
//     per-row fmaf chain over the normalized row, one lane per row);
//   * the main row loop is the baseline expression sequence unchanged.
// The prologue's register/latency reduction drops the kernel from 80 to 62
// registers, so four 256-thread blocks fit per SM and the 32-block launch runs
// in one wave on a 10-SM part.
// ---------------------------------------------------------------------------
template <int DK, int DV, int M, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
q4_deltanet_step_multi5_kernel(float* __restrict__ state, Q4DnRows rows,
                               float* __restrict__ pending, int pending_stride,
                               const float* __restrict__ prev_pending, int prev_slots,
                               int n_kh, int n_vh, float l2_eps) {
    constexpr int ROWS_PER_WARP = 16;
    const int vh = blockIdx.x;
    // The checkpoint's value heads are grouped in pairs per key head (the HF
    // repeat-interleave order), not tiled: v slot j reads key head j / rep.
    const int kh = vh / (n_vh / n_kh);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ float qs[M][DK];
    __shared__ float ks[M][DK];
    __shared__ float red_q[M][4];
    __shared__ float red_k[M][4];
    __shared__ float inv_q[M];
    __shared__ float inv_k[M];
    __shared__ float kappa_s[M];
    __shared__ float decay_s[M];
    __shared__ float beta_s[M];
    __shared__ float prev_ks[4][DK];
    __shared__ float prev_decay[4];

    // Raw q/k in shared plus the four per-chunk square sums, same tree as the
    // baseline warp partials (chunks 4..7 were zero there and stay implicit).
    for (int c = warp; c < 4; c += WARPS) {
        const int idx = c * 32 + lane;
#pragma unroll
        for (int r = 0; r < M; ++r) {
            const float qv = rows.q[r][(long long)kh * DK + idx];
            const float kv = rows.k[r][(long long)kh * DK + idx];
            const float sq = q4_warp_sum(qv * qv);
            const float sk = q4_warp_sum(kv * kv);
            if (lane == 0) {
                red_q[r][c] = sq;
                red_k[r][c] = sk;
            }
            qs[r][idx] = qv;
            ks[r][idx] = kv;
        }
    }
    __syncthreads();
    for (int r = warp; r < M; r += WARPS) {
        const float tq = (lane < 4) ? red_q[r][lane] : 0.0f;
        const float tk = (lane < 4) ? red_k[r][lane] : 0.0f;
        const float sq = q4_warp_sum(tq);
        const float sk = q4_warp_sum(tk);
        if (lane == 0) {
            inv_q[r] = 1.0f / fmaxf(sqrtf(sq), l2_eps);
            inv_k[r] = 1.0f / fmaxf(sqrtf(sk), l2_eps);
            decay_s[r] = expf(rows.gate[r][vh]);
            beta_s[r] = rows.beta[r][vh];
        }
    }
    __syncthreads();
    for (int c = warp; c < 4; c += WARPS) {
        const int idx = c * 32 + lane;
#pragma unroll
        for (int r = 0; r < M; ++r) {
            qs[r][idx] = qs[r][idx] * inv_q[r];
            ks[r][idx] = ks[r][idx] * inv_k[r];
        }
    }
    __syncthreads();
    if (warp == 0 && lane < M) {
        const int r = lane;
        float kp = 0.0f;
#pragma unroll 8
        for (int i = 0; i < DK; ++i) {
            kp = fmaf(ks[r][i], qs[r][i], kp);
        }
        kappa_s[r] = kp;
    }
    __syncthreads();

    float decay[M];
    float betav[M];
#pragma unroll
    for (int r = 0; r < M; ++r) {
        decay[r] = decay_s[r];
        betav[r] = beta_s[r];
    }
    // Rows 1..M-1 withhold; slot r-1 holds row r's update.
    if constexpr (M > 1) {
        if (blockIdx.y == 0 && threadIdx.x == 0) {
#pragma unroll
            for (int r = 1; r < M; ++r) {
                pending[(long long)(r - 1) * pending_stride + vh] = decay[r];
            }
        }
        if (blockIdx.y == 0 && vh % (n_vh / n_kh) == 0) {
            for (int i = threadIdx.x; i < DK; i += (int)blockDim.x) {
#pragma unroll
                for (int r = 1; r < M; ++r) {
                    pending[(long long)(r - 1) * pending_stride + n_vh + n_vh * DV +
                            (long long)kh * DK + i] = ks[r][i];
                }
            }
        }
    }

    if (prev_slots > 0) {
        for (int slot = 0; slot < prev_slots; ++slot) {
            const float* pp = prev_pending + (long long)slot * pending_stride;
            if (threadIdx.x == 0) prev_decay[slot] = __ldg(&pp[vh]);
            const float* pks = pp + n_vh + n_vh * DV + (long long)kh * DK;
            for (int i = (int)threadIdx.x; i < DK; i += (int)blockDim.x) {
                prev_ks[slot][i] = __ldg(&pks[i]);
            }
        }
        __syncthreads();
    }

    const int j0 = blockIdx.y * (WARPS * ROWS_PER_WARP) + warp * ROWS_PER_WARP;
    for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
        const int j = j0 + rr;
        float* row = state + ((long long)vh * DV + j) * DK;
        float s0 = row[lane];
        float s1 = row[lane + 32];
        float s2 = row[lane + 64];
        float s3 = row[lane + 96];

        if (prev_slots > 0) {
#pragma unroll 1
            for (int s = 0; s < prev_slots; ++s) {
                const float* pp = prev_pending + (long long)s * pending_stride;
                const float pd = prev_decay[s];
                const float pdj = __ldg(&pp[n_vh + (long long)vh * DV + j]);
                const float* pks = prev_ks[s];
                s0 = fmaf(s0, pd, pks[lane] * pdj);
                s1 = fmaf(s1, pd, pks[lane + 32] * pdj);
                s2 = fmaf(s2, pd, pks[lane + 64] * pdj);
                s3 = fmaf(s3, pd, pks[lane + 96] * pdj);
            }
        }

        float acc_k = 0.0f;
        float acc_q = 0.0f;
        {
            const float d0 = s0 * decay[0];
            const float d1 = s1 * decay[0];
            const float d2 = s2 * decay[0];
            const float d3 = s3 * decay[0];
            acc_k += d0 * ks[0][lane];
            acc_q += d0 * qs[0][lane];
            acc_k += d1 * ks[0][lane + 32];
            acc_q += d1 * qs[0][lane + 32];
            acc_k += d2 * ks[0][lane + 64];
            acc_q += d2 * qs[0][lane + 64];
            acc_k += d3 * ks[0][lane + 96];
            acc_q += d3 * qs[0][lane + 96];
            const float ak = q4_warp_sum(acc_k);
            const float aq = q4_warp_sum(acc_q);
            const float dj = (rows.v[0][(long long)vh * DV + j] - ak) * betav[0];
            s0 = fmaf(s0, decay[0], ks[0][lane] * dj);
            s1 = fmaf(s1, decay[0], ks[0][lane + 32] * dj);
            s2 = fmaf(s2, decay[0], ks[0][lane + 64] * dj);
            s3 = fmaf(s3, decay[0], ks[0][lane + 96] * dj);
            if (lane == 0) {
                rows.out[0][(long long)vh * DV + j] = (aq + dj * kappa_s[0]) * rsqrtf((float)DK);
            }
        }
        const float t0 = s0;
        const float t1 = s1;
        const float t2 = s2;
        const float t3 = s3;

#pragma unroll
        for (int r = 1; r < M; ++r) {
            const float e0 = s0 * decay[r];
            const float e1 = s1 * decay[r];
            const float e2 = s2 * decay[r];
            const float e3 = s3 * decay[r];
            acc_k = 0.0f;
            acc_q = 0.0f;
            acc_k += e0 * ks[r][lane];
            acc_q += e0 * qs[r][lane];
            acc_k += e1 * ks[r][lane + 32];
            acc_q += e1 * qs[r][lane + 32];
            acc_k += e2 * ks[r][lane + 64];
            acc_q += e2 * qs[r][lane + 64];
            acc_k += e3 * ks[r][lane + 96];
            acc_q += e3 * qs[r][lane + 96];
            const float ak = q4_warp_sum(acc_k);
            const float aq = q4_warp_sum(acc_q);
            const float dj = (rows.v[r][(long long)vh * DV + j] - ak) * betav[r];
            if (lane == 0) {
                pending[(long long)(r - 1) * pending_stride + n_vh + (long long)vh * DV + j] = dj;
                rows.out[r][(long long)vh * DV + j] = (aq + dj * kappa_s[r]) * rsqrtf((float)DK);
            }
            if (r + 1 < M) {
                s0 = fmaf(s0, decay[r], ks[r][lane] * dj);
                s1 = fmaf(s1, decay[r], ks[r][lane + 32] * dj);
                s2 = fmaf(s2, decay[r], ks[r][lane + 64] * dj);
                s3 = fmaf(s3, decay[r], ks[r][lane + 96] * dj);
            }
        }

        row[lane] = t0;
        row[lane + 32] = t1;
        row[lane + 64] = t2;
        row[lane + 96] = t3;
    }
}

extern "C" {

void inkwell_qwen4_conv1d_ring(float* state, const float* x, const float* w, float* out,
                               int channels, int k, unsigned pos, void* stream) {
    if (state == nullptr || x == nullptr || w == nullptr || out == nullptr || channels <= 0 ||
        k < 2) {
        return;
    }
    q4_conv1d_ring_kernel<<<q4_blocks(channels, 256), 256, 0, (cudaStream_t)stream>>>(
        state, x, w, out, channels, k, pos);
}

void inkwell_qwen4_conv1d_rows(float* state, const float* x, const float* w, float* out,
                               int channels, int k, unsigned pos0, int rows, long long x_pitch,
                               long long o_pitch, void* stream) {
    if (state == nullptr || x == nullptr || w == nullptr || out == nullptr || channels <= 0 ||
        k < 2 || rows <= 0) {
        return;
    }
    q4_conv1d_rows_kernel<><<<q4_blocks(channels, 256), 256, 0, (cudaStream_t)stream>>>(
        state, x, w, out, channels, k, pos0, rows, x_pitch, o_pitch, Q4ConvSnaps{});
}

void inkwell_qwen4_conv_verify(float* state, const float* x, const float* w, float* out,
    float* s0, float* s1, float* s2, float* s3, int channels, unsigned pos, void* stream) {
    q4_conv1d_rows_kernel<true><<<q4_blocks(channels, 256), 256, 0, (cudaStream_t)stream>>>(
        state, x, w, out, channels, 4, pos, 5, channels, channels, Q4ConvSnaps{{s0,s1,s2,s3}});
}

void inkwell_qwen4_conv_copy(float* dst, const float* src, int n, void* stream) {
    if (dst == nullptr || src == nullptr || n <= 0) {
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
            q4_deltanet_step_multi5_kernel<128, 128, 5, 4><<<dim3((unsigned)n_vh, 2), 128, 0, s>>>(
                state, r, pending, pending_stride, nullptr, 0, n_kh, n_vh, l2_eps);
            break;
    }
}

void inkwell_qwen4_deltanet_step_multi_folded(float* state, const void* const* ptrs,
                                              float* pending, int pending_stride,
                                              const float* prev_pending, int prev_slots,
                                              int rows, int n_kh, int n_vh, int dk, int dv,
                                              float l2_eps, void* stream) {
    if (state == nullptr || ptrs == nullptr || (rows > 1 && pending == nullptr) ||
        n_kh <= 0 || n_vh <= 0 || n_vh % n_kh != 0 || dk != 128 || dv != 128 ||
        rows < 1 || rows > Q4_DN_MAX_ROWS || prev_slots < 0 || prev_slots > 4 ||
        (prev_slots > 0 && prev_pending == nullptr) ||
        pending_stride < n_vh + n_vh * dv + n_kh * dk) {
        return;
    }
    Q4DnRows r{};
    for (int i = 0; i < rows; ++i) {
        r.q[i] = (const float*)ptrs[i];
        r.k[i] = (const float*)ptrs[1 * Q4_DN_MAX_ROWS + i];
        r.v[i] = (const float*)ptrs[2 * Q4_DN_MAX_ROWS + i];
        r.gate[i] = (const float*)ptrs[3 * Q4_DN_MAX_ROWS + i];
        r.beta[i] = (const float*)ptrs[4 * Q4_DN_MAX_ROWS + i];
        r.out[i] = (float*)ptrs[5 * Q4_DN_MAX_ROWS + i];
    }
    const dim3 grid((unsigned)n_vh, 2);
    const cudaStream_t s = (cudaStream_t)stream;
    switch (rows) {
        case 1:
            q4_deltanet_step_multi5_kernel<128, 128, 1, 4><<<grid, 128, 0, s>>>(
                state, r, pending, pending_stride, prev_pending, prev_slots, n_kh, n_vh, l2_eps);
            break;
        case 2:
            q4_deltanet_step_multi5_kernel<128, 128, 2, 4><<<grid, 128, 0, s>>>(
                state, r, pending, pending_stride, prev_pending, prev_slots, n_kh, n_vh, l2_eps);
            break;
        case 3:
            q4_deltanet_step_multi5_kernel<128, 128, 3, 4><<<grid, 128, 0, s>>>(
                state, r, pending, pending_stride, prev_pending, prev_slots, n_kh, n_vh, l2_eps);
            break;
        case 4:
            q4_deltanet_step_multi5_kernel<128, 128, 4, 4><<<grid, 128, 0, s>>>(
                state, r, pending, pending_stride, prev_pending, prev_slots, n_kh, n_vh, l2_eps);
            break;
        default:
            q4_deltanet_step_multi5_kernel<128, 128, 5, 4><<<grid, 128, 0, s>>>(
                state, r, pending, pending_stride, prev_pending, prev_slots, n_kh, n_vh, l2_eps);
            break;
    }
}

void inkwell_qwen4_deltanet_step_multi5_folded(float* state, const void* const* ptrs,
                                               float* pending, int pending_stride,
                                               const float* prev_pending, int prev_slots,
                                               int n_kh, int n_vh, int dk, int dv,
                                               float l2_eps, void* stream) {
    inkwell_qwen4_deltanet_step_multi_folded(
        state, ptrs, pending, pending_stride, prev_pending, prev_slots, 5, n_kh, n_vh, dk, dv,
        l2_eps, stream);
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
