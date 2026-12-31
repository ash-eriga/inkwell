// Qwen4 MoE block kernels, trimmed to what the EXL3 expert path needs. Ported
// from Prometheus kernels/cuda/moe_route.cu plus the gather/combine pieces of
// its SoA set (the Q8_K activation quantizers and the per-format mmvq kernels
// are GGUF-only and stay out; the EXL3 trellis GEMV lives in kernels/exl3/).
//
// Per MoE layer and token (26 of the 40 layers):
//
//   logits = W_router @ x                            (EXL3 GEMV, 256 rows)
//   p      = softmax(logits) or sigmoid(logits)      inkwell_qwen4_moe_route
//   ids    = top 8 of p, ties to the lower expert    inkwell_qwen4_moe_route
//   w      = p[ids] / sum(p[ids])                    inkwell_qwen4_moe_route
//   gu     = W_gate/up[ids] @ h                      (EXL3 batched GEMV, staged)
//   act    = silu(gu_gate) * gu_up                   inkwell_exl3_swiglu_pair
//   down   = W_down[ids] @ act                       (EXL3 batched GEMV)
//   out    = sum_s w_s * down_s + shared             inkwell_qwen4_moe_combine
//
// The router runs one block per row -- 256 threads, one expert each -- so a
// softmax and eight selection passes are a handful of block reductions.

#include "qwen4.h"
#include "qwen4_common.cuh"
#include <cstdint>

static constexpr int Q4_ROUTE_THREADS = 256;

// Ordering key for the router: larger gate first, then the lower expert id.
__device__ __forceinline__ unsigned long long q4_moe_key(float p, int id) {
    return ((unsigned long long)__float_as_uint(p) << 32) | (0xFFFFFFFFu - (unsigned)id);
}

__global__ void q4_moe_route_kernel(const float* __restrict__ logits, int* __restrict__ ids,
                                    float* __restrict__ weights, int n_experts, int n_use,
                                    int sigmoid_gate, float* __restrict__ prob_out) {
    extern __shared__ float sh[];
    float* sh_val = sh;                  // n_experts gates
    float* sh_tmp = sh_val + n_experts;  // n_use selected gates
    float* sh_red = sh_tmp + n_experts;  // 33 floats for the block reductions (slot 32 broadcast)
    const int token = blockIdx.x;
    const float* l = logits + (long long)token * n_experts;

    float v = (threadIdx.x < n_experts) ? __ldg(l + threadIdx.x) : -INFINITY;
    if (!isfinite(v)) {
        v = -INFINITY;
    }
    const float vmax = q4_block_max(v, sh_red);
    // Softmax weights, or a sigmoid gate read straight off the logits; a
    // poisoned (-inf) expert gets zero weight in both.
    const float e = (v == -INFINITY) ? 0.0f : (sigmoid_gate != 0 ? q4_sigmoid(v) : expf(v - vmax));
    if (threadIdx.x < n_experts) sh_val[threadIdx.x] = e;
    const float total = q4_block_sum(e, sh_red);
    const float inv = total > 0.0f ? 1.0f / total : 0.0f;
    if (threadIdx.x < n_experts && prob_out != nullptr) {
        prob_out[(long long)token * n_experts + threadIdx.x] = e * inv;
    }

    // Top n_use by gate, ties to the lower expert id. One warp picks all of them
    // from registers: a block reduction per slot costs more than the softmax.
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        float pv[8];
        int idv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            idv[i] = lane * 8 + i;
            pv[i] = (idv[i] < n_experts) ? sh_val[idv[i]] : 0.0f;
        }
        for (int s = 0; s < n_use; ++s) {
            unsigned long long best = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (pv[i] > 0.0f) {
                    const unsigned long long k = q4_moe_key(pv[i], idv[i]);
                    if (k > best) {
                        best = k;
                    }
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                best = max(best, __shfl_xor_sync(0xffffffffu, best, off));
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (pv[i] > 0.0f && q4_moe_key(pv[i], idv[i]) == best) {
                    ids[(long long)token * n_use + s] = idv[i];
                    sh_tmp[s] = pv[i];
                    pv[i] = 0.0f;  // mask it for the next slot
                }
            }
            if (best == 0) {
                __syncwarp();
                if (lane != 0) continue;
                sh_tmp[s] = 0.0f;
                int* row = ids + (long long)token * n_use;
                int candidate = 0;
                for (; candidate < n_experts; ++candidate) {
                    bool seen = false;
                    for (int i = 0; i < s; ++i) seen |= row[i] == candidate;
                    if (!seen) break;
                }
                row[s] = candidate;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float acc = 0.0f;
        for (int i = 0; i < n_use; ++i) {
            acc += sh_tmp[i];
        }
        const float norm = acc > 0.0f ? 1.0f / acc : 0.0f;
        for (int i = 0; i < n_use; ++i) {
            weights[(long long)token * n_use + i] =
                isfinite(norm) ? sh_tmp[i] * norm : sh_tmp[i] / acc;
        }
    }
}

// dst[s][c] = src[ids[s]][c]: the slot-order gather of per-expert rows.
__global__ void q4_moe_gather_kernel(float* __restrict__ dst, const float* __restrict__ src,
                                     const int* __restrict__ ids, int n_rows, int ncols) {
    const int s = blockIdx.y;
    const int e = __ldg(ids + s);
    const float* srow = src + (long long)e * ncols;
    float* drow = dst + (long long)s * ncols;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < ncols; c += blockDim.x * gridDim.x) {
        drow[c] = srow[c];
    }
}

__global__ void q4_moe_scatter_kernel(float* dst, const float* src, const int* pairs,
                                       int ncols) {
    const int r = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < ncols) dst[(long long)pairs[r] * ncols + c] = src[(long long)r * ncols + c];
}

// out[r][c] = sum_s w[r][s] * dn[r][s][c] + shared[r][c]. One block per
// 128 columns and row, the `n_use` slots accumulated in slot order.
__global__ void q4_moe_combine_kernel(const float* __restrict__ dn, const float* __restrict__ w,
                                      const float* __restrict__ shared,
                                      float* __restrict__ out, int ncols, int n_slots) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= ncols) {
        return;
    }
    dn += (long long)r * n_slots * ncols;
    w += (long long)r * n_slots;
    if (shared != nullptr) {
        shared += (long long)r * ncols;
    }
    out += (long long)r * ncols;
    float acc = 0.0f;
    for (int s = 0; s < n_slots; ++s) {
        acc += w[s] * dn[(long long)s * ncols + c];
    }
    if (shared != nullptr) {
        acc += shared[c];
    }
    out[c] = acc;
}

// Vectorized float4 combine: identical slot-order accumulation with 4x fewer
// memory transactions and shared-memory weight caching.
__global__ void q4_moe_combine_vec4_kernel(const float4* __restrict__ dn,
                                           const float* __restrict__ w,
                                           const float4* __restrict__ shared,
                                           float4* __restrict__ out, int ncols4, int n_slots) {
    __shared__ float sw[16];
    const int r = blockIdx.y;
    if (threadIdx.x < n_slots) {
        sw[threadIdx.x] = w[(long long)r * n_slots + threadIdx.x];
    }
    __syncthreads();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncols4) {
        return;
    }
    dn += (long long)r * n_slots * ncols4;
    float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
    for (int s = 0; s < n_slots; ++s) {
        const float ws = sw[s];
        const float4 d = dn[(long long)s * ncols4 + c];
        ax += ws * d.x;
        ay += ws * d.y;
        az += ws * d.z;
        aw += ws * d.w;
    }
    if (shared != nullptr) {
        const float4 sh = shared[(long long)r * ncols4 + c];
        ax += sh.x;
        ay += sh.y;
        az += sh.z;
        aw += sh.w;
    }
    out[(long long)r * ncols4 + c] = make_float4(ax, ay, az, aw);
}

static bool q4_moe_aligned16(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & 15) == 0;
}

// Single-row MTP drafter router descriptor builder: every expert is resident
// at slot == expert, so all n_use draws become NP=1 items directly on GPU.
__global__ void __launch_bounds__(32) q4_mtp_route_kernel(
        const int* __restrict__ ids, int* __restrict__ islot,
        int* __restrict__ ipairs, int* __restrict__ inp,
        int* __restrict__ seg, int n_use, int pair_stride) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane < n_use) {
        islot[lane] = ids[lane];
        inp[lane] = 1;
        for (int j = 0; j < pair_stride; ++j) {
            ipairs[lane * pair_stride + j] = (j == 0) ? lane : -1;
        }
    }
    if (lane < 2 * pair_stride) {
        seg[lane] = (lane == 1) ? n_use : 0;
    }
}

extern "C" {

void inkwell_q4_mtp_route(const void* ids, void* islot, void* ipairs,
                          void* inp, void* seg, int n_use, int pair_stride,
                          void* stream) {
    q4_mtp_route_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const int*>(ids), static_cast<int*>(islot),
        static_cast<int*>(ipairs), static_cast<int*>(inp),
        static_cast<int*>(seg), n_use, pair_stride);
}

void inkwell_qwen4_moe_scatter(float* dst, const float* src, const int* pairs, int rows,
                                int ncols, void* stream) {
    const dim3 grid((ncols + 255) / 256, rows);
    q4_moe_scatter_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(dst, src, pairs, ncols);
}

void inkwell_qwen4_moe_route(const float* logits, int* ids, float* weights, int n_experts,
                             int n_use, int rows, int sigmoid_gate, float* prob_out,
                             void* stream) {
    if (logits == nullptr || ids == nullptr || weights == nullptr || n_experts <= 0 ||
        n_experts > Q4_ROUTE_THREADS || n_use <= 0 || n_use > n_experts || rows <= 0) {
        return;
    }
    const size_t smem = (size_t)(2 * Q4_ROUTE_THREADS + 33) * sizeof(float);
    q4_moe_route_kernel<<<rows, Q4_ROUTE_THREADS, smem, (cudaStream_t)stream>>>(
        logits, ids, weights, n_experts, n_use, sigmoid_gate, prob_out);
}

void inkwell_qwen4_moe_gather(float* dst, const float* src, const int* ids, int n_rows, int ncols,
                              void* stream) {
    if (dst == nullptr || src == nullptr || ids == nullptr || n_rows <= 0 || ncols <= 0) {
        return;
    }
    const dim3 grid(16, (unsigned)n_rows, 1);
    q4_moe_gather_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(dst, src, ids, n_rows, ncols);
}

void inkwell_qwen4_moe_combine(const float* dn, const float* w, const float* shared, float* out,
                               int ncols, int n_slots, int rows, void* stream) {
    if (dn == nullptr || w == nullptr || out == nullptr || ncols <= 0 || n_slots <= 0 || rows <= 0) {
        return;
    }
    if ((ncols & 3) == 0 && n_slots <= 16 && q4_moe_aligned16(dn) && q4_moe_aligned16(out) &&
        (shared == nullptr || q4_moe_aligned16(shared))) {
        const int ncols4 = ncols >> 2;
        const dim3 grid((ncols4 + 127) / 128, (unsigned)rows, 1);
        q4_moe_combine_vec4_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
            reinterpret_cast<const float4*>(dn), w,
            reinterpret_cast<const float4*>(shared),
            reinterpret_cast<float4*>(out), ncols4, n_slots);
        return;
    }
    const dim3 grid((ncols + 255) / 256, (unsigned)rows, 1);
    q4_moe_combine_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(dn, w, shared, out, ncols,
                                                                  n_slots);
}

}  // extern "C"
