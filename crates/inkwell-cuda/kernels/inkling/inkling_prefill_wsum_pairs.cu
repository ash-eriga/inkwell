// Wave-local weighted MoE pair accumulation for layer-major macro-block prefill.
//
// Each macro-block chunk keeps only `moe_out` (`c * ncols` f32 = 2.25 MiB at
// c=256) on host instead of `dn_all` (`c * 8 * ncols` f32 = 18 MiB). After a
// wave writes active expert rows into `ch.dn_all`, this kernel accumulates the
// masked `(token, slot)` pairs into `ch.moe_out` in strict slot order `0..7`
// with zero atomics.

#include <cstdint>
#include <cuda_runtime.h>

namespace {

__global__ void ink_prefill_wsum_pairs_kernel(
        const float* __restrict__ dn,
        const float* __restrict__ route,
        const unsigned char* __restrict__ pair_mask,
        float* __restrict__ out,
        int c,
        int ncols) {
    const int t = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
                    + static_cast<int>(threadIdx.x);
    if (t >= c || col >= ncols) return;
    const int pbase = t * 8;
    const float* r = route + static_cast<size_t>(t) * 16;
    const size_t oidx = static_cast<size_t>(t) * ncols + col;
    float acc = out[oidx];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (pair_mask[pbase + s]) {
            acc += r[s] * dn[static_cast<size_t>(pbase + s) * ncols + col];
        }
    }
    out[oidx] = acc;
}

}  // namespace

extern "C" void inkwell_prefill_wsum_pairs(
        const float* dn,
        const float* route,
        const unsigned char* pair_mask,
        float* out,
        int c,
        int ncols,
        void* stream) {
    if (c <= 0 || ncols <= 0) return;
    const dim3 grid(static_cast<unsigned>((ncols + 255) / 256), static_cast<unsigned>(c));
    ink_prefill_wsum_pairs_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        dn, route, pair_mask, out, c, ncols);
}

namespace {

// Race-free weighted scatter-accumulate into per-chunk VRAM `moe_out` slabs.
// Top-8 routing selects 8 distinct experts per token, so within any single
// expert's pooled batch every `(chunk_idx[r], tok_idx[r])` pair is unique:
// zero atomics, coalesced float4 loads/stores.
__global__ void ink_prefill_scatter_wadd_slabs_kernel(
        const float* __restrict__ dn,
        const uint64_t* __restrict__ slabs,
        const int* __restrict__ chunk_idx,
        const int* __restrict__ tok_idx,
        const float* __restrict__ weights,
        int m,
        int ncols) {
    const int r = static_cast<int>(blockIdx.y);
    const int col4 = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
                      + static_cast<int>(threadIdx.x)) * 4;
    if (r >= m || col4 >= ncols) return;
    auto* dst = reinterpret_cast<float*>(static_cast<uintptr_t>(slabs[chunk_idx[r]]))
                + static_cast<size_t>(tok_idx[r]) * ncols + col4;
    const float* src = dn + static_cast<size_t>(r) * ncols + col4;
    const float w = weights[r];
    if (col4 + 4 <= ncols) {
        const float4 sv = *reinterpret_cast<const float4*>(src);
        float4 dv = *reinterpret_cast<const float4*>(dst);
        dv.x += w * sv.x;
        dv.y += w * sv.y;
        dv.z += w * sv.z;
        dv.w += w * sv.w;
        *reinterpret_cast<float4*>(dst) = dv;
    } else {
        for (int i = col4; i < ncols; ++i) {
            dst[i - col4] += w * src[i - col4];
        }
    }
}

}  // namespace

extern "C" void inkwell_prefill_scatter_wadd_slabs(
        const float* dn,
        const uint64_t* slabs,
        const int* chunk_idx,
        const int* tok_idx,
        const float* weights,
        int m,
        int ncols,
        void* stream) {
    if (m <= 0 || ncols <= 0) return;
    const int vec_cols = (ncols + 3) / 4;
    const dim3 grid(static_cast<unsigned>((vec_cols + 255) / 256), static_cast<unsigned>(m));
    ink_prefill_scatter_wadd_slabs_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        dn, slabs, chunk_idx, tok_idx, weights, m, ncols);
}
