// Compact u32-indexed vectorized float4 activation gather for macro-block MoE.
//
// Reads routed token activations directly from VRAM-resident `fcur_n` chunk
// planes using a tiny packed `u32` index table: `(chunk << 16) | tok`.
// Entries equal to `0xFFFFFFFFu` are skipped so partial-residency batches can
// interleave host-uploaded rows in `dst` without touching them.
//
// Pure bitwise FP32 copies: zero fast-math, zero transcendental ops, zero
// atomics. Results are bit-exact with host-side activation gathering.

#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr uint32_t kGatherSkipIdx = 0xFFFFFFFFu;

__global__ void ink_prefill_gather_u32_kernel(
        const uint64_t* __restrict__ src_planes,
        const uint32_t* __restrict__ packed_idx,
        float* __restrict__ dst,
        int rows,
        int n) {
    const int row = static_cast<int>(blockIdx.y);
    if (row >= rows) return;
    const uint32_t packed = packed_idx[row];
    if (packed == kGatherSkipIdx) return;

    const uint32_t chunk = packed >> 16;
    const uint32_t tok = packed & 0xFFFFu;
    const auto* src = reinterpret_cast<const float*>(static_cast<uintptr_t>(src_planes[chunk]))
                      + static_cast<size_t>(tok) * n;
    float* out = dst + static_cast<size_t>(row) * n;

    const int n4 = n >> 2;
    const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
                    + static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    const auto* s4 = reinterpret_cast<const float4*>(src);
    auto* d4 = reinterpret_cast<float4*>(out);
    for (int i = tid; i < n4; i += stride) {
        d4[i] = s4[i];
    }
    const int tail = n4 << 2;
    if (tail < n) {
        for (int j = tail + tid; j < n; j += stride) {
            out[j] = src[j];
        }
    }
}

}  // namespace

extern "C" void inkwell_prefill_gather_u32(
        const uint64_t* src_planes,
        const uint32_t* packed_idx,
        float* dst,
        int rows,
        int n,
        void* stream) {
    if (rows <= 0 || n <= 0) return;
    const int n4 = n >> 2;
    const int work = (n4 > 0) ? n4 : n;
    const unsigned gx = static_cast<unsigned>((work + 255) / 256);
    const dim3 grid(gx, static_cast<unsigned>(rows));
    ink_prefill_gather_u32_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        src_planes, packed_idx, dst, rows, n);
}
