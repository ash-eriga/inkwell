// Batched prefill EXL3 mul1 tiled GEMM (DESIGN §5, group 1).
//
// Ported from Inkwell HEAD prefill.cu: the exact fp32 cores only. The INT8
// activation (dp4a/tc) prefill variants are deliberately NOT ported — they
// trade ~10% output error for speed and violate the V0.2 accuracy contract
// (DESIGN §6: exact prefill by default).
//
// Every output accumulates tk-tile outer, r inner in the reference order; the
// decode reuses exl3_common.cuh, including the K=6 pair path. Shapes: M in
// 16..128 (narrow BM=32 / wide BM=64 tiles, both guard M tails), k and n
// multiples of 128 (the Hadamard block size the format guarantees).

#include <cstdint>
#include "exl3_prefill_k.cuh"

extern "C" void inkwell_exl3_had_in_pf(const void* x, const void* suh, void* xh, int m, int k,
                                       void* stream) {
    const dim3 grid(static_cast<unsigned>(k / 128), static_cast<unsigned>(m));
    had_in_pf_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(x), static_cast<const uint16_t*>(suh), static_cast<float*>(xh), m,
        k);
}

extern "C" void inkwell_exl3_had_out_pf(const void* t, const void* svh, void* y, int m, int n,
                                        void* stream) {
    const dim3 grid(static_cast<unsigned>((n / 128 + 3) / 4), static_cast<unsigned>(m));
    had_out_pf_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(t), static_cast<const uint16_t*>(svh), static_cast<float*>(y), m,
        n);
}

// One prefill GEMM stage: t = xh @ dec(W) with the affine epilogue. xh is
// [M, k] after had_in_pf; t is [M, n] before had_out_pf.
extern "C" void inkwell_exl3_gemm_pf(const void* trel, const void* xh, void* t, int m, int tk,
                                     int tn, int ka, int halfk, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3 g(static_cast<unsigned>(tn + 3) / 4,
                 static_cast<unsigned>((m + 31) / 32));
    if (m <= 32) {
        gemm_narrow_kernel<<<g, 128, 0, st>>>(static_cast<const uint32_t*>(trel),
                                              static_cast<const float*>(xh),
                                              static_cast<float*>(t), m, tk, tn, ka, halfk);
    } else {
        const dim3 gw(static_cast<unsigned>(tn + 3) / 4, static_cast<unsigned>((m + 63) / 64));
        gemm_wide_kernel<<<gw, 128, 0, st>>>(static_cast<const uint32_t*>(trel),
                                             static_cast<const float*>(xh),
                                             static_cast<float*>(t), m, tk, tn, ka, halfk);
    }
}
