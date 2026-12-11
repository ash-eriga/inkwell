// M=1 stream-decode EXL3 mul1 GEMV (DESIGN §5, group 1).
//
// Stock ExLlamaV3 mul1 decode for every shipped rate: K in {1.5, 2, 2.5, 3,
// 3.5, 4, 5} via the pairable funnel-shift path and K = 6 (Qwen4 `lm_head`,
// `head_bits: 6`) via the two-extraction pair path in exl3_common.cuh.
//
// Contract: xh holds tk*16 f32 Hadamard outputs; t holds nky * n f32 partials
// (n = tn*16), summed over the z slices by the caller's had_out launch.

#include "exl3_common.cuh"

extern "C" void inkwell_exl3_gemv_m1(const void* trel, const void* xh, void* t,
                                     int tk, int tn, int ka, int halfk, int nky,
                                     void* stream) {
    const dim3 grid(static_cast<unsigned>(tn + 3) / 4, static_cast<unsigned>(nky));
    const auto* tr = static_cast<const uint32_t*>(trel);
    const auto* x = static_cast<const float*>(xh);
    auto* out = static_cast<float*>(t);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (exl3::pairable_ka(ka, halfk)) {
        exl3::gemv_batch<1, true><<<grid, 256, 0, st>>>(tr, x, out, tk, tn, ka, halfk);
    } else {
        exl3::gemv_batch<1, false><<<grid, 256, 0, st>>>(tr, x, out, tk, tn, ka, halfk);
    }
}
