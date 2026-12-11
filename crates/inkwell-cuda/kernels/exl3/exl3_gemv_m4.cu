// M=2..4 batched EXL3 mul1 verify GEMV (DESIGN §5, group 1; THEORY §2.3).
//
// The MTP-3 verify path runs up to 4 tokens through one weight stream: each
// 16-weight trellis tile is decoded ONCE in registers and dotted against up
// to 4 activation vectors, cutting lane-ops/weight/token from 6 to ~2.25.
// Per-row arithmetic is bit-identical to the M=1 kernel (same tile_row
// template, same fp32 accumulators), so batched rows equal serial M=1 rows
// exactly — fp16x2 packed MAC was rejected because it breaks that parity gate
// (and measured neutral at M=1: THEORY §3.5).
//
// Contract: xh holds nm * tk*16 f32 rows; t holds [nky][nm][n] f32 partials
// (n = tn*16), summed over z by the caller's batched had_out launch.

#include "exl3_common.cuh"

namespace {

template <int NC>
void launch_mb(const void* trel, const void* xh, void* t, int tk, int tn, int ka,
               int halfk, int nky, cudaStream_t st) {
    const dim3 grid(static_cast<unsigned>(tn + 3) / 4, static_cast<unsigned>(nky));
    const auto* tr = static_cast<const uint32_t*>(trel);
    const auto* x = static_cast<const float*>(xh);
    auto* out = static_cast<float*>(t);
    if (exl3::pairable_ka(ka, halfk)) {
        exl3::gemv_batch<NC, true><<<grid, 256, 0, st>>>(tr, x, out, tk, tn, ka, halfk);
    } else {
        exl3::gemv_batch<NC, false><<<grid, 256, 0, st>>>(tr, x, out, tk, tn, ka, halfk);
    }
}

}  // namespace

extern "C" void inkwell_exl3_gemv_mb(const void* trel, const void* xh, void* t, int nm,
                                     int tk, int tn, int ka, int halfk, int nky,
                                     void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (nm) {
        case 2: launch_mb<2>(trel, xh, t, tk, tn, ka, halfk, nky, st); break;
        case 3: launch_mb<3>(trel, xh, t, tk, tn, ka, halfk, nky, st); break;
        default: launch_mb<4>(trel, xh, t, tk, tn, ka, halfk, nky, st); break;
    }
}
