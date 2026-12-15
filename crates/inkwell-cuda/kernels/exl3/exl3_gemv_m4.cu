// M=2..4 batched EXL3 mul1 verify GEMV (DESIGN §5, group 1; THEORY §2.3).
//
// The MTP-3 verify path runs up to 4 tokens through one weight stream: the
// sgemv core (`exl3_sgemv.cuh`) decodes each lane's 8 windows once per tile
// row and dots them against the NC staged x planes, cutting lane-ops/weight/
// token from 6 to ~2.25 with no ring pipeline overhead. Per-row arithmetic
// keeps the M=1 kernel's exact FFMA order, so batched rows are bit-equal to
// serial M=1 rows (gate: <= 1e-5, measured 0 on both cores).
//
// Contract: xh holds nm * tk*16 f32 rows; t holds [nky][nm][n] f32 partials
// (n = tn*16), summed over z by the caller's batched had_out launch.

#include "exl3_common.cuh"
#include "exl3_sgemv.cuh"

namespace {

template <int NC>
void launch_mb(const void* trel, const void* xh, void* t, int tk, int tn, int ka,
               int halfk, int nky, cudaStream_t st) {
    const auto* tr = static_cast<const uint32_t*>(trel);
    const auto* x = static_cast<const float*>(xh);
    auto* out = static_cast<float*>(t);
    const int tkc = (tk + nky - 1) / nky;
    const size_t q8_bytes = static_cast<size_t>(NC) * tkc * sizeof(exl3::sgemv::Q8Tile);
    if (exl3::sgemv::decode_dp4a_enabled() && q8_bytes + 8 * NC * sizeof(float) <= 48 * 1024) {
        const dim3 grid(static_cast<unsigned>(tn + 7) / 8, static_cast<unsigned>(nky));
        exl3::sgemv::gemv_s_dp4a<NC><<<grid, 256, q8_bytes, st>>>(tr, x, out, tk, tn, ka, halfk);
        return;
    }
    // Same core-choice rule family as exl3_gemv_m1 (see there): batched
    // verify amortizes the decode across the x planes, so the stream-decode
    // core already wins from tn >= 64 on (measured 1.5-2.1x on the wide
    // shapes; the ring pipeline keeps the narrow tails).
    if (NC * (64LL * tkc + 32) <= 48 * 1024 && tn >= 64) {
        const dim3 grid(static_cast<unsigned>(tn + 7) / 8, static_cast<unsigned>(nky));
        exl3::sgemv::launch_strict<NC>(tr, x, out, tk, tn, ka, halfk, grid, static_cast<size_t>(NC) * tkc * 64, st);
        return;
    }
    const dim3 grid(static_cast<unsigned>(tn + 3) / 4, static_cast<unsigned>(nky));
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
        case 4: launch_mb<4>(trel, xh, t, tk, tn, ka, halfk, nky, st); break;
        case 5: launch_mb<5>(trel, xh, t, tk, tn, ka, halfk, nky, st); break;
    }
}
