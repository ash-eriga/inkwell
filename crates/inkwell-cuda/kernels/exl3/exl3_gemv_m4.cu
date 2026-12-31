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
    const size_t dense_smem = exl3::sgemv::sgemv_dense_smem_bytes(NC, ka, halfk, tk, nky);
    if (dense_smem + static_cast<size_t>(NC) * 32 <= 48 * 1024 && tn >= 32) {
        const dim3 grid(static_cast<unsigned>(tn + 7) / 8, static_cast<unsigned>(nky));
        exl3::sgemv::launch_strict<NC>(tr, x, out, tk, tn, ka, halfk, grid, st);
        return;
    }
    const dim3 grid(static_cast<unsigned>(tn + 3) / 4, static_cast<unsigned>(nky));
    if (exl3::pairable_ka(ka, halfk)) {
        exl3::gemv_batch<NC, true><<<grid, 256, 0, st>>>(tr, x, out, tk, tn, ka, halfk);
    } else {
        exl3::gemv_batch<NC, false><<<grid, 256, 0, st>>>(tr, x, out, tk, tn, ka, halfk);
    }
}

template <int NC>
int launch_had(const void* trel, const void* xh, const void* svh, void* y,
               int tk, int tn, int ka, int halfk, cudaStream_t st) {
    if (halfk != 0 || ka < 4 || ka > 6 || tn < 32) return 0;
    if (exl3::sgemv::decode_dp4a_enabled()) return 0;
    const size_t smem = exl3::sgemv::sgemv_dense_had_smem_bytes(NC, ka, halfk, tk);
    if (smem + static_cast<size_t>(NC) * 32 > 48 * 1024) return 0;
    const auto* tr = static_cast<const uint32_t*>(trel);
    const auto* x = static_cast<const float*>(xh);
    const auto* sv = static_cast<const uint16_t*>(svh);
    auto* out = static_cast<float*>(y);
    const dim3 grid(static_cast<unsigned>((tn + 7) / 8), 1);
    switch (ka) {
        case 4: exl3::sgemv::gemv_s_rate_had<NC, 4, 0><<<grid, 256, smem, st>>>(tr, x, sv, out, tk, tn); return 1;
        case 5: exl3::sgemv::gemv_s_rate_had<NC, 5, 0><<<grid, 256, smem, st>>>(tr, x, sv, out, tk, tn); return 1;
        case 6: exl3::sgemv::gemv_s_rate_had<NC, 6, 0><<<grid, 256, smem, st>>>(tr, x, sv, out, tk, tn); return 1;
        default: return 0;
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

extern "C" int inkwell_exl3_gemv_had(const void* trel, const void* xh, const void* svh, void* y,
                                     int nm, int tk, int tn, int ka, int halfk, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (nm) {
        case 1: return launch_had<1>(trel, xh, svh, y, tk, tn, ka, halfk, st);
        case 2: return launch_had<2>(trel, xh, svh, y, tk, tn, ka, halfk, st);
        case 3: return launch_had<3>(trel, xh, svh, y, tk, tn, ka, halfk, st);
        case 4: return launch_had<4>(trel, xh, svh, y, tk, tn, ka, halfk, st);
        case 5: return launch_had<5>(trel, xh, svh, y, tk, tn, ka, halfk, st);
        default: return 0;
    }
}
