// M=1 stream-decode EXL3 mul1 GEMV (DESIGN §5, group 1).
//
// Two cores behind one contract, dispatched on shape:
//   * `exl3_sgemv.cuh`'s `gemv_s<1>` (stream-decode, warp per tile column,
//     no ring) — the decode-hot path; measurably faster on the wide expert
//     and unembed shapes;
//   * `exl3_common.cuh`'s `gemv_batch<1>` (ring pipeline) — kept for the
//     narrow shapes where its 4-tiles-per-block grid wins and for k ranges
//     whose x stage would not fit 48 KB of smem.
// Both cores apply the same affine epilogue per z slice, so the caller's
// had_out sums the z slices identically.
//
// Contract: xh holds tk*16 f32 Hadamard outputs; t holds nky * n f32 partials
// (n = tn*16), summed over the z slices by the caller's had_out launch.

#include "exl3_common.cuh"
#include "exl3_sgemv.cuh"

extern "C" void inkwell_exl3_gemv_m1(const void* trel, const void* xh, void* t,
                                     int tk, int tn, int ka, int halfk, int nky,
                                     void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const auto* tr = static_cast<const uint32_t*>(trel);
    const auto* x = static_cast<const float*>(xh);
    auto* out = static_cast<float*>(t);
    const int tkc = (tk + nky - 1) / nky;
    const size_t q8_bytes = static_cast<size_t>(1) * tkc * sizeof(exl3::sgemv::Q8Tile);
    if (exl3::sgemv::decode_dp4a_enabled() && q8_bytes + 8 * sizeof(float) <= 48 * 1024) {
        const dim3 grid(static_cast<unsigned>(tn + 7) / 8, static_cast<unsigned>(nky));
        exl3::sgemv::gemv_s_dp4a<1><<<grid, 256, q8_bytes, st>>>(tr, x, out, tk, tn, ka, halfk);
        return;
    }
    // Match verify's core and reserve enough shared memory for all five rows.
    if (64LL * tkc + 32 <= 48 * 1024
        && tn >= 64) {
        const dim3 grid(static_cast<unsigned>(tn + 7) / 8, static_cast<unsigned>(nky));
        exl3::sgemv::launch_strict<1>(tr, x, out, tk, tn, ka, halfk, grid, static_cast<size_t>(tkc) * 64, st);
        return;
    }
    const dim3 grid(static_cast<unsigned>(tn + 3) / 4, static_cast<unsigned>(nky));
    if (exl3::pairable_ka(ka, halfk)) {
        exl3::gemv_batch<1, true><<<grid, 256, 0, st>>>(tr, x, out, tk, tn, ka, halfk);
    } else {
        exl3::gemv_batch<1, false><<<grid, 256, 0, st>>>(tr, x, out, tk, tn, ka, halfk);
    }
}
