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
    // Stream-decode wins where the grid is wide enough to fill the SMs (measured:
    // >= ~2 waves, i.e. tn >= 192, or any K >= 5 shape at tn >= 144); the ring
    // pipeline's 4-tiles-per-block grid is faster on the narrow decode shapes.
    // The same rule (plus the smem bound, shared with gemv_mb) decides both
    // cores so batched verify keeps its bit-exact M=1 correspondence wherever
    // both paths run the same core.
    const int kk = ka * 2 + halfk;
    if (4LL * tkc * 16 * 4 <= 48 * 1024
        && (tn >= 192 || (kk >= 10 && tn >= 144))) {
        const dim3 grid(static_cast<unsigned>(tn + 7) / 8, static_cast<unsigned>(nky));
        exl3::sgemv::gemv_s<1><<<grid, 256, static_cast<size_t>(tkc) * 64, st>>>(
            tr, x, out, tk, tn, ka, halfk);
        return;
    }
    const dim3 grid(static_cast<unsigned>(tn + 3) / 4, static_cast<unsigned>(nky));
    if (exl3::pairable_ka(ka, halfk)) {
        exl3::gemv_batch<1, true><<<grid, 256, 0, st>>>(tr, x, out, tk, tn, ka, halfk);
    } else {
        exl3::gemv_batch<1, false><<<grid, 256, 0, st>>>(tr, x, out, tk, tn, ka, halfk);
    }
}
