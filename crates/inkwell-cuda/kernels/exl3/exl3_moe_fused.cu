// Fused routed-expert EXL3 chains (one launch per MoE half, DESIGN §5).
//
// The engine's per-expert chain costs ~10 launches per (row, expert) pair —
// at M=4 that is ~320 launches per layer, and the launch tax dwarfs the
// trellis math. These kernels run the whole `had_in -> gemv -> had_out`
// chain for one expert (all rows that drew it, decode amortized) inside a
// one block per 128 output columns. The GEMV stage is `exl3_sgemv.cuh`'s stream-decode core
// (warp per tile column, the item's rows staged as x planes so each lane
// decodes its 8 windows once per tile row): the same per-row FFMA order as
// the M=1 sgemv kernel, so batched rows stay bit-equal to serial rows, and
// the per-row affine epilogue matches the split gemv's `finish` before the
// output butterfly.
//
//   q4_moe_gate_up_kernel: grid (items, 2, n/128) — one gate or up chunk
//     into the pair-adjacent `gu` plane.
//   q4_moe_down_kernel:    grid (items, n/128) — the down projection, one
//     128-output chunk per block (n can exceed smem), activations already
//     silu'd into `act`.
//
// Item inputs are host-built per MoE call, grouped by row count so every
// launch's NP matches its rows exactly (no padded MAC work).

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "exl3_common.cuh"
#include "exl3_moe_fused_k.cuh"

// ---------------------------------------------------------------------------
// launchers: NP dispatch per row-count group (Qwen4 expert tiers ka 2 and 4;
// the sgemv core covers every shipped rate, so no WM split is needed).
// ---------------------------------------------------------------------------
namespace {

template <int NP>
void launch_gu(const void* bank, long long slot_bytes,
               const int* item_slot, const int* item_pairs, const int* item_np,
               const int* seg, const float* x, float* gu, float* xh,
               int n_items, int rows,
               int n_use, int k, int n, int ka, int halfk, long long ogt,
               long long ogs, long long ogv, long long out, long long ous,
               long long ouv, cudaStream_t st) {
    const dim3 grid(static_cast<unsigned>(n_items), 2, static_cast<unsigned>(n >> 7));
    const size_t bytes = static_cast<size_t>(NP) * k * 4;
    switch (exl3::gate_rate_index(ka, halfk)) {
        case 0: exl3::q4_moe_gate_up_rate<NP, 2><<<grid, 256, bytes, st>>>(
                (const uint8_t*)bank, slot_bytes, item_slot, item_pairs, item_np, seg, x,
                gu, xh, rows, n_use, k, n, ka, halfk, ogt, ogs, ogv, out, ous, ouv); return;
        case 1: exl3::q4_moe_gate_up_rate<NP, 3><<<grid, 256, bytes, st>>>(
                (const uint8_t*)bank, slot_bytes, item_slot, item_pairs, item_np, seg, x,
                gu, xh, rows, n_use, k, n, ka, halfk, ogt, ogs, ogv, out, ous, ouv); return;
        case 2: exl3::q4_moe_gate_up_rate<NP, 4><<<grid, 256, bytes, st>>>(
                (const uint8_t*)bank, slot_bytes, item_slot, item_pairs, item_np, seg, x,
                gu, xh, rows, n_use, k, n, ka, halfk, ogt, ogs, ogv, out, ous, ouv); return;
    }
    q4_moe_gate_up_kernel<NP><<<grid, 256, bytes, st>>>(
        (const uint8_t*)bank, slot_bytes, item_slot, item_pairs, item_np, seg, x,
        gu, xh, rows, n_use, k, n, ka, halfk, ogt, ogs, ogv, out, ous, ouv);
}

template <int NP>
void launch_dn(const void* bank, long long slot_bytes,
               const int* item_slot, const int* item_pairs, const int* item_np,
               const int* seg, const float* act, float* dn, int n_items, int rows, int n_use,
               int k, int n, int ka, int halfk, long long ot, long long os,
               long long ov, cudaStream_t st) {
    const dim3 grid(static_cast<unsigned>(n_items),
                    static_cast<unsigned>(n >> 7));
    q4_moe_down_kernel<NP><<<grid, 256, static_cast<size_t>(NP) * k * 4, st>>>(
        (const uint8_t*)bank, slot_bytes, item_slot, item_pairs, item_np, seg, act,
        dn, rows, n_use, k, n, ka, halfk, ot, os, ov);
}

}  // namespace

extern "C" void inkwell_q4_moe_gate_up(const void* bank, long long slot_bytes,
                                       const int* item_slot,
                                       const int* item_pairs, const int* item_np,
                                       const int* seg, int np, const float* x,
                                       float* gu,
                                       float* xh, int n_items, int rows,
                                       int n_use, int k, int n, int ka,
                                       int halfk, long long ogt, long long ogs,
                                       long long ogv, long long out,
                                       long long ous, long long ouv,
                                       void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (np) {
        case 1: launch_gu<1>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, x, gu, xh,
                             n_items, rows, n_use, k, n, ka, halfk, ogt, ogs, ogv, out, ous,
                             ouv, st);
            break;
        case 2: launch_gu<2>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, x, gu, xh,
                             n_items, rows, n_use, k, n, ka, halfk, ogt, ogs, ogv, out, ous,
                             ouv, st);
            break;
        case 3: launch_gu<3>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, x, gu, xh,
                             n_items, rows, n_use, k, n, ka, halfk, ogt, ogs, ogv, out, ous,
                             ouv, st);
            break;
        case 4: launch_gu<4>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, x, gu, xh,
                             n_items, rows, n_use, k, n, ka, halfk, ogt, ogs, ogv, out, ous,
                             ouv, st);
            break;
        default: launch_gu<5>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, x, gu, xh,
                              n_items, rows, n_use, k, n, ka, halfk, ogt, ogs, ogv, out, ous,
                              ouv, st);
            break;
    }
}

extern "C" void inkwell_q4_moe_down(const void* bank, long long slot_bytes,
                                    const int* item_slot, const int* item_pairs,
                                    const int* item_np, const int* seg, int np,
                                    const float* act,
                                    float* dn, int n_items, int rows, int n_use,
                                    int k, int n, int ka, int halfk,
                                    long long ot, long long os, long long ov,
                                    void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (np) {
        case 1: launch_dn<1>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, act, dn,
                             n_items, rows, n_use, k, n, ka, halfk, ot, os, ov, st);
            break;
        case 2: launch_dn<2>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, act, dn,
                             n_items, rows, n_use, k, n, ka, halfk, ot, os, ov, st);
            break;
        case 3: launch_dn<3>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, act, dn,
                             n_items, rows, n_use, k, n, ka, halfk, ot, os, ov, st);
            break;
        case 4: launch_dn<4>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, act, dn,
                             n_items, rows, n_use, k, n, ka, halfk, ot, os, ov, st);
            break;
        default: launch_dn<5>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, act, dn,
                              n_items, rows, n_use, k, n, ka, halfk, ot, os, ov, st);
            break;
    }
}
