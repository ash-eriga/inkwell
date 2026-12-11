// Shared launch ABI for Inkwell V0.2 CUDA kernels.
//
// Every kernel is launched through an `extern "C"` wrapper defined next to
// its definition, so the Rust side has one static symbol per kernel and no
// dynamic lookup on the hot path (DESIGN §5). All wrappers take the
// launching stream as a `void*` (a `cudaStream_t`).

#pragma once

#include <cstddef>
#include <cstdint>

extern "C" {

// y[r] = (x[r] / sqrt(mean(x^2) + eps)) * w, one block per row, f32 math.
void inkwell_rmsnorm_f32(const float* x, const float* w, float* y,
                         int rows, int n, float eps, void* stream);

// z = x + y over n elements.
void inkwell_add_f32(const float* x, const float* y, float* z, int n,
                     void* stream);

// z = silu(x) * y over n elements: x / (1 + exp(-x)) * y.
void inkwell_silu_mul_f32(const float* x, const float* y, float* z, int n,
                          void* stream);

// Partial RoPE: for each row of `rows` x (2*n_rot) interleaved pairs, rotate
// the pairs in place. Row `r` uses position `pos_offset + r`.
//   x: [rows, 2*n_rot], interleaved (x0, x1, x2, x3, ...)
void inkwell_rope_partial_f32(float* x, int rows, int n_rot, float base,
                              int pos_offset, void* stream);

// ---- EXL3 (kernels/exl3/) ----

// M=1 stock mul1 stream GEMV for every rate K in {1.5..5} plus K=6.
// trel: tk*tn tiles of words_of(ka,halfk) u32; xh: tk*16 f32 (Hadamard out);
// t: nky * tn*16 f32 partials (had_out sums the nky slices).
void inkwell_exl3_gemv_m1(const void* trel, const void* xh, void* t, int tk,
                          int tn, int ka, int halfk, int nky, void* stream);

// M=2..4 batched verify GEMV: one weight stream dotted against `nm` rows.
// xh: nm * tk*16 f32; t: [nky][nm][tn*16] f32 partials.
void inkwell_exl3_gemv_mb(const void* trel, const void* xh, void* t, int nm,
                          int tk, int tn, int ka, int halfk, int nky, void* stream);

// Hadamard in/out. had_in_b: x/xh are [m][k] contiguous, suh [k] f16 bits.
// had_out_b: t is [nky][m][n] (tstride = m*n between z slices), y [m][n].
void inkwell_exl3_had_in(const void* x, const void* suh, void* xh, int k,
                         void* stream);
void inkwell_exl3_had_in_b(const void* x, const void* suh, void* xh, int k,
                           int m, void* stream);
void inkwell_exl3_had_in_gated(const void* a, const void* gate, const void* suh,
                               void* xh, int k, void* stream);
void inkwell_exl3_had_out(const void* t, const void* svh, void* y, int n,
                          int nky, int tstride, void* stream);
void inkwell_exl3_had_out_b(const void* t, const void* svh, void* y, int n,
                            int nky, int tstride, int m, void* stream);

// MoE expert staging: copy the (slot,proj) blobs named by `ids` into the
// staging arena and repoint the staging descriptors. Blob extents are launch
// arguments (trel_tiles = tk*tn; suh/svh byte sizes per projection pair).
void inkwell_exl3_moe_stage(const void* descs_g, const void* descs_u,
                            const void* descs_d, const int* ids, void* staging,
                            void* sdescs_g, void* sdescs_u, void* sdescs_d,
                            long long trel_tiles, int suh_b_gu, int svh_b_gu,
                            int suh_b_d, int svh_b_d, long long stage_proj,
                            int nslots, void* stream);

// Per-layer LFU cache resolve (uniform slots) and variable-size kslot resolve.
// map[s]: slot, EXL3_PF_BASE+p (prefetch bank) or EXL3_DIRECT; miss[s]: copy
// needed. Serial single-thread kernels (<= 64 slots; decision cost is trivial
// next to the copies).
void inkwell_exl3_cache_resolve(const int* ids, int* tag, int* map, int* miss,
                                int* cnt, int nslots, int k, const int* ptag,
                                const int* pready, int* pf_hit,
                                const int* pnexp, int key_base,
                                int force_direct, int* hm, void* stream);
void inkwell_exl3_kslot_resolve(const int* ids, uint64_t* soff,
                                int* tag, int* map, int* miss, int* cnt,
                                int nslots, int kmax, const int* gexp, int* fl,
                                const int* ptag, const int* pready,
                                int* pf_hit, const int* pnexp, int key_base,
                                int force_direct, int* hm, void* stream);

// Miss copy: per (slot,proj) blocks; modes 1/2/3 = 3n blocks (1: suh+svh tail,
// 2: trellis bulk, 3: meta only), 4 = G+U (2n), 5 = D (n). nparts y-splits.
void inkwell_exl3_moe_ccopy(const void* descs_g, const void* descs_u,
                            const void* descs_d, const int* ids, void* cache,
                            const int* map, const int* miss, void* bank,
                            long long slot_proj, void* sdescs_g, void* sdescs_u,
                            void* sdescs_d, int mode, const int* pnexp,
                            const uint64_t* soff, long long trel_tiles,
                            int suh_b_gu, int svh_b_gu, int suh_b_d,
                            int svh_b_d, int blocks, int nparts, void* stream);

// Expert epilogues: situ/swiglu activations over [nslots, ncols] slot rows
// (gu rows are [gate ; up]), and the weighted expert sum.
void inkwell_exl3_situ_pair(const float* gu, const float* sgu, float* hid,
                            float situ_beta, float situ_lin_beta,
                            long long ncols, long long nslots, void* stream);
void inkwell_exl3_swiglu_pair(float* y, const float* gu, long long nslots,
                              long long ncols, void* stream);
void inkwell_exl3_expert_wsum(const float* dn, const float* w, const float* sd,
                              float* out, long long ncols, long long nslots,
                              void* stream);

// Prefill: exact fp32 tiled GEMM path (M = 16..128). had stages in/out around
// inkwell_exl3_gemm_pf; k and n are multiples of 128 (Hadamard blocks).
void inkwell_exl3_had_in_pf(const void* x, const void* suh, void* xh, int m,
                            int k, void* stream);
void inkwell_exl3_had_out_pf(const void* t, const void* svh, void* y, int m,
                             int n, void* stream);
void inkwell_exl3_gemm_pf(const void* trel, const void* xh, void* t, int m,
                          int tk, int tn, int ka, int halfk, void* stream);

}  // extern "C"
