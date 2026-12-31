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

// Vocab argmax, one launch for up to 4 rows (MTP verify). out_id/out_val hold
// `rows` entries. Contract: strictly greatest element wins, ties go to the
// lowest index, NaN never wins; a row with no comparable element yields id
// 0xffffffff and val -inf.
void inkwell_argmax_f32(const float* x, unsigned int* out_id, float* out_val,
                        int n, int rows, void* stream);

// Per-block radix top-k over vocab logits (k <= 64, rows <= 5).
// Emits g * k (id, val) pairs per row, where g = min(32, max(1, (n + 2047) / 2048)).
void inkwell_topk_f32(const float* x, unsigned int* out_id, float* out_val,
                      int n, int rows, int k, void* stream);

// Token embedding gather: rows `tokens[r]` of a [vocab][n_embd] bf16 (or fp16)
// table written as f32 (out_f16 == 0) or fp16 rows. Up to 4 rows per launch.
void inkwell_embed_gather_bf16(const void* table, const int* tokens, void* out,
                               int n_embd, int rows, int out_f16, void* stream);
void inkwell_embed_gather_f16(const void* table, const int* tokens, void* out,
                              int n_embd, int rows, int out_f16, void* stream);

// Batched fp16-weight / f32-acc GEMV: y[m][n] = w[n][k] @ x[m][k], w row-major
// fp16, x f32, accumulation f32. `m` is 1 (decode) to 512 (prefill); n == 1
// and non-multiple tails are supported.
void inkwell_gemv_f16(const void* w, const float* x, float* y, int n, int k,
                      void* stream);
void inkwell_gemv_f16_b(const void* w, const float* x, float* y, int m, int n,
                        int k, void* stream);

// Pack `cells` consecutive KV cells from pitched f32 K/V planes (k_stride /
// v_stride in f32 per cell) into the attn_fp16 cell layout: cell c at
// dst + c * (2*n_kvh*dh) halves, all K heads then all V heads.
void inkwell_kv_pack_f16(void* dst, const float* k, const float* v, int n_kvh,
                         int dh, int cells, int k_stride, int v_stride,
                         void* stream);

// z = fp16(x) elementwise over n elements.
void inkwell_f32_to_f16(void* dst, const float* src, long long n, void* stream);

// Shared-expert sigmoid gate: dst[r][c] = src[r][c] * sigmoid(gates[r]).
void inkwell_gate_mul_f32(const float* gates, const float* src, float* dst,
                          int m, int n, void* stream);

// Unmerged LoRA delta: y[m][n] += scale * b[n][r] @ (a[r][k] @ xv[m][k]), f32
// throughout, with xv = x, or x * sigmoid(gate) when `gate` is non-null
// (gate: [m][k]). `tmp` is [m][r] scratch. Launches nothing when `scale` is 0
// or any dimension is not positive.
void inkwell_lora_add_f32(const float* x, const float* gate, const float* a,
                          const float* b, float* tmp, float* y, int m, int k,
                          int n, int r, float scale, void* stream);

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
void inkwell_exl3_swiglu_split(float* y, const float* gu, long long un,
                               long long nslots, long long ncols, void* stream);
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
