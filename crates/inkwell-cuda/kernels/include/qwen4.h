// Launch ABI for the Inkwell V0.2 `qwen4/` kernel group.
//
// Every kernel is launched through an `extern "C"` wrapper defined next to its
// definition, so the Rust side has one static symbol per kernel and no dynamic
// lookup on the hot path (DESIGN §5). All wrappers take the launching stream as
// a `void*` (a `cudaStream_t`) in the last argument.
//
// Geometry is the Qwen4-35B-A3B one: `n_embd` 2048, 4 hyper-connection
// streams, 16 q heads of 256 dims over 2 kv heads, DeltaNet d_state 128 with 16
// key and 32 value heads, a 4-tap depthwise conv, 256 experts with 8 active,
// and a 4-head 128-dim lightning indexer.

#pragma once

#include <cstddef>
#include <cstdint>

extern "C" {

// ---- DeltaNet: 30 of the 40 layers (kernels/qwen4/qwen4_deltanet.cu) ----

// Causal depthwise conv1d + silu with the k-1 taps held in a ring, plus the
// state shift folded into the write of the newest tap.
//   state: [k-1][channels], taps at (pos + j) % (k-1); w: [k][channels]
//   x, out: [channels]; row (token) position `pos`
void inkwell_qwen4_conv1d_ring(float* state, const float* x, const float* w, float* out,
                               int channels, int k, unsigned pos, void* stream);

// The same conv over `rows` consecutive tokens from ring position `pos0`,
// pitched x/out planes. Row t is bit-identical to the single-row launch.
void inkwell_qwen4_conv1d_rows(float* state, const float* x, const float* w, float* out,
                               int channels, int k, unsigned pos0, int rows,
                               long long x_pitch, long long o_pitch, void* stream);

// Ring-state copy: `dst[0..n) = src[0..n)`. MTP snapshot (`snap <- ring`) and
// rewind (`ring <- snap`) are this one launch with the arguments swapped.
void inkwell_qwen4_conv_copy(float* dst, const float* src, int n, void* stream);

// beta = sigmoid(ba[v]), gate = softplus(ba[n+v] + dt_bias[v]) * a[v], for
// `rows` tokens of `n` value heads. Pitched `ba` (2n per row) and `beta`/`gate`.
void inkwell_qwen4_deltanet_gate(const float* ba, const float* dt_bias, const float* a,
                                 float* beta, float* gate, int n, int rows,
                                 long long ba_pitch, long long g_pitch, void* stream);

// out = rmsnorm_dh(x) * w * f(z): `use_silu` picks silu (the ggml DeltaNet
// convention) over sigmoid. `rows` x `n_heads` head-blocks, pitched planes;
// `z_off` is the head-block offset into the z plane.
void inkwell_qwen4_gated_rmsnorm(const float* x, const float* z, const float* w, float* out,
                                 int n_heads, int dh, int rows, float eps, int z_off,
                                 int use_silu, long long x_pitch, long long z_pitch,
                                 long long o_pitch, void* stream);

// One committed delta-rule step over `n_vh` value heads (state [n_vh][dv][dk],
// f32, rows of `dk` keys). `out` is the raw attention output scaled 1/sqrt(dk).
void inkwell_qwen4_deltanet_step(float* state, const float* q, const float* k, const float* v,
                                 const float* gate, const float* beta, float* out, int n_kh,
                                 int n_vh, int dk, int dv, float l2_eps, void* stream);

// The speculator's arm: identical `out`, but the rank-1 update is withheld into
// `pending` (see the layout note in qwen4_deltanet.cu) and the state is left
// untouched, so a rejected draft costs no copy.
void inkwell_qwen4_deltanet_step_pending(float* state, const float* q, const float* k,
                                         const float* v, const float* gate, const float* beta,
                                         float* out, float* pending, int n_kh, int n_vh, int dk,
                                         int dv, float l2_eps, void* stream);

// M = 1..4 verify rows in one pass over the state. Field-major `ptrs`, four
// slots each: q[0..4) k[4..8) v[8..12) gate[12..16) beta[16..20) out[20..24).
// Row 0 commits; rows 1..M-1 stage their pending slot ([r-1] of
// `pending_stride` floats), so the state matches M sequential commits and a
// rejected prefix costs nothing.
void inkwell_qwen4_deltanet_step_multi(float* state, const void* const* ptrs, float* pending,
                                       int pending_stride, int rows, int n_kh, int n_vh,
                                       int dk, int dv, float l2_eps, void* stream);

// Apply one withheld rank-1 update: state = state * decay + ks (x) delta, the
// same expression and the same contraction the committing step writes.
void inkwell_qwen4_deltanet_fold(float* state, const float* pending, int n_kh, int n_vh,
                                 int dk, int dv, void* stream);

// ---- Full attention: 10 of the 40 layers (kernels/qwen4/qwen4_attn.cu) ----

// Fused q/k preparation for one token: per-head rmsnorm (f64 sum), the output
// gate sigmoid, and partial RoPE over `n_rot` of `dh` dims.
//   qfull: [n_qh][2*dh] (q | gate per head), kraw: [n_kvh][dh]
//   q: [n_qh][dh], k: [n_kvh][dh], gate_sig: [n_qh][dh], freq: [n_rot/2]
void inkwell_qwen4_attn_qk_prep(const float* qfull, const float* qn, const float* kraw,
                                const float* kn, float* q, float* k, float* gate_sig,
                                const double* freq, long long pos, int n_qh, int n_kvh, int dh,
                                int n_rot, float eps, int fp32, void* stream);

// The same for `rows` chunk rows at positions `pos0 + row`, pitched planes.
void inkwell_qwen4_attn_qk_prep_rows(const float* qfull, const float* qn, const float* kraw,
                                     const float* kn, float* q, float* k, float* gate_sig,
                                     const double* freq, long long pos0, int rows, int n_qh,
                                     int n_kvh, int dh, int n_rot, float eps,
                                     long long q_full_pitch, long long k_raw_pitch,
                                     long long q_pitch, long long k_pitch, long long g_pitch,
                                     int fp32, void* stream);

// GQA decode over an fp16 KV cache (the exact default), returning
// `gate * softmax(q k^T / sqrt(dh)) v` per q head. `ids` is the cell list
// (`n_ids` of them, each in `[0, n_kv)`), sliced into `n_splits` flash-decoding
// splits; `scratch` holds `n_qh * n_splits * (dh + 2)` floats.
void inkwell_qwen4_attn_fp16(const void* kv, const int* block_table, int page_tokens,
                             const int* ids, int n_ids, int n_kv, const float* q,
                             const float* gate, float* out, int n_qh, int n_kvh, int dh,
                             float scale, float* scratch, long long scratch_bytes,
                             void* stream);

// The same math over a paged Q8_0 KV cache (opt-in): 34-byte ggml blocks,
// dequantized once per cell into shared and read by all `n_qh / n_kvh` heads.
void inkwell_qwen4_attn_paged_q8(const void* kv, const int* block_table, int page_tokens,
                                 const int* ids, int n_ids, int n_kv, const float* q,
                                 const float* gate, float* out, int n_qh, int n_kvh, int dh,
                                 float scale, float* scratch, long long scratch_bytes,
                                 void* stream);

// Exact f32-softmax prefill attention over flat f32 KV planes: one block per
// (row, kv head), online softmax, ascending cell order. Dense causal cells
// `0..pos0+row` when `ids` is null, else the per-row selected list.
void inkwell_qwen4_attn_online_rows(const float* q, const float* kc, const float* vc,
                                    const float* gate, float* out, const int* ids,
                                    int ids_stride, const int* n_ids_per_row, int rows,
                                    int pos0, int n_kv, int n_kh, int n_qh, int dh, float scale,
                                    long long q_pitch, long long kv_pitch, long long g_pitch,
                                    long long o_pitch, void* stream);

// ---- Native lightning indexer (QSA) (kernels/qwen4/qwen4_qsa.cu) ----

// score[p] = scale * sum_h relu(q[h] . k_pool[p][h]) straight off the Q8_0
// indexer store (one 136-byte pooled key per pool), 4 heads of 128 dims.
void inkwell_qwen4_qsa_score_q8(const void* idx, const float* q, float* score, int n_pool,
                                float scale, void* stream);

// Deterministic top-`n_top` of `n_pool` scores on the device: largest first,
// ties to the lower pool index, non-finite last.
void inkwell_qwen4_qsa_topk(const float* scores, int n_pool, int n_top, int* out,
                            void* stream);

// Scatter `n` compact `cell_bytes`-sized cells into the resident slab at
// `slots[i]`.
void inkwell_qwen4_qsa_scatter(void* dst, const void* src, const int* slots, int n,
                               int cell_bytes, void* stream);

// ---- Hyper-connections (kernels/qwen4/qwen4_hc.cu) ----

// mixed[r][e] = inv_hc * sum_s xn[r][s][e] * sigmoid(gate[r][s][e]).
void inkwell_qwen4_hc_pre(const float* xn, const float* gate, float* mixed, int rows, int n,
                          int hc, float inv_hc, void* stream);

// x[r][i] = silu(x[r][i] * inv_hc) over the low-rank rows of each row's inject
// GEMV output.
void inkwell_qwen4_hc_pre_act(float* x, int rows, int stride, int n, float inv_hc, void* stream);

// res[r][s][e] += block[r][e] * 2*sigmoid(inject[r][s] * inv_hc), in place.
void inkwell_qwen4_hc_post(float* res, const float* block, const float* inject, int rows, int n,
                           int hc, float inv_hc, void* stream);

// The same add with the per-stream weights already formed.
void inkwell_qwen4_hc_post_w(float* res, const float* block, const float* w, int rows, int n,
                             int hc, void* stream);

// Grouped rmsnorm: y = ((x as f64) * inv) as f32 * w[r % streams], `inv` from an
// ordered f64 chain. `par` spreads the sum over the block (same class of
// rounding, not the serial chain); it is off for the residual stream.
void inkwell_qwen4_grouped_norm(const float* x, const float* w, float* y, int rows, int streams,
                                int n, float eps, int par, void* stream);

// ---- Engram / PLE (kernels/qwen4/qwen4_ple.cu) ----

// gated[r][s][e] = val[r][e] * sigmoid(scaled f64 dot of the normalized key and
// query streams); qnorm[r][s][e] is the normalized query, the conv's input.
void inkwell_qwen4_ple_norm_gate(const float* res, const float* key, const float* val,
                                 const float* gk, const float* gq, float* gated, float* qnorm,
                                 float eps, float scale, int rows, int stream_n_embd,
                                 int stream_hc, void* stream);

// normed = grouped_rmsnorm(gated, gc) over the `[rows][hc][n_embd]` plane.
void inkwell_qwen4_ple_normed(const float* gated, const float* gc, float* normed, float eps,
                              int rows, int stream_n_embd, int stream_hc, void* stream);

// Depthwise causal conv (4 taps, dilation 3, so a 9-deep history) over the
// rows in token order, carrying `hist` across them, then silu.
void inkwell_qwen4_ple_conv(const float* normed, const float* convw, const float* hist0,
                            float* conv_out, float* hist_out, int rows, int channels,
                            void* stream);

// res += gated + conv_out over `total` values.
void inkwell_qwen4_ple_res_add(const float* gated, const float* conv_out, float* res, int total,
                               void* stream);

// ---- MoE block (kernels/qwen4/qwen4_moe.cu) ----

// Router: gate = softmax(logits) when `sigmoid_gate` is 0, sigmoid(logits)
// otherwise; ids = top `n_use` of the gate, ties to the lower expert; weights
// renormalised to sum 1. One block per row. `prob_out` may be null.
void inkwell_qwen4_moe_route(const float* logits, int* ids, float* weights, int n_experts,
                             int n_use, int rows, int sigmoid_gate, float* prob_out,
                             void* stream);

// Gather `n_rows` rows of a `[n_experts][ncols]` f32 table into slot order:
// dst[s][c] = src[ids[s]][c].
void inkwell_qwen4_moe_gather(float* dst, const float* src, const int* ids, int n_rows,
                              int ncols, void* stream);

// out[r][c] = sum_s w[r][s] * dn[r][s][c] + shared[r][c] (an optional shared
// expert); `dn` is rows x n_slots x ncols, `w` rows x n_slots.
void inkwell_qwen4_moe_combine(const float* dn, const float* w, const float* shared, float* out,
                               int ncols, int n_slots, int rows, void* stream);

void inkwell_qwen4_kv_pack_nvfp4(const float*, const float*, void*, int, void*);
void inkwell_qwen4_kv_scatter_nvfp4(const void*, const int*, void*, int, int, void*);
void inkwell_qwen4_attn_nvfp4_rows(const void*, const int*, const int*, const float*, const float*,
                                 float*, float*, int, int, int, void*);
void inkwell_qwen4_attn_online_nvfp4_rows(const void*, const int*, const int*, const float*, const float*,
                                        float*, int, int, void*);

// Int8 dp4a prefill attention (kernels/qwen4/qwen4_attn_dp4a.cu), approximating
// the online kernels above. Rows [0, dense) attend the causal cells
// 0..pos0+row and ignore `ids`/`counts`; rows [dense, rows) attend
// ids[row * 2056 ..][0 .. counts[row]), skipping cells outside [0, slots) and,
// for FP16, cells past the row's own position. `gate` is already sigmoided.
// `kv`, `ids`, `q`, `gate` and `out` are 16-byte aligned.
void inkwell_qwen4_attn_dp4a_nvfp4_rows(const void* slab, const int* ids, const int* counts,
                                        const float* q, const float* gate, float* out, int pos0,
                                        int dense, int rows, int slots, void* stream);
void inkwell_qwen4_attn_dp4a_fp16_rows(const void* kv, const int* ids, const int* counts,
                                       const float* q, const float* gate, float* out, int pos0,
                                       int dense, int rows, int slots, void* stream);

// ---- DFly2-QSA drafter primitives (kernels/qwen4/dfly2_qsa.cu) ----

void inkwell_dfly2_rmsnorm_f16g(const float* x, const float* gamma, float* y, int rows,
                                int n, float eps, void* stream);
void inkwell_dfly2_add_inplace(float* dst, const float* src, int n, void* stream);
void inkwell_dfly2_add3(float* out, const float* a, const float* b, const float* c,
                        int n, void* stream);
void inkwell_dfly2_mtp_slot0(const float* emb, const float* fused, const float* gate,
                             const float* mask, float* x, int n, int slots, void* stream);
void inkwell_dfly2_norm_rope(const float* x, const float* gamma, const double* freq,
                             float* y, int rows, int heads, int dh, int n_rot,
                             long long pos0, float eps, void* stream);
void inkwell_dfly2_conf_sigmoid(const float* x, const float* w, const float* b, int n,
                                float* out_prob, void* stream);
void inkwell_dfly2_capture_fp16(const void* src, const int* ids, void* dst, int n_ids,
                                int src_cells, void* stream);
void inkwell_dfly2_capture_nvfp4(const void* src, const int* ids, void* dst, int n_ids,
                                 int src_cells, void* stream);
void inkwell_dfly2_gather_nvfp4(const void* src, const int* ids, void* dst, int n_ids,
                                int src_slots, void* stream);
void inkwell_dfly2_dequant_nvfp4_compact(const void* src, void* dst, int n_ids,
                                         void* stream);
void inkwell_dfly2_split_qgate(const float* qraw, float* q, float* gate,
                               int rows, int heads, int dh, void* stream);
void inkwell_dfly2_sigmoid(float* x, int n, void* stream);
void inkwell_dfly2_cat2(float* out, const float* a, const float* b, int n, void* stream);
void inkwell_dfly2_attn_batch(const void* kv, const float* q, int total,
                              float* partial, void* stream);
void inkwell_dfly2_attn_combine(const float* partial, const float* gate,
                                float* out, int rows, void* stream);

}  // extern "C"
