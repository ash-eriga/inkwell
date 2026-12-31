// Launch ABI for the Inkling kernel group (kernels/inkling/).
//
// Same contract as inkwell_cuda.h: one `extern "C"` wrapper per kernel,
// defined next to the kernel, taking the launching stream as a `void*` last
// argument, so the Rust side has one static symbol per kernel.
//
// Formats: the KV cache is FP16 (exact default) or E4M3 (opt-in). The
// INT8/E5M2/K8V4 families of the Inkwell donor are not ported; keeping two
// formats is what the parity suite gates (DESIGN §6.5).
//
// Attention geometry is Inkling's: head_dim = 128, n_head = 3 * n_head_kv
// (24/8). Both are structural in the kernels below (128-wide register tiles).

#pragma once

#include <cstddef>
#include <cstdint>

// KV cache format id, matching `inkling::KvFormat` on the Rust side.
#define INK_KV_F16 0
#define INK_KV_E4M3 1
#define INK_KV_K8V4 2

// One KV cache pass. Pointer-passed so the Rust and C layouts only have to
// agree field by field; `fmt` selects which payload pointer is live.
typedef struct InkKvSlot {
  void* kq;      // E4M3 key bytes, [cap][krow] (fmt == INK_KV_E4M3)
  void* vq;      // E4M3 value bytes, [cap][vrow]
  void* khp;     // FP16 keys, [n_kv_head][cap][128] halves (fmt == INK_KV_F16)
  void* vhp;     // FP16 values, [n_kv_head][cap][128] halves
  int cap;       // ring capacity in tokens
  int is_swa;    // 1: row = pos % cap (sliding window), 0: row = pos
  int n_kv_head; // KV heads in the ring (8 for Inkling)
  int fmt;       // INK_KV_F16 or INK_KV_E4M3
  int krow;      // bytes per E4M3 key row (>= 128 * n_kv_head)
  int vrow;      // bytes per E4M3 value row (>= 128 * n_kv_head)
} InkKvSlot;

extern "C" {

// ---- exact decode attention (kernels/inkling/inkling_attn.cu) ----

// Single-block GQA3 exact decode: one CTA per KV head, 256 threads, three
// query heads sharing it. Scores land in dynamic shared memory, the softmax
// runs in f32 over the whole window, V is re-read through a 128-row tile.
// `mask` holds n_kv window entries plus the zero-logit sink at mask[n_kv];
// `bias` is [n_kv][b_s2] per head. `d_nkv` overrides `n_kv` when non-null
// (shape-invariant graph capture). k/v strides are in BYTES.
// Requires 3 * n_kv * 4 + 1600 <= sm_bytes and head_dim == 128.
void inkwell_attn_decode_gqa3_exact(const void* k, const void* v,
                                    const float* q, const float* bias,
                                    const float* mask, float* out, int n_kv_head,
                                    int n_kv, const int* d_nkv,
                                    const int* d_row0, int k_s1, int k_s2,
                                    int v_s1, int v_s2, int q_s2, int b_s2,
                                    float scale, void* stream);

// Split-K decode attention, KV16 or E4M3 rows. Grid (nchunks, n_kv_head *
// nsub), 64 threads (two warps, each lane owning four V columns).
// Partials are `part[(chunk * nh + h) * 130 + {max, den, acc[128]}]`; feed
// them to inkwell_attn_decode_reduce. `n_kv` is the live length, `cap_nkv`
// bounds the launched chunk grid, `d_nkv` overrides both when non-null.
void inkwell_attn_decode_splitw(const void* k, const void* v, const float* q,
                                const float* bias, const float* mask,
                                float* part, int nh, int n_kv_head, int n_kv,
                                const int* d_nkv, const int* d_row0, int k_s1,
                                int k_s2, int v_s1, int v_s2,
                                const void* meta, int m_s1, int m_s2,
                                int q_s2, int b_s2, float scale,
                                int chunk_len, int fmt, int hk_rot,
                                const float* pkv_pat,
                                const unsigned char* pkv_idx, void* stream);

// Merge chunk partials: one CTA per query head, 128 threads. `nchunks` is the
// launched grid width; the live count is recomputed from `n_kv` and
// `chunk_len` so inactive chunks' stale partials are never summed.
void inkwell_attn_decode_reduce(const float* part, const float* mask,
                                float* out, int nh, int n_kv, const int* d_nkv,
                                int nchunks, int chunk_len, int hv_rot,
                                void* stream);

// ---- exact f32-softmax prefill attention (kernels/inkling/inkling_prefill.cu) ----

// Register-tiled flash attention, causal + sliding window, fp16 KV ring.
// One CTA per (KV head, 32-query block), 128 threads; every K/V tile is
// reused by the three GQA query heads. The softmax denominator is f32 and
// exact (no int8 QK, no quantized sum). q/out are [C][nh][128], K/V are
// [n_kv_head][kv_cap][128] halves indexed `logical % kv_cap` when swa_win>0,
// `pos0 + row` is the absolute position of the first query.
void inkwell_flash_prefill_gqa3(const void* k, const void* v, const float* q,
                                float* out, int C, int pos0, int nh,
                                int n_kv_head, int kv_cap, int swa_win,
                                float scale, void* stream);

// ---- KV append / ring (kernels/inkling/inkling_kvq.cu) ----

// Append one token: one CTA per KV head, 128 threads (one per head dim).
// `kcur`/`vcur` are [n_kv_head][128] f32. `pos` is a device scalar; `dep`
// receives 1.0 once the write is visible so a following launch can spin on
// it. SWA slots write row `pos % cap` (the ring eviction).
void inkwell_kv_append_f16(const float* kcur, const float* vcur,
                           const int* pos, const InkKvSlot* slot, float* dep,
                           void* stream);
void inkwell_kv_append_e4m3(const float* kcur, const float* vcur,
                            const int* pos, const InkKvSlot* slot, float* dep,
                            void* stream);

// Batched prefill writer: rows are [token][n_kv_head * 128] f32, positions
// pos0 .. pos0+C-1, one CTA per KV head walking positions in order so the
// ring dependencies match the single-token path exactly.
void inkwell_kv_write_batch_f16(const float* k, const float* v,
                                const InkKvSlot* slot, int C, int pos0,
                                void* stream);
void inkwell_kv_write_batch_e4m3(const float* k, const float* v,
                                 const InkKvSlot* slot, int C, int pos0,
                                 void* stream);

// E4M3 quantizer used by the opt-in KV path (same converter the append
// kernels inline): one byte per input element, saturating, RNE, -0 on -0.
void inkwell_kv_quant_e4m3(const float* src, unsigned char* dst, int n,
                           void* stream);

// ---- loop glue (kernels/inkling/inkling_glue.cu) ----

// In-place logit softcap: x = cap * tanh(x / cap).
void inkwell_softcap(float* x, int n, float cap, void* stream);

// In-place row clip to an L2 norm <= threshold, with an optional per-channel
// scale applied first: x[r][i] *= scale[i] then the whole row scales by
// min(1, thr / (|row| + 1e-6)).
void inkwell_clip(float* x, const float* scale, int dim, int n_rows,
                  float threshold, void* stream);

// y[col][i] = x[col][i] * w[col][i] * min(1, thr / (|x*w|[col] + 1e-6)).
void inkwell_clip_l2(const float* x, const float* w, float* y, int d, int h,
                     float threshold, void* stream);

// Short-conv K/V projection: dst[r] = sum_c bf16(w[r][c]) * y[c] over
// 2 * ncols2 columns. `wk`/`wv` are bf16 (top 16 bits of f32) rows,
// `xk`/`xv` f32 inputs; blockIdx.y == 0 handles K, 1 handles V.
void inkwell_kv_sconv(const void* wk, const void* wv, const float* xk,
                      const float* xv, float* dk, float* dv, int nrows,
                      int ncols2, void* stream);

// Residual-stack softmax mix over pointer-tabled state columns:
// out[:,qc] = sum_j normed(col_j) * softmax(scale * normed(col_j) . q[:,qc])[j].
// `rowptr` is a HOST array of up to 9 device column pointers; `q` is
// [qcols][embd] f32, `out` [qcols][embd]. The Inkling 2304 embedding takes a
// spill-free shared-memory variant; other sizes the generic kernel.
void inkwell_mix_ptrs(const float* const* rowptr, const float* q, float* out,
                      int embd, int rows, int qcols, float scale, void* stream);

// Graph-capture variant: the row pointer table and live count are read from
// device memory (`rows_dev` holds up to 9 pointers, `nrows_dev` one int), so
// a captured launch replays with fresh rows. Inkling geometry, any qcols.
void inkwell_mix_ptrs_dev(const float* const* rows_dev, const int* nrows_dev,
                          const float* q, float* out, int embd, int qcols,
                          float scale, void* stream);

// One-launch decode pre-projection: per Q head a scaled clip, per K/V head a
// 4-tap conv step (state ring updated in place) with K clipped and V
// per-head RMS-normalized, both appended to the FP16 ring at kvpos[0], per R
// head a scaled clip, plus an optional fused sink projection + relative-bias
// gather (sink_w null skips it) into out + sink_bias_off. Grid is
// 2*nh + 2*hkv blocks of 256 threads; `out` holds
// [(nh + 2*hkv) * hd + nh * nrel] f32.
void inkwell_attn_qkvr_prep(
        const float* proj, int nmax, const float* dynkv,
        const float* kw, const float* vw, const float* qw, const float* rw,
        const float* tau, float* state, int k_region_off, int v_region_off,
        float* out, const int* kvpos, void* kdst, void* vdst, void* mdst, int kvcap,
        int hd, int nh, int hkv, int nrel,
        float conv_scale, float qk_thr, float rel_thr,
        const void* sink_w, const float* sink_inp, const void* sink_rel_bias,
        const void* sink_pos, const int* sink_dnkv,
        int sink_bias_off, int sink_ystride, int sink_nkv_static, int sink_ncols2,
        int sink_mode, int sink_swa, int sink_rel_extent,
        int hk_rot, int hv_rot, const float* pkv_pat,
        unsigned char* pkv_idx, const int* pkv_npat, void* stream);

// Online PatternKV-V4 K-means mining (M = 16 patterns/head, 4 iterations) on
// post-conv RMS-normed V at prefill chunk 0 (pos0 == 0 && C >= 16).
void inkwell_pf_k8v4_pkv_mine(const float* vproj, const float* dynkv,
                              const float* vw, const float* state,
                              float* pkv_pat, int* pkv_npat,
                              int C, float conv_scale, int hd, int hkv,
                              void* stream);

// Loop controller: y[i] = (cur[i] - tanh(g3[ng+i]) * cur[i]) + tanh(g3[i]) * msg[i].
void inkwell_ctrl_apply(const float* g3, const float* cur, const float* msg,
                        float* y, int n, int ng, void* stream);

// Loop controller with the gate GEMV folded in: x holds 2n rows of 64
// columns (gain rows 0..n, forget rows fo..fo+n); y is the 64-wide gate
// vector. `x_is_bf16` selects bf16 (top-16-bits) or f32 weights.
void inkwell_gf_apply(const void* x, int x_is_bf16, const float* y,
                      const float* cur, const float* msg, float* dst, int n,
                      int fo, void* stream);

// Fused mlp.gate: 128 bf16 rows dotted against the f32 gate vector and the
// 128-expert top-k router in one launch. out[0..k) = normalized weights,
// out[k..2k) = selected ids as i32 bit patterns. `nrows` must be 128.
void inkwell_gate_router_fused(const void* w, const float* x, const void* bias,
                               void* out, int nrows, int ncols2, int k,
                               float wscale, float wfloor, void* stream);

}  // extern "C"
