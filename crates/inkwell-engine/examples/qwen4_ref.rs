//! CPU reference forward for one Qwen4 prefill, for numeric bisection
//! against the engine. `inkwell_cuda::refops` is the EXL3 oracle; everything
//! else is plain host math transcribed from the Prometheus reference.
//!
//! ```text
//! INKWELL_MODEL=<dir> cargo run --release -p inkwell-engine --example qwen4_ref -- \
//!     --ids 760,6511,314,9338
//! ```
//!
//! The per-layer residual stats use the engine probe's exact line format
//! (`probe row0 layer N <half> res: ...`) so the two outputs diff side by
//! side. The reference runs one token at a time; the engine's batched prefill
//! is exact-equivalent, so the stats must match to float noise.

// The harness computes in f64 and stores f32 on purpose; the casts below are
// the reference's narrowing points, not accidents.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::unnecessary_cast,
    reason = "f64 reference math narrows to f32 storage by design"
)]


use crate::refops::qwen4 as rq;
use inkwell_core::{Error, Qwen4Config, Result};
use inkwell_st::{ModelDir, StDType, decode_ngram_row};

const N_EMBD: usize = 2048;
const HC: usize = 4;
const HC_DIM: usize = N_EMBD * HC;
const HC_RANK: usize = 256;
const N_HEAD: usize = 16;
const N_KVH: usize = 2;
const DH: usize = 256;
const N_ROT: usize = 64;
const N_KH: usize = 16;
const N_VH: usize = 32;
const D_STATE: usize = 128;
const CONV_CH: usize = 8192;
const CONV_K: usize = 4;
const N_LAYER: usize = 40;
const N_EXPERT: usize = 256;
const N_USE: usize = 8;
const EPS: f64 = 1e-6;
const FREQ_BASE: f64 = 1e7;
const ATTN_SCALE: f32 = 1.0 / 16.0;
const ROW_WORDS: usize = 33;

fn lname(l: usize, rest: &str) -> String {
    format!("model.language_model.layers.{l}.{rest}")
}

/// The deltanet internals snapshotted per call: qkv, conv out, `dn_out`,
/// gated-norm output.
type DnDebug = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

struct Ref {
    md: ModelDir,
    /// snapshotted deltanet internals of the last call, for the mid-flight
    /// probe diff
    last_debug: std::cell::RefCell<Option<DnDebug>>,
    /// the token position now running (probe gating)
    pos: std::cell::Cell<usize>,
}

struct Half {
    mixed: Vec<f32>,
    inj: [f32; HC],
}

impl Ref {
    fn entry(&self, name: &str) -> inkwell_st::TensorEntry {
        self.md
            .tensor(name)
            .cloned()
            .unwrap_or_else(|| panic!("tensor {name} missing"))
    }

    /// Tensor as `f32` (F32 / BF16 / F16 stored).
    fn tf32(&self, name: &str) -> Vec<f32> {
        let e = self.entry(name);
        let d = self.md.data(&e).expect("data");
        match e.dtype {
            StDType::F32 => d
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            StDType::Bf16 => d
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
                .collect(),
            StDType::F16 => d
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| refops::f16_to_f64(u16::from_le_bytes(*c)) as f32)
                .collect(),
            other => panic!("tf32 {name}: {other:?} unsupported"),
        }
    }

    /// `tf32` with the `(1 + w)` gamma fold restored: the safetensors keep the
    /// raw learned gamma while the model convention (and the GGUF converter)
    /// applies `1 + w` (bit-exact against `output_hc_norm` et al).
    fn tf32_folded(&self, name: &str) -> Vec<f32> {
        let mut v = self.tf32(name);
        for x in &mut v {
            *x += 1.0;
        }
        v
    }

    /// Tensor as raw little-endian `u16` bits (the f16 scales).
    fn tu16(&self, name: &str) -> Vec<u16> {
        let e = self.entry(name);
        let d = self.md.data(&e).expect("data");
        d.as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect()
    }

    /// Tensor as raw little-endian `u64`.
    fn tu64(&self, name: &str) -> Vec<u64> {
        let e = self.entry(name);
        let d = self.md.data(&e).expect("data");
        d.as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect()
    }

    /// One EXL3 mul1 matvec, straight from the checkpoint's tensors.
    fn exl3(&self, base: &str, x: &[f32]) -> Vec<f32> {
        let tre = self.entry(&format!("{base}.trellis"));
        let suh = self.tu16(&format!("{base}.suh"));
        let svh = self.tu16(&format!("{base}.svh"));
        let trel: Vec<u16> = self
            .md
            .data(&tre)
            .expect("trellis")
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        let k = suh.len();
        let n = svh.len();
        let tk = k / 16;
        let tn = n / 16;
        let stored = trel.len() / (tk * tn);
        assert_eq!(stored * 2 % 16, 0, "{base}: tile words");
        let w = stored / 2;
        let (ka, halfk) = if w.is_multiple_of(8) {
            (w / 8, false)
        } else {
            ((w - 4) / 8, true)
        };
        refops::exl3_mul1_reference(&trel, tk, tn, ka, halfk, x, &suh, &svh, true)
    }

    /// F16 matvec, `w` row-major `[n][k]`; `name` must name an `[n][k]` F16 tensor.
    #[expect(
        clippy::many_single_char_names,
        reason = "m/n/k are the matvec's own shape names"
    )]
    fn gemv16(&self, name: &str, x: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
        let w = self.tu16(name);
        debug_assert_eq!(w.len(), n * k, "{name}");
        let mut y = vec![0f32; m * n];
        for r in 0..m {
            for col in 0..n {
                let mut acc = 0f64;
                for c in 0..k {
                    acc += refops::f16_to_f64(w[col * k + c]) * f64::from(x[r * k + c]);
                }
                y[r * n + col] = acc as f32;
            }
        }
        y
    }

    /// Per-plane RMS normalisation with the kernel's exact rounding:
    /// `y = (f32)(x.f64 * inv) * gamma[(r % streams) * n + i]` — the gamma
    /// is `[streams][n]`, one segment per hyper-connection stream.
    #[expect(
        clippy::many_single_char_names,
        reason = "x/n mirror the kernel's rms-norm shape names"
    )]
    fn grouped_norm(
        x: &[f32],
        gamma: &[f32],
        rows: usize,
        streams: usize,
        n: usize,
    ) -> Vec<f32> {
        let mut y = vec![0f32; rows * n];
        for r in 0..rows {
            let row = &x[r * n..(r + 1) * n];
            let sum: f64 = row.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
            let inv = 1.0 / (sum / n as f64 + EPS).sqrt();
            let g = &gamma[(r % streams) * n..(r % streams) * n + n];
            for (i, v) in row.iter().enumerate() {
                let t = (f64::from(*v) * inv) as f32;
                y[r * n + i] = t * g[i];
            }
        }
        y
    }

    /// One hyper-connection mixer half: `which` 0 = attn, 1 = ffn.
    fn hc_mix(&self, res: &[f32], il: usize, which: usize) -> Half {
        let pre = if which == 0 {
            "attn_hyper_connection"
        } else {
            "mlp_hyper_connection"
        };
        let gamma = self.tf32_folded(&lname(il, &format!("{pre}.hc_norm.weight")));
        let xn = Self::grouped_norm(res, &gamma, HC, HC, N_EMBD);
        let down = self.gemv16(
            &lname(il, &format!("{pre}.input_mix_weight_down.weight")),
            &xn,
            1,
            HC_RANK,
            HC_DIM,
        );
        let inject = self.gemv16(
            &lname(il, &format!("{pre}.block_inject_weight.weight")),
            &xn,
            1,
            HC,
            HC_DIM,
        );
        let mut lo = down.clone();
        for l in &mut lo {
            *l = silu(f64::from(*l) * 0.25);
        }
        let gate = self.gemv16(
            &lname(il, &format!("{pre}.input_mix_weight_up.weight")),
            &lo,
            1,
            HC_DIM,
            HC_RANK,
        );
        let mut mixed = vec![0f32; N_EMBD];
        for s in 0..HC {
            for (e, m) in mixed.iter_mut().enumerate() {
                *m += xn[s * N_EMBD + e] * sigmoid(f64::from(gate[s * N_EMBD + e]));
            }
        }
        for m in &mut mixed {
            *m = (f64::from(*m) * 0.25) as f32;
        }
        let mut inj = [0f32; HC];
        for (i, v) in inject.iter().enumerate() {
            inj[i] = (f64::from(*v) * 0.25) as f32;
        }
        if self.pos.get() == 0 {
            report(il, if which == 0 { "attn" } else { "ffn" }, "xn", &xn);
            report(il, if which == 0 { "attn" } else { "ffn" }, "li_rank", &lo);
            let injv: Vec<f32> = inj.to_vec();
            report(il, if which == 0 { "attn" } else { "ffn" }, "li_inj", &injv);
            report(il, if which == 0 { "attn" } else { "ffn" }, "gate", &gate);
        }
        Half { mixed, inj }
    }

    /// The recurrent half for one token: returns the block `[2048]`.
    #[expect(
        clippy::many_single_char_names,
        reason = "q/k/v/z and w are the delta-net's own channel names"
    )]
    fn deltanet_half(
        &self,
        il: usize,
        mixed: &[f32],
        pos: u32,
        conv: &mut [f32],
        state: &mut [f32],
    ) -> Vec<f32> {
        let qkv = self.exl3(&lname(il, "linear_attn.in_proj_qkv"), mixed);
        let z = self.exl3(&lname(il, "linear_attn.in_proj_z"), mixed);
        // the beta/alpha projection: two matrices or one fused
        let ba = match self.md.tensor(&lname(il, "linear_attn.in_proj_a.weight")) {
            Some(_) => {
                let b = self.gemv16(
                    &lname(il, "linear_attn.in_proj_b.weight"),
                    mixed,
                    1,
                    N_VH,
                    N_EMBD,
                );
                let a = self.gemv16(
                    &lname(il, "linear_attn.in_proj_a.weight"),
                    mixed,
                    1,
                    N_VH,
                    N_EMBD,
                );
                [b, a].concat()
            }
            None => self.gemv16(
                &lname(il, "linear_attn.in_proj_qkv_a_b.weight"),
                mixed,
                1,
                2 * N_VH,
                N_EMBD,
            ),
        };
        let dt = self.tf32(&lname(il, "linear_attn.dt_bias"));
        let a_log = self.tf32(&lname(il, "linear_attn.A_log"));
        let a_vec: Vec<f32> = a_log.iter().map(|v| -v.exp()).collect();
        let (beta, gate) = rq::deltanet_gate(&ba, &dt, &a_vec, N_VH, 1, 2 * N_VH);
        if self.pos.get() == 0 {
            report(il, "attn", "beta", &beta);
            report(il, "attn", "gdn_gate", &gate);
            report(il, "attn", "z", &z);
        }
        // depthwise causal conv + silu over the qkv channels
        let w = self.tf32(&lname(il, "linear_attn.conv1d.weight"));
        let (out, next) = rq::conv1d_ring(conv, &qkv, &w, CONV_CH, CONV_K, pos);
        conv.copy_from_slice(&next);
        if self.pos.get() == 0 {
            let l2 = |src: &[f32]| -> Vec<f32> {
                let mut y = vec![0f32; src.len()];
                for h in 0..src.len() / D_STATE {
                    let row = &src[h * D_STATE..(h + 1) * D_STATE];
                    let n: f64 = row.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>()
                        .sqrt();
                    let inv = 1.0 / n.max(1e-6);
                    for (i, x) in row.iter().enumerate() {
                        y[h * D_STATE + i] = (f64::from(*x) * inv) as f32;
                    }
                }
                y
            };
            let dk = N_KH * D_STATE;
            report(il, "attn", "q_l2", &l2(&out[..dk]));
            report(il, "attn", "k_l2", &l2(&out[dk..2 * dk]));
        }
        // gated delta rule, f64, from the reference's exact arithmetic
        let dk = N_KH * D_STATE;
        let (q, rest) = out.split_at(dk);
        let (k, v) = rest.split_at(dk);
        let row = rq::DnStep {
            q,
            k,
            v,
            gate: &gate,
            beta: &beta,
        };
        let dn_out = rq::deltanet_step(
            state,
            &row,
            N_KH,
            N_VH,
            D_STATE,
            D_STATE,
            EPS as f32,
        );
        // gated rmsnorm by sigmoid(z), per head, on the delta-rule output
        let nw = self.tf32(&lname(il, "linear_attn.norm.weight"));
        let normed = rq::gated_rmsnorm(
            &dn_out,
            &z,
            &nw,
            N_VH,
            D_STATE,
            1,
            EPS as f32,
            0,
            inkwell_cuda::qwen4::NormGate::Sigmoid,
            [N_VH * D_STATE, N_VH * D_STATE, N_VH * D_STATE],
        );
        *self
            .last_debug
            .borrow_mut() = Some((qkv, out, dn_out, normed.clone()));
        self.exl3(&lname(il, "linear_attn.out_proj"), &normed)
    }

    /// The full-attention half for one token (dense path only: the probe
    /// prompts stay under the QSA boundary).
    fn attn_half(
        &self,
        il: usize,
        mixed: &[f32],
        pos: usize,
        kv: &mut Vec<u16>,
    ) -> Vec<f32> {
        let pre = lname(il, "self_attn");
        let qfull = self.exl3(&format!("{pre}.q_proj"), mixed);
        let kraw = self.exl3(&format!("{pre}.k_proj"), mixed);
        let v = self.exl3(&format!("{pre}.v_proj"), mixed);
        let qn_w = self.tf32_folded(&format!("{pre}.q_norm.weight"));
        let kn_w = self.tf32_folded(&format!("{pre}.k_norm.weight"));
        // rmsnorm per head, then partial rope on the first n_rot dims
        let mut q = vec![0f32; N_HEAD * DH];
        let mut gsig = vec![0f32; N_HEAD * DH];
        let mut k = vec![0f32; N_KVH * DH];
        for h in 0..N_HEAD {
            let seg = &qfull[h * 2 * DH..h * 2 * DH + DH];
            let sum: f64 = seg.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
            let inv = 1.0 / (sum / DH as f64 + EPS).sqrt();
            for (i, v) in seg.iter().enumerate() {
                q[h * DH + i] = (f64::from(*v) * inv) as f32 * qn_w[i];
                gsig[h * DH + i] = sigmoid(f64::from(qfull[h * 2 * DH + DH + i]));
            }
        }
        for h in 0..N_KVH {
            let seg = &kraw[h * DH..(h + 1) * DH];
            let sum: f64 = seg.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
            let inv = 1.0 / (sum / DH as f64 + EPS).sqrt();
            for (i, v) in seg.iter().enumerate() {
                k[h * DH + i] = (f64::from(*v) * inv) as f32 * kn_w[i];
            }
        }
        rope(&mut q, N_HEAD, pos);
        rope(&mut k, N_KVH, pos);
        if pos == 0 && il <= 3 {
            report(il, "attn", "q", &q);
            report(il, "attn", "gsig", &gsig);
            report(il, "attn", "kk", &k);
            report(il, "attn", "vv", &v);
        }
        // push the fp16 cell (K heads then V heads, RNE)
        for bits in k.iter().map(|&x| refops::f32_to_f16_bits(x)).take(N_KVH * DH) {
            kv.push(bits);
        }
        for h in 0..N_KVH {
            for i in 0..DH {
                kv.push(refops::f32_to_f16_bits(v[h * DH + i]));
            }
        }
        let cells = kv.len() / (2 * N_KVH * DH);
        let group = N_HEAD / N_KVH;
        let mut out = vec![0f32; N_HEAD * DH];
        for h in 0..N_HEAD {
            let kh = h / group;
            let qh = &q[h * DH..(h + 1) * DH];
            let mut scores = vec![0f32; cells];
            for t in 0..cells {
                let cell = &kv[t * 2 * N_KVH * DH..(t + 1) * 2 * N_KVH * DH];
                let kb = &cell[kh * DH..(kh + 1) * DH];
                let mut dot = 0f64;
                for (qi, ki) in qh.iter().zip(kb.iter()) {
                    dot += f64::from(*qi) * refops::f16_to_f64(*ki);
                }
                scores[t] = (dot as f32) * ATTN_SCALE;
            }
            softmax(&mut scores);
            let mut acc = vec![0f64; DH];
            for t in 0..cells {
                let cell = &kv[t * 2 * N_KVH * DH..(t + 1) * 2 * N_KVH * DH];
                let vb = &cell[N_KVH * DH + kh * DH..N_KVH * DH + (kh + 1) * DH];
                for (i, a) in acc.iter_mut().enumerate() {
                    *a += f64::from(scores[t]) * refops::f16_to_f64(vb[i]);
                }
            }
            for (i, a) in acc.iter_mut().enumerate() {
                out[h * DH + i] = (f64::from(gsig[h * DH + i]) * *a) as f32;
            }
        }
        if pos == 0 {
            report(il, "attn", "attn_out", &out);
        }
        self.exl3(&format!("{pre}.o_proj"), &out)
    }

    /// The FFN half: router, shared expert, routed experts.
    fn ffn_half(&self, il: usize, mixed: &[f32]) -> Vec<f32> {
        let logits = {
            let w = self.tu16(&lname(il, "mlp.gate.weight"));
            let mut y = vec![0f32; N_EXPERT];
            for (col, o) in y.iter_mut().enumerate() {
                let mut acc = 0f64;
                for c in 0..N_EMBD {
                    acc += refops::f16_to_f64(w[col * N_EMBD + c]) * f64::from(mixed[c]);
                }
                *o = acc as f32;
            }
            y
        };
        let (ids_i, wts, _probs) =
            rq::moe_route(&logits, N_EXPERT, N_USE, 1, inkwell_cuda::qwen4::RouterGate::Softmax);
        let ids: Vec<u32> = ids_i.iter().map(|&i| i as u32).collect();
        // shared expert: gate/up -> swiglu -> down, gated by sigmoid
        let sh_g = self.exl3(&lname(il, "mlp.shared_expert.gate_proj"), mixed);
        let sh_u = self.exl3(&lname(il, "mlp.shared_expert.up_proj"), mixed);
        let mut gu = sh_g;
        gu.extend_from_slice(&sh_u);
        let act = refops::swiglu_ref(&gu, 1, 512);
        let sh_d = self.exl3(&lname(il, "mlp.shared_expert.down_proj"), &act);
        let sg = self.gemv16(&lname(il, "mlp.shared_expert_gate.weight"), mixed, 1, 1, N_EMBD);
        let sh_scale = sigmoid(f64::from(sg[0]));
        let mut y = vec![0f32; N_EMBD];
        for (e, o) in y.iter_mut().enumerate() {
            *o = (f64::from(sh_d[e]) * f64::from(sh_scale)) as f32;
        }
        // routed experts
        for (&id, &wt) in ids.iter().zip(&wts) {
            let pre = lname(il, &format!("mlp.experts.{id}"));
            let g = self.exl3(&format!("{pre}.gate_proj"), mixed);
            let u = self.exl3(&format!("{pre}.up_proj"), mixed);
            let mut gu = g;
            gu.extend_from_slice(&u);
            let act = refops::swiglu_ref(&gu, 1, 512);
            let d = self.exl3(&format!("{pre}.down_proj"), &act);
            for (o, d) in y.iter_mut().zip(&d) {
                *o += wt * *d;
            }
        }
        y
    }

    /// The Engram layer at layer 1, one token.
    #[expect(
        clippy::too_many_lines,
        reason = "the Engram chain reads as one pass: window, rows, decode, conv"
    )]
    fn ple_apply(&self, res: &mut [f32], tokens: &[u32], hist: &mut [f32]) -> Result<()> {
        let base = "model.language_model.layers.1.ple";
        let ng_base = format!("{base}.ple_embedding.ngram_embedding");
        let eos: u32 = 248_044; // <|endoftext|>; matches GGUF metadata qwen4exp.ple.eos_token_id
        let cur = *tokens.last().expect("non-empty");
        let prev: Vec<u32> = tokens[..tokens.len() - 1]
            .iter()
            .rev()
            .take(2)
            .rev()
            .copied()
            .collect();
        // window: [cur, prev1, prev2], EOS cut
        let first = 2usize.saturating_sub(prev.len());
        let mut ctx = [cur, eos, eos];
        let mut cut = false;
        for (s, slot) in ctx.iter_mut().enumerate().skip(1) {
            let j = 2 - s;
            let t = if cut {
                None
            } else {
                j.checked_sub(first).and_then(|k| prev.get(k).copied())
            };
            cut = cut || t.is_none() || t == Some(eos);
            *slot = if cut { eos } else { t.unwrap_or(eos) };
        }
        // rows: 8 bigram then 8 trigram heads
        let mult = self.tu64(&format!("{ng_base}.layer_multipliers"));
        let vocab = self.tu64(&format!("{ng_base}.head_vocab_sizes"));
        let offs = self.tu64(&format!("{ng_base}.head_offsets"));
        let mut idx = [0u32; 16];
        for n in 2..=3usize {
            let mut mx = u64::from(ctx[0]).wrapping_mul(mult[0]);
            for j in 1..n {
                mx ^= u64::from(ctx[j]).wrapping_mul(mult[j]);
            }
            let b = (n - 2) * 8;
            for g in 0..8 {
                idx[b + g] = (mx % vocab[b + g] + offs[b + g]) as u32;
            }
        }
        let mut emb = vec![0f32; 16 * 128];
        {
            let bias = self.tu16(&format!("{ng_base}.head_bias"));
            // shard table: shards, shard_rows from the directory metadata
            let dir = self.md.ngram.as_ref().expect("ngram table");
            let shard_rows = u64::from(dir.shard_rows);
            for (h, &r) in idx.iter().enumerate() {
                // idx already includes head_offsets
                let global = u64::from(r);
                let shard = (global / shard_rows) as usize;
                let local = global % shard_rows;
                let tre = &self.md.tensors()[dir.shards[shard.min(dir.shards.len() - 1)] as usize];
                let bytes = self.md.data(tre)?;
                let at = local as usize * ROW_WORDS * 2;
                let hb: Vec<f32> = bias[h * 128..(h + 1) * 128]
                    .iter()
                    .map(|b| refops::f16_to_f64(*b) as f32)
                    .collect();
                decode_ngram_row(
                    &bytes[at..at + ROW_WORDS * 2],
                    dir.k,
                    Some(&hb),
                    &mut emb[h * 128..(h + 1) * 128],
                )?;
            }
        }
        let key = self.gemv16(&format!("{base}.key_proj.weight"), &emb, 1, HC_DIM, N_EMBD);
        let value = self.gemv16(&format!("{base}.value_proj.weight"), &emb, 1, N_EMBD, N_EMBD);
        let gk = self.tf32_folded(&format!("{base}.norm_key.weight"));
        let gq = self.tf32_folded(&format!("{base}.norm_query.weight"));
        let key_n = Self::grouped_norm(&key, &gk, HC, HC, N_EMBD);
        let query_n = Self::grouped_norm(res, &gq, HC, HC, N_EMBD);
        let mut gated = vec![0f32; HC_DIM];
        for s in 0..HC {
            let mut dot = 0f64;
            for e in 0..N_EMBD {
                dot += f64::from(key_n[s * N_EMBD + e]) * f64::from(query_n[s * N_EMBD + e]);
            }
            let s_dot = (dot as f32) * (1.0 / (N_EMBD as f32).sqrt());
            let mag = f64::from(s_dot.abs().max(1e-6)).sqrt();
            let g = sigmoid(s_dot.signum() as f64 * mag);
            for e in 0..N_EMBD {
                gated[s * N_EMBD + e] = value[e] * g as f32;
            }
        }
        let gc = self.tf32_folded(&format!("{base}.norm_conv.weight"));
        let normed = Self::grouped_norm(&gated, &gc, HC, HC, N_EMBD);
        if self.pos.get() == 0 {
            report(1, "ple", "gated", &gated);
            report(1, "ple", "normed", &normed);
        }
        let w = self.tf32(&format!("{base}.conv1d.weight"));
        let mut conv_out = vec![0f32; HC_DIM];
        for c in 0..HC_DIM {
            let mut acc = 0f64;
            for k in 0..3 {
                acc += f64::from(w[k + 4 * c]) * f64::from(hist[3 * k * HC_DIM + c]);
            }
            acc += f64::from(w[3 + 4 * c]) * f64::from(normed[c]);
            conv_out[c] = silu(acc);
        }
        hist.copy_within(HC_DIM.., 0);
        hist[8 * HC_DIM..].copy_from_slice(&normed);
        if self.pos.get() == 0 {
            report(1, "ple", "conv_out", &conv_out);
        }
        for (r, o) in res.iter_mut().enumerate() {
            *o += gated[r] + conv_out[r];
        }
        Ok(())
    }

    /// The head: mixer then the K6 `lm_head`.
    fn head(&self, res: &[f32]) -> Vec<f32> {
        let g = "model.language_model.hyper_connection_mixer";
        let gamma = self.tf32_folded(&format!("{g}.hc_norm.weight"));
        let xn = Self::grouped_norm(res, &gamma, HC, HC, N_EMBD);
        let li = self.gemv16(
            &format!("{g}.input_mix_weight_down.weight"),
            &xn,
            1,
            HC_RANK,
            HC_DIM,
        );
        let mut lo = vec![0f32; HC_RANK];
        for (o, l) in lo.iter_mut().zip(&li) {
            *o = silu(f64::from(*l) * 0.25);
        }
        let gate = self.gemv16(
            &format!("{g}.input_mix_weight_up.weight"),
            &lo,
            1,
            HC_DIM,
            HC_RANK,
        );
        let mut hidden = vec![0f32; N_EMBD];
        for s in 0..HC {
            for (e, h) in hidden.iter_mut().enumerate() {
                *h += xn[s * N_EMBD + e] * sigmoid(f64::from(gate[s * N_EMBD + e]));
            }
        }
        for h in &mut hidden {
            *h = (f64::from(*h) * 0.25) as f32;
        }
        self.exl3("lm_head", &hidden)
    }
}

fn sigmoid(x: f64) -> f32 {
    (1.0 / (1.0 + (-x).exp())) as f32
}

fn silu(x: f64) -> f32 {
    (x / (1.0 + (-x).exp())) as f32
}

fn softmax(v: &mut [f32]) {
    let vmax = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0f64;
    for x in v.iter_mut() {
        let e = (f64::from(*x - vmax)).exp();
        *x = e as f32;
        total += e;
    }
    for x in v.iter_mut() {
        *x = (f64::from(*x) / total) as f32;
    }
}

/// Partial NEOX rope: half-split pairs `(i, i + n_rot/2)` over the first `n_rot`
/// dims of each head, `freq = base^(-2i / n_rot)`.
fn rope(x: &mut [f32], heads: usize, pos: usize) {
    let half = N_ROT / 2;
    for h in 0..heads {
        let row = &mut x[h * DH..(h + 1) * DH];
        for j in 0..half {
            let angle = (pos as f64) * FREQ_BASE.powf(-2.0 * j as f64 / N_ROT as f64);
            let (s, c) = angle.sin_cos();
            let (x0, x1) = (f64::from(row[j]), f64::from(row[j + half]));
            row[j] = (x0 * c - x1 * s) as f32;
            row[j + half] = (x0 * s + x1 * c) as f32;
        }
    }
}

fn stats(v: &[f32]) -> (f64, f32, f64) {
    let n = v.len() as f64;
    let mean = v.iter().map(|x| f64::from(*x)).sum::<f64>() / n;
    let absmax = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let rms = (v.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>() / n).sqrt();
    (mean, absmax, rms)
}

fn report(il: usize, half: &str, name: &str, v: &[f32]) {
    let (mean, absmax, rms) = stats(v);
    println!("probe row0 layer {il} {half} {name}: mean {mean:+.6} absmax {absmax:.4} rms {rms:.4}");
}

fn arg(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "the whole forward pass reads as one straight line by design"
)]
#[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
fn run() -> Result<()> {
    let dir = std::env::var_os("INKWELL_MODEL")
        .ok_or_else(|| Error::Format("INKWELL_MODEL must name the checkpoint".to_owned()))?;
    let md = ModelDir::open(std::path::Path::new(&dir))?;
    let r = Ref {
        md,
        last_debug: std::cell::RefCell::new(None),
        pos: std::cell::Cell::new(0),
    };
    let ids: Vec<u32> = arg("--ids")
        .unwrap_or_else(|| "760,6511,314,9338".to_owned())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    // per-layer state
    let mut convs: Vec<Option<Vec<f32>>> = vec![None; N_LAYER];
    let mut states: Vec<Option<Vec<f32>>> = vec![None; N_LAYER];
    let mut kvs: Vec<Option<Vec<u16>>> = vec![None; N_LAYER];
    let mut ple_hist = vec![0f32; 9 * HC_DIM];
    let cfg = Qwen4Config::qwen4_35b_a3b();
    let mut seen: Vec<u32> = Vec::new();
    for (pos, &t) in ids.iter().enumerate() {
        r.pos.set(pos);
        let emb_entry = r.entry("model.language_model.embed_tokens.weight");
        let data = r.md.data(&emb_entry)?;
        let row_at = t as usize * N_EMBD * 2;
        let emb: Vec<f32> = data[row_at..row_at + N_EMBD * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
            .collect();
        let mut res = vec![0f32; HC_DIM];
        for s in 0..HC {
            res[s * N_EMBD..(s + 1) * N_EMBD].copy_from_slice(&emb);
        }
        for il in 0..N_LAYER {
            if il == 1 {
                let mut tokens = seen.clone();
                tokens.push(t);
                r.ple_apply(&mut res, &tokens, &mut ple_hist)?;
                if pos == 0 {
                    report(il, "ple", "res", &res);
                }
            }
            // attention half
            let h = r.hc_mix(&res, il, 0);
            if pos == 0 {
                report(il, "attn", "mixed", &h.mixed);
            }
            let y = if cfg.is_recurrent(il as u32) {
                let conv = convs[il].get_or_insert_with(|| vec![0f32; (CONV_K - 1) * CONV_CH]);
                let st = states[il]
                    .get_or_insert_with(|| vec![0f32; N_VH * D_STATE * D_STATE]);
                r.deltanet_half(il, &h.mixed, u32::try_from(pos).unwrap_or(0), conv, st)
            } else {
                let kv = kvs[il].get_or_insert_with(Vec::new);
                r.attn_half(il, &h.mixed, pos, kv)
            };
            if pos == 0 && cfg.is_recurrent(il as u32) {
                let (qkv, cout, dn, dnn) = r.last_debug.take().expect("debug snapshot");
                report(il, "attn", "qkv", &qkv);
                report(il, "attn", "conv_out", &cout);
                report(il, "attn", "dn_out", &dn);
                report(il, "attn", "dn_norm", &dnn);
            }
            for s in 0..HC {
                let w = 2.0 * sigmoid(f64::from(h.inj[s]));
                for (e, o) in res[s * N_EMBD..(s + 1) * N_EMBD].iter_mut().enumerate() {
                    *o += y[e] * w as f32;
                }
            }
            if pos == 0 {
                report(il, "attn", "y", &y);
                report(il, "attn", "res", &res);
            }
            // ffn half
            let h = r.hc_mix(&res, il, 1);
            let y = r.ffn_half(il, &h.mixed);
            for s in 0..HC {
                let w = 2.0 * sigmoid(f64::from(h.inj[s]));
                for (e, o) in res[s * N_EMBD..(s + 1) * N_EMBD].iter_mut().enumerate() {
                    *o += y[e] * w as f32;
                }
            }
            if pos == 0 {
                report(il, "ffn", "y", &y);
                report(il, "ffn", "res", &res);
            }
        }
        let logits = r.head(&res);
        if pos == 0 {
            report(40, "head", "res", &res);
            report(40, "head", "logits", &logits);
        }
        let (lmean, labsmax, lrms) = stats(&logits);
        let (rmean, rabsmax, rrms) = stats(&res);
        eprintln!(
            "REF pos {pos} tok {t}: head-in res mean {rmean:+.6} absmax {rabsmax:.4} rms {rrms:.4} | logits mean {lmean:+.6} absmax {labsmax:.4} rms {lrms:.4}"
        );
        // the recurrent state at layer 0 and the layer-3 kv length
        let s0 = states[0].as_ref().map_or(0.0, |s| {
            (s.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>() / s.len() as f64).sqrt()
        });
        eprintln!(
            "REF pos {pos}: l0 state rms {s0:.6} l3 kv cells {}",
            kvs[3].as_ref().map_or(0, |k| k.len() / (2 * N_KVH * DH))
        );
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        idx.truncate(8);
        eprintln!("REF top8: {:?}", idx.iter().map(|i| (*i, logits[*i])).collect::<Vec<_>>());
        seen.push(t);
    }
    Ok(())
}

#[allow(dead_code)]
#[path = "../../inkwell-cuda/src/refops.rs"]
mod refops;
