//! f64 refops for the ported Qwen4 kernels: hyper-connections, `DeltaNet`
//! step/multi/rollback, gated `RMSNorm`, QSA top-k, exact GQA decode/prefill
//! attention, PLE finish, and the `MoE` route/combine. Same rounding contract
//! as the parent module: f64 accumulation, one rounding to f32, and fp16 values
//! reached through [`super::f16_to_f64`].

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::must_use_candidate,
    clippy::missing_panics_doc,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use super::f16_to_f64;
use inkwell_cuda::qwen4::{NormGate, RouterGate};

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

// ---- hyper-connections ----

/// `mixed[r][e] = inv_hc * sum_s xn[r][s][e] * sigmoid(gate[r][s][e])`.
pub fn hc_pre(xn: &[f32], gate: &[f32], rows: usize, n: usize, hc: usize, inv_hc: f32) -> Vec<f32> {
    assert!(xn.len() >= rows * hc * n && gate.len() >= rows * hc * n);
    let mut out = vec![0f32; rows * n];
    for r in 0..rows {
        for e in 0..n {
            let mut acc = 0f64;
            for s in 0..hc {
                let i = (r * hc + s) * n + e;
                acc += f64::from(xn[i]) * sigmoid(f64::from(gate[i]));
            }
            out[r * n + e] = (acc * f64::from(inv_hc)) as f32;
        }
    }
    out
}

/// In-place `x[r][i] = silu(x[r][i] * inv_hc)` over the low-rank rows only.
pub fn hc_pre_act(x: &mut [f32], rows: usize, stride: usize, n: usize, inv_hc: f32) {
    for r in 0..rows {
        for i in 0..n {
            let p = &mut x[r * stride + i];
            *p = silu(f64::from(*p) * f64::from(inv_hc)) as f32;
        }
    }
}

/// `res[r][s][i] += block[r][i] * 2*sigmoid(inject[r][s] * inv_hc)`, in place.
pub fn hc_post(
    res: &mut [f32],
    block: &[f32],
    inject: &[f32],
    rows: usize,
    n: usize,
    hc: usize,
    inv_hc: f32,
) {
    for r in 0..rows {
        for i in 0..n {
            let b = f64::from(block[r * n + i]);
            for s in 0..hc {
                let w = 2.0 * sigmoid(f64::from(inject[r * hc + s]) * f64::from(inv_hc));
                let p = &mut res[(r * hc + s) * n + i];
                *p = (f64::from(*p) + b * w) as f32;
            }
        }
    }
}

/// The same add with the per-stream weights already formed.
pub fn hc_post_w(res: &mut [f32], block: &[f32], w: &[f32], rows: usize, n: usize, hc: usize) {
    for r in 0..rows {
        for i in 0..n {
            let b = f64::from(block[r * n + i]);
            for s in 0..hc {
                let p = &mut res[(r * hc + s) * n + i];
                *p = (f64::from(*p) + b * f64::from(w[r * hc + s])) as f32;
            }
        }
    }
}

/// Grouped `RMSNorm`: `y = (((x as f64) * inv) as f32) * w[r % streams]` with
/// `inv = 1 / sqrt(sum(x^2) / n + eps)` from one ordered f64 chain (the device's
/// serial arm; the parallel arm rounds inside the same tolerance).
pub fn grouped_norm(
    x: &[f32],
    w: &[f32],
    rows: usize,
    streams: usize,
    n: usize,
    eps: f32,
) -> Vec<f32> {
    assert!(x.len() >= rows * n);
    let mut y = vec![0f32; rows * n];
    for r in 0..rows {
        let xr = &x[r * n..(r + 1) * n];
        let mut acc = 0f64;
        for v in xr {
            acc += f64::from(*v) * f64::from(*v);
        }
        let inv = 1.0 / (acc / n as f64 + f64::from(eps)).sqrt();
        let wr = &w[(r % streams) * n..(r % streams) * n + n];
        for i in 0..n {
            let t = (f64::from(xr[i]) * inv) as f32;
            y[r * n + i] = t * wr[i];
        }
    }
    y
}

// ---- `DeltaNet` ----

/// Causal depthwise conv1d + silu with the ring state: returns `(out, new_state)`.
/// Tap `j` of position `pos` lives at slot `(pos + j) % (k - 1)`.
pub fn conv1d_ring(
    state: &[f32],
    x: &[f32],
    w: &[f32],
    channels: usize,
    k: usize,
    pos: u32,
) -> (Vec<f32>, Vec<f32>) {
    assert!(k >= 2);
    assert!(state.len() >= (k - 1) * channels && x.len() >= channels);
    let taps = k - 1;
    let mut out = vec![0f32; channels];
    let mut next = state[..taps * channels].to_vec();
    for c in 0..channels {
        let mut acc = 0f64;
        for j in 0..taps {
            let slot = (pos as usize + j) % taps;
            acc += f64::from(w[j + k * c]) * f64::from(state[slot * channels + c]);
        }
        acc += f64::from(w[(k - 1) + k * c]) * f64::from(x[c]);
        out[c] = silu(acc) as f32;
        next[(pos as usize % taps) * channels + c] = x[c];
    }
    (out, next)
}

/// The chunked form: rows `pos0 .. pos0 + rows`, each bit-equal to the
/// single-row launch.
pub fn conv1d_rows(
    state: &[f32],
    x: &[f32],
    w: &[f32],
    channels: usize,
    k: usize,
    pos0: u32,
    rows: usize,
    x_pitch: usize,
    o_pitch: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut cur = state.to_vec();
    let mut out = vec![0f32; rows * o_pitch];
    for t in 0..rows {
        let xr = &x[t * x_pitch..t * x_pitch + channels];
        let (o, next) = conv1d_ring(&cur, xr, w, channels, k, pos0 + t as u32);
        out[t * o_pitch..t * o_pitch + channels].copy_from_slice(&o);
        cur = next;
    }
    (out, cur)
}

/// `beta = sigmoid(ba[v])`, `gate = softplus(ba[n + v] + dt_bias[v]) * a[v]`.
/// Softplus keeps the linear branch past 20, as the kernel does.
pub fn deltanet_gate(
    ba: &[f32],
    dt_bias: &[f32],
    a: &[f32],
    n: usize,
    rows: usize,
    ba_pitch: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut beta = vec![0f32; rows * n];
    let mut gate = vec![0f32; rows * n];
    for r in 0..rows {
        for v in 0..n {
            let bar = &ba[r * ba_pitch..r * ba_pitch + 2 * n];
            beta[r * n + v] = sigmoid(f64::from(bar[v])) as f32;
            let x = f64::from(bar[n + v]) + f64::from(dt_bias[v]);
            let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
            gate[r * n + v] = (sp * f64::from(a[v])) as f32;
        }
    }
    (beta, gate)
}

/// `out = rmsnorm_dh(x) * w * f(z)` per head-block over `rows` rows, `f` being
/// silu when `use_silu` else sigmoid. `z_off` is the head-block offset into `z`.
pub fn gated_rmsnorm(
    x: &[f32],
    z: &[f32],
    w: &[f32],
    n_heads: usize,
    dh: usize,
    rows: usize,
    eps: f32,
    z_off: usize,
    gate_kind: NormGate,
    pitches: [usize; 3],
) -> Vec<f32> {
    let [x_pitch, z_pitch, o_pitch] = pitches;
    let mut out = vec![0f32; rows * o_pitch];
    for r in 0..rows {
        for h in 0..n_heads {
            let xh = &x[r * x_pitch + h * dh..r * x_pitch + (h + 1) * dh];
            let zh = &z[r * z_pitch + z_off + h * dh..r * z_pitch + z_off + (h + 1) * dh];
            let mut acc = 0f64;
            for v in xh {
                acc += f64::from(*v) * f64::from(*v);
            }
            let inv = 1.0 / (acc / dh as f64 + f64::from(eps)).sqrt();
            for i in 0..dh {
                let g = if gate_kind == NormGate::Silu {
                    silu(f64::from(zh[i]))
                } else {
                    sigmoid(f64::from(zh[i]))
                };
                let t = f64::from(xh[i]) * inv;
                out[r * o_pitch + h * dh + i] = (t * f64::from(w[i]) * g) as f32;
            }
        }
    }
    out
}

/// One row of a `DeltaNet` step.
#[derive(Debug, Clone, Copy)]
pub struct DnStep<'a> {
    /// `[n_kh][dk]` q.
    pub q: &'a [f32],
    /// `[n_kh][dk]` k.
    pub k: &'a [f32],
    /// `[n_vh][dv]` v.
    pub v: &'a [f32],
    /// `[n_vh]` decay pre-activation.
    pub gate: &'a [f32],
    /// `[n_vh]` already-sigmoided beta.
    pub beta: &'a [f32],
}

/// One committed delta-rule step, in place on `state`: `(out, state)` after
/// `S = S*exp(g) + k (x) ((v - S^T k) * beta)`, `out = (S_new^T q) / sqrt(dk)`.
///
/// Every row of the state keeps the kernel's rounding: the decayed row is
/// rounded to f32 (that is the value the dot products see), the rank-1 update is
/// rounded to f32, and the readout accumulates the updated state in f64.
pub fn deltanet_step(
    state: &mut [f32],
    row: &DnStep<'_>,
    n_kh: usize,
    n_vh: usize,
    dk: usize,
    dv: usize,
    l2_eps: f32,
) -> Vec<f32> {
    assert_eq!(dk, dv);
    let mut out = vec![0f32; n_vh * dv];
    let scale = 1.0 / (dk as f64).sqrt();
    for vh in 0..n_vh {
        // v slots are grouped rep-per-key-head (HF repeat-interleave order)
        let kh = vh / (n_vh / n_kh);
        let norm = |src: &[f32]| -> Vec<f64> {
            let mut acc = 0f64;
            for i in 0..dk {
                let x = f64::from(src[kh * dk + i]);
                acc += x * x;
            }
            let inv = 1.0 / acc.sqrt().max(f64::from(l2_eps));
            (0..dk).map(|i| f64::from(src[kh * dk + i]) * inv).collect()
        };
        let qn = norm(row.q);
        let kn = norm(row.k);
        let decay = f64::from(row.gate[vh]).exp();
        let b = f64::from(row.beta[vh]);
        for j in 0..dv {
            let base = (vh * dv + j) * dk;
            let mut decayed = vec![0f32; dk];
            let mut kdot = 0f64;
            for i in 0..dk {
                decayed[i] = (f64::from(state[base + i]) * decay) as f32;
                kdot += f64::from(decayed[i]) * kn[i];
            }
            let delta = (f64::from(row.v[vh * dv + j]) - kdot) * b;
            let mut qdot = 0f64;
            for i in 0..dk {
                let u = (f64::from(decayed[i]) + kn[i] * delta) as f32;
                state[base + i] = u;
                qdot += f64::from(u) * qn[i];
            }
            out[vh * dv + j] = (qdot * scale) as f32;
        }
    }
    out
}

/// `M` serial committed steps: the reference for the batched verify kernel, whose
/// rows are dependent and must equal `M` sequential steps.
pub fn deltanet_steps(
    state: &mut [f32],
    rows: &[DnStep<'_>],
    n_kh: usize,
    n_vh: usize,
    dk: usize,
    dv: usize,
    l2_eps: f32,
) -> Vec<Vec<f32>> {
    rows.iter()
        .map(|row| deltanet_step(state, row, n_kh, n_vh, dk, dv, l2_eps))
        .collect()
}

/// Apply one withheld rank-1 update to the state:
/// `state[vh][j][i] = state * decay + ks[i] * delta[j]`, with `pending` laid out
/// as `decay[n_vh] | delta[n_vh][dv] | ks[n_kh][dk]`.
pub fn deltanet_fold(
    state: &mut [f32],
    pending: &[f32],
    n_kh: usize,
    n_vh: usize,
    dk: usize,
    dv: usize,
) {
    for vh in 0..n_vh {
        // v slots are grouped rep-per-key-head (HF repeat-interleave order)
        let kh = vh / (n_vh / n_kh);
        let decay = pending[vh];
        let dp = &pending[n_vh + vh * dv..n_vh + (vh + 1) * dv];
        let ks = &pending[n_vh + n_vh * dv + kh * dk..n_vh + n_vh * dv + (kh + 1) * dk];
        for j in 0..dv {
            let dj = f64::from(dp[j]);
            let base = (vh * dv + j) * dk;
            for i in 0..dk {
                state[base + i] =
                    (f64::from(state[base + i]) * f64::from(decay) + f64::from(ks[i]) * dj) as f32;
            }
        }
    }
}

// ---- full attention ----

/// The q/k plane pitches of [`qk_prep`].
#[derive(Debug, Clone, Copy)]
pub struct QkPlanes {
    /// Row pitch of the `[n_qh][2 * dh]` q projection.
    pub q_full: usize,
    /// Row pitch of the `[n_kvh][dh]` k projection.
    pub k_raw: usize,
    /// Row pitch of the rotated q.
    pub q: usize,
    /// Row pitch of the rotated k.
    pub k: usize,
    /// Row pitch of the gate-sigmoid plane.
    pub gate_sig: usize,
}

/// Fused q/k preparation: per-head `RMSNorm` (f64 sum, one f32 rounding), the
/// output gate sigmoid, and partial `RoPE` over `n_rot` dims. Returns
/// `(q, k, gate_sig)`.
pub fn qk_prep(
    qfull: &[f32],
    qn: &[f32],
    kraw: &[f32],
    kn: &[f32],
    freq: &[f64],
    pos0: usize,
    rows: usize,
    n_qh: usize,
    n_kvh: usize,
    dh: usize,
    n_rot: usize,
    eps: f32,
    planes: QkPlanes,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut q = vec![0f32; rows * planes.q];
    let mut k = vec![0f32; rows * planes.k];
    let mut g = vec![0f32; rows * planes.gate_sig];
    for r in 0..rows {
        let pos = pos0 + r;
        for head in 0..(n_qh + n_kvh) {
            let is_q = head < n_qh;
            let h = if is_q { head } else { head - n_qh };
            let dst = if is_q {
                &mut q[r * planes.q + h * dh..r * planes.q + (h + 1) * dh]
            } else {
                &mut k[r * planes.k + h * dh..r * planes.k + (h + 1) * dh]
            };
            let mut acc = 0f64;
            for i in 0..dh {
                let v = if is_q {
                    qfull[r * planes.q_full + h * 2 * dh + i]
                } else {
                    kraw[r * planes.k_raw + h * dh + i]
                };
                acc += f64::from(v) * f64::from(v);
            }
            let inv = 1.0 / (acc / dh as f64 + f64::from(eps)).sqrt();
            let w = if is_q { qn } else { kn };
            for i in 0..dh {
                let v = if is_q {
                    qfull[r * planes.q_full + h * 2 * dh + i]
                } else {
                    kraw[r * planes.k_raw + h * dh + i]
                };
                dst[i] = ((f64::from(v) * inv) as f32) * w[i];
            }
            if is_q {
                for i in 0..dh {
                    let gv = qfull[r * planes.q_full + h * 2 * dh + dh + i];
                    g[r * planes.gate_sig + h * dh + i] = sigmoid(f64::from(gv)) as f32;
                }
            }
            for j in 0..n_rot / 2 {
                let angle = pos as f64 * freq[j];
                let (s, c) = (angle.sin(), angle.cos());
                let x0 = f64::from(dst[2 * j]);
                let x1 = f64::from(dst[2 * j + 1]);
                dst[2 * j] = (x0 * c - x1 * s) as f32;
                dst[2 * j + 1] = (x0 * s + x1 * c) as f32;
            }
        }
    }
    (q, k, g)
}

/// Which block format a KV cache under test uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDtype {
    /// fp16 cells (the exact default).
    F16,
    /// 34-byte `Q8_0` cells (opt-in).
    Q8,
}

/// A paged KV cache decoded cell by cell, exactly as the kernels decode it.
#[derive(Debug, Clone, Copy)]
pub struct KvCache<'a> {
    /// Raw cache bytes.
    pub bytes: &'a [u8],
    /// Cell format.
    pub dtype: KvDtype,
    /// Tokens per page.
    pub page_tokens: usize,
    /// KV heads.
    pub n_kvh: usize,
    /// Head dim.
    pub dh: usize,
}

impl KvCache<'_> {
    fn vec_bytes(&self) -> usize {
        match self.dtype {
            KvDtype::F16 => self.n_kvh * self.dh * 2,
            KvDtype::Q8 => self.n_kvh * (self.dh / 32) * 34,
        }
    }

    /// Byte offset of the cell holding position `pos`, as `(k_base, v_base)`.
    fn cell(&self, block_table: &[i32], pos: usize) -> (usize, usize) {
        let vec = self.vec_bytes();
        let page = block_table[pos / self.page_tokens] as usize;
        let slot = pos % self.page_tokens;
        let base = page * 2 * self.page_tokens * vec + slot * vec;
        (base, base + self.page_tokens * vec)
    }

    /// Element `i` of kv head `kvh` at byte base `base`.
    fn elem(&self, base: usize, kvh: usize, i: usize) -> f64 {
        match self.dtype {
            KvDtype::F16 => {
                let off = base + (kvh * self.dh + i) * 2;
                let bits = u16::from_le_bytes([self.bytes[off], self.bytes[off + 1]]);
                f16_to_f64(bits)
            }
            KvDtype::Q8 => {
                let blk = base + kvh * (self.dh / 32) * 34 + (i / 32) * 34;
                let d = f16_to_f64(u16::from_le_bytes([self.bytes[blk], self.bytes[blk + 1]]));
                d * f64::from(self.bytes[blk + 2 + i % 32].cast_signed())
            }
        }
    }
}

/// Exact GQA decode attention over a paged fp16 or `Q8_0` cache:
/// `gate * softmax(q k^T * scale) v` per q head, f64 accumulation, one rounding.
pub fn attn_decode(
    kv: KvCache<'_>,
    block_table: &[i32],
    ids: &[i32],
    n_kv: usize,
    q: &[f32],
    gate: &[f32],
    n_qh: usize,
    n_kvh: usize,
    scale: f32,
) -> Vec<f32> {
    let dh = kv.dh;
    let ratio = n_qh / n_kvh;
    let mut out = vec![0f32; n_qh * dh];
    for qh in 0..n_qh {
        let kvh = qh / ratio;
        let mut scores = Vec::new();
        let mut cells = Vec::new();
        for &pos in ids {
            if pos < 0 || pos as usize >= n_kv {
                continue;
            }
            let (kb, vb) = kv.cell(block_table, pos as usize);
            let mut logit = 0f64;
            for i in 0..dh {
                logit += f64::from(q[qh * dh + i]) * kv.elem(kb, kvh, i);
            }
            let logit = (logit * f64::from(scale)) as f32;
            if !logit.is_finite() {
                continue;
            }
            scores.push(f64::from(logit));
            cells.push(vb);
        }
        if scores.is_empty() {
            continue;
        }
        let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut l = 0f64;
        for s in &scores {
            l += (s - m).exp();
        }
        let mut acc = vec![0f64; dh];
        for (t, &vb) in cells.iter().enumerate() {
            let w = (scores[t] - m).exp() / l;
            for i in 0..dh {
                acc[i] += w * kv.elem(vb, kvh, i);
            }
        }
        for d in 0..dh {
            // the gate arrives already sigmoided (the combine kernel's
            // contract since the double-gate fix)
            out[qh * dh + d] = (acc[d] * f64::from(gate[qh * dh + d])) as f32;
        }
    }
    out
}

/// The per-row cell list of a selected (`QSA`) prefill chunk.
#[derive(Debug, Clone, Copy)]
pub struct RowCells<'a> {
    /// `rows x stride` cell positions, row-major.
    pub ids: &'a [i32],
    /// List length of each row.
    pub counts: &'a [i32],
    /// Row stride of `ids`.
    pub stride: usize,
}

/// Exact f32-softmax prefill attention over flat f32 KV planes: ascending cell
/// order per output element, f64 accumulation. `cells` is the per-row selected
/// cell list (`None` = dense causal up to `pos0 + row`).
pub fn attn_online_rows(
    q: &[f32],
    kc: &[f32],
    vc: &[f32],
    gate: &[f32],
    cells: Option<RowCells<'_>>,
    rows: usize,
    pos0: usize,
    n_kv: usize,
    n_qh: usize,
    n_kh: usize,
    dh: usize,
    scale: f32,
    pitches: [usize; 4],
) -> Vec<f32> {
    let [q_pitch, kv_pitch, g_pitch, o_pitch] = pitches;
    let ratio = n_qh / n_kh;
    let mut out = vec![0f32; rows * o_pitch];
    for r in 0..rows {
        let n_cells = match cells {
            None => pos0 + r + 1,
            Some(c) => c.counts[r].max(0) as usize,
        };
        for kh in 0..n_kh {
            for w in 0..ratio {
                let h = kh * ratio + w;
                let qh = &q[r * q_pitch + h * dh..r * q_pitch + (h + 1) * dh];
                let mut sel: Vec<usize> = Vec::new();
                for j in 0..n_cells {
                    let t = match cells {
                        None => j,
                        Some(c) => {
                            let cell = c.ids[r * c.stride + j];
                            if cell < 0 || cell as usize >= n_kv {
                                continue;
                            }
                            cell as usize
                        }
                    };
                    sel.push(t);
                }
                let mut scores = Vec::with_capacity(sel.len());
                for &t in &sel {
                    let kb = &kc[t * kv_pitch + kh * dh..t * kv_pitch + (kh + 1) * dh];
                    let mut logit = 0f64;
                    for i in 0..dh {
                        logit += f64::from(qh[i]) * f64::from(kb[i]);
                    }
                    scores.push(logit * f64::from(scale));
                }
                let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut l = 0f64;
                let mut acc = vec![0f64; dh];
                let probs: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
                for p in &probs {
                    l += p;
                }
                for (t_idx, &t) in sel.iter().enumerate() {
                    let wgt = probs[t_idx] / l;
                    let vb = &vc[t * kv_pitch + kh * dh..t * kv_pitch + (kh + 1) * dh];
                    for i in 0..dh {
                        acc[i] += wgt * f64::from(vb[i]);
                    }
                }
                for i in 0..dh {
                    let g = gate[r * g_pitch + h * dh + i];
                    out[r * o_pitch + h * dh + i] = (acc[i] * f64::from(g)) as f32;
                }
            }
        }
    }
    out
}

// ---- lightning indexer ----

/// Indexer scores straight off the `Q8_0` index store:
/// `scale * sum_h relu(q[h] . k_pool[p][h])` with 4 heads of 128 dims, eight lane
/// accumulators per head in the kernel's order, rectified heads summed ascending.
pub fn qsa_score_q8(
    idx: &[u8],
    q: &[f32],
    n_pool: usize,
    nh: usize,
    dh: usize,
    scale: f32,
) -> Vec<f32> {
    let nb = dh / 32;
    let row = nb * 34;
    let mut score = vec![0f32; n_pool];
    for p in 0..n_pool {
        let prow = &idx[p * row..(p + 1) * row];
        let mut heads = [0f64; 4];
        for h in 0..nh {
            let qh = &q[h * dh..(h + 1) * dh];
            let mut lanes = [0f64; 8];
            for b in 0..nb {
                let blk = &prow[b * 34..(b + 1) * 34];
                let d = f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
                for g in 0..4 {
                    let off = b * 32 + g * 8;
                    for l in 0..8 {
                        let kv = f64::from(blk[2 + g * 8 + l].cast_signed()) * d;
                        lanes[l] += f64::from(qh[off + l]) * kv;
                    }
                }
            }
            let mut s = 0f64;
            for l in 0..8 {
                s += lanes[l];
            }
            heads[h] = s;
        }
        let mut total = 0f64;
        for h in 0..nh {
            total += heads[h].max(0.0);
        }
        score[p] = (total * f64::from(scale)) as f32;
    }
    score
}

/// The kernel's order-preserving float map: larger key = larger score, non-finite
/// last (`0` ranks below every real score).
fn order_key(f: f32) -> u32 {
    if !f.is_finite() {
        return 0;
    }
    let u = f.to_bits();
    if u & 0x8000_0000 != 0 {
        !u
    } else {
        u | 0x8000_0000
    }
}

/// Reference top-k: the kernel's own key order (larger score first, ties to the
/// lower index, non-finite last), so a selection comparison is exact.
pub fn qsa_topk(scores: &[f32], n_top: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| {
        order_key(scores[b])
            .cmp(&order_key(scores[a]))
            .then(a.cmp(&b))
    });
    idx.truncate(n_top);
    idx
}

// ---- Engram / PLE ----

/// The `(gated, qnorm, dot)` of the PLE gate pass for one `(row, stream)`:
/// normalized key and query streams, an f64 dot, and the host sigmoid.
pub fn ple_norm_gate(
    res: &[f32],
    key: &[f32],
    val: &[f32],
    gk: &[f32],
    gq: &[f32],
    eps: f32,
    scale: f32,
    rows: usize,
    n: usize,
    hc: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut gated = vec![0f32; rows * hc * n];
    let mut qnorm = vec![0f32; rows * hc * n];
    for r in 0..rows {
        for s in 0..hc {
            let base = (r * hc + s) * n;
            let krow = &key[base..base + n];
            let qrow = &res[base..base + n];
            let norm = |x: &[f32], g: &[f32]| -> Vec<f32> {
                let mut acc = 0f64;
                for v in x {
                    acc += f64::from(*v) * f64::from(*v);
                }
                let inv = 1.0 / (acc / n as f64 + f64::from(eps)).sqrt();
                (0..n)
                    .map(|i| ((f64::from(x[i]) * inv) as f32) * g[i])
                    .collect()
            };
            let ksm: Vec<f32> = norm(krow, &gk[s * n..(s + 1) * n]);
            let qsm: Vec<f32> = norm(qrow, &gq[s * n..(s + 1) * n]);
            let mut dot = 0f64;
            for i in 0..n {
                dot += f64::from(ksm[i]) * f64::from(qsm[i]);
            }
            let s_dot = (dot as f32) * scale;
            let mag = s_dot.abs().max(1e-6).sqrt();
            let g = sigmoid(f64::from(mag.copysign(s_dot))) as f32;
            for i in 0..n {
                qnorm[base + i] = qsm[i];
                gated[base + i] = val[r * n + i] * g;
            }
        }
    }
    (gated, qnorm)
}

/// `normed = grouped_rmsnorm(gated, gc)` over `[rows][hc][n]`.
pub fn ple_normed(
    gated: &[f32],
    gc: &[f32],
    eps: f32,
    rows: usize,
    n: usize,
    hc: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; rows * hc * n];
    for r in 0..rows {
        for s in 0..hc {
            let base = (r * hc + s) * n;
            let grow = &gated[base..base + n];
            let mut acc = 0f64;
            for v in grow {
                acc += f64::from(*v) * f64::from(*v);
            }
            let inv = 1.0 / (acc / n as f64 + f64::from(eps)).sqrt();
            let g = &gc[s * n..(s + 1) * n];
            for i in 0..n {
                out[base + i] = ((f64::from(grow[i]) * inv) as f32) * g[i];
            }
        }
    }
    out
}

/// The depthwise causal conv (4 taps, dilation 3) + silu over `rows` tokens,
/// returning `(conv_out, hist_out)`. `hist` is `[9][channels]`, oldest first, and
/// `convw` is `[channels][4]`.
pub fn ple_conv(
    normed: &[f32],
    convw: &[f32],
    hist: &[f32],
    rows: usize,
    channels: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut conv_out = vec![0f32; rows * channels];
    let mut hist_now = hist.to_vec();
    for t in 0..rows {
        for ch in 0..channels {
            let nv = f64::from(normed[t * channels + ch]);
            let acc = f64::from(convw[4 * ch]) * f64::from(hist_now[ch])
                + f64::from(convw[4 * ch + 1]) * f64::from(hist_now[3 * channels + ch])
                + f64::from(convw[4 * ch + 2]) * f64::from(hist_now[6 * channels + ch])
                + f64::from(convw[4 * ch + 3]) * nv;
            let a = acc as f32;
            let s = sigmoid(f64::from(a)) as f32;
            conv_out[t * channels + ch] = a * s;
            for k in 0..8 {
                hist_now[k * channels + ch] = hist_now[(k + 1) * channels + ch];
            }
            hist_now[8 * channels + ch] = normed[t * channels + ch];
        }
    }
    (conv_out, hist_now)
}

/// `res += gated + conv_out` over `total` values, in place: two f32 additions in
/// the host's association, `(gated + conv) + res`.
pub fn ple_res_add(res: &mut [f32], gated: &[f32], conv_out: &[f32], total: usize) {
    for i in 0..total {
        res[i] += gated[i] + conv_out[i];
    }
}

// ---- `MoE` ----

/// Router: `gate = softmax(logits)` (or `sigmoid`), the top `n_use` experts with
/// ties to the lower id, weights renormalised to 1. Non-finite logits get zero
/// weight and are never selected. Returns `(ids, weights, probs)`.
pub fn moe_route(
    logits: &[f32],
    n_experts: usize,
    n_use: usize,
    rows: usize,
    gate_kind: RouterGate,
) -> (Vec<i32>, Vec<f32>, Vec<f32>) {
    let mut ids = vec![0i32; rows * n_use];
    let mut weights = vec![0f32; rows * n_use];
    let mut probs = vec![0f32; rows * n_experts];
    for r in 0..rows {
        let l = &logits[r * n_experts..(r + 1) * n_experts];
        let vmax = l
            .iter()
            .filter(|v| v.is_finite())
            .fold(f64::NEG_INFINITY, |a, v| a.max(f64::from(*v)));
        let mut e = vec![0f64; n_experts];
        let mut total = 0f64;
        for i in 0..n_experts {
            let v = f64::from(l[i]);
            if !v.is_finite() {
                continue;
            }
            e[i] = if gate_kind == RouterGate::Sigmoid {
                sigmoid(v)
            } else {
                (v - vmax).exp()
            };
            total += e[i];
        }
        let inv = if total > 0.0 { 1.0 / total } else { 0.0 };
        for i in 0..n_experts {
            probs[r * n_experts + i] = (e[i] * inv) as f32;
        }
        // Selection on the f32 gates, as the kernel compares them.
        let gates: Vec<f32> = e.iter().map(|v| *v as f32).collect();
        let mut order: Vec<usize> = (0..n_experts).filter(|&i| gates[i] > 0.0).collect();
        order.sort_by(|&a, &b| gates[b].total_cmp(&gates[a]).then(a.cmp(&b)));
        order.truncate(n_use);
        let mut acc = 0f64;
        for (s, &i) in order.iter().enumerate() {
            ids[r * n_use + s] = i32::try_from(i).unwrap_or(i32::MAX);
            acc += f64::from(gates[i]);
        }
        let norm = if acc > 0.0 { 1.0 / acc } else { 0.0 };
        for (s, &i) in order.iter().enumerate() {
            weights[r * n_use + s] = (f64::from(gates[i]) * norm) as f32;
            if acc <= 0.0 {
                ids[r * n_use + s] = i32::try_from(s).unwrap_or(i32::MAX);
            }
        }
    }
    (ids, weights, probs)
}

/// `dst[s][c] = src[ids[s]][c]`: the slot-order gather of per-expert rows.
pub fn moe_gather(dst: &mut [f32], src: &[f32], ids: &[i32], n_rows: usize, ncols: usize) {
    for s in 0..n_rows {
        let e = ids[s] as usize;
        dst[s * ncols..(s + 1) * ncols].copy_from_slice(&src[e * ncols..(e + 1) * ncols]);
    }
}

/// `out[c] = sum_s w[s] * dn[s][c] + shared[c]`.
pub fn moe_combine(
    dn: &[f32],
    w: &[f32],
    shared: Option<&[f32]>,
    ncols: usize,
    n_slots: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; ncols];
    for c in 0..ncols {
        let mut acc = 0f64;
        for s in 0..n_slots {
            acc += f64::from(w[s]) * f64::from(dn[s * ncols + c]);
        }
        if let Some(sh) = shared {
            acc += f64::from(sh[c]);
        }
        out[c] = acc as f32;
    }
    out
}
