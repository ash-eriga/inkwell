use super::{sigmoid, f16_to_f64};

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
