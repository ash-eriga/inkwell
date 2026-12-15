use super::{sigmoid, f16_to_f64, RouterGate};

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
