use super::{f16_to_f64, f64_to_f16};

/// f64 reference for the swiglu expert epilogue over `[nslots, ncols]` rows.
#[must_use]
pub fn swiglu_ref(gu: &[f32], nslots: usize, ncols: usize) -> Vec<f32> {
    assert_eq!(gu.len(), nslots * 2 * ncols);
    (0..nslots * ncols)
        .map(|idx| {
            let (slot, col) = (idx / ncols, idx % ncols);
            let g = f64::from(gu[slot * 2 * ncols + col]);
            let u = f64::from(gu[slot * 2 * ncols + ncols + col]);
            ((g / (1.0 + (-g).exp())) * u) as f32
        })
        .collect()
}

/// f64 reference for the situ expert epilogue (per-slot scale, tanh gates).
#[must_use]
pub fn situ_ref(
    gu: &[f32],
    sgu: Option<&[f32]>,
    situ_beta: f32,
    situ_lin_beta: f32,
    nslots: usize,
    ncols: usize,
) -> Vec<f32> {
    assert_eq!(gu.len(), nslots * 2 * ncols);
    let (beta, lin) = (f64::from(situ_beta), f64::from(situ_lin_beta));
    (0..nslots * ncols)
        .map(|idx| {
            let (slot, col) = (idx / ncols, idx % ncols);
            let sc = sgu.map_or(1.0, |w| f64::from(w[slot]));
            let g = f64::from(gu[slot * 2 * ncols + col]) * sc;
            let u = f64::from(gu[slot * 2 * ncols + ncols + col]) * sc;
            let gate = (beta * (g / beta).tanh()) / (1.0 + (-g).exp());
            let up = lin * (u / lin).tanh();
            (gate * up) as f32
        })
        .collect()
}

/// f64 reference for the weighted expert sum:
/// `out[c] = sum_s w[s] * sd[s] * dn[s*ncols + c]`.
#[must_use]
pub fn expert_wsum_ref(
    dn: &[f32],
    w: &[f32],
    sd: Option<&[f32]>,
    nslots: usize,
    ncols: usize,
) -> Vec<f32> {
    assert_eq!(dn.len(), nslots * ncols);
    assert_eq!(w.len(), nslots);
    (0..ncols)
        .map(|c| {
            let mut acc = 0f64;
            for s in 0..nslots {
                let scale = sd.map_or(1.0, |d| f64::from(d[s]));
                acc += f64::from(w[s]) * scale * f64::from(dn[s * ncols + c]);
            }
            acc as f32
        })
        .collect()
}

// ---------------------------------------------------------------- argmax & friends

/// The argmax contract the kernel implements, on exact f32 inputs: strictly
/// greatest value wins, ties go to the lowest index, NaN never wins, and a
/// row with no comparable element yields `u32::MAX` and `-inf`.
#[must_use]
pub fn argmax_ref(x: &[f32], rows: usize) -> (Vec<u32>, Vec<f32>) {
    assert_eq!(x.len() % rows, 0);
    let n = x.len() / rows;
    let mut ids = Vec::with_capacity(rows);
    let mut vals = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &x[r * n..(r + 1) * n];
        let mut best: Option<(usize, f32)> = None;
        for (i, &v) in row.iter().enumerate() {
            // NaN never wins; `v` is finite here so `<=` matches the kernel's
            // "strictly greatest wins, ties to the lowest index" contract.
            if v.is_nan() || best.is_some_and(|(_, bv)| v <= bv) {
                continue;
            }
            best = Some((i, v));
        }
        if let Some((i, v)) = best {
            ids.push(u32::try_from(i).expect("index in range"));
            vals.push(v);
        } else {
            ids.push(u32::MAX);
            vals.push(f32::NEG_INFINITY);
        }
    }
    (ids, vals)
}

/// fp16 bit pattern of an exact f32 (round-to-nearest-even), via [`f64_to_f16`].
#[must_use]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    f64_to_f16(f64::from(v))
}

/// Reference for `embed_gather` with f32 output: rows `tokens[r]` of a
/// 16-bit table widened to f32 (bf16 and fp16 widenings are exact).
#[allow(
    clippy::fn_params_excessive_bools,
    reason = "bf16_table mirrors the kernel's table-format flag"
)]
#[must_use]
pub fn embed_gather_ref_f32(
    table: &[u16],
    tokens: &[usize],
    n_embd: usize,
    bf16_table: bool,
) -> Vec<f32> {
    let widen = |b: u16| -> f32 {
        if bf16_table {
            f32::from_bits(u32::from(b) << 16)
        } else {
            f16_to_f64(b) as f32
        }
    };
    let mut out = vec![0f32; tokens.len() * n_embd];
    for (r, &t) in tokens.iter().enumerate() {
        for (e, o) in out[r * n_embd..(r + 1) * n_embd].iter_mut().enumerate() {
            *o = widen(table[t * n_embd + e]);
        }
    }
    out
}

/// Reference for `embed_gather` with fp16 output: widen, then round back to
/// fp16 bits (RNE), compared bit-exactly against the kernel.
#[allow(
    clippy::fn_params_excessive_bools,
    reason = "bf16_table mirrors the kernel's table-format flag"
)]
#[must_use]
pub fn embed_gather_ref_f16(
    table: &[u16],
    tokens: &[usize],
    n_embd: usize,
    bf16_table: bool,
) -> Vec<u16> {
    let widen = |b: u16| -> f32 {
        if bf16_table {
            f32::from_bits(u32::from(b) << 16)
        } else {
            f16_to_f64(b) as f32
        }
    };
    let mut out = vec![0u16; tokens.len() * n_embd];
    for (r, &t) in tokens.iter().enumerate() {
        for (e, o) in out[r * n_embd..(r + 1) * n_embd].iter_mut().enumerate() {
            *o = f32_to_f16_bits(widen(table[t * n_embd + e]));
        }
    }
    out
}

/// f64 reference for the batched fp16-weight GEMV:
/// `y[m][n] = sum_k f16(w[n][k]) * x[m][k]`, accumulated in f64.
#[allow(
    clippy::similar_names,
    clippy::many_single_char_names,
    reason = "m/n/k/w/x mirror the kernel's parameter names"
)]
#[must_use]
pub fn gemv_f16_ref(w: &[u16], x: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    assert_eq!(w.len(), n * k);
    assert_eq!(x.len(), m * k);
    let mut y = vec![0f32; m * n];
    for r in 0..m {
        for col in 0..n {
            let mut acc = 0f64;
            for c in 0..k {
                acc += f16_to_f64(w[col * k + c]) * f64::from(x[r * k + c]);
            }
            y[r * n + col] = acc as f32;
        }
    }
    y
}

/// Reference for `kv_pack_f16`: the fp16 bits each packed cell element gets.
#[must_use]
pub fn kv_pack_ref(
    k: &[f32],
    v: &[f32],
    n_kvh: usize,
    dh: usize,
    cells: usize,
    k_stride: usize,
    v_stride: usize,
) -> Vec<u16> {
    let row = n_kvh * dh;
    assert_eq!(k.len(), (cells - 1) * k_stride + row);
    assert_eq!(v.len(), (cells - 1) * v_stride + row);
    let mut out = Vec::with_capacity(cells * 2 * row);
    for c in 0..cells {
        for i in 0..row {
            out.push(f32_to_f16_bits(k[c * k_stride + i]));
        }
        for i in 0..row {
            out.push(f32_to_f16_bits(v[c * v_stride + i]));
        }
    }
    out
}

/// Reference for `f32_to_f16`: fp16 bit patterns, RNE.
#[must_use]
pub fn f32_to_f16_vec(src: &[f32]) -> Vec<u16> {
    src.iter().map(|&v| f32_to_f16_bits(v)).collect()
}

/// bf16 (top 16 bits of an f32, truncating) bit pattern of an f32. The tests
/// generate bf16 weights with this and the references widen the same words,
/// so the reference measures the kernel's arithmetic, not the quantizer.
#[must_use]
pub fn bf16_trunc(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

/// f64 reference for the shared-expert gate:
/// `dst[r][c] = src[r][c] * sigmoid(gates[r])`.
#[must_use]
pub fn gate_mul_ref(gates: &[f32], src: &[f32], m: usize, n: usize) -> Vec<f32> {
    assert_eq!(gates.len(), m);
    assert_eq!(src.len(), m * n);
    (0..m * n)
        .map(|i| {
            let g = f64::from(gates[i / n]);
            let s = 1.0 / (1.0 + (-g).exp());
            (f64::from(src[i]) * s) as f32
        })
        .collect()
}

/// f64 reference for the unmerged `LoRA` delta over `dims = [m, k, n, r]`:
/// `y[m][n] + scale * b[n][r] @ (a[r][k] @ xv[m][k])`, where `xv` is `x`, or
/// `x * sigmoid(gate)` when a gate is given.
#[allow(
    clippy::many_single_char_names,
    reason = "x/a/b/y and k/n mirror the kernel's parameter names"
)]
#[must_use]
pub fn lora_add_ref(
    x: &[f32],
    gate: Option<&[f32]>,
    a: &[f32],
    b: &[f32],
    y: &[f32],
    dims: [usize; 4],
    scale: f32,
) -> Vec<f32> {
    let [rows, k, n, rank] = dims;
    assert_eq!(x.len(), rows * k);
    assert_eq!(a.len(), rank * k);
    assert_eq!(b.len(), n * rank);
    assert_eq!(y.len(), rows * n);
    let xv: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            f64::from(v) * gate.map_or(1.0, |g| 1.0 / (1.0 + (-f64::from(g[i])).exp()))
        })
        .collect();
    let mut out = Vec::with_capacity(rows * n);
    for (xr, yr) in xv.chunks_exact(k).zip(y.chunks_exact(n)) {
        let tmp: Vec<f64> = a
            .chunks_exact(k)
            .map(|ar| ar.iter().zip(xr).map(|(&w, &v)| f64::from(w) * v).sum())
            .collect();
        for (br, &base) in b.chunks_exact(rank).zip(yr) {
            let delta: f64 = br.iter().zip(&tmp).map(|(&w, &t)| f64::from(w) * t).sum();
            out.push((f64::from(base) + f64::from(scale) * delta) as f32);
        }
    }
    out
}

// Submodule refops for the P2/P3 ported kernel groups (Inkling / Qwen4).
