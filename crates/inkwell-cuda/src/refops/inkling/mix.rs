use super::{bf16_to_f64};

// ---------------------------------------------------------------- glue

/// f64 reference for `softcap`: `cap * tanh(x / cap)`, in f32 at the end.
pub fn softcap(x: &[f32], cap: f32) -> Vec<f32> {
    let cap64 = f64::from(cap);
    x.iter()
        .map(|&v| (cap64 * (f64::from(v) / cap64).tanh()) as f32)
        .collect()
}

/// f64 reference for `clip`: apply the optional per-channel `scale`, then
/// scale each row by `min(1, thr / (|row| + 1e-6))`.
pub fn clip(x: &[f32], scale: Option<&[f32]>, width: usize, rows: usize, thr: f32) -> Vec<f32> {
    assert_eq!(x.len(), rows * width);
    let mut out = x.to_vec();
    for r in 0..rows {
        let mut norm = 0f64;
        for i in 0..width {
            let v = f64::from(x[r * width + i]) * scale.map_or(1.0, |s| f64::from(s[i]));
            out[r * width + i] = v as f32;
            norm += v * v;
        }
        let f = (f64::from(thr) / (norm.sqrt() + 1e-6)).min(1.0);
        for i in 0..width {
            out[r * width + i] = (f64::from(out[r * width + i]) * f) as f32;
        }
    }
    out
}

/// f64 reference for `clip_l2`:
/// `y[col][i] = x*w * min(1, thr / (|x*w|[col] + 1e-6))`.
pub fn clip_l2(xs: &[f32], weights: Option<&[f32]>, len: usize, rows: usize, thr: f32) -> Vec<f32> {
    assert_eq!(xs.len(), rows * len);
    let mut out = vec![0f32; rows * len];
    for col in 0..rows {
        let mut prod = vec![0f64; len];
        let mut norm = 0f64;
        for i in 0..len {
            let v = f64::from(xs[col * len + i])
                * weights.map_or(1.0, |wv| f64::from(wv[col * len + i]));
            prod[i] = v;
            norm += v * v;
        }
        let f = (f64::from(thr) / (norm.sqrt() + 1e-6)).min(1.0);
        for i in 0..len {
            out[col * len + i] = (prod[i] * f) as f32;
        }
    }
    out
}

/// f64 reference for `kv_sconv`: `dst[r] = sum_c bf16(w[r][c]) * x[c]` over
/// `2 * ncols2` columns. `w` holds bf16 words, `x` f32.
pub fn kv_sconv(w: &[u16], x: &[f32], nrows: usize, ncols2: usize) -> Vec<f32> {
    assert_eq!(x.len(), 2 * ncols2);
    assert_eq!(w.len(), nrows * 2 * ncols2);
    (0..nrows)
        .map(|r| {
            let mut acc = 0f64;
            for c in 0..2 * ncols2 {
                acc += bf16_to_f64(w[r * 2 * ncols2 + c]) * f64::from(x[c]);
            }
            acc as f32
        })
        .collect()
}

// ---------------------------------------------------------------- fused glue

/// f64 reference for `mix_ptrs`: per query column, softmax over the
/// scale-scaled dots of the normalized state columns with the query, then the
/// weighted re-read of the (unnormalized) columns.
pub fn mix_ref(cols: &[&[f32]], q: &[f32], qcols: usize, embd: usize, scale: f32) -> Vec<f32> {
    assert!(!cols.is_empty() && cols.len() <= inkwell_cuda::inkling::MIX_MAX_ROWS);
    assert_eq!(q.len(), qcols * embd);
    let rms: Vec<f64> = cols
        .iter()
        .map(|col| {
            assert_eq!(col.len(), embd);
            let ss: f64 = col.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
            (ss / embd as f64 + 1.0e-6).sqrt()
        })
        .collect();
    let mut out = vec![0f32; qcols * embd];
    for qc in 0..qcols {
        let qv = &q[qc * embd..(qc + 1) * embd];
        let mut dp: Vec<f64> = cols
            .iter()
            .enumerate()
            .map(|(j, col)| {
                col.iter()
                    .zip(qv)
                    .map(|(c, q)| f64::from(*c) / rms[j] * f64::from(*q))
                    .sum()
            })
            .collect();
        let mx = dp.iter().map(|p| p * f64::from(scale)).fold(f64::NEG_INFINITY, f64::max);
        let mut den = 0f64;
        for p in &mut dp {
            *p = (*p * f64::from(scale) - mx).exp();
            den += *p;
        }
        for (e, o) in out[qc * embd..(qc + 1) * embd].iter_mut().enumerate() {
            let acc: f64 = cols
                .iter()
                .enumerate()
                .map(|(j, col)| f64::from(col[e]) / rms[j] * dp[j])
                .sum();
            *o = (acc / den) as f32;
        }
    }
    out
}

/// Block-wide clip factor of the pre-projection kernel, in f64:
/// `min(1, thr / (sqrt(ss) + 1e-6))` over the (already scaled) row.
fn clip_factor64(ss: f64, thr: f32) -> f64 {
    (f64::from(thr) / (ss.sqrt() + 1.0e-6)).min(1.0)
}

/// One 4-tap short-conv channel step in f64, updating the state ring exactly
/// like the kernel (f32 state entries read/written as f32).
fn conv_step_ref(
    x_in: &[f32],
    state: &mut [f32],
    region_off: usize,
    w: Option<&[f32]>,
    dyn_taps: Option<&[f32]>,
    ch: usize,
    hkv: usize,
    scale: f32,
) -> Vec<f32> {
    let st = &mut state[3 * region_off..3 * (region_off + ch)];
    let mut out = vec![0f32; ch];
    for c in 0..ch {
        let x0 = f64::from(st[3 * c]);
        let x1 = f64::from(st[3 * c + 1]);
        let x2 = f64::from(st[3 * c + 2]);
        let x3 = f64::from(x_in[c]);
        st[3 * c] = st[3 * c + 1];
        st[3 * c + 1] = st[3 * c + 2];
        st[3 * c + 2] = x_in[c];
        let mut acc = 0f64;
        if let Some(w) = w {
            acc += f64::from(w[4 * c]) * x0
                + f64::from(w[4 * c + 1]) * x1
                + f64::from(w[4 * c + 2]) * x2
                + f64::from(w[4 * c + 3]) * x3;
        }
        if let Some(dyn_taps) = dyn_taps {
            let h = c / (ch / hkv);
            acc += f64::from(dyn_taps[4 * h]) * x3
                + f64::from(dyn_taps[4 * h + 1]) * x2
                + f64::from(dyn_taps[4 * h + 2]) * x1
                + f64::from(dyn_taps[4 * h + 3]) * x0;
        }
        out[c] = ((x3 + acc) * f64::from(scale)) as f32;
    }
    out
}

/// Ring row of relative-bias index `j` for the sink gather, mirroring the
/// kernel's `sink_mode` switch exactly.
fn sink_ring_row(mode: i32, pos: i32, j: usize, nkv: usize, swa: i32, rel_extent: usize) -> usize {
    let ji = i32::try_from(j).expect("ring row in range");
    let rp2 = match mode {
        m if m < 0 => return usize::try_from(pos).expect("table mode row in range"),
        1 => {
            let dpos = pos - ji;
            if pos < swa {
                dpos
            } else if swa & (swa - 1) == 0 && swa > 0 {
                dpos & (swa - 1)
            } else {
                let r = dpos % swa;
                if r < 0 { r + swa } else { r }
            }
        }
        2 => i32::try_from(nkv).expect("ring depth in range") - 1 - ji,
        _ => pos - ji,
    };
    let rp2 = rp2.min(i32::try_from(rel_extent).expect("rel extent in range"));
    usize::try_from(rp2.max(0)).expect("ring row in range")
}

/// f64 reference for `attn_qkvr_prep` with the fused sink gather. Returns
/// `(out, k16, v16)`: the packed head outputs, and the fp16 ring rows written
/// for the token (as half bit patterns).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_lines, reason = "one reference mirrors one fused kernel")]
pub fn qkvr_prep_ref(
    proj: &[f32],
    nmax: usize,
    dynkv: Option<&[f32]>,
    kw: Option<&[f32]>,
    vw: Option<&[f32]>,
    qw: Option<&[f32]>,
    rw: Option<&[f32]>,
    tau: Option<f32>,
    state: &mut [f32],
    k_region_off: usize,
    v_region_off: usize,
    hd: usize,
    nh: usize,
    hkv: usize,
    nrel: usize,
    conv_scale: f32,
    qk_thr: f32,
    rel_thr: f32,
    pos: usize,
    sink_w: Option<&[u16]>,
    sink_inp: Option<&[f32]>,
    sink_rel_bias: Option<&[u16]>,
    sink_ystride: usize,
    sink_ncols2: usize,
    sink_mode: i32,
    sink_swa: i32,
    sink_rel_extent: usize,
    nkv: usize,
) -> (Vec<f32>, Vec<u16>, Vec<u16>) {
    let mut out = vec![0f32; (nh + 2 * hkv) * hd + nh * nrel + nh * sink_ystride];
    let mut k16 = vec![0u16; nh * hd];
    let mut v16 = vec![0u16; hkv * hd];

    // Q heads: scaled clip (+ optional tau). The clip factor is the whole
    // head row's L2 norm, exactly like the kernel's 256-thread reduction.
    for h in 0..nh {
        let vals: Vec<f64> = (0..hd)
            .map(|i| {
                let mut c = f64::from(proj[h * hd + i]);
                if let Some(qw) = qw {
                    c *= f64::from(qw[h * hd + i]);
                }
                c
            })
            .collect();
        let ss: f64 = vals.iter().map(|c| c * c).sum();
        let f = clip_factor64(ss, qk_thr);
        for (i, c) in vals.iter().enumerate() {
            let mut y = c * f;
            if let Some(t) = tau {
                y *= f64::from(t);
            }
            out[h * hd + i] = y as f32;
        }
    }
    // K heads: conv step + clip + fp16 ring append.
    let ch = hd * hkv;
    let kin = &proj[3 * nmax..3 * nmax + ch];
    let kc = conv_step_ref(kin, state, k_region_off, kw, dynkv, ch, hkv, conv_scale);
    for h in 0..hkv {
        // the kernel clips the whole head row (128 values) as one block
        let ss: f64 = kc[h * hd..(h + 1) * hd]
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum();
        let f = clip_factor64(ss, qk_thr);
        for i in 0..hd {
            let y = f64::from(kc[h * hd + i]) * f;
            out[nh * hd + h * hd + i] = y as f32;
            // the kernel rounds the f32 product through fp16
            k16[h * hd + i] = super::f64_to_f16(f64::from(y as f32));
        }
    }
    // V heads: conv step + per-head RMS + fp16 ring append.
    let vin = &proj[4 * nmax..4 * nmax + ch];
    let vc = conv_step_ref(
        vin,
        state,
        v_region_off,
        vw,
        dynkv.map(|d| &d[32..]),
        ch,
        hkv,
        conv_scale,
    );
    for h in 0..hkv {
        let ss: f64 = vc[h * hd..(h + 1) * hd]
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum();
        let scale = (ss / hd as f64 + 1.0e-6).sqrt().recip();
        for i in 0..hd {
            let r = f64::from(vc[h * hd + i]) * scale;
            out[(nh + hkv) * hd + h * hd + i] = r as f32;
            v16[h * hd + i] = super::f64_to_f16(f64::from(r as f32));
        }
    }
    // R heads: scaled clip (+ optional tau), then the optional sink gather.
    let rp = &proj[2 * nmax..2 * nmax + nh * nrel];
    let mut clipped = vec![0f64; nh * nrel];
    for h in 0..nh {
        let vals: Vec<f64> = (0..nrel)
            .map(|i| {
                let mut c = f64::from(rp[h * nrel + i]);
                if let Some(rw) = rw {
                    c *= f64::from(rw[h * nrel + i]);
                }
                c
            })
            .collect();
        let ss: f64 = vals.iter().map(|c| c * c).sum();
        let f = clip_factor64(ss, rel_thr);
        for (i, c) in vals.iter().enumerate() {
            let mut y = c * f;
            if let Some(t) = tau {
                y *= f64::from(t);
            }
            clipped[h * nrel + i] = y;
            out[(nh + 2 * hkv) * hd + h * nrel + i] = y as f32;
        }
    }
    if let (Some(sw), Some(inp), Some(rb)) = (sink_w, sink_inp, sink_rel_bias) {
        for h in 0..nh {
            // sink projection dot in the kernel's pair order
            let mut sk = 0f64;
            for col2 in 0..sink_ncols2 {
                let tw = &sw[h * (sink_ncols2 * 2) + 2 * col2..h * (sink_ncols2 * 2) + 2 * col2 + 2];
                sk += bf16_to_f64(tw[0]) * f64::from(inp[2 * col2]);
                sk += bf16_to_f64(tw[1]) * f64::from(inp[2 * col2 + 1]);
            }
            for j in 0..nkv {
                let rp2 = sink_ring_row(
                    sink_mode,
                    i32::try_from(pos).expect("position in range"),
                    j,
                    nkv,
                    sink_swa,
                    sink_rel_extent,
                );
                let mut acc = 0f64;
                for (i, r) in clipped[h * nrel..(h + 1) * nrel].iter().enumerate() {
                    acc += bf16_to_f64(rb[rp2 * 16 + i]) * r;
                }
                let y = (nh + 2 * hkv) * hd + nh * nrel + h * sink_ystride + j;
                // kq_b[h * ystride + j] = acc - sk, one f32 rounding
                out[y] = (acc - sk) as f32;
            }
        }
    }
    (out, k16, v16)
}
