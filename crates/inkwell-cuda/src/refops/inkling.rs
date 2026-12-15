//! f64 refops for the ported Inkling kernels: GQA3 exact decode attention,
//! exact f32-softmax prefill attention, the FP16/E4M3 KV append formats, the
//! SWA ring mapping, and the loop glue. Same rounding contract as the parent
//! module: f64 accumulation, one rounding to f32 at the end, deterministic
//! inputs from [`super::lcg_f32`].
//!
//! KV payloads are passed as raw format bits (`u16` halves, `u8` E4M3), not as
//! f32: the format rounding is the caller's input, so the reference measures
//! the kernel's arithmetic and not the quantizer twice.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::must_use_candidate,
    clippy::missing_panics_doc,
    clippy::too_many_arguments,
    clippy::needless_range_loop
)]

use super::{f16_to_f64, f64_to_f16};
use inkwell_cuda::inkling::KvRing;

// ---------------------------------------------------------------- formats

/// Round an f32 through fp16 and back, the value a kernel sees after storing
/// into an FP16 KV row.
pub fn f16_round(v: f32) -> f32 {
    f16_to_f64(f64_to_f16(f64::from(v))) as f32
}

/// E4M3 (`e4m3fn`) encode, round-to-nearest-even, saturating at 448: the
/// exact semantics of `ink::e4m3_encode` in `inkling_common.cuh`. NaN and
/// anything past the format maximum saturate to `0x7e`/`0xfe`.
pub fn e4m3_encode(x: f32) -> u8 {
    let xb = x.to_bits();
    let sign = ((xb >> 24) & 0x80) as u8;
    let ax = x.abs();
    if ax.is_nan() || ax >= 448.0 {
        return sign | 0x7e;
    }
    if ax < 0.000_976_562_5 {
        return sign;
    }
    if ax < 0.015_625 {
        let q = (ax * 512.0).round_ties_even();
        return sign | (q.min(15.0) as u8);
    }
    let ib = ax.to_bits();
    let mut e = i32::from(((ib >> 23) & 0xff) as u8) - 127 + 7;
    let mut mant = i32::from(((ib >> 20) & 7) as u8);
    let rem = ib & 0xf_ffff;
    mant += i32::from(rem > 0x8_0000 || (rem == 0x8_0000 && mant & 1 != 0));
    if mant == 8 {
        mant = 0;
        e += 1;
    }
    if e > 15 || (e == 15 && mant >= 7) {
        return sign | 0x7e;
    }
    sign | ((e as u8) << 3) | (mant as u8)
}

/// E4M3 decode to f64. Exact: every E4M3 value is an f64 exactly.
pub fn e4m3_decode(b: u8) -> f64 {
    if b & 0x7f == 0x7f {
        return f64::NAN;
    }
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((b >> 3) & 15);
    let m = f64::from(b & 7);
    if e == 0 {
        return sign * m * 0.001_953_125;
    }
    sign * (1.0 + m / 8.0) * 2f64.powi(e - 7)
}

/// bf16 (the top 16 bits of an f32) to f64, exact.
pub fn bf16_to_f64(b: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(b) << 16))
}

// ---------------------------------------------------------------- ring

/// Row a token occupies: `pos % cap` in a wrapping ([`KvRing::Wrap`])
/// sliding-window ring, `pos` in a compact cache. Mirrors `ink::ring_row`.
pub fn kv_ring_row(pos: usize, cap: usize, ring: KvRing) -> usize {
    match ring {
        KvRing::Wrap => pos % cap,
        KvRing::Compact => pos,
    }
}

// ---------------------------------------------------------------- attention

/// f64 GQA3 decode attention over `n_kv` positions of `hkv` KV heads with
/// `nh` query heads, `head_dim` = 128.
///
/// `q` is `[nh][128]`, `bias` is `[n_kv][nh]`, `mask` is `[n_kv + 1]` (the
/// last entry is the zero-logit sink added to the denominator). `kf`/`vf`
/// return the stored value at `(kv head, position, dim)`, which is how the
/// caller injects the KV format rounding.
fn decode_core(
    nh: usize,
    hkv: usize,
    n_kv: usize,
    scale: f32,
    q: &[f32],
    bias: &[f32],
    b_s2: usize,
    mask: &[f32],
    kf: &dyn Fn(usize, usize, usize) -> f64,
    vf: &dyn Fn(usize, usize, usize) -> f64,
) -> Vec<f32> {
    const HD: usize = 128;
    assert_eq!(q.len(), nh * HD);
    assert_eq!(mask.len(), n_kv + 1);
    let msink = f64::from(mask[n_kv]);
    let mut out = vec![0f32; nh * HD];
    for h in 0..nh {
        let hk = h / (nh / hkv);
        let mut scores = vec![0f64; n_kv];
        let mut mx = msink;
        for j in 0..n_kv {
            let mut dot = 0f64;
            for d in 0..HD {
                dot += f64::from(q[h * HD + d]) * kf(hk, j, d);
            }
            let sc = dot * f64::from(scale) + f64::from(bias[j + h * b_s2]) + f64::from(mask[j]);
            scores[j] = sc;
            if sc > mx {
                mx = sc;
            }
        }
        let mut den = (msink - mx).exp();
        for s in &mut scores {
            let e = (*s - mx).exp();
            *s = e;
            den += e;
        }
        for d in 0..HD {
            let mut acc = 0f64;
            for j in 0..n_kv {
                acc += scores[j] * vf(hk, j, d);
            }
            out[h * HD + d] = (acc / den) as f32;
        }
    }
    out
}

/// f64 reference for `attn_decode_exact` / `attn_decode_split` on an FP16 KV
/// cache. `k16`/`v16` are `[n_kv][hkv][128]` halves in token order.
pub fn attn_decode_f16(
    k16: &[u16],
    v16: &[u16],
    q: &[f32],
    bias: &[f32],
    mask: &[f32],
    nh: usize,
    hkv: usize,
    n_kv: usize,
    scale: f32,
) -> Vec<f32> {
    const HD: usize = 128;
    assert_eq!(k16.len(), n_kv * hkv * HD);
    let row = |buf: &[u16], hk: usize, j: usize, d: usize| f16_to_f64(buf[(j * hkv + hk) * HD + d]);
    let kf = |hk: usize, j: usize, d: usize| row(k16, hk, j, d);
    let vf = |hk: usize, j: usize, d: usize| row(v16, hk, j, d);
    decode_core(nh, hkv, n_kv, scale, q, bias, nh, mask, &kf, &vf)
}

/// f64 reference for the E4M3 KV decode path. The cache is the format-faithful
/// input, so the only error under test is the kernel's f32 arithmetic.
pub fn attn_decode_e4m3(
    kq: &[u8],
    vq: &[u8],
    q: &[f32],
    bias: &[f32],
    mask: &[f32],
    nh: usize,
    hkv: usize,
    n_kv: usize,
    scale: f32,
) -> Vec<f32> {
    const HD: usize = 128;
    assert_eq!(kq.len(), n_kv * hkv * HD);
    let row = |buf: &[u8], hk: usize, j: usize, d: usize| e4m3_decode(buf[(j * hkv + hk) * HD + d]);
    let kf = |hk: usize, j: usize, d: usize| row(kq, hk, j, d);
    let vf = |hk: usize, j: usize, d: usize| row(vq, hk, j, d);
    decode_core(nh, hkv, n_kv, scale, q, bias, nh, mask, &kf, &vf)
}

/// f64 reference for `flash_prefill_gqa3`: exact softmax over the causal,
/// window-clipped key set of every query.
///
/// `k16`/`v16` are the `[hkv][kv_cap][128]` halving ring, `q` is
/// `[count][nh][128]`, and query `c` sits at absolute position `pos0 + c`.
/// Windowed rings index row `p % swa_win`.
pub fn flash_prefill_f16(
    k16: &[u16],
    v16: &[u16],
    q: &[f32],
    count: usize,
    pos0: usize,
    nh: usize,
    hkv: usize,
    kv_cap: usize,
    swa_win: usize,
    scale: f32,
) -> Vec<f32> {
    const HD: usize = 128;
    assert_eq!(k16.len(), hkv * kv_cap * HD);
    assert_eq!(q.len(), count * nh * HD);
    assert!(nh == 3 * hkv, "prefill reference needs nh == 3 * n_kv_head");
    let row = |buf: &[u16], hk: usize, p: usize, d: usize| {
        let slot = if swa_win > 0 { p % swa_win } else { p };
        f16_to_f64(buf[(hk * kv_cap + slot) * HD + d])
    };
    let mut out = vec![0f32; count * nh * HD];
    for c in 0..count {
        let qp = pos0 + c;
        for h in 0..nh {
            let hk = h / 3;
            let keys: Vec<usize> = (0..=qp)
                .filter(|&gk| swa_win == 0 || qp - gk < swa_win)
                .collect();
            let mut scores = Vec::with_capacity(keys.len());
            let mut mx = f64::NEG_INFINITY;
            for &gk in &keys {
                let mut dot = 0f64;
                for d in 0..HD {
                    dot += f64::from(q[(c * nh + h) * HD + d]) * row(k16, hk, gk, d);
                }
                let sc = dot * f64::from(scale);
                scores.push(sc);
                if sc > mx {
                    mx = sc;
                }
            }
            let mut den = 0f64;
            for s in &mut scores {
                *s = (*s - mx).exp();
                den += *s;
            }
            for d in 0..HD {
                let mut acc = 0f64;
                for (idx, &gk) in keys.iter().enumerate() {
                    acc += scores[idx] * row(v16, hk, gk, d);
                }
                out[(c * nh + h) * HD + d] = (acc / den) as f32;
            }
        }
    }
    out
}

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

/// f64 reference for `ctrl_apply`.
pub fn ctrl_ref(g3: &[f32], cur: &[f32], msg: &[f32], n: usize, ng: usize) -> Vec<f32> {
    assert_eq!(g3.len(), n + ng);
    (0..n)
        .map(|i| {
            let gn = f64::from(g3[i]).tanh();
            let fg = f64::from(g3[ng + i]).tanh();
            let c = f64::from(cur[i]);
            ((c - fg * c) + gn * f64::from(msg[i])) as f32
        })
        .collect()
}

/// f64 reference for `gf_apply`: the two 64-wide gate dots plus the
/// controller tail. `x` holds `2n` rows of 64 weights (gain, then forget at
/// `fo`).
#[allow(clippy::many_single_char_names, reason = "n/fo/y/c are the kernel's names")]
pub fn gf_ref(
    x: &[f32],
    y: &[f32],
    cur: &[f32],
    msg: &[f32],
    n: usize,
    fo: usize,
) -> Vec<f32> {
    assert_eq!(x.len(), (fo + n) * 64);
    assert_eq!(y.len(), 64);
    (0..n)
        .map(|i| {
            let g: f64 = (0..64).map(|c| f64::from(x[i * 64 + c]) * f64::from(y[c])).sum();
            let f: f64 = (0..64)
                .map(|c| f64::from(x[(fo + i) * 64 + c]) * f64::from(y[c]))
                .sum();
            let c = f64::from(cur[i]);
            ((c - f.tanh() * c) + g.tanh() * f64::from(msg[i])) as f32
        })
        .collect()
}

/// f64 reference for `gf_apply` with bf16 gate weights: the two 64-wide
/// dots over the bf16 words (the format rounding is the caller's input, so
/// the reference measures the kernel's arithmetic) plus the controller tail.
#[allow(clippy::many_single_char_names, reason = "n/fo/y/c are the kernel's names")]
pub fn gf_ref_bf16(
    w: &[u16],
    y: &[f32],
    cur: &[f32],
    msg: &[f32],
    n: usize,
    fo: usize,
) -> Vec<f32> {
    assert_eq!(w.len(), (fo + n) * 64);
    assert_eq!(y.len(), 64);
    (0..n)
        .map(|i| {
            let g: f64 = (0..32)
                .map(|c| {
                    let pair = &w[i * 64 + 2 * c..i * 64 + 2 * c + 2];
                    bf16_to_f64(pair[0]) * f64::from(y[2 * c])
                        + bf16_to_f64(pair[1]) * f64::from(y[2 * c + 1])
                })
                .sum();
            let f: f64 = (0..32)
                .map(|c| {
                    let row = (fo + i) * 64 + 2 * c;
                    bf16_to_f64(w[row]) * f64::from(y[2 * c])
                        + bf16_to_f64(w[row + 1]) * f64::from(y[2 * c + 1])
                })
                .sum();
            let c = f64::from(cur[i]);
            ((c - f.tanh() * c) + g.tanh() * f64::from(msg[i])) as f32
        })
        .collect()
}

/// f64 reference for `gate_router_fused`: bf16-row dots, sigmoid + bias,
/// `k` first-lowest-index argmax rounds, floor-clipped weight normalization.
/// Returns `(weights, ids)`.
pub fn gate_router_ref(
    w: &[u16],
    x: &[f32],
    bias: &[f32],
    ncols2: usize,
    k: usize,
    wscale: f32,
    wfloor: f32,
) -> (Vec<f32>, Vec<usize>) {
    let n_exp = 128;
    assert_eq!(w.len(), n_exp * 2 * ncols2);
    assert_eq!(x.len(), 2 * ncols2);
    assert_eq!(bias.len(), n_exp);
    let logits: Vec<f64> = (0..n_exp)
        .map(|r| {
            let row = &w[r * 2 * ncols2..(r + 1) * 2 * ncols2];
            (0..2 * ncols2)
                .map(|c| bf16_to_f64(row[c]) * f64::from(x[c]))
                .sum()
        })
        .collect();
    let prb: Vec<f64> = logits.iter().map(|l| 1.0 / (1.0 + (-l).exp())).collect();
    let mut sel: Vec<f64> = prb
        .iter()
        .zip(bias.iter())
        .map(|(p, b)| p + f64::from(*b))
        .collect();
    let mut ids = Vec::with_capacity(k);
    for _ in 0..k {
        let mut bi = 0usize;
        for e in 1..n_exp {
            if sel[e] > sel[bi] {
                bi = e;
            }
        }
        ids.push(bi);
        sel[bi] = f64::NEG_INFINITY;
    }
    let wsum: f64 = ids.iter().map(|&i| prb[i]).sum();
    let inv = f64::from(wscale) / wsum.max(f64::from(wfloor));
    (
        ids.iter().map(|&i| (prb[i] * inv) as f32).collect(),
        ids,
    )
}

#[test]
fn e4m3_finite_roundtrips_and_midpoints() {
    for sign in [0, 128] {
        for b in 0u8..=126 {
            let a = e4m3_decode(sign | b);
            assert_eq!(e4m3_encode(a as f32), sign | b);
            if b < 126 {
                let mid = f64::midpoint(a, e4m3_decode(sign | (b + 1))) as f32;
                assert_eq!(e4m3_encode(mid), sign | (b + (b & 1)));
            }
        }
    }
    assert_eq!(e4m3_encode(1.0625), 0x38);
    assert_eq!(e4m3_encode(449.0), 0x7e);
    assert!(e4m3_decode(0x7f).is_nan());
}
