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
use crate::inkling::KvRing;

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
    let mut mant = i32::from(((ib >> 20) & 7) as u8) + i32::from(((ib >> 19) & 1) as u8);
    if mant == 8 {
        mant = 0;
        e += 1;
    }
    if e >= 15 {
        return sign | 0x7e;
    }
    sign | ((e as u8) << 3) | (mant as u8)
}

/// E4M3 decode to f64. Exact: every E4M3 value is an f64 exactly.
pub fn e4m3_decode(b: u8) -> f64 {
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
