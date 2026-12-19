use super::bf16_to_f64;
#[cfg(test)]
use super::{e4m3_decode, e4m3_encode};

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
