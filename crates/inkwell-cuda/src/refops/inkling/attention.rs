use super::{e4m3_decode, f16_to_f64};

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
