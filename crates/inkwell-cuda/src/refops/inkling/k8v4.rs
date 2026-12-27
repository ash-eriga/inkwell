// FP64 reference implementation of Inkling's K8V4 KV cache codec (Dual
// Hadamard H128-K8, H128-V4, and PatternKV-V4) and decode attention,
// mirroring `kernels/inkling/inkling_k8v4.cuh`.

use super::{f16_to_f64, f64_to_f16};

/// `1 / sqrt(128)` matching `INK_KVQ_H128_SCALE`.
pub const H128_SCALE: f64 = 0.088_388_347_648_318_45;

/// Number of `PatternKV-V4` centroids per KV head.
pub const PKV_MAX_PAT: usize = 16;

/// Sentinel index stored in `pkv_idx` when no pattern passes the z-test.
pub const PKV_NO_PAT: u8 = 255;

/// Normalized 128-point Walsh-Hadamard transform (self-inverse).
pub fn had128(x: &[f64]) -> Vec<f64> {
    assert_eq!(x.len(), 128);
    let mut a = x.to_vec();
    let mut b = vec![0.0f64; 128];
    let mut step = 1;
    while step < 128 {
        for i in 0..128 {
            b[i] = if (i & step) != 0 {
                a[i - step] - a[i]
            } else {
                a[i] + a[i + step]
            };
        }
        std::mem::swap(&mut a, &mut b);
        step <<= 1;
    }
    for v in &mut a {
        *v *= H128_SCALE;
    }
    a
}

/// Online `PatternKV-V4` K-means mining (M = 16 patterns, 4 iterations,
/// `S = min(C, 256)` deterministic stride, L2 distance, centroid averaging).
pub fn pkv_mine_patterns(v_rows: &[[f32; 128]]) -> [[f32; 128]; PKV_MAX_PAT] {
    let c = v_rows.len();
    assert!(c >= PKV_MAX_PAT);
    let s_cnt = c.min(256);
    let mut cent = [[0.0f64; 128]; PKV_MAX_PAT];
    for p in 0..PKV_MAX_PAT {
        let t = (p * c) / PKV_MAX_PAT;
        for d in 0..128 {
            cent[p][d] = f64::from(v_rows[t][d]);
        }
    }
    for _ in 0..4 {
        let mut acc = [[0.0f64; 128]; PKV_MAX_PAT];
        let mut cnt = [0usize; PKV_MAX_PAT];
        for s in 0..s_cnt {
            let t = (s * c) / s_cnt;
            let row = &v_rows[t];
            let mut best_p = 0usize;
            let mut best_d2 = 0.0f64;
            for p in 0..PKV_MAX_PAT {
                let mut d2 = 0.0f64;
                for d in 0..128 {
                    let diff = f64::from(row[d]) - cent[p][d];
                    d2 += diff * diff;
                }
                if p == 0 || d2 < best_d2 {
                    best_d2 = d2;
                    best_p = p;
                }
            }
            cnt[best_p] += 1;
            for d in 0..128 {
                acc[best_p][d] += f64::from(row[d]);
            }
        }
        for p in 0..PKV_MAX_PAT {
            if cnt[p] > 0 {
                let inv = 1.0 / (cnt[p] as f64);
                for d in 0..128 {
                    cent[p][d] = acc[p][d] * inv;
                }
            }
        }
    }
    let mut out = [[0.0f32; 128]; PKV_MAX_PAT];
    for p in 0..PKV_MAX_PAT {
        for d in 0..128 {
            out[p][d] = cent[p][d] as f32;
        }
    }
    out
}

/// Select the best `PatternKV-V4` pattern via min-max residual range and the
/// adaptive `best_range <= 0.90 * raw_range` z-test (lowest-index tie-break).
pub fn pkv_select_pattern(v: &[f32], pats: &[[f32; 128]], npat: usize) -> Option<usize> {
    assert_eq!(v.len(), 128);
    let n = npat.min(pats.len()).min(PKV_MAX_PAT);
    if n == 0 {
        return None;
    }
    let mut raw_mn = f64::INFINITY;
    let mut raw_mx = f64::NEG_INFINITY;
    for &x in v {
        let xf = f64::from(x);
        raw_mn = raw_mn.min(xf);
        raw_mx = raw_mx.max(xf);
    }
    let raw_rng = raw_mx - raw_mn;
    let mut best_rng = raw_rng;
    let mut best_p: Option<usize> = None;
    for (p, pat) in pats.iter().take(n).enumerate() {
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        for d in 0..128 {
            let r = f64::from(v[d]) - f64::from(pat[d]);
            mn = mn.min(r);
            mx = mx.max(r);
        }
        let rng = mx - mn;
        if rng < best_rng {
            best_rng = rng;
            best_p = Some(p);
        }
    }
    best_p.filter(|_| best_rng <= f64::from(0.90f32) * raw_rng)
}

/// Quantize one 128-dim K row (optionally `H128`-rotated) into symmetric
/// per-64-group int8 + 2 fp16 scales.
pub fn k8v4_quant_k_opts(k: &[f32], hk_rot: bool) -> ([i8; 128], [u16; 2]) {
    assert_eq!(k.len(), 128);
    let k64: Vec<f64> = k.iter().map(|&x| f64::from(x)).collect();
    let kr = if hk_rot { had128(&k64) } else { k64 };
    let mut q = [0i8; 128];
    let mut meta = [0u16; 2];
    for g in 0..2 {
        let base = g * 64;
        let mut mx = 0.0f64;
        for d in 0..64 {
            mx = mx.max(kr[base + d].abs());
        }
        let ksc_h = f64_to_f16(mx / 127.0);
        let ksc = f16_to_f64(ksc_h);
        let den = if ksc == 0.0 { 1.0 } else { ksc };
        meta[g] = ksc_h;
        for d in 0..64 {
            let v = (kr[base + d] / den).round_ties_even();
            q[base + d] = v.clamp(-127.0, 127.0) as i8;
        }
    }
    (q, meta)
}

/// Quantize one unrotated 128-dim K row into symmetric per-64-group int8 + 2 fp16 scales.
pub fn k8v4_quant_k(k: &[f32]) -> ([i8; 128], [u16; 2]) {
    k8v4_quant_k_opts(k, false)
}

/// Transform one 128-dim V row (`H128` when `hv_rot`, or `PatternKV-V4`
/// residual subtraction when patterns are provided) and quantize into packed
/// per-64-group uint4 nibbles + 4 fp16 meta values `[vsc0, vmn0, vsc1, vmn1]`
/// + pattern id (`255` = raw V).
pub fn k8v4_quant_v_opts(
    v: &[f32],
    hv_rot: bool,
    pkv_pats: Option<&[[f32; 128]]>,
    pkv_npat: usize,
) -> ([u8; 64], [u16; 4], u8) {
    assert_eq!(v.len(), 128);
    let (vr, pid) = if hv_rot {
        let v64: Vec<f64> = v.iter().map(|&x| f64::from(x)).collect();
        (had128(&v64), PKV_NO_PAT)
    } else if let Some(pats) = pkv_pats {
        if let Some(p) = pkv_select_pattern(v, pats, pkv_npat) {
            let res: Vec<f64> = (0..128)
                .map(|d| f64::from(v[d]) - f64::from(pats[p][d]))
                .collect();
            (res, p as u8)
        } else {
            (v.iter().map(|&x| f64::from(x)).collect(), PKV_NO_PAT)
        }
    } else {
        (v.iter().map(|&x| f64::from(x)).collect(), PKV_NO_PAT)
    };
    let mut qv = [0u8; 128];
    let mut meta = [0u16; 4];
    for g in 0..2 {
        let base = g * 64;
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        for d in 0..64 {
            let val = vr[base + d];
            mn = mn.min(val);
            mx = mx.max(val);
        }
        let vsc_h = f64_to_f16((mx - mn) / 15.0);
        let vmn_h = f64_to_f16(mn);
        let vsc = f16_to_f64(vsc_h);
        let vmn = f16_to_f64(vmn_h);
        let den = if vsc == 0.0 { 1.0 } else { vsc };
        meta[2 * g] = vsc_h;
        meta[2 * g + 1] = vmn_h;
        for d in 0..64 {
            let val = ((vr[base + d] - vmn) / den).round_ties_even();
            qv[base + d] = val.clamp(0.0, 15.0) as u8;
        }
    }
    let mut packed = [0u8; 64];
    for i in 0..64 {
        packed[i] = qv[2 * i] | (qv[2 * i + 1] << 4);
    }
    (packed, meta, pid)
}

/// Rotate one 128-dim V row by H128 and quantize into packed per-64-group
/// uint4 nibbles + 4 fp16 meta values `[vsc0, vmn0, vsc1, vmn1]`.
pub fn k8v4_quant_v(v: &[f32]) -> ([u8; 64], [u16; 4]) {
    let (packed, meta, _) = k8v4_quant_v_opts(v, true, None, 0);
    (packed, meta)
}

/// Dequantize one K8V4 K row to f64.
pub fn k8v4_dequant_k(k: &[i8; 128], meta: &[u16; 2]) -> [f64; 128] {
    let mut out = [0.0f64; 128];
    for d in 0..128 {
        let ksc = f16_to_f64(meta[d >> 6]);
        out[d] = f64::from(k[d]) * ksc;
    }
    out
}

/// Dequantize one K8V4 V row in storage domain (no inverse H128 or pattern add).
fn k8v4_dequant_v_raw(v: &[u8; 64], meta: &[u16; 4]) -> [f64; 128] {
    let mut out = [0.0f64; 128];
    for d in 0..128 {
        let grp = d >> 6;
        let q = if (d & 1) == 0 {
            v[d >> 1] & 0x0f
        } else {
            v[d >> 1] >> 4
        };
        let vsc = f16_to_f64(meta[2 * grp]);
        let vmn = f16_to_f64(meta[2 * grp + 1]);
        out[d] = f64::from(q) * vsc + vmn;
    }
    out
}

/// Dequantize one K8V4 V row back to the original domain, handling optional
/// `H128` inverse rotation or `PatternKV-V4` pattern addition.
pub fn k8v4_dequant_v_opts(
    v: &[u8; 64],
    meta: &[u16; 4],
    hv_rot: bool,
    pkv_pats: Option<&[[f32; 128]]>,
    pkv_idx: u8,
) -> [f64; 128] {
    let mut out = k8v4_dequant_v_raw(v, meta);
    if hv_rot {
        let unrot = had128(&out);
        out.copy_from_slice(&unrot);
    } else if let Some(pats) = pkv_pats {
        let pid = usize::from(pkv_idx);
        if pid < PKV_MAX_PAT && pid < pats.len() {
            for d in 0..128 {
                out[d] += f64::from(pats[pid][d]);
            }
        }
    }
    out
}

/// Dequantize one `H128-V4` K8V4 V row back to the original (unrotated) domain.
pub fn k8v4_dequant_v(v: &[u8; 64], meta: &[u16; 4]) -> [f64; 128] {
    k8v4_dequant_v_opts(v, meta, true, None, PKV_NO_PAT)
}

/// FP64 reference for K8V4 decode attention with optional `H128-K8`, `H128-V4`,
/// and `PatternKV-V4` reconstruction over a head-major KV ring.
pub fn attn_decode_k8v4_opts(
    kq: &[i8],
    vq: &[u8],
    meta: &[u16],
    q: &[f32],
    bias: &[f32],
    mask: &[f32],
    nh: usize,
    hkv: usize,
    n_kv: usize,
    row0: usize,
    kv_cap: usize,
    scale: f32,
    hk_rot: bool,
    hv_rot: bool,
    pkv_pat: Option<&[f32]>,
    pkv_idx: Option<&[u8]>,
) -> Vec<f32> {
    const HD: usize = 128;
    let cap = if kv_cap > 0 { kv_cap } else { n_kv };
    assert!(cap >= n_kv);
    assert_eq!(kq.len(), hkv * cap * HD);
    assert_eq!(vq.len(), hkv * cap * 64);
    assert_eq!(meta.len(), hkv * cap * 6);
    assert_eq!(q.len(), nh * HD);
    assert_eq!(mask.len(), n_kv + 1);
    let b_s2 = nh;
    let msink = f64::from(mask[n_kv]);
    let mut out = vec![0.0f32; nh * HD];
    for h in 0..nh {
        let hk = h / (nh / hkv);
        let q64: Vec<f64> = q[h * HD..(h + 1) * HD].iter().map(|&x| f64::from(x)).collect();
        let qh = if hk_rot { had128(&q64) } else { q64 };
        let mut scores = vec![0.0f64; n_kv];
        let mut mx = msink;
        for j in 0..n_kv {
            let r = if kv_cap > 0 { (row0 + j) % kv_cap } else { row0 + j };
            let k_off = (hk * cap + r) * HD;
            let m_off = (hk * cap + r) * 6;
            let k_row: &[i8; 128] = kq[k_off..k_off + HD].try_into().unwrap();
            let k_meta: [u16; 2] = [meta[m_off], meta[m_off + 1]];
            let kd = k8v4_dequant_k(k_row, &k_meta);
            let mut dot = 0.0f64;
            for d in 0..HD {
                dot += qh[d] * kd[d];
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
        let mut acc = vec![0.0f64; HD];
        for j in 0..n_kv {
            let r = if kv_cap > 0 { (row0 + j) % kv_cap } else { row0 + j };
            let v_off = (hk * cap + r) * 64;
            let m_off = (hk * cap + r) * 6;
            let v_row: &[u8; 64] = vq[v_off..v_off + 64].try_into().unwrap();
            let v_meta: [u16; 4] = [
                meta[m_off + 2],
                meta[m_off + 3],
                meta[m_off + 4],
                meta[m_off + 5],
            ];
            let mut vd = k8v4_dequant_v_raw(v_row, &v_meta);
            if !hv_rot {
                if let (Some(pat), Some(idx)) = (pkv_pat, pkv_idx) {
                    let pid = usize::from(idx[hk * cap + r]);
                    if pid < PKV_MAX_PAT {
                        let p_off = (hk * PKV_MAX_PAT + pid) * HD;
                        for d in 0..HD {
                            vd[d] += f64::from(pat[p_off + d]);
                        }
                    }
                }
            }
            for d in 0..HD {
                acc[d] += scores[j] * vd[d];
            }
        }
        for v in &mut acc {
            *v /= den;
        }
        let final_out = if hv_rot { had128(&acc) } else { acc };
        for d in 0..HD {
            out[h * HD + d] = final_out[d] as f32;
        }
    }
    out
}

/// FP64 reference for plain-K + `H128-V4` K8V4 decode attention.
pub fn attn_decode_k8v4(
    kq: &[i8],
    vq: &[u8],
    meta: &[u16],
    q: &[f32],
    bias: &[f32],
    mask: &[f32],
    nh: usize,
    hkv: usize,
    n_kv: usize,
    row0: usize,
    kv_cap: usize,
    scale: f32,
) -> Vec<f32> {
    attn_decode_k8v4_opts(
        kq, vq, meta, q, bias, mask, nh, hkv, n_kv, row0, kv_cap, scale,
        false, true, None, None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn had128_is_self_inverse() {
        let input: Vec<f64> = (0..128)
            .map(|i| ((i as f64) * 0.37).sin() - 0.1 * ((i as f64) * 1.13).cos())
            .collect();
        let once = had128(&input);
        let twice = had128(&once);
        for (a, b) in input.iter().zip(twice.iter()) {
            assert!((a - b).abs() < 1e-12, "mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn pkv_mine_and_select_recovers_patterns() {
        let mut rows = vec![[0.0f32; 128]; 64];
        for (t, row) in rows.iter_mut().enumerate() {
            let pat = (t % 4) as f32;
            for (d, val) in row.iter_mut().enumerate() {
                *val = (pat + 1.0) * (((d * 17 + (t % 4) * 31) as f32).sin()) * 3.0
                    + 0.05 * ((t * 7 + d) as f32).cos();
            }
        }
        let pats = pkv_mine_patterns(&rows);
        assert!(pkv_select_pattern(&rows[0], &pats, PKV_MAX_PAT).is_some());
        let mut outlier = [0.0f32; 128];
        for (d, val) in outlier.iter_mut().enumerate() {
            *val = if d % 2 == 0 { 100.0 } else { -100.0 };
        }
        assert_eq!(pkv_select_pattern(&outlier, &pats, PKV_MAX_PAT), None);
    }
}
