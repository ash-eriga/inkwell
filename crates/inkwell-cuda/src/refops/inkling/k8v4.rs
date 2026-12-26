//! FP64 reference implementation of Inkling's K8V4 + H128-V4 KV cache codec
//! and decode attention, mirroring `kernels/inkling/inkling_k8v4.cuh`.

use super::{f16_to_f64, f64_to_f16};

/// `1 / sqrt(128)` matching `INK_KVQ_H128_SCALE`.
pub const H128_SCALE: f64 = 0.088_388_347_648_318_45;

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

/// Quantize one 128-dim K row into symmetric per-64-group int8 + 2 fp16 scales.
pub fn k8v4_quant_k(k: &[f32]) -> ([i8; 128], [u16; 2]) {
    assert_eq!(k.len(), 128);
    let mut q = [0i8; 128];
    let mut meta = [0u16; 2];
    for g in 0..2 {
        let base = g * 64;
        let mut mx = 0.0f64;
        for d in 0..64 {
            mx = mx.max(f64::from(k[base + d]).abs());
        }
        let ksc_h = f64_to_f16(mx / 127.0);
        let ksc = f16_to_f64(ksc_h);
        let den = if ksc == 0.0 { 1.0 } else { ksc };
        meta[g] = ksc_h;
        for d in 0..64 {
            let v = (f64::from(k[base + d]) / den).round_ties_even();
            q[base + d] = v.clamp(-127.0, 127.0) as i8;
        }
    }
    (q, meta)
}

/// Rotate one 128-dim V row by H128 and quantize into packed per-64-group
/// uint4 nibbles + 4 fp16 meta values `[vsc0, vmn0, vsc1, vmn1]`.
pub fn k8v4_quant_v(v: &[f32]) -> ([u8; 64], [u16; 4]) {
    assert_eq!(v.len(), 128);
    let v64: Vec<f64> = v.iter().map(|&x| f64::from(x)).collect();
    let vr = had128(&v64);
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

/// Dequantize one K8V4 V row in the H128-rotated domain (no inverse transform).
fn k8v4_dequant_v_rot(v: &[u8; 64], meta: &[u16; 4]) -> [f64; 128] {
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

/// Dequantize one K8V4 V row back to the original (unrotated) domain.
pub fn k8v4_dequant_v(v: &[u8; 64], meta: &[u16; 4]) -> [f64; 128] {
    let rot = k8v4_dequant_v_rot(v, meta);
    let unrot = had128(&rot);
    let mut out = [0.0f64; 128];
    out.copy_from_slice(&unrot);
    out
}

/// FP64 reference for K8V4 decode attention over a head-major KV ring:
///   - `kq`:   `[hkv][cap][128]` signed int8
///   - `vq`:   `[hkv][cap][64]`  packed uint4 nibbles
///   - `meta`: `[hkv][cap][6]`   fp16 `[ksc0, ksc1, vsc0, vmn0, vsc1, vmn1]`
///
/// When `kv_cap > 0`, physical row for logical step `j` is `(row0 + j) % kv_cap`.
/// When `kv_cap == 0`, the cache is compact with `cap = n_kv` and row `row0 + j`.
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
        let mut scores = vec![0.0f64; n_kv];
        let mut mx = msink;
        for j in 0..n_kv {
            let r = if kv_cap > 0 {
                (row0 + j) % kv_cap
            } else {
                row0 + j
            };
            let k_off = (hk * cap + r) * HD;
            let m_off = (hk * cap + r) * 6;
            let k_row: &[i8; 128] = kq[k_off..k_off + HD].try_into().unwrap();
            let k_meta: [u16; 2] = [meta[m_off], meta[m_off + 1]];
            let kd = k8v4_dequant_k(k_row, &k_meta);
            let mut dot = 0.0f64;
            for d in 0..HD {
                dot += f64::from(q[h * HD + d]) * kd[d];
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
            let r = if kv_cap > 0 {
                (row0 + j) % kv_cap
            } else {
                row0 + j
            };
            let v_off = (hk * cap + r) * 64;
            let m_off = (hk * cap + r) * 6;
            let v_row: &[u8; 64] = vq[v_off..v_off + 64].try_into().unwrap();
            let v_meta: [u16; 4] = [
                meta[m_off + 2],
                meta[m_off + 3],
                meta[m_off + 4],
                meta[m_off + 5],
            ];
            let vd = k8v4_dequant_v_rot(v_row, &v_meta);
            for d in 0..HD {
                acc[d] += scores[j] * vd[d];
            }
        }
        for v in &mut acc {
            *v /= den;
        }
        let rot_out = had128(&acc);
        for d in 0..HD {
            out[h * HD + d] = rot_out[d] as f32;
        }
    }
    out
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
}
