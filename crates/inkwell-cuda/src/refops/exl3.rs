// ---- EXL3 mul1 trellis reference (ported from Inkwell's gold_exl3 oracle) ----

/// fp16 bits -> exact f64 value.
#[must_use]
pub fn f16_to_f64(b: u16) -> f64 {
    let s = f64::from((b >> 15) & 1);
    let e = i32::from((b >> 10) & 31);
    let m = f64::from(b & 1023);
    if e == 0 {
        return if m == 0.0 {
            0.0
        } else {
            (1.0 - 2.0 * s) * (m / 1024.0) * 2.0f64.powi(-14)
        };
    }
    if e == 31 {
        // NaN (m != 0) stays NaN, not infinity: `__half2float` preserves it
        return if m == 0.0 { f64::INFINITY } else { f64::NAN };
    }
    (1.0 - 2.0 * s) * (1.0 + m / 1024.0) * 2.0f64.powi(e - 15)
}

/// f64 -> fp16 bits, round-to-nearest-even, matching `__float2half_rn` bit
/// for bit: ties and subnormals to even, overflow to +-inf, every NaN to the
/// device's canonical 0x7fff.
#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation, reason = "rounding a checked-magnitude f64 into fp16 bits")]
#[must_use]
pub fn f64_to_f16(v: f64) -> u16 {
    if v.is_nan() {
        return 0x7fff;
    }
    if v == 0.0 {
        return if v.is_sign_negative() { 0x8000 } else { 0 };
    }
    let sign = if v < 0.0 { 0x8000u16 } else { 0 };
    let mut a = v.abs();
    if a >= 65520.0 {
        // 65520 is the RNE overflow midpoint between 65504 and inf
        return sign | 0x7c00;
    }
    if a >= 65504.0 {
        return sign | 0x7bff;
    }
    let mut e = 0i32;
    while a >= 2.0 {
        a /= 2.0;
        e += 1;
    }
    while a < 1.0 {
        a *= 2.0;
        e -= 1;
    }
    if e > 15 {
        return sign | 0x7bff;
    }
    // round-half-to-even, matching `__float2half_rn` bit for bit
    #[allow(clippy::float_cmp, reason = "exact tie detection is the point of RNE")]
    let rne = |x: f64| -> u32 {
        let fl = x.floor();
        let frac = x - fl;
        let up = frac > 0.5 || (frac == 0.5 && (fl as u64) % 2 == 1);
        (if up { fl + 1.0 } else { fl }) as u32
    };
    if e >= -14 {
        let m = rne((a - 1.0) * 1024.0);
        let mut mi = m;
        let mut ee = e;
        if mi == 1024 {
            mi = 0;
            ee += 1;
            if ee > 15 {
                return sign | 0x7bff;
            }
        }
        return sign | ((u16::try_from(ee + 15).unwrap_or(0) & 0x1f) << 10) | (mi as u16 & 0x3ff);
    }
    // subnormal: quantize `a * 2^e` to the 2^-24 grid with ties to even (a
    // is the normalized [1, 2) mantissa). A rounded 1024 carries into the
    // smallest normal, which `sign | 0x0400` encodes.
    let m = rne(a * 2.0f64.powi(e + 24));
    sign | (m as u16)
}

/// The stock `ExLlamaV3` `mul1` weight decode: `w16 -> f16(f16(1024 +
/// bytesum(w * M)) * KINV + KOFF)`, exact in f64 up to the two fp16
/// roundings (`KINV` is fp16 `0x1eee`, `KOFF` is `1024*KINV + fp16(0xc931)`).
#[must_use]
pub fn exl3_dec_mul1(w: u32) -> f64 {
    let x = w.wrapping_mul(0x83DC_D12D);
    let bsum = (x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + ((x >> 24) & 0xff);
    let h = f16_to_f64((0x6400u32.wrapping_add(bsum)) as u16);
    f16_to_f64(f64_to_f16(h.mul_add(f16_to_f64(0x1eee), f16_to_f64(0xc931))))
}

/// Per-window ring widths: ka bits, plus one extra bit on odd windows when
/// `halfk` (the K+0.5 rates).
#[allow(clippy::fn_params_excessive_bools, reason = "mirrors the format's half-bit flag")]
#[must_use]
pub fn exl3_step_widths(ka: usize, halfk: bool) -> Vec<usize> {
    (0..256)
        .map(|i| ka + usize::from(halfk && (0xAAAAusize >> (i & 15)) & 1 == 1))
        .collect()
}

/// Ring position i = 8t + j of a tile maps to weight (row r, col c) with
/// r = (t%4)*2 + (j&1) + ((j&2) ? 8 : 0), c = t/4 + ((j&4) ? 8 : 0).
#[must_use]
pub fn exl3_tile_perm() -> [usize; 256] {
    let mut p = [0usize; 256];
    for t in 0..32usize {
        for j in 0..8usize {
            let r = (t % 4) * 2 + (j & 1) + if j & 2 > 0 { 8 } else { 0 };
            let c = t / 4 + if j & 4 > 0 { 8 } else { 0 };
            p[t * 8 + j] = r * 16 + c;
        }
    }
    p
}

/// Unpack one tile's ring bits (MSB-first per u32 word, little-endian u16
/// pairs) into the 256 window values in ring order.
#[allow(clippy::fn_params_excessive_bools, reason = "mirrors the format's half-bit flag")]
#[must_use]
pub fn exl3_unpack_tile(words16: &[u16], ka: usize, halfk: bool) -> Vec<u16> {
    let widths = exl3_step_widths(ka, halfk);
    let ring_bits: usize = widths.iter().sum();
    let nwords = ring_bits / 32;
    let mut bits = vec![0u8; ring_bits];
    for (j, bits_j) in bits.chunks_mut(32).enumerate().take(nwords) {
        let w = u32::from(words16[2 * j]) | (u32::from(words16[2 * j + 1]) << 16);
        for (b, bit) in bits_j.iter_mut().enumerate() {
            *bit = u8::from((w >> (31 - b)) & 1 == 1);
        }
    }
    let starts: Vec<usize> = widths.iter().scan(0, |acc, &x| {
        *acc += x;
        Some(*acc)
    }).collect();
    (0..256)
        .map(|i| {
            let mut v = 0u16;
            for b in 0..16usize {
                // starts[i] may be below 16 for the first windows; the ring is
                // circular, hence the +ring_bits before the modulo.
                v |= u16::from(bits[(starts[i] + b + ring_bits - 16) % ring_bits]) << (15 - b);
            }
            v
        })
        .collect()
}

/// Ring words per tile for the reference side.
#[allow(clippy::fn_params_excessive_bools, reason = "mirrors the format's half-bit flag")]
#[must_use]
pub fn exl3_words_of(ka: usize, halfk: bool) -> usize {
    (if halfk { 256 * ka + 128 } else { 256 * ka }) / 32
}

/// f64 Hadamard input stage: `xh = H128 * (suh .* x) / sqrt(128)`, block-wise
/// with zero padding for a k that is not a multiple of 128 (the kernel's
/// guards zero-fill identically).
#[must_use]
pub fn exl3_had_in_ref(x: &[f32], suh: &[u16], k: usize) -> Vec<f64> {
    assert_eq!(x.len(), k);
    assert_eq!(suh.len(), k);
    let mut out = vec![0f64; k];
    let mut block = [0f64; 128];
    for blk in 0..k.div_ceil(128) {
        let lo = blk * 128;
        let hi = (lo + 128).min(k);
        for (i, b) in block.iter_mut().enumerate() {
            *b = if lo + i < hi {
                f64::from(x[lo + i]) * f16_to_f64(suh[lo + i])
            } else {
                0.0
            };
        }
        had128_f64(&mut block);
        for (i, b) in block.iter().enumerate() {
            if lo + i < hi {
                out[lo + i] = b * (1.0 / 128f64.sqrt());
            }
        }
    }
    out
}

fn had128_f64(v: &mut [f64; 128]) {
    // Double-buffered like the kernel's __syncthreads generations: every pass
    // must read only the previous generation's values.
    let mut s = 1usize;
    let mut tmp = [0f64; 128];
    while s < 128 {
        for (t, o) in tmp.iter_mut().enumerate() {
            *o = if t & s != 0 { v[t - s] - v[t] } else { v[t] + v[t + s] };
        }
        v.copy_from_slice(&tmp);
        s <<= 1;
    }
}

/// f64 GEMV core. With `affine_exact` (the production kernel's algebra) the
/// tile decode stops at the byte sum and the epilogue applies
/// `KINV * sum(xh * bs) + KOFF * sum(xh)` — no per-weight fp16 rounding. With
/// `affine_exact == false` every weight is first rounded to fp16
/// (`dec_mul1`), the format-faithful `ExLlamaV3` decode the gold oracle uses;
/// the gap between the two is the kernel's documented <= 60 dB deviation.
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools, reason = "oracle mirrors the kernel signature and the exactness switch")]
#[must_use]
pub fn exl3_gemv_ref(
    trel: &[u16],
    tk: usize,
    tn: usize,
    ka: usize,
    halfk: bool,
    xh: &[f64],
    affine_exact: bool,
) -> Vec<f64> {
    let u16pt = exl3_words_of(ka, halfk) * 2;
    assert_eq!(trel.len(), tk * tn * u16pt);
    assert_eq!(xh.len(), tk * 16);
    let perm = exl3_tile_perm();
    let kinv = f16_to_f64(0x1eee);
    let koff = 1024.0 * kinv + f16_to_f64(0xc931);
    let mut sx = 0f64;
    for &v in xh {
        sx += v;
    }
    let mut t = vec![0f64; tn * 16];
    for tile in 0..tk * tn {
        let row_tile = tile / tn;
        let col_tile = tile % tn;
        let tile_words = exl3_unpack_tile(&trel[tile * u16pt..(tile + 1) * u16pt], ka, halfk);
        for (idx, &wv) in tile_words.iter().enumerate() {
            let el = perm[idx];
            let (r, c) = (el / 16, el % 16);
            let prod = if affine_exact {
                bytesum_ref(wv)
            } else {
                exl3_dec_mul1(u32::from(wv))
            };
            t[col_tile * 16 + c] += xh[row_tile * 16 + r] * prod;
        }
    }
    if affine_exact {
        for v in &mut t {
            *v = kinv * *v + koff * sx;
        }
    }
    t
}

/// f64 byte sum of `w16 * 0x83DC_D12D` (the pre-affine decode value).
#[must_use]
pub fn bytesum_ref(w16: u16) -> f64 {
    let x = u32::from(w16).wrapping_mul(0x83DC_D12D);
    f64::from((x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + ((x >> 24) & 0xff))
}

/// f64 Hadamard output stage: `y = svh .* (H128 * t) / sqrt(128)`, block-wise
/// with zero padding for an n that is not a multiple of 128.
#[must_use]
pub fn exl3_had_out_ref(t: &[f64], svh: &[u16], n: usize) -> Vec<f32> {
    assert_eq!(t.len(), n);
    assert_eq!(svh.len(), n);
    let mut out = vec![0f32; n];
    let mut block = [0f64; 128];
    for blk in 0..n.div_ceil(128) {
        let lo = blk * 128;
        let hi = (lo + 128).min(n);
        for (i, b) in block.iter_mut().enumerate() {
            *b = if lo + i < hi { t[lo + i] } else { 0.0 };
        }
        had128_f64(&mut block);
        for (i, b) in block.iter().enumerate() {
            if lo + i < hi {
                out[lo + i] = (b * (1.0 / 128f64.sqrt()) * f16_to_f64(svh[lo + i])) as f32;
            }
        }
    }
    out
}

/// Full-chain f64 reference for one mul1 GEMV: `y = svh .* (H128 * (xh @
/// dec(W))) / sqrt(128)` with `xh = H128 * (suh .* x) / sqrt(128)` — the math
/// the `had_in -> gemv -> had_out` chain computes (Inkwell `gold_exl3` oracle,
/// restructured to avoid materializing W). See [`exl3_gemv_ref`] for the
/// `affine_exact` contract.
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools, reason = "oracle mirrors the kernel signature and the exactness switch")]
#[must_use]
pub fn exl3_mul1_reference(
    trel: &[u16],
    tk: usize,
    tn: usize,
    ka: usize,
    halfk: bool,
    x: &[f32],
    suh: &[u16],
    svh: &[u16],
    affine_exact: bool,
) -> Vec<f32> {
    let k = tk * 16;
    let n = tn * 16;
    assert_eq!(x.len(), k);
    assert_eq!(suh.len(), k);
    assert_eq!(svh.len(), n);
    let xh = exl3_had_in_ref(x, suh, k);
    let t = exl3_gemv_ref(trel, tk, tn, ka, halfk, &xh, affine_exact);
    exl3_had_out_ref(&t, svh, n)
}
