//! f64 host reference implementations for the parity suite. Every device
//! kernel gets one; the suite gates cosine >= 0.99999, SQNR >= 60 dB and
//! entry-wise finiteness agreement on real geometry, tail shapes, and extreme
//! inputs (DESIGN §6). Deterministic LCG inputs keep runs reproducible.

// Reference math deliberately narrows f64 accumulations to f32 outputs and
// converts raw u32 state to floats: the rounding under test is the kernel's,
// and the asserts are the documented contract of every function here.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_lossless,
    clippy::must_use_candidate,
    clippy::missing_panics_doc
)]

/// LCG-based deterministic data so tests and benchmarks are reproducible.
/// Values lie in `[-1, 1)`.
#[must_use]
pub fn lcg_f32(seed: u64, n: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(14_426_950_408_888_963_407);
        let u = ((state >> 33) as u32) as f32 / (u32::MAX as f32 / 2.0);
        out.push(u - 1.0);
    }
    out
}

/// f64 rmsnorm: `x / sqrt(mean(x^2) + eps) * w`, accumulation in ascending
/// index order in f64, scaled product rounded once to f32.
pub fn rmsnorm(x: &[f32], w: &[f32], rows: usize, n: usize, eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), rows * n);
    assert_eq!(w.len(), n);
    let mut y = vec![0f32; rows * n];
    for r in 0..rows {
        let xr = &x[r * n..(r + 1) * n];
        let mut acc = 0f64;
        for v in xr {
            acc += f64::from(*v) * f64::from(*v);
        }
        let inv = 1.0 / (acc / n as f64 + f64::from(eps)).sqrt();
        for (i, o) in y[r * n..(r + 1) * n].iter_mut().enumerate() {
            *o = ((f64::from(xr[i]) * inv) as f32) * w[i];
        }
    }
    y
}

/// f64 reference for `z = x + y`, computed in f64 and rounded once.
pub fn add(x: &[f32], y: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), y.len());
    x.iter()
        .zip(y.iter())
        .map(|(&a, &b)| (f64::from(a) + f64::from(b)) as f32)
        .collect()
}

/// f64 reference for `z = silu(x) * y` with `silu(v) = v / (1 + exp(-v))`.
/// The exp runs in f64: the kernel's f32 `expf` is the rounding under test,
/// not the reference's.
pub fn silu_mul(x: &[f32], y: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), y.len());
    x.iter()
        .zip(y.iter())
        .map(|(&g, &u)| {
            let g = f64::from(g);
            let s = g / (1.0 + (-g).exp());
            (s as f32) * u
        })
        .collect()
}

/// f64 reference for partial `RoPE`: pairs `(a, b)` at position `p` rotate by
/// `theta = p * base^(-2*i/n_rot)`; trig in f64, rounded once to f32.
/// `dim` is `2 * n_rot` here (the kernel's passthrough tail is a copy).
pub fn rope_partial(x: &[f32], rows: usize, n_rot: usize, base: f32, pos_offset: u64) -> Vec<f32> {
    let dim = 2 * n_rot;
    assert_eq!(x.len(), rows * dim);
    let mut out = x.to_vec();
    for r in 0..rows {
        let pos = pos_offset + r as u64;
        for i in 0..n_rot {
            let inv_freq = (base as f64).powf(-(2.0 * i as f64) / n_rot as f64);
            let theta = pos as f64 * inv_freq;
            let (cos_t, sin_t) = (theta.cos(), theta.sin());
            let re = f64::from(x[r * dim + 2 * i]);
            let im = f64::from(x[r * dim + 2 * i + 1]);
            out[r * dim + 2 * i] = (re * cos_t - im * sin_t) as f32;
            out[r * dim + 2 * i + 1] = (re * sin_t + im * cos_t) as f32;
        }
    }
    out
}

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

// Submodule refops for the P2/P3 ported kernel groups (Inkling / Qwen4).
#[path = "refops/inkling.rs"]
pub mod inkling;
#[path = "refops/qwen4.rs"]
pub mod qwen4;
