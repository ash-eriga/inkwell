#[cfg(target_arch = "x86_64")]
use super::argmax_avx512;



/// Index of the maximum; ties keep the first (leftmost) index.
pub(super) fn argmax(logits: &[f32]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if logits.len() >= 4096
        && std::arch::is_x86_feature_detected!("avx512f")
    {
        // SAFETY: AVX-512F is available and a full block fits.
        return unsafe { argmax_avx512(logits) };
    }
    #[cfg(target_arch = "x86_64")]
    if logits.len() >= 4096 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available and a full block fits.
        return unsafe { argmax_block_avx2(logits) };
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() && logits.len() >= 8 {
        // SAFETY: AVX2 is present (checked above).
        return unsafe { argmax_avx2(logits) };
    }
    #[cfg(target_arch = "x86_64")]
    if logits.len() >= 32 {
        // SAFETY: SSE2 is baseline on x86-64.
        return unsafe { argmax_block_sse2(logits) };
    }
    argmax_scalar(logits)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::wildcard_imports, clippy::needless_range_loop, clippy::float_cmp)]
pub(super) unsafe fn argmax_block_avx2(logits: &[f32]) -> usize {
    use core::arch::x86_64::*;
    const BLOCK: usize = 4096;
    let mut best = f32::NEG_INFINITY;
    let mut block_id = 0;
    for (b, xs) in logits.chunks(BLOCK).enumerate() {
        let mut acc = [_mm256_set1_ps(f32::NEG_INFINITY); 8];
        for i in (0..xs.len() / 64 * 64).step_by(64) {
            for j in 0..8 {
                // SAFETY: this is a full block.
                let x = unsafe { _mm256_loadu_ps(xs.as_ptr().add(i + j * 8)) };
                acc[j] = _mm256_max_ps(x, acc[j]);
            }
        }
        for j in 0..4 { acc[j] = _mm256_max_ps(acc[j], acc[j+4]); }
        let v = _mm256_max_ps(_mm256_max_ps(acc[0], acc[1]), _mm256_max_ps(acc[2], acc[3]));
        let v = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let v = _mm_max_ps(v, _mm_movehl_ps(v, v));
        let v = _mm_cvtss_f32(_mm_max_ss(v, _mm_shuffle_ps::<0x55>(v, v)));
        let mut v = v;
        for &x in &xs[xs.len() / 64 * 64..] {
            if x > v { v = x; }
        }
        if v > best { (best, block_id) = (v, b); }
    }
    if best == f32::NEG_INFINITY { return 0; }
    let start = block_id * BLOCK;
    let target = _mm256_set1_ps(best);
    let end = (start + BLOCK).min(logits.len());
    let vector_end = (end - start) / 8 * 8;
    for j in (0..vector_end).step_by(8) {
        // SAFETY: the winning block is a full block.
        let v = unsafe { _mm256_loadu_ps(logits.as_ptr().add(start + j)) };
        let mask = _mm256_movemask_ps(_mm256_cmp_ps(v, target, _CMP_EQ_OQ));
        if mask != 0 { return start + j + mask.trailing_zeros() as usize; }
    }
    logits[start + vector_end..end].iter().position(|&v| v == best)
        .map_or(0, |i| start + vector_end + i)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[allow(clippy::wildcard_imports, clippy::needless_range_loop, clippy::float_cmp)]
pub(super) unsafe fn argmax_block_sse2(logits: &[f32]) -> usize {
    use core::arch::x86_64::*;
    const BLOCK: usize = 4096;
    let mut best = f32::NEG_INFINITY;
    let mut block_id = 0;
    for (b, xs) in logits.chunks(BLOCK).enumerate() {
        let mut acc = [_mm_set1_ps(f32::NEG_INFINITY); 8];
        for i in (0..xs.len() / 32 * 32).step_by(32) {
            for j in 0..8 {
                // SAFETY: this is a full block.
                let x = unsafe { _mm_loadu_ps(xs.as_ptr().add(i + j * 4)) };
                acc[j] = _mm_max_ps(x, acc[j]);
            }
        }
        for j in 0..4 { acc[j] = _mm_max_ps(acc[j], acc[j+4]); }
        let v = _mm_max_ps(_mm_max_ps(acc[0], acc[1]), _mm_max_ps(acc[2], acc[3]));
        let v = _mm_max_ps(v, _mm_movehl_ps(v, v));
        let v = _mm_cvtss_f32(_mm_max_ss(v, _mm_shuffle_ps::<0x55>(v, v)));
        let mut v = v;
        for &x in &xs[xs.len() / 32 * 32..] {
            if x > v { v = x; }
        }
        if v > best { (best, block_id) = (v, b); }
    }
    if best == f32::NEG_INFINITY { return 0; }
    let start = block_id * BLOCK;
    let target = _mm_set1_ps(best);
    let end = (start + BLOCK).min(logits.len());
    let vector_end = (end - start) / 4 * 4;
    for j in (0..vector_end).step_by(4) {
        // SAFETY: the winning block is a full block.
        let v = unsafe { _mm_loadu_ps(logits.as_ptr().add(start + j)) };
        let mask = _mm_movemask_ps(_mm_cmpeq_ps(v, target));
        if mask != 0 { return start + j + mask.trailing_zeros() as usize; }
    }
    logits[start + vector_end..end].iter().position(|&v| v == best)
        .map_or(0, |i| start + vector_end + i)
}

pub(super) fn argmax_scalar(logits: &[f32]) -> usize {
    let mut bi = 0usize;
    let mut bv = logits[0];
    // Unrolled in pairs so the two compares issue independently.
    let mut i = 1usize;
    while i + 1 < logits.len() {
        if logits[i] > bv {
            bi = i;
            bv = logits[i];
        }
        if logits[i + 1] > bv {
            bi = i + 1;
            bv = logits[i + 1];
        }
        i += 2;
    }
    if i < logits.len() && logits[i] > bv {
        bi = i;
    }
    bi
}

/// First index of the maximum over the finite logits only.
pub(super) fn argmax_finite(logits: &[f32]) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (i, &l) in logits.iter().enumerate() {
        if l.is_finite() && best.is_none_or(|(_, bv)| l > bv) {
            best = Some((i, l));
        }
    }
    best.map(|(i, _)| i)
}

/// Maximum of the finite logits, or `None` when none is finite.
pub(super) fn finite_max(logits: &[f32]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    let best = if avx2_fma() {
        // SAFETY: AVX2 is present (checked above).
        unsafe { finite_max_avx2(logits) }
    } else {
        finite_max_scalar(logits)
    };
    #[cfg(not(target_arch = "x86_64"))]
    let best = finite_max_scalar(logits);
    (best > f32::NEG_INFINITY).then_some(best)
}

pub(super) fn finite_max_scalar(logits: &[f32]) -> f32 {
    let mut best = f32::NEG_INFINITY;
    for &l in logits {
        let v = if l.is_finite() { l } else { f32::NEG_INFINITY };
        best = best.max(v);
    }
    best
}

/// `log2(e)`, and the high/low split of `ln(2)` for the range reduction.
pub(super) const EXP_LOG2E: f32 = std::f32::consts::LOG2_E;
pub(super) const EXP_LN2_HI: f32 = 0.693_145_75;
pub(super) const EXP_LN2_LO: f32 = 1.428_606_8e-6;
/// Below this exponent `exp(x)` is under f32's smallest normal.
pub(super) const EXP_MIN: f32 = -88.0;
/// Above this exponent `exp(x)` overflows f32.
pub(super) const EXP_MAX: f32 = 88.7;
/// `1.5 * 2**23`: adding and subtracting it rounds to the nearest integer.
pub(super) const EXP_MAGIC: f32 = 12_582_912.0;
/// `1/2!` .. `1/7!` of the `exp(r)` polynomial on `|r| <= ln(2)/2`.
pub(super) const EXP_C1: f32 = 0.5;
pub(super) const EXP_C2: f32 = 0.166_666_67;
pub(super) const EXP_C3: f32 = 0.041_666_668;
pub(super) const EXP_C4: f32 = 0.008_333_334;
pub(super) const EXP_C5: f32 = 0.001_388_888_9;
pub(super) const EXP_C6: f32 = 0.000_198_412_7;
pub(super) const EXP_C7: f32 = 0.000_024_801_588;

/// `exp(x)` to within 1e-6 relative, without a libm call: range reduction to
/// `k = round(x * log2 e)`, a degree-8 odd-tail polynomial, and an exact
/// `2**k` read out of the IEEE exponent field. Call sites feed `x <= 0`.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    reason = "the clamps pin k to -128..=128; x/k/r/p/y are the standard range-reduction symbols"
)]
pub(super) fn exp_fast(x: f32) -> f32 {
    if x < EXP_MIN {
        return 0.0;
    }
    if x > EXP_MAX {
        return f32::INFINITY;
    }
    let k = x * EXP_LOG2E + EXP_MAGIC - EXP_MAGIC;
    let mut r = x - k * EXP_LN2_HI;
    r -= k * EXP_LN2_LO;
    let mut p = EXP_C7;
    p = p * r + EXP_C6;
    p = p * r + EXP_C5;
    p = p * r + EXP_C4;
    p = p * r + EXP_C3;
    p = p * r + EXP_C2;
    p = p * r + EXP_C1;
    let y = (p * r + 1.0) * r + 1.0;
    let scale = f32::from_bits(((k as i32 + 127) << 23) as u32);
    y * scale
}

/// AVX2 plus FMA: the vector exponential needs both, since its polynomial is
/// a chain of fused multiply-adds.
#[cfg(target_arch = "x86_64")]
pub(super) fn avx2_fma() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    })
}

/// Lanes that are finite (neither `NaN`, `+inf`, nor `-inf`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) fn finite_lanes(v: core::arch::x86_64::__m256) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::{_mm256_andnot_ps, _mm256_cmp_ps, _mm256_set1_ps, _CMP_LE_OQ};
    let abs_v = _mm256_andnot_ps(_mm256_set1_ps(-0.0), v);
    _mm256_cmp_ps(abs_v, _mm256_set1_ps(f32::MAX), _CMP_LE_OQ)
}

/// Eight-wide [`argmax_scalar`]. Each lane keeps the first strict maximum on
/// its strided subsequence; the reduction breaks equal values by lower index.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[expect(
    clippy::cast_sign_loss,
    reason = "lane indices are built from 0 and 8-strides"
)]
unsafe fn argmax_avx2(logits: &[f32]) -> usize {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_blendv_epi8, _mm256_blendv_ps, _mm256_castps_si256, _mm256_cmp_ps,
        _mm256_loadu_ps, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setr_epi32, _mm256_storeu_ps,
        _mm256_storeu_si256, _CMP_GT_OQ, _CMP_UNORD_Q,
    };
    // SAFETY: `len >= 8`, so the first eight lanes are in bounds.
    let mut best_vals = unsafe { _mm256_loadu_ps(logits.as_ptr()) };
    // A NaN in a lane's first slot is vacant (-inf), not a value.
    let unord = _mm256_cmp_ps(best_vals, best_vals, _CMP_UNORD_Q);
    best_vals = _mm256_blendv_ps(best_vals, _mm256_set1_ps(f32::NEG_INFINITY), unord);
    let step = _mm256_set1_epi32(8);
    let mut cur_idx = _mm256_add_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), step);
    let mut best_idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let mut i = 8usize;
    while i + 8 <= logits.len() {
        // SAFETY: `i + 8 <= len`, so the eight lanes are in bounds.
        let v = unsafe { _mm256_loadu_ps(logits.as_ptr().add(i)) };
        let mask = _mm256_cmp_ps(v, best_vals, _CMP_GT_OQ);
        best_vals = _mm256_blendv_ps(best_vals, v, mask);
        best_idx = _mm256_blendv_epi8(best_idx, cur_idx, _mm256_castps_si256(mask));
        cur_idx = _mm256_add_epi32(cur_idx, step);
        i += 8;
    }
    let mut vals = [0f32; 8];
    let mut idxs = [0i32; 8];
    // SAFETY: both arrays hold exactly the eight lanes.
    unsafe {
        _mm256_storeu_ps(vals.as_mut_ptr(), best_vals);
        _mm256_storeu_si256(idxs.as_mut_ptr().cast(), best_idx);
    }
    let mut bi = idxs[0] as usize;
    let mut bv = vals[0];
    for lane in 1..8 {
        let (v, x) = (vals[lane], idxs[lane] as usize);
        // Exact bit equality: equal values break the tie by lower index.
        #[expect(clippy::float_cmp, reason = "exact tie identity, not approximation")]
        if v > bv || (v == bv && x < bi) {
            bv = v;
            bi = x;
        }
    }
    while i < logits.len() {
        if logits[i] > bv {
            bv = logits[i];
            bi = i;
        }
        i += 1;
    }
    bi
}

/// Eight-wide [`finite_max_scalar`]: non-finite lanes blend to `-inf`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn finite_max_avx2(logits: &[f32]) -> f32 {
    use core::arch::x86_64::{
        _mm256_blendv_ps, _mm256_loadu_ps, _mm256_max_ps, _mm256_set1_ps, _mm256_storeu_ps,
    };
    let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut acc = neg_inf;
    let mut i = 0usize;
    while i + 8 <= logits.len() {
        // SAFETY: `i + 8 <= len`, so the eight lanes are in bounds.
        let v = unsafe { _mm256_loadu_ps(logits.as_ptr().add(i)) };
        acc = _mm256_max_ps(acc, _mm256_blendv_ps(neg_inf, v, finite_lanes(v)));
        i += 8;
    }
    let mut lanes = [0f32; 8];
    // SAFETY: `lanes` holds exactly the eight lanes of the accumulator.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
    let mut best = f32::NEG_INFINITY;
    for &v in &lanes {
        best = best.max(v);
    }
    while i < logits.len() {
        let l = logits[i];
        best = best.max(if l.is_finite() { l } else { f32::NEG_INFINITY });
        i += 1;
    }
    best
}
