//! Candidate selection for `top_k == 0` when `min_p > 0` or `top_p < 1`.
//!
//! Concentrated distributions take a linear fast path: `min_p > 0` collects
//! survivors in one SIMD pass and sorts only those, and `top_p < 1` grows
//! bounded top-k blocks until the nucleus mass is covered. The worst case
//! stays `O(V log V)`: near-flat logits either keep most of the vocabulary in
//! the nucleus or fall back to a full collect and sort.

use super::distribution::{apply_thresholds, softmax_weights};
use super::full::exp_sum;
use super::scratch::{key_logit, pack, SamplerScratch};
use super::simd::{argmax, argmax_finite, exp_fast, finite_max, EXP_MIN};
#[cfg(target_arch = "x86_64")]
use super::simd::finite_lanes;

/// Initial bounded top-k block size for nucleus selection when `min_p == 0`.
const INIT_BLOCK: usize = 256;

/// Growth factor between bounded top-k blocks when cumulative mass is still below `top_p * Z`.
const BLOCK_GROWTH: usize = 4;

/// Populate `scratch.cand` with post-threshold `(id, weight)` pairs for `top_k == 0`
/// and at least one active threshold (`top_p < 1` or `min_p > 0`).
#[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
pub(super) fn weights_top_k_zero(
    logits: &[f32],
    inv_t: f32,
    top_p: f32,
    min_p: f32,
    scratch: &mut SamplerScratch,
) {
    scratch.cand.clear();
    if top_p <= 0.0 {
        let i = {
            let candidate = argmax(logits);
            if logits[candidate].is_finite() {
                candidate
            } else {
                let Some(finite) = argmax_finite(logits) else {
                    return;
                };
                finite
            }
        };
        // Match `pack`: on a signed-zero tie, `+0.0` beats `-0.0`.
        let i = if logits[i].to_bits() == (-0.0_f32).to_bits() {
            logits
                .iter()
                .position(|&l| l.to_bits() == 0.0_f32.to_bits())
                .unwrap_or(i)
        } else {
            i
        };
        scratch.cand.push((i as u32, 1.0));
        return;
    }

    let Some(max) = finite_max(logits) else {
        return;
    };

    if min_p > 0.0 {
        let cutoff = min_p_logit_cutoff(max, inv_t, min_p);
        collect_ge_cutoff(logits, cutoff, &mut scratch.heap);
        scratch.heap.sort_unstable();
        materialize_cand(scratch);
        let sum = if top_p < 1.0 {
            exp_sum(logits, max, inv_t)
        } else {
            f32::INFINITY
        };
        let _ = softmax_weights(&mut scratch.cand, max, inv_t);
        apply_thresholds(&mut scratch.cand, sum, top_p, min_p);
    } else {
        let sum = exp_sum(logits, max, inv_t);
        let target = if sum.is_nan() { 0.0 } else { top_p * sum };
        select_nucleus_blocks(logits, max, inv_t, target, scratch);
        apply_thresholds(&mut scratch.cand, sum, top_p, 0.0);
    }
}

/// Select top candidates in growing blocks (`256`, `1024`, `4096`, ...) until
/// their cumulative softmax mass reaches `target` (or all finite tokens are kept).
/// On exit, `scratch.cand` holds `(id, weight)` in descending-logit, ascending-id order.
///
/// Each block is an `O(V)` scan plus a sort of the kept `k`, so a flat
/// distribution whose nucleus spans most of the vocabulary costs
/// `O(V log V)` via the full collect-and-sort fallback.
#[expect(clippy::cast_precision_loss, reason = "performance estimate only")]
fn select_nucleus_blocks(
    logits: &[f32],
    max: f32,
    inv_t: f32,
    target: f32,
    scratch: &mut SamplerScratch,
) {
    let n = logits.len();
    let mut block = INIT_BLOCK;
    loop {
        let k = block.min(n);
        if k == n {
            collect_finite_sorted(logits, &mut scratch.heap);
            materialize_cand(scratch);
            let _ = softmax_weights(&mut scratch.cand, max, inv_t);
            return;
        }
        let _ = scratch.top_k_pass(logits, k);
        let exhausted = scratch.cand.len() < k;
        let mut acc = 0.0_f32;
        for c in &mut scratch.cand {
            c.1 = exp_fast((c.1 - max) * inv_t);
            acc += c.1;
        }
        if exhausted || acc >= target {
            return;
        }
        // Extrapolate how many top candidates the remaining mass takes at the
        // current average weight. Once that is a large share of the vocabulary
        // the nucleus is flat, so skip the intermediate blocks and take the
        // single full collect-and-sort fallback instead.
        let estimated = (k as f64) * f64::from(target) / f64::from(acc);
        block = if estimated >= 0.5 * (n as f64) {
            n
        } else {
            block.saturating_mul(BLOCK_GROWTH)
        };
    }
}

/// Safe lower bound in logit space such that every finite logit `l` satisfying
/// `exp_fast((l - max) * inv_t) >= min_p.min(1.0)` also satisfies `l >= cutoff`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "intentional f64 -> f32 floor"
)]
pub(super) fn min_p_logit_cutoff(max: f32, inv_t: f32, min_p: f32) -> f32 {
    let m = min_p.min(1.0);
    // Margin covers exp_fast's <1e-5 relative error and f32 rounding in
    // (l - max) * inv_t. Floored just under EXP_MIN because exp_fast returns 0
    // below it; the margin must cover the floors of the f32 exponent too.
    let x_cut = (f64::from(m).ln() - 1e-3).max(f64::from(EXP_MIN) - 1e-3);
    let cutoff_f64 = f64::from(max) + x_cut / f64::from(inv_t);
    let cutoff = cutoff_f64 as f32;
    if f64::from(cutoff) > cutoff_f64 {
        step_down_f32(cutoff)
    } else {
        cutoff
    }
}

/// Next representable `f32` strictly below a finite `v`.
#[inline]
fn step_down_f32(v: f32) -> f32 {
    if v > 0.0 {
        f32::from_bits(v.to_bits() - 1)
    } else if v < 0.0 {
        f32::from_bits(v.to_bits() + 1)
    } else {
        f32::from_bits(0x8000_0001)
    }
}

/// Copy packed `(key, id)` entries from `scratch.heap` (already sorted ascending)
/// into `scratch.cand` as `(id, logit)`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "packed word stores key in high 32 bits and id in low 32 bits"
)]
fn materialize_cand(scratch: &mut SamplerScratch) {
    scratch.cand.clear();
    scratch.cand.reserve(scratch.heap.len());
    for &p in &scratch.heap {
        scratch.cand.push((p as u32, key_logit((p >> 32) as u32)));
    }
}

/// Collect all finite logits packed as `(key, id)` and sort in descending-logit,
/// ascending-id order without heapifying.
#[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
fn collect_finite_sorted(logits: &[f32], out: &mut Vec<u64>) {
    out.clear();
    for (i, &l) in logits.iter().enumerate() {
        if l.is_finite() {
            out.push(pack(l, i as u32));
        }
    }
    out.sort_unstable();
}

/// Collect packed `(key, id)` for all finite `logits[i] >= cutoff`.
fn collect_ge_cutoff(logits: &[f32], cutoff: f32, out: &mut Vec<u64>) {
    out.clear();
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability is checked immediately above.
        unsafe { collect_ge_cutoff_avx2(logits, cutoff, out) };
        return;
    }
    collect_ge_cutoff_scalar(logits, cutoff, out);
}

#[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
pub(super) fn collect_ge_cutoff_scalar(logits: &[f32], cutoff: f32, out: &mut Vec<u64>) {
    for (i, &l) in logits.iter().enumerate() {
        if l.is_finite() && l >= cutoff {
            out.push(pack(l, i as u32));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "vocab < u32::MAX; movemask returns an 8-bit mask in 0..=255"
)]
pub(super) unsafe fn collect_ge_cutoff_avx2(logits: &[f32], cutoff: f32, out: &mut Vec<u64>) {
    use core::arch::x86_64::{
        _mm256_and_ps, _mm256_cmp_ps, _mm256_loadu_ps, _mm256_movemask_ps, _mm256_or_ps,
        _mm256_set1_ps, _CMP_GE_OQ,
    };
    let vcut = _mm256_set1_ps(cutoff);
    let base = logits.as_ptr();
    let mut i = 0usize;
    while i + 32 <= logits.len() {
        // SAFETY: `i + 32 <= logits.len()`, so offset `i` is in bounds.
        let p0 = unsafe { base.add(i) };
        // SAFETY: `p0` covers 8 valid floats.
        let v0 = unsafe { _mm256_loadu_ps(p0) };
        // SAFETY: `i + 16 <= logits.len()`, so offset `i + 8` is in bounds.
        let p1 = unsafe { base.add(i + 8) };
        // SAFETY: `p1` covers 8 valid floats.
        let v1 = unsafe { _mm256_loadu_ps(p1) };
        // SAFETY: `i + 24 <= logits.len()`, so offset `i + 16` is in bounds.
        let p2 = unsafe { base.add(i + 16) };
        // SAFETY: `p2` covers 8 valid floats.
        let v2 = unsafe { _mm256_loadu_ps(p2) };
        // SAFETY: `i + 32 <= logits.len()`, so offset `i + 24` is in bounds.
        let p3 = unsafe { base.add(i + 24) };
        // SAFETY: `p3` covers 8 valid floats.
        let v3 = unsafe { _mm256_loadu_ps(p3) };

        let m0 = _mm256_and_ps(finite_lanes(v0), _mm256_cmp_ps(v0, vcut, _CMP_GE_OQ));
        let m1 = _mm256_and_ps(finite_lanes(v1), _mm256_cmp_ps(v1, vcut, _CMP_GE_OQ));
        let m2 = _mm256_and_ps(finite_lanes(v2), _mm256_cmp_ps(v2, vcut, _CMP_GE_OQ));
        let m3 = _mm256_and_ps(finite_lanes(v3), _mm256_cmp_ps(v3, vcut, _CMP_GE_OQ));
        let any = _mm256_or_ps(_mm256_or_ps(m0, m1), _mm256_or_ps(m2, m3));
        if _mm256_movemask_ps(any) != 0 {
            let mut mask = (_mm256_movemask_ps(m0) as u32)
                | ((_mm256_movemask_ps(m1) as u32) << 8)
                | ((_mm256_movemask_ps(m2) as u32) << 16)
                | ((_mm256_movemask_ps(m3) as u32) << 24);
            while mask != 0 {
                let id = i + mask.trailing_zeros() as usize;
                out.push(pack(logits[id], id as u32));
                mask &= mask - 1;
            }
        }
        i += 32;
    }
    while i < logits.len() {
        let l = logits[i];
        if l.is_finite() && l >= cutoff {
            out.push(pack(l, i as u32));
        }
        i += 1;
    }
}
