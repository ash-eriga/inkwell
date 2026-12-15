use super::Rng;
use super::simd::{EXP_LOG2E, EXP_LN2_HI, EXP_LN2_LO, EXP_MIN, EXP_MAX, EXP_C1, EXP_C2, EXP_C3, EXP_C4, EXP_C5, EXP_C6, EXP_C7, exp_fast, avx2_fma, finite_lanes};

pub(super) const DRAW_BLOCK: usize = 256;
pub(super) const DRAW_BLOCKS: usize = 1024;

/// Draw from the full-vocabulary softmax with block sums (see
/// [`fill_block_sums`]); vocabularies outside the block array take the
/// two-pass draw.
pub(super) fn draw_full(logits: &[f32], max: f32, inv_t: f32, rng: &mut Rng) -> u32 {
    if logits.len() <= DRAW_BLOCK || logits.len().div_ceil(DRAW_BLOCK) > DRAW_BLOCKS {
        let sum = exp_sum(logits, max, inv_t);
        return draw_weights(logits, max, inv_t, rng.uniform() * sum);
    }
    let nblocks = logits.len().div_ceil(DRAW_BLOCK);
    let mut blocks = [0.0f32; DRAW_BLOCKS];
    let blocks = &mut blocks[..nblocks];
    let total = fill_block_sums(logits, max, inv_t, blocks);
    let target = rng.uniform() * total;
    let mut acc = 0.0f32;
    for (b, &sum) in blocks.iter().enumerate() {
        // A zero-sum block holds no token with any probability.
        if sum > 0.0 && acc + sum >= target {
            let start = b * DRAW_BLOCK;
            let end = (start + DRAW_BLOCK).min(logits.len());
            if let Some(id) =
                walk_weights(&logits[start..end], start, max, inv_t, &mut acc, target)
            {
                return id;
            }
            continue;
        }
        acc += sum;
    }
    last_positive(logits, max, inv_t)
}

/// Per-block weight sums, and their total, in one pass over the vocabulary.
pub(super) fn fill_block_sums(logits: &[f32], max: f32, inv_t: f32, blocks: &mut [f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        // SAFETY: AVX2 and FMA are present (checked above).
        return unsafe { fill_block_sums_avx2(logits, max, inv_t, blocks) };
    }
    let mut total = 0.0f32;
    for (b, out) in blocks.iter_mut().enumerate() {
        let start = b * DRAW_BLOCK;
        let end = (start + DRAW_BLOCK).min(logits.len());
        let mut sum = 0.0f32;
        for &l in &logits[start..end] {
            if l.is_finite() {
                sum += exp_fast((l - max) * inv_t);
            }
        }
        *out = sum;
        total += sum;
    }
    total
}

/// Walk one run of logits, adding every strictly positive weight to `acc`,
/// and return the first token where the running mass reaches `target`.
#[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
pub(super) fn walk_weights(
    logits: &[f32],
    offset: usize,
    max: f32,
    inv_t: f32,
    acc: &mut f32,
    target: f32,
) -> Option<u32> {
    for (k, &l) in logits.iter().enumerate() {
        if !l.is_finite() {
            continue;
        }
        let w = exp_fast((l - max) * inv_t);
        if w > 0.0 {
            *acc += w;
            if *acc >= target {
                return Some((offset + k) as u32);
            }
        }
    }
    None
}

/// Last token with a strictly positive weight: the degenerate-draw answer.
#[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
pub(super) fn last_positive(logits: &[f32], max: f32, inv_t: f32) -> u32 {
    let mut i = logits.len();
    while i > 0 {
        i -= 1;
        let l = logits[i];
        if l.is_finite() && exp_fast((l - max) * inv_t) > 0.0 {
            return i as u32;
        }
    }
    0
}

pub(super) fn exp_sum(logits: &[f32], max: f32, inv_t: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        // SAFETY: AVX2 and FMA are present (checked above).
        return unsafe { exp_sum_avx2(logits, max, inv_t) };
    }
    let mut sum = 0.0f32;
    for &l in logits {
        if l.is_finite() {
            sum += exp_fast((l - max) * inv_t);
        }
    }
    sum
}

/// Draw an index proportionally to `exp((l - max) * inv_t)`, walking the
/// vocabulary in order so the same target always lands on the same token.
pub(super) fn draw_weights(logits: &[f32], max: f32, inv_t: f32, target: f32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        // SAFETY: AVX2 and FMA are present (checked above).
        return unsafe { draw_weights_avx2(logits, max, inv_t, target) };
    }
    let mut acc = 0.0f32;
    walk_weights(logits, 0, max, inv_t, &mut acc, target)
        .unwrap_or_else(|| last_positive(logits, max, inv_t))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[expect(
    clippy::many_single_char_names,
    reason = "x/k/r/p/y are the standard range-reduction symbols"
)]
pub(super) fn exp8_avx2(x_in: core::arch::x86_64::__m256) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_and_ps, _mm256_castsi256_ps, _mm256_cmp_ps, _mm256_cvtps_epi32,
        _mm256_fmadd_ps, _mm256_fnmadd_ps, _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps,
        _mm256_round_ps, _mm256_set1_epi32, _mm256_set1_ps, _mm256_slli_epi32, _CMP_GE_OQ,
        _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT,
    };
    let vmin = _mm256_set1_ps(EXP_MIN);
    let in_range = _mm256_cmp_ps(x_in, vmin, _CMP_GE_OQ);
    let x = _mm256_min_ps(_mm256_max_ps(x_in, vmin), _mm256_set1_ps(EXP_MAX));
    let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        x,
        _mm256_set1_ps(EXP_LOG2E),
    ));
    let hi = _mm256_fnmadd_ps(k, _mm256_set1_ps(EXP_LN2_HI), x);
    let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(EXP_LN2_LO), hi);
    let mut p = _mm256_set1_ps(EXP_C7);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP_C6));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP_C5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP_C4));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP_C3));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP_C2));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP_C1));
    let one = _mm256_set1_ps(1.0);
    let y = _mm256_fmadd_ps(_mm256_fmadd_ps(p, r, one), r, one);
    // 2^k from the exponent field: `k + 127` is exactly the biased exponent.
    let bits = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
    _mm256_and_ps(in_range, _mm256_mul_ps(y, _mm256_castsi256_ps(bits)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_sum_avx2(logits: &[f32], max: f32, inv_t: f32) -> f32 {
    use core::arch::x86_64::{
        _mm256_add_ps, _mm256_and_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
        _mm256_setzero_ps, _mm256_storeu_ps, _mm256_sub_ps,
    };
    let vmax = _mm256_set1_ps(max);
    let vinv = _mm256_set1_ps(inv_t);
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= logits.len() {
        // SAFETY: `i + 8 <= len`, so the eight lanes are in bounds.
        let v = unsafe { _mm256_loadu_ps(logits.as_ptr().add(i)) };
        let live = finite_lanes(v);
        let x = _mm256_mul_ps(_mm256_sub_ps(v, vmax), vinv);
        let w = exp8_avx2(x);
        acc = _mm256_add_ps(acc, _mm256_and_ps(live, w));
        i += 8;
    }
    let mut lanes = [0f32; 8];
    // SAFETY: `lanes` holds exactly the eight lanes of the accumulator.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
    let mut sum: f32 = lanes.iter().sum();
    while i < logits.len() {
        let l = logits[i];
        if l.is_finite() {
            sum += exp_fast((l - max) * inv_t);
        }
        i += 1;
    }
    sum
}

/// Eight-wide weight draw: one exponential and one horizontal sum per vector,
/// and the exact lane walk only for the vector that holds the target.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
unsafe fn draw_weights_avx2(logits: &[f32], max: f32, inv_t: f32, target: f32) -> u32 {
    use core::arch::x86_64::{
        _mm256_and_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
        _mm256_sub_ps,
    };
    let vmax = _mm256_set1_ps(max);
    let vinv = _mm256_set1_ps(inv_t);
    let mut acc = 0.0f32;
    let mut lanes = [0f32; 8];
    let mut i = 0usize;
    while i + 8 <= logits.len() {
        // SAFETY: `i + 8 <= len`, so the eight lanes are in bounds.
        let v = unsafe { _mm256_loadu_ps(logits.as_ptr().add(i)) };
        let live = finite_lanes(v);
        let x = _mm256_mul_ps(_mm256_sub_ps(v, vmax), vinv);
        let w = exp8_avx2(x);
        // SAFETY: `lanes` holds exactly the eight lanes of the weight vector.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), _mm256_and_ps(live, w)) };
        let chunk: f32 = lanes.iter().sum();
        // A vector with no positive weight can never hold the winning token.
        if chunk <= 0.0 || acc + chunk < target {
            acc += chunk;
            i += 8;
            continue;
        }
        // The target falls inside this vector: walk its lanes with the same
        // partial sums the scalar reference builds.
        for (lane, &weight) in lanes.iter().enumerate() {
            if weight <= 0.0 {
                continue;
            }
            acc += weight;
            if acc >= target {
                return (i + lane) as u32;
            }
        }
        i += 8;
    }
    while i < logits.len() {
        let l = logits[i];
        if l.is_finite() {
            let w = exp_fast((l - max) * inv_t);
            if w > 0.0 {
                acc += w;
                if acc >= target {
                    return i as u32;
                }
            }
        }
        i += 1;
    }
    last_positive(logits, max, inv_t)
}

/// Eight-wide [`fill_block_sums`]: four vectors per iteration, so four
/// independent exponential chains keep the FMA unit busy.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fill_block_sums_avx2(logits: &[f32], max: f32, inv_t: f32, blocks: &mut [f32]) -> f32 {
    use core::arch::x86_64::{
        _mm256_add_ps, _mm256_and_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
        _mm256_setzero_ps, _mm256_storeu_ps, _mm256_sub_ps,
    };
    let vmax = _mm256_set1_ps(max);
    let vinv = _mm256_set1_ps(inv_t);
    let mut lanes = [0f32; 8];
    let mut total = 0.0f32;
    for (b, out) in blocks.iter_mut().enumerate() {
        let start = b * DRAW_BLOCK;
        let end = (start + DRAW_BLOCK).min(logits.len());
        let mut acc = _mm256_setzero_ps();
        let mut i = start;
        // A block is 256 logits, so this covers every block but a partial last.
        while i + 32 <= end {
            // SAFETY: `i + 32 <= end <= len`, so all 32 lanes are in bounds.
            let v = |k: usize| unsafe { _mm256_loadu_ps(logits.as_ptr().add(i + k)) };
            let (v0, v1, v2, v3) = (v(0), v(8), v(16), v(24));
            let w = |v: core::arch::x86_64::__m256| {
                let x = _mm256_mul_ps(_mm256_sub_ps(v, vmax), vinv);
                _mm256_and_ps(finite_lanes(v), exp8_avx2(x))
            };
            let pair = _mm256_add_ps(_mm256_add_ps(w(v0), w(v1)), _mm256_add_ps(w(v2), w(v3)));
            acc = _mm256_add_ps(acc, pair);
            i += 32;
        }
        while i + 8 <= end {
            // SAFETY: `i + 8 <= end <= len`, so the lanes are in bounds.
            let v = unsafe { _mm256_loadu_ps(logits.as_ptr().add(i)) };
            let live = finite_lanes(v);
            let x = _mm256_mul_ps(_mm256_sub_ps(v, vmax), vinv);
            acc = _mm256_add_ps(acc, _mm256_and_ps(live, exp8_avx2(x)));
            i += 8;
        }
        // SAFETY: `lanes` holds exactly the eight lanes of the accumulator.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
        let mut sum: f32 = lanes.iter().sum();
        while i < end {
            let l = logits[i];
            if l.is_finite() {
                sum += exp_fast((l - max) * inv_t);
            }
            i += 1;
        }
        *out = sum;
        total += sum;
    }
    total
}
