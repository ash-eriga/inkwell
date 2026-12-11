//! Sampling over model logits: the llama.cpp chain (penalties, top-k, top-p,
//! min-p, temperature, pick) in one fused pass. The candidate cut is a
//! bounded min-heap over packed `(key, id)` words, so a 248k vocabulary is
//! scanned exactly once and only the surviving candidates are touched again.

/// Repetition/frequency/presence penalties.
#[derive(Debug, Clone, Copy, Default)]
pub struct Penalties {
    /// repeat divisor for seen tokens (1 = off)
    pub repeat: f32,
    /// subtracted per occurrence (0 = off)
    pub frequency: f32,
    /// subtracted once if present (0 = off)
    pub presence: f32,
    /// how many recent tokens the window covers
    pub last_n: usize,
}

/// Deterministic RNG (xorshift64*), seeded through the splitmix64 finalizer.
#[derive(Debug)]
pub struct Rng(u64);

impl Rng {
    /// Seed. Distinct seeds give distinct streams; the zero preimage of the
    /// finalizer is remapped because xorshift would stay stuck on zero.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        Self(if z == 0 { 0x9e37_79b9_7f4a_7c15 } else { z })
    }

    /// Uniform float in [0, 1) with exact 24-bit spacing.
    #[expect(clippy::cast_precision_loss, reason = "intentional: 24-bit slice is exact in f32")]
    pub fn uniform(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let v = self.0.wrapping_mul(0x2545_f491_4f6c_dd1d);
        (v >> 40) as f32 * (1.0 / (1u32 << 24) as f32)
    }
}

/// Sampling configuration.
#[derive(Debug, Clone, Copy)]
pub struct Sampler {
    /// keep only the k best logits (0 = full-vocabulary draw)
    pub top_k: usize,
    /// nucleus threshold (1 = off, NaN = off)
    pub top_p: f32,
    /// min probability relative to the top token (0 = off, NaN = off)
    pub min_p: f32,
    /// temperature (0, negative or NaN = greedy)
    pub temperature: f32,
}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            temperature: 1.0,
        }
    }
}

impl Sampler {
    /// Effective nucleus threshold: `NaN` and out-of-range collapse to off.
    fn top_p_eff(&self) -> f32 {
        if self.top_p.is_nan() {
            1.0
        } else {
            self.top_p.clamp(0.0, 1.0)
        }
    }

    /// Effective min-p threshold: negative and `NaN` are the off value.
    fn min_p_eff(&self) -> f32 {
        if self.min_p.is_nan() {
            0.0
        } else {
            self.min_p.max(0.0)
        }
    }

    /// Sample a token id from `logits` (after penalties), with internal
    /// scratch. The reusable form is [`Self::sample_into`].
    ///
    /// # Panics
    /// If `logits` is empty.
    #[must_use]
    pub fn sample(&self, logits: &[f32], rng: &mut Rng) -> u32 {
        let mut scratch = SamplerScratch::new(self.top_k.max(64));
        self.sample_into(logits, rng, &mut scratch)
    }

    /// Sample a token id from `logits`, reusing `scratch`. Zero heap
    /// allocation per call after the first.
    ///
    /// A temperature that is zero, negative or non-finite samples greedily;
    /// a `NaN` in `top_p`/`min_p` disables that filter, so a misconfigured
    /// sampler never silently returns token 0.
    ///
    /// # Panics
    /// If `logits` is empty.
    #[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
    #[must_use]
    pub fn sample_into(&self, logits: &[f32], rng: &mut Rng, scratch: &mut SamplerScratch) -> u32 {
        assert!(!logits.is_empty(), "cannot sample an empty logits slice");
        let t = self.temperature;
        if !t.is_finite() || t <= 0.0 {
            let i = argmax(logits);
            return if logits[i].is_finite() {
                i as u32
            } else {
                argmax_finite(logits).map_or(0, |i| i as u32)
            };
        }
        let inv_t = (1.0 / t).min(f32::MAX);
        if self.top_k != 0 && self.top_k < logits.len() {
            let max = scratch.top_k_pass(logits, self.top_k);
            if scratch.cand.is_empty() {
                return 0;
            }
            let sum = softmax_weights(&mut scratch.cand, max, inv_t);
            apply_thresholds(&mut scratch.cand, sum, self.top_p_eff(), self.min_p_eff());
            return draw(&scratch.cand, rng);
        }
        // Full vocabulary: one exponential pass produces the denominator and
        // the per-block partial sums that locate the drawn token, so only one
        // 256-token block is ever evaluated twice.
        let Some(max) = finite_max(logits) else { return 0 };
        draw_full(logits, max, inv_t, rng)
    }
}

/// Block size of the full-vocabulary draw: `DRAW_BLOCK * DRAW_BLOCKS` covers
/// a 262,144-token vocabulary in 4 KiB of stack.
const DRAW_BLOCK: usize = 256;
const DRAW_BLOCKS: usize = 1024;

/// Draw from the full-vocabulary softmax with block sums (see
/// [`fill_block_sums`]); vocabularies outside the block array take the
/// two-pass draw.
fn draw_full(logits: &[f32], max: f32, inv_t: f32, rng: &mut Rng) -> u32 {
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
fn fill_block_sums(logits: &[f32], max: f32, inv_t: f32, blocks: &mut [f32]) -> f32 {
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
fn walk_weights(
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
fn last_positive(logits: &[f32], max: f32, inv_t: f32) -> u32 {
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

/// Reusable per-request sampling memory.
#[derive(Debug, Default)]
pub struct SamplerScratch {
    /// the bounded min-heap of packed `(key, id)` candidates
    heap: Vec<u64>,
    /// `(id, weight)` survivors of the cut, descending by weight
    cand: Vec<(u32, f32)>,
}

impl SamplerScratch {
    /// Scratch sized for a `top_k` cut (at least 64 slots).
    #[must_use]
    pub fn new(top_k: usize) -> Self {
        Self {
            heap: Vec::with_capacity(top_k.max(64)),
            cand: Vec::with_capacity(top_k.max(64)),
        }
    }

    /// One fused pass over `logits`: keep the best `k` as packed words. The
    /// common element costs one bit-twiddle, one compare and one branch;
    /// only improvements enter the heap. Returns the top logit.
    ///
    /// The heap is a *max*-heap on the packed word: a smaller word is a
    /// better logit, so the root is the worst kept candidate and eviction
    /// replaces it.
    #[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
    fn top_k_pass(&mut self, logits: &[f32], k: usize) -> f32 {
        self.heap.clear();
        self.cand.clear();
        // Phase 1: fill the cut with the first k finite logits.
        let mut i = 0usize;
        while i < logits.len() && self.heap.len() < k {
            let l = logits[i];
            i += 1;
            if !l.is_finite() {
                continue;
            }
            self.heap.push(pack(l, (i - 1) as u32));
        }
        // Phase 2: the hot loop is a single float compare against the kept
        // worst logit (a register value); only beats or id-lower ties do the
        // heap work. `NaN < x` and `NaN == x` are both false, so NaN lanes
        // fall through to the finite check and out.
        if self.heap.len() == k {
            // The fill phase left an unordered array; heapify before the
            // replace-the-root loop can trust the invariant.
            self.build_heap();
            let mut packed_worst = self.heap[0];
            let mut worst = key_logit((packed_worst >> 32) as u32);
            let mut worst_id = packed_worst as u32;
            while i < logits.len() {
                let l = logits[i];
                i += 1;
                if l < worst {
                    continue;
                }
                let id = (i - 1) as u32;
                // Exact bit equality: an equal logit must keep the lowest id.
                #[expect(clippy::float_cmp, reason = "exact tie identity, not approximation")]
                if l == worst && id > worst_id {
                    continue;
                }
                if !l.is_finite() {
                    continue;
                }
                // A strictly better logit, or an equal one with a lower id:
                // either way the packed key is below the root's.
                self.heap[0] = pack(l, id);
                self.sift_down(0);
                packed_worst = self.heap[0];
                worst = key_logit((packed_worst >> 32) as u32);
                worst_id = packed_worst as u32;
            }
        }
        // Materialize candidates in descending weight order: the packed keys
        // sort ascending as `u64`, which is descending by logit.
        self.heap.sort_unstable();
        self.cand.reserve(self.heap.len());
        for &p in &self.heap {
            self.cand.push((p as u32, key_logit((p >> 32) as u32)));
        }
        self.cand.first().map_or(0.0, |c| c.1)
    }

    /// Heapify the full buffer once, when the cut first fills.
    fn build_heap(&mut self) {
        let n = self.heap.len();
        for at in (0..n / 2).rev() {
            self.sift_down(at);
        }
    }

    /// Push the root down until the max-heap invariant holds.
    fn sift_down(&mut self, mut at: usize) {
        let n = self.heap.len();
        loop {
            let (l, r) = (2 * at + 1, 2 * at + 2);
            let mut max = at;
            if l < n && self.heap[l] > self.heap[max] {
                max = l;
            }
            if r < n && self.heap[r] > self.heap[max] {
                max = r;
            }
            if max == at {
                return;
            }
            self.heap.swap(max, at);
            at = max;
        }
    }
}

/// Penalty windows up to this size sort on the stack instead of the heap.
const PENALTY_STACK: usize = 256;

/// Apply penalties to logits over `recent` tokens.
///
/// # Panics
/// Never; out-of-range ids in the window are ignored.
#[expect(clippy::cast_precision_loss, reason = "occurrence counts stay small")]
pub fn apply_penalties(logits: &mut [f32], recent: &[u32], p: &Penalties) {
    let repeat_on = p.repeat > 0.0 && (p.repeat - 1.0).abs() > f32::EPSILON;
    let subtract_on = p.frequency != 0.0 || p.presence != 0.0;
    if (!repeat_on && !subtract_on) || p.last_n == 0 {
        return;
    }
    let start = recent.len().saturating_sub(p.last_n);
    let window = &recent[start..];
    // Sorting a compact copy is cheaper than hashing a map per token and
    // yields the same per-token occurrence counts.
    let mut stack = [0u32; PENALTY_STACK];
    let mut overflow = Vec::new();
    let ids: &mut [u32] = if window.len() <= PENALTY_STACK {
        stack[..window.len()].copy_from_slice(window);
        &mut stack[..window.len()]
    } else {
        overflow.extend_from_slice(window);
        &mut overflow
    };
    ids.sort_unstable();
    let mut pos = 0usize;
    while pos < ids.len() {
        let token = ids[pos];
        let mut count = 1u32;
        while pos + (count as usize) < ids.len() && ids[pos + count as usize] == token {
            count += 1;
        }
        pos += count as usize;
        let Some(logit) = logits.get_mut(token as usize) else {
            continue;
        };
        if repeat_on {
            if *logit > 0.0 {
                *logit /= p.repeat;
            } else {
                *logit *= p.repeat;
            }
        }
        if subtract_on {
            *logit -= p.frequency * count as f32 + p.presence;
        }
    }
}

/// Truncate `cand` (descending weights, `sum` = the softmax denominator) to
/// the top-p nucleus and then the min-p set, in place.
fn apply_thresholds(cand: &mut Vec<(u32, f32)>, sum: f32, top_p: f32, min_p: f32) {
    if cand.is_empty() {
        return;
    }
    let min_thresh = if min_p > 0.0 {
        cand[0].1 * min_p.min(1.0)
    } else {
        f32::NEG_INFINITY
    };
    let top_thresh = if sum.is_nan() { 0.0 } else { top_p * sum };
    let mut cutoff = 0usize;
    let mut acc = 0.0f32;
    for (i, c) in cand.iter().enumerate() {
        if c.1.is_nan() || c.1 < min_thresh {
            break;
        }
        acc += c.1;
        cutoff = i + 1;
        if acc >= top_thresh {
            break;
        }
    }
    let cutoff = if cutoff == 0 { 1 } else { cutoff };
    cand.truncate(cutoff);
}

/// Draw proportionally to the (already truncated) candidate weights.
fn draw(cand: &[(u32, f32)], rng: &mut Rng) -> u32 {
    let sum: f32 = cand.iter().map(|c| c.1).sum();
    let mut r = rng.uniform() * sum;
    for c in cand {
        r -= c.1;
        if r <= 0.0 {
            return c.0;
        }
    }
    cand.last().map_or(0, |c| c.0)
}

/// Descending sort key for a finite `f32`: the order-reversed monotone `u32`
/// image of its bits, so ascending key order is descending value order.
#[inline]
fn desc_key(v: f32) -> u32 {
    let b = v.to_bits();
    !if b & 0x8000_0000 == 0 { b | 0x8000_0000 } else { !b }
}

/// Pack a token id with its descending sort key.
#[inline]
fn pack(l: f32, id: u32) -> u64 {
    (u64::from(desc_key(l)) << 32) | u64::from(id)
}

/// Logit behind a [`desc_key`] value (the inverse bijection).
#[inline]
fn key_logit(key: u32) -> f32 {
    let asc = !key;
    let bits = if asc & 0x8000_0000 != 0 { asc & 0x7fff_ffff } else { !asc };
    f32::from_bits(bits)
}

/// Replace every candidate's logit with its softmax weight and return the
/// denominator.
fn softmax_weights(cand: &mut [(u32, f32)], max: f32, inv_t: f32) -> f32 {
    let mut sum = 0.0f32;
    for c in cand.iter_mut() {
        c.1 = exp_fast((c.1 - max) * inv_t);
        sum += c.1;
    }
    sum
}

/// Index of the maximum; ties keep the first (leftmost) index.
fn argmax(logits: &[f32]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() && logits.len() >= 8 {
        // SAFETY: AVX2 is present (checked above).
        return unsafe { argmax_avx2(logits) };
    }
    argmax_scalar(logits)
}

fn argmax_scalar(logits: &[f32]) -> usize {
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
fn argmax_finite(logits: &[f32]) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (i, &l) in logits.iter().enumerate() {
        if l.is_finite() && best.is_none_or(|(_, bv)| l > bv) {
            best = Some((i, l));
        }
    }
    best.map(|(i, _)| i)
}

/// Maximum of the finite logits, or `None` when none is finite.
fn finite_max(logits: &[f32]) -> Option<f32> {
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

fn finite_max_scalar(logits: &[f32]) -> f32 {
    let mut best = f32::NEG_INFINITY;
    for &l in logits {
        let v = if l.is_finite() { l } else { f32::NEG_INFINITY };
        best = best.max(v);
    }
    best
}

/// Softmax denominator over the finite logits.
fn exp_sum(logits: &[f32], max: f32, inv_t: f32) -> f32 {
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
fn draw_weights(logits: &[f32], max: f32, inv_t: f32, target: f32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        // SAFETY: AVX2 and FMA are present (checked above).
        return unsafe { draw_weights_avx2(logits, max, inv_t, target) };
    }
    let mut acc = 0.0f32;
    walk_weights(logits, 0, max, inv_t, &mut acc, target)
        .unwrap_or_else(|| last_positive(logits, max, inv_t))
}

/// `log2(e)`, and the high/low split of `ln(2)` for the range reduction.
const EXP_LOG2E: f32 = std::f32::consts::LOG2_E;
const EXP_LN2_HI: f32 = 0.693_145_75;
const EXP_LN2_LO: f32 = 1.428_606_8e-6;
/// Below this exponent `exp(x)` is under f32's smallest normal.
const EXP_MIN: f32 = -88.0;
/// Above this exponent `exp(x)` overflows f32.
const EXP_MAX: f32 = 88.7;
/// `1.5 * 2**23`: adding and subtracting it rounds to the nearest integer.
const EXP_MAGIC: f32 = 12_582_912.0;
/// `1/2!` .. `1/7!` of the `exp(r)` polynomial on `|r| <= ln(2)/2`.
const EXP_C1: f32 = 0.5;
const EXP_C2: f32 = 0.166_666_67;
const EXP_C3: f32 = 0.041_666_668;
const EXP_C4: f32 = 0.008_333_334;
const EXP_C5: f32 = 0.001_388_888_9;
const EXP_C6: f32 = 0.000_198_412_7;
const EXP_C7: f32 = 0.000_024_801_588;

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
fn exp_fast(x: f32) -> f32 {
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
fn avx2_fma() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    })
}

/// Eight [`exp_fast`] lanes at once: the same reduction, the same polynomial
/// and the same `2**k` exponent-field scale. The clamps fold a `NaN` lane to
/// the lower bound, which the callers mask out as a zero weight.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[expect(
    clippy::many_single_char_names,
    reason = "x/k/r/p/y are the standard range-reduction symbols"
)]
fn exp8_avx2(x_in: core::arch::x86_64::__m256) -> core::arch::x86_64::__m256 {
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

/// Lanes that are finite (neither `NaN`, `+inf`, nor `-inf`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn finite_lanes(v: core::arch::x86_64::__m256) -> core::arch::x86_64::__m256 {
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

/// Eight-wide softmax denominator.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[expect(clippy::cast_precision_loss, reason = "test data, precision loss wanted")]
    fn test_logits(n: usize) -> Vec<f32> {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        (0..n)
            .map(|i| {
                let r = (next() >> 11) as f32 / (1u64 << 53) as f32;
                (r - 0.5) * 20.0 + if i == 7 { 30.0 } else { 0.0 }
            })
            .collect()
    }

    /// Naive reference chain: sort the whole vocabulary, cut, softmax, draw.
    #[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
    fn reference_chain(
        logits: &[f32],
        s: &Sampler,
        rng: &mut Rng,
        window: &[u32],
    ) -> u32 {
        let mut work = logits.to_vec();
        apply_penalties(&mut work, window, &Penalties::default());
        let t = s.temperature;
        if !t.is_finite() || t <= 0.0 {
            let mut best = 0usize;
            for (i, &l) in work.iter().enumerate() {
                if l.is_finite() && work[best].is_finite() && l > work[best]
                    || work[best].is_nan() && l.is_finite()
                {
                    best = i;
                }
            }
            return best as u32;
        }
        let inv_t = (1.0 / t).min(f32::MAX);
        let mut idx: Vec<usize> = (0..work.len())
            .filter(|&i| work[i].is_finite())
            .collect();
        idx.sort_by(|&a, &b| work[b].total_cmp(&work[a]));
        let k = if s.top_k == 0 { idx.len() } else { s.top_k.min(idx.len()) };
        let max = work[idx[0]];
        let mut cand: Vec<(u32, f32)> = idx[..k]
            .iter()
            .map(|&i| (i as u32, exp_fast((work[i] - max) * inv_t)))
            .collect();
        let sum: f32 = cand.iter().map(|c| c.1).sum();
        apply_thresholds(&mut cand, sum, s.top_p_eff(), s.min_p_eff());
        draw(&cand, rng)
    }

    #[test]
    fn rng_streams_are_distinct_and_uniform_below_one() {
        let mut a = Rng::new(1);
        let mut b = Rng::new(2);
        let mut zero = Rng::new(0);
        for _ in 0..100 {
            assert_ne!(a.uniform(), b.uniform());
            assert!(zero.uniform() < 1.0);
        }
        let mut zero = Rng::new(0);
        assert_ne!(zero.uniform(), zero.uniform(), "seed 0 is not a fixed point");
    }

    #[test]
    fn exp_fast_matches_std_exp_across_the_softmax_range() {
        let mut x = -90.0f32;
        while x < 1.0 {
            let got = exp_fast(x);
            let want = x.exp();
            if want < 1e-35 {
                // Subnormal territory: the result must round to nothing.
                assert!(got.abs() < 1e-35, "exp({x}): {got} vs {want}");
            } else {
                let rel = ((got - want) / want).abs();
                assert!(rel < 1e-5, "exp({x}): {got} vs {want}");
            }
            x += 0.05;
        }
    }

    #[test]
    fn greedy_takes_the_first_strict_maximum_and_skips_non_finite() {
        let s = Sampler {
            temperature: 0.0,
            ..Sampler::default()
        };
        let mut logits = vec![0.0; 100];
        logits[42] = 5.0;
        logits[77] = 5.0;
        assert_eq!(s.sample(&logits, &mut Rng::new(1)), 42);
        logits[42] = f32::NAN;
        logits[43] = 4.0;
        logits[77] = 5.0;
        assert_eq!(s.sample(&logits, &mut Rng::new(1)), 77);
    }

    #[test]
    fn top_k_matches_a_full_sort_reference() {
        let s = Sampler {
            top_k: 40,
            top_p: 1.0,
            min_p: 0.0,
            temperature: 0.8,
        };
        for n in [100usize, 248_320] {
            let logits = test_logits(n);
            let mut mine = Rng::new(7);
            let mut rref = Rng::new(7);
            for _ in 0..10 {
                let got = s.sample_into(&logits, &mut mine, &mut SamplerScratch::new(40));
                let want = reference_chain(&logits, &s, &mut rref, &[]);
                assert_eq!(got, want, "top-k chain diverges at vocab {n}");
            }
        }
    }

    #[test]
    fn full_vocab_path_samples_the_softmax() {
        let s = Sampler {
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            temperature: 1.0,
        };
        let logits = test_logits(4096);
        // Determinism.
        let mut a = Rng::new(3);
        let mut b = Rng::new(3);
        let mut scratch = SamplerScratch::default();
        for _ in 0..5 {
            assert_eq!(
                s.sample_into(&logits, &mut a, &mut scratch),
                s.sample_into(&logits, &mut b, &mut scratch)
            );
        }
        // The empirical frequency of the top token tracks its softmax mass.
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut weights: Vec<f32> = logits.iter().map(|&l| exp_fast(l - max)).collect();
        let total: f32 = weights.iter().sum();
        for w in &mut weights {
            *w /= total;
        }
        let mut top_id = 0usize;
        for (i, &w) in weights.iter().enumerate() {
            if w > weights[top_id] {
                top_id = i;
            }
        }
        let n = 4_000;
        let mut rng = Rng::new(5);
        let mut hits = 0u32;
        for _ in 0..n {
            if s.sample(&logits, &mut rng) as usize == top_id {
                hits += 1;
            }
        }
        let got = f64::from(hits) / f64::from(n);
        let want = f64::from(weights[top_id]);
        assert!((got - want).abs() < 0.02, "frequency {got} vs softmax {want}");
    }

    #[test]
    fn top_p_zero_and_min_p_one_keep_only_the_top_token() {
        let logits = test_logits(1000);
        for (top_p, min_p) in [(0.0f32, 0.0f32), (1.0, 1.0)] {
            let s = Sampler {
                top_k: 40,
                top_p,
                min_p,
                temperature: 1.0,
            };
            let got = s.sample(&logits, &mut Rng::new(9));
            let mut sorted: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
            sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
            assert_eq!(got as usize, sorted[0].0, "top_p {top_p} min_p {min_p}");
        }
    }

    #[test]
    fn penalties_count_repeated_tokens_and_ignore_out_of_range() {
        let mut logits = vec![10.0f32; 50];
        let recent = [3u32, 3, 3, 1000, 7];
        apply_penalties(
            &mut logits,
            &recent,
            &Penalties {
                repeat: 2.0,
                frequency: 0.5,
                presence: 0.25,
                last_n: 10,
            },
        );
        // 3 appeared 3 times: divide once, subtract 1.5 + 0.25.
        assert!((logits[3] - (10.0 / 2.0 - 3.0 * 0.5 - 0.25)).abs() < 1e-6);
        // 7 appeared once: divide once, subtract 0.5 + 0.25.
        assert!((logits[7] - (10.0 / 2.0 - 0.75)).abs() < 1e-6);
        // Unseen tokens keep 10.
        assert_eq!(logits[4], 10.0);
    }

    #[test]
    fn negative_and_zero_temperature_are_greedy() {
        let logits = test_logits(500);
        for t in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            let s = Sampler {
                temperature: t,
                ..Sampler::default()
            };
            let mut sorted: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
            sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
            assert_eq!(s.sample(&logits, &mut Rng::new(2)) as usize, sorted[0].0, "t {t}");
        }
    }

    #[test]
    fn single_token_vocabulary_always_returns_that_token() {
        let s = Sampler {
            top_k: 40,
            top_p: 0.5,
            min_p: 0.9,
            temperature: 0.7,
        };
        assert_eq!(s.sample(&[1.5], &mut Rng::new(1)), 0);
    }

    #[test]
    fn scratch_reuse_stays_allocation_free_and_stable() {
        let s = Sampler {
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            temperature: 0.8,
        };
        let logits = test_logits(248_320);
        let mut scratch = SamplerScratch::new(40);
        let mut rng = Rng::new(11);
        let first = s.sample_into(&logits, &mut rng, &mut scratch);
        // Same rng state and scratch: identical result; scratch capacity must
        // not grow across calls (no hidden per-call allocation).
        let cap = scratch.heap.capacity();
        let mut rng2 = Rng::new(11);
        assert_eq!(s.sample_into(&logits, &mut rng2, &mut scratch), first);
        assert_eq!(scratch.heap.capacity(), cap);
    }
}
