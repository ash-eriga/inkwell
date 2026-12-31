//! Sampling over model logits: the llama.cpp chain (penalties, top-k, top-p,
//! min-p, temperature, pick) in one fused pass. The candidate cut is a
//! bounded min-heap over packed `(key, id)` words, so a 248k vocabulary is
//! scanned exactly once and only the surviving candidates are touched again.

mod constraint;
mod full;
mod distribution;
pub mod fsm;
mod scratch;
mod penalties;
mod simd;
mod topk0;
#[cfg(test)]
mod tests;

pub use constraint::{LogitBias, TokenBitmask, TokenConstraint};
use full::draw_full;
pub use distribution::{SampleDist, verify_block, verify_block_with};
use distribution::{apply_thresholds, draw, softmax_weights};
pub use scratch::{SamplerScratch};
pub use penalties::{apply_penalties};
use simd::{argmax, argmax_finite, finite_max, exp_fast};
use topk0::weights_top_k_zero;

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
    #[must_use]
    pub fn sample_into(&self, logits: &[f32], rng: &mut Rng, scratch: &mut SamplerScratch) -> u32 {
        let t = self.temperature;
        if t.is_finite() && t > 0.0 && self.top_k == 0 && self.top_p_eff() >= 1.0 && self.min_p_eff() <= 0.0 {
            assert!(!logits.is_empty(), "cannot sample an empty logits slice");
            return finite_max(logits).map_or(0, |max| draw_full(logits, max, (1.0 / t).min(f32::MAX), rng));
        }
        self.weights(logits, scratch);
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            scratch.cand[0].0
        } else {
            draw(&scratch.cand, rng)
        }
    }

    /// Materialize the same post-filter distribution that sampling uses.
    ///
    /// # Panics
    /// If logits are empty.
    #[must_use]
    pub fn distribution(&self, logits: &[f32], scratch: &mut SamplerScratch) -> SampleDist {
        self.weights(logits, scratch);
        let sum: f64 = scratch.cand.iter().map(|c| f64::from(c.1)).sum();
        let mut probs: Vec<_> = scratch.cand.iter().filter(|c| c.1 > 0.0)
            .map(|&(id, w)| (id, f64::from(w) / sum)).collect();
        probs.sort_unstable_by_key(|c| c.0);
        SampleDist(probs)
    }

    /// Materialize the post-filter distribution from a pre-filtered superset of
    /// `(id, logit)` candidates (e.g. per-block GPU top-k output). Exact match
    /// with [`Self::distribution`] whenever `self.top_k > 0`, `temperature > 0`,
    /// and the candidates contain the global top-`top_k` finite logits.
    #[must_use]
    pub fn distribution_from_candidates(
        &self,
        ids: &[u32],
        vals: &[f32],
        scratch: &mut SamplerScratch,
    ) -> SampleDist {
        let t = self.temperature;
        let inv_t = (1.0 / t).min(f32::MAX);
        let k = if self.top_k == 0 { ids.len().max(1) } else { self.top_k };
        let max = scratch.top_k_candidates(ids, vals, k);
        let sum = softmax_weights(&mut scratch.cand, max, inv_t);
        apply_thresholds(&mut scratch.cand, sum, self.top_p_eff(), self.min_p_eff());
        if scratch.cand.is_empty() {
            scratch.cand.push((0, 1.0));
        }
        let sum: f64 = scratch.cand.iter().map(|c| f64::from(c.1)).sum();
        let mut probs: Vec<_> = scratch.cand.iter().filter(|c| c.1 > 0.0)
            .map(|&(id, w)| (id, f64::from(w) / sum)).collect();
        probs.sort_unstable_by_key(|c| c.0);
        SampleDist(probs)
    }

    #[expect(clippy::cast_possible_truncation, reason = "vocab fits u32")]
    fn weights(&self, logits: &[f32], scratch: &mut SamplerScratch) {
        assert!(!logits.is_empty(), "cannot sample an empty logits slice");
        let t = self.temperature;
        if !t.is_finite() || t <= 0.0 {
            let i = argmax(logits);
            let i = if logits[i].is_finite() { i } else { argmax_finite(logits).unwrap_or(0) };
            scratch.cand.clear();
            scratch.cand.push((i as u32, 1.0));
            return;
        }
        let inv_t = (1.0 / t).min(f32::MAX);
        let top_p = self.top_p_eff();
        let min_p = self.min_p_eff();
        if self.top_k == 0 && (top_p < 1.0 || min_p > 0.0) {
            weights_top_k_zero(logits, inv_t, top_p, min_p, scratch);
        } else if (self.top_k != 0 && self.top_k < logits.len()) || top_p < 1.0 || min_p > 0.0 {
            let k = if self.top_k == 0 { logits.len() } else { self.top_k.min(logits.len()) };
            let max = scratch.top_k_pass(logits, k);
            let sum = softmax_weights(&mut scratch.cand, max, inv_t);
            apply_thresholds(&mut scratch.cand, sum, top_p, min_p);
        } else {
            scratch.cand.clear();
            if let Some(max) = finite_max(logits) {
                scratch.cand.extend(logits.iter().enumerate().filter(|(_, l)| l.is_finite())
                    .map(|(i, &l)| (i as u32, exp_fast((l - max) * inv_t))));
            }
        }
        if scratch.cand.is_empty() { scratch.cand.push((0, 1.0)); }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::wildcard_imports, clippy::needless_range_loop, clippy::float_cmp)]
unsafe fn argmax_avx512(logits: &[f32]) -> usize {
    use core::arch::x86_64::*;
    const BLOCK: usize = 4096;
    let mut best = f32::NEG_INFINITY;
    let mut block_id = 0;
    for (b, xs) in logits.chunks(BLOCK).enumerate() {
        let mut acc = [_mm512_set1_ps(f32::NEG_INFINITY); 8];
        for i in (0..xs.len() / 128 * 128).step_by(128) {
            for j in 0..8 {
                // SAFETY: this is a full block. MAXPS returns the second
                // operand on a NaN, so the accumulated maximum stays ordered.
                let x = unsafe { _mm512_loadu_ps(xs.as_ptr().add(i + 16*j)) };
                acc[j] = _mm512_max_ps(x, acc[j]);
            }
        }
        for j in 0..4 {
            acc[j] = _mm512_max_ps(acc[j], acc[j + 4]);
        }
        let vmax = _mm512_max_ps(_mm512_max_ps(acc[0], acc[1]), _mm512_max_ps(acc[2], acc[3]));
        let v = _mm512_reduce_max_ps(vmax);
        let mut v = v;
        for &x in &xs[xs.len() / 128 * 128..] {
            if x > v { v = x; }
        }
        if v > best {
            (best, block_id) = (v, b);
        }
    }
    if best == f32::NEG_INFINITY {
        return 0;
    }
    // Only the first block containing the maximum needs an index search.
    let start = block_id * BLOCK;
    let target = _mm512_set1_ps(best);
    let end = (start + BLOCK).min(logits.len());
    let vector_end = (end - start) / 16 * 16;
    for j in (0..vector_end).step_by(16) {
        // SAFETY: the winning block is a full block.
        let v = unsafe { _mm512_loadu_ps(logits.as_ptr().add(start + j)) };
        let mask = _mm512_cmp_ps_mask(v, target, _CMP_EQ_OQ);
        if mask != 0 {
            return start + j + mask.trailing_zeros() as usize;
        }
    }
    logits[start + vector_end..end].iter().position(|&v| v == best)
        .map_or(0, |i| start + vector_end + i)
}

#[cfg(test)]
mod candidate_tests {
    use super::{Sampler, SamplerScratch};

    #[test]
    fn disabled_top_k_keeps_every_candidate() {
        let ids = [11u32, 3, 42, 7, 19];
        let vals = [2.0f32, 1.5, 1.0, 0.5, 0.0];
        let mut scratch = SamplerScratch::new(16);
        let full = Sampler { top_k: 0, ..Sampler::default() };
        let dist = full.distribution_from_candidates(&ids, &vals, &mut scratch);

        assert_eq!(dist.0.iter().map(|c| c.0).collect::<Vec<_>>(), [3, 7, 11, 19, 42]);
        let den: f64 = vals.iter().map(|&v| f64::from(v).exp()).sum();
        for (id, val) in ids.iter().zip(vals) {
            let got = dist.0.iter().find(|c| c.0 == *id).map_or(0.0, |c| c.1);
            let want = f64::from(val).exp() / den;
            assert!((got - want).abs() < 1e-3, "token {id}: {got} vs {want}");
        }

        let cut = Sampler { top_k: 2, ..Sampler::default() };
        let dist = cut.distribution_from_candidates(&ids, &vals, &mut scratch);
        assert_eq!(dist.0.iter().map(|c| c.0).collect::<Vec<_>>(), [3, 11]);
    }
}
