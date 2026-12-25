//! Token constraints: a packed vocabulary bitmask, additive logit biases and
//! the state-machine contract a grammar implements to steer decoding.

use super::simd::{argmax, argmax_finite, finite_max};
use super::{SampleDist, Sampler, SamplerScratch};

/// Vocabulary ids covered by one mask word.
const WORD_BITS: usize = 32;

/// A set of allowed token ids: bit `id & 31` of `words[id >> 5]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenBitmask {
    words: Vec<u32>,
    vocab_size: usize,
}

impl TokenBitmask {
    /// A mask over `vocab_size` ids that allows nothing.
    #[must_use]
    pub fn new(vocab_size: usize) -> Self {
        Self {
            words: vec![0; vocab_size.div_ceil(WORD_BITS)],
            vocab_size,
        }
    }

    /// Number of ids the mask covers.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Allow every id below the vocabulary size.
    pub fn allow_all(&mut self) {
        self.words.fill(u32::MAX);
        let tail = self.vocab_size % WORD_BITS;
        if tail != 0 {
            if let Some(last) = self.words.last_mut() {
                *last = (1 << tail) - 1;
            }
        }
    }

    /// Disallow every id.
    pub fn clear(&mut self) {
        self.words.fill(0);
    }

    /// Copy mask bits from `other`, truncating or zero-padding if sizes differ.
    pub(crate) fn copy_from(&mut self, other: &Self) {
        let shared = self.words.len().min(other.words.len());
        self.words[..shared].copy_from_slice(&other.words[..shared]);
        if self.words.len() > shared {
            self.words[shared..].fill(0);
        }
        let tail = self.vocab_size % WORD_BITS;
        if tail != 0 {
            if let Some(last) = self.words.last_mut() {
                *last &= (1 << tail) - 1;
            }
        }
    }

    /// Allow `id`; ids past the vocabulary are ignored.
    pub fn set(&mut self, id: u32) {
        if (id as usize) < self.vocab_size {
            self.words[(id >> 5) as usize] |= 1 << (id & 31);
        }
    }

    /// Disallow `id`; ids past the vocabulary are ignored.
    pub fn unset(&mut self, id: u32) {
        if (id as usize) < self.vocab_size {
            self.words[(id >> 5) as usize] &= !(1 << (id & 31));
        }
    }

    /// Whether `id` is allowed; ids past the vocabulary never are.
    #[must_use]
    pub fn allows(&self, id: u32) -> bool {
        self.words
            .get((id >> 5) as usize)
            .is_some_and(|word| word & (1 << (id & 31)) != 0)
    }

    /// The allowed id when exactly one is allowed.
    #[must_use]
    pub fn single_allowed(&self) -> Option<u32> {
        let mut live = self.words.iter().filter(|word| **word != 0);
        let word = live.next()?;
        if word.is_power_of_two() && live.next().is_none() {
            self.first_allowed()
        } else {
            None
        }
    }

    /// The lowest allowed id.
    #[must_use]
    pub fn first_allowed(&self) -> Option<u32> {
        let (at, word) = self.words.iter().enumerate().find(|(_, word)| **word != 0)?;
        let base = u32::try_from(at * WORD_BITS).ok()?;
        Some(base + word.trailing_zeros())
    }

    /// Whether any id below `prefix_len` is allowed.
    #[must_use]
    pub fn intersects_prefix(&self, prefix_len: usize) -> bool {
        let len = prefix_len.min(self.vocab_size);
        let (full, tail) = (len / WORD_BITS, len % WORD_BITS);
        self.words[..full].iter().any(|word| *word != 0)
            || (tail != 0 && self.words[full] & ((1 << tail) - 1) != 0)
    }

    /// Set every disallowed logit to negative infinity. Logits past the
    /// mask's vocabulary are disallowed.
    pub fn apply_to_logits(&self, logits: &mut [f32]) {
        for (at, chunk) in logits.chunks_mut(WORD_BITS).enumerate() {
            match self.words.get(at).copied().unwrap_or(0) {
                u32::MAX => {}
                0 => chunk.fill(f32::NEG_INFINITY),
                word => {
                    for (bit, logit) in chunk.iter_mut().enumerate() {
                        if word & (1 << bit) == 0 {
                            *logit = f32::NEG_INFINITY;
                        }
                    }
                }
            }
        }
    }

    /// Mask `logits` and return the best allowed id (the lowest on ties). When
    /// no allowed logit is finite this falls back to [`Self::first_allowed`],
    /// so `None` means the mask allows nothing.
    #[must_use]
    pub fn argmax(&self, logits: &mut [f32]) -> Option<u32> {
        self.apply_to_logits(logits);
        let best = if logits.is_empty() {
            None
        } else {
            Some(argmax(logits))
                .filter(|&at| logits[at].is_finite())
                .or_else(|| argmax_finite(logits))
        };
        best.and_then(|at| u32::try_from(at).ok())
            .or_else(|| self.first_allowed())
    }
}

impl Sampler {
    /// Mask `logits` (after penalties) and materialize the distribution over
    /// the allowed ids. When no allowed logit is finite, all mass goes to
    /// [`TokenBitmask::first_allowed`], so `None` means the mask allows
    /// nothing.
    #[must_use]
    pub fn distribution_masked(
        &self,
        logits: &mut [f32],
        mask: &TokenBitmask,
        scratch: &mut SamplerScratch,
    ) -> Option<SampleDist> {
        mask.apply_to_logits(logits);
        if finite_max(logits).is_some() {
            Some(self.distribution(logits, scratch))
        } else {
            mask.first_allowed().map(SampleDist::deterministic)
        }
    }
}

/// Additive per-token logit adjustments.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LogitBias {
    /// `(token id, bias)` pairs; repeated ids accumulate
    pub entries: Vec<(u32, f32)>,
}

impl LogitBias {
    /// Add each bias to its logit; ids past the slice are ignored.
    pub fn apply_to_logits(&self, logits: &mut [f32]) {
        for &(id, bias) in &self.entries {
            if let Some(logit) = logits.get_mut(id as usize) {
                *logit += bias;
            }
        }
    }
}

/// A state machine over emitted tokens that restricts what may come next.
///
/// Speculative decoding advances the constraint over tentative tokens and then
/// rolls it back, so a checkpoint must stay valid until the state it names is
/// itself rolled back, and may be restored more than once.
pub trait TokenConstraint: std::fmt::Debug {
    /// Name the current state so [`Self::rollback`] can return to it.
    fn checkpoint(&self) -> usize;

    /// Return to a state named by an earlier [`Self::checkpoint`].
    fn rollback(&mut self, checkpoint: usize);

    /// Write the ids allowed next into `mask`, which arrives cleared. Return
    /// `false` when the state is unconstrained; `mask` is then ignored.
    fn fill_mask(&self, mask: &mut TokenBitmask) -> bool;

    /// Consume one emitted token.
    fn advance(&mut self, token: u32);

    /// Whether the constraint has been fully satisfied.
    fn is_complete(&self) -> bool;
}

#[cfg(test)]
mod tests {
    use super::{LogitBias, TokenBitmask, TokenConstraint};
    use crate::{Rng, SampleDist, Sampler, SamplerScratch};

    fn mask_of(vocab: usize, ids: &[u32]) -> TokenBitmask {
        let mut mask = TokenBitmask::new(vocab);
        for &id in ids {
            mask.set(id);
        }
        mask
    }

    fn fixture_logits(vocab: u16) -> Vec<f32> {
        (0..vocab).map(|i| f32::from(i * 37 % 101) * 0.05).collect()
    }

    #[test]
    fn allow_all_leaves_tail_bits_clear() {
        for vocab in [0_usize, 1, 31, 32, 33, 64, 100] {
            let mut mask = TokenBitmask::new(vocab);
            mask.allow_all();
            assert_eq!(mask.vocab_size(), vocab);
            let allowed = (0..200_u32).filter(|&id| mask.allows(id)).count();
            assert_eq!(allowed, vocab);
            let bits: u32 = mask.words.iter().map(|word| word.count_ones()).sum();
            assert_eq!(bits as usize, vocab);
            mask.clear();
            assert_eq!(mask.first_allowed(), None);
        }
    }

    #[test]
    fn set_and_unset_are_bounds_checked() {
        let mut mask = mask_of(40, &[0, 31, 32, 39, 40, 63, u32::MAX]);
        let allowed: Vec<_> = (0..70).filter(|&id| mask.allows(id)).collect();
        assert_eq!(allowed, [0, 31, 32, 39]);
        assert!(!mask.allows(u32::MAX));
        for id in [0, 32, 40, u32::MAX] {
            mask.unset(id);
        }
        let allowed: Vec<_> = (0..70).filter(|&id| mask.allows(id)).collect();
        assert_eq!(allowed, [31, 39]);
    }

    #[test]
    fn single_and_first_allowed() {
        assert_eq!(mask_of(100, &[]).single_allowed(), None);
        for id in [0, 31, 32, 99] {
            let mask = mask_of(100, &[id]);
            assert_eq!(mask.single_allowed(), Some(id));
            assert_eq!(mask.first_allowed(), Some(id));
        }
        for ids in [[3, 4], [3, 80]] {
            let mask = mask_of(100, &ids);
            assert_eq!(mask.single_allowed(), None);
            assert_eq!(mask.first_allowed(), Some(3));
        }
    }

    #[test]
    fn prefix_intersection_is_exact_at_word_edges() {
        for id in [0_u32, 5, 31, 32, 63, 64, 99] {
            let mask = mask_of(100, &[id]);
            for prefix in 0..140 {
                assert_eq!(mask.intersects_prefix(prefix), (id as usize) < prefix, "{id} {prefix}");
            }
        }
    }

    #[test]
    fn mask_application_matches_allows() {
        let mut mask = mask_of(100, &[1, 70, 99]);
        // A full word and an empty one exercise both fast paths.
        for id in 0..32 {
            mask.set(id);
        }
        for len in [0_usize, 10, 64, 90, 100, 150] {
            let mut logits = vec![2.0_f32; len];
            mask.apply_to_logits(&mut logits);
            for (id, logit) in (0_u32..).zip(&logits) {
                let expected = if mask.allows(id) { 2.0 } else { f32::NEG_INFINITY };
                assert_eq!(logit.to_bits(), expected.to_bits(), "id {id} of {len}");
            }
        }
    }

    #[test]
    fn masked_argmax_falls_back_to_the_first_allowed_id() {
        let mask = mask_of(8, &[2, 3, 6]);
        assert_eq!(mask.argmax(&mut [9.0, 8.0, 1.0, 4.0, 7.0, 7.0, 4.0, 7.0]), Some(3));
        assert_eq!(mask.argmax(&mut [9.0, 8.0, f32::NAN, -4.0, 7.0, 7.0, -5.0, 7.0]), Some(3));
        assert_eq!(mask.argmax(&mut [f32::NAN; 8]), Some(2));
        assert_eq!(mask.argmax(&mut [f32::NEG_INFINITY; 8]), Some(2));
        assert_eq!(TokenBitmask::new(8).argmax(&mut [1.0; 8]), None);
    }

    #[test]
    fn bias_ignores_ids_past_the_logits() {
        let bias = LogitBias { entries: vec![(1, 2.5), (3, -1.0), (1, 0.5), (4, 9.0), (u32::MAX, 9.0)] };
        let mut logits = [1.0_f32; 4];
        bias.apply_to_logits(&mut logits);
        assert_eq!(logits.map(f32::to_bits), [1.0_f32, 4.0, 1.0, 0.0].map(f32::to_bits));
    }

    #[test]
    fn deterministic_accepts_only_its_token() {
        let p = SampleDist::deterministic(7);
        assert_eq!(p.prob(7).to_bits(), 1.0_f64.to_bits());
        assert_eq!(p.prob(3).to_bits(), 0.0_f64.to_bits());
        let sampler = Sampler::default();
        let broad = sampler.distribution(&[0.0; 16], &mut SamplerScratch::new(16));
        let mut rng = Rng::new(5);
        for _ in 0..1000 {
            assert_eq!(p.sample(&mut rng), 7);
            assert_eq!(p.verify(&p, 7, &mut rng), Ok(()));
            assert_eq!(p.verify(&broad, 7, &mut rng), Ok(()));
            assert_eq!(p.verify(&broad, 3, &mut rng), Err(7));
            assert_eq!(p.verify(&SampleDist::deterministic(3), 3, &mut rng), Err(7));
        }
    }

    #[test]
    fn full_mask_preserves_the_unconstrained_distribution() {
        let logits = fixture_logits(300);
        let mut mask = TokenBitmask::new(logits.len());
        mask.allow_all();
        for (temperature, top_k, top_p, min_p) in
            [(1.0, 0, 1.0, 0.0), (0.7, 20, 0.95, 0.05), (1.3, 0, 0.9, 0.0), (0.0, 0, 1.0, 0.0)]
        {
            let sampler = Sampler { top_k, top_p, min_p, temperature };
            let mut scratch = SamplerScratch::new(top_k);
            let free = sampler.distribution(&logits, &mut scratch);
            let masked = sampler
                .distribution_masked(&mut logits.clone(), &mask, &mut scratch)
                .expect("the mask allows every id");
            for id in 0..300 {
                assert_eq!(free.prob(id).to_bits(), masked.prob(id).to_bits());
            }
        }
    }

    #[test]
    fn partial_mask_renormalizes_the_allowed_mass() {
        let logits = fixture_logits(100);
        let ids = [2, 33, 64, 98];
        let mask = mask_of(100, &ids);
        let sampler = Sampler::default();
        let mut scratch = SamplerScratch::new(64);
        let free = sampler.distribution(&logits, &mut scratch);
        let masked = sampler
            .distribution_masked(&mut logits.clone(), &mask, &mut scratch)
            .expect("the mask allows four ids");
        let allowed: f64 = ids.iter().map(|&id| free.prob(id)).sum();
        for id in 0..100 {
            let expected = if ids.contains(&id) { free.prob(id) / allowed } else { 0.0 };
            assert!((masked.prob(id) - expected).abs() < 1e-5);
        }
        let fallback = sampler
            .distribution_masked(&mut [f32::NAN; 100], &mask, &mut scratch)
            .expect("the mask allows four ids");
        assert_eq!(fallback.prob(2).to_bits(), 1.0_f64.to_bits());
        let empty = TokenBitmask::new(100);
        assert!(sampler.distribution_masked(&mut logits.clone(), &empty, &mut scratch).is_none());
    }

    /// Accepts a fixed sequence, then anything.
    #[derive(Debug)]
    struct Literal {
        target: Vec<u32>,
        seen: Vec<u32>,
    }

    impl TokenConstraint for Literal {
        fn checkpoint(&self) -> usize {
            self.seen.len()
        }

        fn rollback(&mut self, checkpoint: usize) {
            self.seen.truncate(checkpoint);
        }

        fn fill_mask(&self, mask: &mut TokenBitmask) -> bool {
            let next = self.target.get(self.seen.len());
            if let Some(&id) = next {
                mask.set(id);
            }
            next.is_some()
        }

        fn advance(&mut self, token: u32) {
            self.seen.push(token);
        }

        fn is_complete(&self) -> bool {
            self.seen.len() >= self.target.len()
        }
    }

    #[test]
    fn constraint_forces_tokens_and_replays_after_rollback() {
        let mut literal = Literal { target: vec![9, 4, 7], seen: Vec::new() };
        let constraint: &mut dyn TokenConstraint = &mut literal;
        let mut mask = TokenBitmask::new(16);
        let mut forced = |constraint: &dyn TokenConstraint| {
            mask.clear();
            constraint.fill_mask(&mut mask).then(|| mask.single_allowed()).flatten()
        };
        assert_eq!(forced(constraint), Some(9));
        constraint.advance(9);
        let checkpoint = constraint.checkpoint();
        for _ in 0..2 {
            assert_eq!(forced(constraint), Some(4));
            constraint.advance(4);
            assert_eq!(forced(constraint), Some(7));
            assert!(!constraint.is_complete());
            constraint.advance(7);
            assert!(constraint.is_complete());
            assert_eq!(forced(constraint), None);
            constraint.rollback(checkpoint);
            assert!(!constraint.is_complete());
        }
        assert_eq!(literal.seen, [9]);
    }
}
