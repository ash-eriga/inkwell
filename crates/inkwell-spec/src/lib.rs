//! Speculative-decode drafter: prompt look-up over the committed context.
//!
//! Per round, the drafter proposes up to `k` tokens from the nearest
//! earlier occurrence of the context's last `n - 1` tokens. The target
//! model then verifies them in one pass and the longest agreeing
//! prefix is committed. This crate is host-side and allocation-light:
//! the draft never copies the context.

/// Anything that can propose `<= k` draft tokens given the committed
/// tail of context.
pub trait Draft {
    /// Propose draft tokens (already sampled).
    fn propose(&mut self, tail: &[u32], k: usize) -> Vec<u32>;
}

/// A trivial ngram/lookup drafter: repeats the last `n` - 1 tokens'
/// continuation if the pattern occurred before.
#[derive(Debug)]
pub struct NgramDraft {
    /// pattern length used for lookup
    pub n: usize,
}

impl NgramDraft {
    /// `n` = pattern length (e.g. 3).
    #[must_use]
    pub fn new(n: usize) -> Self {
        Self { n }
    }
}

/// Token at `idx` in the virtual concatenation `context ++ drafted`.
#[inline]
fn tok_at(context: &[u32], drafted: &[u32], idx: usize) -> u32 {
    if idx < context.len() { context[idx] } else { drafted[idx - context.len()] }
}

/// Lanes compared per step by [`RevMatches`].
const LANES: usize = 32;

/// Reverse iterator over the indices of `target` in `s[..end]`, newest first.
///
/// [`LANES`] tokens are compared per step and the result collapsed into a
/// bitmask, and the unconsumed bits are kept between calls, so enumerating
/// *every* occurrence of a token costs one pass over `s` however many there
/// are. Restarting a nearest-occurrence scan per candidate is what makes a
/// lookup on a dense-but-never-matching context quadratic.
#[derive(Debug)]
struct RevMatches<'a> {
    s: &'a [u32],
    target: u32,
    /// exclusive end of the region not yet loaded into `mask`
    end: usize,
    /// index of the lowest lane covered by `mask`
    base: usize,
    /// matching lanes of the current block, bit `j` == `base + j`
    mask: u64,
}

impl<'a> RevMatches<'a> {
    #[inline]
    fn new(s: &'a [u32], target: u32, end: usize) -> Self {
        let end = end.min(s.len());
        let mut it = Self { s, target, end, base: 0, mask: 0 };
        // The newest `end % LANES` tokens form a short head; scanning them
        // first keeps nearest-first order and leaves every later block aligned
        // to a fixed `LANES` length the compiler can compare in vectors.
        let head = end % LANES;
        if head != 0 {
            it.base = end - head;
            it.end = it.base;
            let mut mask = 0u64;
            for (lane, &t) in s[it.base..end].iter().enumerate() {
                mask |= u64::from(t == target) << lane;
            }
            it.mask = mask;
        }
        it
    }

    /// Load the next aligned block into `mask`; `false` when it is exhausted.
    #[inline]
    fn refill(&mut self) -> bool {
        if self.end == 0 {
            return false;
        }
        self.end -= LANES;
        self.base = self.end;
        let block: &[u32; LANES] = self.s[self.base..self.base + LANES]
            .try_into()
            .expect("LANES tokens are in range");
        let mut mask = 0u64;
        for (lane, &t) in block.iter().enumerate() {
            mask |= u64::from(t == self.target) << lane;
        }
        self.mask = mask;
        true
    }
}

impl Iterator for RevMatches<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        loop {
            if self.mask != 0 {
                let lane = (u64::BITS - 1 - self.mask.leading_zeros()) as usize;
                self.mask &= !(1u64 << lane);
                return Some(self.base + lane);
            }
            if !self.refill() {
                return None;
            }
        }
    }
}

/// Whether the `plen`-token gram starting at `a` equals the one at `b`.
#[inline]
fn gram_matches(context: &[u32], drafted: &[u32], a: usize, b: usize, plen: usize) -> bool {
    // Token-by-token: prompt lookup uses grams of 1..=8 tokens, where the
    // explicit compares beat the `memcmp` call a slice comparison compiles
    // to, and every candidate pays this cost.
    if a + plen <= context.len() && b + plen <= context.len() {
        return (0..plen).all(|j| context[a + j] == context[b + j]);
    }
    (0..plen).all(|j| tok_at(context, drafted, a + j) == tok_at(context, drafted, b + j))
}

impl Draft for NgramDraft {
    /// Prompt-lookup: find the nearest earlier occurrence of the tail's
    /// (`n`-1)-gram and continue from there, feeding each proposed token
    /// back so the window slides over the draft too. No context copy:
    /// the search reads `context` and only the `<= k` drafted tokens.
    fn propose(&mut self, context: &[u32], k: usize) -> Vec<u32> {
        let n = self.n;
        if n < 2 || k == 0 {
            return Vec::new();
        }
        let plen = n - 1;
        let boundary = context.len();
        let mut out: Vec<u32> = Vec::with_capacity(k.min(boundary.saturating_sub(plen)));
        while out.len() < k {
            let total = boundary + out.len();
            if total < plen + 1 {
                break;
            }
            let tail_start = total - plen;
            // The nearest earlier occurrence wins, so candidates are examined
            // newest first. They are filtered on the *last* token of the
            // pattern rather than the first: a pattern's first token is often
            // one of the most frequent tokens in the context (whitespace, a
            // recurring filler), which made a first-token filter walk every
            // candidate only to fail on a later token. Any token of the gram
            // is a valid filter, so no match is lost.
            let anchor = plen - 1;
            let token = tok_at(context, &out, tail_start + anchor);
            let mut next = None;
            // Drafted candidates first: at most `k` of them.
            let draft_end = out.len().saturating_sub(plen - anchor);
            for d in RevMatches::new(&out, token, draft_end) {
                if boundary + d < anchor {
                    break; // `i = boundary + d - anchor` would underflow
                }
                let i = boundary + d - anchor;
                if gram_matches(context, &out, i, tail_start, plen) {
                    next = Some(tok_at(context, &out, i + plen));
                    break;
                }
            }
            // Context candidates: one reverse sweep that keeps its position
            // across candidates, so a token that occurs at every other index
            // costs one pass instead of one rescan per candidate.
            if next.is_none() {
                for p in RevMatches::new(context, token, tail_start + anchor) {
                    if p < anchor {
                        break;
                    }
                    let i = p - anchor;
                    if gram_matches(context, &out, i, tail_start, plen) {
                        next = Some(tok_at(context, &out, i + plen));
                        break;
                    }
                }
            }
            match next {
                Some(t) => out.push(t),
                None => break,
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx_4096_with_match_near_end() -> Vec<u32> {
        let mut ctx: Vec<u32> = (0..4096u32).map(|i| 1000 + (i * 7) % 500).collect();
        // tail is [7, 8, 9] at the very end.
        ctx[4093] = 7;
        ctx[4094] = 8;
        ctx[4095] = 9;
        // remove every other [7,8,9] occurrence ...
        for i in 0..4090 {
            if ctx[i] == 7 && ctx[i + 1] == 8 && ctx[i + 2] == 9 {
                ctx[i] = 1234;
            }
        }
        // ... then plant the nearest earlier occurrence near the end,
        // continuing with 42, so nearest-match lookup hits after ~20 steps.
        ctx[4070] = 7;
        ctx[4071] = 8;
        ctx[4072] = 9;
        ctx[4073] = 42;
        ctx
    }

    /// Reference spec, deliberately naive: at every step the nearest earlier
    /// occurrence of the current `plen`-gram in `context ++ out` wins, whoever
    /// it belongs to. Linear per step, no bitmask, no boundary handling.
    fn naive_propose(context: &[u32], n: usize, k: usize) -> Vec<u32> {
        if n < 2 || k == 0 {
            return Vec::new();
        }
        let plen = n - 1;
        let mut out: Vec<u32> = Vec::new();
        while out.len() < k {
            let virt: Vec<u32> = context.iter().chain(out.iter()).copied().collect();
            let total = virt.len();
            if total < plen + 1 {
                break;
            }
            let tail_start = total - plen;
            let mut next = None;
            for i in (0..tail_start).rev() {
                if virt[i..i + plen] == virt[tail_start..] {
                    next = Some(virt[i + plen]);
                    break;
                }
            }
            match next {
                Some(t) => out.push(t),
                None => break,
            }
        }
        out
    }

    #[test]
    fn rev_matches_agrees_with_rposition() {
        for len in 0..80usize {
            let mut s = vec![100u32; len];
            // every planted position, at every alignment of the 32-lane blocks
            for at in 0..len {
                s.fill(100);
                s[at] = 7;
                assert_eq!(
                    RevMatches::new(&s, 7, len).next(),
                    Some(at),
                    "len={len} at={at}"
                );
                assert_eq!(RevMatches::new(&s, 7, len).collect::<Vec<_>>(), vec![at]);
            }
            // many hits per block: enumeration must be newest-first and exact
            s.fill(100);
            for at in (0..len).step_by(3) {
                s[at] = 7;
            }
            let want: Vec<usize> = (0..len).rev().filter(|&i| s[i] == 7).collect();
            assert_eq!(RevMatches::new(&s, 7, len).collect::<Vec<_>>(), want, "len={len}");
            assert_eq!(
                RevMatches::new(&s, 7, len).next(),
                s.iter().rposition(|&t| t == 7),
                "len={len}"
            );
            // `end` keeps the scan inside the prefix
            for end in [0usize, 1.min(len), len / 2, len] {
                let want: Vec<usize> = (0..end).rev().filter(|&i| s[i] == 7).collect();
                assert_eq!(RevMatches::new(&s, 7, end).collect::<Vec<_>>(), want, "len={len}");
            }
            s.fill(100);
            assert_eq!(RevMatches::new(&s, 7, len).next(), None, "len={len} miss");
        }
    }

    #[test]
    fn nearest_draft_hit_wins_over_an_earlier_context_hit() {
        // From step 2 on the nearest occurrence of the tail token is a drafted
        // one, which is newer than any occurrence in the context.
        let mut d = NgramDraft::new(2);
        assert_eq!(d.propose(&[1, 2, 1], 6), vec![2, 1, 2, 1, 2, 1]);
    }

    #[test]
    fn adversarial_dense_first_token_returns_empty() {
        // The tail's first token (`0`) occurs at every even index, but the
        // full 3-gram `[0, 0, 0]` never does: the lookup must examine every
        // candidate and still report no match.
        let mut ctx: Vec<u32> = (0..4096u32).map(|i| i % 2).collect();
        ctx[4092] = 0;
        ctx[4093] = 0;
        ctx[4094] = 0;
        ctx[4095] = 999;
        let mut d = NgramDraft::new(4);
        assert_eq!(d.propose(&ctx, 8), Vec::<u32>::new());
        assert_eq!(d.propose(&ctx, 8), naive_propose(&ctx, 4, 8));
    }

    #[test]
    fn gram_straddling_context_and_draft_boundary() {
        // n = 4, plen = 3: from step 2 on, the pattern starts inside the
        // context and ends inside the draft, and so do its candidates.
        let ctx = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3];
        let mut d = NgramDraft::new(4);
        assert_eq!(d.propose(&ctx, 8), vec![4, 5, 6, 7, 1, 2, 3, 4]);
        assert_eq!(d.propose(&ctx, 4), vec![4, 5, 6, 7]);
    }

    #[test]
    fn nearest_draft_internal_match_beats_earlier_context_match() {
        // From step 2 the winner starts at index 6, i.e. inside the draft;
        // earlier context candidates are further away.
        let ctx = [1, 0, 0, 0, 0, 0];
        let mut d = NgramDraft::new(2);
        assert_eq!(d.propose(&ctx, 6), vec![0; 6]);
        // A 3-token pattern seen once keeps drafting from the draft itself.
        let mut d = NgramDraft::new(3);
        let expected: Vec<u32> = (0..32).map(|i| [9, 7, 8][i % 3]).collect();
        assert_eq!(d.propose(&[7, 8, 9, 7, 8], 32), expected);
    }

    #[test]
    fn single_token_pattern_tracks_repeats_for_large_k() {
        // n = 2: the whole draft comes from a 1-token pattern, cycling.
        let mut d = NgramDraft::new(2);
        assert_eq!(
            d.propose(&[1, 2, 3, 1, 2, 3], 9),
            vec![1, 2, 3, 1, 2, 3, 1, 2, 3]
        );
        // A degenerate context still fills all of `k` from the draft itself.
        assert_eq!(d.propose(&[5, 5], 64), vec![5u32; 64]);
    }

    #[test]
    fn matches_naive_reference_on_random_contexts() {
        let mut state = 0x1234_5678u32;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for case in 0..2000 {
            let len = (rnd() % 48) as usize;
            let alphabet = 1 + rnd() % 6;
            let ctx: Vec<u32> = (0..len).map(|_| rnd() % alphabet).collect();
            let n = (rnd() % 6) as usize;
            let k = (rnd() % 10) as usize;
            let got = NgramDraft::new(n).propose(&ctx, k);
            assert_eq!(
                got,
                naive_propose(&ctx, n, k),
                "case {case}: ctx={ctx:?} n={n} k={k}"
            );
        }
    }

    #[test]
    fn n_zero_returns_empty() {
        let mut d = NgramDraft::new(0);
        assert_eq!(d.propose(&[1, 2, 3], 4), Vec::<u32>::new());
    }

    #[test]
    fn n_one_returns_empty() {
        let mut d = NgramDraft::new(1);
        assert_eq!(d.propose(&[1, 2, 3], 4), Vec::<u32>::new());
    }

    #[test]
    fn empty_context_returns_empty() {
        let mut d = NgramDraft::new(4);
        assert_eq!(d.propose(&[], 8), Vec::<u32>::new());
    }

    #[test]
    fn k_zero_returns_empty() {
        let mut d = NgramDraft::new(3);
        assert_eq!(d.propose(&[1, 2, 3, 1, 2], 0), Vec::<u32>::new());
    }

    #[test]
    fn nearest_match_wins_over_earlier_match() {
        // [1,2] at index 0 continues with 10; at index 4 continues with 20.
        let ctx = [1, 2, 10, 50, 1, 2, 20, 60, 1, 2];
        let mut d = NgramDraft::new(3);
        assert_eq!(d.propose(&ctx, 1), vec![20]);
    }

    #[test]
    fn multi_token_continuation_slides_the_window() {
        let ctx = [1, 2, 3, 4, 5, 1, 2];
        let mut d = NgramDraft::new(3);
        assert_eq!(d.propose(&ctx, 3), vec![3, 4, 5]);
    }

    #[test]
    fn no_match_returns_empty() {
        let ctx = [1, 2, 3];
        let mut d = NgramDraft::new(3);
        assert_eq!(d.propose(&ctx, 4), Vec::<u32>::new());
    }

    #[test]
    fn draft_is_capped_at_k() {
        let ctx: Vec<u32> = (0..64u32).collect();
        let mut d = NgramDraft::new(2);
        // [0..63] repeated once so every bigram has a follower
        let mut ctx2 = ctx.clone();
        ctx2.extend(ctx.iter().copied());
        assert_eq!(d.propose(&ctx2, 5).len(), 5);
    }

    #[test]
    fn repeated_calls_are_stateless() {
        let ctx = [1, 2, 3, 4, 5, 1, 2];
        let mut d = NgramDraft::new(3);
        let a = d.propose(&ctx, 3);
        let b = d.propose(&ctx, 3);
        assert_eq!(a, vec![3, 4, 5]);
        assert_eq!(a, b);
    }

    #[test]
    fn exact_wire_format_via_trait_object() {
        let mut d: Box<dyn Draft> = Box::new(NgramDraft::new(2));
        assert_eq!(d.propose(&[9, 7, 9, 7], 1), vec![9]);
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_ngram_propose_4k() {
        let ctx = ctx_4096_with_match_near_end();
        let mut d = NgramDraft::new(4);
        let n = 1000u32;
        let t = std::time::Instant::now();
        let mut sink = 0usize;
        for _ in 0..n {
            sink += d.propose(&ctx, 8).len();
        }
        let elapsed = t.elapsed().as_secs_f64() * 1e6;
        println!(
            "bench_ngram_propose_4k match: {:.2} us/call ({sink} tokens)",
            elapsed / f64::from(n)
        );

        // no-match case: last 3 tokens never appear earlier
        let mut ctx2 = ctx.clone();
        ctx2[4093] = 60_001;
        ctx2[4094] = 60_002;
        ctx2[4095] = 60_003;
        let t = std::time::Instant::now();
        let mut sink = 0usize;
        for _ in 0..n {
            sink += d.propose(&ctx2, 8).len();
        }
        let elapsed = t.elapsed().as_secs_f64() * 1e6;
        println!(
            "bench_ngram_propose_4k no-match: {:.2} us/call ({sink} tokens)",
            elapsed / f64::from(n)
        );

        // Adversarial case: a 4096-token context of alternating `[0, 1]` with
        // a tail whose first token (`0`) occurs at every even index but whose
        // full 3-gram `[0, 0, 0]` never occurs. A lookup that restarts its
        // backward scan at each candidate visits ~2048 candidates and each
        // scan walks most of the array again.
        let mut ctx3: Vec<u32> = (0..4096u32).map(|i| i % 2).collect();
        ctx3[4092] = 0;
        ctx3[4093] = 0;
        ctx3[4094] = 0;
        ctx3[4095] = 999;
        let mut d = NgramDraft::new(4);
        assert_eq!(d.propose(&ctx3, 8), Vec::<u32>::new(), "adversarial case must miss");
        let t = std::time::Instant::now();
        let mut sink = 0usize;
        for _ in 0..n {
            sink += d.propose(&ctx3, 8).len();
        }
        let elapsed = t.elapsed().as_secs_f64() * 1e6;
        println!(
            "bench_ngram_propose_4k adversarial: {:.2} us/call ({sink} tokens)",
            elapsed / f64::from(n)
        );
    }
}
