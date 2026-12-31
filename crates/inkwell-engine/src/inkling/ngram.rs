//! Zero-VRAM adaptive prompt-lookup n-gram drafter for Inkling-2-Mini.
//!
//! Searches backwards through the prompt + emitted token history for the most
//! recent suffix match of length `n` in `min_n..=max_n`, proposing up to
//! `max_k` following tokens on a hit and returning an empty slice on a miss
//! (so the engine runs `B = 1` with zero wasted verify overhead).

/// Host-side token history for prompt-lookup n-gram drafting (`0 MiB` VRAM).
#[derive(Debug, Default)]
pub(super) struct NgramDrafter {
    history: Vec<u32>,
    min_n: usize,
    max_n: usize,
    max_search: usize,
}

impl NgramDrafter {
    #[must_use]
    pub(super) fn new() -> Self {
        Self {
            history: Vec::with_capacity(4096),
            min_n: 2,
            max_n: 4,
            max_search: 8192,
        }
    }

    pub(super) fn clear(&mut self) {
        self.history.clear();
    }

    #[allow(dead_code, reason = "used by future prefix-restore truncation")]
    pub(super) fn truncate(&mut self, len: usize) {
        self.history.truncate(len);
    }

    #[allow(dead_code, reason = "diagnostic helper")]
    #[must_use]
    pub(super) fn len(&self) -> usize {
        self.history.len()
    }

    pub(super) fn push(&mut self, token: u32) {
        self.history.push(token);
    }

    pub(super) fn extend(&mut self, tokens: &[u32]) {
        self.history.extend_from_slice(tokens);
    }

    /// Propose up to `max_k` continuation tokens assuming `anchor` is the
    /// latest token (not yet pushed, or already ending `history` if
    /// `anchor_in_history`). Matches longest suffix first (`max_n..=min_n`),
    /// preferring the most recent occurrence.
    #[must_use]
    pub(super) fn propose(&self, anchor: u32, max_k: usize, anchor_in_history: bool) -> Vec<u32> {
        if max_k == 0 {
            return Vec::new();
        }
        let h = &self.history;
        let hlen = h.len();
        let total = if anchor_in_history { hlen } else { hlen + 1 };
        if total < self.min_n {
            return Vec::new();
        }
        let token_at = |i: usize| -> u32 {
            if i < hlen { h[i] } else { anchor }
        };
        let upper_n = self.max_n.min(total);
        for n in (self.min_n..=upper_n).rev() {
            // Need at least 1 token after the matched window to draft.
            if total <= n {
                continue;
            }
            let pat_start = total - n;
            let search_end = pat_start;
            let search_start = search_end.saturating_sub(self.max_search);
            // Only match starts `i` where `i + n < total` (and `i + n < hlen`
            // so the proposed continuation exists in history).
            let max_i = hlen.saturating_sub(n + 1).min(search_end.saturating_sub(1));
            if max_i < search_start {
                continue;
            }
            let mut i = max_i;
            loop {
                let mut matched = true;
                for j in 0..n {
                    if h[i + j] != token_at(pat_start + j) {
                        matched = false;
                        break;
                    }
                }
                if matched {
                    let avail = hlen - (i + n);
                    let take = max_k.min(avail);
                    return h[i + n..i + n + take].to_vec();
                }
                if i == search_start {
                    break;
                }
                i -= 1;
            }
        }
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::NgramDrafter;

    #[test]
    fn finds_most_recent_longest_suffix_match() {
        let mut ng = NgramDrafter::new();
        ng.extend(&[10, 20, 30, 40, 50, 10, 20, 30, 99, 100, 10, 20]);
        // Suffix [10, 20, 30] matches most recent occurrence at [5..8] -> [99, 100].
        assert_eq!(ng.propose(30, 2, false), vec![99, 100]);
        // With anchor already at tail of history:
        ng.push(30);
        assert_eq!(ng.propose(30, 2, true), vec![99, 100]);
        // Non-matching suffix returns empty (falls back to B=1).
        assert!(ng.propose(777, 3, false).is_empty());
    }
}
