

/// Reusable per-request sampling memory.
#[derive(Debug, Default)]
pub struct SamplerScratch {
    /// the bounded min-heap of packed `(key, id)` candidates
    pub(super) heap: Vec<u64>,
    /// `(id, weight)` survivors of the cut, descending by weight
    pub(super) cand: Vec<(u32, f32)>,
}

/// Upper bound on preallocated scratch capacity for an untrusted `top_k`.
const MAX_SCRATCH_CAPACITY: usize = 1_048_576;

impl SamplerScratch {
    /// Scratch sized for a `top_k` cut (at least 64 slots, capped so an
    /// absurd request cannot abort on a huge preallocation).
    #[must_use]
    pub fn new(top_k: usize) -> Self {
        let capacity = top_k.clamp(64, MAX_SCRATCH_CAPACITY);
        Self {
            heap: Vec::with_capacity(capacity),
            cand: Vec::with_capacity(capacity),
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
    pub(super) fn top_k_pass(&mut self, logits: &[f32], k: usize) -> f32 {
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
            #[cfg(target_arch = "x86_64")]
            {
                i = if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 is available and the heap is full.
                    unsafe { self.scan_top_k_avx2(logits, i) }
                } else {
                    // SAFETY: SSE2 is baseline on x86-64 and the heap is full.
                    unsafe { self.scan_top_k_sse2(logits, i) }
                };
            }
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

    /// Keep the best `k` finite `(id, logit)` pairs from a pre-filtered
    /// candidate list (sentinel `u32::MAX` or non-finite values are skipped).
    #[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
    pub(super) fn top_k_candidates(&mut self, ids: &[u32], vals: &[f32], k: usize) -> f32 {
        self.heap.clear();
        self.cand.clear();
        let mut idx = 0usize;
        let n = ids.len().min(vals.len());
        while idx < n && self.heap.len() < k {
            let id = ids[idx];
            let l = vals[idx];
            idx += 1;
            if id == u32::MAX || !l.is_finite() {
                continue;
            }
            self.heap.push(pack(l, id));
        }
        if self.heap.len() == k {
            self.build_heap();
            let mut packed_worst = self.heap[0];
            while idx < n {
                let id = ids[idx];
                let l = vals[idx];
                idx += 1;
                if id == u32::MAX || !l.is_finite() {
                    continue;
                }
                let p = pack(l, id);
                if p < packed_worst {
                    self.heap[0] = p;
                    self.sift_down(0);
                    packed_worst = self.heap[0];
                }
            }
        }
        self.heap.sort_unstable();
        self.cand.reserve(self.heap.len());
        for &p in &self.heap {
            self.cand.push((p as u32, key_logit((p >> 32) as u32)));
        }
        self.cand.first().map_or(0.0, |c| c.1)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::many_single_char_names, clippy::wildcard_imports, clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    pub(super) unsafe fn scan_top_k_avx2(&mut self, logits: &[f32], mut i: usize) -> usize {
        use core::arch::x86_64::*;
        let mut worst = key_logit((self.heap[0] >> 32) as u32);
        let mut threshold = _mm256_set1_ps(worst);
        while i + 32 <= logits.len() {
            // SAFETY: the entire block is in bounds.
            let (a,b,c,d) = unsafe {
                let p = logits.as_ptr().add(i);
                (
                    _mm256_cmp_ps(_mm256_loadu_ps(p), threshold, _CMP_GT_OQ),
                    _mm256_cmp_ps(_mm256_loadu_ps(p.add(8)), threshold, _CMP_GT_OQ),
                    _mm256_cmp_ps(_mm256_loadu_ps(p.add(16)), threshold, _CMP_GT_OQ),
                    _mm256_cmp_ps(_mm256_loadu_ps(p.add(24)), threshold, _CMP_GT_OQ),
                )
            };
            let hit = _mm256_or_ps(_mm256_or_ps(a,b), _mm256_or_ps(c,d));
            if _mm256_movemask_ps(hit) != 0 {
                let mut mask = _mm256_movemask_ps(a) as u32
                    | (_mm256_movemask_ps(b) as u32) << 8
                    | (_mm256_movemask_ps(c) as u32) << 16
                    | (_mm256_movemask_ps(d) as u32) << 24;
                while mask != 0 {
                    let id = i + mask.trailing_zeros() as usize;
                    let l = logits[id];
                    if l > worst && l.is_finite() {
                        self.heap[0] = pack(l, id as u32);
                        self.sift_down(0);
                        worst = key_logit((self.heap[0] >> 32) as u32);
                    }
                    mask &= mask - 1;
                }
                threshold = _mm256_set1_ps(worst);
            }
            i += 32;
        }
        i
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse2")]
    #[allow(clippy::many_single_char_names, clippy::wildcard_imports, clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    pub(super) unsafe fn scan_top_k_sse2(&mut self, logits: &[f32], mut i: usize) -> usize {
        use core::arch::x86_64::*;
        let mut worst = key_logit((self.heap[0] >> 32) as u32);
        let mut threshold = _mm_set1_ps(worst);
        while i + 16 <= logits.len() {
            // SAFETY: the entire block is in bounds.
            let (a,b,c,d) = unsafe {
                let p = logits.as_ptr().add(i);
                (
                    _mm_cmpgt_ps(_mm_loadu_ps(p), threshold),
                    _mm_cmpgt_ps(_mm_loadu_ps(p.add(4)), threshold),
                    _mm_cmpgt_ps(_mm_loadu_ps(p.add(8)), threshold),
                    _mm_cmpgt_ps(_mm_loadu_ps(p.add(12)), threshold),
                )
            };
            let hit = _mm_or_ps(_mm_or_ps(a,b), _mm_or_ps(c,d));
            if _mm_movemask_ps(hit) != 0 {
                let mut mask = _mm_movemask_ps(a) as u32
                    | (_mm_movemask_ps(b) as u32) << 4
                    | (_mm_movemask_ps(c) as u32) << 8
                    | (_mm_movemask_ps(d) as u32) << 12;
                while mask != 0 {
                    let id = i + mask.trailing_zeros() as usize;
                    let l = logits[id];
                    if l > worst && l.is_finite() {
                        self.heap[0] = pack(l, id as u32);
                        self.sift_down(0);
                        worst = key_logit((self.heap[0] >> 32) as u32);
                    }
                    mask &= mask - 1;
                }
                threshold = _mm_set1_ps(worst);
            }
            i += 16;
        }
        i
    }

    /// Heapify the full buffer once, when the cut first fills.
    pub(super) fn build_heap(&mut self) {
        let n = self.heap.len();
        for at in (0..n / 2).rev() {
            self.sift_down(at);
        }
    }

    /// Push the root down until the max-heap invariant holds.
    pub(super) fn sift_down(&mut self, mut at: usize) {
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

/// Descending sort key for a finite `f32`: the order-reversed monotone `u32`
/// image of its bits, so ascending key order is descending value order.
#[inline]
pub(super) fn desc_key(v: f32) -> u32 {
    let b = v.to_bits();
    !if b & 0x8000_0000 == 0 { b | 0x8000_0000 } else { !b }
}

/// Pack a token id with its descending sort key.
#[inline]
pub(super) fn pack(l: f32, id: u32) -> u64 {
    (u64::from(desc_key(l)) << 32) | u64::from(id)
}

/// Logit behind a [`desc_key`] value (the inverse bijection).
#[inline]
pub(super) fn key_logit(key: u32) -> f32 {
    let asc = !key;
    let bits = if asc & 0x8000_0000 != 0 { asc & 0x7fff_ffff } else { !asc };
    f32::from_bits(bits)
}
