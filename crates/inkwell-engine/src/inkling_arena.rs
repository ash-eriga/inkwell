//! Global exact-size coalescing VRAM byte arena for Inkling's host-paged
//! (`SmartMemory` / desktop) mode.
//!
//! Eliminates both rigid per-layer and 2-tier small/large internal slot
//! padding inside `pool.cache`: every expert is stored at its 256-byte-aligned
//! exact size inside one contiguous `[0, capacity_bytes)` byte arena, and
//! eviction compares marginal exposed miss cost (`cnt * bytes * tier_weight`)
//! against the minimum-value contiguous unprotected span covering `need` bytes:
//! - `tier_rank == 0` (direct-pinned RAM): weight `1` (cheapest miss: zero-copy DMA)
//! - `tier_rank == 1` (anonymous RAM slab): weight `2` (CPU copy + H2D DMA)
//! - `tier_rank == 2` (SSD-only): weight `16` (protects VRAM-only experts from SSD storms)
//!
//! Uses session-boundary decay (`HostTierPager::decay`) so long-resident
//! experts evicted from `SmartMemory` under host RAM pressure are not churned.

use crate::inkling_host_pager::{SlotPlacement, EXPERTS_PER_LAYER};

/// Relative exposed miss cost weight by `SmartMemory::tier_rank` (direct, slab, SSD).
pub(crate) fn tier_miss_weight(rank: u8) -> u64 {
    match rank {
        0 => 1,
        1 => 2,
        _ => 16,
    }
}

/// One contiguous region of `[0, capacity_bytes)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ArenaBlock {
    off: usize,
    len: usize,
    /// Resident `(layer, expert)`, or `None` for a free hole.
    owner: Option<(u8, u8)>,
}

/// Mutable hit/miss/fill-byte accounting passed into arena placement methods.
pub(crate) struct ArenaStats<'a> {
    pub(crate) hits: &'a mut u64,
    pub(crate) misses: &'a mut u64,
    pub(crate) fill_bytes: &'a mut u64,
}

struct SpanCand {
    key: (u64, usize, usize),
    raw: u64,
    l: usize,
    r: usize,
}

/// Global byte-exact coalescing VRAM cache shared across all layers.
#[derive(Clone, Debug)]
pub(crate) struct GlobalArena {
    capacity: usize,
    blocks: Vec<ArenaBlock>,
    /// `loc[layer * 128 + expert]` holds the byte offset inside `pool.cache`.
    loc: Vec<Option<usize>>,
    used_bytes: usize,
    evicted: Vec<(u8, u8)>,
}

impl GlobalArena {
    /// Create an empty arena covering `[0, capacity)` bytes (256 B aligned).
    pub(crate) fn new(capacity: usize, n_layers: usize) -> Self {
        let cap = capacity & !255usize;
        let blocks = if cap > 0 { vec![ArenaBlock { off: 0, len: cap, owner: None }] } else { Vec::new() };
        Self { capacity: cap, blocks, loc: vec![None; n_layers * EXPERTS_PER_LAYER], used_bytes: 0, evicted: Vec::new() }
    }

    /// Call `f(layer, expert)` for every expert currently resident in the arena.
    pub(crate) fn for_each_resident(&self, mut f: impl FnMut(usize, usize)) {
        for b in &self.blocks {
            if let Some((l, e)) = b.owner { f(usize::from(l), usize::from(e)); }
        }
    }

    /// Drain `(layer, expert)` pairs evicted since the last call.
    pub(crate) fn take_evicted(&mut self) -> std::vec::Drain<'_, (u8, u8)> { self.evicted.drain(..) }

    /// Arena byte capacity.
    #[cfg(test)]
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    /// Live expert bytes currently stored in the arena.
    #[cfg(test)]
    pub(crate) fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Byte offset of `(layer, expert)` if resident.
    pub(crate) fn get(&self, layer: usize, expert: usize) -> Option<usize> {
        self.loc.get(layer * EXPERTS_PER_LAYER + expert).copied().flatten()
    }

    /// Resolve one decode or verify visit against the global byte arena using
    /// tier-aware marginal LFU gating (`cnt * bytes * tier_miss_weight`).
    ///
    /// Active experts in `ids` are protected from eviction by other misses in
    /// the same visit. Duplicate ids reuse their first placement.
    #[expect(clippy::too_many_arguments, reason = "takes visit routing, counters, size and tier callbacks")]
    pub(crate) fn resolve_visit_gated(
        &mut self,
        layer: usize,
        ids: &[usize],
        weights: &[u8],
        cnt: &mut [i32],
        stats: &mut ArenaStats<'_>,
        mut expert_bytes: impl FnMut(usize) -> usize,
        tier_rank: impl Fn(usize, usize) -> u8,
    ) -> Vec<SlotPlacement> {
        let cnt_base = layer * EXPERTS_PER_LAYER;
        let mut protected = [false; EXPERTS_PER_LAYER];
        for (i, &e) in ids.iter().enumerate() {
            if e < EXPERTS_PER_LAYER {
                protected[e] = true;
                let w = weights.get(i).copied().unwrap_or(1).max(1);
                cnt[cnt_base + e] = cnt[cnt_base + e].saturating_add(i32::from(w));
            }
        }
        let mut seen: [Option<SlotPlacement>; EXPERTS_PER_LAYER] = [None; EXPERTS_PER_LAYER];
        let mut out = Vec::with_capacity(ids.len());
        for &e in ids {
            if e >= EXPERTS_PER_LAYER {
                out.push(SlotPlacement::Overflow { expert: e });
                continue;
            }
            if let Some(prev) = seen[e] {
                out.push(prev);
                continue;
            }
            let placement = if let Some(off) = self.get(layer, e) {
                *stats.hits = stats.hits.saturating_add(1);
                SlotPlacement::Hit { expert: e, local_slot: 0, cache_off: off }
            } else {
                *stats.misses = stats.misses.saturating_add(1);
                let raw_bytes = expert_bytes(e);
                let need = raw_bytes.next_multiple_of(256).max(256);
                let in_cnt = cnt[cnt_base + e];
                if let Some(off) = self.try_place(layer, e, need, in_cnt, &protected, cnt, &tier_rank) {
                    *stats.fill_bytes = stats.fill_bytes.saturating_add(u64::try_from(raw_bytes).unwrap_or(u64::MAX));
                    SlotPlacement::Fill { expert: e, local_slot: 0, cache_off: off, evicted: None }
                } else {
                    SlotPlacement::Overflow { expert: e }
                }
            };
            seen[e] = Some(placement);
            out.push(placement);
        }
        out
    }

    /// Promote the hottest active experts of `layer` during chunked prefill,
    /// returning `(expert, cache_off)` pairs that must be copied into VRAM.
    /// Updates `cnt`, `hits`, `misses`, and `fill_bytes` using the same
    /// accounting convention as `PoolCache::plan_layer`.
    pub(crate) fn plan_prefill_layer(
        &mut self,
        layer: usize,
        pair_counts: &[usize; EXPERTS_PER_LAYER],
        cnt: &mut [i32],
        stats: &mut ArenaStats<'_>,
        mut expert_bytes: impl FnMut(usize) -> usize,
        tier_rank: impl Fn(usize, usize) -> u8,
    ) -> Vec<(usize, usize)> {
        let cnt_base = layer * EXPERTS_PER_LAYER;
        let mut protected = [false; EXPERTS_PER_LAYER];
        let mut was_res = [false; EXPERTS_PER_LAYER];
        let mut active: Vec<usize> = Vec::with_capacity(EXPERTS_PER_LAYER);
        for (e, &count) in pair_counts.iter().enumerate() {
            if count == 0 {
                continue;
            }
            protected[e] = true;
            was_res[e] = self.get(layer, e).is_some();
            let add = i32::try_from(count).unwrap_or(i32::MAX);
            cnt[cnt_base + e] = cnt[cnt_base + e].saturating_add(add);
            active.push(e);
        }
        if active.is_empty() {
            return Vec::new();
        }
        active.sort_unstable_by(|&a, &b| cnt[cnt_base + b].cmp(&cnt[cnt_base + a]).then(a.cmp(&b)));
        let mut promoted = Vec::new();
        for &e in &active {
            if was_res[e] {
                continue;
            }
            let raw_bytes = expert_bytes(e);
            let need = raw_bytes.next_multiple_of(256).max(256);
            if let Some(off) = self.try_place(layer, e, need, cnt[cnt_base + e], &protected, cnt, &tier_rank) {
                *stats.fill_bytes = stats.fill_bytes.saturating_add(u64::try_from(raw_bytes).unwrap_or(u64::MAX));
                promoted.push((e, off));
            }
        }
        for &e in &active {
            let pairs = u64::try_from(pair_counts[e]).unwrap_or(u64::MAX);
            if self.get(layer, e).is_some() {
                if was_res[e] {
                    *stats.hits = stats.hits.saturating_add(pairs);
                } else {
                    *stats.misses = stats.misses.saturating_add(1);
                    *stats.hits = stats.hits.saturating_add(pairs.saturating_sub(1));
                }
            } else {
                *stats.misses = stats.misses.saturating_add(pairs);
            }
        }
        promoted
    }

    /// Place `(layer, expert)` of 256-byte-aligned size `need` using:
    /// 1. Best-fit free hole (prefer exact match `len == need`).
    /// 2. Minimum tier-weighted marginal LFU (`sum(cnt * len * tier_weight)`)
    ///    contiguous unprotected span covering `>= need` bytes, gated by
    ///    `in_cnt * need * tier_weight(layer, expert) >= span_val`.
    #[expect(clippy::too_many_arguments, reason = "internal best-fit + tier-aware sliding-window placer")]
    fn try_place(
        &mut self,
        layer: usize,
        expert: usize,
        need: usize,
        in_cnt: i32,
        protected: &[bool; EXPERTS_PER_LAYER],
        cnt: &[i32],
        tier_rank: &impl Fn(usize, usize) -> u8,
    ) -> Option<usize> {
        if need == 0 || need > self.capacity {
            return None;
        }
        let owner = (
            u8::try_from(layer).unwrap_or(u8::MAX),
            u8::try_from(expert).unwrap_or(u8::MAX),
        );
        // 1. Best-fit free block (short-circuit on exact fit).
        let mut best_free: Option<(usize, usize)> = None;
        for (i, b) in self.blocks.iter().enumerate() {
            if b.owner.is_none() && b.len >= need && best_free.is_none_or(|(_, fl)| b.len < fl) {
                best_free = Some((i, b.len));
                if b.len == need {
                    break;
                }
            }
        }
        if let Some((fi, _)) = best_free {
            let off = self.replace_span(fi, fi + 1, need, owner);
            return Some(off);
        }
        // 2. Contiguous unprotected sliding window minimizing sum(cnt * len * tier_weight)
        //    so SSD-only residents are protected from eviction; admission gating compares
        //    raw marginal byte-value (`in_cnt * need >= sum(cnt * len)`) so a cold SSD miss
        //    cannot bully hotter RAM-backed residents out of VRAM and trigger fill churn.
        let in_val = u64::try_from(in_cnt.max(0)).unwrap_or(0).saturating_mul(need as u64);
        let is_protected = |b: &ArenaBlock| -> bool {
            b.owner.is_some_and(|(bl, be)| usize::from(bl) == layer && protected[usize::from(be)])
        };
        let block_raw = |b: &ArenaBlock| -> u64 {
            b.owner.map_or(0, |(bl, be)| {
                let (ul, ue) = (usize::from(bl), usize::from(be));
                let c = cnt[ul * EXPERTS_PER_LAYER + ue].max(0);
                u64::try_from(c).unwrap_or(0).saturating_mul(b.len as u64)
            })
        };
        let block_val = |b: &ArenaBlock| -> u64 {
            b.owner.map_or(0, |(bl, be)| {
                block_raw(b).saturating_mul(tier_miss_weight(tier_rank(usize::from(bl), usize::from(be))))
            })
        };
        let mut best: Option<SpanCand> = None;
        let n = self.blocks.len();
        let mut j = 0usize;
        while j < n {
            if is_protected(&self.blocks[j]) {
                j += 1;
                continue;
            }
            let mut end = j;
            while end < n && !is_protected(&self.blocks[end]) {
                end += 1;
            }
            let mut sl = j;
            let mut cur_len = 0usize;
            let mut cur_val = 0u64;
            let mut cur_raw = 0u64;
            let mut cur_ev = 0usize;
            for sr in j..end {
                let b = &self.blocks[sr];
                cur_len = cur_len.saturating_add(b.len);
                if b.owner.is_some() {
                    cur_val = cur_val.saturating_add(block_val(b));
                    cur_raw = cur_raw.saturating_add(block_raw(b));
                    cur_ev += 1;
                }
                while cur_len >= need {
                    let key = (cur_val, cur_ev, cur_len - need);
                    if best.as_ref().is_none_or(|b| key < b.key) {
                        best = Some(SpanCand { key, raw: cur_raw, l: sl, r: sr + 1 });
                    }
                    let lb = &self.blocks[sl];
                    cur_len = cur_len.saturating_sub(lb.len);
                    if lb.owner.is_some() {
                        cur_val = cur_val.saturating_sub(block_val(lb));
                        cur_raw = cur_raw.saturating_sub(block_raw(lb));
                        cur_ev -= 1;
                    }
                    sl += 1;
                }
            }
            j = end + 1;
        }
        let SpanCand { raw: vic_raw, l, r, .. } = best?;
        if in_val < vic_raw {
            return None;
        }
        Some(self.replace_span(l, r, need, owner))
    }

    /// Replace `blocks[l..r)` (coalescing any trailing free block) with
    /// `owner` of size `need` plus an optional trailing free remainder.
    fn replace_span(&mut self, l: usize, mut r: usize, need: usize, owner: (u8, u8)) -> usize {
        let start = self.blocks[l].off;
        let mut total = 0usize;
        for b in &self.blocks[l..r] {
            total += b.len;
            if let Some((ol, oe)) = b.owner {
                let idx = usize::from(ol) * EXPERTS_PER_LAYER + usize::from(oe);
                self.loc[idx] = None;
                self.used_bytes -= b.len;
                self.evicted.push((ol, oe));
            }
        }
        if r < self.blocks.len() && self.blocks[r].owner.is_none() {
            total += self.blocks[r].len;
            r += 1;
        }
        let (ol, oe) = (usize::from(owner.0), usize::from(owner.1));
        self.loc[ol * EXPERTS_PER_LAYER + oe] = Some(start);
        self.used_bytes += need;
        let placed = ArenaBlock { off: start, len: need, owner: Some(owner) };
        if total > need {
            let rem = ArenaBlock { off: start + need, len: total - need, owner: None };
            self.blocks.splice(l..r, [placed, rem]);
        } else {
            self.blocks.splice(l..r, [placed]);
        }
        start
    }

    /// Check all structural arena invariants (used by CPU tests).
    #[cfg(test)]
    fn assert_invariants(&self) {
        let mut cur = 0usize;
        let mut used = 0usize;
        let mut prev_free = false;
        let mut seen = vec![None; self.loc.len()];
        for b in &self.blocks {
            assert_eq!(b.off, cur, "gap or overlap at offset {cur}");
            assert!(b.len > 0 && b.len.is_multiple_of(256), "bad block len {}", b.len);
            if let Some((l, e)) = b.owner {
                let idx = usize::from(l) * EXPERTS_PER_LAYER + usize::from(e);
                assert!(seen[idx].is_none(), "duplicate resident ({l}, {e})");
                seen[idx] = Some(b.off);
                used += b.len;
                prev_free = false;
            } else {
                assert!(!prev_free, "adjacent free blocks at {}", b.off);
                prev_free = true;
            }
            cur += b.len;
        }
        assert_eq!(cur, self.capacity, "total span mismatch");
        assert_eq!(used, self.used_bytes, "used_bytes mismatch");
        assert_eq!(seen, self.loc, "loc map mismatch");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KB: usize = 1024;
    const REAL_SIZES: [usize; 8] = [
        1_513_728, 1_679_616, 2_011_392, 2_177_280,
        2_674_944, 3_172_608, 3_670_272, 4_002_048,
    ];

    #[test]
    fn best_fit_coalescing_and_active_protection() {
        let mut a = GlobalArena::new(4096 * KB, 2);
        let mut cnt = vec![0i32; 2 * EXPERTS_PER_LAYER];
        let (mut hits, mut misses, mut fill_bytes) = (0, 0, 0);
        let mut stats = ArenaStats { hits: &mut hits, misses: &mut misses, fill_bytes: &mut fill_bytes };
        // Place two 1.5 MiB experts and one 1.0 MiB expert (fills 4 MiB).
        let sz = |e: usize| if e < 2 { 1536 * KB } else { 1024 * KB };
        let r0 = a.resolve_visit_gated(0, &[0, 1, 2], &[2, 2, 5], &mut cnt, &mut stats, sz, |_, _| 0);
        assert!(r0.iter().all(|p| matches!(p, SlotPlacement::Fill { .. })));
        a.assert_invariants();
        assert_eq!((*stats.hits, *stats.misses, a.used_bytes()), (0, 3, 4096 * KB));

        // Active set protection: visit with 0,1,2 + new 3 overflows cleanly.
        let r1 = a.resolve_visit_gated(0, &[0, 1, 2, 3], &[1, 1, 1, 100], &mut cnt, &mut stats, |_| 1024 * KB, |_, _| 0);
        assert_eq!(r1[3], SlotPlacement::Overflow { expert: 3 });
        assert_eq!((*stats.hits, *stats.misses), (3, 4));
        a.assert_invariants();

        // Layer 1 cold expert (cnt=1) cannot evict two hotter 1.5 MiB experts (sum=3+3 > 1).
        let r2 = a.resolve_visit_gated(1, &[10], &[1], &mut cnt, &mut stats, |_| 3072 * KB, |_, _| 0);
        assert_eq!(r2[0], SlotPlacement::Overflow { expert: 10 });
        a.assert_invariants();

        // Layer 1 hot expert (cnt=10, 3 MiB -> val=30) evicts both 1.5 MiB (val=3*1.5+3*1.5=9).
        let r3 = a.resolve_visit_gated(1, &[10], &[9], &mut cnt, &mut stats, |_| 3072 * KB, |_, _| 0);
        assert_eq!(r3[0], SlotPlacement::Fill { expert: 10, local_slot: 0, cache_off: 0, evicted: None });
        assert!(a.get(0, 0).is_none() && a.get(0, 1).is_none());
        assert!(a.get(0, 2).is_some() && a.get(1, 10).is_some());
        a.assert_invariants();
    }

    #[test]
    fn duplicate_ids_reuse_placement_and_ssd_only_residents_are_protected() {
        let mut a = GlobalArena::new(2048 * KB, 1);
        let mut cnt = vec![0i32; EXPERTS_PER_LAYER];
        let (mut hits, mut misses, mut fill_bytes) = (0, 0, 0);
        let mut stats = ArenaStats { hits: &mut hits, misses: &mut misses, fill_bytes: &mut fill_bytes };
        let r = a.resolve_visit_gated(0, &[5, 5, 6, 6], &[1, 1, 1, 1], &mut cnt, &mut stats, |_| 1536 * KB, |_, _| 0);
        assert!(matches!(r[0], SlotPlacement::Fill { expert: 5, cache_off: 0, .. }));
        assert_eq!(r[0], r[1]);
        assert_eq!(r[2], SlotPlacement::Overflow { expert: 6 });
        assert_eq!(r[3], SlotPlacement::Overflow { expert: 6 });
        assert_eq!((*stats.hits, *stats.misses, cnt[5]), (0, 2, 2));
        a.assert_invariants();

        // Victim selection protects SSD-only (rank 2) over equally-hot direct-pinned (rank 0):
        // fill 4 MiB with expert 5 (SSD-only, cnt=2) at off=0 and expert 6 (direct-pinned, cnt=2) at off=2M.
        let mut b = GlobalArena::new(4096 * KB, 1);
        let mut bcnt = vec![0i32; EXPERTS_PER_LAYER];
        let (mut bh, mut bm, mut bf) = (0, 0, 0);
        let mut bstats = ArenaStats { hits: &mut bh, misses: &mut bm, fill_bytes: &mut bf };
        let tier_5_ssd = |_: usize, e: usize| if e == 5 { 2 } else { 0 };
        let _ = b.resolve_visit_gated(0, &[5, 6], &[2, 2], &mut bcnt, &mut bstats, |_| 2048 * KB, tier_5_ssd);
        assert_eq!(b.get(0, 5), Some(0));
        assert_eq!(b.get(0, 6), Some(2048 * KB));
        // Incoming 7 (cnt=1, cold) is rejected by raw gate (1 < 2) even though SSD-only.
        let r_cold = b.resolve_visit_gated(0, &[7], &[1], &mut bcnt, &mut bstats, |_| 2048 * KB, |_, _| 2);
        assert_eq!(r_cold[0], SlotPlacement::Overflow { expert: 7 });
        // Incoming 8 (cnt=2, matches raw gate) evicts direct-pinned 6, NOT SSD-only 5.
        let r_tie = b.resolve_visit_gated(0, &[8], &[2], &mut bcnt, &mut bstats, |_| 2048 * KB, tier_5_ssd);
        assert_eq!(r_tie[0], SlotPlacement::Fill { expert: 8, local_slot: 0, cache_off: 2048 * KB, evicted: None });
        assert!(b.get(0, 5).is_some() && b.get(0, 6).is_none() && b.get(0, 8).is_some());
        b.assert_invariants();
    }

    #[test]
    fn prefill_layer_promotes_hottest_and_accounts_hits_misses() {
        let mut a = GlobalArena::new(4096 * KB, 2);
        let mut cnt = vec![0i32; 2 * EXPERTS_PER_LAYER];
        let (mut hits, mut misses, mut fill_bytes) = (0, 0, 0);
        let mut stats = ArenaStats { hits: &mut hits, misses: &mut misses, fill_bytes: &mut fill_bytes };
        let mut pc = [0usize; EXPERTS_PER_LAYER];
        (pc[0], pc[1], pc[2]) = (5, 3, 1);
        let prom = a.plan_prefill_layer(0, &pc, &mut cnt, &mut stats, |_| 2048 * KB, |_, _| 1);
        assert_eq!((prom.len(), prom[0].0, prom[1].0), (2, 0, 1));
        assert_eq!((*stats.hits, *stats.misses), (6, 3));
        assert!(a.get(0, 2).is_none());
        a.assert_invariants();
    }

    #[test]
    fn deterministic_24_layer_stress_preserves_all_invariants() {
        let mut arena = GlobalArena::new(64 * 1024 * KB, 24);
        let mut cnt = vec![0i32; 24 * EXPERTS_PER_LAYER];
        let (mut hits, mut misses, mut fill_bytes) = (0, 0, 0);
        let mut stats = ArenaStats { hits: &mut hits, misses: &mut misses, fill_bytes: &mut fill_bytes };
        let mut seed = 0x1234_5678_u32;
        let mut next = || { seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); seed as usize };
        let sz = |layer: usize, exp: usize| REAL_SIZES[(layer * 7 + exp * 3) % REAL_SIZES.len()];
        for step in 0..2000 {
            let (layer, count) = (next() % 24, 8 + (next() % 17));
            let ids: Vec<usize> = (0..count).map(|_| next() % 128).collect();
            let ws: Vec<u8> = (0..count).map(|_| u8::try_from(1 + (next() % 3)).expect("1..=3")).collect();
            let out = arena.resolve_visit_gated(layer, &ids, &ws, &mut cnt, &mut stats, |exp| sz(layer, exp), |rl, re| u8::try_from((rl + re) % 3).expect("0..=2"));
            assert_eq!(out.len(), count);
            for &placement in &out {
                if let SlotPlacement::Hit { expert, cache_off, .. } | SlotPlacement::Fill { expert, cache_off, .. } = placement {
                    assert_eq!(arena.get(layer, expert), Some(cache_off));
                    assert!(cache_off + sz(layer, expert) <= arena.capacity());
                }
            }
            if step % 25 == 0 { arena.assert_invariants(); }
        }
        arena.assert_invariants();
        assert!(*stats.hits > 0 && *stats.misses > 0);
    }
}
