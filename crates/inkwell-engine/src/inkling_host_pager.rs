//! CPU-testable 2-tier per-layer VRAM slot pager for Inkling's host-paged
//! (`SmartMemory` / SSD) expert backing mode.
//!
//! Mirrors the exact 2-tier slot geometry and LFU semantics of `PoolCache`
//! without requiring CUDA, so the CPU gate exercises allocation, active-set
//! protection, eviction, tier-cap overflow, and decay.

/// Experts per layer in Inkling-2-Mini.
pub(crate) const EXPERTS_PER_LAYER: usize = 128;

/// Placement decided for one routed expert in a visit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SlotPlacement {
    /// Already resident in VRAM at `local_slot` (`cache_off` bytes into pool arena).
    Hit {
        expert: usize,
        local_slot: usize,
        cache_off: usize,
    },
    /// Miss assigned a VRAM slot (`local_slot`, `cache_off` bytes into pool arena);
    /// `evicted` names the expert previously occupying that slot, if any.
    Fill {
        expert: usize,
        local_slot: usize,
        cache_off: usize,
        evicted: Option<usize>,
    },
    /// Miss whose size-class tier could not supply a free or unprotected
    /// slot for this visit; the caller keeps the expert in a pinned staging
    /// ring slot for the duration of the visit.
    Overflow { expert: usize },
}

/// 2-tier per-layer VRAM slot tracker and counters for Inkling paged mode.
#[derive(Debug)]
pub(crate) struct HostTierPager {
    pub(crate) nsl: Vec<usize>,
    pub(crate) nsl_s: Vec<usize>,
    pub(crate) base: Vec<u32>,
    pub(crate) strides: Vec<usize>,
    pub(crate) small_strides: Vec<usize>,
    pub(crate) reg_off: Vec<u64>,
    pub(crate) cnt: Vec<i32>,
    pub(crate) map: Vec<Vec<Option<usize>>>,
    pub(crate) slot_expert: Vec<Vec<Option<usize>>>,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) fill_bytes: u64,
    pub(crate) ssd_reads: u64,
    pub(crate) arena: Option<crate::inkling_arena::GlobalArena>,
}

impl HostTierPager {
    /// Build an empty pager covering the given per-layer 2-tier pool layout.
    pub(crate) fn new(
        nsl: Vec<usize>,
        nsl_s: Vec<usize>,
        base: Vec<u32>,
        strides: Vec<usize>,
        small_strides: Vec<usize>,
        reg_off: Vec<u64>,
    ) -> Self {
        let n_layers = nsl.len();
        let slot_expert = nsl.iter().map(|&n| vec![None; n]).collect();
        Self {
            nsl,
            nsl_s,
            base,
            strides,
            small_strides,
            reg_off,
            cnt: vec![0i32; n_layers * EXPERTS_PER_LAYER],
            map: vec![vec![None; EXPERTS_PER_LAYER]; n_layers],
            slot_expert,
            hits: 0,
            misses: 0,
            fill_bytes: 0,
            ssd_reads: 0,
            arena: None,
        }
    }

    /// Enable the global exact-size coalescing byte arena covering `[0, capacity)`.
    pub(crate) fn with_arena(mut self, capacity: usize) -> Self {
        self.arena = Some(crate::inkling_arena::GlobalArena::new(capacity, self.nsl.len()));
        self
    }

    /// Byte offset of `(layer, expert)` in `pool.cache`, using the global
    /// Whether the coalescing byte arena is active for this pager.
    pub(crate) fn has_arena(&self) -> bool {
        self.arena.is_some()
    }

    /// byte arena when enabled or the 2-tier slot table otherwise.
    pub(crate) fn expert_off(&self, layer: usize, expert: usize) -> Option<usize> {
        if let Some(arena) = self.arena.as_ref() {
            return arena.get(layer, expert);
        }
        self.map[layer][expert].map(|local| self.slot_off(layer, local))
    }

    /// Byte offset of `(layer, local)` inside the VRAM pool arena.
    pub(crate) fn slot_off(&self, layer: usize, local: usize) -> usize {
        let ns = self.nsl_s[layer];
        let ss = self.small_strides[layer];
        let reg = usize::try_from(self.reg_off[layer]).unwrap_or(usize::MAX);
        if local < ns {
            reg + local * ss
        } else {
            reg + ns * ss + (local - ns) * self.strides[layer]
        }
    }

    /// Local slot range `[lo, hi)` for an expert of `bytes` in `layer`.
    pub(crate) fn tier_range(&self, layer: usize, bytes: usize) -> (usize, usize) {
        if bytes <= self.small_strides[layer] {
            (0, self.nsl_s[layer])
        } else {
            (self.nsl_s[layer], self.nsl[layer])
        }
    }

    /// Resolve one visit's routed expert ids (typically 8).
    ///
    /// Every active expert in `ids` is protected from being evicted by another
    /// miss in the same visit. Duplicate ids reuse the first placement without
    /// consuming a second slot or double-counting misses. When a tier has
    /// fewer slots than distinct active experts routed to it, excess misses
    /// return [`SlotPlacement::Overflow`].
    pub(crate) fn resolve_visit(
        &mut self,
        layer: usize,
        ids: &[usize],
        mut expert_bytes: impl FnMut(usize) -> usize,
    ) -> Vec<SlotPlacement> {
        let cnt_base = layer * EXPERTS_PER_LAYER;
        let mut protected = [false; EXPERTS_PER_LAYER];
        for &e in ids {
            if e < EXPERTS_PER_LAYER {
                protected[e] = true;
                self.cnt[cnt_base + e] = self.cnt[cnt_base + e].saturating_add(1);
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
                // Duplicate within the same visit reuses the resolved slot or
                // overflow staging slot without evicting anything.
                out.push(prev);
                continue;
            }
            let placement = if let Some(local_slot) = self.map[layer][e] {
                self.hits = self.hits.saturating_add(1);
                SlotPlacement::Hit {
                    expert: e,
                    local_slot,
                    cache_off: self.slot_off(layer, local_slot),
                }
            } else {
                self.misses = self.misses.saturating_add(1);
                let bytes = expert_bytes(e);
                let (lo, hi) = self.tier_range(layer, bytes);
                let victim = self.pick_victim(layer, lo, hi, &protected);
                if let Some(local_slot) = victim {
                    let evicted = self.slot_expert[layer][local_slot].take();
                    if let Some(old) = evicted {
                        self.map[layer][old] = None;
                    }
                    self.slot_expert[layer][local_slot] = Some(e);
                    self.map[layer][e] = Some(local_slot);
                    self.fill_bytes =
                        self.fill_bytes.saturating_add(u64::try_from(bytes).unwrap_or(u64::MAX));
                    SlotPlacement::Fill {
                        expert: e,
                        local_slot,
                        cache_off: self.slot_off(layer, local_slot),
                        evicted,
                    }
                } else {
                    SlotPlacement::Overflow { expert: e }
                }
            };
            seen[e] = Some(placement);
            out.push(placement);
        }
        out
    }

    /// Like [`Self::resolve_visit`], but weights LFU credit by `weights[i]`
    /// (so shared `m >= 2` experts earn extra credit) and gates eviction: a
    /// miss only evicts the coldest unprotected resident when its updated LFU
    /// count is `>=` the victim's count, otherwise returning
    /// [`SlotPlacement::Overflow`] so hot VRAM residents are never thrashed by
    /// cold tail experts.
    /// Resolve one visit with `weights` and LFU gating.
    #[cfg(test)]
    pub(crate) fn resolve_visit_gated(
        &mut self, layer: usize, ids: &[usize], weights: &[u8], expert_bytes: impl FnMut(usize) -> usize,
    ) -> Vec<SlotPlacement> {
        self.resolve_visit_gated_tiered(layer, ids, weights, expert_bytes, |_, _| 0)
    }

    /// Like `resolve_visit_gated`, supplying `tier_rank(layer, expert)` (`0`
    /// direct-pinned, `1` anonymous RAM slab, `2` SSD-only) for the arena.
    pub(crate) fn resolve_visit_gated_tiered(
        &mut self, layer: usize, ids: &[usize], weights: &[u8],
        mut expert_bytes: impl FnMut(usize) -> usize, tier_rank: impl Fn(usize, usize) -> u8,
    ) -> Vec<SlotPlacement> {
        if let Some(arena) = self.arena.as_mut() {
            let mut stats = crate::inkling_arena::ArenaStats {
                hits: &mut self.hits, misses: &mut self.misses, fill_bytes: &mut self.fill_bytes,
            };
            return arena.resolve_visit_gated(layer, ids, weights, &mut self.cnt, &mut stats, expert_bytes, tier_rank);
        }
        let cnt_base = layer * EXPERTS_PER_LAYER;
        let mut protected = [false; EXPERTS_PER_LAYER];
        for (i, &e) in ids.iter().enumerate() {
            if e < EXPERTS_PER_LAYER {
                protected[e] = true;
                let w = weights.get(i).copied().unwrap_or(1).max(1);
                self.cnt[cnt_base + e] = self.cnt[cnt_base + e].saturating_add(i32::from(w));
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
            let placement = if let Some(local_slot) = self.map[layer][e] {
                self.hits = self.hits.saturating_add(1);
                SlotPlacement::Hit {
                    expert: e,
                    local_slot,
                    cache_off: self.slot_off(layer, local_slot),
                }
            } else {
                self.misses = self.misses.saturating_add(1);
                let bytes = expert_bytes(e);
                let (lo, hi) = self.tier_range(layer, bytes);
                let victim = self.pick_victim(layer, lo, hi, &protected).filter(|&slot| {
                    self.slot_expert[layer][slot]
                        .is_none_or(|old| self.cnt[cnt_base + e] >= self.cnt[cnt_base + old])
                });
                if let Some(local_slot) = victim {
                    let evicted = self.slot_expert[layer][local_slot].take();
                    if let Some(old) = evicted {
                        self.map[layer][old] = None;
                    }
                    self.slot_expert[layer][local_slot] = Some(e);
                    self.map[layer][e] = Some(local_slot);
                    self.fill_bytes =
                        self.fill_bytes.saturating_add(u64::try_from(bytes).unwrap_or(u64::MAX));
                    SlotPlacement::Fill {
                        expert: e,
                        local_slot,
                        cache_off: self.slot_off(layer, local_slot),
                        evicted,
                    }
                } else {
                    SlotPlacement::Overflow { expert: e }
                }
            };
            seen[e] = Some(placement);
            out.push(placement);
        }
        out
    }

    /// Pick a free slot in `lo..hi`, or else the coldest unprotected occupied
    /// slot (breaking ties by lowest slot index).
    fn pick_victim(
        &self,
        layer: usize,
        lo: usize,
        hi: usize,
        protected: &[bool; EXPERTS_PER_LAYER],
    ) -> Option<usize> {
        let cnt_base = layer * EXPERTS_PER_LAYER;
        let mut best: Option<(i32, usize)> = None;
        for j in lo..hi {
            match self.slot_expert[layer][j] {
                None => return Some(j),
                Some(old) if !protected[old] => {
                    let score = self.cnt[cnt_base + old];
                    if best.is_none_or(|(best_score, best_j)| (score, j) < (best_score, best_j)) {
                        best = Some((score, j));
                    }
                }
                Some(_) => {}
            }
        }
        best.map(|(_, j)| j)
    }

    /// Zero all LFU counters while preserving VRAM residency.
    pub(crate) fn decay(&mut self) {
        self.cnt.fill(0);
    }

    /// Build a flat tag array matching the device pager's `dp[0..n_slots]` layout.
    pub(crate) fn tags(&self) -> Vec<i32> {
        let n_slots: usize = self.nsl.iter().sum();
        let mut tags = vec![-1i32; n_slots];
        for (l, slots) in self.slot_expert.iter().enumerate() {
            let base = self.base[l] as usize;
            for (j, expert) in slots.iter().enumerate() {
                if let Some(e) = expert {
                    tags[base + j] = i32::try_from(l * EXPERTS_PER_LAYER + e).unwrap_or(-1);
                }
            }
        }
        tags
    }

    /// Synchronize residency, counters, and deltas back from a chunked-prefill
    /// `PoolCache` pass.
    pub(crate) fn sync_from_pool(
        &mut self, cnt: Vec<i32>, map: Vec<Vec<Option<usize>>>,
        slot_expert: Vec<Vec<Option<usize>>>, hits: u64, misses: u64, fill_bytes: u64,
    ) {
        self.cnt = cnt;
        self.map = map;
        self.slot_expert = slot_expert;
        self.hits = self.hits.saturating_add(hits);
        self.misses = self.misses.saturating_add(misses);
        self.fill_bytes = self.fill_bytes.saturating_add(fill_bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_pager(nsl_s: usize, nsl_l: usize) -> HostTierPager {
        HostTierPager::new(
            vec![nsl_s + nsl_l, 4],
            vec![nsl_s, 2],
            vec![0, u32::try_from(nsl_s + nsl_l).expect("small")],
            vec![512, 1024],
            vec![256, 512],
            vec![0, 4096],
        )
    }

    #[test]
    fn allocates_into_matching_tier_and_computes_offsets() {
        let mut p = test_pager(2, 2);
        // Expert 0 is small (200 <= 256), expert 1 is large (400 > 256).
        let bytes = |e: usize| if e == 0 { 200 } else { 400 };
        let res = p.resolve_visit(0, &[0, 1], bytes);
        assert_eq!(
            res,
            vec![
                SlotPlacement::Fill { expert: 0, local_slot: 0, cache_off: 0, evicted: None },
                SlotPlacement::Fill { expert: 1, local_slot: 2, cache_off: 512, evicted: None },
            ]
        );
        assert_eq!((p.hits, p.misses, p.fill_bytes), (0, 2, 600));

        // Second visit hits both without extra fill bytes.
        let res2 = p.resolve_visit(0, &[0, 1], bytes);
        assert_eq!(
            res2,
            vec![
                SlotPlacement::Hit { expert: 0, local_slot: 0, cache_off: 0 },
                SlotPlacement::Hit { expert: 1, local_slot: 2, cache_off: 512 },
            ]
        );
        assert_eq!((p.hits, p.misses, p.fill_bytes), (2, 2, 600));
        // Tags reflect global layer*128 + expert keys.
        assert_eq!(p.tags()[0], 0);
        assert_eq!(p.tags()[1], -1);
        assert_eq!(p.tags()[2], 1);
        assert_eq!(p.tags()[3], -1);
    }

    #[test]
    fn active_set_is_protected_and_tier_overflow_is_explicit() {
        // Only 2 small slots, 2 large slots.
        let mut p = test_pager(2, 2);
        let small = |_| 128usize;
        // Fill both small slots with 0 and 1.
        let _ = p.resolve_visit(0, &[0, 1], small);
        // Visit routes 0, 1, 2, 3 (all small): 0 and 1 hit, 2 and 3 MUST NOT
        // evict 0 or 1 because they belong to the same active set.
        let res = p.resolve_visit(0, &[0, 1, 2, 3], small);
        assert_eq!(
            res,
            vec![
                SlotPlacement::Hit { expert: 0, local_slot: 0, cache_off: 0 },
                SlotPlacement::Hit { expert: 1, local_slot: 1, cache_off: 256 },
                SlotPlacement::Overflow { expert: 2 },
                SlotPlacement::Overflow { expert: 3 },
            ]
        );
        assert_eq!(p.map[0][0], Some(0));
        assert_eq!(p.map[0][1], Some(1));
        assert_eq!(p.map[0][2], None);
        assert_eq!(p.map[0][3], None);
    }

    #[test]
    fn evicts_coldest_unprotected_victim_in_same_tier() {
        let mut p = test_pager(2, 1);
        let small = |_| 128usize;
        let _ = p.resolve_visit(0, &[10, 11], small);
        // Bump expert 10 so expert 11 is strictly colder.
        let _ = p.resolve_visit(0, &[10], small);
        let res = p.resolve_visit(0, &[12], small);
        assert_eq!(
            res,
            vec![SlotPlacement::Fill {
                expert: 12,
                local_slot: 1,
                cache_off: 256,
                evicted: Some(11),
            }]
        );
        assert_eq!(p.map[0][10], Some(0));
        assert_eq!(p.map[0][11], None);
        assert_eq!(p.map[0][12], Some(1));
    }

    #[test]
    fn duplicate_ids_in_one_visit_reuse_placement() {
        let mut p = test_pager(1, 0);
        let small = |_| 128usize;
        let res = p.resolve_visit(0, &[5, 5, 6, 6], small);
        assert_eq!(
            res,
            vec![
                SlotPlacement::Fill { expert: 5, local_slot: 0, cache_off: 0, evicted: None },
                SlotPlacement::Fill { expert: 5, local_slot: 0, cache_off: 0, evicted: None },
                SlotPlacement::Overflow { expert: 6 },
                SlotPlacement::Overflow { expert: 6 },
            ]
        );
        assert_eq!((p.hits, p.misses), (0, 2));
        assert_eq!(p.cnt[5], 2);
        assert_eq!(p.cnt[6], 2);
    }

    #[test]
    fn decay_zeroes_lfu_while_preserving_residency_and_sync_roundtrips() {
        let mut p = test_pager(2, 2);
        let _ = p.resolve_visit(0, &[3, 4], |_| 128);
        let _ = p.resolve_visit(1, &[7], |_| 900);
        assert!(p.cnt[3] > 0 && p.cnt[EXPERTS_PER_LAYER + 7] > 0);
        let tags_before = p.tags();
        p.decay();
        assert!(p.cnt.iter().all(|&c| c == 0));
        assert_eq!(p.tags(), tags_before);
        assert_eq!(p.map[0][3], Some(0));
        assert_eq!(p.map[1][7], Some(2));

        // Sync from a simulated PoolCache update.
        let mut new_cnt = vec![0i32; 2 * EXPERTS_PER_LAYER];
        new_cnt[9] = 5;
        let mut new_map = vec![vec![None; EXPERTS_PER_LAYER]; 2];
        new_map[0][9] = Some(0);
        let mut new_slots = vec![vec![None; 4]; 2];
        new_slots[0][0] = Some(9);
        p.sync_from_pool(new_cnt, new_map, new_slots, 10, 3, 2048);
        assert_eq!(p.cnt[9], 5);
        assert_eq!(p.map[0][9], Some(0));
        assert_eq!(p.tags()[0], 9);
        assert_eq!(p.hits, 10);
        assert_eq!(p.misses, 6);
        assert_eq!(p.fill_bytes, 128 + 128 + 900 + 2048);
    }

    #[test]
    fn gated_resolve_fills_free_refuses_colder_and_evicts_at_tie() {
        let mut p = test_pager(2, 0);
        let small = |_| 128usize;
        // Free slots always fill.
        let r0 = p.resolve_visit_gated(0, &[1, 2], &[2, 2], small);
        assert!(matches!(r0[0], SlotPlacement::Fill { expert: 1, evicted: None, .. }));
        assert!(matches!(r0[1], SlotPlacement::Fill { expert: 2, evicted: None, .. }));
        // Colder miss (cnt=1 < 2) overflows instead of evicting hot residents.
        let r1 = p.resolve_visit_gated(0, &[3], &[1], small);
        assert_eq!(r1, vec![SlotPlacement::Overflow { expert: 3 }]);
        assert_eq!((p.map[0][1], p.map[0][2], p.map[0][3]), (Some(0), Some(1), None));
        // Second visit pushes expert 3 to cnt=2 == victim cnt=2 -> evicts lowest slot (1).
        let r2 = p.resolve_visit_gated(0, &[3], &[1], small);
        assert_eq!(
            r2,
            vec![SlotPlacement::Fill { expert: 3, local_slot: 0, cache_off: 0, evicted: Some(1) }]
        );
        assert_eq!((p.map[0][1], p.map[0][2], p.map[0][3]), (None, Some(1), Some(0)));
    }
}