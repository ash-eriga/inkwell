//! Expert pager: the single expert pool for the `MoE` tier (V0.1 kept a
//! duplicate of this in the runner; V0.2 owns exactly one).
//!
//! A frequency-class LRU over expert slots, ported from the
//! `llama-moe-cache` design: the GPU (or a host tier) holds `n_slots`
//! expert-sized banks; `slot_map[layer * n_expert + expert]` gives the
//! bank or `NONE`. Hits are counted in usage classes
//! `class = floor(log2(uses))`, and evictions always take the LRU of
//! the lowest populated class — frequently reused experts survive.
//! The online hit counters replace V0.1's per-quant fitted table.
//!
//! Two fill paths, like upstream:
//! - demand fills: experts selected for the current token, batched so
//!   consecutive experts land in consecutive slots (one H2D upload);
//! - speculative prefetch: during the MTP draft stage the link is idle,
//!   so the pager fills the *predicted* experts of upcoming layers
//!   into free/cold slots, bounded by a byte budget.

/// Slot value meaning "not cached".
pub const NONE: u32 = u32::MAX;

/// Per-layer expert byte geometry.
#[derive(Debug, Clone)]
pub struct ExpertLayout {
    /// bytes of one expert on a given layer (`gate_up` + `down` + scales) / `n_expert`
    pub bytes_per_expert: Vec<usize>,
    /// experts per layer
    pub n_expert: usize,
    /// experts used per token per layer
    pub n_expert_used: usize,
}

impl ExpertLayout {
    /// Maximum expert size over all layers — the bank/slot size.
    #[must_use]
    pub fn slot_bytes(&self) -> usize {
        self.bytes_per_expert.iter().copied().max().unwrap_or(0)
    }
}

/// One slot's bookkeeping in the class-LRU.
///
/// `layer`/`expert` are stored decoded rather than as a packed
/// `key = layer * n_expert + expert`, so the hot paths never pay for a
/// `u32` division to recover the layer.
#[derive(Debug, Clone, Copy)]
struct Slot {
    layer: u32, // NONE if free
    expert: u32,
    lru_prev: u32, // intrusive linked list within its class
    lru_next: u32,
    free_next: u32, // intrusive singly-linked free list
    uses: u32,      // demand hits — drives the class
}

const N_CLASS: usize = 8;

/// Frequency-class LRU over expert slots.
///
/// Slot/key indices are `u32` — bounded by VRAM bank count and
/// `n_layers * n_expert`, both far under `u32::MAX`.
#[derive(Debug)]
pub struct Pager {
    slots: Vec<Slot>,
    /// per-class head (LRU end) — index into slots, NONE if empty
    head: [u32; N_CLASS],
    /// per-class tail (MRU end)
    tail: [u32; N_CLASS],
    /// head of the singly-linked free list (slot indices), NONE if full
    free_head: u32,
    /// flattened `slot_map[layer * n_expert + expert]` -> slot or NONE,
    /// one contiguous allocation so a lookup is a single indexed load
    slot_map: Vec<u32>,
    /// (layer, expert) pairs whose slot was taken by a later eviction or
    /// prefetch; the pool resets their dispatch-table entries on drain
    evictions: Vec<(u32, u32)>,
    /// resident slots per class
    class_len: [u32; N_CLASS],
    /// resident slots per `(class, layer)`, indexed `class * n_layers + layer`
    ///
    /// Lets `victim` tell in O(1) whether a class holds any slot outside the
    /// protected layer, so a class made entirely of protected slots is skipped
    /// without walking it.
    class_layer: Vec<u32>,
    layout: ExpertLayout,
    /// `n_expert` cached as `u32` (hot-path index math)
    n_expert: u32,
    /// fill plan for the current batch: (layer, expert, slot)
    fills: Vec<(u32, u32, u32)>,
    /// `pending_fill[slot]` -> index into `fills`, NONE if the slot has no
    /// pending fill. Guarantees at most one fill entry per slot.
    pending_fill: Vec<u32>,
    /// stats
    pub hits: u64,
    /// demand misses
    pub misses: u64,
    /// bytes moved by speculative prefetches
    pub prefetch_bytes: u64,
}

fn class_of(uses: u32) -> usize {
    uses.checked_ilog2().map_or(0, |v| usize::try_from(v).unwrap_or(0)).min(N_CLASS - 1)
}

#[expect(clippy::cast_possible_truncation, reason = "slot/key indices bounded well below u32::MAX")]
impl Pager {
    /// `cache_bytes` of VRAM for banks; `n_layers` covered.
    ///
    /// # Panics
    /// If `cache_bytes` cannot hold one expert slot, or
    /// `bytes_per_expert` does not cover every layer.
    #[must_use]
    pub fn new(layout: ExpertLayout, n_layers: usize, cache_bytes: usize) -> Self {
        let slot_bytes = layout.slot_bytes().max(1);
        let n_slots = cache_bytes / slot_bytes;
        assert!(
            n_slots >= 1,
            "pager needs >= 1 slot: cache_bytes {cache_bytes} < slot_bytes {slot_bytes}"
        );
        assert_eq!(
            layout.bytes_per_expert.len(),
            n_layers,
            "bytes_per_expert must cover every layer"
        );
        let slot_map = vec![NONE; n_layers * layout.n_expert];
        let mut slots = vec![
            Slot { layer: NONE, expert: NONE, lru_prev: NONE, lru_next: NONE, free_next: NONE, uses: 0 };
            n_slots
        ];
        // free list: 0 -> 1 -> ... -> n_slots-1 -> NONE
        for (i, s) in slots.iter_mut().enumerate() {
            s.free_next = if i + 1 < n_slots { (i + 1) as u32 } else { NONE };
        }
        Self {
            slots,
            head: [NONE; N_CLASS],
            tail: [NONE; N_CLASS],
            free_head: 0,
            slot_map,
            class_len: [0; N_CLASS],
            class_layer: vec![0; N_CLASS * n_layers],
            n_expert: layout.n_expert as u32,
            layout,
            fills: Vec::new(),
            evictions: Vec::new(),
            pending_fill: vec![NONE; n_slots],
            hits: 0,
            misses: 0,
            prefetch_bytes: 0,
        }
    }

    /// Number of VRAM banks.
    #[must_use]
    pub fn n_slots(&self) -> usize {
        self.slots.len()
    }

    /// Pop the head of the free list — O(1).
    fn pop_free(&mut self) -> Option<u32> {
        let s = self.free_head;
        if s == NONE {
            return None;
        }
        self.free_head = self.slots[s as usize].free_next;
        self.slots[s as usize].free_next = NONE;
        Some(s)
    }

    /// Detach `s` from the LRU list of class `c`.
    fn unlink(&mut self, s: u32, c: usize) {
        let (p, n) = (self.slots[s as usize].lru_prev, self.slots[s as usize].lru_next);
        if p == NONE { self.head[c] = n; } else { self.slots[p as usize].lru_next = n; }
        if n == NONE { self.tail[c] = p; } else { self.slots[n as usize].lru_prev = p; }
        self.slots[s as usize].lru_prev = NONE;
        self.slots[s as usize].lru_next = NONE;
    }

    /// Append `s` at the MRU tail of class `c`.
    fn link_mru(&mut self, s: u32, c: usize) {
        self.slots[s as usize].lru_prev = self.tail[c];
        self.slots[s as usize].lru_next = NONE;
        if self.tail[c] == NONE { self.head[c] = s; } else { self.slots[self.tail[c] as usize].lru_next = s; }
        self.tail[c] = s;
    }

    /// Record a demand hit on `s`: bump `uses`, then make the slot the
    /// MRU tail of its (possibly promoted) class.
    ///
    /// The steady state in a decode loop is a hit on a slot that is already
    /// the MRU tail of the class it stays in. Then the list is already in
    /// the right shape and the pointer surgery is skipped entirely.
    fn touch(&mut self, s: u32) {
        let old_c = class_of(self.slots[s as usize].uses);
        let uses = self.slots[s as usize].uses.saturating_add(1);
        let new_c = class_of(uses);
        self.slots[s as usize].uses = uses;
        // `lru_next == NONE` means the slot already is its class tail.
        if new_c == old_c && self.slots[s as usize].lru_next == NONE {
            return;
        }
        self.unlink(s, old_c);
        if new_c != old_c {
            let n_layers = self.n_layers();
            let layer = self.slots[s as usize].layer as usize;
            self.class_len[old_c] -= 1;
            self.class_layer[old_c * n_layers + layer] -= 1;
            self.class_len[new_c] += 1;
            self.class_layer[new_c * n_layers + layer] += 1;
        }
        self.link_mru(s, new_c);
    }

    /// Whether class `c` holds at least one slot outside `protected`.
    ///
    /// Per-class resident counts make this O(1), so `victim` never walks a
    /// class whose every slot is pinned to the protected layer.
    fn class_has_unprotected(&self, c: usize, protected: u32) -> bool {
        let n_layers = self.n_layers();
        let idx = c * n_layers + protected as usize;
        let pinned = self.class_layer.get(idx).copied().unwrap_or(0);
        pinned < self.class_len[c]
    }

    /// Victim: a free slot (O(1)) or the LRU slot of the lowest populated
    /// class (O(1) for the lowest class). `protected` (a layer id) is
    /// never evicted; a class whose resident slots all belong to that layer
    /// is skipped in O(1), so an all-protected cache costs no walk at all.
    fn victim(&mut self, protected: u32) -> Option<u32> {
        if let Some(s) = self.pop_free() {
            return Some(s);
        }
        for c in 0..N_CLASS {
            if !self.class_has_unprotected(c, protected) {
                continue;
            }
            let mut s = self.head[c];
            while s != NONE {
                if self.slots[s as usize].layer != protected {
                    return Some(s);
                }
                s = self.slots[s as usize].lru_next;
            }
        }
        None
    }

    /// Cold victim for prefetch: a free slot or the LRU slot of class 0.
    /// `None` once every slot is warm (or protected), so callers can
    /// stop instead of rescanning for each remaining expert.
    fn cold_victim(&mut self, protected: u32) -> Option<u32> {
        if let Some(s) = self.pop_free() {
            return Some(s);
        }
        if !self.class_has_unprotected(0, protected) {
            return None;
        }
        let mut s = self.head[0];
        while s != NONE {
            if self.slots[s as usize].layer != protected {
                return Some(s);
            }
            s = self.slots[s as usize].lru_next;
        }
        None
    }

    /// Point `slot` at `(layer, expert)` and update the fill plan.
    ///
    /// A slot that already carries a pending fill keeps exactly one entry
    /// in `fills`: it is rewritten in place, so `take_fills` can never hand
    /// the caller weights for an expert that has already been evicted from
    /// that slot.
    fn evict_into(&mut self, slot: u32, layer: u32, expert: u32) {
        let n_e = self.n_expert as usize;
        let n_layers = self.n_layers();
        let old_layer = self.slots[slot as usize].layer;
        let old_expert = self.slots[slot as usize].expert;
        if old_layer != NONE {
            self.evictions.push((old_layer, old_expert));
            self.slot_map[old_layer as usize * n_e + old_expert as usize] = NONE;
            let c = class_of(self.slots[slot as usize].uses);
            self.unlink(slot, c);
            self.class_len[c] -= 1;
            self.class_layer[c * n_layers + old_layer as usize] -= 1;
        }
        self.slots[slot as usize].layer = layer;
        self.slots[slot as usize].expert = expert;
        self.slots[slot as usize].uses = 0;
        self.link_mru(slot, 0);
        self.class_len[0] += 1;
        self.class_layer[layer as usize] += 1;
        self.slot_map[layer as usize * n_e + expert as usize] = slot;

        let pending = self.pending_fill[slot as usize];
        if pending == NONE {
            self.pending_fill[slot as usize] = self.fills.len() as u32;
            self.fills.push((layer, expert, slot));
        } else {
            self.fills[pending as usize] = (layer, expert, slot);
        }
    }

    /// Demand-resolve a layer's selected experts. Returns slots
    /// aligned with `ids`; misses are queued in `fills` for the caller
    /// to batch into H2D uploads.
    ///
    /// Out-of-range `layer`/`expert` ids yield `NONE` entries instead of
    /// panicking, so a malformed route cannot abort decode.
    pub fn resolve(&mut self, layer: u32, ids: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(ids.len());
        self.resolve_into(layer, ids, &mut out);
        out
    }

    /// Demand-resolve into a caller-owned buffer.
    ///
    /// `out` is cleared and then filled with one slot per expert, exactly as
    /// [`Self::resolve`] would return them. Once `out` has room for `ids.len()`
    /// entries — the steady state when a decode loop keeps one buffer per
    /// layer — this does no heap allocation at all.
    pub fn resolve_into(&mut self, layer: u32, ids: &[u32], out: &mut Vec<u32>) {
        out.clear();
        let l = layer as usize;
        if l >= self.n_layers() {
            out.resize(ids.len(), NONE);
            return;
        }
        let n_e = self.n_expert;
        let base = l * n_e as usize;
        for &e in ids {
            if e >= n_e {
                out.push(NONE);
                continue;
            }
            let slot = self.slot_map[base + e as usize];
            if slot == NONE {
                self.misses += 1;
                let Some(v) = self.victim(layer) else {
                    out.push(NONE);
                    continue;
                };
                self.evict_into(v, layer, e);
                out.push(v);
            } else {
                self.hits += 1;
                self.touch(slot);
                out.push(slot);
            }
        }
    }

    /// STRATA-style prefetch of predicted experts while the link is
    /// idle. Only touches free slots and cold (class-0, non-protected)
    /// slots; bounded by `budget` bytes. Returns slots filled. Stops as
    /// soon as no cold/free slot remains.
    pub fn prefetch(&mut self, layer: u32, ids: &[u32], budget: &mut usize) -> u32 {
        let l = layer as usize;
        if l >= self.n_layers() {
            return 0;
        }
        let n_e = self.n_expert;
        let base = l * n_e as usize;
        let Some(&need) = self.layout.bytes_per_expert.get(l) else {
            return 0;
        };
        let mut n = 0;
        for &e in ids {
            if e >= n_e {
                continue;
            }
            if self.slot_map[base + e as usize] != NONE {
                continue; // already cached
            }
            if *budget < need {
                break;
            }
            let Some(v) = self.cold_victim(layer) else { break };
            self.evict_into(v, layer, e);
            *budget -= need;
            self.prefetch_bytes += need as u64;
            n += 1;
        }
        n
    }

    /// Number of layers this pager tracks.
    fn n_layers(&self) -> usize {
        self.layout.bytes_per_expert.len()
    }

    /// Pending fill count (for splitting prefetch vs demand fills).
    #[must_use]
    pub fn fills_len(&self) -> usize {
        self.fills.len()
    }

    /// Drains the eviction log: `(layer, expert)` pairs that lost their
    /// slot since the last drain. Their dispatch-table entries must be
    /// reset to a stable address (the pinned host blob).
    pub fn take_evictions(&mut self) -> Vec<(u32, u32)> {
        std::mem::take(&mut self.evictions)
    }

    /// Consume the fill plan: one `(layer, expert, slot)` entry per pending
    /// fill, in the order the pager produced them.
    ///
    /// A slot appears at most once: if a slot was evicted again before this
    /// call, its entry was rewritten in place, so every returned entry is
    /// the expert currently resident in that slot. Demand misses of one
    /// layer land in consecutive slots, so a batch usually shows up as a run
    /// of rising experts into rising slots — the shape a single H2D upload
    /// per run wants. An eviction or a prefetch interleaved with a demand
    /// batch breaks the run, so the caller still has to group them.
    pub fn take_fills(&mut self) -> Vec<(u32, u32, u32)> {
        let mut out = Vec::with_capacity(self.fills.len());
        self.drain_fills(&mut out);
        out
    }

    /// Consume the fill plan into a caller-owned buffer.
    ///
    /// `out` is cleared and then takes every pending `(layer, expert, slot)`
    /// entry, in the order the pager produced them — the same entries
    /// [`Self::take_fills`] returns, without the per-call allocation. The
    /// pager's internal fill plan keeps its capacity, so a decode loop that
    /// keeps one `out` buffer allocates nothing on either side. A slot
    /// appears at most once; see [`Self::take_fills`] for why.
    pub fn drain_fills(&mut self, out: &mut Vec<(u32, u32, u32)>) {
        out.clear();
        let fills = &self.fills;
        out.reserve(fills.len());
        for &(_, _, slot) in fills {
            self.pending_fill[slot as usize] = NONE;
        }
        out.append(&mut self.fills);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(n_layers: usize, n_expert: usize) -> ExpertLayout {
        ExpertLayout {
            bytes_per_expert: vec![1024; n_layers],
            n_expert,
            n_expert_used: 2,
        }
    }

    fn pager(n_slots: usize) -> Pager {
        Pager::new(layout(4, 8), 4, n_slots * 1024)
    }

    /// `slot_map[layer][expert]`, over the pager's flattened map.
    fn slot_at(p: &Pager, l: usize, e: usize) -> u32 {
        p.slot_map[l * p.layout.n_expert + e]
    }

    #[test]
    fn free_slots_are_allocated_in_order() {
        let mut p = pager(4);
        assert_eq!(p.free_head, 0);
        assert_eq!(p.resolve(0, &[0, 1]), vec![0, 1]);
        assert_eq!(p.free_head, 2);
        assert_eq!(p.resolve(0, &[2, 3]), vec![2, 3]);
        assert_eq!(p.free_head, NONE);
        assert_eq!(p.n_slots(), 4);
    }

    #[test]
    fn evicts_lru_of_lowest_class() {
        let mut p = pager(2);
        assert_eq!(p.resolve(1, &[0]), vec![0]);
        assert_eq!(p.resolve(1, &[1]), vec![1]);
        // both class 0: slot 0 (layer 1, expert 0) is LRU
        assert_eq!(p.resolve(0, &[2]), vec![0]);
        assert_eq!(slot_at(&p, 1, 0), NONE);
        assert_eq!(slot_at(&p, 0, 2), 0);
        assert_eq!(slot_at(&p, 1, 1), 1);
    }

    #[test]
    fn hits_promote_a_slot_out_of_class_zero() {
        let mut p = pager(2);
        p.resolve(1, &[0]);
        p.resolve(1, &[1]);
        // two hits drive expert 0 into class 1 (uses = 2)
        p.resolve(1, &[0]);
        p.resolve(1, &[0]);
        assert_eq!(class_of(p.slots[0].uses), 1);
        // eviction must now take the class-0 LRU (expert 1), not expert 0
        p.resolve(0, &[2]);
        assert_eq!(slot_at(&p, 1, 0), 0);
        assert_eq!(slot_at(&p, 1, 1), NONE);
        assert_eq!(slot_at(&p, 0, 2), 1);
    }

    #[test]
    fn resolve_never_evicts_its_own_layer() {
        let mut p = pager(1);
        p.resolve(1, &[0]);
        // the only slot belongs to layer 1, which is protected
        assert_eq!(p.resolve(1, &[1]), vec![NONE]);
        assert_eq!(slot_at(&p, 1, 0), 0);
        assert_eq!(slot_at(&p, 1, 1), NONE);
    }

    #[test]
    fn prefetch_fills_free_slots_then_cold_slots() {
        let mut p = pager(2);
        let mut budget = 4096;
        assert_eq!(p.prefetch(1, &[0, 1, 2], &mut budget), 2);
        assert_eq!(budget, 2048);
        assert_eq!(p.prefetch_bytes, 2048);
        assert_eq!(slot_at(&p, 1, 0), 0);
        assert_eq!(slot_at(&p, 1, 1), 1);
        // cache is full of class-0 slots: prefetch may replace the LRU one
        let mut budget = 4096;
        assert_eq!(p.prefetch(0, &[2], &mut budget), 1);
        assert_eq!(slot_at(&p, 1, 0), NONE);
        assert_eq!(slot_at(&p, 0, 2), 0);
    }

    #[test]
    fn prefetch_skips_cached_and_warm_slots() {
        let mut p = pager(1);
        p.resolve(1, &[0]);
        p.resolve(1, &[0]);
        p.resolve(1, &[0]); // uses = 2 -> class 1 (warm)
        let mut budget = 4096;
        // already cached
        assert_eq!(p.prefetch(1, &[0], &mut budget), 0);
        // no cold/free slot left: stop instead of rescanning
        assert_eq!(p.prefetch(0, &[1, 2, 3], &mut budget), 0);
        assert_eq!(budget, 4096);
        assert_eq!(slot_at(&p, 1, 0), 0);
    }

    #[test]
    fn prefetch_respects_byte_budget() {
        let mut p = pager(4);
        let mut budget = 1024;
        assert_eq!(p.prefetch(1, &[0, 1], &mut budget), 1);
        assert_eq!(budget, 0);
    }

    #[test]
    fn uses_saturate_instead_of_overflowing() {
        let mut p = pager(1);
        p.resolve(1, &[0]);
        p.slots[0].uses = u32::MAX;
        p.resolve(1, &[0]);
        assert_eq!(p.slots[0].uses, u32::MAX);
    }

    #[test]
    fn out_of_range_layer_and_expert_are_ignored() {
        let mut p = pager(2);
        assert_eq!(p.resolve(99, &[0, 1]), vec![NONE, NONE]);
        assert_eq!(p.resolve(0, &[0, 200]), vec![0, NONE]);
        assert_eq!(slot_at(&p, 0, 0), 0);
        let mut budget = 4096;
        assert_eq!(p.prefetch(99, &[0], &mut budget), 0);
        assert_eq!(p.prefetch(0, &[200], &mut budget), 0);
        assert_eq!(budget, 4096);
    }

    #[test]
    fn single_slot_cache_thrashes_without_panicking() {
        let mut p = pager(1);
        assert_eq!(p.resolve(1, &[0]), vec![0]);
        assert_eq!(p.resolve(0, &[1]), vec![0]);
        assert_eq!(p.resolve(2, &[2]), vec![0]);
        assert_eq!(p.misses, 3);
        assert_eq!(p.hits, 0);
        // One slot, so the three demand misses collapse into the single
        // live fill for slot 0: layer 2 / expert 2.
        assert_eq!(p.fills_len(), 1);
        assert_eq!(p.take_fills(), vec![(2, 2, 0)]);
        assert_eq!(p.fills_len(), 0);
    }

    /// Regression: a slot evicted twice before `take_fills` must not leave a
    /// stale fill for the expert that was thrown out.
    ///
    /// Prefetch puts expert A into slot S; a demand miss then evicts S for
    /// expert B. Uploading A's weights into S would corrupt the cache.
    #[test]
    fn evicting_a_pending_fill_slot_rewrites_the_fill() {
        let mut p = pager(2);
        let mut budget = 4096;
        assert_eq!(p.prefetch(1, &[0, 1], &mut budget), 2);
        assert_eq!(p.fills_len(), 2);
        // No free slot left: the demand miss takes the class-0 LRU (slot 0).
        assert_eq!(p.resolve(0, &[5]), vec![0]);
        let fills = p.take_fills();
        assert_eq!(fills.len(), 2, "one entry per pending slot: {fills:?}");
        assert_eq!(fills, vec![(0, 5, 0), (1, 1, 1)]);
        // Every entry names the expert actually resident in the slot.
        for &(l, e, s) in &fills {
            assert_eq!(slot_at(&p, l as usize, e as usize), s, "stale fill in {fills:?}");
        }
        assert!(p.pending_fill.iter().all(|&v| v == NONE), "pending_fill not cleared");
    }

    /// Regression: thrashing a single slot through prefetch and demand must
    /// yield exactly one fill per `take_fills`, always the live resident.
    #[test]
    fn take_fills_returns_at_most_one_entry_per_slot() {
        let mut p = pager(1);
        let mut budget = 1 << 20;
        for round in 0..8u32 {
            assert_eq!(p.prefetch(1, &[round], &mut budget), 1);
            assert_eq!(p.fills_len(), 1, "slot 0 already has a pending fill");
            assert_eq!(p.prefetch(2, &[round], &mut budget), 1);
            assert_eq!(p.fills_len(), 1, "re-evicting slot 0 rewrites in place");
            assert_eq!(p.resolve(3, &[round]), vec![0]);
            let fills = p.take_fills();
            assert_eq!(fills, vec![(3, round, 0)], "round {round}");
            assert_eq!(p.fills_len(), 0);
        }
        assert_eq!(p.misses, 8);
        assert_eq!(p.hits, 0);
    }

    /// `touch` skips the list surgery when the slot already is the class
    /// tail; the order of the other slots must survive that fast path.
    #[test]
    fn repeated_hits_keep_lru_order_intact() {
        let mut p = pager(3);
        p.resolve(1, &[0, 1, 2]);
        // class-0 order, LRU -> MRU: 0, 1, 2
        for _ in 0..3 {
            p.resolve(1, &[2]);
        }
        assert_eq!(class_of(p.slots[2].uses), 1);
        assert_eq!((p.head[0], p.tail[0]), (0, 1));
        assert_eq!((p.head[1], p.tail[1]), (2, 2));
        // Still evicts the class-0 LRU, not the promoted slot.
        assert_eq!(p.resolve(0, &[7]), vec![0]);
        assert_eq!(slot_at(&p, 1, 0), NONE);
        assert_eq!(slot_at(&p, 1, 2), 2);
    }

    /// Every slot belongs to the protected layer: `victim` must decide that
    /// from the per-class counts, return `NONE`, and leave the cache intact.
    #[test]
    fn resolve_from_a_fully_protected_cache_returns_none() {
        let mut p = pager(3);
        assert_eq!(p.resolve(1, &[0, 1, 2]), vec![0, 1, 2]);
        // Every slot now belongs to layer 1, so a fourth expert has no victim
        // that is not the protected layer itself.
        assert_eq!(p.resolve(1, &[3]), vec![NONE]);
        assert_eq!(p.misses, 4);
        assert_eq!(p.fills_len(), 3, "a failed resolve must not queue a fill");
        assert_eq!(slot_at(&p, 1, 0), 0);
        // Another layer may still evict the class-0 LRU.
        assert_eq!(p.resolve(0, &[3]), vec![0]);
        assert_eq!(slot_at(&p, 1, 0), NONE);
        assert_eq!(slot_at(&p, 0, 3), 0);
        assert_eq!(p.misses, 5);
    }

    /// A protected class must be skipped without hiding a victim in a later
    /// class: class 0 is all layer 1, class 1 holds a layer-2 slot.
    #[test]
    fn victim_skips_protected_classes_but_finds_a_later_one() {
        let mut p = pager(3);
        assert_eq!(p.resolve(1, &[0, 1]), vec![0, 1]);
        assert_eq!(p.resolve(2, &[3]), vec![2]);
        p.resolve(2, &[3]); // uses 1
        p.resolve(2, &[3]); // uses 2 -> class 1
        assert_eq!(class_of(p.slots[2].uses), 1);
        assert_eq!((p.head[0], p.head[1]), (0, 2));
        // Class 0 is entirely the protected layer 1, so the only candidate
        // is the promoted slot 2 on layer 2.
        assert_eq!(p.resolve(1, &[4]), vec![2]);
        assert_eq!(slot_at(&p, 2, 3), NONE);
        assert_eq!(slot_at(&p, 1, 4), 2);
    }

    /// Eviction parity (Prometheus suite): one resolve batch never aliases
    /// two experts into one slot, and a layer in flight never evicts a slot
    /// it already read — an expert that does not fit is `NONE`, never a
    /// stolen slot.
    #[test]
    fn resolve_batch_never_aliases_slots() {
        let mut p = pager(2);
        let slots = p.resolve(0, &[5, 6, 7]);
        assert_ne!(slots[0], slots[1], "distinct experts, distinct slots");
        assert_eq!(slots[2], NONE, "fully protected pool: no slot to take");
        // The two resident experts are still mapped to their slots.
        assert_eq!(slot_at(&p, 0, 5), slots[0]);
        assert_eq!(slot_at(&p, 0, 6), slots[1]);
        assert_eq!(slot_at(&p, 0, 7), NONE);
        // Duplicate ids in one batch resolve to the same slot, not a second.
        assert_eq!(p.resolve(0, &[5, 5]), vec![slots[0], slots[0]]);
    }

    /// Eviction parity (Prometheus suite): with two layers sharing a small
    /// pool, alternating resolves keep both layers resident — neither layer
    /// can starve the other, because a resolve only evicts outside its own
    /// layer.
    #[test]
    fn alternating_layers_share_the_pool_fairly() {
        let mut p = pager(2);
        for _ in 0..10u32 {
            assert_eq!(p.resolve(0, &[0]), vec![0]);
            assert_eq!(p.resolve(1, &[1]), vec![1]);
        }
        assert_eq!(p.hits, 18, "both layers keep hitting their own slots");
        assert_eq!(p.misses, 2, "only the two cold starts");
        assert_eq!(slot_at(&p, 0, 0), 0);
        assert_eq!(slot_at(&p, 1, 1), 1);
    }

    #[test]
    fn class_of_boundary_table() {
        for (uses, want) in [
            (0, 0),
            (1, 0),
            (2, 1),
            (3, 1),
            (4, 2),
            (7, 2),
            (8, 3),
            (255, 7),
            (u32::MAX, 7),
        ] {
            assert_eq!(class_of(uses), want, "class_of({uses})");
        }
    }

    /// `drain_fills` hands back exactly what `take_fills` would and reuses
    /// both the caller's buffer and the pager's own fill plan.
    #[test]
    fn drain_fills_matches_take_fills_and_reuses_buffers() {
        let mut a = pager(4);
        let mut b = pager(4);
        let mut out: Vec<(u32, u32, u32)> = Vec::new();
        let mut budget = 4096;
        assert_eq!(a.prefetch(1, &[0, 1, 2, 3], &mut budget), 4);
        let mut budget = 4096;
        assert_eq!(b.prefetch(1, &[0, 1, 2, 3], &mut budget), 4);
        a.drain_fills(&mut out);
        assert_eq!(out.len(), 4);
        assert_eq!(out, b.take_fills());
        let out_cap = out.capacity();
        let plan_cap = a.fills.capacity();
        for round in 0..8u32 {
            assert_eq!(a.resolve(0, &[round]), b.resolve(0, &[round]));
            a.drain_fills(&mut out);
            assert_eq!(out, b.take_fills(), "round {round}");
            assert_eq!(out.capacity(), out_cap, "drain_fills reallocated `out`");
            assert_eq!(
                a.fills.capacity(),
                plan_cap,
                "drain_fills reallocated the fill plan"
            );
        }
        assert!(a.pending_fill.iter().all(|&v| v == NONE), "pending_fill not cleared");
        assert_eq!(a.fills_len(), 0);
    }

    #[test]
    #[should_panic(expected = "pager needs >= 1 slot")]
    fn zero_slots_panics() {
        let _ = Pager::new(layout(4, 8), 4, 0);
    }

    #[test]
    #[should_panic(expected = "bytes_per_expert must cover every layer")]
    fn layout_length_mismatch_panics() {
        let mut l = layout(4, 8);
        l.bytes_per_expert.pop();
        let _ = Pager::new(l, 4, 4096);
    }

    #[test]
    fn resolve_into_matches_resolve_and_reuses_capacity() {
        let mut a = pager(4);
        let mut b = pager(4);
        let mut out: Vec<u32> = Vec::new();
        for (layer, ids) in [
            (0u32, vec![0u32, 1]),
            (0, vec![2, 3, 4]),
            (1, vec![5]),
            (3, vec![0, 7, 200]),
            (9, vec![1, 2]),
        ] {
            let want = a.resolve(layer, &ids);
            let cap = out.capacity();
            b.resolve_into(layer, &ids, &mut out);
            assert_eq!(out, want, "layer {layer} experts {ids:?}");
            if cap >= ids.len() {
                assert_eq!(out.capacity(), cap, "resolve_into reallocated with spare capacity");
            }
        }
        // The two pagers went through the same sequence of state changes.
        assert_eq!((a.hits, a.misses), (b.hits, b.misses));
        assert_eq!(a.fills_len(), b.fills_len());
        assert_eq!(a.take_fills(), b.take_fills());
        // A shorter call clears the previous, longer result.
        let mut out: Vec<u32> = Vec::with_capacity(8);
        let cap = out.capacity();
        let ptr = out.as_ptr();
        b.resolve_into(1, &[0, 1, 2], &mut out);
        b.resolve_into(1, &[0], &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out.capacity(), cap);
        assert_eq!(out.as_ptr(), ptr, "resolve_into moved the buffer");
    }

    /// BEFORE/AFTER benchmark: 1200 slots, 500 tokens x 48 visits x 8
    /// experts with a hot+cold (zipf-ish) distribution.
    ///
    /// The routing is generated up front so the timed loop measures the pager.
    /// The three passes differ only in how they hand the results back:
    /// `resolve` allocates the slot vector vs `resolve_into` reusing one, and
    /// `take_fills` allocating the fill batch vs `drain_fills` reusing one.
    #[test]
    #[ignore = "benchmark"]
    fn bench_pager_1200_slots() {
        let n_layers = 24usize;
        let n_expert = 128usize;
        let layout = ExpertLayout {
            bytes_per_expert: vec![3 * 1024 * 1024; n_layers],
            n_expert,
            n_expert_used: 8,
        };
        // 48 visits: 6 pre, 18 loop (3 x 6..18 would be 12x3 but keep 48
        // total like the real schedule: 6 + 36 + 6).
        let mut order: Vec<u32> = (0..24).collect();
        order.truncate(48);
        while order.len() < 48 {
            order.extend(6..18u32);
        }
        order.truncate(48);

        let n_tokens = 500u32;
        let mut seed = 0x243f_6a88_85a3_08d3_u64;
        let mut rng = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut routing: Vec<(u32, [u32; 8])> = Vec::with_capacity(n_tokens as usize * 48);
        for _ in 0..n_tokens {
            for &l in &order {
                let mut experts = [0u32; 8];
                for e in &mut experts {
                    // 60% hot set (8 experts), 40% cold (all 128)
                    let hot = rng() % 100 < 60;
                    *e = if hot { (rng() % 8) as u32 } else { (rng() % 128) as u32 };
                }
                routing.push((l, experts));
            }
        }

        let mut totals = [0.0f64; 3];
        for (mode, total) in totals.iter_mut().enumerate() {
            let mut p = Pager::new(layout.clone(), n_layers, 1200 * 3 * 1024 * 1024);
            assert_eq!(p.n_slots(), 1200);
            let mut slots = Vec::with_capacity(8);
            let mut fills: Vec<(u32, u32, u32)> = Vec::new();
            // Best of five: the pager reaches steady state after one sweep,
            // and the minimum is far less noisy than a single pass.
            let mut best = f64::INFINITY;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                for &(layer, experts) in &routing {
                    let mut budget = 4 * 1024 * 1024;
                    p.prefetch(layer, &experts, &mut budget);
                    if mode == 0 {
                        let _ = p.resolve(layer, &experts);
                    } else {
                        p.resolve_into(layer, &experts, &mut slots);
                        std::hint::black_box(&slots);
                    }
                    if mode == 2 {
                        p.drain_fills(&mut fills);
                        std::hint::black_box(&fills);
                    } else {
                        p.take_fills();
                    }
                }
                best = best.min(t.elapsed().as_secs_f64() * 1e3);
            }
            *total = best;
            println!(
                "bench_pager_1200_slots[{}]: total {:.1} ms, {:.2} us/token, hits {} misses {}",
                ["resolve alloc + take_fills", "resolve_into + take_fills", "resolve_into + drain_fills"][mode],
                *total,
                *total * 1e3 / f64::from(n_tokens),
                p.hits,
                p.misses
            );
        }
        println!(
            "bench_pager_1200_slots: resolve_into is {:.2}x the allocating path",
            totals[0] / totals[1]
        );
        println!(
            "bench_pager_1200_slots: drain_fills is {:.2}x take_fills",
            totals[1] / totals[2]
        );
    }

    /// Isolate the slot-vector allocation: a warm pager on an all-hit route,
    /// 200k calls, so the only difference between the two modes is the vector.
    #[test]
    #[ignore = "benchmark"]
    fn bench_pager_hit_path() {
        let n_layers = 24usize;
        let layout = ExpertLayout {
            bytes_per_expert: vec![3 * 1024 * 1024; n_layers],
            n_expert: 128,
            n_expert_used: 8,
        };
        let ids: Vec<u32> = (0..8).collect();
        let mut per_call = [0.0f64; 2];
        for (mode, cost) in per_call.iter_mut().enumerate() {
            let mut p = Pager::new(layout.clone(), n_layers, 1200 * 3 * 1024 * 1024);
            let mut slots = Vec::with_capacity(8);
            let mut sink = 0u32;
            for _ in 0..1000 {
                sink += p.resolve(0, &ids)[0]; // warm the mapping
            }
            let t = std::time::Instant::now();
            for _ in 0..200_000 {
                if mode == 0 {
                    sink += p.resolve(0, &ids)[0];
                } else {
                    p.resolve_into(0, &ids, &mut slots);
                    sink += slots[0];
                }
            }
            std::hint::black_box(sink);
            *cost = t.elapsed().as_secs_f64() * 1e9 / 200_000.0;
            println!(
                "bench_pager_hit_path[{}]: {:.1} ns/resolve",
                if mode == 0 { "resolve alloc" } else { "resolve_into reused" },
                *cost
            );
        }
        println!(
            "bench_pager_hit_path: resolve_into is {:.2}x the allocating path",
            per_call[0] / per_call[1]
        );
    }
}
