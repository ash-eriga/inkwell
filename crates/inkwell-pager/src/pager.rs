use super::{ExpertLayout, NONE};

/// Decoded layer and expert IDs avoid division in the hit path.
#[derive(Debug, Clone, Copy)]
struct Slot {
    layer: u32, // NONE if free
    expert: u32,
    lru_prev: u32, // intrusive linked list within its class
    lru_next: u32,
    free_next: u32, // intrusive singly-linked free list
    uses: u32,      // demand hits — drives the class
}

const FREE_SLOT: Slot = Slot {
    layer: NONE, expert: NONE, lru_prev: NONE, lru_next: NONE, free_next: NONE, uses: 0,
};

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
    fixed_next: Vec<u32>,
    fixed_slots: u32,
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
        Self::partitioned(layout, n_layers, cache_bytes, 0)
    }

    /// Reserve an equal number of non-evictable demand slots per layer.
    /// At least one full layer must fit in the rolling bank.
    ///
    /// # Panics
    /// Invalid pool geometry or insufficient rolling slots.
    #[must_use]
    pub fn partitioned(layout: ExpertLayout, n_layers: usize, cache_bytes: usize, fixed_per_layer: usize) -> Self {
        let slot_bytes = layout.slot_bytes().max(1);
        let n_slots = cache_bytes / slot_bytes;
        let fixed = n_layers * fixed_per_layer;
        assert!(fixed_per_layer == 0 || (fixed_per_layer <= layout.n_expert &&
            n_slots.saturating_sub(fixed) >= layout.n_expert));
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
        let mut slots = vec![FREE_SLOT; n_slots];
        // free list: 0 -> 1 -> ... -> n_slots-1 -> NONE
        for (i, s) in slots.iter_mut().enumerate() {
            s.free_next = if i + 1 < n_slots { (i + 1) as u32 } else { NONE };
        }
        Self {
            slots,
            head: [NONE; N_CLASS],
            tail: [NONE; N_CLASS],
            free_head: fixed as u32,
            fixed_next: (0..n_layers).filter(|_| fixed != 0).map(|l| (l * fixed_per_layer) as u32).collect(),
            fixed_slots: fixed as u32,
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

    /// Iterate over the currently assigned slot keys.
    pub fn resident_keys(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.slots.iter().filter(|s| s.layer != NONE).map(|s| (s.layer, s.expert))
    }

    /// Count live assignments, not reserved capacity, in the fixed bank.
    #[must_use]
    pub fn fixed_resident(&self) -> usize {
        self.slots[..self.fixed_slots as usize].iter().filter(|s| s.layer != NONE).count()
    }

    /// Reset request-local rolling assignments, leaving fixed weights live.
    /// The caller must have completed all queued fills.
    pub fn clear_rolling(&mut self) {
        let n = self.n_expert as usize;
        let len = self.slots.len();
        for i in self.fixed_slots as usize..len {
            let slot = &mut self.slots[i];
            if slot.layer != NONE {
                self.slot_map[slot.layer as usize * n + slot.expert as usize] = NONE;
            }
            *slot = Slot { layer: NONE, expert: NONE, lru_prev: NONE, lru_next: NONE,
                free_next: if i + 1 < len { (i + 1) as u32 } else { NONE }, uses: 0 };
        }
        self.free_head = self.fixed_slots;
        self.head.fill(NONE);
        self.tail.fill(NONE);
        self.class_len.fill(0);
        self.class_layer.fill(0);
        self.evictions.clear();
        self.fills.clear();
        self.pending_fill.fill(NONE);
        self.hits = 0;
        self.misses = 0;
        self.prefetch_bytes = 0;
    }

    fn populate_fixed(&mut self, layer: u32, ids: &[u32]) {
        let l = layer as usize;
        let Some(&start) = self.fixed_next.get(l) else { return; };
        let end = self.fixed_slots / self.n_layers() as u32 * (layer + 1);
        if start == end { return; }
        let n = self.n_expert as usize;
        let base = l * n;
        let mut counts = vec![0usize; n];
        for &id in ids {
            if let Some(count) = counts.get_mut(id as usize) { *count += 1; }
        }
        let mut ranked: Vec<_> = counts.into_iter().enumerate()
            .filter(|&(e, count)| count > 0 && self.slot_map[base + e] == NONE)
            .collect();
        ranked.sort_unstable_by_key(|&(e, count)| (std::cmp::Reverse(count), e));
        for (slot, (expert, _)) in (start..end).zip(ranked) {
            let i = slot as usize;
            self.slots[i].layer = layer;
            self.slots[i].expert = expert as u32;
            self.slot_map[base + expert] = slot;
            self.pending_fill[i] = self.fills.len() as u32;
            self.fills.push((layer, expert as u32, slot));
            self.fixed_next[l] = slot + 1;
        }
    }

    /// Change the usable bank size, invalidating only the removed tail.
    ///
    /// # Panics
    /// If `n_slots` leaves no rolling slots.
    pub fn resize(&mut self, n_slots: usize) {
        assert!(n_slots > self.fixed_slots as usize);
        if n_slots == self.n_slots() {
            return;
        }
        if n_slots < self.n_slots() {
            for slot in n_slots..self.n_slots() {
                self.remove_resident(slot as u32);
            }
            self.fills.retain(|&(_, _, slot)| (slot as usize) < n_slots);
            for (index, &(_, _, slot)) in self.fills.iter().enumerate() {
                self.pending_fill[slot as usize] = index as u32;
            }
        }
        self.slots.resize(n_slots, FREE_SLOT);
        self.pending_fill.resize(n_slots, NONE);
        self.free_head = NONE;
        for (index, slot) in self.slots.iter_mut().enumerate().skip(self.fixed_slots as usize).rev() {
            if slot.layer == NONE {
                slot.free_next = self.free_head;
                self.free_head = index as u32;
            }
        }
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

    fn remove_resident(&mut self, slot: u32) {
        let n_layers = self.n_layers();
        let old_layer = self.slots[slot as usize].layer;
        let old_expert = self.slots[slot as usize].expert;
        if old_layer != NONE {
            self.evictions.push((old_layer, old_expert));
            self.slot_map[old_layer as usize * self.n_expert as usize + old_expert as usize] = NONE;
            let c = class_of(self.slots[slot as usize].uses);
            self.unlink(slot, c);
            self.class_len[c] -= 1;
            self.class_layer[c * n_layers + old_layer as usize] -= 1;
        }
    }

    /// Point `slot` at `(layer, expert)` and update the fill plan.
    ///
    /// A slot that already carries a pending fill keeps exactly one entry
    /// in `fills`: it is rewritten in place, so `take_fills` can never hand
    /// the caller weights for an expert that has already been evicted from
    /// that slot.
    fn evict_into(&mut self, slot: u32, layer: u32, expert: u32) {
        self.remove_resident(slot);
        self.slots[slot as usize].layer = layer;
        self.slots[slot as usize].expert = expert;
        self.slots[slot as usize].uses = 0;
        self.link_mru(slot, 0);
        self.class_len[0] += 1;
        self.class_layer[layer as usize] += 1;
        self.slot_map[layer as usize * self.n_expert as usize + expert as usize] = slot;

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
        self.populate_fixed(layer, ids);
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
            } else if slot < self.fixed_slots {
                if self.slots[slot as usize].uses == 0 {
                    self.slots[slot as usize].uses = 1;
                    self.misses += 1;
                } else {
                    self.hits += 1;
                }
                out.push(slot);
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
#[path = "tests.rs"]
mod tests;
