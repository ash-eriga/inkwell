use super::{FREE_SLOT, NONE, Pager, Slot};

#[expect(clippy::cast_possible_truncation, reason = "slot/key indices bounded well below u32::MAX")]
impl Pager {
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

    pub(super) fn populate_fixed(&mut self, layer: u32, ids: &[u32]) {
        let l = layer as usize;
        let Some(&start) = self.fixed_next.get(l) else { return; };
        let end = self.fixed_slots / self.n_layers() as u32 * (layer + 1);
        if start == end { return; }
        let n = self.n_expert as usize;
        let base = l * n;
        if self.fixed_counts.len() != n { self.fixed_counts.resize(n, 0); }
        self.fixed_counts.fill(0);
        for &id in ids {
            if let Some(count) = self.fixed_counts.get_mut(id as usize) { *count += 1; }
        }
        self.fixed_ranked.clear();
        for (expert, &count) in self.fixed_counts.iter().enumerate() {
            if count > 0 && self.slot_map[base + expert] == NONE {
                self.fixed_ranked.push((expert as u32, count));
            }
        }
        self.fixed_ranked.sort_unstable_by_key(|&(expert, count)| (std::cmp::Reverse(count), expert));
        let mut next = start;
        for slot in start..end {
            let Some(&(expert, _)) = self.fixed_ranked.get((slot - start) as usize) else { break; };
            let i = slot as usize;
            self.slots[i].layer = layer;
            self.slots[i].expert = expert;
            self.slot_map[base + expert as usize] = slot;
            self.pending_fill[i] = self.fills.len() as u32;
            self.fills.push((layer, expert, slot));
            next = slot + 1;
        }
        self.fixed_next[l] = next;
    }

    /// Demote all live rolling slots to class 0 (`uses = 0`) without evicting,
    /// preserving relative priority from classes `1..N_CLASS` ascending.
    pub fn decay_uses(&mut self) {
        use super::N_CLASS;
        let mut s = self.head[0];
        while s != NONE {
            if s >= self.fixed_slots {
                self.slots[s as usize].uses = 0;
            }
            s = self.slots[s as usize].lru_next;
        }
        let n_layers = self.n_layers();
        for c in 1..N_CLASS {
            let mut s = self.head[c];
            while s != NONE {
                let next = self.slots[s as usize].lru_next;
                debug_assert!(s >= self.fixed_slots);
                let layer = self.slots[s as usize].layer as usize;
                self.unlink(s, c);
                self.class_len[c] -= 1;
                self.class_layer[c * n_layers + layer] -= 1;
                self.slots[s as usize].uses = 0;
                self.link_mru(s, 0);
                self.class_len[0] += 1;
                self.class_layer[layer] += 1;
                s = next;
            }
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
}
