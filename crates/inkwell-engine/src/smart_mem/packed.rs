//! Byte-budgeted packed-mode operations for `SmartMemory`.

use std::time::{Duration, Instant};

use super::{budget, count_metric, Key, MemoryTier, PinFilter, PinPolicy, SmartMemory, VictimFilter, MIB};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PressureLevel {
    Normal,
    Severe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DupPolicy {
    AllowAny,
    VramDupOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DirectFilter {
    NonDirectOnly,
    AllowInPlace,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SizeMatch {
    Exact,
    BestFit,
}

impl SmartMemory {
    pub(super) fn direct_pool_bytes(&self) -> usize {
        self.direct.cap().saturating_mul(self.direct.max_len())
    }

    pub(super) fn update_packed(
        &mut self,
        old_tier: Option<MemoryTier>,
        avail: usize,
        spare: usize,
        psi: f32,
        pressure: PressureLevel,
    ) {
        let direct_pool = self.direct_pool_bytes();
        let avg = self.slab.avg_stride();
        let pin_slack = self.direct.cap().saturating_mul(self.direct.max_len().saturating_sub(avg));
        let inclusive_need = self.slab.total_bytes().saturating_add(pin_slack);
        let total_cap = self.byte_cap.map_or(inclusive_need, |c| c.min(inclusive_need));
        let held = self.slab_bytes.saturating_add(direct_pool);
        let target_bytes;
        let tier = if self.slots.is_empty() {
            target_bytes = 0;
            MemoryTier::SsdOffload
        } else if pressure == PressureLevel::Severe {
            let trim_r = budget::reserve_trim_bytes(self.reserve.saturating_sub(avail), self.slab_bytes, avg);
            let psi_def = if psi >= 20.0 { (held / 4).clamp(256 * MIB, 512 * MIB) } else { 0 };
            target_bytes = self.slab_bytes.saturating_sub(trim_r.max(psi_def)).saturating_add(direct_pool);
            if target_bytes == 0 { MemoryTier::SsdOffload } else { MemoryTier::RamConstrained }
        } else {
            match old_tier {
                Some(MemoryTier::SsdOffload) if spare < 768 * MIB || psi >= 8.0 => {
                    target_bytes = direct_pool;
                    if target_bytes == 0 { MemoryTier::SsdOffload } else { MemoryTier::RamConstrained }
                }
                Some(MemoryTier::RamConstrained) if spare < 640 * MIB || psi >= 8.0 => {
                    target_bytes = held.min(total_cap);
                    MemoryTier::RamConstrained
                }
                _ if spare < 384 * MIB || psi >= 12.0 => {
                    target_bytes = held.min(total_cap);
                    MemoryTier::RamConstrained
                }
                _ => {
                    let grow = budget::growth_bytes(spare, self.pending_kv, held);
                    target_bytes = held.saturating_add(grow).max(direct_pool).min(total_cap);
                    MemoryTier::RamActive
                }
            }
        };
        let sustainable = held.saturating_add(spare);
        let cap_limit = self.byte_cap.map_or(sustainable, |c| c.min(sustainable));
        let hysteresis = if self.exclusive_mode { 256 * MIB } else { 0 };
        self.exclusive_mode = !matches!(tier, MemoryTier::RamActive)
            || cap_limit < self.slab.total_bytes().saturating_add(hysteresis);
        self.log_tier_change(old_tier, tier, avail);
        self.target_bytes = target_bytes;
        self.target = if target_bytes <= direct_pool {
            self.direct.cap()
        } else {
            (target_bytes / avg).min(self.slots.len())
        };
        while self.slab_bytes.saturating_add(direct_pool) > target_bytes {
            if !self.evict() { break; }
        }
        count_metric("smart_ram_slots", self.keys.len() as u64);
    }

    pub(super) fn return_free_slot(&mut self, slot: usize) {
        if self.slab.is_packed() {
            let cap = self.slab.cap(slot);
            if cap > 0 { self.free_by_cap.entry(cap).or_default().push(slot); }
        } else {
            self.free.push(slot);
        }
    }

    pub(super) fn admit_packed(&mut self, key: Key, src: &[u8], pin: PinPolicy) -> bool {
        if self.keys.contains_key(&key) { return false; }
        let Some(needed_cap) = self.slab.align_len(src.len()) else { return false; };
        if needed_cap == 0 || src.len() > needed_cap { return false; }
        let allow_pin = matches!(pin, PinPolicy::Allow);
        let can_pin = allow_pin && self.direct.has_free() && src.len() <= self.direct.max_len();
        let slab_cap = self.target_bytes.saturating_sub(self.direct_pool_bytes());
        let is_vram_dup = is_bit_set(self.vram_bits.as_deref(), key, &self.slab);
        let slot = if can_pin {
            if let Some(s) = self.pop_free_fit(needed_cap, usize::MAX) {
                s
            } else if let Some(s) = self.take_victim_fit(needed_cap, DupPolicy::AllowAny) {
                s
            } else {
                return false;
            }
        } else {
            if needed_cap > slab_cap { return false; }
            match self.tier {
                Some(MemoryTier::RamActive | MemoryTier::RamConstrained) => {}
                _ => return false,
            }
            if self.slab_bytes.saturating_add(needed_cap) <= slab_cap {
                let max_free_cap = slab_cap.saturating_sub(self.slab_bytes);
                if let Some(s) = self.pop_free_fit(needed_cap, max_free_cap) {
                    s
                } else if let Some(s) = self.take_victim_fit(needed_cap, DupPolicy::AllowAny) {
                    s
                } else {
                    return false;
                }
            } else {
                // At budget ceiling, reuse an existing resident slot with
                // `cap >= needed_cap` in place (zero MADV_DONTNEED, zero TLB
                // shootdowns, zero minor page faults). An incoming VRAM-backed
                // expert may displace another VRAM duplicate, never a non-VRAM expert.
                let dup_policy = if is_vram_dup { DupPolicy::VramDupOnly } else { DupPolicy::AllowAny };
                if let Some(s) = self.take_victim_fit(needed_cap, dup_policy) {
                    s
                } else if is_vram_dup {
                    return false;
                } else {
                    while self.slab_bytes.saturating_add(needed_cap) > slab_cap {
                        if !self.evict() { return false; }
                    }
                    let max_free_cap = slab_cap.saturating_sub(self.slab_bytes);
                    let Some(s) = self.pop_free_fit(needed_cap, max_free_cap) else {
                        return false;
                    };
                    s
                }
            }
        };
        if can_pin && self.direct.admit(slot, src, self.reserve) {
            self.slab.release(slot);
        } else {
            self.slab.write(slot, src);
            self.slab_bytes = self.slab_bytes.saturating_add(self.slab.cap(slot));
        }
        self.slots[slot] = Some((key, false));
        self.slot_len[slot] = src.len();
        self.keys.insert(key, slot);
        count_metric("smart_ram_promotions", 1);
        true
    }

    /// Pop an exact-size free slot first, or the smallest free slot satisfying
    /// `needed_cap <= cap <= max_cap`.
    fn pop_free_fit(&mut self, needed_cap: usize, max_cap: usize) -> Option<usize> {
        if needed_cap > max_cap { return None; }
        if let Some(s) = self.free_by_cap.get_mut(&needed_cap).and_then(Vec::pop) {
            return Some(s);
        }
        let best_cap = self
            .free_by_cap
            .iter()
            .filter(|(&c, v)| c >= needed_cap && c <= max_cap && !v.is_empty())
            .map(|(&c, _)| c)
            .min()?;
        self.free_by_cap.get_mut(&best_cap).and_then(Vec::pop)
    }

    /// Evict a resident unpinned, non-leased slot with `cap >= needed_cap` in
    /// place without calling `MADV_DONTNEED`, preferring VRAM duplicates,
    /// non-`in_place` slots (avoiding `cudaHostUnregister`), and exact-size
    /// or best-fit capacity matches.
    fn take_victim_fit(&mut self, needed_cap: usize, dup_policy: DupPolicy) -> Option<usize> {
        let n = self.slots.len();
        if n == 0 || self.keys.is_empty() { return None; }
        let filters: &[VictimFilter] = match dup_policy {
            DupPolicy::AllowAny => &[VictimFilter::VramDuplicate, VictimFilter::Any],
            DupPolicy::VramDupOnly => &[VictimFilter::VramDuplicate],
        };
        for &filter in filters {
            for (direct_filter, size_match) in [
                (DirectFilter::NonDirectOnly, SizeMatch::Exact),
                (DirectFilter::NonDirectOnly, SizeMatch::BestFit),
                (DirectFilter::AllowInPlace, SizeMatch::BestFit),
            ] {
                if let Some(i) = self.find_victim_fit(needed_cap, filter, direct_filter, size_match) {
                    return Some(i);
                }
            }
        }
        None
    }

    fn find_victim_fit(
        &mut self,
        needed_cap: usize,
        filter: VictimFilter,
        direct_filter: DirectFilter,
        size_match: SizeMatch,
    ) -> Option<usize> {
        let n = self.slots.len();
        let start = match filter {
            VictimFilter::VramDuplicate => self.dup_hand,
            VictimFilter::Any => self.hand,
        };
        let chosen = match size_match {
            SizeMatch::Exact => {
                let mut found = None;
                for step in 0..n.saturating_mul(2) {
                    let i = (start + step) % n;
                    if self.slab.cap(i) != needed_cap || self.direct.leased(i) || self.direct.is_pinned(i) {
                        continue;
                    }
                    if direct_filter == DirectFilter::NonDirectOnly && self.direct.is_direct(i) {
                        continue;
                    }
                    let Some((key, touched)) = self.slots[i].as_mut() else { continue; };
                    if filter == VictimFilter::VramDuplicate && !is_bit_set(self.vram_bits.as_deref(), *key, &self.slab) {
                        continue;
                    }
                    if std::mem::replace(touched, false) { continue; }
                    found = Some(i);
                    break;
                }
                found
            }
            SizeMatch::BestFit => {
                let mut best_cold: Option<(usize, usize)> = None;
                let mut best_warm: Option<(usize, usize)> = None;
                for step in 0..n {
                    let i = (start + step) % n;
                    let c = self.slab.cap(i);
                    if c < needed_cap || self.direct.leased(i) || self.direct.is_pinned(i) {
                        continue;
                    }
                    if direct_filter == DirectFilter::NonDirectOnly && self.direct.is_direct(i) {
                        continue;
                    }
                    let Some((key, touched)) = self.slots[i] else { continue; };
                    if filter == VictimFilter::VramDuplicate && !is_bit_set(self.vram_bits.as_deref(), key, &self.slab) {
                        continue;
                    }
                    if !touched {
                        if best_cold.is_none_or(|(bc, _)| c < bc) {
                            best_cold = Some((c, i));
                            if c == needed_cap { break; }
                        }
                    } else if best_cold.is_none() && best_warm.is_none_or(|(bw, _)| c < bw) {
                        best_warm = Some((c, i));
                    }
                }
                best_cold.or(best_warm).map(|(_, i)| i)
            }
        }?;
        match filter {
            VictimFilter::VramDuplicate => self.dup_hand = (chosen + 1) % n,
            VictimFilter::Any => self.hand = (chosen + 1) % n,
        }
        let slot_cap = self.slab.cap(chosen);
        if let Some((old_key, _)) = self.slots[chosen].take() {
            self.keys.remove(&old_key);
        }
        self.slot_len[chosen] = 0;
        self.direct.release(chosen);
        self.slab_bytes = self.slab_bytes.saturating_sub(slot_cap);
        count_metric("smart_ram_evictions", 1);
        Some(chosen)
    }

    pub(super) fn take_victim_filtered(
        &mut self,
        pin_filter: PinFilter,
        filter: VictimFilter,
    ) -> Option<usize> {
        let allow_pinned = pin_filter == PinFilter::AllowPinned;
        let n = self.slots.len();
        if n == 0 { return None; }
        let hand = match filter {
            VictimFilter::VramDuplicate => &mut self.dup_hand,
            VictimFilter::Any => &mut self.hand,
        };
        for _ in 0..n.saturating_mul(2) {
            let i = *hand;
            *hand = (i + 1) % n;
            if self.direct.leased(i) || (!allow_pinned && self.direct.is_pinned(i)) { continue; }
            let Some((key, touched)) = self.slots[i].as_mut() else { continue; };
            if filter == VictimFilter::VramDuplicate && !is_bit_set(self.vram_bits.as_deref(), *key, &self.slab) {
                continue;
            }
            if std::mem::replace(touched, false) { continue; }
            let was_pinned = self.direct.is_pinned(i);
            self.keys.remove(key);
            self.slots[i] = None;
            self.slot_len[i] = 0;
            self.direct.release(i);
            if !was_pinned {
                self.slab_bytes = self.slab_bytes.saturating_sub(self.slab.cap(i));
            }
            count_metric("smart_ram_evictions", 1);
            return Some(i);
        }
        None
    }

    /// Record whether `key` is currently resident in VRAM so host eviction
    /// prefers VRAM-backed duplicates over non-VRAM experts.
    pub(crate) fn set_vram_resident(&mut self, key: Key) {
        if let (Some(slot), Some(bits)) = (self.slab.slot_for(key), self.vram_bits.as_mut()) {
            bits[slot / 64] |= 1u64 << (slot % 64);
        }
    }

    /// Clear `key`'s VRAM residency bit when evicted from the VRAM pool.
    pub(crate) fn clear_vram_resident(&mut self, key: Key) {
        if let (Some(slot), Some(bits)) = (self.slab.slot_for(key), self.vram_bits.as_mut()) {
            bits[slot / 64] &= !(1u64 << (slot % 64));
        }
    }

    /// Clear all VRAM residency bits (used before a full `sync_vram_mask` pass).
    pub(crate) fn clear_all_vram_bits(&mut self) {
        if let Some(bits) = self.vram_bits.as_mut() {
            bits.fill(0);
        }
    }

    /// Whether `key` is currently marked VRAM-resident.
    #[cfg(test)]
    pub(crate) fn is_vram_resident(&self, key: Key) -> bool {
        is_bit_set(self.vram_bits.as_deref(), key, &self.slab)
    }

    #[cfg(test)]
    pub(crate) fn resident_slab_cap(&self, key: Key) -> usize {
        self.keys.get(&key).filter(|&&i| !self.direct.is_pinned(i)).map_or(0, |&i| self.slab.cap(i))
    }

    pub(crate) fn is_direct_leased(&self, key: Key) -> bool {
        self.keys.get(&key).is_some_and(|&i| self.direct.leased(i))
    }

    /// Whether VRAM + host RAM should run exclusively (dropping VRAM
    /// duplicates because the full packed model does not fit in host RAM
    /// alongside the desktop reserve). With ample RAM this stays `false` so
    /// VRAM evictions are instant zero-cost host-RAM hits.
    #[cfg(test)]
    pub(crate) fn is_exclusive_mode(&self) -> bool {
        self.slab.is_packed() && self.exclusive_mode
    }

    #[cfg(test)]
    pub(crate) fn can_demote(&self, key: Key, bytes: usize, freed_credit: usize) -> bool {
        if !self.is_exclusive_mode()
            || !matches!(self.tier, Some(MemoryTier::RamActive | MemoryTier::RamConstrained))
            || self.keys.contains_key(&key)
        {
            return false;
        }
        if !self.slab.is_packed() {
            return self.keys.len() < self.target;
        }
        let Some(slot) = self.slab.slot_for(key) else { return false; };
        let cap = self.slab.cap(slot);
        if cap == 0 || bytes > cap { return false; }
        let held = self.slab_bytes.saturating_add(self.direct_pool_bytes());
        held.saturating_add(cap) <= self.target_bytes.saturating_add(freed_credit)
    }

    pub(super) fn log_tier_change(&mut self, old_tier: Option<MemoryTier>, tier: MemoryTier, avail: usize) {
        if old_tier != Some(tier) {
            match tier {
                MemoryTier::SsdOffload if self.last_warning.is_none_or(|last| last.elapsed() >= Duration::from_secs(10)) => {
                    self.last_warning = Some(Instant::now());
                    eprintln!("inkwell: host RAM constrained ({} MiB available, {} MiB reserve) — offloading cold experts to SSD (reduced decode speed)", avail / MIB, self.reserve / MIB);
                }
                MemoryTier::RamActive if old_tier == Some(MemoryTier::SsdOffload) => {
                    eprintln!("inkwell: host RAM recovered ({} MiB available) — resuming adaptive RAM expert cache", avail / MIB);
                }
                _ => {}
            }
            self.tier = Some(tier);
            count_metric("smart_tier", match tier { MemoryTier::RamActive => 1, MemoryTier::RamConstrained => 2, MemoryTier::SsdOffload => 3 });
        }
    }
}

fn is_bit_set(bits: Option<&[u64]>, key: Key, slab: &super::slab::SmartRamSlab) -> bool {
    let Some(idx) = slab.slot_for(key) else { return false; };
    bits.and_then(|b| b.get(idx / 64)).is_some_and(|&w| (w >> (idx % 64)) & 1 != 0)
}
