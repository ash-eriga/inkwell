//! Anonymous host-RAM slab backing `SmartMemory`: supports both uniform
//! fixed-stride slots (Qwen4, legacy tests) and exact page-aligned per-expert
//! packing (Inkling, eliminating the ~46% max-stride waste).

use super::Key;

#[cfg(unix)]
fn host_page_size() -> Option<usize> {
    extern "C" {
        fn getpagesize() -> std::ffi::c_int;
    }
    // SAFETY: `getpagesize` has no arguments or preconditions.
    usize::try_from(unsafe { getpagesize() }).ok().filter(|&p| p > 0)
}

#[derive(Debug)]
struct PackedLayout {
    n_layers: usize,
    experts_per_layer: usize,
    /// `(byte_offset, page_aligned_cap)` per flat slot `0..total`.
    slots: Vec<(usize, usize)>,
    total_bytes: usize,
    avg_stride: usize,
    page: usize,
}

impl PackedLayout {
    fn new(n_layers: usize, experts_per_layer: usize, sizes: &[usize], page: usize) -> Option<Self> {
        let total = n_layers.checked_mul(experts_per_layer)?;
        if total == 0 || sizes.len() != total {
            return None;
        }
        let mut slots = Vec::with_capacity(total);
        let mut off = 0usize;
        for &raw in sizes {
            let cap = if raw == 0 {
                0
            } else {
                raw.checked_add(page - 1)? / page * page
            };
            slots.push((off, cap));
            off = off.checked_add(cap)?;
        }
        let avg_stride = off / total;
        Some(Self { n_layers, experts_per_layer, slots, total_bytes: off, avg_stride, page })
    }

    fn slot_for(&self, key: Key) -> Option<usize> {
        let l = usize::try_from(key.0).ok()?;
        let e = usize::try_from(key.1).ok()?;
        if l >= self.n_layers || e >= self.experts_per_layer {
            return None;
        }
        Some(l * self.experts_per_layer + e)
    }
}

#[derive(Debug)]
pub(super) struct SmartRamSlab {
    #[cfg(unix)]
    pub(super) map: memmap2::MmapMut,
    #[cfg(not(unix))]
    pub(super) map: Vec<Option<Box<[u8]>>>,
    /// Uniform slot stride (or max slot capacity in packed mode).
    pub(super) stride: usize,
    packed: Option<PackedLayout>,
}

impl SmartRamSlab {
    pub(super) fn new(slots: usize, bytes: usize) -> Option<Self> {
        #[cfg(unix)]
        {
            let page = host_page_size()?;
            let stride = bytes.checked_add(page - 1)? / page * page;
            let map = memmap2::MmapOptions::new().len(stride.checked_mul(slots)?).map_anon().ok()?;
            Some(Self { map, stride, packed: None })
        }
        #[cfg(not(unix))]
        { Some(Self { map: vec![None; slots], stride: bytes, packed: None }) }
    }

    pub(super) fn new_packed(n_layers: usize, experts_per_layer: usize, sizes: &[usize]) -> Option<Self> {
        #[cfg(unix)]
        let page = host_page_size()?;
        #[cfg(not(unix))]
        let page = 4096usize;
        let layout = PackedLayout::new(n_layers, experts_per_layer, sizes, page)?;
        let max_cap = layout.slots.iter().map(|&(_, cap)| cap).max().unwrap_or(0);
        if max_cap == 0 || layout.total_bytes == 0 {
            return None;
        }
        #[cfg(unix)]
        let map = memmap2::MmapOptions::new().len(layout.total_bytes).map_anon().ok()?;
        #[cfg(not(unix))]
        let map = vec![None; layout.slots.len()];
        Some(Self { map, stride: max_cap, packed: Some(layout) })
    }

    #[inline]
    pub(super) fn is_packed(&self) -> bool {
        self.packed.is_some()
    }

    #[inline]
    pub(super) fn max_stride(&self) -> usize {
        self.stride
    }

    #[inline]
    pub(super) fn avg_stride(&self) -> usize {
        self.packed.as_ref().map_or(self.stride, |p| p.avg_stride.max(1))
    }

    #[inline]
    pub(super) fn total_bytes(&self) -> usize {
        if let Some(p) = &self.packed {
            return p.total_bytes;
        }
        #[cfg(unix)]
        { self.map.len() }
        #[cfg(not(unix))]
        { self.map.len().saturating_mul(self.stride) }
    }

    #[inline]
    pub(super) fn slot_for(&self, key: Key) -> Option<usize> {
        self.packed.as_ref().and_then(|p| p.slot_for(key))
    }

    #[inline]
    pub(super) fn align_len(&self, raw: usize) -> Option<usize> {
        let page = self.packed.as_ref().map_or(self.stride.max(1), |p| p.page);
        if raw == 0 { return Some(0); }
        Some(raw.checked_add(page - 1)? / page * page)
    }

    #[inline]
    pub(super) fn range(&self, slot: usize) -> (usize, usize) {
        if let Some(p) = &self.packed {
            p.slots[slot]
        } else {
            (slot * self.stride, self.stride)
        }
    }

    #[inline]
    pub(super) fn cap(&self, slot: usize) -> usize {
        self.range(slot).1
    }

    pub(super) fn slice(&self, slot: usize, len: usize) -> &[u8] {
        #[cfg(unix)]
        {
            let (off, cap) = self.range(slot);
            assert!(len <= cap, "slab slice len {len} exceeds slot cap {cap}");
            &self.map[off..off + len]
        }
        #[cfg(not(unix))]
        { &self.map[slot].as_deref().expect("resident slot")[..len] }
    }

    pub(super) fn copy(&self, slot: usize, dst: &mut [u8]) {
        dst.copy_from_slice(self.slice(slot, dst.len()));
    }

    pub(super) fn write(&mut self, slot: usize, src: &[u8]) {
        #[cfg(unix)]
        {
            let (off, cap) = self.range(slot);
            assert!(src.len() <= cap, "slab write len {} exceeds slot cap {cap}", src.len());
            self.map[off..off + src.len()].copy_from_slice(src);
        }
        #[cfg(not(unix))]
        { self.map[slot] = Some(src.into()); }
    }

    pub(super) fn release(&mut self, slot: usize) {
        #[cfg(target_os = "linux")]
        {
            let (off, cap) = self.range(slot);
            if cap > 0 {
                // SAFETY: exclusive access; no references escape and the slot is logically dead.
                let _ = unsafe {
                    self.map.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, off, cap)
                };
            }
        }
        #[cfg(not(unix))]
        { self.map[slot] = None; }
        #[cfg(all(unix, not(target_os = "linux")))]
        let _ = slot;
    }

    /// Borrow `hot`'s immutable bytes and `vic`'s mutable range simultaneously
    /// for a pin swap between two distinct slots.
    #[cfg(unix)]
    pub(super) fn with_pair_mut<R>(
        &mut self,
        hot: usize,
        hot_len: usize,
        vic: usize,
        vic_len: usize,
        f: impl FnOnce(&[u8], &mut [u8]) -> R,
    ) -> R {
        assert_ne!(hot, vic, "swap_pin requires distinct hot and victim slots");
        let (h_off, h_cap) = self.range(hot);
        let (v_off, v_cap) = self.range(vic);
        assert!(hot_len <= h_cap && vic_len <= v_cap, "swap_pin slice exceeds slot cap");
        assert!(h_off + h_cap <= v_off || v_off + v_cap <= h_off, "overlapping slab slots");
        let base = self.map.as_mut_ptr();
        // SAFETY: ranges are strictly disjoint and within `self.map`.
        let (hot_slice, vic_slice) = unsafe {
            (
                std::slice::from_raw_parts(base.add(h_off), hot_len),
                std::slice::from_raw_parts_mut(base.add(v_off), vic_len),
            )
        };
        f(hot_slice, vic_slice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smart_mem::{MemoryTier, PressureSample, SmartMemory, MIB};

    const INKLING_DIST: [(usize, usize); 8] = [
        (1_513_728, 300),
        (1_679_616, 480),
        (2_011_392, 680),
        (2_177_280, 620),
        (2_343_168, 420),
        (2_674_944, 253),
        (3_172_608, 179),
        (4_002_048, 140),
    ];

    fn inkling_sizes() -> Vec<usize> {
        let mut out = Vec::with_capacity(3072);
        for (sz, count) in INKLING_DIST {
            out.extend(std::iter::repeat_n(sz, count));
        }
        assert_eq!(out.len(), 3072);
        out
    }

    #[test]
    fn packed_slab_eliminates_max_stride_waste_and_keeps_slots_aligned() {
        let sizes = inkling_sizes();
        let max_stride = *sizes.iter().max().expect("non-empty");
        let uniform_bytes = 3072 * max_stride.next_multiple_of(4096);
        let slab = SmartRamSlab::new_packed(24, 128, &sizes).expect("packed slab");
        let packed_bytes = slab.total_bytes();
        // ~6.1-6.5 GiB vs ~11.46 GiB uniform (> 40% saved).
        assert!(packed_bytes < (6700 * MIB), "packed {packed_bytes} too large");
        assert!(packed_bytes * 100 < uniform_bytes * 60, "expected >40% savings over {uniform_bytes}");
        assert!(slab.is_packed());
        assert_eq!(slab.max_stride(), max_stride.next_multiple_of(4096));
        let mut cur = 0usize;
        for (i, &raw) in sizes.iter().enumerate() {
            let (off, cap) = slab.range(i);
            assert_eq!(off, cur, "gap/overlap at slot {i}");
            assert_eq!(off % 4096, 0, "unaligned off at slot {i}");
            assert_eq!(cap % 4096, 0, "unaligned cap at slot {i}");
            assert!(cap >= raw && cap - raw < 4096);
            cur += cap;
        }
        assert_eq!(cur, packed_bytes);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn packed_slab_madv_dontneed_zeroes_only_target_slot() {
        let sizes = [4096, 8192, 4096];
        let mut slab = SmartRamSlab::new_packed(1, 3, &sizes).expect("packed");
        slab.write(0, &[0x11; 4096]);
        slab.write(1, &[0x22; 8192]);
        slab.write(2, &[0x33; 4096]);
        slab.release(1);
        let (mut a, mut b, mut c) = ([0; 4096], [0; 8192], [0; 4096]);
        slab.copy(0, &mut a);
        slab.copy(1, &mut b);
        slab.copy(2, &mut c);
        assert_eq!(a, [0x11; 4096]);
        assert_eq!(b, [0x00; 8192]);
        assert_eq!(c, [0x33; 4096]);
    }

    #[test]
    fn packed_smart_memory_byte_cap_fits_more_experts_and_preserves_reserve() {
        let sizes = [2 * MIB, 2 * MIB, 4 * MIB, 2 * MIB];
        // 6 MiB fits 3 small experts (6 MiB) in packed mode vs only 1 in uniform 4 MiB mode.
        let mut cache = SmartMemory::new_packed("6", 1, 4, &sizes).expect("packed cache");
        cache.reserve = 3072 * MIB;
        cache.update(&PressureSample { available: 8192 * MIB, ..PressureSample::default() });
        assert_eq!(cache.tier, Some(MemoryTier::RamActive));
        assert!(cache.admit((0, 0), &vec![1; 2 * MIB]));
        assert!(cache.admit((0, 1), &vec![2; 2 * MIB]));
        assert!(cache.admit((0, 3), &vec![4; 2 * MIB]));
        assert_eq!(cache.resident(), 3);
        assert_eq!(cache.reclaimable_bytes(), 6 * MIB);
        // Admitting the 4 MiB expert evicts two 2 MiB experts to stay <= 6 MiB.
        assert!(cache.admit((0, 2), &vec![3; 4 * MIB]));
        assert!(cache.reclaimable_bytes() <= 6 * MIB);
        assert!(cache.has_hit((0, 2)));
        assert_eq!(cache.resident(), 2);
        // Reserve dip shrinks slab and respects 3072 MiB reserve.
        cache.update(&PressureSample { available: 2048 * MIB, ..PressureSample::default() });
        assert_eq!(cache.tier, Some(MemoryTier::SsdOffload));
        assert_eq!(cache.resident(), 0);
        assert_eq!(cache.reclaimable_bytes(), 0);
    }

    #[test]
    fn packed_exclusive_drop_demote_and_zero_copy_pin_eviction() {
        let sizes = [4096, 8192, 4096, 4096];
        let mut cache = SmartMemory::new_packed("all", 1, 4, &sizes).expect("packed cache");
        cache.reserve = 0;
        cache.tier = Some(MemoryTier::RamActive);
        cache.exclusive_mode = true;
        cache.target_bytes = 20_480;
        assert!(cache.admit((0, 0), &[0xAA; 4096]));
        assert!(cache.admit((0, 1), &[0xBB; 8192]));
        assert_eq!(cache.reclaimable_bytes(), 12_288);
        // Promoting (0, 1) to VRAM frees its 8 KiB host slab slot immediately.
        cache.drop_exclusive((0, 1));
        assert!(!cache.has_hit((0, 1)));
        assert_eq!(cache.reclaimable_bytes(), 4096);
        assert!(cache.can_demote((0, 1), 8192, 0));
        // Over-budget demote is rejected cleanly.
        cache.target_bytes = 8192;
        assert!(!cache.can_demote((0, 1), 8192, 0));
        // Freed credit from promoting (0, 0) allows demoting (0, 1).
        assert!(cache.can_demote((0, 1), 8192, cache.resident_slab_cap((0, 0))));
        // Under RamConstrained, demote/admit stay allowed strictly within budget.
        cache.tier = Some(MemoryTier::RamConstrained);
        assert!(!cache.can_demote((0, 1), 8192, 0));
        assert!(cache.can_demote((0, 1), 8192, cache.resident_slab_cap((0, 0))));
        assert!(cache.admit((0, 1), &[0xBB; 4096]));
        assert!(cache.has_hit((0, 1)));
        // Under SsdOffload, demote is disabled.
        cache.tier = Some(MemoryTier::SsdOffload);
        assert!(!cache.can_demote((0, 2), 4096, 16_384));
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn packed_promote_drops_vram_duplicate_pin_without_slab_writeback() {
        let sizes = [4096, 4096, 4096];
        let mut cache = SmartMemory::new_packed("all", 1, 3, &sizes).expect("packed cache");
        cache.reserve = 0;
        cache.tier = Some(MemoryTier::RamActive);
        cache.target_bytes = 12_288;
        cache.direct.configure(1, 4096);
        assert!(cache.admit((0, 0), &[0x10; 4096]));
        assert!(cache.admit((0, 1), &[0x20; 4096]));
        assert_eq!(cache.direct.resident_slots(), 1);
        assert_eq!(cache.reclaimable_bytes(), 4096);
        let hot_slot = cache.keys[&(0, 1)];
        // Mark (0, 0) as VRAM-resident: promote drops it instead of writing back to slab!
        cache.promote_if_hot_excl(hot_slot, |k| k == (0, 0));
        assert!(!cache.has_hit((0, 0)));
        assert!(cache.direct.is_pinned(hot_slot));
        assert_eq!(cache.direct.resident_slots(), 1);
        assert_eq!(cache.reclaimable_bytes(), 0);
        assert_eq!(cache.resident(), 1);
        let mut out = [0; 4096];
        assert!(cache.copy_hit((0, 1), &mut out));
        assert_eq!(out, [0x20; 4096]);
    }

    #[test]
    fn packed_copy_pool_reads_disjoint_variable_size_slots() {
        let sizes = [4096, 12_288, 8192, 16_384];
        let mut cache = SmartMemory::new_packed("all", 1, 4, &sizes).expect("packed cache");
        cache.reserve = 0;
        cache.tier = Some(MemoryTier::RamActive);
        cache.target_bytes = sizes.iter().sum();
        for (i, &sz) in sizes.iter().enumerate() {
            let payload = vec![u8::try_from(i + 1).expect("fits u8"); sz];
            assert!(cache.admit((0, u32::try_from(i).expect("fits u32")), &payload));
        }
        let mut pool = crate::smart_mem::fill::CopyPool::new(4).expect("copy pool");
        let mut outs: Vec<Vec<u8>> = sizes.iter().map(|&sz| vec![0u8; sz]).collect();
        pool.copy_wave(outs.iter_mut().enumerate().map(|(i, dst)| {
            let key = (0, u32::try_from(i).expect("fits u32"));
            (cache.resident_bytes(key, dst.len()), dst.as_mut_slice())
        }));
        for (i, (out, &sz)) in outs.iter().zip(&sizes).enumerate() {
            assert_eq!(out, &vec![u8::try_from(i + 1).expect("fits u8"); sz]);
        }
    }

    #[test]
    fn packed_adaptive_exclusivity_tracks_host_ram_headroom_with_hysteresis() {
        let sizes = inkling_sizes();
        let mut cache = SmartMemory::new_packed("auto", 24, 128, &sizes).expect("packed");
        cache.reserve = 3072 * MIB;
        // Clear host-sample state from `new_packed` so the assertions are deterministic on any machine.
        cache.tier = None;
        cache.exclusive_mode = false;
        let total = cache.slab.total_bytes();
        // Fits above the 3 GiB reserve without subtracting GROWTH_CUSHION -> inclusive.
        cache.update(&PressureSample { available: 3072 * MIB + total + 128 * MIB, ..PressureSample::default() });
        assert_eq!(cache.tier, Some(MemoryTier::RamActive));
        assert!(!cache.is_exclusive_mode());
        // Simulate filling half the slab: sustainable bytes stay invariant -> still inclusive.
        cache.slab_bytes = total / 2;
        cache.update(&PressureSample {
            available: 3072 * MIB + total + 128 * MIB - total / 2,
            ..PressureSample::default()
        });
        assert!(!cache.is_exclusive_mode());
        // Below reserve + full packed model -> flips exclusive.
        cache.slab_bytes = 0;
        cache.update(&PressureSample { available: 3072 * MIB + total - 128 * MIB, ..PressureSample::default() });
        assert!(cache.is_exclusive_mode());
        // Hysteresis: barely above total (within 256 MiB) stays exclusive.
        cache.update(&PressureSample {
            available: 3072 * MIB + total + 128 * MIB,
            ..PressureSample::default()
        });
        assert!(cache.is_exclusive_mode());
        // Ample recovery (>= 256 MiB above total) flips back to inclusive.
        cache.update(&PressureSample {
            available: 3072 * MIB + total + 384 * MIB,
            ..PressureSample::default()
        });
        assert!(!cache.is_exclusive_mode());
        // Explicit byte cap below total forces exclusive regardless of free RAM.
        let mut capped = SmartMemory::new_packed("4096", 24, 128, &sizes).expect("capped");
        capped.reserve = 3072 * MIB;
        capped.tier = None; capped.exclusive_mode = false;
        capped.update(&PressureSample { available: 16 * 1024 * MIB, ..PressureSample::default() });
        assert!(capped.is_exclusive_mode());
    }

    #[test]
    fn packed_eviction_prefers_vram_duplicates_over_non_vram_experts() {
        let sizes = [4096, 4096, 4096, 4096];
        let mut cache = SmartMemory::new_packed("all", 1, 4, &sizes).expect("packed");
        cache.reserve = 0;
        cache.tier = Some(MemoryTier::RamActive);
        cache.target_bytes = 8192;
        // Admit non-VRAM (0, 0) and VRAM-backed (0, 1) — fills 8 KiB budget.
        assert!(cache.admit((0, 0), &[0x11; 4096]));
        assert!(cache.admit((0, 1), &[0x22; 4096]));
        cache.set_vram_resident((0, 1));
        assert!(cache.is_vram_resident((0, 1)));
        assert!(!cache.is_vram_resident((0, 0)));
        // Incoming VRAM-resident (0, 2) reuses VRAM-duplicate (0, 1) in place
        // (zero MADV_DONTNEED) rather than evicting non-VRAM (0, 0).
        cache.set_vram_resident((0, 2));
        assert!(cache.admit((0, 2), &[0x33; 4096]));
        assert!(cache.has_hit((0, 0)));
        assert!(cache.has_hit((0, 2)));
        assert!(!cache.has_hit((0, 1)));
        // Incoming non-VRAM (0, 3) also evicts VRAM-duplicate (0, 2), keeping (0, 0).
        assert!(cache.admit((0, 3), &[0x44; 4096]));
        assert!(cache.has_hit((0, 0)));
        assert!(cache.has_hit((0, 3)));
        assert!(!cache.has_hit((0, 2)));
        assert_eq!(cache.reclaimable_bytes(), 8192);
        // Once (0, 3) enters VRAM, clearing (0, 1) updates bits accurately.
        cache.clear_vram_resident((0, 1));
        assert!(!cache.is_vram_resident((0, 1)));
        // Budget trim under pressure also evicts VRAM duplicate (0, 3) before non-VRAM.
        cache.clear_all_vram_bits();
        cache.set_vram_resident((0, 3));
        cache.target_bytes = 4096;
        assert!(cache.evict());
        assert!(cache.has_hit((0, 0)));
        assert!(!cache.has_hit((0, 3)));
    }

    #[test]
    fn packed_inplace_best_fit_reuses_larger_victim_and_protects_non_vram_from_dups() {
        let mut cache = SmartMemory::new_packed("all", 1, 4, &[4096, 8192, 12_288, 4096]).expect("packed");
        cache.reserve = 0;
        cache.tier = Some(MemoryTier::RamActive);
        cache.target_bytes = 12_288;
        assert!(cache.admit((0, 0), &[0x11; 4096]));
        assert!(cache.admit((0, 1), &[0x22; 8192]));
        cache.set_vram_resident((0, 1));
        assert_eq!(cache.reclaimable_bytes(), 12_288);
        let big_slot = cache.keys[&(0, 1)];
        // Smaller non-VRAM (0, 3) reuses (0, 1)'s 8 KiB slot in place (no MADV_DONTNEED).
        assert!(cache.admit((0, 3), &[0x33; 4096]));
        assert_eq!((cache.keys[&(0, 3)], cache.reclaimable_bytes()), (big_slot, 12_288));
        assert!(cache.has_hit((0, 0)) && cache.has_hit((0, 3)) && !cache.has_hit((0, 1)));
        let mut out = [0u8; 4096];
        assert!(cache.copy_hit((0, 3), &mut out));
        assert_eq!(out, [0x33; 4096]);
        // At ceiling with only non-VRAM residents, incoming VRAM dup is rejected.
        cache.set_vram_resident((0, 2));
        assert!(!cache.admit((0, 2), &[0x44; 4096]));
        assert!(cache.has_hit((0, 0)) && cache.has_hit((0, 3)) && cache.reclaimable_bytes() == 12_288);
    }
}
