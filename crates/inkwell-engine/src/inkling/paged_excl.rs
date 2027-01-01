//! VRAM-duplicate-first host-RAM coordination for Inkling's host-paged pool.
//!
//! Instead of eagerly dropping VRAM duplicates on promotion (`MADV_DONTNEED`
//! TLB shootdowns + driver pin/unpin churn) or running D2H demotions on the
//! hot path, `SmartMemory` tracks a compact 384-byte VRAM residency bitmap.
//! Under ample RAM every expert stays resident inclusively with zero overhead;
//! under tight RAM, host-slab eviction always evicts VRAM-backed duplicates
//! first, so non-VRAM experts (~3.5–3.6 GiB) plus as many hot VRAM duplicates
//! as fit stay warm in host RAM with zero D2H traffic and zero GPU stalls.

use super::paged_host::{AdmitPolicy, PagedHost};
use super::residency::{ExpertPool, HostBacking};

impl PagedHost {
    /// Admission policy for permanent VRAM `ExpertPool` fills. Always uses
    /// non-destructive `Decode` admission: at budget ceiling `admit_packed`
    /// only lets a VRAM duplicate displace another VRAM duplicate (never a
    /// non-VRAM expert), and non-VRAM experts evict VRAM duplicates first.
    #[inline]
    pub(super) fn fill_admit_policy(&self) -> AdmitPolicy {
        let _ = self;
        AdmitPolicy::Decode
    }

    /// Mark `(layer_ix, expert)` as VRAM-resident and clear any evicted `old`
    /// (including all coalesced evictions reported by `GlobalArena`).
    #[inline]
    pub(super) fn note_vram_fill(&mut self, layer_ix: usize, expert: usize, evicted: Option<usize>) {
        let pager = &mut self.pager;
        if let Some(sm) = self.smart.as_mut() {
            if let Some(arena) = pager.arena.as_mut() {
                for (el, ex) in arena.take_evicted() {
                    sm.clear_vram_resident((u32::from(el), u32::from(ex)));
                }
            }
            let l = u32::try_from(layer_ix).unwrap_or(0);
            if let Some(old) = evicted {
                sm.clear_vram_resident((l, u32::try_from(old).unwrap_or(0)));
            }
            sm.set_vram_resident((l, u32::try_from(expert).unwrap_or(0)));
        }
    }

    /// Rebuild `SmartMemory`'s VRAM residency bitmap from `self.pager`.
    pub(super) fn sync_vram_mask(&mut self) {
        let pager = &mut self.pager;
        if let Some(sm) = self.smart.as_mut() {
            sm.clear_all_vram_bits();
            if let Some(arena) = pager.arena.as_mut() {
                let _ = arena.take_evicted();
                arena.for_each_resident(|l, e| {
                    sm.set_vram_resident((u32::try_from(l).unwrap_or(0), u32::try_from(e).unwrap_or(0)));
                });
            } else {
                for (l, slots) in pager.slot_expert.iter().enumerate() {
                    let lu = u32::try_from(l).unwrap_or(0);
                    for e in slots.iter().flatten() {
                        sm.set_vram_resident((lu, u32::try_from(*e).unwrap_or(0)));
                    }
                }
            }
        }
    }

    /// Drop any host-RAM duplicate for `(layer_ix, expert)` once all CPU
    /// copies out of `SmartMemory` have finished.
    pub(super) fn drop_exclusive_key(&mut self, layer_ix: usize, expert: usize) {
        if let Some(sm) = self.smart.as_mut() {
            let key = (u32::try_from(layer_ix).unwrap_or(0), u32::try_from(expert).unwrap_or(0));
            sm.drop_exclusive(key);
        }
    }

    /// Queue `(layer_ix, expert)` to drop its direct-pinned / in-place locked
    /// duplicate after `reap_direct()` confirms its H2D DMA has finished.
    pub(super) fn queue_direct_drop(&mut self, layer_ix: usize, expert: usize) {
        self.deferred.push_direct_drop(layer_ix, expert);
    }
}

impl ExpertPool {
    /// Admission policy for permanent VRAM `ExpertPool` fills.
    pub(super) fn fill_admit_policy(&self) -> AdmitPolicy {
        match &self.host {
            HostBacking::Paged(ph) => ph.fill_admit_policy(),
            HostBacking::Pinned(_) => AdmitPolicy::Decode,
        }
    }

    /// Mark `(layer, expert)` as VRAM-resident and clear any evicted `old`.
    pub(super) fn note_vram_fill(&mut self, layer: usize, expert: usize, evicted: Option<usize>) {
        if let HostBacking::Paged(ph) = &mut self.host {
            ph.note_vram_fill(layer, expert, evicted);
        }
    }
}
