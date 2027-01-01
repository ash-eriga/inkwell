//! Host-only upkeep of the paged decode and verify paths (cold admission,
//! zero-copy promotion, lease reaping, pressure sampling).
//!
//! None of it feeds the current visit, but it takes long enough (blob copies,
//! page-locking) to leave the GPU idle when it runs before the next visit is
//! submitted. It is queued here and run once the next router is in flight.

use inkwell_core::Result;

use super::super::paged_host::{AdmitPolicy, PagedHost};
use crate::smart_mem::Sample;

#[derive(Clone, Copy)]
struct ColdAdmit {
    layer: usize,
    expert: usize,
    slot: usize,
    bytes: usize,
    admit: AdmitPolicy,
}

#[derive(Default)]
pub(in crate::inkling) struct Deferred {
    /// Promoted unpinned slab duplicates ready to release between visits.
    excl_drops: Vec<(usize, usize)>,
    /// Promoted direct-pinned / in-place locked duplicates awaiting DMA reap.
    pending_drop: Vec<(usize, usize)>,
    /// Whole blobs still sitting in staging ring slots.
    cold: Vec<ColdAdmit>,
    promote: bool,
    /// Set by `prelaunch_visit` and consumed by the visit that follows: upkeep
    /// ran, the descriptor gather is queued, and the host will have waited for
    /// the router (hence for every earlier visit) before resolving experts.
    pub(in crate::inkling) prelaunched: bool,
}

impl Deferred {
    pub(in crate::inkling) fn push_excl_drop(&mut self, layer: usize, expert: usize) {
        self.excl_drops.push((layer, expert));
    }

    pub(in crate::inkling) fn push_direct_drop(&mut self, layer: usize, expert: usize) {
        self.pending_drop.push((layer, expert));
    }

    pub(in crate::inkling) fn push_cold(
        &mut self,
        layer: usize,
        expert: usize,
        slot: usize,
        bytes: usize,
        admit: AdmitPolicy,
    ) {
        self.cold.push(ColdAdmit { layer, expert, slot, bytes, admit });
    }

    pub(in crate::inkling) fn request_promote(&mut self) {
        self.promote = true;
    }

    /// Forget any deferred ephemeral cold admission targeting ring descriptor `slot`.
    pub(in crate::inkling) fn discard_cold_slot(&mut self, slot: usize) {
        self.cold.retain(|c| c.slot != slot);
    }
}

impl PagedHost {
    /// Run exclusive drops, completed VRAM D2H demotions, deferred cold
    /// admissions, and deferred zero-copy promotions queued by earlier visits.
    pub(in crate::inkling) fn finish_deferred(&mut self) {
        // 1. Free promoted unpinned slab duplicates first so demotions see the
        //    reclaimed host RAM budget immediately.
        if let Some(sm) = self.smart.as_mut() {
            for (layer, expert) in self.deferred.excl_drops.drain(..) {
                let key = (u32::try_from(layer).unwrap_or(0), u32::try_from(expert).unwrap_or(0));
                sm.drop_exclusive(key);
            }
        } else {
            self.deferred.excl_drops.clear();
        }
        // 2. Drop in-place locked / direct duplicates whose DMA lease has retired
        //    (only if the expert is still resident in VRAM).
        if let Some(sm) = self.smart.as_mut() {
            let pager = &self.pager;
            let mut keep = Vec::new();
            for (layer, expert) in self.deferred.pending_drop.drain(..) {
                if pager.expert_off(layer, expert).is_none() {
                    continue;
                }
                let key = (u32::try_from(layer).unwrap_or(0), u32::try_from(expert).unwrap_or(0));
                if sm.is_direct_leased(key) {
                    keep.push((layer, expert));
                } else {
                    sm.drop_exclusive(key);
                }
            }
            self.deferred.pending_drop = keep;
        } else {
            self.deferred.pending_drop.clear();
        }
        // 3. Admit ephemeral cold overflow blobs still sitting in the ring.
        for i in 0..self.deferred.cold.len() {
            let ColdAdmit { layer, expert, slot, bytes, admit } = self.deferred.cold[i];
            // SAFETY: the ring slot holds this blob until the next
            // `reserve_staging_slot`, which discards overlapping entries first.
            let src = unsafe { std::slice::from_raw_parts(self.stage_ptr(slot).cast_const(), bytes) };
            let key = (u32::try_from(layer).unwrap_or(0), u32::try_from(expert).unwrap_or(0));
            if let Some(sm) = self.smart.as_mut() {
                let _ = match admit {
                    AdmitPolicy::Decode => sm.admit(key, src),
                    AdmitPolicy::Scan => sm.admit_scan(key, src),
                    AdmitPolicy::Exclusive => false,
                };
            }
        }
        self.deferred.cold.clear();
        if std::mem::take(&mut self.deferred.promote) {
            self.flush_deferred_promote();
        }
    }

    /// All between-visit upkeep, in the order the visits used to run it.
    pub(in crate::inkling) fn housekeep(&mut self) -> Result<()> {
        if let Some(smart) = self.smart.as_mut() {
            smart.reap_direct()?;
            smart.sample(Sample::Throttled);
        }
        self.finish_deferred();
        Ok(())
    }
}
