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
    /// Whole blobs still sitting in staging ring slots.
    cold: Vec<ColdAdmit>,
    promote: bool,
    /// Set by `prelaunch_visit` and consumed by the visit that follows: upkeep
    /// ran, the descriptor gather is queued, and the host will have waited for
    /// the router (hence for every earlier visit) before resolving experts.
    pub(in crate::inkling) prelaunched: bool,
}

impl Deferred {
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

    /// Forget blobs whose ring bytes are about to be reused. Skipping an
    /// admission only costs a later re-read.
    pub(in crate::inkling) fn discard_cold(&mut self) {
        self.cold.clear();
    }
}

impl PagedHost {
    /// Run the admissions and promotions queued by the previous visit.
    pub(in crate::inkling) fn finish_deferred(&mut self) {
        for i in 0..self.deferred.cold.len() {
            let ColdAdmit { layer, expert, slot, bytes, admit } = self.deferred.cold[i];
            // SAFETY: the ring slot holds this blob until the next
            // `reserve_staging_slot`, which discards the queue first.
            let src = unsafe { std::slice::from_raw_parts(self.stage_ptr(slot).cast_const(), bytes) };
            let key = (u32::try_from(layer).unwrap_or(0), u32::try_from(expert).unwrap_or(0));
            if let Some(sm) = self.smart.as_mut() {
                let _ = match admit {
                    AdmitPolicy::Decode => sm.admit(key, src),
                    AdmitPolicy::Scan => sm.admit_scan(key, src),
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
        self.finish_deferred();
        if let Some(smart) = self.smart.as_mut() {
            smart.reap_direct()?;
            smart.sample(Sample::Throttled);
        }
        Ok(())
    }
}
