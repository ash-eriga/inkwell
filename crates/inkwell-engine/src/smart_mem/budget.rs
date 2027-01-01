//! Host-RAM budget arithmetic for the expert cache.
//!
//! Committed KV is already missing from `MemAvailable`, so only the KV rows
//! that can still be committed are held back here. Pending KV limits growth;
//! it never counts as pressure, because nothing has been allocated yet.
use super::{SmartMemory, MIB};

/// Spare RAM above the reserve that slab growth never consumes.
const GROWTH_CUSHION: usize = 512 * MIB;
/// Extra room a trim frees beyond the reserve deficit.
const TRIM_CUSHION: usize = 256 * MIB;
/// Cache size that may borrow uncommitted KV room on a tight host. Only slab
/// slots borrow: they can be evicted when the KV arrives, pinned slots cannot.
const WARM_FLOOR: usize = 256 * MIB;

impl SmartMemory {
    /// Set the host KV bytes that the open context can still commit.
    pub(crate) fn set_pending_kv_bytes(&mut self, bytes: usize) {
        self.pending_kv = bytes;
    }

    /// Pinned slots that fit `available` once the pending KV is committed.
    #[cfg(test)]
    pub(super) fn pin_budget(&self, cap_mib: Option<usize>, available: usize) -> usize {
        self.pin_budget_with_stride(cap_mib, available, self.slab.max_stride())
    }

    pub(super) fn pin_budget_with_stride(&self, cap_mib: Option<usize>, available: usize, stride: usize) -> usize {
        pinned_slots(cap_mib, self.slots.len(), stride, available,
            self.reserve.saturating_add(self.pending_kv))
    }
}

fn pinned_slots(cap_mib: Option<usize>, total: usize, stride: usize, available: usize, reserve: usize) -> usize {
    let cap = cap_mib.unwrap_or(5120).saturating_mul(MIB);
    let headroom = if cap_mib.is_some() { 512 * MIB } else { 1024 * MIB };
    let spare = available.saturating_sub(reserve).saturating_sub(headroom);
    total.min(cap.min(spare) / stride)
}

/// Bytes the cache may add on top of the `held` bytes it already owns, which
/// `spare` no longer contains.
pub(super) fn growth_bytes(spare: usize, pending_kv: usize, held: usize) -> usize {
    let above = spare.saturating_sub(GROWTH_CUSHION);
    let sustained = above.saturating_sub(pending_kv);
    let warm = above.min(WARM_FLOOR.saturating_sub(held));
    sustained.max(warm).saturating_mul(3) / 4
}

/// Slots the cache may add on top of the `held` bytes it already owns, which
/// `spare` no longer contains.
pub(super) fn growth_slots(spare: usize, pending_kv: usize, held: usize, stride: usize) -> usize {
    growth_bytes(spare, pending_kv, held) / stride
}

/// Bytes to evict for a reserve `deficit`, rounded up to `unit`.
pub(super) fn reserve_trim_bytes(deficit: usize, slab_bytes: usize, unit: usize) -> usize {
    if deficit == 0 { return 0; }
    let needed = deficit.div_ceil(unit).saturating_mul(unit);
    let cushioned = deficit.saturating_add(TRIM_CUSHION).div_ceil(unit).saturating_mul(unit);
    cushioned.min(needed.saturating_add(slab_bytes.saturating_sub(needed) / 2))
}

/// Slots to evict for a reserve `deficit`. The deficit is always covered in
/// full; the cushion takes at most half of the slab left after that, so a
/// shallow dip cannot flush a small cache into SSD offload.
pub(super) fn reserve_trim(deficit: usize, slab_slots: usize, stride: usize) -> usize {
    if deficit == 0 { return 0; }
    let needed = deficit.div_ceil(stride);
    let cushioned = deficit.saturating_add(TRIM_CUSHION).div_ceil(stride);
    cushioned.min(needed + slab_slots.saturating_sub(needed) / 2)
}

#[cfg(test)]
mod tests;
