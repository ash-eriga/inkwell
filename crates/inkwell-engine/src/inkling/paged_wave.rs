//! Parallel wave H2D staging for Inkling's host-paged expert pool.
//!
//! Partitions a wave into:
//! 1. Direct-pinned hits (zero-copy `Lease::enqueue_finish_raw` straight to VRAM).
//! 2. `SmartMemory` slab hits (parallel `CopyPool::copy_wave` into the `48 MiB` ring).
//! 3. Cold misses (sorted by safetensors `(shard, file_offset)`, read in parallel
//!    via `ColdReadPool`, H2D DMA enqueued *before* `SmartMemory` admission, and
//!    selective page-cache drop respecting the host RAM reserve).

use inkwell_core::{Error, Result};
use inkwell_cuda::sys;
use inkwell_st::TensorEntry;

use super::cold_pool::ColdJob;
use super::paged_host::{AdmitPolicy, PagedHost};
use super::residency::{ExpertPool, HostBacking};
use super::weights::ExpertGeom;
use crate::smart_mem::Sample;

/// Slack kept above the configured host RAM reserve before dropping clean
/// cold-read page-cache pages.
pub(super) const COLD_CACHE_SLACK_BYTES: usize = 512 << 20;
/// Larger slack required before issuing next-layer `MADV_WILLNEED` lookahead
/// so prefetching page cache cannot trick `SmartMemory` into shrinking its slab.
pub(super) const LOOKAHEAD_CACHE_SLACK_BYTES: usize = 2048 << 20;

/// Configured host RAM reserve in bytes (defaults to `3072 MiB`).
pub(super) fn host_ram_reserve_bytes() -> usize {
    inkwell_core::runtime_config::RuntimeConfig::global()
        .map_or(3072, |cfg| cfg.resources().host_ram_reserve_mib)
        .saturating_mul(1 << 20)
}

/// Drop clean cold-read shard pages when the expert was admitted to
/// `SmartMemory`, when running in pure SSD mode, or when `MemAvailable` is
/// below `reserve + COLD_CACHE_SLACK_BYTES` (including unreadable `0`).
pub(super) fn should_drop_cold_pages_with_avail(
    admitted: bool,
    has_smart: bool,
    avail: usize,
    reserve: usize,
) -> bool {
    admitted || !has_smart || avail < reserve.saturating_add(COLD_CACHE_SLACK_BYTES)
}

/// Convenience wrapper that reads `/proc/meminfo` only when needed.
pub(super) fn should_drop_cold_pages(admitted: bool, has_smart: bool) -> bool {
    if admitted || !has_smart {
        return true;
    }
    let avail = crate::smart_mem::available_bytes();
    let reserve = host_ram_reserve_bytes();
    should_drop_cold_pages_with_avail(admitted, has_smart, avail, reserve)
}

/// Whether next-layer `MADV_WILLNEED` lookahead has safe host RAM headroom
/// (`>= reserve + 2048 MiB`).
pub(super) fn allow_lookahead_prefetch(avail: usize, reserve: usize) -> bool {
    avail >= reserve.saturating_add(LOOKAHEAD_CACHE_SLACK_BYTES)
}

/// Physical safetensors sort key `(shard, file_offset)` for cold reads.
pub(super) fn cold_sort_key(entries: Option<&[TensorEntry; 9]>) -> (u32, u64) {
    entries.map_or((u32::MAX, u64::MAX), |e| (e[0].shard, e[0].offset))
}

/// Choose the maximal prefix `items[start..end]` fitting `cap_bytes` and `max_slots`.
fn next_ring_subwave(
    items: &[(usize, *mut u8, usize)],
    start: usize,
    cap_bytes: usize,
    max_slots: usize,
) -> (usize, usize) {
    let mut end = start;
    let mut sum = 0usize;
    while end < items.len() {
        let count = end - start;
        let need = items[end].2.next_multiple_of(256).max(256);
        if count > 0 && (count >= max_slots || sum.saturating_add(need) > cap_bytes) {
            break;
        }
        sum = sum.saturating_add(need);
        end += 1;
    }
    (end, sum)
}

impl PagedHost {
    /// Stage a wave of `(expert, dst_vram)` pairs on `stream` using direct-pinned
    /// zero-copy, parallel `SmartMemory` copies, and offset-sorted parallel cold reads.
    pub(super) fn copy_wave_h2d(
        &mut self,
        layer: usize,
        lgeom: &[ExpertGeom],
        items: &[(usize, *mut u8)],
        stream: sys::cudaStream_t,
        admit: AdmitPolicy,
    ) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let l = u32::try_from(layer).unwrap_or(0);
        if let Some(sm) = self.smart.as_mut() {
            sm.reap_direct()?;
            sm.sample(Sample::Throttled);
        }
        let mut hits: Vec<(usize, *mut u8, usize)> = Vec::new();
        let mut cold: Vec<(usize, *mut u8, usize)> = Vec::new();
        let excl = admit == AdmitPolicy::Exclusive;
        for &(expert, dst_vram) in items {
            let g = &lgeom[expert];
            let key = (l, u32::try_from(expert).unwrap_or(0));
            if let Some(sm) = self.smart.as_mut() {
                if sm.has_direct_hit(key) {
                    if let Some(lease) = sm.lease_direct(key) {
                        // SAFETY: `dst_vram` covers `g.bytes` in device memory.
                        let tr = unsafe { lease.enqueue_finish_raw(dst_vram, 0, g.bytes, stream)? };
                        sm.retain_direct(tr);
                        if excl {
                            self.deferred.push_direct_drop(layer, expert);
                        }
                        continue;
                    }
                }
            }
            if self.smart.as_ref().is_some_and(|sm| sm.has_hit(key)) {
                hits.push((expert, dst_vram, g.bytes));
            } else {
                cold.push((expert, dst_vram, g.bytes));
            }
        }
        // Copy all resident hits before any cold admission so new admissions
        // can never evict an active hit in this wave.
        if !hits.is_empty() {
            self.stage_hits_wave(l, &hits, stream, admit)?;
            if !excl {
                self.flush_deferred_promote();
            }
        }
        if !cold.is_empty() {
            cold.sort_unstable_by_key(|&(expert, _, _)| {
                cold_sort_key(self.entries.get(layer * 128 + expert).and_then(Option::as_ref))
            });
            self.stage_cold_wave(layer, lgeom, &cold, stream, admit)?;
        }
        Ok(())
    }

    fn stage_hits_wave(
        &mut self,
        l: u32,
        hits: &[(usize, *mut u8, usize)],
        stream: sys::cudaStream_t,
        admit: AdmitPolicy,
    ) -> Result<()> {
        let excl = admit == AdmitPolicy::Exclusive;
        let cap_bytes = self.stage.len();
        let max_slots = self.stage_slots;
        let mut h_off = 0usize;
        while h_off < hits.len() {
            let (h_end, aligned) = next_ring_subwave(hits, h_off, cap_bytes, max_slots);
            let sub = &hits[h_off..h_end];
            self.ensure_contiguous_for_visit(aligned);
            let mut slots = Vec::with_capacity(sub.len());
            let mut roffs = Vec::with_capacity(sub.len());
            for &(_, _, bytes) in sub {
                let slot = self.reserve_staging_slot(bytes)?;
                roffs.push(self.ring_off(slot));
                slots.push(slot);
            }
            if !excl {
                let mut promotes = Vec::new();
                if let Some(sm) = self.smart.as_mut() {
                    for &(expert, _, _) in sub {
                        if let Some(s) = sm.touch_hit_deferred((l, u32::try_from(expert).unwrap_or(0))) {
                            promotes.push(s);
                        }
                    }
                }
                for s in promotes {
                    self.note_promote(s);
                }
            }
            if let Some(sm) = self.smart.as_ref() {
                let base = self.stage.as_ptr();
                self.copy_pool.copy_wave(sub.iter().enumerate().map(|(i, &(expert, _, bytes))| {
                    let src = sm.resident_bytes((l, u32::try_from(expert).unwrap_or(0)), bytes);
                    // SAFETY: `roffs[i]` is a disjoint pre-reserved slice covering `bytes`.
                    let dst = unsafe { std::slice::from_raw_parts_mut(base.add(roffs[i]), bytes) };
                    (src, dst)
                }));
            }
            for (i, &(_, dst_vram, bytes)) in sub.iter().enumerate() {
                let src = self.stage_ptr(slots[i]);
                sys::memcpy_async(dst_vram.cast(), src.cast(), bytes, sys::MEMCPY_H2D, stream)?;
                self.record_staging_event(slots[i], stream)?;
            }
            if excl {
                if let Some(sm) = self.smart.as_mut() {
                    for &(expert, _, _) in sub {
                        sm.drop_exclusive((l, u32::try_from(expert).unwrap_or(0)));
                    }
                }
            }
            h_off = h_end;
        }
        Ok(())
    }

    fn stage_cold_wave(
        &mut self,
        layer: usize,
        lgeom: &[ExpertGeom],
        cold: &[(usize, *mut u8, usize)],
        stream: sys::cudaStream_t,
        admit: AdmitPolicy,
    ) -> Result<()> {
        let l = u32::try_from(layer).unwrap_or(0);
        let cap_bytes = self.stage.len();
        let max_slots = self.stage_slots;
        let reserve = host_ram_reserve_bytes();
        let mut c_off = 0usize;
        while c_off < cold.len() {
            let (c_end, aligned) = next_ring_subwave(cold, c_off, cap_bytes, max_slots);
            let sub = &cold[c_off..c_end];
            self.ensure_contiguous_for_visit(aligned);
            let mut slots = Vec::with_capacity(sub.len());
            let mut roffs = Vec::with_capacity(sub.len());
            for &(_, _, bytes) in sub {
                let slot = self.reserve_staging_slot(bytes)?;
                roffs.push(self.ring_off(slot));
                slots.push(slot);
            }
            let stage_base = self.stage.as_ptr();
            let mut raw_jobs = Vec::with_capacity(sub.len());
            for (i, &(expert, _, bytes)) in sub.iter().enumerate() {
                let entries = self
                    .entries
                    .get(layer * 128 + expert)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| Error::Format(format!("expert {layer}.{expert} entries missing")))?;
                let g = &lgeom[expert];
                // SAFETY: `roffs[i]` is a disjoint pre-reserved slice covering `bytes`.
                let dst = unsafe { stage_base.add(roffs[i]) };
                raw_jobs.push(ColdJob {
                    md: std::ptr::from_ref(&self.md),
                    entries: std::ptr::from_ref(entries),
                    offs: std::ptr::from_ref(&g.off),
                    dst,
                    len: bytes,
                });
            }
            self.cold_pool.run(&raw_jobs)?;
            self.pager.ssd_reads = self.pager.ssd_reads.saturating_add(raw_jobs.len() as u64);
            // Queue H2D DMA immediately before SmartMemory admission copies so
            // PCIe transfer overlaps with CPU admission memcpy.
            for (i, &(_, dst_vram, bytes)) in sub.iter().enumerate() {
                let src = self.stage_ptr(slots[i]);
                sys::memcpy_async(dst_vram.cast(), src.cast(), bytes, sys::MEMCPY_H2D, stream)?;
                self.record_staging_event(slots[i], stream)?;
            }
            let mut admitted_flags = vec![false; sub.len()];
            if admit != AdmitPolicy::Exclusive {
                if let Some(sm) = self.smart.as_mut() {
                    for (i, &(expert, _, bytes)) in sub.iter().enumerate() {
                        // SAFETY: `roffs[i]` covers `bytes` in `self.stage`; CPU only
                        // reads while H2D DMA reads the same pinned memory.
                        let src = unsafe { std::slice::from_raw_parts(stage_base.add(roffs[i]), bytes) };
                        let key = (l, u32::try_from(expert).unwrap_or(0));
                        admitted_flags[i] = match admit {
                            AdmitPolicy::Decode => sm.admit(key, src),
                            AdmitPolicy::Scan => sm.admit_scan(key, src),
                            AdmitPolicy::Exclusive => false,
                        };
                    }
                }
            }
            let has_smart = self.smart.is_some();
            let need_avail = has_smart && admitted_flags.iter().any(|&a| !a);
            let avail = if need_avail { crate::smart_mem::available_bytes() } else { 0 };
            let mut drop_refs = Vec::new();
            for (i, &(expert, _, _)) in sub.iter().enumerate() {
                if should_drop_cold_pages_with_avail(admitted_flags[i], has_smart, avail, reserve) {
                    if let Some(entries) = self.entries.get(layer * 128 + expert).and_then(Option::as_ref) {
                        drop_refs.extend(entries.iter());
                    }
                }
            }
            if !drop_refs.is_empty() {
                self.md.advise_dontneed_tensors(drop_refs);
            }
            c_off = c_end;
        }
        Ok(())
    }
}

impl ExpertPool {
    /// Bytes held in evictable anonymous `SmartMemory` slab slots (0 when not paged).
    pub(super) fn smart_reclaimable_bytes(&self) -> usize {
        match &self.host {
            HostBacking::Paged(ph) => ph.smart.as_ref().map_or(0, crate::smart_mem::SmartMemory::reclaimable_bytes),
            HostBacking::Pinned(_) => 0,
        }
    }

    /// Copy a wave of `(expert, dst_vram)` pairs into device memory on `stream`.
    /// Paged mode uses direct-pinned zero-copy, parallel `SmartMemory` staging,
    /// and offset-sorted parallel cold SSD reads.
    pub(super) fn copy_wave_h2d(
        &mut self,
        layer: usize,
        items: &[(usize, *mut u8)],
        stream: sys::cudaStream_t,
        admit: AdmitPolicy,
    ) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        match &mut self.host {
            HostBacking::Pinned(blobs) => {
                for &(expert, dst_vram) in items {
                    let g = self.geom[layer][expert];
                    // SAFETY: `blobs[layer]` covers `g.host_off..g.host_off + g.bytes`
                    // and `dst_vram` covers `g.bytes` in device memory.
                    let src = unsafe { blobs[layer].as_const_ptr().add(g.host_off) };
                    sys::memcpy_async(dst_vram.cast(), src.cast(), g.bytes, sys::MEMCPY_H2D, stream)?;
                }
                Ok(())
            }
            HostBacking::Paged(ph) => ph.copy_wave_h2d(layer, &self.geom[layer], items, stream, admit),
        }
    }
}
