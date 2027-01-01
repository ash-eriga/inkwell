//! Adaptive `SmartMemory` (or pure SSD) host backing plus a small pinned H2D
//! staging ring for desktop / memory-constrained Inkling runs.

use inkwell_core::runtime_config::HostRam;
use inkwell_core::{Error, Result};
use inkwell_cuda::{sys, CudaEvent, DeviceSlice};
use inkwell_st::{ModelDir, TensorEntry};

use super::cold_pool::{ColdJob, ColdReadPool};

use super::scratch::{OwnedAllocs, OwnedPinned};
use super::weights::ExpertGeom;
use crate::expert_fill::{copy_expert_from_entries, expert_tensor_entries};
use crate::inkling_host_pager::HostTierPager;
use crate::smart_mem::{Sample, SmartMemory};

/// Cap on the pinned H2D staging ring used in `HostBacking::Paged` mode.
const PAGED_STAGE_CAP_BYTES: usize = 48 << 20;
/// Compact 4 KiB-aligned direct-pinned block stride (2624 KiB = 2.5625 MiB).
/// Covers 89.6% of Inkling experts and fits +51% more pinned experts per MiB.
const PAGED_DIRECT_PIN_STRIDE: usize = 2_686_976;
/// Number of lightweight circular byte-range descriptors sharing the 48 MiB ring.
/// At ~1.7 MiB average expert size, the ring holds ~28 concurrent experts.
const MAX_RING_DESCS: usize = 36;

struct RingSlot {
    off: usize,
    end: usize,
    ev: CudaEvent,
    armed: bool,
}

/// Whether a cold expert read uses normal admission or scan-resistant
/// admission (so streaming prefill waves cannot evict hot decode experts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AdmitPolicy {
    Decode,
    Scan,
    /// Permanent VRAM `ExpertPool` fill: never admit cold reads to
    /// `SmartMemory`, drop clean shard pages, and drop any existing RAM copy.
    Exclusive,
}

/// Where an `Overflow` expert's staging bytes live for the current visit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OverflowSlot {
    /// Entry in the fixed pinned H2D staging ring.
    Ring(usize),
    /// Entry in the lazily grown extra overflow slab (`0 bytes` when unused).
    Extra(usize),
}

/// Adaptive `SmartMemory` (or pure SSD) host backing plus a small pinned H2D
/// staging ring for desktop / memory-constrained Inkling runs.
pub(super) struct PagedHost {
    pub(super) md: ModelDir,
    /// Flat `(layer * 128 + expert) -> [TensorEntry; 9]` lookup table.
    pub(super) entries: Vec<Option<[TensorEntry; 9]>>,
    pub(super) smart: Option<SmartMemory>,
    pub(super) pager: HostTierPager,
    /// Byte-packed circular pinned H2D staging ring (`PAGED_STAGE_CAP_BYTES`).
    pub(super) stage: DeviceSlice,
    pub(super) stage_stride: usize,
    pub(super) stage_slots: usize,
    ring: Vec<RingSlot>,
    ring_head: usize,
    ring_next: usize,
    /// Lazily allocated overflow buffers for batched verify visits with more
    /// than `stage_slots` simultaneous overflow experts (`0 bytes` for `B=1`).
    overflow_extra: Vec<(OwnedPinned, CudaEvent, bool)>,
    /// Multi-threaded byte-copy pool for parallel `SmartMemory` staging waves.
    pub(super) copy_pool: crate::smart_mem::fill::CopyPool,
    /// Persistent cold-SSD reader pool (eliminates per-visit `thread::scope` spawns).
    pub(super) cold_pool: ColdReadPool,
    promote_ticks: u64,
    pending_promote: Vec<usize>,
    /// `B = 1` upkeep postponed until the next visit's router is in flight.
    pub(super) deferred: super::moe_paged::deferred::Deferred,
}

impl PagedHost {
    /// Build a paged host backing over `md` with zero direct pinned slots and
    /// one small pinned H2D staging ring.
    pub(super) fn new(
        md: ModelDir,
        mem: &mut OwnedAllocs,
        host_ram_mb: HostRam,
        n_layers: usize,
        slot_stride: usize,
        pager: HostTierPager,
    ) -> Result<Box<Self>> {
        let mut entries: Vec<Option<[TensorEntry; 9]>> = vec![None; n_layers * 128];
        let mut expert_sizes = vec![0usize; n_layers * 128];
        for e in &md.experts {
            let l = usize::try_from(e.layer).map_err(|_| Error::Format("expert layer".into()))?;
            let x = usize::try_from(e.expert).map_err(|_| Error::Format("expert index".into()))?;
            let flat = l * 128 + x;
            entries[flat] = Some(expert_tensor_entries(&md, e)?);
            expert_sizes[flat] = super::residency::expert_geom(e, 0)?.bytes;
        }
        #[cfg(target_os = "linux")]
        for s in 0..md.shard_count() {
            let _ = md.advise_shard(s, memmap2::Advice::Random);
        }
        let host_ram_str = match host_ram_mb {
            HostRam::Auto => "auto".to_owned(),
            HostRam::All => "all".to_owned(),
            HostRam::Off => "off".to_owned(),
            HostRam::Megabytes(mib) => mib.to_string(),
        };
        let mut smart = SmartMemory::new_packed(&host_ram_str, n_layers, 128, &expert_sizes);
        if let Some(ref mut sm) = smart {
            if host_ram_mb != HostRam::Off {
                let explicit = inkwell_core::runtime_config::RuntimeConfig::global()
                    .ok()
                    .and_then(|c| c.inkling().expert_policy.smart_pinned_mib);
                let mut cap = explicit.unwrap_or(768);
                if let HostRam::Megabytes(m) = host_ram_mb { cap = cap.min(m); }
                if cap > 0 {
                    let available = crate::smart_mem::available_bytes();
                    sm.configure_direct_with_stride(Some(cap), PAGED_DIRECT_PIN_STRIDE.min(slot_stride));
                    // An explicit pin cap or RAM budget is the caller's exact limit.
                    if explicit.is_none() && matches!(host_ram_mb, HostRam::Auto | HostRam::All) {
                        sm.enable_in_place(available);
                    }
                }
            }
        }
        let stage_cap = PAGED_STAGE_CAP_BYTES.max(slot_stride);
        let stage = mem.pin_host(stage_cap)?;
        let ring = (0..MAX_RING_DESCS)
            .map(|_| Ok(RingSlot { off: 0, end: 0, ev: CudaEvent::dependency()?, armed: false }))
            .collect::<Result<Vec<_>>>()?;
        Ok(Box::new(Self {
            md, entries, smart, pager, stage, stage_stride: slot_stride,
            stage_slots: MAX_RING_DESCS, ring, ring_head: 0, ring_next: 0,
            overflow_extra: Vec::new(),
            copy_pool: crate::smart_mem::fill::CopyPool::new(4)
                .or_else(|_| crate::smart_mem::fill::CopyPool::new(1))
                .map_err(Error::Io)?,
            cold_pool: ColdReadPool::new(3),
            promote_ticks: 0,
            pending_promote: Vec::new(),
            deferred: super::moe_paged::deferred::Deferred::default(),
        }))
    }

    /// Wrap `ring_head` to `0` before a visit when `total_aligned` fits in
    /// the ring but would wrap mid-visit (preventing intra-visit overlap).
    pub(super) fn ensure_contiguous_for_visit(&mut self, total_aligned: usize) {
        if total_aligned <= self.stage.len() && self.ring_head + total_aligned > self.stage.len() {
            self.ring_head = 0;
        }
    }

    /// Reserve a 256-byte-aligned slice of `bytes` in the circular staging
    /// ring, synchronizing any armed prior-visit descriptors that overlap it.
    pub(super) fn reserve_staging_slot(&mut self, bytes: usize) -> Result<usize> {
        let cap = self.stage.len();
        let need = bytes.next_multiple_of(256).max(256);
        if need > cap { return Err(Error::Invalid(format!("expert size {bytes} exceeds staging ring {cap}"))); }
        if self.ring_head + need > cap { self.ring_head = 0; }
        let (start, end) = (self.ring_head, self.ring_head + need);
        let slot = self.ring_next;
        self.ring_next = (slot + 1) % self.ring.len();
        for (idx, r) in self.ring.iter_mut().enumerate() {
            if idx == slot || (r.end > r.off && !(r.end <= start || r.off >= end)) {
                if r.armed { r.ev.synchronize()?; r.armed = false; }
                self.deferred.discard_cold_slot(idx);
            }
        }
        self.ring[slot].off = start;
        self.ring[slot].end = end;
        self.ring_head = end;
        Ok(slot)
    }

    /// Byte offset of descriptor `slot` inside `self.stage`.
    pub(super) fn ring_off(&self, slot: usize) -> usize {
        self.ring[slot].off
    }

    /// Read cold SSD experts into disjoint pre-reserved staging slots without
    /// spawning per-visit threads. Caller calls [`Self::admit_staged_cold`]
    /// after `hit_wave` copies finish so new admissions cannot evict active hits.
    pub(super) fn read_cold_into_staging(
        &mut self, layer: usize, lgeom: &[ExpertGeom], jobs: &[(usize, usize, AdmitPolicy)],
    ) -> Result<()> {
        if jobs.is_empty() { return Ok(()); }
        let mut raw_jobs = Vec::with_capacity(jobs.len());
        for &(expert, slot, _admit) in jobs {
            let entries = self.entries.get(layer * 128 + expert).and_then(Option::as_ref)
                .ok_or_else(|| Error::Format(format!("expert {layer}.{expert} entries missing")))?;
            let g = &lgeom[expert];
            raw_jobs.push(ColdJob {
                md: std::ptr::from_ref(&self.md), entries: std::ptr::from_ref(entries),
                offs: std::ptr::from_ref(&g.off), dst: self.stage_ptr(slot), len: g.bytes,
            });
        }
        self.cold_pool.run(&raw_jobs)?;
        for j in &raw_jobs {
            self.pager.ssd_reads = self.pager.ssd_reads.saturating_add(1);
            // SAFETY: `j.entries` points into `self.entries` for this call.
            self.md.advise_dontneed_tensors(unsafe { (*j.entries).iter() });
        }
        Ok(())
    }

    /// Queue a slab slot for deferred promotion into a zero-copy tier.
    /// Every slot is promoted while free pinned blocks remain. After that,
    /// accept up to 16 in-place page-locks per flush, and once that budget is
    /// spent one swap per 8 ticks so `swap_pin` never thrashes TLBs.
    pub(super) fn note_promote(&mut self, slot: usize) {
        const MAX_LOCKS_PER_FLUSH: usize = 16;
        let Some(sm) = self.smart.as_ref() else { return; };
        let queued = self.pending_promote.len();
        let fits_pool = sm.can_pin_slot(slot);
        let swap_due = fits_pool && queued == 0 && self.promote_ticks.is_multiple_of(8);
        let wanted = (fits_pool && sm.has_free_direct())
            || swap_due
            || (queued < MAX_LOCKS_PER_FLUSH && sm.can_lock_in_place(slot));
        if wanted && !self.pending_promote.contains(&slot) {
            self.pending_promote.push(slot);
        }
    }

    /// Run promotions deferred by [`Self::note_promote`]. Several queued slots
    /// can outrun the in-place budget; only a due tick may then swap, and once.
    pub(super) fn flush_deferred_promote(&mut self) {
        let mut swap_left = self.promote_ticks.is_multiple_of(8);
        self.promote_ticks = self.promote_ticks.wrapping_add(1);
        if let Some(sm) = self.smart.as_mut() {
            for slot in self.pending_promote.drain(..) {
                if sm.can_pin_slot(slot) && sm.has_free_direct() {
                    sm.promote_if_hot(slot);
                } else if !sm.lock_in_place(slot) && swap_left {
                    swap_left = false;
                    sm.promote_if_hot(slot);
                }
            }
        } else {
            self.pending_promote.clear();
        }
    }

    /// Admit cold experts already residing in staging slots into `SmartMemory`.
    pub(super) fn admit_staged_cold(
        &mut self, layer: usize, lgeom: &[ExpertGeom], jobs: &[(usize, usize, AdmitPolicy)],
    ) {
        let Some(sm) = self.smart.as_mut() else { return; };
        let l = u32::try_from(layer).unwrap_or(0);
        let stage_base = self.stage.as_ptr();
        for &(expert, slot, admit) in jobs {
            let g = &lgeom[expert];
            let off = self.ring[slot].off;
            // SAFETY: `ring[slot]` covers `g.bytes` inside `self.stage`.
            let src = unsafe { std::slice::from_raw_parts(stage_base.add(off), g.bytes) };
            let key = (l, u32::try_from(expert).unwrap_or(0));
            let _ = match admit {
                AdmitPolicy::Decode => sm.admit(key, src),
                AdmitPolicy::Scan => sm.admit_scan(key, src),
                AdmitPolicy::Exclusive => false,
            };
        }
    }

    /// Reserve a byte-packed staging slot, wait for overlapping prior GPU reads
    /// if armed, and fill it with `(layer, expert)` from `SmartMemory` or disk.
    pub(super) fn fetch_into_staging(
        &mut self,
        layer: usize,
        expert: usize,
        g: &ExpertGeom,
        admit: AdmitPolicy,
    ) -> Result<usize> {
        let slot = self.reserve_staging_slot(g.bytes)?;
        let off = self.ring[slot].off;
        // SAFETY: `ring[slot]` is a live disjoint slice covering `g.bytes`,
        // and any overlapping prior GPU reader was synchronized above.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.stage.as_ptr().add(off), g.bytes) };
        fill_expert_dst(
            &self.md,
            &self.entries,
            &mut self.smart,
            &mut self.pager,
            layer,
            expert,
            g,
            admit,
            dst,
        )?;
        Ok(slot)
    }

    /// Stage an `Overflow` expert, using the fixed staging ring for the first
    /// `stage_slots` overflows and lazily growing `overflow_extra` beyond that.
    pub(super) fn fetch_into_overflow_slot(
        &mut self,
        overflow_ix: usize,
        layer: usize,
        expert: usize,
        g: &ExpertGeom,
        admit: AdmitPolicy,
    ) -> Result<(*mut u8, OverflowSlot)> {
        if overflow_ix < self.stage_slots {
            let slot = self.fetch_into_staging(layer, expert, g, admit)?;
            return Ok((self.stage_ptr(slot), OverflowSlot::Ring(slot)));
        }
        let extra_ix = overflow_ix - self.stage_slots;
        while self.overflow_extra.len() <= extra_ix {
            let buf = OwnedPinned::new(self.stage_stride)?;
            let ev = CudaEvent::dependency()?;
            self.overflow_extra.push((buf, ev, false));
        }
        let (buf, ev, armed) = &mut self.overflow_extra[extra_ix];
        if *armed {
            ev.synchronize()?;
            *armed = false;
        }
        let ptr = buf.as_ptr();
        // SAFETY: `buf` is a live pinned allocation of `stage_stride` bytes,
        // `g.bytes <= stage_stride`, and any prior GPU read was synced above.
        let dst = unsafe { std::slice::from_raw_parts_mut(ptr, g.bytes) };
        fill_expert_dst(
            &self.md,
            &self.entries,
            &mut self.smart,
            &mut self.pager,
            layer,
            expert,
            g,
            admit,
            dst,
        )?;
        Ok((ptr, OverflowSlot::Extra(extra_ix)))
    }

    /// Raw pointer to the start of staging ring descriptor `slot`.
    pub(super) fn stage_ptr(&self, slot: usize) -> *mut u8 {
        // SAFETY: callers pass indices returned by `reserve_staging_slot`
        // (`< ring.len()`), and `ring[slot].off < stage.len()`.
        unsafe { self.stage.as_ptr().add(self.ring[slot].off) }
    }

    /// Mark staging ring descriptor `slot` as in flight on `stream`.
    pub(super) fn record_staging_event(&mut self, slot: usize, stream: sys::cudaStream_t) -> Result<()> {
        sys::event_record(self.ring[slot].ev.raw(), stream)?;
        self.ring[slot].armed = true;
        Ok(())
    }

    /// Mark an overflow slot (ring or lazy extra buffer) as in flight on `stream`.
    pub(super) fn record_overflow_event(
        &mut self,
        slot: OverflowSlot,
        stream: sys::cudaStream_t,
    ) -> Result<()> {
        match slot {
            OverflowSlot::Ring(s) => self.record_staging_event(s, stream),
            OverflowSlot::Extra(i) => {
                let (_, ev, armed) = &mut self.overflow_extra[i];
                sys::event_record(ev.raw(), stream)?;
                *armed = true;
                Ok(())
            }
        }
    }

    /// Bytes currently allocated in lazily grown overflow staging buffers.
    pub(super) fn overflow_extra_bytes(&self) -> usize {
        self.overflow_extra.len().saturating_mul(self.stage_stride)
    }

    /// Issue one coalesced `MADV_WILLNEED` batch across every expert in
    /// `experts` that is not currently resident in `SmartMemory`.
    pub(super) fn prefetch_experts(&self, layer: usize, experts: &[usize]) {
        #[cfg(target_os = "linux")]
        {
            let l = u32::try_from(layer).unwrap_or(0);
            let refs = experts.iter().filter_map(|&e| {
                let eu = u32::try_from(e).unwrap_or(u32::MAX);
                if self.smart.as_ref().is_some_and(|s| s.has_hit((l, eu))) {
                    return None;
                }
                self.entries.get(layer * 128 + e)?.as_ref()
            }).flatten();
            self.md.prefetch_tensors(refs);
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (layer, experts);
    }

    /// Return `(mode_label, resident_experts, ssd_reads)` for telemetry.
    pub(super) fn telemetry(&self) -> (&'static str, usize, u64) {
        let (mode, resident) = self.smart.as_ref().map_or(("ssd", 0), |s| ("smart", s.resident()));
        (mode, resident, self.pager.ssd_reads)
    }

    /// Build the full `desc_rows` host image from the current `HostTierPager`
    /// VRAM residency (used after chunked prefill writeback).
    pub(super) fn desc_rows_bytes(
        &self,
        geom: &[Box<[ExpertGeom]>],
        cache_base: usize,
        down_suh: Option<&super::residency_suh::ResidentDownSuh>,
    ) -> Vec<u8> {
        let mut rows_h = vec![0u64; geom.len() * 128 * 9];
        for (l, lgeom) in geom.iter().enumerate() {
            for (x, g) in lgeom.iter().enumerate() {
                let row = &mut rows_h[(l * 128 + x) * 9..(l * 128 + x) * 9 + 9];
                if let Some(off) = self.pager.expert_off(l, x) {
                    let eb = cache_base + off;
                    for (k, slot) in row.iter_mut().enumerate() {
                        *slot = (eb + g.off[k]) as u64;
                    }
                }
                if let Some(suh) = down_suh {
                    row[7] = suh.ptr(l, x);
                }
            }
        }
        rows_h.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
}

#[expect(clippy::too_many_arguments, reason = "shared disjoint-borrow helper for ring and extra slots")]
fn fill_expert_dst(
    md: &ModelDir,
    entries_tab: &[Option<[TensorEntry; 9]>],
    smart: &mut Option<SmartMemory>,
    pager: &mut HostTierPager,
    layer: usize,
    expert: usize,
    g: &ExpertGeom,
    admit: AdmitPolicy,
    dst: &mut [u8],
) -> Result<()> {
    let key = (u32::try_from(layer).unwrap_or(0), u32::try_from(expert).unwrap_or(0));
    if let Some(sm) = smart.as_mut() {
        sm.sample(Sample::Throttled);
        let (hit, _) = sm.copy_hit_deferred(key, dst);
        if hit {
            return Ok(());
        }
    }
    let entries = entries_tab
        .get(layer * 128 + expert)
        .and_then(Option::as_ref)
        .ok_or_else(|| Error::Format(format!("expert {layer}.{expert} entries missing")))?;
    #[cfg(target_os = "linux")]
    md.prefetch_tensors(entries.iter());
    copy_expert_from_entries(md, entries, &g.off, dst)?;
    pager.ssd_reads = pager.ssd_reads.saturating_add(1);
    let admitted = if let Some(sm) = smart.as_mut() {
        match admit {
            AdmitPolicy::Decode => sm.admit(key, dst),
            AdmitPolicy::Scan => sm.admit_scan(key, dst),
            AdmitPolicy::Exclusive => false,
        }
    } else {
        false
    };
    if super::paged_wave::should_drop_cold_pages(admitted, smart.is_some()) {
        md.advise_dontneed_tensors(entries.iter());
    }
    Ok(())
}

/// Total expert host bytes needed to pin the full Inkling expert set.
pub(super) fn required_host_bytes(md: &ModelDir) -> Result<usize> {
    let mut total = 0usize;
    for e in &md.experts {
        total = total.saturating_add(super::residency::expert_geom(e, 0)?.bytes);
    }
    Ok(total)
}
