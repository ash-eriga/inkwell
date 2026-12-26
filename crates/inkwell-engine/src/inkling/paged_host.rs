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
/// Minimum staging slots so all 8 routed experts of one visit fit at once
/// (even in the all-overflow edge case).
const MIN_PAGED_STAGE_SLOTS: usize = 8;
/// Maximum staging slots in the pinned H2D ring.
const MAX_PAGED_STAGE_SLOTS: usize = 24;

/// Whether a cold expert read uses normal admission or scan-resistant
/// admission (so streaming prefill waves cannot evict hot decode experts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AdmitPolicy {
    Decode,
    Scan,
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
    /// Small pinned H2D staging ring (`stage_slots * stage_stride` bytes).
    pub(super) stage: DeviceSlice,
    pub(super) stage_stride: usize,
    pub(super) stage_slots: usize,
    pub(super) stage_next: usize,
    pub(super) stage_ev: Vec<CudaEvent>,
    pub(super) stage_armed: Vec<bool>,
    /// Lazily allocated overflow buffers for batched verify visits with more
    /// than `stage_slots` simultaneous overflow experts (`0 bytes` for `B=1`).
    overflow_extra: Vec<(OwnedPinned, CudaEvent, bool)>,
    /// Multi-threaded byte-copy pool for parallel `SmartMemory` staging waves.
    pub(super) copy_pool: crate::smart_mem::fill::CopyPool,
    /// Persistent cold-SSD reader pool (eliminates per-visit `thread::scope` spawns).
    cold_pool: ColdReadPool,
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
        for e in &md.experts {
            let l = usize::try_from(e.layer).map_err(|_| Error::Format("expert layer".into()))?;
            let x = usize::try_from(e.expert).map_err(|_| Error::Format("expert index".into()))?;
            entries[l * 128 + x] = Some(expert_tensor_entries(&md, e)?);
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
        // 0 direct pinned slots: never call `configure_direct`, so 100% of
        // host-cached experts live in evictable anonymous `SmartRamSlab` and
        // shrink immediately under desktop RAM/PSI pressure.
        let smart = SmartMemory::new(&host_ram_str, n_layers * 128, slot_stride);
        let stage_slots = (PAGED_STAGE_CAP_BYTES / slot_stride)
            .clamp(MIN_PAGED_STAGE_SLOTS, MAX_PAGED_STAGE_SLOTS);
        let stage = mem.pin_host(stage_slots * slot_stride)?;
        let stage_ev = (0..stage_slots)
            .map(|_| CudaEvent::dependency())
            .collect::<Result<Vec<_>>>()?;
        let stage_armed = vec![false; stage_slots];
        Ok(Box::new(Self {
            md,
            entries,
            smart,
            pager,
            stage,
            stage_stride: slot_stride,
            stage_slots,
            stage_next: 0,
            stage_ev,
            stage_armed,
            overflow_extra: Vec::new(),
            copy_pool: crate::smart_mem::fill::CopyPool::new(4)
                .or_else(|_| crate::smart_mem::fill::CopyPool::new(1))
                .map_err(Error::Io)?,
            cold_pool: ColdReadPool::new(3),
        }))
    }

    /// Reserve the next staging ring slot and wait for its prior GPU read if armed.
    pub(super) fn reserve_staging_slot(&mut self) -> Result<usize> {
        let slot = self.stage_next;
        self.stage_next = (slot + 1) % self.stage_slots;
        if self.stage_armed[slot] {
            self.stage_ev[slot].synchronize()?;
            self.stage_armed[slot] = false;
        }
        Ok(slot)
    }

    /// Read cold SSD experts into disjoint pre-reserved staging slots without
    /// spawning per-visit threads. Caller calls [`Self::admit_staged_cold`]
    /// after `hit_wave` copies finish so new admissions cannot evict active hits.
    pub(super) fn read_cold_into_staging(
        &mut self,
        layer: usize,
        lgeom: &[ExpertGeom],
        jobs: &[(usize, usize, AdmitPolicy)],
    ) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        let stage_base = self.stage.as_ptr();
        let stage_stride = self.stage_stride;
        let mut raw_jobs = Vec::with_capacity(jobs.len());
        for &(expert, slot, _admit) in jobs {
            let entries = self
                .entries
                .get(layer * 128 + expert)
                .and_then(Option::as_ref)
                .ok_or_else(|| Error::Format(format!("expert {layer}.{expert} entries missing")))?;
            let g = &lgeom[expert];
            // SAFETY: `slot < self.stage_slots` and `g.bytes <= stage_stride`.
            let dst = unsafe { stage_base.add(slot * stage_stride) };
            raw_jobs.push(ColdJob {
                md: std::ptr::from_ref(&self.md),
                entries: std::ptr::from_ref(entries),
                offs: std::ptr::from_ref(&g.off),
                dst,
                len: g.bytes,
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

    /// Admit cold experts already residing in staging slots into `SmartMemory`.
    pub(super) fn admit_staged_cold(
        &mut self,
        layer: usize,
        lgeom: &[ExpertGeom],
        jobs: &[(usize, usize, AdmitPolicy)],
    ) {
        let Some(sm) = self.smart.as_mut() else {
            return;
        };
        let l = u32::try_from(layer).unwrap_or(0);
        let stage_base = self.stage.as_ptr();
        for &(expert, slot, admit) in jobs {
            let g = &lgeom[expert];
            // SAFETY: `slot < self.stage_slots` and `g.bytes <= self.stage_stride`.
            let src = unsafe { std::slice::from_raw_parts(stage_base.add(slot * self.stage_stride), g.bytes) };
            let key = (l, u32::try_from(expert).unwrap_or(0));
            let _ = match admit {
                AdmitPolicy::Decode => sm.admit(key, src),
                AdmitPolicy::Scan => sm.admit_scan(key, src),
            };
        }
    }

    /// Reserve the next staging ring slot, wait for its prior GPU read if
    /// armed, and fill it with `(layer, expert)` from `SmartMemory` or disk.
    pub(super) fn fetch_into_staging(
        &mut self,
        layer: usize,
        expert: usize,
        g: &ExpertGeom,
        admit: AdmitPolicy,
    ) -> Result<usize> {
        let slot = self.stage_next;
        self.stage_next = (slot + 1) % self.stage_slots;
        if self.stage_armed[slot] {
            self.stage_ev[slot].synchronize()?;
            self.stage_armed[slot] = false;
        }
        let off = slot * self.stage_stride;
        // SAFETY: `stage` is a live pinned allocation covering
        // `stage_slots * stage_stride` bytes, `g.bytes <= stage_stride`, and
        // the prior GPU reader (if any) was synchronized above.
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

    /// Raw pointer to the start of staging ring slot `slot`.
    pub(super) fn stage_ptr(&self, slot: usize) -> *mut u8 {
        // SAFETY: callers pass indices returned by `fetch_into_staging`
        // (`< stage_slots`).
        unsafe { self.stage.as_ptr().add(slot * self.stage_stride) }
    }

    /// Mark staging ring slot `slot` as in flight on `stream`.
    pub(super) fn record_staging_event(&mut self, slot: usize, stream: sys::cudaStream_t) -> Result<()> {
        sys::event_record(self.stage_ev[slot].raw(), stream)?;
        self.stage_armed[slot] = true;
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

    /// Copy expert `(layer, expert)` into device address `dst_vram` on `stream`.
    pub(super) fn copy_expert_h2d(
        &mut self,
        layer: usize,
        expert: usize,
        g: &ExpertGeom,
        dst_vram: *mut u8,
        stream: sys::cudaStream_t,
        admit: AdmitPolicy,
    ) -> Result<()> {
        let slot = self.fetch_into_staging(layer, expert, g, admit)?;
        let src = self.stage_ptr(slot);
        sys::memcpy_async(dst_vram.cast(), src.cast(), g.bytes, sys::MEMCPY_H2D, stream)?;
        self.record_staging_event(slot, stream)
    }

    /// Return `(mode_label, resident_experts, ssd_reads)` for telemetry.
    pub(super) fn telemetry(&self) -> (&'static str, usize, u64) {
        let (mode, resident) = self
            .smart
            .as_ref()
            .map_or(("ssd", 0), |s| ("smart", s.resident()));
        (mode, resident, self.pager.ssd_reads)
    }

    /// Build the full `desc_rows` host image from the current `HostTierPager`
    /// VRAM residency (used after chunked prefill writeback).
    pub(super) fn desc_rows_bytes(&self, geom: &[Box<[ExpertGeom]>], cache_base: usize) -> Vec<u8> {
        let mut rows_h = vec![0u64; geom.len() * 128 * 9];
        for (l, lgeom) in geom.iter().enumerate() {
            for (x, g) in lgeom.iter().enumerate() {
                if let Some(local) = self.pager.map[l][x] {
                    let eb = cache_base + self.pager.slot_off(l, local);
                    let row = &mut rows_h[(l * 128 + x) * 9..(l * 128 + x) * 9 + 9];
                    for (k, slot) in row.iter_mut().enumerate() {
                        *slot = (eb + g.off[k]) as u64;
                    }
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
    let key = (
        u32::try_from(layer).unwrap_or(0),
        u32::try_from(expert).unwrap_or(0),
    );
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
    if let Some(sm) = smart.as_mut() {
        let _ = match admit {
            AdmitPolicy::Decode => sm.admit(key, dst),
            AdmitPolicy::Scan => sm.admit_scan(key, dst),
        };
    }
    md.advise_dontneed_tensors(entries.iter());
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
