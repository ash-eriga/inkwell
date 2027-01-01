//! Shared chunked-by-4 staging helpers for host-paged ragged MoE visits:
//! coalesced `desc_rows` scatter, `gate+up` group staging (`CopyPool` +
//! `ColdReadPool`), and `down` staging with deferred `SmartMemory::admit`.

use inkwell_core::{Error, Result};
use inkwell_cuda::inkling::spec::{self as sk, SpecDescUpdate};
use inkwell_cuda::{sys, CudaStream, DeviceSlice};

use super::super::paged_host::{AdmitPolicy, PagedHost};
use super::super::residency::{ExpertPool, HostBacking};
use super::super::weights::ExpertGeom;
use super::paged::PagedPrep;
use crate::expert_fill::copy_expert_from_entries;

pub(in crate::inkling) const MAX_U: usize = 32;

#[derive(Clone, Copy)]
pub(in crate::inkling) struct H2dJob {
    pub(in crate::inkling) expert: usize,
    pub(in crate::inkling) dst: *mut u8,
    pub(in crate::inkling) admit: AdmitPolicy,
}

impl Default for H2dJob {
    fn default() -> Self {
        Self { expert: 0, dst: std::ptr::null_mut(), admit: AdmitPolicy::Decode }
    }
}

pub(in crate::inkling) struct DownJob {
    pub(super) expert: usize,
    pub(super) dst: *mut u8,
    pub(super) stage_slot: usize,
    pub(super) in_stage: bool,
    pub(super) exclusive: bool,
    pub(super) direct_lease: Option<crate::smart_mem::DirectLease>,
}

impl Default for DownJob {
    fn default() -> Self {
        Self { expert: 0, dst: std::ptr::null_mut(), stage_slot: 0, in_stage: false, exclusive: false, direct_lease: None }
    }
}

pub(super) fn desc_entry(
    layer_ix: usize,
    expert: usize,
    eb: usize,
    off: &[usize; 9],
    down_suh_ptr: Option<u64>,
) -> SpecDescUpdate {
    let mut row = [0u64; 9];
    for (k, slot) in row.iter_mut().enumerate() {
        *slot = (eb + off[k]) as u64;
    }
    if let Some(p) = down_suh_ptr {
        row[7] = p;
    }
    SpecDescUpdate {
        dest_idx: u32::try_from((layer_ix * 128 + expert) * 9).unwrap_or(0),
        pad: 0,
        row,
    }
}

pub(super) fn upload_desc_updates_coalesced(
    pool: &mut ExpertPool,
    desc_stage: &DeviceSlice,
    desc_updates: &[SpecDescUpdate],
    stream: &CudaStream,
) -> Result<()> {
    if desc_updates.is_empty() {
        return Ok(());
    }
    let bytes = desc_updates.len() * std::mem::size_of::<SpecDescUpdate>();
    if pool.desc_off + bytes > pool.desc_pin.len() {
        stream.synchronize()?;
        pool.h2d.synchronize()?;
        pool.desc_off = 0;
    }
    // SAFETY: `pool.desc_off + bytes <= pool.desc_pin.len()`.
    let src = unsafe { pool.desc_pin.as_ptr().add(pool.desc_off) };
    // SAFETY: `SpecDescUpdate` is `#[repr(C)]`, 80 bytes, non-overlapping.
    unsafe {
        std::ptr::copy_nonoverlapping(desc_updates.as_ptr().cast::<u8>(), src, bytes);
    }
    sys::memcpy_async(desc_stage.as_ptr().cast(), src.cast(), bytes, sys::MEMCPY_H2D, stream.raw())?;
    sk::scatter_desc_rows(desc_stage, &pool.desc_rows, desc_updates.len(), stream)?;
    pool.desc_off += bytes;
    Ok(())
}

/// Stage `gate+up` for one group of `H2dJob`s:
/// - Tier 0: direct-pinned zero-copy `enqueue_part_raw` (0 ring slots, 0 CPU copy).
/// - Tier 1: anonymous slab via chunked-by-4 `CopyPool::copy_wave` -> H2D.
/// - Tier 2: cold SSD via `ColdReadPool` overlapped with Tier 0+1 DMAs -> H2D.
pub(in crate::inkling) fn stage_gu_group(
    ph: &mut PagedHost,
    layer_ix: usize,
    lgeom: &[ExpertGeom],
    h2d: sys::cudaStream_t,
    jobs: &[H2dJob],
    dn_jobs: &mut [DownJob; MAX_U],
    n_dn: &mut usize,
) -> Result<()> {
    if jobs.is_empty() {
        return Ok(());
    }
    let l = u32::try_from(layer_ix).unwrap_or(0);
    let mut slots = [0usize; MAX_U];
    let mut is_hit = [false; MAX_U];
    let mut direct_leases: [Option<crate::smart_mem::DirectLease>; MAX_U] =
        std::array::from_fn(|_| None);
    let mut cold_jobs = Vec::with_capacity(jobs.len());
    let mut hit_wave = [(0usize, 0usize, 0usize, 0usize); MAX_U];
    let mut n_hit = 0usize;
    let mut queued_direct = false;
    let res = (|| -> Result<()> {
        // Tier 0 first: launch zero-copy direct-pinned H2D before any CPU work.
        for (i, job) in jobs.iter().enumerate() {
            let g = &lgeom[job.expert];
            let key = (l, u32::try_from(job.expert).unwrap_or(0));
            if ph.smart.as_ref().is_some_and(|sm| sm.has_direct_hit(key)) {
                if let Some(lease) = ph.smart.as_mut().and_then(|sm| sm.lease_direct(key)) {
                    // SAFETY: `job.dst` covers `g.bytes >= g.down_off` in device memory.
                    unsafe { lease.enqueue_part_raw(job.dst, 0, g.down_off, h2d)?; }
                    queued_direct = true;
                    direct_leases[i] = Some(lease);
                    continue;
                }
            }
            let slot = ph.reserve_staging_slot(g.bytes)?;
            slots[i] = slot;
            if ph.smart.as_ref().is_some_and(|sm| sm.has_hit(key)) {
                is_hit[i] = true;
                hit_wave[n_hit] = (i, job.expert, slot, g.down_off);
                n_hit += 1;
            } else {
                cold_jobs.push((job.expert, slot, job.admit));
            }
        }
        // Tier 1 second: anonymous slab via chunked-by-4 CopyPool -> H2D.
        if n_hit > 0 {
            let mut promotes = [0usize; MAX_U];
            let mut n_prom = 0usize;
            if let Some(sm) = ph.smart.as_mut() {
                for &(ji, expert, _, _) in &hit_wave[..n_hit] {
                    if jobs[ji].admit != AdmitPolicy::Exclusive {
                        if let Some(s) = sm.touch_hit_deferred((l, u32::try_from(expert).unwrap_or(0))) {
                            promotes[n_prom] = s;
                            n_prom += 1;
                        }
                    }
                }
            }
            for &s in &promotes[..n_prom] {
                ph.note_promote(s);
            }
            for chunk in hit_wave[..n_hit].chunks(4) {
                if let Some(sm) = ph.smart.as_ref() {
                    let stage_base = ph.stage.as_ptr();
                    let mut ring_offs = [0usize; 4];
                    for (ci, &(_, _, slot, _)) in chunk.iter().enumerate() {
                        ring_offs[ci] = ph.ring_off(slot);
                    }
                    ph.copy_pool.copy_wave(chunk.iter().enumerate().map(|(ci, &(_, e, _, len))| {
                        let src = &sm.resident_bytes((l, u32::try_from(e).unwrap_or(0)), lgeom[e].bytes)[..len];
                        // SAFETY: disjoint byte-packed staging slices covering `len` bytes.
                        let dst = unsafe { std::slice::from_raw_parts_mut(stage_base.add(ring_offs[ci]), len) };
                        (src, dst)
                    }));
                }
                for &(ji, _expert, slot, len) in chunk {
                    let dst = jobs[ji].dst;
                    sys::memcpy_async(dst.cast(), ph.stage_ptr(slot).cast(), len, sys::MEMCPY_H2D, h2d)?;
                }
            }
        }
        // Tier 2 third: cold SSD reads overlapped with Tier 0 + Tier 1 DMAs.
        if !cold_jobs.is_empty() {
            ph.read_cold_into_staging(layer_ix, lgeom, &cold_jobs)?;
            for (i, job) in jobs.iter().enumerate() {
                if direct_leases[i].is_none() && !is_hit[i] {
                    let src = ph.stage_ptr(slots[i]);
                    sys::memcpy_async(job.dst.cast(), src.cast(), lgeom[job.expert].down_off, sys::MEMCPY_H2D, h2d)?;
                }
            }
        }
        Ok(())
    })();
    if let Err(e) = res {
        if queued_direct {
            let _ = sys::stream_sync(h2d);
        }
        return Err(e);
    }
    for (i, job) in jobs.iter().enumerate() {
        let lease = direct_leases[i].take();
        let in_stage = lease.is_none() && !is_hit[i];
        dn_jobs[*n_dn] = DownJob {
            expert: job.expert,
            dst: job.dst,
            stage_slot: slots[i],
            in_stage,
            exclusive: job.admit == AdmitPolicy::Exclusive,
            direct_lease: lease,
        };
        *n_dn += 1;
    }
    Ok(())
}

/// Stage `down` halves for high-multiplicity misses (`pool.ev_dn_hi`) followed
/// by singleton misses (`pool.ev_dn`), while the GPU runs resident work.
/// Admissions and promotions are left to the next `PagedHost::housekeep`, or
/// `finish_deferred` at the end of a round.
pub(super) fn stage_ragged_paged_down(
    pool: &mut ExpertPool,
    prep: &mut PagedPrep,
    layer_ix: usize,
) -> Result<()> {
    if !prep.dn_pending || !matches!(pool.host, HostBacking::Paged(_)) {
        return Ok(());
    }
    let hi_end = prep.n_hi_dn.min(prep.n_dn);
    let n_dn = prep.n_dn;
    let res = (|| -> Result<ColdAdmits> {
        let mut cold = ColdAdmits::default();
        if hi_end > 0 {
            queue_down_slice(pool, layer_ix, &mut prep.dn_jobs[..hi_end], &mut cold, true)?;
            pool.ev_dn_hi.record(&pool.h2d)?;
        }
        if hi_end < n_dn {
            queue_down_slice(pool, layer_ix, &mut prep.dn_jobs[hi_end..n_dn], &mut cold, false)?;
        }
        pool.ev_dn.record(&pool.h2d)?;
        Ok(cold)
    })();
    if res.is_err() {
        let _ = pool.h2d.synchronize();
    }
    let cold = res?;
    if let HostBacking::Paged(ph) = &mut pool.host {
        cold.defer(ph, layer_ix, &pool.geom[layer_ix]);
    }
    prep.dn_pending = false;
    Ok(())
}

/// Cold experts awaiting `SmartMemory::admit`, plus exclusive VRAM drops
/// whose CPU copies finished in `queue_down_slice`.
pub(in crate::inkling) struct ColdAdmits {
    jobs: [(usize, usize, AdmitPolicy); MAX_U],
    n: usize,
    excl_drops: [(usize, usize); MAX_U],
    n_excl_drops: usize,
    direct_drops: [(usize, usize); MAX_U],
    n_direct_drops: usize,
}

impl Default for ColdAdmits {
    fn default() -> Self {
        Self {
            jobs: [(0, 0, AdmitPolicy::Decode); MAX_U], n: 0,
            excl_drops: [(0, 0); MAX_U], n_excl_drops: 0,
            direct_drops: [(0, 0); MAX_U], n_direct_drops: 0,
        }
    }
}

impl ColdAdmits {
    /// Postpone [`finish_down_group`]'s work to `PagedHost::finish_deferred`,
    /// so it cannot delay submitting the next visit.
    pub(in crate::inkling) fn defer(&self, ph: &mut PagedHost, layer_ix: usize, lgeom: &[ExpertGeom]) {
        for &(layer, expert) in &self.excl_drops[..self.n_excl_drops] {
            ph.deferred.push_excl_drop(layer, expert);
        }
        for &(layer, expert) in &self.direct_drops[..self.n_direct_drops] {
            ph.queue_direct_drop(layer, expert);
        }
        for &(expert, slot, admit) in &self.jobs[..self.n] {
            ph.deferred.push_cold(layer_ix, expert, slot, lgeom[expert].bytes, admit);
        }
        ph.deferred.request_promote();
    }
}

/// Queue every job's `down` half on `pool.h2d` and record `pool.ev_dn`.
/// On error the copy stream is drained while the jobs still hold their leases.
pub(in crate::inkling) fn stage_down_group(
    pool: &mut ExpertPool,
    layer_ix: usize,
    jobs: &mut [DownJob],
) -> Result<ColdAdmits> {
    let queued = queue_down(pool, layer_ix, jobs);
    if queued.is_err() {
        let _ = pool.h2d.synchronize();
    }
    queued
}

/// Host-only work left after [`stage_down_group`]: drop exclusive RAM copies,
/// admit ephemeral cold experts, then run deferred promotions.
pub(in crate::inkling) fn finish_down_group(pool: &mut ExpertPool, layer_ix: usize, cold: &ColdAdmits) {
    let HostBacking::Paged(ph) = &mut pool.host else {
        return;
    };
    for &(layer, expert) in &cold.excl_drops[..cold.n_excl_drops] {
        ph.drop_exclusive_key(layer, expert);
    }
    for &(layer, expert) in &cold.direct_drops[..cold.n_direct_drops] {
        ph.queue_direct_drop(layer, expert);
    }
    if cold.n > 0 {
        ph.admit_staged_cold(layer_ix, &pool.geom[layer_ix], &cold.jobs[..cold.n]);
    }
    ph.flush_deferred_promote();
}

fn queue_down(pool: &mut ExpertPool, layer_ix: usize, jobs: &mut [DownJob]) -> Result<ColdAdmits> {
    let mut cold = ColdAdmits::default();
    queue_down_slice(pool, layer_ix, jobs, &mut cold, false)?;
    pool.ev_dn.record(&pool.h2d)?;
    Ok(cold)
}

fn queue_down_slice(
    pool: &mut ExpertPool,
    layer_ix: usize,
    jobs: &mut [DownJob],
    cold: &mut ColdAdmits,
    is_hi: bool,
) -> Result<()> {
    if jobs.is_empty() {
        return Ok(());
    }
    let HostBacking::Paged(ph) = &mut pool.host else {
        return Err(Error::Invalid("paged down staging called without paged host backing".into()));
    };
    let lgeom = &pool.geom[layer_ix];
    let l = u32::try_from(layer_ix).unwrap_or(0);
    let h2d = pool.h2d.raw();
    let mut hit_wave = [(0usize, 0usize, 0usize, 0usize); MAX_U];
    let mut n_hit = 0usize;
    let mut evicted_jobs = [0usize; MAX_U];
    let mut n_evicted = 0usize;
    // Tier 0 first: zero-copy direct-pinned down DMA before staging work.
    for (i, job) in jobs.iter_mut().enumerate() {
        let (expert, dst, slot) = (job.expert, job.dst, job.stage_slot);
        let g = &lgeom[expert];
        if let Some(lease) = job.direct_lease.take() {
            // SAFETY: `dst` covers `g.bytes >= g.down_off`.
            let tr = unsafe {
                lease.enqueue_finish_raw(dst.add(g.down_off), g.down_off, g.bytes - g.down_off, h2d)?
            };
            if let Some(sm) = ph.smart.as_mut() {
                sm.retain_direct(tr);
            }
            if job.exclusive {
                cold.direct_drops[cold.n_direct_drops] = (layer_ix, expert);
                cold.n_direct_drops += 1;
            }
            continue;
        }
        if job.in_stage {
            // SAFETY: `stage_ptr` covers `g.bytes >= g.down_off`, `dst` covers `g.bytes`.
            let src = unsafe { ph.stage_ptr(slot).add(g.down_off) };
            let dst_dn = unsafe { dst.add(g.down_off) };
            sys::memcpy_async(dst_dn.cast(), src.cast(), g.bytes - g.down_off, sys::MEMCPY_H2D, h2d)?;
            ph.record_staging_event(slot, h2d)?;
            if job.exclusive {
                if super::super::paged_wave::should_drop_cold_pages(false, ph.smart.is_some()) {
                    if let Some(entries) = ph.entries.get(layer_ix * 128 + expert).and_then(Option::as_ref) {
                        ph.md.advise_dontneed_tensors(entries.iter());
                    }
                }
            } else {
                cold.jobs[cold.n] = (expert, slot, AdmitPolicy::Decode);
                cold.n += 1;
            }
            continue;
        }
        let key = (l, u32::try_from(expert).unwrap_or(0));
        if ph.smart.as_ref().is_some_and(|sm| sm.has_hit(key)) {
            hit_wave[n_hit] = (i, slot, g.down_off, g.bytes - g.down_off);
            n_hit += 1;
            if job.exclusive {
                cold.excl_drops[cold.n_excl_drops] = (layer_ix, expert);
                cold.n_excl_drops += 1;
            }
        } else {
            evicted_jobs[n_evicted] = i;
            n_evicted += 1;
        }
    }
    for chunk in hit_wave[..n_hit].chunks(4) {
        if let Some(sm) = ph.smart.as_ref() {
            let stage_base = ph.stage.as_ptr();
            let mut ring_offs = [0usize; 4];
            for (ci, &(_, slot, _, _)) in chunk.iter().enumerate() {
                ring_offs[ci] = ph.ring_off(slot);
            }
            ph.copy_pool.copy_wave(chunk.iter().enumerate().map(|(ci, &(ji, _, off, len))| {
                let e = jobs[ji].expert;
                let src = &sm.resident_bytes((l, u32::try_from(e).unwrap_or(0)), lgeom[e].bytes)[off..off + len];
                // SAFETY: disjoint byte-packed staging slices covering `off + len <= g.bytes`.
                let dst = unsafe { std::slice::from_raw_parts_mut(stage_base.add(ring_offs[ci] + off), len) };
                (src, dst)
            }));
        }
        for &(ji, slot, off, len) in chunk {
            let dst = jobs[ji].dst;
            // SAFETY: `stage_ptr` and `dst` both cover `off + len <= g.bytes`.
            let src = unsafe { ph.stage_ptr(slot).add(off) };
            let dst_dn = unsafe { dst.add(off) };
            sys::memcpy_async(dst_dn.cast(), src.cast(), len, sys::MEMCPY_H2D, h2d)?;
            ph.record_staging_event(slot, h2d)?;
        }
    }
    if n_evicted > 0 {
        if is_hi { pool.ev_gu_hi.synchronize()?; } else { pool.ev_gu.synchronize()?; }
    }
    for &ji in &evicted_jobs[..n_evicted] {
        let DownJob { expert, dst, stage_slot: slot, exclusive, .. } = jobs[ji];
        let g = &lgeom[expert];
        let entries = ph
            .entries
            .get(layer_ix * 128 + expert)
            .and_then(Option::as_ref)
            .ok_or_else(|| Error::Format(format!("expert {layer_ix}.{expert} entries missing")))?;
        // SAFETY: staging slot covers `g.bytes`.
        let full = unsafe { std::slice::from_raw_parts_mut(ph.stage_ptr(slot), g.bytes) };
        copy_expert_from_entries(&ph.md, entries, &g.off, full)?;
        ph.pager.ssd_reads = ph.pager.ssd_reads.saturating_add(1);
        if exclusive {
            if super::super::paged_wave::should_drop_cold_pages(false, ph.smart.is_some()) {
                // Bytes are already copied into the pinned staging ring, so the
                // shard page-cache pages can be dropped before the mutable borrow below.
                ph.md.advise_dontneed_tensors(entries.iter());
            }
        }
        // SAFETY: `stage_ptr` covers `g.bytes >= g.down_off`, `dst` covers `g.bytes`.
        let src = unsafe { ph.stage_ptr(slot).add(g.down_off) };
        let dst_dn = unsafe { dst.add(g.down_off) };
        sys::memcpy_async(dst_dn.cast(), src.cast(), g.bytes - g.down_off, sys::MEMCPY_H2D, h2d)?;
        ph.record_staging_event(slot, h2d)?;
        if !exclusive {
            cold.jobs[cold.n] = (expert, slot, AdmitPolicy::Decode);
            cold.n += 1;
        }
    }
    Ok(())
}
