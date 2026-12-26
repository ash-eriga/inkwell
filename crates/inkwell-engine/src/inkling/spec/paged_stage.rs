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

pub(super) const MAX_U: usize = 32;

#[derive(Clone, Copy)]
pub(super) struct H2dJob {
    pub(super) expert: usize,
    pub(super) dst: *mut u8,
    pub(super) admit: AdmitPolicy,
}

impl Default for H2dJob {
    fn default() -> Self {
        Self { expert: 0, dst: std::ptr::null_mut(), admit: AdmitPolicy::Decode }
    }
}

#[derive(Clone, Copy)]
pub(super) struct DownJob {
    pub(super) expert: usize,
    pub(super) dst: *mut u8,
    pub(super) stage_slot: usize,
    pub(super) in_stage: bool,
}

impl Default for DownJob {
    fn default() -> Self {
        Self { expert: 0, dst: std::ptr::null_mut(), stage_slot: 0, in_stage: false }
    }
}

pub(super) fn desc_entry(layer_ix: usize, expert: usize, eb: usize, off: &[usize; 9]) -> SpecDescUpdate {
    let mut row = [0u64; 9];
    for (k, slot) in row.iter_mut().enumerate() {
        *slot = (eb + off[k]) as u64;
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

/// Stage `gate+up` for one group of `H2dJob`s using byte-packed staging slots,
/// chunked-by-4 `CopyPool::copy_wave` streaming immediately to `h2d`, and
/// `ColdReadPool` overlapped with hit DMAs. Appends entries to `dn_jobs`.
pub(super) fn stage_gu_group(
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
    let mut cold_jobs = Vec::with_capacity(jobs.len());
    let mut hit_wave = [(0usize, 0usize, 0usize, 0usize); MAX_U];
    let mut n_hit = 0usize;
    for (i, job) in jobs.iter().enumerate() {
        let g = &lgeom[job.expert];
        let slot = ph.reserve_staging_slot(g.bytes)?;
        slots[i] = slot;
        let key = (l, u32::try_from(job.expert).unwrap_or(0));
        if ph.smart.as_ref().is_some_and(|sm| sm.has_hit(key)) {
            is_hit[i] = true;
            hit_wave[n_hit] = (i, job.expert, slot, g.down_off);
            n_hit += 1;
        } else {
            cold_jobs.push((job.expert, slot, job.admit));
        }
    }
    if n_hit > 0 {
        if let Some(sm) = ph.smart.as_mut() {
            for &(_, expert, _, _) in &hit_wave[..n_hit] {
                let _ = sm.touch_hit_deferred((l, u32::try_from(expert).unwrap_or(0)));
            }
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
    if !cold_jobs.is_empty() {
        ph.read_cold_into_staging(layer_ix, lgeom, &cold_jobs)?;
        for (i, job) in jobs.iter().enumerate() {
            if !is_hit[i] {
                let src = ph.stage_ptr(slots[i]);
                sys::memcpy_async(job.dst.cast(), src.cast(), lgeom[job.expert].down_off, sys::MEMCPY_H2D, h2d)?;
            }
        }
    }
    for (i, job) in jobs.iter().enumerate() {
        dn_jobs[*n_dn] = DownJob {
            expert: job.expert,
            dst: job.dst,
            stage_slot: slots[i],
            in_stage: !is_hit[i],
        };
        *n_dn += 1;
    }
    Ok(())
}

/// Stage `down` halves for all jobs (`m >= 2` and `m == 1`) while the GPU runs
/// `sc_moe_t72_m1`, record `pool.ev_dn`, then run deferred `SmartMemory::admit`.
pub(super) fn stage_ragged_paged_down(
    pool: &mut ExpertPool,
    prep: &PagedPrep,
    layer_ix: usize,
) -> Result<()> {
    if !prep.dn_pending {
        return Ok(());
    }
    let HostBacking::Paged(ph) = &mut pool.host else {
        return Ok(());
    };
    let lgeom = &pool.geom[layer_ix];
    let l = u32::try_from(layer_ix).unwrap_or(0);
    let h2d = pool.h2d.raw();
    let mut hit_wave = [(0usize, 0usize, 0usize, 0usize); MAX_U];
    let mut n_hit = 0usize;
    let mut evicted_jobs = [0usize; MAX_U];
    let mut n_evicted = 0usize;
    let mut cold_admit = [(0usize, 0usize, AdmitPolicy::Decode); MAX_U];
    let mut n_cold = 0usize;
    for i in 0..prep.n_dn {
        let job = prep.dn_jobs[i];
        let g = &lgeom[job.expert];
        if job.in_stage {
            // SAFETY: `stage_ptr` covers `g.bytes >= g.down_off`, `job.dst` covers `g.bytes`.
            let src = unsafe { ph.stage_ptr(job.stage_slot).add(g.down_off) };
            let dst_dn = unsafe { job.dst.add(g.down_off) };
            sys::memcpy_async(dst_dn.cast(), src.cast(), g.bytes - g.down_off, sys::MEMCPY_H2D, h2d)?;
            ph.record_staging_event(job.stage_slot, h2d)?;
            cold_admit[n_cold] = (job.expert, job.stage_slot, AdmitPolicy::Decode);
            n_cold += 1;
            continue;
        }
        let key = (l, u32::try_from(job.expert).unwrap_or(0));
        if ph.smart.as_ref().is_some_and(|sm| sm.has_hit(key)) {
            hit_wave[n_hit] = (i, job.stage_slot, g.down_off, g.bytes - g.down_off);
            n_hit += 1;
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
                let e = prep.dn_jobs[ji].expert;
                let src = &sm.resident_bytes((l, u32::try_from(e).unwrap_or(0)), lgeom[e].bytes)[off..off + len];
                // SAFETY: disjoint byte-packed staging slices covering `off + len <= g.bytes`.
                let dst = unsafe { std::slice::from_raw_parts_mut(stage_base.add(ring_offs[ci] + off), len) };
                (src, dst)
            }));
        }
        for &(ji, slot, off, len) in chunk {
            let job = prep.dn_jobs[ji];
            // SAFETY: `stage_ptr` and `job.dst` both cover `off + len <= g.bytes`.
            let src = unsafe { ph.stage_ptr(slot).add(off) };
            let dst_dn = unsafe { job.dst.add(off) };
            sys::memcpy_async(dst_dn.cast(), src.cast(), len, sys::MEMCPY_H2D, h2d)?;
            ph.record_staging_event(slot, h2d)?;
        }
    }
    if n_evicted > 0 {
        pool.ev_gu.synchronize()?;
    }
    for &ji in &evicted_jobs[..n_evicted] {
        let job = prep.dn_jobs[ji];
        let g = &lgeom[job.expert];
        let entries = ph
            .entries
            .get(layer_ix * 128 + job.expert)
            .and_then(Option::as_ref)
            .ok_or_else(|| Error::Format(format!("expert {layer_ix}.{} entries missing", job.expert)))?;
        // SAFETY: staging slot covers `g.bytes`.
        let full = unsafe { std::slice::from_raw_parts_mut(ph.stage_ptr(job.stage_slot), g.bytes) };
        copy_expert_from_entries(&ph.md, entries, &g.off, full)?;
        ph.pager.ssd_reads = ph.pager.ssd_reads.saturating_add(1);
        // SAFETY: `stage_ptr` covers `g.bytes >= g.down_off`, `job.dst` covers `g.bytes`.
        let src = unsafe { ph.stage_ptr(job.stage_slot).add(g.down_off) };
        let dst_dn = unsafe { job.dst.add(g.down_off) };
        sys::memcpy_async(dst_dn.cast(), src.cast(), g.bytes - g.down_off, sys::MEMCPY_H2D, h2d)?;
        ph.record_staging_event(job.stage_slot, h2d)?;
        cold_admit[n_cold] = (job.expert, job.stage_slot, AdmitPolicy::Decode);
        n_cold += 1;
    }
    pool.ev_dn.record(&pool.h2d)?;
    if n_cold > 0 {
        ph.admit_staged_cold(layer_ix, lgeom, &cold_admit[..n_cold]);
    }
    Ok(())
}
