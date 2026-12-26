//! Host-paged (`SmartMemory` desktop mode) expert resolution and true split
//! `gu`/`dn` CPU-GPU staging:
//! - All unique experts (ordered `anchor -> shared -> draft_1 -> draft_2+`) go
//!   through `resolve_visit_gated` weighted by multiplicity `id_freq[id]`.
//!   Colder misses overflow into ping-ponged `ChunkScratch::stage` VRAM slots.
//! - Cold `SmartMemory::admit` is deferred until after `stage_ragged_paged_down`
//!   copies `hit_wave` and records `ev_dn`, preventing self-evictions.

use inkwell_core::{Error, Result};
use inkwell_cuda::inkling::spec::{self as sk, SpecDescUpdate};
use inkwell_cuda::{sys, CudaStream, DeviceSlice};

use super::super::paged_host::{AdmitPolicy, OverflowSlot};
use super::super::residency::{ExpertPool, HostBacking};
use crate::expert_fill::copy_expert_from_entries;
use crate::inkling_host_pager::SlotPlacement;

const MAX_U: usize = 32;

#[derive(Clone, Copy)]
pub(super) struct DownJob {
    expert: usize,
    dst: *mut u8,
    stage_slot: usize,
    in_stage: bool,
}

impl Default for DownJob {
    fn default() -> Self {
        Self { expert: 0, dst: std::ptr::null_mut(), stage_slot: 0, in_stage: false }
    }
}

/// Zero-heap-alloc preparation result for one paged ragged MoE visit.
pub(super) struct PagedPrep {
    pub(super) has_fills: bool,
    pub(super) dn_pending: bool,
    pub(super) n_dn: usize,
    pub(super) dn_jobs: [DownJob; MAX_U],
    pub(super) n_ov: usize,
    pub(super) overflows: [OverflowSlot; MAX_U],
    pub(super) m_cnt: [usize; 4],
}

fn upload_desc_updates_coalesced(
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

fn desc_entry(layer_ix: usize, expert: usize, eb: usize, off: &[usize; 9]) -> SpecDescUpdate {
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

/// Stage `gate+up` (and cold full blobs) before `moe_ragged_build_bucketed`,
/// keeping `down` staging deferred to [`stage_ragged_paged_down`] when all
/// H2D jobs fit in the 24-slot pinned staging ring.
#[expect(clippy::too_many_arguments, clippy::too_many_lines, reason = "linear zero-alloc 2-stage paged pipeline")]
pub(super) fn prepare_ragged_paged(
    pool: &mut ExpertPool,
    ids_compact: &DeviceSlice,
    desc_stage: &DeviceSlice,
    vram_stage: Option<(DeviceSlice, usize)>,
    route_pin: &DeviceSlice,
    route_ev: &inkwell_cuda::CudaEvent,
    layer_ix: usize,
    kv_slot: usize,
    bsz: usize,
    stream: &CudaStream,
) -> Result<PagedPrep> {
    let n_ids = bsz * 8;
    let n_bytes = n_ids * 4;
    sys::memcpy_async(
        route_pin.as_ptr().cast(),
        ids_compact.as_const_ptr().cast(),
        n_bytes,
        sys::MEMCPY_D2H,
        stream.raw(),
    )?;
    route_ev.record(stream)?;
    route_ev.synchronize()?;

    let mut id_freq = [0u8; 128];
    let mut in_anchor = [false; 128];
    let mut in_draft1 = [false; 128];
    let mut seen_u = [false; 128];
    let mut raw_unique = [0usize; MAX_U];
    let mut n_u = 0usize;
    // SAFETY: `route_ev` completed above and `route_pin` covers `n_ids` i32s.
    let ids = unsafe { std::slice::from_raw_parts(route_pin.as_const_ptr().cast::<i32>(), n_ids) };
    for (idx, &raw_id) in ids.iter().enumerate() {
        let id = usize::try_from(raw_id).unwrap_or(0);
        if id < 128 {
            if !seen_u[id] && n_u < MAX_U {
                seen_u[id] = true;
                raw_unique[n_u] = id;
                n_u += 1;
            }
            id_freq[id] = id_freq[id].saturating_add(1);
            if idx < 8 {
                in_anchor[id] = true;
            } else if idx < 16 {
                in_draft1[id] = true;
            }
        }
    }
    let mut m_cnt = [0usize; 4];
    for &id in &raw_unique[..n_u] {
        m_cnt[usize::from(id_freq[id].clamp(1, 4)) - 1] += 1;
    }

    let mut dn_jobs = [DownJob::default(); MAX_U];
    let mut n_dn = 0usize;
    let mut overflows = [OverflowSlot::Ring(0); MAX_U];
    let mut n_ov = 0usize;
    let mut desc_updates = [SpecDescUpdate { dest_idx: 0, pad: 0, row: [0; 9] }; MAX_U];
    let mut n_desc = 0usize;
    let has_h2d;
    let mut dn_pending = false;

    {
        let HostBacking::Paged(ph) = &mut pool.host else {
            return Err(Error::Invalid("prepare_ragged_paged called without paged host backing".into()));
        };
        let lgeom = &pool.geom[layer_ix];
        if let Some(smart) = ph.smart.as_mut() {
            smart.sample(crate::smart_mem::Sample::Throttled);
        }

        // Pass all unique IDs (anchor -> shared -> draft_1 -> draft_2+) with
        // multiplicity weights to the LFU-gated pager so hot residents are
        // protected from cold tail misses (which overflow to ChunkScratch::stage).
        let mut admit_ids = [0usize; MAX_U];
        let mut admit_w = [0u8; MAX_U];
        let mut n_admit = 0usize;
        for &id in &raw_unique[..n_u] {
            if in_anchor[id] {
                admit_ids[n_admit] = id;
                admit_w[n_admit] = id_freq[id];
                n_admit += 1;
            }
        }
        for &id in &raw_unique[..n_u] {
            if !in_anchor[id] && id_freq[id] >= 2 {
                admit_ids[n_admit] = id;
                admit_w[n_admit] = id_freq[id];
                n_admit += 1;
            }
        }
        for &id in &raw_unique[..n_u] {
            if !in_anchor[id] && id_freq[id] < 2 && in_draft1[id] {
                admit_ids[n_admit] = id;
                admit_w[n_admit] = id_freq[id];
                n_admit += 1;
            }
        }
        for &id in &raw_unique[..n_u] {
            if !in_anchor[id] && id_freq[id] < 2 && !in_draft1[id] {
                admit_ids[n_admit] = id;
                admit_w[n_admit] = id_freq[id];
                n_admit += 1;
            }
        }

        let placements = ph.pager.resolve_visit_gated(
            layer_ix,
            &admit_ids[..n_admit],
            &admit_w[..n_admit],
            |e| lgeom[e].bytes,
        );

        let cache_ptr = pool.cache.as_ptr();
        let (stage_ptr_vram, stage_slots_vram, stage_stride_vram) = vram_stage.map_or(
            (std::ptr::null_mut(), 0usize, 0usize),
            |(s, n)| (s.as_ptr(), n, s.len() / n.max(1)),
        );
        let (half_base, half_cap) = if stage_slots_vram >= 32 {
            let half = stage_slots_vram / 2;
            (if (kv_slot & 1) == 0 { 0 } else { half }, half)
        } else {
            (0, stage_slots_vram)
        };
        let mut ephem_ix = 0usize;
        let mut h2d_jobs = [(0usize, std::ptr::null_mut::<u8>(), AdmitPolicy::Decode); MAX_U];
        let mut n_h2d = 0usize;
        let mut host_ovs = [0usize; MAX_U];
        let mut n_host_ov = 0usize;
        let mut miss_seen = [false; 128];
        let mut miss_ids = [0usize; MAX_U];
        let mut n_miss = 0usize;
        let mut ephem_ids = [0usize; MAX_U];
        let mut n_ephem = 0usize;

        for p in &placements {
            match *p {
                SlotPlacement::Hit { .. } => {}
                SlotPlacement::Fill { expert, cache_off, .. } if expert < 128 && !miss_seen[expert] => {
                    miss_seen[expert] = true;
                    miss_ids[n_miss] = expert;
                    n_miss += 1;
                    // SAFETY: `cache_off` lies inside `pool.cache` covering `g.bytes`.
                    let dst = unsafe { cache_ptr.add(cache_off) };
                    h2d_jobs[n_h2d] = (expert, dst, AdmitPolicy::Decode);
                    n_h2d += 1;
                }
                SlotPlacement::Overflow { expert } if expert < 128 && !miss_seen[expert] => {
                    miss_seen[expert] = true;
                    miss_ids[n_miss] = expert;
                    n_miss += 1;
                    ephem_ids[n_ephem] = expert;
                    n_ephem += 1;
                }
                _ => {}
            }
        }
        for &expert in &ephem_ids[..n_ephem] {
            if ephem_ix < stage_slots_vram && lgeom[expert].bytes <= stage_stride_vram {
                let slot_v = if ephem_ix < half_cap {
                    half_base + ephem_ix
                } else {
                    (half_base + ephem_ix) % stage_slots_vram
                };
                ephem_ix += 1;
                // SAFETY: `slot_v < stage_slots_vram` and `g.bytes <= stage_stride_vram`.
                let dst = unsafe { stage_ptr_vram.add(slot_v * stage_stride_vram) };
                h2d_jobs[n_h2d] = (expert, dst, AdmitPolicy::Decode);
                n_h2d += 1;
            } else {
                host_ovs[n_host_ov] = expert;
                n_host_ov += 1;
            }
        }
        if n_miss > 0 {
            ph.prefetch_experts(layer_ix, &miss_ids[..n_miss]);
        }

        has_h2d = n_h2d > 0;
        let h2d = pool.h2d.raw();
        if has_h2d {
            pool.h2d.wait_event(&pool.ev_cd)?;
            if n_h2d <= ph.stage_slots {
                let mut slots = [0usize; MAX_U];
                let mut is_hit = [false; MAX_U];
                let l = u32::try_from(layer_ix).unwrap_or(0);
                let mut cold_jobs = Vec::with_capacity(n_h2d);
                let mut hit_wave = [(0usize, 0usize, 0usize, 0usize); MAX_U];
                let mut n_hit = 0usize;
                for i in 0..n_h2d {
                    let (expert, _dst, admit) = h2d_jobs[i];
                    let slot = ph.reserve_staging_slot()?;
                    slots[i] = slot;
                    let key = (l, u32::try_from(expert).unwrap_or(0));
                    if ph.smart.as_ref().is_some_and(|sm| sm.has_hit(key)) {
                        is_hit[i] = true;
                        hit_wave[n_hit] = (i, expert, slot, lgeom[expert].down_off);
                        n_hit += 1;
                    } else {
                        cold_jobs.push((expert, slot, admit));
                    }
                }
                // Copy gate+up in 4-expert waves and stream each chunk H2D immediately.
                if n_hit > 0 {
                    if let Some(sm) = ph.smart.as_mut() {
                        for &(_, expert, _, _) in &hit_wave[..n_hit] {
                            let _ = sm.touch_hit_deferred((l, u32::try_from(expert).unwrap_or(0)));
                        }
                    }
                    for chunk in hit_wave[..n_hit].chunks(4) {
                        if let Some(sm) = ph.smart.as_ref() {
                            let stage_base = ph.stage.as_ptr();
                            let stage_stride = ph.stage_stride;
                            ph.copy_pool.copy_wave(chunk.iter().map(|&(_, e, slot, len)| {
                                let src = &sm.resident_bytes((l, u32::try_from(e).unwrap_or(0)), lgeom[e].bytes)[..len];
                                // SAFETY: disjoint pre-reserved staging slots covering `len` bytes.
                                let dst = unsafe { std::slice::from_raw_parts_mut(stage_base.add(slot * stage_stride), len) };
                                (src, dst)
                            }));
                        }
                        for &(ji, _expert, slot, len) in chunk {
                            let dst = h2d_jobs[ji].1;
                            sys::memcpy_async(dst.cast(), ph.stage_ptr(slot).cast(), len, sys::MEMCPY_H2D, h2d)?;
                        }
                    }
                }
                // Read cold SSD misses in parallel (overlapped with hit H2D DMAs above).
                if !cold_jobs.is_empty() {
                    ph.read_cold_into_staging(layer_ix, lgeom, &cold_jobs)?;
                    for i in 0..n_h2d {
                        if !is_hit[i] {
                            let (expert, dst, _) = h2d_jobs[i];
                            let src = ph.stage_ptr(slots[i]);
                            sys::memcpy_async(dst.cast(), src.cast(), lgeom[expert].down_off, sys::MEMCPY_H2D, h2d)?;
                        }
                    }
                }
                for i in 0..n_h2d {
                    let (expert, dst, _) = h2d_jobs[i];
                    let g = &lgeom[expert];
                    desc_updates[n_desc] = desc_entry(layer_ix, expert, dst as usize, &g.off);
                    n_desc += 1;
                    dn_jobs[n_dn] = DownJob { expert, dst, stage_slot: slots[i], in_stage: !is_hit[i] };
                    n_dn += 1;
                }
                pool.ev_gu.record(&pool.h2d)?;
                dn_pending = true;
            } else {
                // Rare cold visit (> stage_slots misses): full copy immediately.
                for &(expert, dst, admit) in &h2d_jobs[..n_h2d] {
                    let g = &lgeom[expert];
                    let slot = ph.fetch_into_staging(layer_ix, expert, g, admit)?;
                    let src = ph.stage_ptr(slot);
                    sys::memcpy_async(dst.cast(), src.cast(), g.bytes, sys::MEMCPY_H2D, h2d)?;
                    ph.record_staging_event(slot, h2d)?;
                    desc_updates[n_desc] = desc_entry(layer_ix, expert, dst as usize, &g.off);
                    n_desc += 1;
                }
                pool.ev_gu.record(&pool.h2d)?;
                pool.ev_dn.record(&pool.h2d)?;
            }
        }

        for &expert in &host_ovs[..n_host_ov] {
            let g = &lgeom[expert];
            let (ptr, ov_slot) = ph.fetch_into_overflow_slot(n_ov, layer_ix, expert, g, AdmitPolicy::Decode)?;
            desc_updates[n_desc] = desc_entry(layer_ix, expert, ptr as usize, &g.off);
            n_desc += 1;
            overflows[n_ov] = ov_slot;
            n_ov += 1;
        }
    }

    upload_desc_updates_coalesced(pool, desc_stage, &desc_updates[..n_desc], stream)?;
    Ok(PagedPrep { has_fills: has_h2d, dn_pending, n_dn, dn_jobs, n_ov, overflows, m_cnt })
}

/// Stage the `down` halves while the GPU computes `had_in` + `sc_moe_t72_m*`
/// (gate+up), then record per-slot staging events and `pool.ev_dn`.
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
            // Queue cold `down` H2D immediately while CPU copies hit `down` halves.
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
            let stage_stride = ph.stage_stride;
            ph.copy_pool.copy_wave(chunk.iter().map(|&(ji, slot, off, len)| {
                let e = prep.dn_jobs[ji].expert;
                let src = &sm.resident_bytes((l, u32::try_from(e).unwrap_or(0)), lgeom[e].bytes)[off..off + len];
                // SAFETY: disjoint pre-reserved staging slots covering `off + len <= g.bytes`.
                let dst = unsafe { std::slice::from_raw_parts_mut(stage_base.add(slot * stage_stride + off), len) };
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
        // Ensure prior gate+up H2D DMA finished reading these staging slots
        // before re-reading the full `0..g.bytes` blob from SSD.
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
        // SAFETY: staging slot is live and covers `g.bytes`.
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

/// Record completion events after the ragged MoE kernels finish reading
/// VRAM slots, `ChunkScratch::stage`, and any fallback host `Overflow` slots.
pub(super) fn finish_ragged_paged(
    pool: &mut ExpertPool,
    overflows: &[OverflowSlot],
    stream: &CudaStream,
) -> Result<()> {
    pool.ev_cd.record(stream)?;
    if let HostBacking::Paged(ph) = &mut pool.host {
        for &ov_slot in overflows {
            ph.record_overflow_event(ov_slot, stream.raw())?;
        }
    }
    Ok(())
}
