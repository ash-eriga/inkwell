//! Host-paged (`SmartMemory` desktop mode) expert resolution with:
//! - Byte-packed 48 MiB circular staging ring (~28 concurrent experts).
//! - LFU admission gate (`resolve_visit_gated`) weighted by multiplicity.
//! - Residency split (`miss_mask`): resident experts launch without waiting for
//!   any copy, then `m >= 2` misses (`ev_gu_hi`), then `m == 1` misses (`ev_gu`).
//! - Host upkeep (`PagedHost::housekeep`) overlapped with the pre-MoE graph,
//!   including the `SmartMemory` admissions the previous visit deferred.

use inkwell_core::{Error, Result};
use inkwell_cuda::inkling::spec::SpecDescUpdate;
use inkwell_cuda::{sys, CudaStream, DeviceSlice};

use super::super::paged_host::{AdmitPolicy, OverflowSlot};
use super::super::residency::{ExpertPool, HostBacking};
use super::paged_stage::{desc_entry, stage_gu_group, upload_desc_updates_coalesced, DownJob, H2dJob, MAX_U};
use crate::inkling_host_pager::SlotPlacement;

/// Zero-heap-alloc preparation result for one paged ragged MoE visit.
pub(super) struct PagedPrep {
    pub(super) has_hi_h2d: bool,
    pub(super) has_m1_h2d: bool,
    pub(super) has_any_h2d: bool,
    pub(super) m1_pending: bool,
    pub(super) dn_pending: bool,
    pub(super) n_m1: usize,
    pub(super) m1_jobs: [H2dJob; MAX_U],
    pub(super) n_hi_dn: usize,
    pub(super) n_dn: usize,
    pub(super) dn_jobs: [DownJob; MAX_U],
    pub(super) n_ov: usize,
    pub(super) overflows: [OverflowSlot; MAX_U],
    /// Unique experts per multiplicity `1, 2, 3, >=4`, and the same counts for
    /// experts readable now (`hit`) or awaiting `pool.h2d` (`miss`).
    pub(super) m_cnt: [usize; 4],
    pub(super) hit_m_cnt: [usize; 4],
    pub(super) miss_m_cnt: [usize; 4],
    /// Experts awaiting `pool.h2d`: bit `e` of `.0`, or bit `e - 64` of `.1`.
    pub(super) miss_mask: (u64, u64),
}

/// Resolve routed experts via `resolve_visit_gated`, upload all `desc_updates`
/// upfront in one coalesced scatter, and stage Group A (`m >= 2` misses)
/// `gate+up` so the GPU starts `m >= 2` work while Group B (`m == 1`) stages.
#[expect(clippy::too_many_arguments, clippy::too_many_lines, reason = "linear zero-alloc 3-phase paged pipeline")]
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
    sys::memcpy_async(
        route_pin.as_ptr().cast(),
        ids_compact.as_const_ptr().cast(),
        n_ids * 4,
        sys::MEMCPY_D2H,
        stream.raw(),
    )?;
    route_ev.record(stream)?;
    // Upkeep needs no expert ids, so it runs while the GPU reaches the router.
    if let HostBacking::Paged(ph) = &mut pool.host {
        ph.housekeep()?;
    }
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

    let mut m1_jobs = [H2dJob::default(); MAX_U];
    let mut n_m1 = 0usize;
    let mut dn_jobs: [DownJob; MAX_U] = std::array::from_fn(|_| DownJob::default());
    let mut n_hi_dn = 0usize;
    let mut n_dn = 0usize;
    let mut overflows = [OverflowSlot::Ring(0); MAX_U];
    let mut n_ov = 0usize;
    let mut desc_updates = [SpecDescUpdate { dest_idx: 0, pad: 0, row: [0; 9] }; MAX_U];
    let mut n_desc = 0usize;
    let has_hi_h2d;
    let has_m1_h2d;
    let has_any_h2d;
    let mut m1_pending = false;
    let mut dn_pending = false;
    let mut miss_mask = (0u64, 0u64);
    let mut miss_m_cnt = [0usize; 4];

    let down_suh = &pool.down_suh;
    {
        let HostBacking::Paged(ph) = &mut pool.host else {
            return Err(Error::Invalid("prepare_ragged_paged called without paged host backing".into()));
        };
        let lgeom = &pool.geom[layer_ix];

        // Order: anchor -> shared (m>=2) -> draft_1 -> draft_2+, weighted by multiplicity.
        let mut admit_ids = [0usize; MAX_U];
        let mut admit_w = [0u8; MAX_U];
        let mut n_admit = 0usize;
        for pass in 0..4u8 {
            for &id in &raw_unique[..n_u] {
                let take = match pass {
                    0 => in_anchor[id],
                    1 => !in_anchor[id] && id_freq[id] >= 2,
                    2 => !in_anchor[id] && id_freq[id] < 2 && in_draft1[id],
                    _ => !in_anchor[id] && id_freq[id] < 2 && !in_draft1[id],
                };
                if take {
                    admit_ids[n_admit] = id;
                    admit_w[n_admit] = id_freq[id];
                    n_admit += 1;
                }
            }
        }
        let smart_ref = ph.smart.as_ref();
        let placements = ph.pager.resolve_visit_gated_tiered(
            layer_ix,
            &admit_ids[..n_admit],
            &admit_w[..n_admit],
            |e| lgeom[e].bytes,
            |l, e| {
                smart_ref.map_or(2, |sm| sm.tier_rank((u32::try_from(l).unwrap_or(0), u32::try_from(e).unwrap_or(0))))
            },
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
        let mut hi_jobs = [H2dJob::default(); MAX_U];
        let mut n_hi = 0usize;
        let mut host_ovs = [0usize; MAX_U];
        let mut n_host_ov = 0usize;
        let mut miss_seen = [false; 128];
        let mut miss_ids = [0usize; MAX_U];
        let mut n_miss = 0usize;
        let mut ephem_ids = [0usize; MAX_U];
        let mut n_ephem = 0usize;

        let mut push_h2d = |expert: usize, dst: *mut u8, admit: AdmitPolicy| {
            let job = H2dJob { expert, dst, admit };
            if id_freq[expert] >= 2 {
                hi_jobs[n_hi] = job;
                n_hi += 1;
            } else {
                m1_jobs[n_m1] = job;
                n_m1 += 1;
            }
            desc_updates[n_desc] = desc_entry(
                layer_ix,
                expert,
                dst as usize,
                &lgeom[expert].off,
                down_suh.as_ref().map(|s| s.ptr(layer_ix, expert)),
            );
            n_desc += 1;
        };

        let fill_admit = ph.fill_admit_policy();
        for p in &placements {
            match *p {
                SlotPlacement::Hit { .. } => {}
                SlotPlacement::Fill { expert, cache_off, evicted, .. } if expert < 128 && !miss_seen[expert] => {
                    miss_seen[expert] = true;
                    miss_ids[n_miss] = expert;
                    n_miss += 1;
                    ph.note_vram_fill(layer_ix, expert, evicted);
                    // SAFETY: `cache_off` lies inside `pool.cache` covering `g.bytes`.
                    push_h2d(expert, unsafe { cache_ptr.add(cache_off) }, fill_admit);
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
                push_h2d(expert, unsafe { stage_ptr_vram.add(slot_v * stage_stride_vram) }, AdmitPolicy::Decode);
            } else {
                host_ovs[n_host_ov] = expert;
                n_host_ov += 1;
            }
        }
        drop(push_h2d);
        if n_miss > 0 {
            ph.prefetch_experts(layer_ix, &miss_ids[..n_miss]);
        }

        let l_u32 = u32::try_from(layer_ix).unwrap_or(0);
        let is_direct = |expert: usize| {
            ph.smart.as_ref().is_some_and(|sm| sm.has_direct_hit((l_u32, u32::try_from(expert).unwrap_or(0))))
        };
        let mut total_aligned = 0usize;
        let mut n_staged_h2d = 0usize;
        for j in hi_jobs[..n_hi].iter().chain(m1_jobs[..n_m1].iter()) {
            // `push_h2d` only ever sees `expert < 128`, each at most once.
            if j.expert < 64 {
                miss_mask.0 |= 1 << j.expert;
            } else {
                miss_mask.1 |= 1 << (j.expert - 64);
            }
            miss_m_cnt[usize::from(id_freq[j.expert].clamp(1, 4)) - 1] += 1;
            if !is_direct(j.expert) {
                total_aligned = total_aligned.saturating_add(lgeom[j.expert].bytes.next_multiple_of(256).max(256));
                n_staged_h2d += 1;
            }
        }
        for &e in &host_ovs[..n_host_ov] {
            total_aligned = total_aligned.saturating_add(lgeom[e].bytes.next_multiple_of(256).max(256));
        }
        has_hi_h2d = n_hi > 0;
        has_m1_h2d = n_m1 > 0;
        has_any_h2d = n_hi > 0 || n_m1 > 0;
        let two_stage = (n_staged_h2d + n_host_ov.min(ph.stage_slots)) <= ph.stage_slots
            && total_aligned <= ph.stage.len();

        let h2d = pool.h2d.raw();
        if has_any_h2d {
            pool.h2d.wait_event(&pool.ev_cd)?;
            if two_stage {
                ph.ensure_contiguous_for_visit(total_aligned);
                if n_hi > 0 {
                    stage_gu_group(ph, layer_ix, lgeom, h2d, &hi_jobs[..n_hi], &mut dn_jobs, &mut n_dn)?;
                    n_hi_dn = n_dn;
                    pool.ev_gu_hi.record(&pool.h2d)?;
                }
                m1_pending = n_m1 > 0;
                dn_pending = true;
            } else {
                // Rare > 48 MiB visit fallback: full blob copy immediately.
                for j in hi_jobs[..n_hi].iter().chain(m1_jobs[..n_m1].iter()) {
                    let g = &lgeom[j.expert];
                    let key = (l_u32, u32::try_from(j.expert).unwrap_or(0));
                    let excl = j.admit == AdmitPolicy::Exclusive;
                    if ph.smart.as_ref().is_some_and(|sm| sm.has_direct_hit(key)) {
                        if let Some(lease) = ph.smart.as_mut().and_then(|sm| sm.lease_direct(key)) {
                            // SAFETY: `j.dst` covers `g.bytes` in device memory.
                            let tr = unsafe { lease.enqueue_finish_raw(j.dst, 0, g.bytes, h2d)? };
                            if let Some(sm) = ph.smart.as_mut() {
                                sm.retain_direct(tr);
                            }
                            if excl { ph.queue_direct_drop(layer_ix, j.expert); }
                            continue;
                        }
                    }
                    let was_hit = excl && ph.smart.as_ref().is_some_and(|sm| sm.has_hit(key));
                    let slot = ph.fetch_into_staging(layer_ix, j.expert, g, j.admit)?;
                    sys::memcpy_async(j.dst.cast(), ph.stage_ptr(slot).cast(), g.bytes, sys::MEMCPY_H2D, h2d)?;
                    ph.record_staging_event(slot, h2d)?;
                    if was_hit { ph.drop_exclusive_key(layer_ix, j.expert); }
                }
                pool.ev_gu_hi.record(&pool.h2d)?;
                pool.ev_gu.record(&pool.h2d)?;
                pool.ev_dn_hi.record(&pool.h2d)?;
                pool.ev_dn.record(&pool.h2d)?;
            }
        }
        for &expert in &host_ovs[..n_host_ov] {
            let g = &lgeom[expert];
            let (ptr, ov_slot) = ph.fetch_into_overflow_slot(n_ov, layer_ix, expert, g, AdmitPolicy::Decode)?;
            desc_updates[n_desc] = desc_entry(
                layer_ix,
                expert,
                ptr as usize,
                &g.off,
                down_suh.as_ref().map(|s| s.ptr(layer_ix, expert)),
            );
            n_desc += 1;
            overflows[n_ov] = ov_slot;
            n_ov += 1;
        }
    }

    upload_desc_updates_coalesced(pool, desc_stage, &desc_updates[..n_desc], stream)?;
    Ok(PagedPrep {
        has_hi_h2d,
        has_m1_h2d,
        has_any_h2d,
        m1_pending,
        dn_pending,
        n_m1,
        m1_jobs,
        n_hi_dn,
        n_dn,
        dn_jobs,
        n_ov,
        overflows,
        m_cnt,
        hit_m_cnt: std::array::from_fn(|i| m_cnt[i] - miss_m_cnt[i]),
        miss_m_cnt,
        miss_mask,
    })
}

/// Phase 2: stage `gate+up` for Group B (`m == 1` misses) while the GPU runs
/// the resident experts, then record `pool.ev_gu`.
pub(super) fn stage_ragged_paged_m1_gu(
    pool: &mut ExpertPool,
    prep: &mut PagedPrep,
    layer_ix: usize,
) -> Result<()> {
    if !prep.m1_pending {
        return Ok(());
    }
    let HostBacking::Paged(ph) = &mut pool.host else {
        return Ok(());
    };
    let lgeom = &pool.geom[layer_ix];
    stage_gu_group(
        ph,
        layer_ix,
        lgeom,
        pool.h2d.raw(),
        &prep.m1_jobs[..prep.n_m1],
        &mut prep.dn_jobs,
        &mut prep.n_dn,
    )?;
    pool.ev_gu.record(&pool.h2d)?;
    prep.m1_pending = false;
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
