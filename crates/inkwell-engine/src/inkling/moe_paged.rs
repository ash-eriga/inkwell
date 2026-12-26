//! Host-paged (`SmartMemory` / SSD) fused MoE decode path for Inkling.
//!
//! When `ChunkScratch::stage` is available, `B=1` shares the LFU admission
//! gate (`resolve_visit_gated`), VRAM overflow promotion, byte-packed staging
//! ring, chunked-by-4 `CopyPool::copy_wave`, persistent `ColdReadPool`, and
//! deferred `SmartMemory::admit` so `B=1` fallback never evicts hot residents.

use inkwell_core::{Error, Result};
use inkwell_cuda::{sys, CudaEvent, CudaStream, DeviceSlice};

use super::ffi::inkwell_moe_gather2;
use super::paged_host::AdmitPolicy;
use super::profile::G_FUSED_VISITS;
use super::residency::{ExpertPool, HostBacking};
use super::scratch::Scratch;
use super::InklingEngine;
use crate::expert_fill::copy_expert_from_entries;
use crate::inkling_host_pager::SlotPlacement;

/// Append `desc_updates` into `desc_pin` and queue their H2D writes into
/// `desc_rows` on `stream`.
pub(super) fn upload_desc_updates(
    pool: &mut ExpertPool,
    desc_updates: &[(usize, [u64; 9])],
    stream: &CudaStream,
) -> Result<()> {
    if desc_updates.is_empty() {
        return Ok(());
    }
    let bytes = desc_updates.len() * 9 * 8;
    if pool.desc_off + bytes > pool.desc_pin.len() {
        stream.synchronize()?;
        pool.h2d.synchronize()?;
        pool.desc_off = 0;
    }
    let base = pool.desc_pin.as_ptr();
    let mut off = pool.desc_off;
    for (dest_idx, row) in desc_updates {
        // SAFETY: `off` stays inside `desc_pin` (checked above).
        let src = unsafe { base.add(off) };
        // SAFETY: `src` has room for `9 * 8` bytes and does not overlap `row`.
        unsafe {
            src.copy_from_nonoverlapping(row.as_ptr().cast::<u8>(), 9 * 8);
        }
        // SAFETY: `dest_idx * 8` stays inside `desc_rows`.
        let dst = unsafe { pool.desc_rows.as_ptr().add(dest_idx * 8) };
        sys::memcpy_async(dst.cast(), src.cast(), 9 * 8, sys::MEMCPY_H2D, stream.raw())?;
        off += 9 * 8;
    }
    pool.desc_off = off;
    Ok(())
}

impl InklingEngine {
    /// Host-paged (`SmartMemory` / SSD) fused expert pipeline for `B = 1`.
    #[expect(clippy::too_many_arguments, reason = "one linear expert pipeline; the args are the pipeline's stages")]
    #[expect(clippy::too_many_lines, reason = "one linear paged MoE pipeline; splitting it would hide the event ordering")]
    pub(super) fn moe_forward_paged(
        pool: &mut ExpertPool,
        sc: &Scratch,
        layer_ix: usize,
        kv_slot: usize,
        vram_stage: Option<(DeviceSlice, usize)>,
        situ_beta: f32,
        situ_linear_beta: f32,
        ids: &[i32],
        w8: &DeviceSlice,
        stream: &CudaStream,
        ev_gu_t: &CudaEvent,
        ev_dn_t: &CudaEvent,
    ) -> Result<()> {
        let mut ids_us = [0usize; 8];
        let n_ids = ids.len().min(8);
        for i in 0..n_ids {
            ids_us[i] = usize::try_from(ids[i]).unwrap_or(0);
        }
        let g0 = pool.geom[layer_ix][ids_us[0]];
        let (has_fills, host_ov_slots, n_host_ov, desc_updates, n_desc) = {
            let HostBacking::Paged(ph) = &mut pool.host else {
                return Err(Error::Invalid("moe_forward_paged called without paged host backing".into()));
            };
            G_FUSED_VISITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let lgeom = &pool.geom[layer_ix];
            if let Some(smart) = ph.smart.as_mut() {
                smart.reap_direct()?;
                smart.sample(crate::smart_mem::Sample::Throttled);
            }
            let use_gated = vram_stage.is_some();
            let placements = if use_gated {
                ph.pager.resolve_visit_gated(layer_ix, &ids_us[..n_ids], &[1u8; 8], |e| lgeom[e].bytes)
            } else {
                ph.pager.resolve_visit(layer_ix, &ids_us[..n_ids], |e| lgeom[e].bytes)
            };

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
            let mut seen = [false; 128];
            let mut miss_ids = [0usize; 8];
            let mut n_miss = 0usize;
            let mut h2d_jobs = [(0usize, std::ptr::null_mut::<u8>()); 8];
            let mut n_h2d = 0usize;
            let mut host_ov_exps = [0usize; 8];
            let mut n_hov_exp = 0usize;
            let mut ephem_ix = 0usize;
            let mut desc_updates = [(0usize, [0u64; 9]); 8];
            let mut n_desc = 0usize;
            let cache_ptr = pool.cache.as_ptr();
            let mut push_desc = |expert: usize, eb: usize| {
                let mut row = [0u64; 9];
                for (k, slot) in row.iter_mut().enumerate() {
                    *slot = (eb + lgeom[expert].off[k]) as u64;
                }
                desc_updates[n_desc] = ((layer_ix * 128 + expert) * 9, row);
                n_desc += 1;
            };
            for placement in placements {
                match placement {
                    SlotPlacement::Hit { .. } => {}
                    SlotPlacement::Fill { expert, cache_off, .. } if expert < 128 && !seen[expert] => {
                        seen[expert] = true;
                        miss_ids[n_miss] = expert;
                        n_miss += 1;
                        // SAFETY: `cache_off` is inside `pool.cache` covering `g.bytes`.
                        let dst = unsafe { cache_ptr.add(cache_off) };
                        h2d_jobs[n_h2d] = (expert, dst);
                        n_h2d += 1;
                        push_desc(expert, dst as usize);
                    }
                    SlotPlacement::Overflow { expert } if expert < 128 && !seen[expert] => {
                        seen[expert] = true;
                        miss_ids[n_miss] = expert;
                        n_miss += 1;
                        if ephem_ix < stage_slots_vram && lgeom[expert].bytes <= stage_stride_vram {
                            let sv = if ephem_ix < half_cap { half_base + ephem_ix } else { (half_base + ephem_ix) % stage_slots_vram };
                            ephem_ix += 1;
                            // SAFETY: `sv < stage_slots_vram` and `g.bytes <= stage_stride_vram`.
                            let dst = unsafe { stage_ptr_vram.add(sv * stage_stride_vram) };
                            h2d_jobs[n_h2d] = (expert, dst);
                            n_h2d += 1;
                            push_desc(expert, dst as usize);
                        } else {
                            host_ov_exps[n_hov_exp] = expert;
                            n_hov_exp += 1;
                        }
                    }
                    _ => {}
                }
            }
            if n_miss > 0 {
                ph.prefetch_experts(layer_ix, &miss_ids[..n_miss]);
            }
            let l = u32::try_from(layer_ix).unwrap_or(0);
            let mut total_aligned = 0usize;
            let mut n_staged_h2d = 0usize;
            for &(e, _) in &h2d_jobs[..n_h2d] {
                if !ph.smart.as_ref().is_some_and(|sm| sm.has_direct_hit((l, u32::try_from(e).unwrap_or(0)))) {
                    total_aligned = total_aligned.saturating_add(lgeom[e].bytes.next_multiple_of(256).max(256));
                    n_staged_h2d += 1;
                }
            }
            for &e in &host_ov_exps[..n_hov_exp] {
                total_aligned = total_aligned.saturating_add(lgeom[e].bytes.next_multiple_of(256).max(256));
            }
            let has_fills = n_h2d > 0;
            if has_fills {
                pool.h2d.wait_event(&pool.ev_cd)?;
                let h2d = pool.h2d.raw();
                if (n_staged_h2d + n_hov_exp) <= ph.stage_slots && total_aligned <= ph.stage.len() {
                    ph.ensure_contiguous_for_visit(total_aligned);
                    let mut slots = [0usize; 8];
                    let mut is_hit = [false; 8];
                    let mut leases: [Option<crate::smart_mem::DirectLease>; 8] = std::array::from_fn(|_| None);
                    let mut hit_wave = [(0usize, 0usize, 0usize, 0usize); 8];
                    let mut n_hit = 0usize;
                    let mut cold_jobs = Vec::with_capacity(n_h2d);
                    let mut queued_direct = false;
                    let gu_res = (|| -> Result<()> {
                        // Tier 0 first: zero-copy direct-pinned gate+up DMA.
                        for (i, &(e, dst)) in h2d_jobs[..n_h2d].iter().enumerate() {
                            let g = &lgeom[e];
                            let key = (l, u32::try_from(e).unwrap_or(0));
                            if ph.smart.as_ref().is_some_and(|sm| sm.has_direct_hit(key)) {
                                if let Some(lease) = ph.smart.as_mut().and_then(|sm| sm.lease_direct(key)) {
                                    // SAFETY: `dst` covers `g.bytes >= g.down_off`.
                                    unsafe { lease.enqueue_part_raw(dst, 0, g.down_off, h2d)?; }
                                    queued_direct = true;
                                    leases[i] = Some(lease);
                                    continue;
                                }
                            }
                            let slot = ph.reserve_staging_slot(g.bytes)?;
                            slots[i] = slot;
                            if ph.smart.as_ref().is_some_and(|sm| sm.has_hit(key)) {
                                is_hit[i] = true;
                                hit_wave[n_hit] = (i, e, slot, g.down_off);
                                n_hit += 1;
                            } else {
                                cold_jobs.push((e, slot, AdmitPolicy::Decode));
                            }
                        }
                        if n_hit > 0 {
                            let mut promotes = [0usize; 8];
                            let mut n_prom = 0usize;
                            if let Some(sm) = ph.smart.as_mut() {
                                for &(_, e, _, _) in &hit_wave[..n_hit] {
                                    if let Some(s) = sm.touch_hit_deferred((l, u32::try_from(e).unwrap_or(0))) {
                                        promotes[n_prom] = s;
                                        n_prom += 1;
                                    }
                                }
                            }
                            for &s in &promotes[..n_prom] { ph.note_promote(s); }
                            for chunk in hit_wave[..n_hit].chunks(4) {
                                if let Some(sm) = ph.smart.as_ref() {
                                    let base = ph.stage.as_ptr();
                                    let mut roffs = [0usize; 4];
                                    for (ci, &(_, _, slot, _)) in chunk.iter().enumerate() { roffs[ci] = ph.ring_off(slot); }
                                    ph.copy_pool.copy_wave(chunk.iter().enumerate().map(|(ci, &(_, e, _, len))| {
                                        let src = &sm.resident_bytes((l, u32::try_from(e).unwrap_or(0)), lgeom[e].bytes)[..len];
                                        // SAFETY: disjoint byte-packed staging slices covering `len`.
                                        let dst = unsafe { std::slice::from_raw_parts_mut(base.add(roffs[ci]), len) };
                                        (src, dst)
                                    }));
                                }
                                for &(ji, _, slot, len) in chunk {
                                    sys::memcpy_async(h2d_jobs[ji].1.cast(), ph.stage_ptr(slot).cast(), len, sys::MEMCPY_H2D, h2d)?;
                                }
                            }
                        }
                        if !cold_jobs.is_empty() {
                            ph.read_cold_into_staging(layer_ix, lgeom, &cold_jobs)?;
                            for (i, &(e, dst)) in h2d_jobs[..n_h2d].iter().enumerate() {
                                if leases[i].is_none() && !is_hit[i] {
                                    sys::memcpy_async(dst.cast(), ph.stage_ptr(slots[i]).cast(), lgeom[e].down_off, sys::MEMCPY_H2D, h2d)?;
                                }
                            }
                        }
                        Ok(())
                    })();
                    if let Err(err) = gu_res {
                        if queued_direct { let _ = sys::stream_sync(h2d); }
                        return Err(err);
                    }
                    pool.ev_gu.record(&pool.h2d)?;
                    // Stage `down`: Tier 0 direct-pinned first, cold second, chunked-by-4 hits third.
                    let mut dn_hit = [(0usize, 0usize, 0usize, 0usize); 8];
                    let mut n_dn_hit = 0usize;
                    let mut evicted = [0usize; 8];
                    let mut n_ev = 0usize;
                    for (i, &(e, dst)) in h2d_jobs[..n_h2d].iter().enumerate() {
                        let g = &lgeom[e];
                        if let Some(lease) = leases[i].take() {
                            // SAFETY: `dst` covers `g.bytes >= g.down_off`.
                            let tr = unsafe { lease.enqueue_finish_raw(dst.add(g.down_off), g.down_off, g.bytes - g.down_off, h2d)? };
                            if let Some(sm) = ph.smart.as_mut() { sm.retain_direct(tr); }
                            continue;
                        }
                        if !is_hit[i] {
                            let src = unsafe { ph.stage_ptr(slots[i]).add(g.down_off) };
                            let dst_dn = unsafe { dst.add(g.down_off) };
                            sys::memcpy_async(dst_dn.cast(), src.cast(), g.bytes - g.down_off, sys::MEMCPY_H2D, h2d)?;
                            ph.record_staging_event(slots[i], h2d)?;
                        } else if ph.smart.as_ref().is_some_and(|sm| sm.has_hit((l, u32::try_from(e).unwrap_or(0)))) {
                            dn_hit[n_dn_hit] = (i, slots[i], g.down_off, g.bytes - g.down_off);
                            n_dn_hit += 1;
                        } else {
                            evicted[n_ev] = i;
                            n_ev += 1;
                        }
                    }
                    for chunk in dn_hit[..n_dn_hit].chunks(4) {
                        if let Some(sm) = ph.smart.as_ref() {
                            let base = ph.stage.as_ptr();
                            let mut roffs = [0usize; 4];
                            for (ci, &(_, slot, _, _)) in chunk.iter().enumerate() { roffs[ci] = ph.ring_off(slot); }
                            ph.copy_pool.copy_wave(chunk.iter().enumerate().map(|(ci, &(ji, _, off, len))| {
                                let e = h2d_jobs[ji].0;
                                let src = &sm.resident_bytes((l, u32::try_from(e).unwrap_or(0)), lgeom[e].bytes)[off..off + len];
                                let dst = unsafe { std::slice::from_raw_parts_mut(base.add(roffs[ci] + off), len) };
                                (src, dst)
                            }));
                        }
                        for &(ji, slot, off, len) in chunk {
                            let src = unsafe { ph.stage_ptr(slot).add(off) };
                            let dst_dn = unsafe { h2d_jobs[ji].1.add(off) };
                            sys::memcpy_async(dst_dn.cast(), src.cast(), len, sys::MEMCPY_H2D, h2d)?;
                            ph.record_staging_event(slot, h2d)?;
                        }
                    }
                    if n_ev > 0 { pool.ev_gu.synchronize()?; }
                    for &ji in &evicted[..n_ev] {
                        let (e, dst) = h2d_jobs[ji];
                        let g = &lgeom[e];
                        let entries = ph.entries.get(layer_ix * 128 + e).and_then(Option::as_ref)
                            .ok_or_else(|| Error::Format(format!("expert {layer_ix}.{e} entries missing")))?;
                        let full = unsafe { std::slice::from_raw_parts_mut(ph.stage_ptr(slots[ji]), g.bytes) };
                        copy_expert_from_entries(&ph.md, entries, &g.off, full)?;
                        ph.pager.ssd_reads = ph.pager.ssd_reads.saturating_add(1);
                        let src = unsafe { ph.stage_ptr(slots[ji]).add(g.down_off) };
                        let dst_dn = unsafe { dst.add(g.down_off) };
                        sys::memcpy_async(dst_dn.cast(), src.cast(), g.bytes - g.down_off, sys::MEMCPY_H2D, h2d)?;
                        ph.record_staging_event(slots[ji], h2d)?;
                        cold_jobs.push((e, slots[ji], AdmitPolicy::Decode));
                    }
                    pool.ev_dn.record(&pool.h2d)?;
                    if !cold_jobs.is_empty() {
                        ph.admit_staged_cold(layer_ix, lgeom, &cold_jobs);
                    }
                    ph.flush_deferred_promote();
                } else {
                    for &(e, dst) in &h2d_jobs[..n_h2d] {
                        let g = &lgeom[e];
                        let key = (l, u32::try_from(e).unwrap_or(0));
                        if ph.smart.as_ref().is_some_and(|sm| sm.has_direct_hit(key)) {
                            if let Some(lease) = ph.smart.as_mut().and_then(|sm| sm.lease_direct(key)) {
                                // SAFETY: `dst` covers `g.bytes`.
                                let tr = unsafe { lease.enqueue_finish_raw(dst, 0, g.bytes, h2d)? };
                                if let Some(sm) = ph.smart.as_mut() { sm.retain_direct(tr); }
                                continue;
                            }
                        }
                        let slot = ph.fetch_into_staging(layer_ix, e, g, AdmitPolicy::Decode)?;
                        sys::memcpy_async(dst.cast(), ph.stage_ptr(slot).cast(), g.bytes, sys::MEMCPY_H2D, h2d)?;
                        ph.record_staging_event(slot, h2d)?;
                    }
                    pool.ev_gu.record(&pool.h2d)?;
                    pool.ev_dn.record(&pool.h2d)?;
                }
            }
            let mut host_ov_slots = [0usize; 8];
            for (i, &e) in host_ov_exps[..n_hov_exp].iter().enumerate() {
                let slot = ph.fetch_into_staging(layer_ix, e, &lgeom[e], AdmitPolicy::Decode)?;
                push_desc(e, ph.stage_ptr(slot) as usize);
                host_ov_slots[i] = slot;
            }
            (has_fills, host_ov_slots, n_hov_exp, desc_updates, n_desc)
        };

        upload_desc_updates(pool, &desc_updates[..n_desc], stream)?;
        // SAFETY: `route_out` holds 16 f32; the id half starts at element 8.
        let ids_ptr = unsafe { sc.route_out.as_f32().add(8).cast::<i32>() };
        // SAFETY: `desc_rows` covers `24 * 128 * 9` u64 entries.
        #[expect(clippy::cast_ptr_alignment, reason = "table allocs are 256-byte aligned")]
        let rtab = unsafe { pool.desc_rows.as_ptr().cast::<u64>().add(layer_ix * 128 * 9) };
        // SAFETY: `desc_rates` covers `24 * 128 * 8` u8 entries.
        let ttab = unsafe { pool.desc_rates.as_ptr().add(layer_ix * 128 * 8) };
        // SAFETY: all pointers are live device buffers sized for 8 experts.
        #[expect(clippy::cast_ptr_alignment, reason = "table allocs are 256-byte aligned")]
        unsafe {
            inkwell_moe_gather2(
                ids_ptr, rtab, sc.slots_dev.as_f32().cast::<u64>(),
                ttab, sc.rates_dev.as_f32().cast::<u8>(),
                sc.moe_descs.as_f32().cast::<u64>(), stream.raw(),
            );
        }
        if has_fills {
            stream.wait_event(&pool.ev_gu)?;
        }
        Self::moe_fused_launch(
            sc, &g0, w8, situ_beta, situ_linear_beta, stream, ev_gu_t, ev_dn_t,
            &pool.ev_dn, &pool.ev_cd, has_fills, true, true,
        )?;
        if let HostBacking::Paged(ph) = &mut pool.host {
            for &slot in &host_ov_slots[..n_host_ov] {
                ph.record_staging_event(slot, stream.raw())?;
            }
        }
        Ok(())
    }
}
