//! Host-paged (`SmartMemory` desktop mode) expert resolution and 2-stage H2D
//! staging (`ev_gu` -> `ev_dn`). When idle `ChunkScratch::stage` VRAM slots
//! are available during decode, `Overflow` experts are DMA'd into those VRAM
//! slots (0 MiB extra VRAM, 192 GB/s reads instead of PCIe zero-copy!).

use inkwell_core::{Error, Result};
use inkwell_cuda::inkling::spec::{self as sk, SpecDescUpdate};
use inkwell_cuda::{sys, CudaStream, DeviceSlice};

use super::super::paged_host::{AdmitPolicy, OverflowSlot};
use super::super::residency::{ExpertPool, HostBacking};
use crate::inkling_host_pager::SlotPlacement;

/// Host-side preparation result for one paged ragged MoE visit.
pub(super) struct PagedPrep {
    pub(super) has_fills: bool,
    pub(super) overflows: Vec<OverflowSlot>,
    pub(super) m_cnt: [usize; 4],
}

/// Coalesce all `desc_updates` into one contiguous H2D copy into `desc_stage`
/// followed by a single `scatter_desc_rows` GPU kernel launch (replaces ~15
/// separate 72-byte `cudaMemcpyAsync` calls per visit).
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
    sys::memcpy_async(
        desc_stage.as_ptr().cast(),
        src.cast(),
        bytes,
        sys::MEMCPY_H2D,
        stream.raw(),
    )?;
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

/// Resolve all unique experts routed across `bsz` tokens in `HostTierPager`:
/// orders anchor experts (`ids[0..8]`) first, then shared `m >= 2` experts,
/// then draft-only `m == 1` experts so anchor/shared experts win permanent
/// `ExpertPool` slots. Promotes `Overflow` experts into idle
/// `ChunkScratch::stage` VRAM slots when supplied (`0 MiB` extra VRAM!).
#[expect(clippy::too_many_arguments, clippy::too_many_lines, reason = "linear 2-stage paged pipeline")]
pub(super) fn prepare_ragged_paged(
    pool: &mut ExpertPool,
    ids_compact: &DeviceSlice,
    desc_stage: &DeviceSlice,
    vram_stage: Option<(DeviceSlice, usize)>,
    route_pin: &DeviceSlice,
    route_ev: &inkwell_cuda::CudaEvent,
    layer_ix: usize,
    bsz: usize,
    stream: &CudaStream,
) -> Result<PagedPrep> {
    let n_ids = bsz * 8;
    let n_bytes = n_ids * 4;
    // 1. D2H copy compact routed IDs (64..128 B) into pinned staging & sync.
    sys::memcpy_async(
        route_pin.as_ptr().cast(),
        ids_compact.as_const_ptr().cast(),
        n_bytes,
        sys::MEMCPY_D2H,
        stream.raw(),
    )?;
    route_ev.record(stream)?;
    route_ev.synchronize()?;

    // 2. Count frequencies, deduplicate (<= 32), compute m_cnt, and prioritize:
    // anchor experts first -> shared (m >= 2) -> draft-only (m == 1).
    let mut id_freq = [0u8; 128];
    let mut in_anchor = [false; 128];
    let mut seen_u = [false; 128];
    let mut raw_unique = Vec::with_capacity(n_ids);
    // SAFETY: `route_ev` completed above and `route_pin` covers `n_ids` i32s.
    let ids = unsafe { std::slice::from_raw_parts(route_pin.as_const_ptr().cast::<i32>(), n_ids) };
    for (idx, &raw_id) in ids.iter().enumerate() {
        let id = usize::try_from(raw_id).unwrap_or(0);
        if id < 128 {
            if !seen_u[id] {
                seen_u[id] = true;
                raw_unique.push(id);
            }
            id_freq[id] = id_freq[id].saturating_add(1);
            if idx < 8 {
                in_anchor[id] = true;
            }
        }
    }
    let mut m_cnt = [0usize; 4];
    let mut unique_ids = Vec::with_capacity(raw_unique.len());
    for &id in &raw_unique {
        let bucket = usize::from(id_freq[id].clamp(1, 4)) - 1;
        m_cnt[bucket] += 1;
        if in_anchor[id] {
            unique_ids.push(id);
        }
    }
    for &id in &raw_unique {
        if !in_anchor[id] && id_freq[id] >= 2 {
            unique_ids.push(id);
        }
    }
    for &id in &raw_unique {
        if !in_anchor[id] && id_freq[id] < 2 {
            unique_ids.push(id);
        }
    }

    // 3-5. Sample SmartMemory, resolve unique set atomically, prefetch cold
    // misses, and run 2-stage H2D into pool slots + idle VRAM staging slots.
    let (has_h2d, overflows, desc_updates) = {
        let HostBacking::Paged(ph) = &mut pool.host else {
            return Err(Error::Invalid("prepare_ragged_paged called without paged host backing".into()));
        };
        let lgeom = &pool.geom[layer_ix];
        if let Some(smart) = ph.smart.as_mut() {
            smart.sample(crate::smart_mem::Sample::Throttled);
        }
        let placements = ph.pager.resolve_visit(layer_ix, &unique_ids, |e| lgeom[e].bytes);

        let mut miss_seen = [false; 128];
        let mut miss_ids = Vec::with_capacity(placements.len());
        let mut handled = [false; 128];
        let mut h2d_jobs: Vec<(usize, *mut u8)> = Vec::new();
        let mut host_ovs: Vec<usize> = Vec::new();
        let cache_ptr = pool.cache.as_ptr();
        let (stage_ptr_vram, stage_slots_vram, stage_stride_vram) = vram_stage.map_or(
            (std::ptr::null_mut(), 0usize, 0usize),
            |(s, n)| (s.as_ptr(), n, s.len() / n.max(1)),
        );
        let mut ov_vram_ix = 0usize;

        for p in &placements {
            match *p {
                SlotPlacement::Hit { .. } => {}
                SlotPlacement::Fill { expert, cache_off, .. } => {
                    if expert >= 128 || handled[expert] {
                        continue;
                    }
                    handled[expert] = true;
                    if !miss_seen[expert] {
                        miss_seen[expert] = true;
                        miss_ids.push(expert);
                    }
                    // SAFETY: `cache_off` lies inside `pool.cache` covering `g.bytes`.
                    let dst = unsafe { cache_ptr.add(cache_off) };
                    h2d_jobs.push((expert, dst));
                }
                SlotPlacement::Overflow { expert } => {
                    if expert >= 128 || handled[expert] {
                        continue;
                    }
                    handled[expert] = true;
                    if !miss_seen[expert] {
                        miss_seen[expert] = true;
                        miss_ids.push(expert);
                    }
                    if ov_vram_ix < stage_slots_vram && lgeom[expert].bytes <= stage_stride_vram {
                        // SAFETY: `ov_vram_ix < stage_slots_vram` and `g.bytes <= stage_stride_vram`.
                        let dst = unsafe { stage_ptr_vram.add(ov_vram_ix * stage_stride_vram) };
                        ov_vram_ix += 1;
                        h2d_jobs.push((expert, dst));
                    } else {
                        host_ovs.push(expert);
                    }
                }
            }
        }
        if !miss_ids.is_empty() {
            ph.prefetch_experts(layer_ix, &miss_ids);
        }

        let h2d = pool.h2d.raw();
        let has_h2d = !h2d_jobs.is_empty();
        let mut overflows = Vec::with_capacity(host_ovs.len());
        let mut desc_updates = Vec::with_capacity(miss_ids.len());

        // Pass 1: all VRAM-targeted DMAs (`ExpertPool` fills + promoted
        // `ChunkScratch::stage` overflows). Wait `ev_cd` once so prior visit's
        // kernels finish reading both `pool.cache` and `stage_dev`.
        if has_h2d {
            pool.h2d.wait_event(&pool.ev_cd)?;
            if h2d_jobs.len() <= ph.stage_slots {
                let mut staged: Vec<(usize, *mut u8, usize)> = Vec::with_capacity(h2d_jobs.len());
                for &(expert, dst) in &h2d_jobs {
                    let g = &lgeom[expert];
                    let stage_slot = ph.fetch_into_staging(layer_ix, expert, g, AdmitPolicy::Decode)?;
                    let src = ph.stage_ptr(stage_slot);
                    sys::memcpy_async(dst.cast(), src.cast(), g.down_off, sys::MEMCPY_H2D, h2d)?;
                    desc_updates.push(desc_entry(layer_ix, expert, dst as usize, &g.off));
                    staged.push((expert, dst, stage_slot));
                }
                pool.ev_gu.record(&pool.h2d)?;
                for &(expert, dst, stage_slot) in &staged {
                    let g = &lgeom[expert];
                    // SAFETY: `stage_ptr` covers `g.bytes >= g.down_off`, `dst` covers `g.bytes`.
                    let src = unsafe { ph.stage_ptr(stage_slot).add(g.down_off) };
                    let dst_dn = unsafe { dst.add(g.down_off) };
                    sys::memcpy_async(dst_dn.cast(), src.cast(), g.bytes - g.down_off, sys::MEMCPY_H2D, h2d)?;
                    ph.record_staging_event(stage_slot, h2d)?;
                }
                pool.ev_dn.record(&pool.h2d)?;
            } else {
                // Rare cold visit (> stage_slots misses): copy full blob per
                // expert immediately so ring wrap never clobbers an uncopied down.
                for &(expert, dst) in &h2d_jobs {
                    let g = &lgeom[expert];
                    let stage_slot = ph.fetch_into_staging(layer_ix, expert, g, AdmitPolicy::Decode)?;
                    let src = ph.stage_ptr(stage_slot);
                    sys::memcpy_async(dst.cast(), src.cast(), g.bytes, sys::MEMCPY_H2D, h2d)?;
                    ph.record_staging_event(stage_slot, h2d)?;
                    desc_updates.push(desc_entry(layer_ix, expert, dst as usize, &g.off));
                }
                pool.ev_gu.record(&pool.h2d)?;
                pool.ev_dn.record(&pool.h2d)?;
            }
        }

        // Pass 2: fallback host zero-copy `Overflow` experts (only when
        // `ChunkScratch::stage` is unavailable or exhausted).
        for expert in host_ovs {
            let g = &lgeom[expert];
            let (ptr, ov_slot) = ph.fetch_into_overflow_slot(
                overflows.len(),
                layer_ix,
                expert,
                g,
                AdmitPolicy::Decode,
            )?;
            desc_updates.push(desc_entry(layer_ix, expert, ptr as usize, &g.off));
            overflows.push(ov_slot);
        }
        (has_h2d, overflows, desc_updates)
    };

    upload_desc_updates_coalesced(pool, desc_stage, &desc_updates, stream)?;
    Ok(PagedPrep { has_fills: has_h2d, overflows, m_cnt })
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
