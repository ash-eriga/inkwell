//! Host-paged (`SmartMemory` desktop mode) expert resolution and staging for
//! the batched-`M` ragged speculative verifier.

use inkwell_core::{Error, Result};
use inkwell_cuda::{sys, CudaStream, DeviceSlice};

use super::super::moe_paged::upload_desc_updates;
use super::super::paged_host::{AdmitPolicy, OverflowSlot};
use super::super::residency::{ExpertPool, HostBacking};
use crate::inkling_host_pager::SlotPlacement;

/// Resolve all unique experts routed across `bsz` tokens in `HostTierPager`,
/// prefetch cold misses, stage `Fill`/`Overflow` blobs (waiting `ev_cd` once
/// before the first `Fill` and recording per-slot staging events inside the
/// loop so `> 12` fills wrap safely), and update `desc_rows` on `stream`.
///
/// Returns `(has_fills, overflow_stage_slots)`.
pub(super) fn prepare_ragged_paged(
    pool: &mut ExpertPool,
    ids_compact: &DeviceSlice,
    route_pin: &DeviceSlice,
    route_ev: &inkwell_cuda::CudaEvent,
    layer_ix: usize,
    bsz: usize,
    stream: &CudaStream,
) -> Result<Vec<OverflowSlot>> {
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

    // 2. Deduplicate routed expert IDs (<= 32 unique IDs for B <= 4).
    let mut seen_id = [false; 128];
    let mut unique_ids = Vec::with_capacity(n_ids);
    // SAFETY: `route_ev` completed above and `route_pin` is host-pinned for at least `n_ids` i32s.
    let ids = unsafe { std::slice::from_raw_parts(route_pin.as_const_ptr().cast::<i32>(), n_ids) };
    for &raw_id in ids {
        let id = usize::try_from(raw_id).unwrap_or(0);
        if id < 128 && !seen_id[id] {
            seen_id[id] = true;
            unique_ids.push(id);
        }
    }

    // 3-5. Sample SmartMemory, resolve unique set atomically, prefetch cold
    // misses, and fetch/stage each Fill and Overflow miss.
    let (overflows, desc_updates) = {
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
        for p in &placements {
            let expert = match *p {
                SlotPlacement::Fill { expert, .. } | SlotPlacement::Overflow { expert } => expert,
                SlotPlacement::Hit { .. } => continue,
            };
            if expert < 128 && !miss_seen[expert] {
                miss_seen[expert] = true;
                miss_ids.push(expert);
            }
        }
        if !miss_ids.is_empty() {
            ph.prefetch_experts(layer_ix, &miss_ids);
        }

        let cache_ptr = pool.cache.as_ptr();
        let cache_base = cache_ptr as usize;
        let h2d = pool.h2d.raw();
        let mut waited_cd = false;
        let mut handled = [false; 128];
        let mut overflows = Vec::new();
        let mut desc_updates = Vec::new();

        // Pass 1: stage and queue all `Fill` H2D copies first, recording each
        // staging event on `h2d` immediately so ring wrap-around syncs cleanly
        // and no later `Fill` can ever overwrite a live `Overflow` slot.
        for placement in &placements {
            let SlotPlacement::Fill { expert, cache_off, .. } = *placement else {
                continue;
            };
            if expert >= 128 || handled[expert] {
                continue;
            }
            handled[expert] = true;
            let g = &lgeom[expert];
            if !waited_cd {
                pool.h2d.wait_event(&pool.ev_cd)?;
                waited_cd = true;
            }
            let stage_slot = ph.fetch_into_staging(layer_ix, expert, g, AdmitPolicy::Decode)?;
            let src = ph.stage_ptr(stage_slot);
            // SAFETY: `cache_off` lies inside `pool.cache` covering `g.bytes`.
            let dst = unsafe { cache_ptr.add(cache_off) };
            sys::memcpy_async(dst.cast(), src.cast(), g.bytes, sys::MEMCPY_H2D, h2d)?;
            ph.record_staging_event(stage_slot, h2d)?;

            let eb = cache_base + cache_off;
            let mut row = [0u64; 9];
            for (k, slot) in row.iter_mut().enumerate() {
                *slot = (eb + g.off[k]) as u64;
            }
            desc_updates.push(((layer_ix * 128 + expert) * 9, row));
        }
        if waited_cd {
            pool.ev_dn.record(&pool.h2d)?;
            stream.wait_event(&pool.ev_dn)?;
        }

        // Pass 2: stage all `Overflow` experts after all `Fill`s are queued.
        // Uses the fixed staging ring first, then lazily grown extra buffers.
        for placement in &placements {
            let SlotPlacement::Overflow { expert } = *placement else {
                continue;
            };
            if expert >= 128 || handled[expert] {
                continue;
            }
            handled[expert] = true;
            let g = &lgeom[expert];
            let (ptr, ov_slot) = ph.fetch_into_overflow_slot(
                overflows.len(),
                layer_ix,
                expert,
                g,
                AdmitPolicy::Decode,
            )?;
            let eb = ptr as usize;
            let mut row = [0u64; 9];
            for (k, slot) in row.iter_mut().enumerate() {
                *slot = (eb + g.off[k]) as u64;
            }
            desc_updates.push(((layer_ix * 128 + expert) * 9, row));
            overflows.push(ov_slot);
        }
        (overflows, desc_updates)
    };

    // 6. Push updated descriptors on `stream` before `moe_ragged_build`.
    upload_desc_updates(pool, &desc_updates, stream)?;
    Ok(overflows)
}

/// Record completion events after the ragged MoE kernels finish reading
/// VRAM slots and any `Overflow` pinned staging slots.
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
