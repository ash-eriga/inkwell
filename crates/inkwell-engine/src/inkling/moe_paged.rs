//! Host-paged (`SmartMemory` / SSD) fused MoE decode path for Inkling.

use inkwell_core::{Error, Result};
use inkwell_cuda::{sys, CudaEvent, CudaStream, DeviceSlice};

use super::ffi::inkwell_moe_gather2;
use super::paged_host::AdmitPolicy;
use super::profile::G_FUSED_VISITS;
use super::residency::{ExpertPool, HostBacking};
use super::scratch::Scratch;
use super::InklingEngine;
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
    /// Host-paged (`SmartMemory` / SSD) fused expert pipeline: router ids
    /// were already read back via `route_ev[ring_ix]`. Resolves all 8 active
    /// experts in `HostTierPager`, fetches misses into the small pinned H2D
    /// staging ring, copies VRAM-assigned misses H2D (gate/up -> `ev_gu`,
    /// down -> `ev_dn`, waiting `ev_cd` before overwriting evicted slots),
    /// keeps tier-overflow misses in their staging slots until `ev_cd`,
    /// updates `desc_rows` for changed/overflow entries on `stream`, gathers
    /// `moe_descs`, and launches `moe_fused_launch` (CH2 nopless GEMV).
    #[expect(clippy::too_many_arguments, reason = "one linear expert pipeline; the args are the pipeline's stages")]
    #[expect(clippy::too_many_lines, reason = "one linear paged MoE pipeline; splitting it would hide the event ordering")]
    pub(super) fn moe_forward_paged(
        pool: &mut ExpertPool,
        sc: &Scratch,
        layer_ix: usize,
        situ_beta: f32,
        situ_linear_beta: f32,
        ids: &[i32],
        w8: &DeviceSlice,
        stream: &CudaStream,
        ev_gu_t: &CudaEvent,
        ev_dn_t: &CudaEvent,
    ) -> Result<()> {
        let ids_us: Vec<usize> = ids
            .iter()
            .map(|&e| usize::try_from(e).unwrap_or(0))
            .collect();
        let g0 = pool.geom[layer_ix][ids_us.first().copied().unwrap_or(0)];
        let (has_fills, overflows, desc_updates) = {
            let HostBacking::Paged(ph) = &mut pool.host else {
                return Err(Error::Invalid("moe_forward_paged called without paged host backing".into()));
            };
            G_FUSED_VISITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let lgeom = &pool.geom[layer_ix];
            if let Some(smart) = ph.smart.as_mut() {
                smart.sample(crate::smart_mem::Sample::Throttled);
            }
            let placements = ph.pager.resolve_visit(layer_ix, &ids_us, |e| lgeom[e].bytes);

            let mut miss_seen = [false; 128];
            let mut miss_ids: Vec<usize> = Vec::with_capacity(placements.len());
            for placement in &placements {
                let expert = match *placement {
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

            let mut seen = [false; 128];
            let mut fills: Vec<(usize, usize, usize)> = Vec::new();
            let mut overflows: Vec<(usize, usize)> = Vec::new();
            let mut desc_updates: Vec<(usize, [u64; 9])> = Vec::new();
            let cache_base = pool.cache.as_ptr() as usize;

            for placement in placements {
                match placement {
                    SlotPlacement::Hit { .. } => {}
                    SlotPlacement::Fill { expert, cache_off, .. } => {
                        if expert >= 128 || seen[expert] {
                            continue;
                        }
                        seen[expert] = true;
                        let g = &lgeom[expert];
                        let stage_slot = ph.fetch_into_staging(layer_ix, expert, g, AdmitPolicy::Decode)?;
                        let eb = cache_base + cache_off;
                        let mut row = [0u64; 9];
                        for (k, slot) in row.iter_mut().enumerate() {
                            *slot = (eb + g.off[k]) as u64;
                        }
                        desc_updates.push(((layer_ix * 128 + expert) * 9, row));
                        fills.push((expert, cache_off, stage_slot));
                    }
                    SlotPlacement::Overflow { expert } => {
                        if expert >= 128 || seen[expert] {
                            continue;
                        }
                        seen[expert] = true;
                        let g = &lgeom[expert];
                        let stage_slot = ph.fetch_into_staging(layer_ix, expert, g, AdmitPolicy::Decode)?;
                        let eb = ph.stage_ptr(stage_slot) as usize;
                        let mut row = [0u64; 9];
                        for (k, slot) in row.iter_mut().enumerate() {
                            *slot = (eb + g.off[k]) as u64;
                        }
                        desc_updates.push(((layer_ix * 128 + expert) * 9, row));
                        overflows.push((expert, stage_slot));
                    }
                }
            }

            let has_fills = !fills.is_empty();
            if has_fills {
                // Never overwrite an evicted VRAM slot while a queued GEMV reads it.
                pool.h2d.wait_event(&pool.ev_cd)?;
                let cache_ptr = pool.cache.as_ptr();
                let h2d = pool.h2d.raw();
                for &(expert, cache_off, stage_slot) in &fills {
                    let g = &lgeom[expert];
                    let src = ph.stage_ptr(stage_slot);
                    // SAFETY: `cache_off` is inside `pool.cache` and covers `g.bytes`.
                    let dst = unsafe { cache_ptr.add(cache_off) };
                    sys::memcpy_async(dst.cast(), src.cast(), g.down_off, sys::MEMCPY_H2D, h2d)?;
                }
                pool.ev_gu.record(&pool.h2d)?;
                for &(expert, cache_off, stage_slot) in &fills {
                    let g = &lgeom[expert];
                    // SAFETY: `stage_ptr` covers `g.bytes >= g.down_off`.
                    let src = unsafe { ph.stage_ptr(stage_slot).add(g.down_off) };
                    // SAFETY: `cache_off + g.down_off` is inside `pool.cache`.
                    let dst = unsafe { cache_ptr.add(cache_off + g.down_off) };
                    sys::memcpy_async(
                        dst.cast(),
                        src.cast(),
                        g.bytes - g.down_off,
                        sys::MEMCPY_H2D,
                        h2d,
                    )?;
                    ph.record_staging_event(stage_slot, h2d)?;
                }
                pool.ev_dn.record(&pool.h2d)?;
            }
            (has_fills, overflows, desc_updates)
        };

        upload_desc_updates(pool, &desc_updates, stream)?;

        // Gather the 8 active experts' pointers and rates into `slots_dev`,
        // `rates_dev`, and `moe_descs` — identical layout to Pinned mode.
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
                ids_ptr,
                rtab,
                sc.slots_dev.as_f32().cast::<u64>(),
                ttab,
                sc.rates_dev.as_f32().cast::<u8>(),
                sc.moe_descs.as_f32().cast::<u64>(),
                stream.raw(),
            );
        }

        if has_fills {
            stream.wait_event(&pool.ev_gu)?;
        }
        Self::moe_fused_launch(
            sc,
            &g0,
            w8,
            situ_beta,
            situ_linear_beta,
            stream,
            ev_gu_t,
            ev_dn_t,
            &pool.ev_dn,
            &pool.ev_cd,
            has_fills,
            true,
            true,
        )?;
        if let HostBacking::Paged(ph) = &mut pool.host {
            for &(_, stage_slot) in &overflows {
                ph.record_staging_event(stage_slot, stream.raw())?;
            }
        }
        Ok(())
    }
}
