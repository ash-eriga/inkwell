//! Host-paged (`SmartMemory` / SSD) fused MoE decode path for Inkling.
//!
//! When `ChunkScratch::stage` is available, `B=1` shares the LFU admission
//! gate (`resolve_visit_gated`) and VRAM overflow promotion, so a `B=1`
//! fallback never evicts hot residents. Staging is shared with the ragged
//! verifier (`spec::paged_stage`): gate/up launches as soon as its halves are
//! queued, and the host stages `down` while the GPU computes.

pub(super) mod deferred;
mod plan;

use inkwell_core::{Error, Result};
use inkwell_cuda::{sys, CudaEvent, CudaStream, DeviceSlice};

use self::plan::{plan_visit, VisitPlan};
use super::ffi::inkwell_moe_gather2;
use super::paged_host::AdmitPolicy;
use super::profile::G_FUSED_VISITS;
use super::residency::{ExpertPool, HostBacking};
use super::scratch::Scratch;
use super::spec::{finish_down_group, stage_down_group, stage_gu_group, DownJob, H2dJob, MAX_U};
use super::InklingEngine;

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
        let mut patched = *row;
        if let Some(ptr) = pool.down_suh_ptr_flat(dest_idx / 9) {
            patched[7] = ptr;
        }
        // SAFETY: `off` stays inside `desc_pin` (checked above).
        let src = unsafe { base.add(off) };
        // SAFETY: `src` has room for `9 * 8` bytes and does not overlap `patched`.
        unsafe {
            src.copy_from_nonoverlapping(patched.as_ptr().cast::<u8>(), 9 * 8);
        }
        // SAFETY: `dest_idx * 8` stays inside `desc_rows`.
        let dst = unsafe { pool.desc_rows.as_ptr().add(dest_idx * 8) };
        sys::memcpy_async(dst.cast(), src.cast(), 9 * 8, sys::MEMCPY_H2D, stream.raw())?;
        off += 9 * 8;
    }
    pool.desc_off = off;
    Ok(())
}

/// Fallback for a visit larger than the staging ring: copy whole blobs one at
/// a time, reusing ring space as earlier copies finish.
fn stage_whole(pool: &mut ExpertPool, layer_ix: usize, jobs: &[H2dJob]) -> Result<()> {
    let HostBacking::Paged(ph) = &mut pool.host else {
        return Ok(());
    };
    let h2d = pool.h2d.raw();
    let l = u32::try_from(layer_ix).unwrap_or(0);
    for &H2dJob { expert, dst, admit } in jobs {
        let g = &pool.geom[layer_ix][expert];
        let key = (l, u32::try_from(expert).unwrap_or(0));
        let excl = admit == AdmitPolicy::Exclusive;
        if let Some(sm) = ph.smart.as_mut() {
            if let Some(lease) = sm.lease_direct(key) {
                // SAFETY: `dst` covers `g.bytes`.
                let tr = unsafe { lease.enqueue_finish_raw(dst, 0, g.bytes, h2d)? };
                sm.retain_direct(tr);
                if excl { ph.deferred.push_direct_drop(layer_ix, expert); }
                continue;
            }
        }
        let was_hit = excl && ph.smart.as_ref().is_some_and(|sm| sm.has_hit(key));
        let slot = ph.fetch_into_staging(layer_ix, expert, g, admit)?;
        sys::memcpy_async(dst.cast(), ph.stage_ptr(slot).cast(), g.bytes, sys::MEMCPY_H2D, h2d)?;
        ph.record_staging_event(slot, h2d)?;
        if was_hit { ph.drop_exclusive_key(layer_ix, expert); }
    }
    pool.ev_gu.record(&pool.h2d)?;
    pool.ev_dn.record(&pool.h2d)
}

/// Read every host-overflow expert into the pinned ring and point its
/// descriptor row there. Returns the ring slots, in `plan.host_ov` order.
fn fetch_host_overflow(pool: &mut ExpertPool, layer_ix: usize, plan: &mut VisitPlan) -> Result<[usize; 8]> {
    let mut slots = [0usize; 8];
    let HostBacking::Paged(ph) = &mut pool.host else {
        return Ok(slots);
    };
    for (i, out) in slots.iter_mut().enumerate().take(plan.n_host_ov) {
        let expert = plan.host_ov[i];
        let g = &pool.geom[layer_ix][expert];
        *out = ph.fetch_into_staging(layer_ix, expert, g, AdmitPolicy::Decode)?;
        plan.push_desc(layer_ix, expert, ph.stage_ptr(*out) as usize, g);
    }
    Ok(slots)
}

fn gather_rows(pool: &ExpertPool, sc: &Scratch, layer_ix: usize, stream: &CudaStream) {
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
}

/// Work that needs no host copy of the expert ids, run between queuing the
/// router readback and waiting for it: the descriptor gather (final unless the
/// visit misses) and the previous visit's host upkeep. The caller must wait
/// for that readback before calling [`InklingEngine::moe_forward_paged`].
pub(super) fn prelaunch_visit(
    pool: &mut ExpertPool,
    sc: &Scratch,
    layer_ix: usize,
    stream: &CudaStream,
) -> Result<()> {
    gather_rows(pool, sc, layer_ix, stream);
    if let HostBacking::Paged(ph) = &mut pool.host {
        ph.housekeep()?;
        ph.deferred.prelaunched = true;
    }
    Ok(())
}

impl InklingEngine {
    /// Host-paged (`SmartMemory` / SSD) fused expert pipeline for `B = 1`.
    #[expect(clippy::too_many_arguments, reason = "one linear expert pipeline; the args are the pipeline's stages")]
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
        let HostBacking::Paged(ph) = &mut pool.host else {
            return Err(Error::Invalid("moe_forward_paged called without paged host backing".into()));
        };
        G_FUSED_VISITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let prelaunched = std::mem::take(&mut ph.deferred.prelaunched);
        if !prelaunched {
            ph.housekeep()?;
        }
        let mut plan = plan_visit(
            ph, &pool.geom[layer_ix], pool.cache.as_ptr(), layer_ix, kv_slot, vram_stage, &ids_us[..n_ids],
        );
        let has_fills = plan.n_jobs > 0;
        // Fill destinations are already known, so the GPU can gather pointers
        // while the host stages bytes. Overflow rows need their ring address.
        if plan.n_host_ov == 0 && (plan.n_desc > 0 || !prelaunched) {
            upload_desc_updates(pool, &plan.desc[..plan.n_desc], stream)?;
            gather_rows(pool, sc, layer_ix, stream);
        }
        let mut down: [DownJob; MAX_U] = std::array::from_fn(|_| DownJob::default());
        let mut n_down = 0usize;
        if has_fills {
            // A prelaunched visit has waited for its router, which `stream` ran
            // after the previous `down`: no queued kernel reads these slots.
            if !prelaunched {
                pool.h2d.wait_event(&pool.ev_cd)?;
            }
            if plan.fits_ring {
                if let HostBacking::Paged(ph) = &mut pool.host {
                    stage_gu_group(
                        ph, layer_ix, &pool.geom[layer_ix], pool.h2d.raw(),
                        &plan.jobs[..plan.n_jobs], &mut down, &mut n_down,
                    )?;
                }
            } else {
                stage_whole(pool, layer_ix, &plan.jobs[..plan.n_jobs])?;
            }
        }
        let launched = (|| -> Result<()> {
            let mut down_due = n_down > 0;
            if down_due {
                pool.ev_gu.record(&pool.h2d)?;
            }
            // Fetching an overflow expert can evict a slab slot whose `down`
            // is still unstaged, so such visits stage `down` first.
            if down_due && plan.n_host_ov > 0 {
                let cold = stage_down_group(pool, layer_ix, &mut down[..n_down])?;
                finish_down_group(pool, layer_ix, &cold);
                down_due = false;
            }
            let host_slots = fetch_host_overflow(pool, layer_ix, &mut plan)?;
            if plan.n_host_ov > 0 {
                upload_desc_updates(pool, &plan.desc[..plan.n_desc], stream)?;
                gather_rows(pool, sc, layer_ix, stream);
            }
            if has_fills {
                stream.wait_event(&pool.ev_gu)?;
            }
            Self::moe_launch_gate_up(sc, &g0, situ_beta, situ_linear_beta, stream, ev_gu_t, has_fills, true)?;
            let cold = if down_due {
                Some(stage_down_group(pool, layer_ix, &mut down[..n_down])?)
            } else {
                None
            };
            Self::moe_launch_down(
                sc, &g0, w8, stream, ev_dn_t, &pool.ev_dn, &pool.ev_cd, has_fills, true, true,
            )?;
            if let HostBacking::Paged(ph) = &mut pool.host {
                for &slot in &host_slots[..plan.n_host_ov] {
                    ph.record_staging_event(slot, stream.raw())?;
                }
                if let Some(cold) = cold {
                    cold.defer(ph, layer_ix, &pool.geom[layer_ix]);
                }
            }
            Ok(())
        })();
        if launched.is_err() {
            // `down` may still hold leases on memory the copy stream is reading.
            let _ = pool.h2d.synchronize();
        }
        launched
    }
}
