use inkwell_core::Result;
use inkwell_cuda::{exl3, sys, CudaEvent, CudaStream, DeviceSlice};
use super::InklingEngine;
use super::ffi::{
    inkwell_inkling_moe_had_in,
    inkwell_inkling_moe_had_out_zs, inkwell_inkling_moe_epilogue_gu_had_in,
    inkwell_inkling_moe_had_out_wsum,
    inkwell_inkling_moe_gemv_ch2_gu,
    inkwell_inkling_moe_gemv_ch2_dn,
    inkwell_inkling_moe_gemv, inkwell_inkling_moe_gemv_s,
};
use super::profile::PROF_GPU;
use super::weights::ExpertGeom;
use super::scratch::Scratch;
use super::residency::HostBacking;
use super::helpers::CH2_MOE;

impl InklingEngine {

    /// The fused multi-expert launch sequence, shared by the host-dispatch
    /// and resident-dispatch paths: gate/up had-in + gemv + had-out, situ,
    /// down had-in + gemv + had-out, weighted sum. `waits` gates the fill
    /// stream events (no-ops in resident mode, where nothing is staged).
    #[expect(clippy::too_many_arguments, reason = "one linear expert pipeline; the args are the pipeline's stages")]
    #[expect(clippy::fn_params_excessive_bools, reason = "the wait gate mirrors the fill-path mode")]
    pub(super) fn moe_fused_launch(
        sc: &Scratch,
        g0: &ExpertGeom,
        w8: &DeviceSlice,
        situ_beta: f32,
        situ_linear_beta: f32,
        stream: &CudaStream,
        ev_gu_t: &CudaEvent,
        ev_dn_t: &CudaEvent,
        ev_dn: &CudaEvent,
        ev_cd: &CudaEvent,
        waits: bool,
        record_cd: bool,
        timing: bool,
    ) -> Result<()> {
        Self::moe_launch_gate_up(sc, g0, situ_beta, situ_linear_beta, stream, ev_gu_t, waits, timing)?;
        Self::moe_launch_down(sc, g0, w8, stream, ev_dn_t, ev_dn, ev_cd, waits, record_cd, timing)
    }

    /// First half of [`Self::moe_fused_launch`]. With `waits` it reads only
    /// the gate/up pieces, so the caller may still be staging `down`; without
    /// it the fused epilogue also applies `down`'s input scales.
    #[expect(clippy::too_many_arguments, reason = "one linear expert pipeline; the args are the pipeline's stages")]
    #[expect(clippy::fn_params_excessive_bools, reason = "the wait gate mirrors the fill-path mode")]
    pub(super) fn moe_launch_gate_up(
        sc: &Scratch,
        g0: &ExpertGeom,
        situ_beta: f32,
        situ_linear_beta: f32,
        stream: &CudaStream,
        ev_gu_t: &CudaEvent,
        waits: bool,
        timing: bool,
    ) -> Result<()> {
        let (kg, ng) = (g0.gate.k, g0.gate.n);
        // SAFETY/ABI: the kernels read the u64 row pointers from this
        // device buffer; the allocation is at least 8-byte aligned
        #[expect(clippy::cast_ptr_alignment, reason = "576 B alloc holds 8-byte row pointers")]
        let base = sc.slots_dev.as_ptr().cast::<u64>();
        let rates_ptr = sc.rates_dev.as_ptr();
        let xh = sc.xh_me.as_f32();
        let t = sc.t.as_f32();
        // gate+up: 16 rows (gates 0..7, ups 8..15) in one launch per stage
        // the stream-decode core beats the ring pipeline on these
        // batched narrow shapes; `INKWELL_FUSED_RING=1` opts back out
        let use_sgemv = !inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().expert_policy.fused_ring);
        // the router segment wrote this visit's 8 expert ids to
        // route_out[8..16] on device; the patched-cubin gemv indexes its
        // descriptor tables by them
        // SAFETY: route_out holds 16 f32; the id half starts at element 8.
        let ids_dev = unsafe { sc.route_out.as_f32().add(8).cast::<i32>() };
        #[expect(clippy::cast_ptr_alignment, reason = "table allocs are 256-byte aligned")]
        let mdescs = sc.moe_descs.as_f32().cast::<u64>();
        unsafe {
            #[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "kernel launch ABI: i32/i64 dims and raw u64 row pointers")]
            {
                inkwell_inkling_moe_had_in(
                    sc.fcur_n.as_f32(), 0, base.add(16), xh, kg as i32, 16, stream.raw(),
                );
            }
        }
        // The patched-cubin gemv (master's CH2 nopless kernel) writes raw
        // gemv results into the same t-plane layout the runtime gemv uses,
        // so the de-interleaved had-out fold runs after it exactly as in
        // the fallback (with nky=1: the cubin covers the full k range in
        // one pass, single plane).
        let ch2_gu = CH2_MOE.load(std::sync::atomic::Ordering::Relaxed)
            && !inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().ch2_policy.ch2_nogu)
            && unsafe {
                inkwell_inkling_moe_gemv_ch2_gu(mdescs, ids_dev, xh, t, stream.raw()) == 1
            };
        if !ch2_gu {
            unsafe {
                #[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "kernel launch ABI: i32/i64 dims and raw u64 row pointers")]
                {
                    if use_sgemv {
                        inkwell_inkling_moe_gemv_s(
                            base, xh, t, (kg / 16) as i32, (ng / 16) as i32,
                            rates_ptr, g0.gate.nky as i32, 16, stream.raw(),
                        );
                    } else {
                        inkwell_inkling_moe_gemv(
                            base, xh, t, (kg / 16) as i32, (ng / 16) as i32,
                            rates_ptr, g0.gate.nky as i32, 16, 2, stream.raw(),
                        );
                    }
                }
            }
        }
        let nky_g = if ch2_gu { 1 } else { g0.gate.nky as i32 };
        if waits {
            unsafe {
                #[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "kernel launch ABI: i32/i64 dims and raw u64 row pointers")]
                {
                    inkwell_inkling_moe_had_out_zs(
                        t, base.add(32), sc.gu.as_f32(), 2304,
                        ng as i32, nky_g, 16, 8, stream.raw(),
                    );
                    inkwell_inkling_moe_had_out_zs(
                        t.add(8 * ng), base.add(40),
                        sc.gu.as_f32().add(1152), 2304,
                        ng as i32, nky_g, 16, 8, stream.raw(),
                    );
                }
            }
            if timing && PROF_GPU.load(std::sync::atomic::Ordering::Relaxed) {
                ev_gu_t.record(stream)?;
            }
            exl3::situ_pair(&sc.gu, None, &sc.hid, situ_beta, situ_linear_beta, 1152, 8, stream)?;
        } else {
            // Fused gate/up had_out + SiTU + down had_in: 1 launch instead of 4,
            // zero sc.gu / sc.hid global traffic.
            unsafe {
                #[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "kernel launch ABI: i32/i64 dims and raw u64 row pointers")]
                {
                    inkwell_inkling_moe_epilogue_gu_had_in(
                        t, base.add(32), base.add(40), base.add(56), xh,
                        ng as i32, nky_g, 16, 8, situ_beta, situ_linear_beta, stream.raw(),
                    );
                }
            }
            if timing && PROF_GPU.load(std::sync::atomic::Ordering::Relaxed) {
                ev_gu_t.record(stream)?;
            }
        }
        Ok(())
    }

    /// Second half of [`Self::moe_fused_launch`]: `down` and the weighted
    /// sum. With `waits`, `ev_dn` must already cover this visit's `down`
    /// copies, because waiting on an unrecorded event does not block.
    #[expect(clippy::too_many_arguments, reason = "one linear expert pipeline; the args are the pipeline's stages")]
    #[expect(clippy::fn_params_excessive_bools, reason = "the wait gate mirrors the fill-path mode")]
    pub(super) fn moe_launch_down(
        sc: &Scratch,
        g0: &ExpertGeom,
        w8: &DeviceSlice,
        stream: &CudaStream,
        ev_dn_t: &CudaEvent,
        ev_dn: &CudaEvent,
        ev_cd: &CudaEvent,
        waits: bool,
        record_cd: bool,
        timing: bool,
    ) -> Result<()> {
        let (kd, nd) = (g0.down.k, g0.down.n);
        #[expect(clippy::cast_ptr_alignment, reason = "576 B alloc holds 8-byte row pointers")]
        let base = sc.slots_dev.as_ptr().cast::<u64>();
        let rates_ptr = sc.rates_dev.as_ptr();
        let xh = sc.xh_me.as_f32();
        let t = sc.t.as_f32();
        let use_sgemv = !inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().expert_policy.fused_ring);
        // SAFETY: route_out holds 16 f32; the id half starts at element 8.
        let ids_dev = unsafe { sc.route_out.as_f32().add(8).cast::<i32>() };
        #[expect(clippy::cast_ptr_alignment, reason = "table allocs are 256-byte aligned")]
        let mdescs = sc.moe_descs.as_f32().cast::<u64>();
        if waits {
            stream.wait_event(ev_dn)?;
            unsafe {
                #[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "kernel launch ABI: i32/i64 dims and raw u64 row pointers")]
                {
                    inkwell_inkling_moe_had_in(
                        sc.hid.as_f32(), kd as i64, base.add(56), xh, kd as i32, 8, stream.raw(),
                    );
                }
            }
        }
        let ch2_dn = CH2_MOE.load(std::sync::atomic::Ordering::Relaxed)
            && !inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().ch2_policy.ch2_nodn)
            && unsafe {
                inkwell_inkling_moe_gemv_ch2_dn(mdescs, ids_dev, xh, t, stream.raw())
                    == 1
            };
        if !ch2_dn {
            unsafe {
                #[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "kernel launch ABI: i32/i64 dims and raw u64 row pointers")]
                {
                    if use_sgemv {
                        inkwell_inkling_moe_gemv_s(
                            base.add(48), xh, t, (kd / 16) as i32, (nd / 16) as i32,
                            rates_ptr.add(32), g0.down.nky as i32, 8, stream.raw(),
                        );
                    } else {
                        inkwell_inkling_moe_gemv(
                            base.add(48), xh, t, (kd / 16) as i32, (nd / 16) as i32,
                            rates_ptr.add(32), g0.down.nky as i32, 8, 1, stream.raw(),
                        );
                    }
                }
            }
        }
        // Fused down had_out + 8-expert weighted sum: 1 launch instead of 2,
        // zero sc.dn global traffic.
        unsafe {
            #[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "kernel launch ABI: i32/i64 dims and raw u64 row pointers")]
            {
                inkwell_inkling_moe_had_out_wsum(
                    t, base.add(64), w8.as_f32(), sc.moe_out.as_f32(),
                    nd as i32, g0.down.nky as i32, stream.raw(),
                );
            }
        }
        if timing && PROF_GPU.load(std::sync::atomic::Ordering::Relaxed) {
            ev_dn_t.record(stream)?;
        }
        // an event record captured into a graph cannot be waited on or
        // queried until the graph has executed; the caller records ev_cd
        // outside the capture in resident mode
        if record_cd {
            ev_cd.record(stream)?;
        }
        Ok(())
    }

    /// Drain completed route readbacks: process every pending visit whose
    /// ring event has fired, in order. Called from the visit loop (cheap
    /// polls) and once per token after the head sync (full drain, before
    /// the next token's readbacks reuse the ring slots).
    pub(super) fn drain_route_pump(&mut self) -> Result<()> {
        while let Some(&(pl, ix)) = self.route_q.front() {
            if !self.route_ev[ix].query()? {
                break;
            }
            self.route_q.pop_front();
            let pin = self.route_pin.as_f32();
            let mut rb = [0f32; 16];
            // SAFETY: the ring slot holds 64 B written by the visit's
            // readback, which the event above guarantees is complete.
            unsafe { std::ptr::copy_nonoverlapping(pin.add(ix * 16), rb.as_mut_ptr(), 16) };
            let ids: Vec<u32> = rb[8..16].iter().map(|f| f32::to_bits(*f)).collect();
            self.pump_experts(pl, &ids, ix)?;
        }
        Ok(())
    }

    /// Async expert pump. Device pager: a no-op — the resolve/stage/fill
    /// kernels own slot placement, staging and tag flips on the compute
    /// stream inside the visit graph (see `moe_forward_desc`), so the host
    /// has nothing to drain per visit. Legacy: resolve the given visit's
    /// ids in the LFU pager, queue fills on the staging stream, and rewrite
    /// the dispatch-table entries of filled (slot address) and evicted
    /// (host blob) experts. Everything is stream-ordered on the staging
    /// stream; the compute stream is never blocked. Correctness never
    /// depends on this: an unstaged expert's table entry simply still
    /// points at its zero-copy host blob.
    fn pump_experts(&mut self, layer: u32, ids: &[u32], _ring_ix: usize) -> Result<()> {
        let layer_ix = usize::try_from(layer).unwrap_or(0);
        if self.pool.uses_dev_pager() || self.pool.is_paged() {
            return Ok(());
        }
        let HostBacking::Pinned(host_blobs) = &self.pool.host else {
            return Ok(());
        };
        // resolve also refreshes the LFU state for the next visit
        let _slots = self.pool.pager.resolve(layer, ids);
        let fills = self.pool.pager.take_fills();
        let evictions = self.pool.pager.take_evictions();
        if fills.is_empty() && evictions.is_empty() {
            return Ok(());
        }
        let stride = self.pool.slot_stride;
        let cache_ptr = self.pool.cache.as_ptr() as usize;
        let h2d = self.pool.h2d.raw();
        if !fills.is_empty() {
            // a refill must not overwrite a slot a queued gemv still reads
            self.pool.h2d.wait_event(&self.pool.ev_cd)?;
            for &(_, e, s) in &fills {
                let eix = usize::try_from(e).unwrap_or(0);
                let g = &self.pool.geom[layer_ix][eix];
                let src = host_blobs[layer_ix].as_const_ptr().wrapping_add(g.host_off + g.off[0]);
                let dst = (cache_ptr + usize::try_from(s).unwrap_or(0) * stride + g.off[0]) as *mut u8;
                sys::memcpy_async(dst.cast(), src.cast(), g.down_off, sys::MEMCPY_H2D, h2d)?;
            }
            self.pool.ev_gu.record(&self.pool.h2d)?;
            for &(_, e, s) in &fills {
                let eix = usize::try_from(e).unwrap_or(0);
                let g = &self.pool.geom[layer_ix][eix];
                let src = host_blobs[layer_ix].as_const_ptr().wrapping_add(g.host_off + g.off[6]);
                let dst = (cache_ptr + usize::try_from(s).unwrap_or(0) * stride + g.off[6]) as *mut u8;
                sys::memcpy_async(dst.cast(), src.cast(), g.bytes - g.down_off, sys::MEMCPY_H2D, h2d)?;
                self.pool.staged_bytes += u64::try_from(g.bytes).unwrap_or(0);
            }
            self.pool.ev_dn.record(&self.pool.h2d)?;
        }
        // descriptor entry updates: 9 u64 per expert, bump-allocated in the
        // pinned ring and copied H2D behind the fills (same stream order)
        let n_entries = fills.len() + evictions.len();
        if n_entries > 0 {
            let bytes = n_entries * 9 * 8;
            if self.pool.desc_off + bytes > self.pool.desc_pin.len() {
                // the pinned ring wraps: the compute stream may still hold
                // pending table updates reading the old region, so drain it
                // before the host rewrites the space
                self.stream.synchronize()?;
                self.pool.h2d.synchronize()?;
                self.pool.desc_off = 0;
            }
            let base = self.pool.desc_pin.as_ptr();
            let mut off = self.pool.desc_off;
            let mut updates: Vec<(usize, [u64; 9])> = Vec::with_capacity(n_entries);
            for &(_, e, s) in &fills {
                let eix = usize::try_from(e).unwrap_or(0);
                let g = &self.pool.geom[layer_ix][eix];
                let eb = cache_ptr + usize::try_from(s).unwrap_or(0) * stride;
                let mut row = [0u64; 9];
                for (k, slot) in row.iter_mut().enumerate() {
                    *slot = (eb + g.off[k]) as u64;
                }
                updates.push(((layer_ix * 128 + eix) * 9, row));
            }
            for &(el, ee) in &evictions {
                let eix = usize::try_from(ee).unwrap_or(0);
                let lix = usize::try_from(el).unwrap_or(0);
                let g = &self.pool.geom[lix][eix];
                let eb = host_blobs[lix].as_ptr() as usize + g.host_off;
                let mut row = [0u64; 9];
                for (k, slot) in row.iter_mut().enumerate() {
                    *slot = (eb + g.off[k]) as u64;
                }
                updates.push(((lix * 128 + eix) * 9, row));
            }
            for (dest_idx, row) in &updates {
                // SAFETY: the pinned ring has room for `bytes` (checked above)
                // and each write stays within the bumped region.
                unsafe {
                    base.add(off)
                        .copy_from_nonoverlapping(row.as_ptr().cast::<u8>(), 9 * 8);
                }
                // the table updates ride the COMPUTE stream, not the staging
                // stream: a graph queued behind them then sees either the
                // whole old entry or the whole new one. On the staging stream
                // an update could tear mid-entry while a queued graph's
                // gather reads the table, and a torn eviction entry points
                // some rows at a slot already refilled with another expert's
                // weights.
                sys::memcpy_async(
                    self.pool.desc_rows.as_ptr().wrapping_add(dest_idx * 8).cast(),
                    unsafe { base.add(off) }.cast(),
                    9 * 8,
                    sys::MEMCPY_H2D,
                    self.stream.raw(),
                )?;
                off += 9 * 8;
            }
            self.pool.desc_off = off;
        }
        Ok(())
    }
}
