//! Layer-major multi-chunk macro-block prefill for Inkling-2-Mini.
//!
//! Processes up to `M` chunks (`M <= INKWELL_INK_PREFILL_MACRO`, bounded by
//! host RAM headroom) visit-by-visit so every cold expert in layer `L` is read
//! from SSD/RAM and sent over `PCIe` at most once across all `M` chunks.
//! Phase A/B/C reuse the exact same GPU kernels as `prefill_slice` for
//! bit-exact FP32 parity with `M = 1`.

use std::time::Instant;

use inkwell_core::{Error, Result};
use inkwell_cuda::{sys, DeviceSlice};

use super::chunk::{cp_add, i32_of, moe_nc, slab, ChunkScratch, PoolCache, BANK_SLOTS, CS, EMB, MOE_STAGE_SLOTS};
use super::chunk_macro_dp4a::{
    moe_vram_slabs, partition_wave_dp4a, pf_moe_dp4a_active, row_kernels_ready, HotFiller,
    MAX_VRAM_MOE_SLABS,
};
use super::chunk_macro_io::{
    choose_macro_chunks, d2h_f32_chunked, h2d_f32_chunked, needed_bank_slots, vram_sets,
    MacroChunkState,
};
use super::chunk_macro_vram::{macro_vram_act_enabled, MacroVramAct};
use super::chunk_moe::group_router_ids;
use super::chunk_visit::VisitPlan;
use super::ffi::inkwell_prefill_wsum_pairs;
use super::InklingEngine;
use crate::loopcd::Mode as LoopCdMode;

impl InklingEngine {
    /// Dispatch `ids` across macro-blocks of up to `M` chunks (`M = 1` falls
    /// straight through to `prefill_slice`).
    pub(super) fn prefill_chunked_dispatch(
        &mut self,
        ch: &mut ChunkScratch,
        ids: &[u32],
        cache: &mut PoolCache,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<()> {
        let chunk_size = ch.c;
        let limit = self.max_ctx.min(self.cfg.ctx_train as usize);
        let cfg = inkwell_core::runtime_config::RuntimeConfig::global().ok();
        let macro_cap = cfg.map_or(1, |c| c.inkling().prefill_macro);
        let reserve = cfg.map_or(3072, |c| c.resources().host_ram_reserve_mib).saturating_mul(1 << 20);
        let hidden_loopcd = self.loopcd.as_ref().is_some_and(|s| s.cfg.mode == LoopCdMode::Hidden);
        let mut off = 0usize;
        while off < ids.len() {
            self.check_prefill_cancelled(cancelled)?;
            let room = limit.saturating_sub(self.pos as usize);
            if room == 0 {
                return Err(Error::Invalid("context exhausted".into()));
            }
            let rem = &ids[off..];
            let take = rem.len().min(room);
            let hit_limit = take < rem.len();
            let usable = &rem[..take];
            let m = choose_macro_chunks(
                usable.len(), chunk_size, macro_cap,
                crate::smart_mem::available_bytes(),
                self.pool.smart_reclaimable_bytes(),
                reserve, hidden_loopcd, self.mtp.is_some(),
            );
            let block_len = (m * chunk_size).min(usable.len());
            if cfg.is_some_and(|c| c.inkling().profiler_policy.host_prof) {
                eprintln!("macro_m={m} macro_chunks={}", block_len.div_ceil(chunk_size));
            }
            if m > 1 {
                self.prefill_macro_block(ch, &usable[..block_len], cache, cancelled)?;
            } else {
                self.prefill_slice(ch, &usable[..block_len], cache)?;
            }
            off += block_len;
            if hit_limit && block_len == take {
                return Err(Error::Invalid("context exhausted".into()));
            }
        }
        Ok(())
    }

    #[expect(clippy::too_many_arguments, reason = "per-visit Phase A state across chunks")]
    fn macro_phase_a(
        &mut self,
        ch: &mut ChunkScratch,
        states: &mut [MacroChunkState],
        v: usize,
        layer: u32,
        pass: u32,
        plan: &VisitPlan,
        swa_base_start: usize,
        tap_buf: Option<DeviceSlice>,
        vram_act: &MacroVramAct,
    ) -> Result<usize> {
        let layer_ix = layer as usize;
        let is_swa = !self.cfg.is_full_attn(layer);
        let msgs = pass >= 2;
        let need_bank = needed_bank_slots(layer_ix, msgs, plan);
        let tap_ix = tap_buf.and(match v { 5 => Some(0usize), 23 => Some(1), 41 => Some(2), _ => None });
        let mut swa_base_v = swa_base_start;
        let sets = vram_sets(states.len());
        let batch = self.route_batch(sets && tap_ix.is_none(), states.len(), ch.c);
        for (ix, st) in states.iter_mut().enumerate() {
            let c = st.c;
            let swa_row0_i = if is_swa { i32_of(self.shift_swa_visit(v, &mut swa_base_v, st.pos0, c)?)? } else { 0 };
            if sets {
                ch.select_set(ix);
            } else {
                self.upload_visit_state(ch, st, ix, Some(vram_act), &need_bank, plan, msgs, is_swa)?;
            }
            let tap_dst = tap_ix.and(tap_buf).map(|b| slab(&b, 0, c * EMB));
            self.visit_pre_moe(ch, v, layer, pass, i32_of(st.pos0)?, swa_row0_i, c, plan, tap_dst)?;
            if !sets {
                self.download_visit_state(ch, st, ix, Some(vram_act), plan)?;
            }
            if let (Some(ti), Some(buf)) = (tap_ix, tap_buf) {
                st.taps[ti].resize(c * EMB, 0.0);
                let src = slab(&buf, 0, c * EMB);
                d2h_f32_chunked(&mut self.down, &self.stream, &src, &mut st.taps[ti])?;
            }
            self.fetch_route_out(ch, st, ix, batch.as_ref())?;
        }
        self.finish_route_out(batch.as_ref(), states, ch.c)?;
        Ok(swa_base_v)
    }

    #[expect(clippy::too_many_arguments, reason = "per-visit Phase B MoE dispatch")]
    fn macro_phase_b(
        &mut self,
        ch: &mut ChunkScratch,
        states: &mut [MacroChunkState],
        layer_ix: usize,
        next_layer: Option<usize>,
        is_last_layer_visit: bool,
        cache: &mut PoolCache,
        vram_act: &MacroVramAct,
    ) -> Result<Option<Vec<DeviceSlice>>> {
        let t1 = Instant::now();
        let mut all_groups = Vec::with_capacity(states.len());
        let mut pair_counts = [0usize; 128];
        for st in states.iter_mut() {
            st.moe_init = false;
            if st.c * 8 > ch.max_rows {
                return Err(Error::Invalid("MoE row count exceeds chunk scratch".into()));
            }
            let (groups, pc) = group_router_ids(&st.route_out, st.c)?;
            for e in 0..128 {
                pair_counts[e] += pc[e];
            }
            all_groups.push(groups);
        }
        // In paged macro-block prefill, promote VRAM slots only on each layer's
        // final visit so mid-prompt passes do not churn 600-1900 MiB/chunk.
        // Phase A drained the compute stream, so no kernel still reads a slot
        // the copy stream overwrites here.
        let promoted = if !self.pool.is_paged() || is_last_layer_visit {
            let h2d = self.pool.h2d.raw();
            cache.plan_layer(&mut self.pool, h2d, layer_ix, &pair_counts)?
        } else {
            cache.account_layer(layer_ix, &pair_counts);
            Vec::new()
        };
        if !promoted.is_empty() {
            self.chunk_ev_copy[1].record(&self.pool.h2d)?;
        }
        let use_vram_slabs = states.len() <= MAX_VRAM_MOE_SLABS;
        let use_dp4a = use_vram_slabs && pf_moe_dp4a_active();
        let vram_slabs = if use_vram_slabs { moe_vram_slabs(ch, states.len()) } else { Vec::new() };
        let slab_ptrs: Vec<u64> = vram_slabs.iter().map(|s| s.as_const_ptr() as u64).collect();
        for (st, sl) in states.iter().zip(vram_slabs.iter()) {
            sys::memset_async(sl.as_ptr().cast(), 0, st.c * EMB * 4, self.stream.raw())?;
        }
        let mut up_used = 0usize;
        let total_slots = MOE_STAGE_SLOTS.min(ch.stage_slots);
        let per_buf = (total_slots / 2).max(1);
        let stride_l = self.pool.strides[layer_ix];
        let buf_bytes = ch.stage_buf_bytes;
        let cache_base = self.pool.cache.as_ptr();
        let mut bases = [0usize; 128];
        // Heaviest experts first: the one-time kernel probe needs a tall one,
        // and the last staged wave, which no transfer overlaps, is the lightest.
        let mut active: Vec<usize> = (0..128).filter(|&e| pair_counts[e] > 0).collect();
        active.sort_by_key(|&e| (std::cmp::Reverse(pair_counts[e]), e));
        let (mut hot, mut fresh, mut cold) = (Vec::new(), Vec::new(), Vec::new());
        for e in active {
            let Some(local) = cache.map[layer_ix][e] else {
                cold.push(e);
                continue;
            };
            // SAFETY: local slot lies inside the pool cache allocation.
            bases[e] = unsafe { cache_base.add(cache.slot_off(layer_ix, local)) } as usize;
            if use_dp4a && promoted.contains(&e) { fresh.push(e); } else { hot.push(e); }
        }
        CS[4].fetch_add((hot.len() + fresh.len()) as u64, std::sync::atomic::Ordering::Relaxed);
        CS[5].fetch_add(cold.len() as u64, std::sync::atomic::Ordering::Relaxed);
        let cold_waves: Vec<Vec<usize>> = cold.chunks(per_buf).map(<[usize]>::to_vec).collect();
        self.prefetch_next_layer_experts(layer_ix, next_layer);
        if let Some(w0) = cold_waves.first() {
            self.prefetch_wave(ch, layer_ix, w0, 0, stride_l, cache)?;
            self.chunk_ev_copy[0].record(&self.pool.h2d)?;
        }
        let steps = cold_waves.len() + usize::from(!fresh.is_empty());
        let mut filler = HotFiller::new(hot, &pair_counts, steps, use_dp4a);
        if !promoted.is_empty() {
            if use_dp4a {
                let lead = filler.before_step(&fresh, &pair_counts);
                self.dispatch_macro_wave(ch, layer_ix, &lead, &bases, &pair_counts, states, &all_groups, &vram_slabs, &slab_ptrs, use_dp4a, &mut up_used, vram_act)?;
            }
            // Waits for the promotions only: the loop records this event again
            // for the second staged wave, which does not move this wait.
            self.stream.wait_event(&self.chunk_ev_copy[1])?;
            self.dispatch_macro_wave(ch, layer_ix, &fresh, &bases, &pair_counts, states, &all_groups, &vram_slabs, &slab_ptrs, use_dp4a, &mut up_used, vram_act)?;
        }
        for (ci, wave) in cold_waves.iter().enumerate() {
            let b = ci % 2;
            if let Some(next) = cold_waves.get(ci + 1) {
                let nb = (ci + 1) % 2;
                if ci + 1 >= 2 {
                    self.pool.h2d.wait_event(&self.chunk_ev_done[nb])?;
                }
                self.prefetch_wave(ch, layer_ix, next, nb, stride_l, cache)?;
                self.chunk_ev_copy[nb].record(&self.pool.h2d)?;
            }
            let lead = filler.before_step(wave, &pair_counts);
            self.dispatch_macro_wave(ch, layer_ix, &lead, &bases, &pair_counts, states, &all_groups, &vram_slabs, &slab_ptrs, use_dp4a, &mut up_used, vram_act)?;
            self.stream.wait_event(&self.chunk_ev_copy[b])?;
            let stage_ptr = ch.stage.as_ref().expect("stage").as_ptr();
            for (j, &e) in wave.iter().enumerate() {
                // SAFETY: j < per_buf and buffer is buf_bytes large.
                bases[e] = unsafe { stage_ptr.add(b * buf_bytes + j * stride_l) } as usize;
            }
            self.dispatch_macro_wave(ch, layer_ix, wave, &bases, &pair_counts, states, &all_groups, &vram_slabs, &slab_ptrs, use_dp4a, &mut up_used, vram_act)?;
            self.chunk_ev_done[b].record(&self.stream)?;
        }
        self.dispatch_macro_wave(ch, layer_ix, filler.rest(), &bases, &pair_counts, states, &all_groups, &vram_slabs, &slab_ptrs, use_dp4a, &mut up_used, vram_act)?;
        cp_add(3, t1);
        if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().profiler_policy.host_prof) {
            let ts = Instant::now();
            self.stream.synchronize()?;
            cp_add(5, ts);
        }
        Ok(use_vram_slabs.then_some(vram_slabs))
    }

    #[expect(clippy::too_many_arguments, reason = "dispatches wave across dp4a and FP32 fallback paths")]
    fn dispatch_macro_wave(
        &mut self,
        ch: &mut ChunkScratch,
        layer_ix: usize,
        wave: &[usize],
        bases: &[usize; 128],
        pair_counts: &[usize; 128],
        states: &mut [MacroChunkState],
        all_groups: &[Vec<Vec<usize>>],
        vram_slabs: &[DeviceSlice],
        slab_ptrs: &[u64],
        use_dp4a: bool,
        up_used: &mut usize,
        vram_act: &MacroVramAct,
    ) -> Result<()> {
        if wave.is_empty() {
            return Ok(());
        }
        if vram_slabs.is_empty() {
            return self.run_wave_across_chunks(ch, layer_ix, wave, bases, states, all_groups, vram_act);
        }
        let (dp4a_e, fp32_e) = partition_wave_dp4a(wave, pair_counts, use_dp4a);
        // Experts run one by one until the fused GEMM has proved itself on this
        // device; from then on the rest of every wave goes out as row tables,
        // short experts included. Waves are sorted by row count, so the wave
        // that holds the probe adds its experts in the same order as later ones.
        let mut rest = dp4a_e.as_slice();
        while let (false, Some((&e, tail))) = (row_kernels_ready(), rest.split_first()) {
            self.run_dp4a_expert_to_slabs(ch, layer_ix, e, bases[e], states, all_groups, slab_ptrs, up_used, Some(vram_act))?;
            rest = tail;
        }
        if use_dp4a && row_kernels_ready() {
            let rows_e = [rest, fp32_e.as_slice()].concat();
            return self.run_rows_wave_to_slabs(ch, layer_ix, &rows_e, bases, states, all_groups, slab_ptrs, up_used, Some(vram_act));
        }
        if !fp32_e.is_empty() {
            self.run_fp32_wave_to_slabs(ch, layer_ix, &fp32_e, bases, states, all_groups, vram_slabs, up_used, Some(vram_act))?;
        }
        Ok(())
    }

    #[expect(clippy::too_many_arguments, reason = "host fallback wave across >16 chunks")]
    fn run_wave_across_chunks(
        &mut self,
        ch: &mut ChunkScratch,
        layer_ix: usize,
        wave: &[usize],
        bases: &[usize; 128],
        states: &mut [MacroChunkState],
        all_groups: &[Vec<Vec<usize>>],
        vram_act: &MacroVramAct,
    ) -> Result<()> {
        for (m, (st, groups)) in states.iter_mut().zip(all_groups.iter()).enumerate() {
            let wave_m: Vec<usize> = wave.iter().copied().filter(|&e| !groups[e].is_empty()).collect();
            if wave_m.is_empty() { continue; }
            let c = st.c;
            if let Some(src) = vram_act.fcur_n_slice(m) {
                let dst = ch.fcur_n;
                self.d2d(&dst, &src, c * EMB)?;
            } else {
                h2d_f32_chunked(&mut self.up, &self.stream, &ch.fcur_n, &st.fcur_n)?;
            }
            self.launch_moe_wave(ch, layer_ix, &wave_m, bases, groups, moe_nc(c))?;
            if st.moe_init {
                h2d_f32_chunked(&mut self.up, &self.stream, &ch.moe_out, &st.moe_out)?;
            } else {
                sys::memset_async(ch.moe_out.as_ptr().cast(), 0, c * EMB * 4, self.stream.raw())?;
            }
            let mut mask = vec![0u8; c * 8];
            for &e in &wave_m {
                for &p in &groups[e] {
                    mask[p] = 1;
                }
            }
            h2d_f32_chunked(&mut self.up, &self.stream, &ch.route_out, &st.route_out)?;
            Self::h2d(&mut self.up, &self.stream, &[(ch.logits.range(0, mask.len()), mask)])?;
            // SAFETY: ch.dn_all holds active wave rows, ch.route_out holds c*16 f32,
            // ch.logits holds c*8 mask bytes, and ch.moe_out holds c*EMB f32.
            unsafe {
                inkwell_prefill_wsum_pairs(
                    ch.dn_all.as_f32(),
                    ch.route_out.as_f32(),
                    ch.logits.as_const_ptr(),
                    ch.moe_out.as_f32(),
                    i32_of(c)?,
                    i32_of(EMB)?,
                    self.stream.raw(),
                );
            }
            st.moe_out.resize(c * EMB, 0.0);
            d2h_f32_chunked(&mut self.down, &self.stream, &ch.moe_out, &mut st.moe_out)?;
            st.moe_init = true;
            self.up.ring.reset();
        }
        Ok(())
    }

    #[expect(clippy::too_many_arguments, reason = "per-visit Phase C post-MoE state")]
    fn macro_phase_c(
        &mut self,
        ch: &mut ChunkScratch,
        states: &mut [MacroChunkState],
        v: usize,
        layer: u32,
        pass: u32,
        loopcd: Option<(LoopCdMode, u32, f32)>,
        need_cur_back: bool,
        vram_slabs: Option<&[DeviceSlice]>,
        vram_act: &MacroVramAct,
    ) -> Result<()> {
        let is_hidden_boundary = pass > 0 && layer + 1 == self.cfg.loop_end;
        let save_snap = is_hidden_boundary && matches!(loopcd, Some((LoopCdMode::Hidden, r, _)) if pass == r + 1);
        let apply_snap = is_hidden_boundary && matches!(loopcd, Some((LoopCdMode::Hidden, r, _)) if pass == self.cfg.n_loop && pass != r + 1);
        let sets = vram_sets(states.len());
        let mut need_sync = sets;
        for (m, st) in states.iter_mut().enumerate() {
            let c = st.c;
            if sets {
                ch.select_set(m);
            }
            if let Some(slabs) = vram_slabs {
                let moe_out = ch.moe_out;
                self.d2d(&moe_out, &slabs[m], c * EMB)?;
            } else if st.moe_init {
                h2d_f32_chunked(&mut self.up, &self.stream, &ch.moe_out, &st.moe_out)?;
            } else {
                sys::memset_async(ch.moe_out.as_ptr().cast(), 0, c * EMB * 4, self.stream.raw())?;
            }
            if sets {
                // `cur` and the LoopCD snapshot never left the selected set.
                self.visit_post_moe(ch, v, layer, pass, c, loopcd)?;
                continue;
            }
            let cur_pin = vram_act.cur_slice(m);
            if let Some(src) = cur_pin {
                let dst = ch.cur;
                self.d2d(&dst, &src, c * EMB)?;
            } else {
                h2d_f32_chunked(&mut self.up, &self.stream, &ch.cur, &st.cur)?;
            }
            if apply_snap && !st.loopcd_snap.is_empty() {
                let snap = ch.loopcd_snap.ok_or_else(|| Error::Invalid("chunk LoopCD snapshot missing".into()))?;
                h2d_f32_chunked(&mut self.up, &self.stream, &snap, &st.loopcd_snap)?;
            }
            self.visit_post_moe(ch, v, layer, pass, c, loopcd)?;
            if save_snap {
                let snap = ch.loopcd_snap.ok_or_else(|| Error::Invalid("chunk LoopCD snapshot missing".into()))?;
                st.loopcd_snap.resize(c * EMB, 0.0);
                d2h_f32_chunked(&mut self.down, &self.stream, &snap, &mut st.loopcd_snap)?;
            }
            if let Some(dst) = cur_pin {
                if need_cur_back { let src = ch.cur; self.d2d(&dst, &src, c * EMB)?; }
                need_sync = true;
            } else {
                if need_cur_back { d2h_f32_chunked(&mut self.down, &self.stream, &ch.cur, &mut st.cur)?; } else { self.stream.synchronize()?; }
                self.up.ring.reset();
                self.down.reset();
            }
        }
        if need_sync {
            self.stream.synchronize()?;
            self.up.ring.reset();
            self.down.reset();
        }
        Ok(())
    }

    pub(super) fn prefill_macro_block(
        &mut self,
        ch: &mut ChunkScratch,
        ids: &[u32],
        cache: &mut PoolCache,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<()> {
        let pos_start = self.pos;
        let swa_base_start = self.swa_base;
        let chunk_lens: Vec<usize> = ids.chunks(ch.c).map(<[u32]>::len).collect();
        let vram_act = MacroVramAct::allocate(ch, &chunk_lens, macro_vram_act_enabled());
        let mut states = self.init_macro_states(ch.c, ids, pos_start, vram_act.plan.fcur_n_pinned)?;
        let sets = vram_sets(states.len());
        if sets {
            for (ix, st) in states.iter().enumerate() {
                ch.select_set(ix);
                h2d_f32_chunked(&mut self.up, &self.stream, &ch.tau, &st.taus)?;
                h2d_f32_chunked(&mut self.up, &self.stream, &ch.cur, &st.cur)?;
            }
        } else {
            self.init_macro_vram_cur(&mut states, &vram_act)?;
        }
        self.block_slots.clear();
        self.prelude_slots.clear();
        self.bank_slots.clear();
        self.bank_out_ix = 0;
        self.bank_out_active = None;
        self.bank_next = 0;
        let mut loop_entered = false;
        let visits = self.visits.clone();
        let loopcd = self.loopcd.as_ref().map(|s| (s.cfg.mode, s.cfg.reference, s.cfg.omega));
        let mut tap_alloc = super::scratch::OwnedAllocs::new();
        let tap_buf = if self.mtp.is_some() { Some(tap_alloc.alloc_f32(ch.c * EMB)?) } else { None };
        let mut swa_base_final = swa_base_start;
        let run_res = (|| -> Result<()> {
            for (v, &(layer, pass)) in visits.iter().enumerate() {
                self.check_prefill_cancelled(cancelled)?;
                let plan = self.step_visit_plan(layer, pass, &mut loop_entered)?;
                let swa_base_v = self.macro_phase_a(ch, &mut states, v, layer, pass, &plan, swa_base_start, tap_buf, &vram_act)?;
                if !self.cfg.is_full_attn(layer) { swa_base_final = swa_base_v; }
                let next_layer = visits.get(v + 1).map(|&(l, _)| l as usize);
                let is_last_layer_visit = !visits[v + 1..].iter().any(|&(l, _)| l == layer);
                let vram_slabs = self.macro_phase_b(ch, &mut states, layer as usize, next_layer, is_last_layer_visit, cache, &vram_act)?;
                let need_cur_back = v + 1 < visits.len() || self.mtp.is_some();
                self.macro_phase_c(ch, &mut states, v, layer, pass, loopcd, need_cur_back, vram_slabs.as_deref(), &vram_act)?;
            }
            if self.mtp.is_some() {
                let final_slots = self.block_slots.clone();
                let tc_full = tap_alloc.alloc_f32(4 * ch.c * EMB)?;
                for (ix, st) in states.iter().enumerate() {
                    let (c, tc) = (st.c, slab(&tc_full, 0, 4 * st.c * EMB));
                    for ti in 0..3 { h2d_f32_chunked(&mut self.up, &self.stream, &slab(&tc, ti * c * EMB, c * EMB), &st.taps[ti])?; }
                    if sets { ch.select_set(ix); } else {
                        for &s in &final_slots {
                            if s < BANK_SLOTS && !st.bank[s].is_empty() { h2d_f32_chunked(&mut self.up, &self.stream, &slab(&ch.bank, s * c * EMB, c * EMB), &st.bank[s])?; }
                        }
                        if let Some(src) = vram_act.cur_slice(ix) { let dst = ch.cur; self.d2d(&dst, &src, c * EMB)?; } else { h2d_f32_chunked(&mut self.up, &self.stream, &ch.cur, &st.cur)?; }
                    }
                    self.finalize_mtp_tap(ch, &tc, &final_slots, c)?;
                    self.up.ring.reset();
                    self.down.reset();
                }
            }
            Ok(())
        })();
        let ts = Instant::now();
        let sync_res = self.stream.synchronize();
        cp_add(4, ts);
        drop(tap_alloc);
        drop(vram_act);
        run_res?;
        sync_res?;
        self.swa_base = swa_base_final;
        self.pos = pos_start + u32::try_from(ids.len()).map_err(|_| Error::Invalid("macro length overflow".into()))?;
        self.up.ring.reset();
        self.down.reset();
        Ok(())
    }
}
