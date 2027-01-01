//! Fixed-order macro-block `MoE` waves.
//!
//! Experts are dispatched in ascending expert index in fixed-size waves that
//! fit one staging buffer. Residency only chooses whether an expert points at
//! its resident cache slot or a staged slot, never its accumulation order, so
//! identical prompts produce bit-identical logits regardless of cache state.

use std::time::Instant;

use inkwell_core::{Error, Result};
use inkwell_cuda::{sys, DeviceSlice};

use super::super::chunk::{cp_add, ChunkScratch, PoolCache, CS, EMB, MOE_STAGE_SLOTS};
use super::super::chunk_macro_dp4a::{moe_vram_slabs, pf_moe_dp4a_active, MAX_VRAM_MOE_SLABS};
use super::super::chunk_macro_io::MacroChunkState;
use super::super::chunk_macro_vram::MacroVramAct;
use super::super::chunk_moe::group_router_ids;
use super::super::InklingEngine;

impl InklingEngine {
    #[expect(clippy::too_many_arguments, reason = "per-visit Phase B MoE dispatch")]
    pub(super) fn macro_phase_b(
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
        let active: Vec<usize> = (0..128).filter(|&e| pair_counts[e] > 0).collect();
        let mut waves: Vec<Vec<usize>> = Vec::new();
        let mut cold_waves: Vec<Vec<usize>> = Vec::new();
        let mut cold_count = 0usize;
        for chunk in active.chunks(per_buf) {
            let mut cold = Vec::new();
            for &e in chunk {
                if let Some(off) = cache.expert_off(layer_ix, e) {
                    // SAFETY: `off` lies inside the pool cache allocation.
                    bases[e] = unsafe { cache_base.add(off) } as usize;
                } else {
                    cold.push(e);
                    cold_count += 1;
                }
            }
            waves.push(chunk.to_vec());
            cold_waves.push(cold);
        }
        CS[4].fetch_add((active.len() - cold_count) as u64, std::sync::atomic::Ordering::Relaxed);
        CS[5].fetch_add(cold_count as u64, std::sync::atomic::Ordering::Relaxed);
        if !promoted.is_empty() {
            self.chunk_ev_copy[1].record(&self.pool.h2d)?;
            self.stream.wait_event(&self.chunk_ev_copy[1])?;
        }
        self.prefetch_next_layer_experts(layer_ix, next_layer);
        if cold_waves.first().is_some_and(|w| !w.is_empty()) {
            self.prefetch_wave(ch, layer_ix, &cold_waves[0], 0, stride_l, cache)?;
            self.chunk_ev_copy[0].record(&self.pool.h2d)?;
        }
        for (wi, wave) in waves.iter().enumerate() {
            let b = wi % 2;
            if !cold_waves[wi].is_empty() {
                self.stream.wait_event(&self.chunk_ev_copy[b])?;
                let stage = ch.stage.as_ref().ok_or_else(|| Error::Invalid("stage missing".into()))?;
                for (j, &e) in cold_waves[wi].iter().enumerate() {
                    // SAFETY: j < per_buf and the buffer is buf_bytes large.
                    bases[e] = unsafe { stage.as_ptr().add(b * buf_bytes + j * stride_l) } as usize;
                }
            }
            self.dispatch_macro_wave(
                ch, layer_ix, wave, &bases, &pair_counts, states, &all_groups,
                &vram_slabs, &slab_ptrs, use_dp4a, &mut up_used, vram_act,
            )?;
            self.chunk_ev_done[b].record(&self.stream)?;
            if let Some(next) = cold_waves.get(wi + 1).filter(|w| !w.is_empty()) {
                let nb = (wi + 1) % 2;
                if wi + 1 >= 2 {
                    self.pool.h2d.wait_event(&self.chunk_ev_done[nb])?;
                }
                self.prefetch_wave(ch, layer_ix, next, nb, stride_l, cache)?;
                self.chunk_ev_copy[nb].record(&self.pool.h2d)?;
            }
        }
        cp_add(3, t1);
        if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().profiler_policy.host_prof) {
            let ts = Instant::now();
            self.stream.synchronize()?;
            cp_add(5, ts);
        }
        Ok(use_vram_slabs.then_some(vram_slabs))
    }
}
