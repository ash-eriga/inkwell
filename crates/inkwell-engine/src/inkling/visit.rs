use inkwell_core::Result;
use inkwell_cuda::{inkling as ink, kernels, sys, DeviceSlice};
use super::InklingEngine;
use super::weights::erng;
use super::staging::{ST_TAU, ST_NKV, ST_ARG, ST_KVOFF, ST_MIX, ST_MIX_SLICE};
use super::scratch::swa_window_start;
use super::swa::swa_ring_row;
use super::helpers::FUSED_MOE;
use super::profile::PROF_GPU;

impl InklingEngine {

    /// Router segment: device FFN norm -> fused gate GEMV + top-8 router ->
    /// optional staged weights|ids readback (skipped under device pager).
    pub(super) fn seg_route_build(&mut self, layer_ix: usize, k: usize, wscale: f32, ring_ix: usize, need_d2h: bool) -> Result<()> {
        let stream = &self.stream;
        let (fn_off, _) = self.ws.g_ffn_norm(layer_ix);
        kernels::rmsnorm_f32(
            &self.sc.fcur,
            &erng(&self.ws.glue_dev, fn_off, 2304),
            &self.sc.fcur_n,
            1,
            2304,
            1e-6,
            stream,
        )?;
        ink::gate_router_fused(
            &self.ws.glue[layer_ix].gate_inp.dev,
            &self.sc.fcur_n,
            &self.ws.glue[layer_ix].gate_bias_dev,
            &self.sc.route_out,
            128,
            1152,
            k,
            wscale,
            6.103_515_6e-5,
            stream,
        )?;
        // into the visit's readback ring slot; the slot index is a function
        // of the visit index, so it stays stable across graph replays.
        // Skip when token_mode or device pager is active: neither reads the
        // ring, and 48 D2H nodes would add PCIe traffic per token.
        if !self.token_mode && need_d2h {
            sys::memcpy_async(
                self.route_pin.as_ptr().wrapping_add(ring_ix * 64).cast(),
                self.sc.route_out.as_const_ptr().cast(),
                64,
                sys::MEMCPY_D2H,
                stream.raw(),
            )?;
        }
        Ok(())
    }

    /// Head segment: device head input -> unembed -> softcap -> device argmax
    /// -> staged id|value readback.
    pub(super) fn seg_head_build(&mut self, k_log: usize) -> Result<()> {
        self.head_unembed()?;
        let stream = &self.stream;
        ink::softcap(&self.sc.logits, 201_088, self.cfg.softcap, stream)?;
        self.stage_argmax(k_log)
    }

    pub(super) fn stage_argmax(&self, k_log: usize) -> Result<()> {
        let stream = &self.stream;
        kernels::argmax_f32(&self.sc.logits, &self.sc.arg_id, &self.sc.arg_val, k_log, 1, stream)?;
        sys::memcpy_async(
            self.stage.dst(ST_ARG).cast(),
            self.sc.arg_id.as_const_ptr().cast(),
            4,
            sys::MEMCPY_D2H,
            stream.raw(),
        )?;
        Ok(())
    }

    // -- per-visit forward ---------------------------------------------------

    /// One layer visit. `msgs` is present on loop passes > 0.
    ///
    /// # Errors
    /// CUDA failures or a corrupted scratch layout.
    #[expect(clippy::fn_params_excessive_bools, reason = "the visit flags mirror the visit table")]
    pub(super) fn visit(&mut self, layer: u32, kv_slot: usize, conv_slot: usize, msgs: bool) -> Result<()> {
        self.visit_inner(layer, kv_slot, conv_slot, msgs)
    }

    /// Device rows mixed by the residual-stack softmax mix: the pushed
    /// block ring slots plus the live residual.
    pub(super) fn mix_rows(&self) -> Vec<*const f32> {
        let mut rows: Vec<*const f32> = self
            .block_slots
            .iter()
            .map(|&s| unsafe { self.sc.bank.as_f32().add(s * 2304).cast_const() })
            .collect();
        rows.push(self.sc.cur.as_f32());
        rows
    }

    /// One device-to-device copy queued on the compute stream.
    pub(super) fn d2d(&self, dst: &DeviceSlice, src: &DeviceSlice, n: usize) -> Result<()> {
        // SAFETY: both slices are live device buffers of at least n f32; the
        // memcpy itself is memory-safe on live device allocations.
        sys::memcpy_async(
            dst.as_ptr().cast(),
            src.as_const_ptr().cast(),
            n * 4,
            sys::MEMCPY_D2D,
            self.stream.raw(),
        )
    }

    #[expect(clippy::fn_params_excessive_bools, reason = "the visit flags mirror the visit table")]
    fn visit_inner(&mut self, layer: u32, kv_slot: usize, conv_slot: usize, msgs: bool) -> Result<()> {
        let layer_ix = usize::try_from(layer).unwrap_or(0);
        let is_swa = !self.cfg.is_full_attn(layer);
        let pos = self.pos;
        let n_kv: usize = if is_swa {
            ((pos as usize) + 1).min(self.cfg.swa as usize)
        } else {
            pos as usize + 1
        };
        if !self.token_mode {
            // token mode stages these into the visit's own slice before the
            // token graph launches (stage_visit_scalars); the shared slots
            // would race across the token graph's queued scalar nodes
            if !is_swa {
                #[expect(clippy::cast_precision_loss, reason = "positions stay below 2^24, exact in f32")]
                let p = pos.max(8192) as f32;
                let tau = 1.0 + 0.1 * (p / 8192.0).ln();
                self.stage.write_f32(ST_TAU, &[tau]);
            }
            self.stage.write_u32(ST_NKV, u32::try_from(n_kv).unwrap_or(u32::MAX));
            if is_swa {
                let row0 = swa_ring_row(swa_window_start(pos as usize, n_kv), self.kv_cap[kv_slot]);
                self.stage.write_u32(ST_KVOFF, u32::try_from(row0).unwrap_or(u32::MAX));
            }
        }
        // boundary layers push the pre-attention residual onto the block
        // ring; the device copy is the visit body's first op (before the
        // attention overwrites the residual), while the host bookkeeping and
        // the two mix row tables are resolved here: the full-visit capture
        // bakes the tables, and the FFN mix includes this visit's own slot
        let boundary = layer_ix.is_multiple_of(self.cfg.attn_res_block_size as usize);
        let push_slot = if boundary {
            let slot = self.bank_next % 32;
            self.bank_next += 1;
            Some(slot)
        } else {
            None
        };
        let attn_rows = self.mix_rows();
        if let Some(slot) = push_slot {
            self.block_slots.push(slot);
        }
        let ffn_rows = self.mix_rows();
        let ring_ix = kv_slot % 128;
        // refresh the mix row tables the body reads from device memory: the
        // row set changes per token, so a captured graph must not bake them
        // (this memcpy runs outside the capture, over pinned staging)
        let mut mbuf = [0u8; 168];
        for (i, &p) in attn_rows.iter().enumerate().take(9) {
            mbuf[i * 8..i * 8 + 8].copy_from_slice(&(p as usize as u64).to_ne_bytes());
        }
        #[expect(clippy::cast_possible_truncation, reason = "the mix takes at most 9 rows")]
        let attn_n = attn_rows.len() as u32;
        mbuf[160..164].copy_from_slice(&attn_n.to_ne_bytes());
        for (i, &p) in ffn_rows.iter().enumerate().take(9) {
            mbuf[80 + i * 8..88 + i * 8].copy_from_slice(&(p as usize as u64).to_ne_bytes());
        }
        #[expect(clippy::cast_possible_truncation, reason = "the mix takes at most 9 rows")]
        let ffn_n = ffn_rows.len() as u32;
        mbuf[164..168].copy_from_slice(&ffn_n.to_ne_bytes());
        let mst = ST_MIX + kv_slot * ST_MIX_SLICE;
        self.stage.write_bytes(mst, &mbuf);
        if !self.token_mode {
            // token mode uploads every visit's table in one bulk H2D per
            // token (feed_token); the visit's kernels read their own slice
            sys::memcpy_async(
                self.mix_dev.as_ptr().cast(),
                self.stage.src(mst).cast(),
                ST_MIX_SLICE,
                sys::MEMCPY_H2D,
                self.stream.raw(),
            )?;
        }
        if FUSED_MOE.load(std::sync::atomic::Ordering::Relaxed)
            && self.pool.uses_dev_pager()
            && !PROF_GPU.load(std::sync::atomic::Ordering::Relaxed)
            && inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().graph_policy.graphs)
            && inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().graph_policy.visit_graph)
        {
            // whole-token capture in progress: the visit body inlines into
            // the token graph (`capturing_visit` stays set for the whole
            // loop, so nested run_seg calls inline instead of launching or
            // re-capturing), and the pump/event bookkeeping runs once per
            // token outside the capture (an event record captured into a
            // graph cannot be waited on or queried, cudaError 1)
            if self.token_mode {
                self.visit_body(layer, kv_slot, conv_slot, msgs, push_slot)?;
                return Ok(());
            }
            // one graph per visit index: every launch from the input mix to
            // the FFN post-conv replays with a single host call; the route
            // readback lands in the ring and the pump runs between visits
            self.drain_route_pump()?;
            self.run_seg(10_000 + u32::try_from(kv_slot).unwrap_or(0), |s| {
                s.capturing_visit = true;
                let r = s.visit_body(layer, kv_slot, conv_slot, msgs, push_slot);
                s.capturing_visit = false;
                r
            })?;
            // both records sit outside the capture: an event record captured
            // into a graph cannot be waited on or queried (cudaError 1)
            // until the graph has executed, and the pump drains on both.
            // Skip under the device pager, which never reads route_pin or ev_cd.
            if !self.pool.uses_dev_pager() && !self.pool.is_paged() {
                self.route_ev[ring_ix].record(&self.stream)?;
                self.pool.ev_cd.record(&self.stream)?;
                if self.route_q.len() >= 128 {
                    self.route_q.pop_front();
                }
                self.route_q.push_back((layer, ring_ix));
            }
            return Ok(());
        }
        self.visit_body(layer, kv_slot, conv_slot, msgs, push_slot)?;
        // no capture here, so the expert pipeline may record its own
        // completion event; the device pager and paged mode never use route_q
        // or the async route pump.
        if FUSED_MOE.load(std::sync::atomic::Ordering::Relaxed)
            && !self.pool.uses_dev_pager()
            && !self.pool.is_paged()
        {
            self.pool.ev_cd.record(&self.stream)?;
            self.route_ev[ring_ix].record(&self.stream)?;
            if self.route_q.len() >= 128 {
                self.route_q.pop_front();
            }
            self.route_q.push_back((layer, ring_ix));
            self.drain_route_pump()?;
        }
        Ok(())
    }
}
