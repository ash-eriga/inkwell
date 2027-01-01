use std::time::Instant;
use inkwell_core::{Error, Result};
use inkwell_cuda::{exl3, inkling as ink, kernels, sys};
use super::{InklingEngine, Head};
use super::profile::{T_HEAD, PROF_GPU, acc};
use super::weights::{bf16_to_f32, erng, f32_bytes};
use super::staging::{ST_ARG, ST_MIX, ST_MIX_SLICE, ST_VSCALAR, ST_VSLICE};
use super::scratch::{position_fits_context, swa_window_start};
use super::swa::swa_ring_row;
use super::helpers::{FUSED_MOE, f32s, rms_ng};
use super::residency::HostBacking;

impl InklingEngine {

    // -- token stepping -------------------------------------------------------

    /// Process one token (embedding -> 48 visits, optional head).
    /// Returns the softcapped logits when `head` is [`Head::Yes`].
    ///
    /// # Errors
    /// CUDA failures or context exhaustion.
    pub(super) fn feed(&mut self, id: u32, head: Head) -> Result<Option<Vec<f32>>> {
        let cap = self.context_cap();
        if !position_fits_context(cap, self.cfg.ctx_train as usize, self.pos as usize) {
            return Err(Error::Invalid("context exhausted".into()));
        }
        let swa_row = self.reserve_swa_rows(1)?;
        // embedding row -> f32 -> rms x tok_norm (host, once per token)
        let off = self.ws.embed_off + id as usize * 4608;
        let row = self
            .ws
            .embed
            .get(off..off + 4608)
            .ok_or_else(|| Error::Invalid(format!("embed row {id} out of range")))?;
        let mut cur = bf16_to_f32(row);
        {
            let mut normed = vec![0f32; 2304];
            rms_ng(&cur, &mut normed);
            for i in 0..2304 {
                cur[i] = normed[i] * self.ws.tok_norm[i];
            }
        }
        Self::h2d(&mut self.up, &self.stream, &[(self.sc.cur, f32_bytes(&cur))])?;
        self.block_slots.clear();
        self.bank_next = 0;
        self.bank_out_ix = 0;

        // position scalars for the KV appends: full attention | SWA arena row
        let mut ipos = self.pos.to_le_bytes().to_vec();
        ipos.extend_from_slice(&u32::try_from(swa_row).unwrap_or(u32::MAX).to_le_bytes());
        Self::h2d(&mut self.up, &self.stream, &[(self.sc.pos_dev, ipos)])?;

        // whole-token graph: all 48 visits, LoopCD boundary/head, and argmax
        // replay with one host launch. SWA stays exact via `d_row0` when LoopCD
        // is active, preserving bit-identical logits.
        if self.token_graph_ok() {
            return self.feed_token(head);
        }

        self.visit_loop(head)?;

        // each head overlaps the last visit's deferred upkeep with its own
        // GPU work; a headless token has nothing left to overlap
        let logits = match head {
            Head::Yes => Some(self.head()?),
            Head::Greedy => {
                self.greedy_id = self.head_argmax()?;
                None
            }
            Head::No => {
                if self.mtp.is_some() {
                    self.head_mix_norm()?;
                }
                self.finish_deferred_experts();
                None
            }
        };
        if !self.spec.as_ref().is_some_and(|sp| sp.capture_mtp) {
            if let Some(mut mtp) = self.mtp.take() {
                let tap = mtp.tap_buf();
                let stride = mtp.max_b() * 2304;
                let res = mtp.ctx_append(&tap, stride, 1, &self.stream);
                self.mtp = Some(mtp);
                res?;
            }
        }
        // drain the pump before the next token reuses the ring slots: the
        // head paths synchronized the stream, so every pending readback has
        // fired; stateless feeds synchronize here instead (prefill is a few
        // tokens, so the syncs are noise)
        if FUSED_MOE.load(std::sync::atomic::Ordering::Relaxed) && !self.pool.is_paged() {
            if head == Head::No {
                self.stream.synchronize()?;
            }
            self.drain_route_pump()?;
        }
        self.pos += 1;
        self.up.ring.reset();
        self.down.reset();
        Ok(logits)
    }

    /// The 48-visit token loop: loop-pass prelude/bank bookkeeping, the
    /// pass>=2 message mixes, and one visit per entry. Shared by the legacy
    /// per-visit path and the whole-token capture.
    ///
    /// # Errors
    /// CUDA failures or a corrupted scratch layout.
    fn visit_loop(&mut self, head: Head) -> Result<()> {
        let mut loop_entered = false;
        for (v, (layer, pass)) in self.visits.clone().into_iter().enumerate() {
            if pass >= 1 && layer == self.cfg.loop_start {
                if !loop_entered {
                    // snapshot taken after the pre-loop layers, before loop pass 1
                    self.d2d(&self.sc.prelude, &self.sc.cur, 2304)?;
                    self.prelude_slots = self.block_slots.clone();
                    loop_entered = true;
                }
                if pass >= 2 {
                    // later loop passes restart from the prelude and mix in the
                    // blocks the previous pass pushed past this layer
                    let k = self.bank_out_ix % 6;
                    self.bank_out_ix += 1;
                    self.bank_slots = self.block_slots[self.prelude_slots.len() + 1..].to_vec();
                    self.d2d(&erng(&self.sc.bank_outs, k * 2304, 2304), &self.sc.cur, 2304)?;
                    self.d2d(&self.sc.cur, &self.sc.prelude, 2304)?;
                    self.block_slots = self.prelude_slots.clone();
                    self.bank_out_active = Some(k);
                }
            }
            let msgs = if pass >= 2 {
                let i = (layer - self.cfg.loop_start) as usize;
                // packed layout: layer i owns columns [4i, 4i+4); the four
                // msg queries are consecutive rows, so one qcols=4 launch
                // covers them (the mix kernel's grid.y fans the columns out)
                let rows: Vec<*const f32> = self
                    .bank_slots
                    .iter()
                    .map(|&s| unsafe { self.sc.bank.as_f32().add(s * 2304).cast_const() })
                    .chain(std::iter::once(unsafe {
                        self.sc.bank_outs
                            .as_f32()
                            .add(self.bank_out_active.unwrap_or(0) * 2304)
                            .cast_const()
                    }))
                    .collect();
                let (qoff, _) = self.ws.g_msg_query(4 * i);
                ink::mix_ptrs(
                    &rows,
                    &erng(&self.ws.glue_dev, qoff, 4 * 2304),
                    &self.sc.msgs,
                    2304,
                    rows.len(),
                    4,
                    1.0 / (2304f32).sqrt(),
                    &self.stream,
                )?;
                true
            } else {
                false
            };
            if let Some(mtp) = self.mtp.as_ref() {
                if let Some(tap) = match v { 5 => Some(0usize), 23 => Some(1), 41 => Some(2), _ => None } {
                    let dst = erng(&mtp.tap_buf(), tap * mtp.max_b() * 2304, 2304);
                    self.d2d(&dst, &self.sc.cur, 2304)?;
                }
            }
            self.visit(layer, v, v, msgs)?;
            if pass > 0 && layer + 1 == self.cfg.loop_end {
                self.loopcd_boundary(pass, head)?;
            }
        }
        Ok(())
    }

    /// One device-resident token pass using whole-token graph capture/replay.
    ///
    /// # Errors
    /// CUDA failures or a corrupted scratch layout.
    fn feed_token(&mut self, head: Head) -> Result<Option<Vec<f32>>> {
        let greedy = head == Head::Greedy;
        let graph_slot = match head {
            Head::No => 0,
            Head::Greedy => 1,
            Head::Yes => 2,
        };
        self.stage_visit_scalars();
        let exec = if let Some(exec) = self.token_exec[graph_slot] {
            exec
        } else {
            sys::graph_begin_capture(self.stream.raw())?;
            self.token_mode = true;
            self.capturing_visit = true;
            let built = self.visit_loop(head).and_then(|()| match head {
                Head::No => {
                    if self.mtp.is_some() {
                        self.head_mix_norm()
                    } else {
                        Ok(())
                    }
                }
                Head::Greedy => self.capture_head_tail(),
                Head::Yes => self.capture_head_logits(),
            });
            self.token_mode = false;
            self.capturing_visit = false;
            match built {
                Ok(()) => {}
                Err(e) => {
                    // unwind the partial capture; its topology is discarded
                    if let Ok(g) = sys::graph_end_capture(self.stream.raw()) {
                        // SAFETY: the captured topology, owned here.
                        unsafe {
                            sys::graph_destroy(g);
                        }
                    }
                    return Err(e);
                }
            }
            let graph = sys::graph_end_capture(self.stream.raw())?;
            let exec = sys::graph_instantiate(graph);
            // SAFETY: the topology is owned by the instantiated executable now.
            unsafe {
                sys::graph_destroy(graph);
            }
            let exec = exec?;
            self.token_slots = self.block_slots.clone();
            self.token_exec[graph_slot] = Some(exec);
            exec
        };
        // Bulk H2D upload of per-visit mix tables and scalars before graph launch.
        sys::memcpy_async(self.mix_dev.as_ptr().cast(), self.stage.src(ST_MIX).cast(),
            48 * ST_MIX_SLICE, sys::MEMCPY_H2D, self.stream.raw())?;
        sys::memcpy_async(self.tok_dev.as_ptr().cast(), self.stage.src(ST_VSCALAR).cast(),
            48 * ST_VSLICE, sys::MEMCPY_H2D, self.stream.raw())?;
        sys::graph_launch(exec, self.stream.raw())?;
        // a replay skips the loop's host bookkeeping; the visit sequence is
        // deterministic, so the head's mix rows are the captured token's
        self.block_slots = self.token_slots.clone();
        if !self.spec.as_ref().is_some_and(|sp| sp.capture_mtp) {
            if let Some(mut mtp) = self.mtp.take() {
                let tap = mtp.tap_buf();
                let stride = mtp.max_b() * 2304;
                let res = mtp.ctx_append(&tap, stride, 1, &self.stream);
                self.mtp = Some(mtp);
                res?;
            }
        }
        // All graph variants reuse one pinned staging arena. Complete the
        // replay before the next token can overwrite or reset it.
        let logits = if head == Head::Yes {
            let pin = Self::d2h(&mut self.down, &self.stream, &[(&self.sc.logits, 200_058)])?;
            Some(f32s(&pin.as_slice()[..200_058 * 4]))
        } else {
            self.stream.synchronize()?;
            if greedy {
                let arg = self.stage.read_f32(ST_ARG, 1);
                self.greedy_id = f32::to_bits(arg[0]);
            }
            None
        };
        self.pos += 1;
        self.up.ring.reset();
        self.down.reset();
        Ok(logits)
    }

    /// The head tail captured into the whole-token graph: LoopCD-aware
    /// output mix, final norm, unembed, softcap, device argmax, staged id
    /// readback. The caller syncs and reads `ST_ARG` after the graph executes.
    fn capture_head_tail(&mut self) -> Result<()> {
        self.head_logits()?;
        let stream = &self.stream;
        kernels::argmax_f32(
            &self.sc.logits,
            &self.sc.arg_id,
            &self.sc.arg_val,
            200_058,
            1,
            stream,
        )?;
        sys::memcpy_async(
            self.stage.dst(ST_ARG).cast(),
            self.sc.arg_id.as_const_ptr().cast(),
            4,
            sys::MEMCPY_D2H,
            stream.raw(),
        )
    }

    /// Head tail for the full-logits graph variant: LoopCD-aware output mix,
    /// final norm, unembed, softcap into sc.logits. The caller downloads the
    /// logits after the graph executes.
    fn capture_head_logits(&mut self) -> Result<()> {
        self.head_logits()
    }

    /// Write the whole-token graph's per-visit scalar slices (tau | nkv |
    /// kvoff | SWA append row) for the current position: the graph's queued
    /// scalar nodes read pinned staging at execution, one 16 B slice per
    /// visit index.
    fn stage_visit_scalars(&mut self) {
        let pos = self.pos;
        for (v, &(layer, _)) in self.visits.iter().enumerate() {
            let is_swa = !self.cfg.is_full_attn(layer);
            let n_kv: usize = if is_swa {
                ((pos as usize) + 1).min(self.cfg.swa as usize)
            } else {
                pos as usize + 1
            };
            let vs = ST_VSCALAR + v * ST_VSLICE;
            if !is_swa {
                #[expect(clippy::cast_precision_loss, reason = "positions stay below 2^24, exact in f32")]
                let p = pos.max(8192) as f32;
                let tau = 1.0 + 0.1 * (p / 8192.0).ln();
                self.stage.write_f32(vs, &[tau]);
            }
            self.stage.write_u32(vs + 4, u32::try_from(n_kv).unwrap_or(u32::MAX));
            if is_swa {
                let row0 = swa_ring_row(swa_window_start(pos as usize, n_kv), self.kv_cap[v]);
                self.stage.write_u32(vs + 8, u32::try_from(row0).unwrap_or(u32::MAX));
            }
        }
    }

    /// Whole-token graph eligibility: the fully device-resident fused path,
    /// where every per-visit host decision is either deterministic
    /// bookkeeping or lives behind a device scalar, and the per-visit graph
    /// branch (whose event records would poison a capture) owns the visits.
    pub(super) fn token_graph_ok(&self) -> bool {
        let gp_ok = inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|c| {
            let gp = &c.inkling().graph_policy;
            gp.graphs && gp.visit_graph && gp.token_graph
        });
        !PROF_GPU.load(std::sync::atomic::Ordering::Relaxed) && self.pool.uses_dev_pager() && gp_ok
    }

    /// Output head: output mix, final norm, unembed gemv, softcap, D2H.
    pub(super) fn head(&mut self) -> Result<Vec<f32>> {
        self.head_logits()?;
        self.finish_deferred_experts();
        let pin = Self::d2h(&mut self.down, &self.stream, &[(&self.sc.logits, 200_058)])?;
        Ok(f32s(&pin.as_slice()[..200_058 * 4]))
    }

    /// Admit and promote the last paged visit's experts now, before a prefill
    /// or verify pass can reuse the staging ring that still holds them.
    pub(super) fn finish_deferred_experts(&mut self) {
        if let HostBacking::Paged(ph) = &mut self.pool.host {
            ph.finish_deferred();
        }
    }

    /// Output head up to the softcapped logits on device.
    fn head_logits(&mut self) -> Result<()> {
        let tp = Instant::now();
        let mut dual_done = false;
        if let Some(s) = self.loopcd.as_ref().filter(|s| s.cfg.mode != crate::loopcd::Mode::Hidden) {
            let reference_logits = s.logits;
            let rows = (0..s.rows)
                .map(|i| erng(&s.snapshot, i * 2304, 2304).as_const_ptr().cast())
                .collect::<Vec<_>>();
            let ue = &self.ws.unembed;
            let (ue_trel, ue_suh, ue_svh) = (ue.trel, ue.suh, ue.svh);
            let (ue_k, ue_n, ue_rate) = (ue.k, ue.n, ue.rate);
            let kk = i32::from(ue_rate.ka) * 2 + i32::from(ue_rate.halfk);
            if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().projection_policy.head_sf2)
                && kk == 8
            {
                let xh_ref = erng(&self.sc.xh, 0, ue_k);
                let xh_fin = erng(&self.sc.xh, ue_k, ue_k);
                self.head_mix_norm_rows(&rows)?;
                exl3::had_in(&self.sc.cur_h, &ue_suh, &xh_ref, ue_k, &self.stream)?;
                self.head_mix_norm()?;
                exl3::had_in(&self.sc.cur_h, &ue_suh, &xh_fin, ue_k, &self.stream)?;
                exl3::dense_gemv_sf_ch2_dual_ka4(
                    &ue_trel, &xh_fin, &xh_ref, &ue_svh,
                    &self.sc.logits, &reference_logits, ue_k, ue_n, ue_rate, &self.stream,
                )?;
                dual_done = true;
            } else {
                self.head_mix_norm_rows(&rows)?;
                self.head_unembed()?;
                self.d2d(&reference_logits, &self.sc.logits, 201_088)?;
            }
        }
        if !dual_done {
            self.head_mix_norm()?;
            self.head_unembed()?;
        }
        if let Some(s) = self.loopcd.as_ref().filter(|s| s.cfg.mode != crate::loopcd::Mode::Hidden) {
            let weight = (s.cfg.mode == crate::loopcd::Mode::Adaptive).then_some(&s.weight);
            ink::loopcd(&self.sc.logits, &s.logits, s.mask.as_ref(), weight, 200_058,
                s.cfg.omega, false, &self.stream)?;
        }
        ink::softcap(&self.sc.logits, 201_088, self.cfg.softcap, &self.stream)?;
        acc(&T_HEAD, tp);
        Ok(())
    }

    /// Unembed through the `sf_ch2` fused GEMV core when the rate is covered
    /// (kk in 3..=8 or 10): the runtime `gemv_m1`+`had_out` chain runs this
    /// 201088-column projection well under the memory bandwidth the trellis
    /// read allows, and the fused core closes most of that gap. The
    /// counters start zeroed once and the kernel self-resets them. An
    /// attached adapter adds its delta after either path.
    pub(super) fn head_unembed(&mut self) -> Result<()> {
        let ue = &self.ws.unembed;
        let kk = i32::from(ue.rate.ka) * 2 + i32::from(ue.rate.halfk);
        if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().projection_policy.head_sf2)
            && ((3..=8).contains(&kk) || kk == 10)
        {
            exl3::had_in(&self.sc.cur_h, &ue.suh, &self.sc.xh, ue.k, &self.stream)?;
            exl3::dense_gemv_sf_ch2(
                &ue.trel,
                &self.sc.xh,
                &ue.svh,
                &self.sc.logits,
                &erng(&self.sc.t, 0, ue.n),
                &self.sc.head_ctr,
                ue.k,
                ue.n,
                ue.rate,
                1,
                &self.stream,
            )?;
        } else {
            ue.forward(&self.sc.cur_h, &self.sc.xh, &self.sc.t, &self.sc.logits, &self.stream)?;
        }
        match &ue.lora {
            Some(lora) => lora.apply(&self.sc.cur_h, &self.sc.xh, &self.sc.logits, 1, &self.stream),
            None => Ok(()),
        }
    }

    /// Output mix over the block ring + residual, then the final norm, into
    /// `cur_h` on device.
    fn head_mix_norm(&mut self) -> Result<()> {
        let rows = self.mix_rows();
        self.head_mix_norm_rows(&rows)?;
        if let Some(mtp) = self.mtp.as_ref() {
            let dst = erng(&mtp.tap_buf(), 3 * mtp.max_b() * 2304, 2304);
            self.d2d(&dst, &self.sc.cur_h, 2304)?;
        }
        Ok(())
    }

    fn head_mix_norm_rows(&self, rows: &[*const f32]) -> Result<()> {
        let (out_query_off, _) = self.ws.g_output_query();
        let (out_norm_off, _) = self.ws.g_out_norm();
        ink::mix_ptrs(rows, &erng(&self.ws.glue_dev, out_query_off, 2304), &self.sc.cur_h,
            2304, rows.len(), 1, 1.0 / (2304f32).sqrt(), &self.stream)?;
        kernels::rmsnorm_f32(&self.sc.cur_h, &erng(&self.ws.glue_dev, out_norm_off, 2304),
            &self.sc.cur_h, 1, 2304, 1e-6, &self.stream)
    }

    /// Output head with the argmax taken on device (one 8 B readback instead
    /// of the 782 KB logits download). Ties go to the lowest index, the
    /// `argmax_f32` kernel contract.
    fn head_argmax(&mut self) -> Result<u32> {
        let tp = Instant::now();
        if self.loopcd.is_some() {
            self.head_logits()?;
            self.stage_argmax(200_058)?;
        } else {
            self.head_mix_norm()?;
            self.run_seg(u32::MAX, |s| s.seg_head_build(200_058))?;
        }
        self.finish_deferred_experts();
        self.stream.synchronize()?;
        let arg = self.stage.read_f32(ST_ARG, 1);
        acc(&T_HEAD, tp);
        Ok(f32::to_bits(arg[0]))
    }

    pub(super) fn loopcd_boundary(&mut self, pass: u32, head: Head) -> Result<()> {
        let Some(s) = &self.loopcd else { return Ok(()); };
        let hidden = s.cfg.mode == crate::loopcd::Mode::Hidden;
        if pass == s.cfg.reference + 1 {
            if hidden {
                self.d2d(&erng(&s.snapshot, 0, 2304), &self.sc.cur, 2304)?;
            } else if head != Head::No {
                for (i, &slot) in self.block_slots.iter().enumerate() {
                    self.d2d(&erng(&s.snapshot, i * 2304, 2304),
                        &erng(&self.sc.bank, slot * 2304, 2304), 2304)?;
                }
                self.d2d(&erng(&s.snapshot, self.block_slots.len() * 2304, 2304),
                    &self.sc.cur, 2304)?;
                self.loopcd.as_mut().expect("LoopCD enabled").rows = self.block_slots.len() + 1;
            }
        }
        let s = self.loopcd.as_ref().expect("LoopCD enabled");
        if hidden && pass == self.cfg.n_loop && pass != s.cfg.reference + 1 {
            ink::loopcd(&self.sc.cur, &erng(&s.snapshot, 0, 2304), None, None, 2304,
                s.cfg.omega, true, &self.stream)?;
        }
        Ok(())
    }
}
