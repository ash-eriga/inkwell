use std::time::Instant;
use inkwell_core::Result;
use inkwell_cuda::{inkling as ink, kernels, sys, CudaEvent};
use super::InklingEngine;
use super::ffi::inkwell_conv_post;
use super::profile::{T_MIX, T_CTRL, T_ATTN, T_FFN, T_ROUTE, T_MOE, PROF_GPU, G_CTRL, G_ATTN, G_ROUTE, G_MOE, G_MOE_GU, G_MOE_DN, G_MOE_WS, ms_us, acc};
use super::weights::erng;
use super::scratch::swa_window_start;
use super::helpers::{FUSED_MOE, shared_swa_input};

impl InklingEngine {

    /// The visit pipeline's device work, from the input mix to the FFN
    /// post-conv. Called either directly (legacy, sub-segment graphs) or
    /// inside a full-visit capture. The mix row tables and the boundary slot
    /// are resolved by the caller: a capture bakes them, so they must be
    /// pure functions of the visit index.
    #[expect(clippy::too_many_lines, reason = "one linear per-visit pipeline; splitting it would hide the data flow")]
    #[expect(clippy::fn_params_excessive_bools, reason = "the visit flags mirror the visit table")]
    pub(super) fn visit_body(
        &mut self,
        layer: u32,
        kv_slot: usize,
        conv_slot: usize,
        msgs: bool,
        push_slot: Option<usize>,
    ) -> Result<()> {
        let layer_ix = usize::try_from(layer).unwrap_or(0);
        let is_swa = !self.cfg.is_full_attn(layer);
        let pos = self.pos;
        let dim = 2304usize;
        #[expect(clippy::cast_precision_loss, reason = "fixed 2304 lanes, exact in f32")]
        let mix_scale = 1.0 / (dim as f32).sqrt();
        let n_kv: usize = if is_swa {
            ((pos as usize) + 1).min(self.cfg.swa as usize)
        } else {
            pos as usize + 1
        };
        let cap = self.kv_cap[kv_slot];
        let bstride = (self.sc.qkvr_out.len() / 4 - 5504) / 24;
        // token mode reads this visit's slice of the once-per-token bulk
        // upload (42 f32 = 168 B per visit)
        let (aw_off, _) = self.ws.g_attn_norm(layer_ix);
        let weights = if is_swa {
            [aw_off; 3]
        } else {
            [
                self.ws.g_q_inp(layer_ix).0,
                self.ws.g_k_inp(layer_ix).0,
                self.ws.g_v_inp(layer_ix).0,
            ]
        };
        let shared_swa = shared_swa_input((is_swa && !msgs).then_some(weights));
        let mbase = if self.token_mode { kv_slot * 42 } else { 0 };
        // event timing inside a full-visit capture would record into the
        // graph (unmeasurable, and reusing the events afterwards fails)
        let gpu =
            PROF_GPU.load(std::sync::atomic::Ordering::Relaxed)
                && !self.capturing_visit;
        let tp = Instant::now();
        if let Some(slot) = push_slot {
            self.d2d(
                &erng(&self.sc.bank, slot * 2304, 2304),
                &self.sc.cur,
                2304,
            )?;
        }

        // 1. attention input mix (layers >= 1 mix the residual stack)
        if layer_ix >= 1 {
            let (qoff, _) = self.ws.g_attn_query(layer_ix);
            // row table + count live in device memory; token mode reads this
            // visit's slice of the once-per-token bulk upload
            let attn_tab = erng(&self.mix_dev, mbase, 18);
            let attn_cnt = erng(&self.mix_dev, mbase + 40, 1);
            if is_swa {
                ink::mix_ptrs_dev(
                    &attn_tab,
                    &attn_cnt,
                    &erng(&self.ws.glue_dev, qoff, 2304),
                    &self.sc.in0,
                    dim,
                    1,
                    mix_scale,
                    &self.stream,
                )?;
                if !shared_swa {
                    self.d2d(&self.sc.in1, &self.sc.in0, 2304)?;
                    self.d2d(&self.sc.in2, &self.sc.in0, 2304)?;
                }
            } else {
                for (j, dst) in [&self.sc.in0, &self.sc.in1, &self.sc.in2].into_iter().enumerate() {
                    ink::mix_ptrs_dev(
                        &attn_tab,
                        &attn_cnt,
                        &erng(&self.ws.glue_dev, qoff + j * 2304, 2304),
                        dst,
                        dim,
                        1,
                        mix_scale,
                        &self.stream,
                    )?;
                }
            }
        } else {
            self.d2d(&self.sc.in0, &self.sc.cur, 2304)?;
            if !shared_swa {
                self.d2d(&self.sc.in1, &self.sc.cur, 2304)?;
                self.d2d(&self.sc.in2, &self.sc.cur, 2304)?;
            }
        }

        acc(&T_MIX, tp);
        // 2. loop controllers q/k/v (segment graph + device apply)
        let tp = Instant::now();
        if msgs {
            if gpu {
                self.ev_c0.record(&self.stream)?;
            }
            self.run_seg(u32::try_from(kv_slot).unwrap_or(0) * 4, |s| {
                s.seg_ctrl_build(layer_ix, true)
            })?;
            if gpu {
                self.ev_c1.record(&self.stream)?;
            }
        }

        acc(&T_CTRL, tp);
        let tp = Instant::now();
        // 3. input norms (device)
        let legacy_norm = !inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().rms_mul3);
        if shared_swa && !legacy_norm {
            let row = &self.sc.in0;
            ink::rmsnorm_mul1(row, &erng(&self.ws.glue_dev, aw_off, 2304), row, 2304, &self.stream)?;
        } else if is_swa && legacy_norm {
            let w = erng(&self.ws.glue_dev, aw_off, 2304);
            let rows = [&self.sc.in0, &self.sc.in1, &self.sc.in2];
            for dev in &rows[..if shared_swa { 1 } else { 3 }] {
                kernels::rmsnorm_f32(dev, &w, dev, 1, 2304, 1e-6, &self.stream)?;
            }
        } else {
            let refs = [
                erng(&self.ws.glue_dev, weights[0], 2304),
                erng(&self.ws.glue_dev, weights[1], 2304),
                erng(&self.ws.glue_dev, weights[2], 2304),
            ];
            let d0 = &self.sc.in0;
            let d1 = &self.sc.in1;
            let d2 = &self.sc.in2;
            ink::rmsnorm_mul3(&[d0, d1, d2], &[&refs[0], &refs[1], &refs[2]], &[d0, d1, d2], 2304, &self.stream)?;
        }

        // 4. attention segment graph: five projections, dynamic taps, fused
        // prep (live n_kv through the device scalar), split attention, wo
        // projection, post-conv into the device residual
        if gpu {
            self.ev_a0.record(&self.stream)?;
        }
        if is_swa {
            // the graph-stable SWA form: capacity grid, live n_kv and the
            // window base row through device scalars
            // the graph-stable SWA form: capacity grid, live n_kv and the
            // window base row through device scalars. A captured launch
            // cannot take the legacy row-offset view: its base pointer is a
            // launch parameter and the offset changes per token.
            let use_dnk = self.capturing_visit
                || inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().attention_policy.swa_dnk);
            let kv_off = if use_dnk {
                0
            } else {
                swa_window_start(self.swa_row(), n_kv) * 256
            };
            self.seg_attn_build(kv_slot, layer_ix, true, shared_swa, cap, bstride, n_kv, use_dnk, kv_off)?;
        } else {
            self.run_seg(u32::try_from(kv_slot).unwrap_or(0) * 4 + 1, |s| {
                s.seg_attn_build(kv_slot, layer_ix, false, false, cap, bstride, n_kv, true, 0)
            })?;
        }
        if gpu {
            self.ev_a1.record(&self.stream)?;
        }
        acc(&T_ATTN, tp);

        // 5. FFN: mix, ctrl, norm, router, experts, post-conv
        let (fq_off, _) = self.ws.g_ffn_query(layer_ix);
        let ffn_tab = erng(&self.mix_dev, mbase + 20, 18);
        let ffn_cnt = erng(&self.mix_dev, mbase + 41, 1);
        ink::mix_ptrs_dev(
            &ffn_tab,
            &ffn_cnt,
            &erng(&self.ws.glue_dev, fq_off, 2304),
            &self.sc.fcur,
            dim,
            1,
            mix_scale,
            &self.stream,
        )?;

        if msgs {
            if gpu {
                self.ev_c2.record(&self.stream)?;
            }
            self.run_seg(u32::try_from(kv_slot).unwrap_or(0) * 4 + 2, |s| {
                s.seg_ctrl_build(layer_ix, false)
            })?;
            if gpu {
                self.ev_c3.record(&self.stream)?;
            }
        }
        acc(&T_FFN, tp);
        let tp = Instant::now();
        // fused router segment: FFN norm, gate GEMV + sigmoid/bias top-k +
        // weight normalization in one launch; the pager needs the 8 ids on
        // the host, so one 64 B readback (weights stay on device)
        if gpu {
            self.ev_r0.record(&self.stream)?;
        }
        let ring_ix = kv_slot % 128;
        let fused = FUSED_MOE.load(std::sync::atomic::Ordering::Relaxed);
        let paged = self.pool.is_paged();
        let need_route_d2h = !self.pool.uses_dev_pager();
        self.run_seg(u32::try_from(kv_slot).unwrap_or(0) * 4 + 3, |s| {
            s.seg_route_build(
                layer_ix,
                s.cfg.n_expert_used as usize,
                s.cfg.expert_weights_scale,
                ring_ix,
                need_route_d2h,
            )
        })?;
        if gpu {
            self.ev_r1.record(&self.stream)?;
        }
        // Paged mode waits only for the 64 B router D2H before resolving
        // experts on the host; legacy non-fused mode synchronizes the stream.
        if paged {
            self.route_ev[ring_ix].record(&self.stream)?;
            self.route_ev[ring_ix].synchronize()?;
        } else if !fused {
            self.stream.synchronize()?;
        }

        let ids: Option<Vec<i32>> = if fused && !paged {
            None
        } else {
            // The route readback landed in this visit's ring slot (guaranteed
            // complete by `route_ev[ring_ix]` or the stream sync above).
            let mut rb = [0f32; 16];
            // SAFETY: the ring slot holds this visit's 64 B readback.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.route_pin.as_f32().add(ring_ix * 16),
                    rb.as_mut_ptr(),
                    16,
                );
            }
            Some(rb[8..16].iter().map(|f| f32::to_bits(*f).cast_signed()).collect())
        };

        acc(&T_ROUTE, tp);
        let tp = Instant::now();
        if gpu {
            self.ev_t0.record(&self.stream)?;
        }
        if fused && paged {
            let ids = ids.unwrap_or_default();
            let vram_stage = self.chunk.as_ref().and_then(|c| c.stage.map(|s| (s, c.stage_slots)));
            Self::moe_forward_paged(&mut self.pool, &self.sc, layer_ix, kv_slot, vram_stage, self.cfg.situ_beta, self.cfg.situ_linear_beta, &ids, &erng(&self.sc.route_out, 0, 8), &self.stream, &self.ev_t2, &self.ev_t3)?;
        } else if fused {
            Self::moe_forward_desc(&mut self.pool, &self.sc, layer_ix, self.cfg.situ_beta, self.cfg.situ_linear_beta, &erng(&self.sc.route_out, 8, 8), &erng(&self.sc.route_out, 0, 8), ring_ix, &self.stream, &self.ev_t2, &self.ev_t3, !self.capturing_visit)?;
        } else {
            let ids = ids.unwrap_or_default();
            Self::moe_forward(&mut self.pool, &self.sc, &self.stage, layer_ix, self.cfg.situ_beta, self.cfg.situ_linear_beta, &ids, &erng(&self.sc.route_out, 0, 8), &self.stream, &self.ev_t2, &self.ev_t3)?;
        }
        if gpu {
            self.ev_t1.record(&self.stream)?;
            // cudaEventElapsedTime needs completed events; the stream work
            // above is queued asynchronously, so wait on the last mark first
            self.ev_t1.synchronize()?;
            let ms = |a: &CudaEvent, b: &CudaEvent| sys::event_elapsed_ms(a.raw(), b.raw()).unwrap_or(0.0);
            if msgs {
                let ctrl = ms(&self.ev_c0, &self.ev_c1) + ms(&self.ev_c2, &self.ev_c3);
                G_CTRL.fetch_add(ms_us(ctrl), std::sync::atomic::Ordering::Relaxed);
            }
            G_ATTN.fetch_add(ms_us(ms(&self.ev_a0, &self.ev_a1)), std::sync::atomic::Ordering::Relaxed);
            G_ROUTE.fetch_add(ms_us(ms(&self.ev_r0, &self.ev_r1)), std::sync::atomic::Ordering::Relaxed);
            G_MOE.fetch_add(ms_us(ms(&self.ev_t0, &self.ev_t1)), std::sync::atomic::Ordering::Relaxed);
            G_MOE_GU.fetch_add(ms_us(ms(&self.ev_t0, &self.ev_t2)), std::sync::atomic::Ordering::Relaxed);
            G_MOE_DN.fetch_add(ms_us(ms(&self.ev_t2, &self.ev_t3)), std::sync::atomic::Ordering::Relaxed);
            G_MOE_WS.fetch_add(ms_us(ms(&self.ev_t3, &self.ev_t1)), std::sync::atomic::Ordering::Relaxed);
        }
        acc(&T_MOE, tp);
        // FFN post-conv straight into the device residual (the residual is
        // the attention block's output, still untouched in `cur`)
        let (ffn_post_off, ffn_post_len) = self.ws.g_ffn_post(layer_ix);
        let post_scale = 1.0 / 5.0f32.sqrt();
        unsafe {
            inkwell_conv_post(
                self.sc.moe_out.as_f32(),
                self.conv_f[conv_slot].as_f32(),
                erng(&self.ws.glue_dev, ffn_post_off, ffn_post_len).as_f32(),
                self.sc.cur.as_f32(),
                post_scale,
                self.sc.cur.as_f32(),
                2304,
                self.stream.raw(),
            );
        }
        Ok(())
    }
}
