use std::time::Instant;
use inkwell_core::{Error, Result};
use inkwell_cuda::{exl3, inkling as ink, kernels, DeviceSlice};
use super::chunk::{cp_add, i32_of, slab, ChunkScratch, PoolCache, BANK_SLOTS, EMB};
use super::ffi::{
    inkwell_pf_k8v4_pkv_mine, inkwell_prefill_attn, inkwell_prefill_conv_post,
    inkwell_prefill_ctrl_down, inkwell_prefill_ctrl_gf,
    inkwell_prefill_had_in_gated, inkwell_prefill_had_in_gated_q8, inkwell_prefill_kv_conv,
    inkwell_prefill_kv_sconv, inkwell_prefill_qrbias, inkwell_prefill_router_logits,
    inkwell_prefill_router_topk, inkwell_prefill_rmsnorm_mul,
};
use super::helpers::{shared_swa_input, ATTN_SCALE};
use super::weights::{erng, f32_bytes};
use super::InklingEngine;
use crate::loopcd::Mode as LoopCdMode;
/// Deterministic per-visit loop/block-ring bookkeeping shared across all chunks
/// in a macro-block.
#[derive(Clone)]
pub(super) struct VisitPlan {
    pub(super) loop_enter: bool,
    pub(super) pass2_reset: Option<usize>,
    pub(super) bank_slots: Vec<usize>,
    pub(super) bank_out_active: Option<usize>,
    pub(super) attn_slots: Vec<usize>,
    pub(super) push_slot: Option<usize>,
    pub(super) ffn_slots: Vec<usize>,
}
impl InklingEngine {
    pub(super) fn build_chunk_emb(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let mut emb = Vec::with_capacity(ids.len() * EMB);
        for &id in ids {
            let off = self.ws.embed_off + id as usize * 4608;
            let row = self
                .ws
                .embed
                .get(off..off + 4608)
                .ok_or_else(|| Error::Invalid(format!("embed row {id} out of range")))?;
            let cur = super::weights::bf16_to_f32(row);
            let mut normed = vec![0f32; EMB];
            super::helpers::rms_ng(&cur, &mut normed);
            for i in 0..EMB {
                emb.push(normed[i] * self.ws.tok_norm[i]);
            }
        }
        Ok(emb)
    }
    pub(super) fn build_chunk_taus(pos0: u32, c: usize) -> Vec<f32> {
        let mut taus = Vec::with_capacity(c);
        for t in 0..c {
            let pos = pos0 as usize + t;
            #[expect(clippy::cast_precision_loss, reason = "positions stay below 2^24, exact in f32")]
            let tau = if pos < 8192 { 1.0f32 } else { 1.0 + 0.1 * (pos as f32 / 8192.0).ln() };
            taus.push(tau);
        }
        taus
    }
    pub(super) fn shift_swa_visit(&mut self, _v: usize, _swa_base: &mut usize, pos0: usize, _c: usize) -> Result<usize> { Ok(pos0) }
    pub(super) fn step_visit_plan(&mut self, layer: u32, pass: u32, loop_entered: &mut bool) -> Result<VisitPlan> {
        let mut loop_enter = false;
        let mut pass2_reset = None;
        if pass >= 1 && layer == self.cfg.loop_start {
            if !*loop_entered {
                self.prelude_slots = self.block_slots.clone();
                loop_enter = true;
                *loop_entered = true;
            }
            if pass >= 2 {
                let k = self.bank_out_ix % 6;
                self.bank_out_ix += 1;
                if k >= 2 {
                    return Err(Error::Invalid("chunk bank_out slot overflow".into()));
                }
                let pre = self.prelude_slots.len();
                if pre + 1 > self.block_slots.len() {
                    return Err(Error::Invalid("chunk bank slot slice".into()));
                }
                self.bank_slots = self.block_slots[pre + 1..].to_vec();
                self.block_slots = self.prelude_slots.clone();
                self.bank_out_active = Some(k);
                pass2_reset = Some(k);
            }
        }
        let boundary = (layer as usize).is_multiple_of(self.cfg.attn_res_block_size as usize);
        let attn_slots = self.block_slots.clone();
        let push_slot = if boundary {
            let slot = self.bank_next % 32;
            self.bank_next += 1;
            if slot >= BANK_SLOTS {
                return Err(Error::Invalid("chunk block ring overflow".into()));
            }
            self.block_slots.push(slot);
            Some(slot)
        } else {
            None
        };
        Ok(VisitPlan {
            loop_enter,
            pass2_reset,
            bank_slots: self.bank_slots.clone(),
            bank_out_active: self.bank_out_active,
            attn_slots,
            push_slot,
            ffn_slots: self.block_slots.clone(),
        })
    }
    pub(super) fn finalize_mtp_tap(
        &mut self,
        ch: &mut ChunkScratch,
        tc: &DeviceSlice,
        slots: &[usize],
        c: usize,
    ) -> Result<()> {
        let (out_query_off, _) = self.ws.g_output_query();
        let (out_norm_off, _) = self.ws.g_out_norm();
        let fcur = ch.fcur;
        self.mix_chunk_rows(ch, slots, 0, 0, out_query_off, 1, [Some(fcur), None, None, None], EMB, c)?;
        let out_norm = erng(&self.ws.glue_dev, out_norm_off, EMB);
        let tap3 = slab(tc, 3 * c * EMB, c * EMB);
        kernels::rmsnorm_f32(&ch.fcur, &out_norm, &tap3, c, EMB, 1e-6, &self.stream)?;
        if let Some(mut mtp) = self.mtp.take() {
            let res = mtp.ctx_append(tc, c * EMB, c, &self.stream);
            self.mtp = Some(mtp);
            let _ = self.stream.synchronize();
            res?;
        }
        Ok(())
    }
    pub(super) fn prefill_slice(
        &mut self,
        ch: &mut ChunkScratch,
        ids: &[u32],
        cache: &mut PoolCache,
    ) -> Result<()> {
        let c = ids.len();
        if c == 0 || c > ch.c {
            return Err(Error::Invalid("chunk prefill slice size".into()));
        }
        let pos0 = self.pos;
        let swa_row0_i = i32_of(self.reserve_swa_rows(c)?)?;
        let emb = self.build_chunk_emb(ids)?;
        Self::h2d(&mut self.up, &self.stream, &[(ch.cur, f32_bytes(&emb))])?;
        let taus = Self::build_chunk_taus(pos0, c);
        Self::h2d(&mut self.up, &self.stream, &[(ch.tau, f32_bytes(&taus))])?;
        self.block_slots.clear();
        self.prelude_slots.clear();
        self.bank_slots.clear();
        self.bank_out_ix = 0;
        self.bank_out_active = None;
        self.bank_next = 0;
        let mut loop_entered = false;
        let visits = self.visits.clone();
        let loopcd = self.loopcd.as_ref().map(|s| (s.cfg.mode, s.cfg.reference, s.cfg.omega));
        let pos0_i = i32_of(pos0 as usize)?;
        let mut tap_alloc = super::scratch::OwnedAllocs::new();
        let tap_chunk = if self.mtp.is_some() { Some(tap_alloc.alloc_f32(4 * c * EMB)?) } else { None };
        for (v, &(layer, pass)) in visits.iter().enumerate() {
            let plan = self.step_visit_plan(layer, pass, &mut loop_entered)?;
            let tap_dst = tap_chunk.as_ref().and_then(|tc| {
                match v { 5 => Some(0usize), 23 => Some(1), 41 => Some(2), _ => None }
                    .map(|tap| slab(tc, tap * c * EMB, c * EMB))
            });
            self.visit_pre_moe(ch, v, layer, pass, pos0_i, swa_row0_i, c, &plan, tap_dst)?;
            let next_layer = visits.get(v + 1).map(|&(l, _)| l as usize);
            self.chunk_moe(ch, layer as usize, next_layer, c, cache)?;
            self.visit_post_moe(ch, v, layer, pass, c, loopcd)?;
        }
        if let Some(tc) = tap_chunk {
            let slots = self.block_slots.clone();
            self.finalize_mtp_tap(ch, &tc, &slots, c)?;
        }
        drop(tap_alloc);
        self.pos = pos0 + c as u32;
        let ts = Instant::now();
        self.stream.synchronize()?;
        cp_add(4, ts);
        self.up.ring.reset();
        self.down.reset();
        Ok(())
    }
    #[expect(clippy::too_many_arguments, reason = "exact shared visit prefix for M=1 and M>1 prefill")]
    #[expect(clippy::too_many_lines, reason = "one linear per-visit pipeline; splitting hides the data flow")]
    pub(super) fn visit_pre_moe(
        &mut self,
        ch: &mut ChunkScratch,
        v: usize,
        layer: u32,
        pass: u32,
        pos0_i: i32,
        swa_row0_i: i32,
        c: usize,
        plan: &VisitPlan,
        tap_dst: Option<DeviceSlice>,
    ) -> Result<()> {
        let layer_ix = layer as usize;
        let is_swa = !self.cfg.is_full_attn(layer);
        let msgs = pass >= 2;
        let c_i = i32_of(c)?;
        let tp0 = Instant::now();
        if plan.loop_enter {
            let (dst, src) = (ch.prelude, ch.cur);
            self.d2d(&dst, &src, c * EMB)?;
        }
        if let Some(k) = plan.pass2_reset {
            let bo = slab(&ch.bank_outs, k * c * EMB, c * EMB);
            let (cur, pre_src) = (ch.cur, ch.prelude);
            self.d2d(&bo, &cur, c * EMB)?;
            self.d2d(&cur, &pre_src, c * EMB)?;
        }
        if msgs {
            let i = (layer - self.cfg.loop_start) as usize;
            let (qoff, _) = self.ws.g_msg_query(4 * i);
            let base_msgs = ch.msgs;
            let out_ptrs = [
                Some(base_msgs),
                Some(base_msgs.range(2304 * 4, base_msgs.len() - 2304 * 4)),
                Some(base_msgs.range(2 * 2304 * 4, base_msgs.len() - 2 * 2304 * 4)),
                Some(base_msgs.range(3 * 2304 * 4, base_msgs.len() - 3 * 2304 * 4)),
            ];
            let bouts = plan.bank_out_active.unwrap_or(0) * c * EMB;
            self.mix_chunk_rows(ch, &plan.bank_slots, 1, bouts, qoff, 4, out_ptrs, 4 * 2304, c)?;
        }
        if let Some(dst) = tap_dst {
            let src = ch.cur;
            self.d2d(&dst, &src, c * EMB)?;
        }
        let boundary = plan.push_slot.is_some();
        if let Some(slot) = plan.push_slot {
            let dst = slab(&ch.bank, slot * c * EMB, c * EMB);
            let cur = ch.cur;
            self.d2d(&dst, &cur, c * EMB)?;
        }
        let (aw_off, _) = self.ws.g_attn_norm(layer_ix);
        let weights = if is_swa {
            [aw_off; 3]
        } else {
            [self.ws.g_q_inp(layer_ix).0, self.ws.g_k_inp(layer_ix).0, self.ws.g_v_inp(layer_ix).0]
        };
        let shared_swa = shared_swa_input((is_swa && !msgs).then_some(weights));
        // 1. attention input mix
        if layer_ix >= 1 {
            let (qoff, _) = self.ws.g_attn_query(layer_ix);
            if is_swa {
                let out0 = ch.in0;
                self.mix_chunk_rows(ch, &plan.attn_slots, 0, 0, qoff, 1, [Some(out0), None, None, None], 2304, c)?;
                if !shared_swa {
                    let (in0, in1, in2) = (ch.in0, ch.in1, ch.in2);
                    self.d2d(&in1, &in0, c * EMB)?;
                    self.d2d(&in2, &in0, c * EMB)?;
                }
            } else {
                let (o0, o1, o2) = (ch.in0, ch.in1, ch.in2);
                self.mix_chunk_rows(ch, &plan.attn_slots, 0, 0, qoff, 3, [Some(o0), Some(o1), Some(o2), None], 2304, c)?;
            }
        } else {
            let (cur, in0) = (ch.cur, ch.in0);
            self.d2d(&in0, &cur, c * EMB)?;
            if !shared_swa {
                let (in1, in2) = (ch.in1, ch.in2);
                self.d2d(&in1, &cur, c * EMB)?;
                self.d2d(&in2, &cur, c * EMB)?;
            }
        }
        // 2. loop controllers (attention triad)
        if msgs {
            let li = layer_ix - 6;
            let (ga, gb, gc) = (slab(&ch.gate_all, 0, c * 64), slab(&ch.gate_all, c * 64, c * 64), slab(&ch.gate_all, 2 * c * 64, c * 64));
            let (in0, in1, in2, msgs_base) = (ch.in0, ch.in1, ch.in2, ch.msgs.as_f32());
            // SAFETY: slices cover C*2304 f32 rows; msgs steps by 4*2304 per token.
            unsafe {
                inkwell_prefill_ctrl_down(
                    in0.as_const_ptr(), msgs_base.cast(), self.ws.ctrl_down[li][0].dev.as_const_ptr(), ga.as_ptr(),
                    in1.as_const_ptr(), msgs_base.add(2304).cast(), self.ws.ctrl_down[li][1].dev.as_const_ptr(), gb.as_ptr(),
                    in2.as_const_ptr(), msgs_base.add(2 * 2304).cast(), self.ws.ctrl_down[li][2].dev.as_const_ptr(), gc.as_ptr(),
                    i32_of(EMB)?, i32_of(4 * EMB)?, i32_of(64)?, 3, c_i, i32_of(2304)?, 1e-6, self.stream.raw(),
                );
                inkwell_prefill_ctrl_gf(
                    self.ws.ctrl_gf[li][0].0.dev.as_const_ptr(), self.ws.ctrl_gf[li][0].1.dev.as_const_ptr(),
                    ga.as_f32(), in0.as_f32(), msgs_base, in0.as_f32(),
                    self.ws.ctrl_gf[li][1].0.dev.as_const_ptr(), self.ws.ctrl_gf[li][1].1.dev.as_const_ptr(),
                    gb.as_f32(), in1.as_f32(), msgs_base.add(2304), in1.as_f32(),
                    self.ws.ctrl_gf[li][2].0.dev.as_const_ptr(), self.ws.ctrl_gf[li][2].1.dev.as_const_ptr(),
                    gc.as_f32(), in2.as_f32(), msgs_base.add(2 * 2304), in2.as_f32(),
                    i32_of(EMB)?, i32_of(4 * EMB)?, i32_of(64)?, i32_of(EMB)?, 3, c_i, i32_of(2304)?, self.stream.raw(),
                );
            }
        }
        // 3. input norms
        let legacy_norm = !inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().rms_mul3);
        if shared_swa && !legacy_norm {
            let w = erng(&self.ws.glue_dev, aw_off, 2304);
            let in0 = ch.in0;
            // SAFETY: in0 holds C rows of 2304 f32; w is the norm vector.
            unsafe {
                inkwell_prefill_rmsnorm_mul(
                    in0.as_f32(), std::ptr::null(), std::ptr::null(),
                    w.as_f32(), std::ptr::null(), std::ptr::null(),
                    in0.as_f32(), std::ptr::null_mut(), std::ptr::null_mut(),
                    1, c_i, i32_of(2304)?, 1e-6, self.stream.raw(),
                );
            }
        } else if is_swa && legacy_norm {
            let w = erng(&self.ws.glue_dev, aw_off, 2304);
            let bufs = [ch.in0, ch.in1, ch.in2];
            for b in &bufs[..if shared_swa { 1 } else { 3 }] {
                kernels::rmsnorm_f32(b, &w, b, c, 2304, 1e-6, &self.stream)?;
            }
        } else {
            let (w0, w1, w2) = (erng(&self.ws.glue_dev, weights[0], 2304), erng(&self.ws.glue_dev, weights[1], 2304), erng(&self.ws.glue_dev, weights[2], 2304));
            let (in0, in1, in2) = (ch.in0, ch.in1, ch.in2);
            // SAFETY: three C*2304 f32 buffers with matching norm vectors.
            unsafe {
                inkwell_prefill_rmsnorm_mul(
                    in0.as_f32(), in1.as_f32(), in2.as_f32(),
                    w0.as_f32(), w1.as_f32(), w2.as_f32(),
                    in0.as_f32(), in1.as_f32(), in2.as_f32(),
                    3, c_i, i32_of(2304)?, 1e-6, self.stream.raw(),
                );
            }
        }
        cp_add(0, tp0);
        let tp1 = Instant::now();
        // 4. attention projections + prep + attention + wo + post-conv
        let kin = if shared_swa { ch.in0 } else { ch.in1 };
        let vin = if shared_swa { ch.in0 } else { ch.in2 };
        let in0 = ch.in0;
        self.dense_proj(ch, &self.ws.exl3[layer_ix][0], &in0, &ch.q_proj, c)?;
        self.dense_proj(ch, &self.ws.exl3[layer_ix][1], &kin, &ch.k_proj, c)?;
        self.dense_proj(ch, &self.ws.exl3[layer_ix][2], &vin, &ch.v_proj, c)?;
        self.dense_proj(ch, &self.ws.exl3[layer_ix][3], &in0, &ch.r_proj, c)?;
        self.dense_proj(ch, &self.ws.exl3[layer_ix][5], &in0, &ch.gate_lin, c)?;
        let dynkv_ptr = if is_swa {
            std::ptr::null()
        } else {
            let kp = self.ws.kconv_proj[layer_ix].as_ref().ok_or_else(|| Error::Invalid("missing k conv projection".into()))?;
            let vp = self.ws.vconv_proj[layer_ix].as_ref().ok_or_else(|| Error::Invalid("missing v conv projection".into()))?;
            // SAFETY: kin/vin hold C rows of 2304 f32; dynkv has C*64 f32.
            unsafe {
                inkwell_prefill_kv_sconv(kp.dev.as_const_ptr(), vp.dev.as_const_ptr(), kin.as_f32(), vin.as_f32(), ch.dynkv.as_f32(), c_i, 32, 1152, self.stream.raw());
            }
            ch.dynkv.as_const_ptr().cast::<f32>()
        };
        let g = &self.ws.glue[layer_ix];
        let (conv_scale, swa_win) = if is_swa { (1.0 / 5.0f32.sqrt(), i32_of(self.cfg.swa as usize)?) } else { (1.0 / 3.0, 0) };
        let _ = swa_row0_i;
        let row0_i = pos0_i;
        let is_k8v4 = self.kv_fmt == ink::KvFormat::K8V4;
        let is_pkv = is_k8v4 && self.kv_pkv;
        let (mdst_ptr, meta_ptr) = if is_k8v4 {
            (self.kv_m[v].as_ptr().cast(), self.kv_m[v].as_const_ptr().cast())
        } else {
            (std::ptr::null_mut(), std::ptr::null())
        };
        if is_pkv && pos0_i == 0 && c >= 16 {
            // SAFETY: vproj/dynkv/vw/state cover C tokens and match pf_kv_conv;
            // pkv_pat is [8][16][128] f32 and pkv_npat is [8] i32.
            unsafe {
                inkwell_pf_k8v4_pkv_mine(
                    ch.v_proj.as_f32(), dynkv_ptr, g.v_conv_dev.as_f32(),
                    self.kv_conv[v].as_f32(), self.kv_pkv_pat[v].as_f32(),
                    self.kv_pkv_npat[v].as_f32().cast::<i32>(),
                    c_i, conv_scale, 128, 8, self.stream.raw(),
                );
            }
        }
        let (pkv_pat_c, pkv_idx_m, pkv_idx_c, pkv_npat_c) = if is_pkv {
            (
                self.kv_pkv_pat[v].as_f32().cast_const(),
                self.kv_pkv_idx[v].as_ptr(),
                self.kv_pkv_idx[v].as_const_ptr(),
                self.kv_pkv_npat[v].as_f32().cast::<i32>().cast_const(),
            )
        } else {
            (std::ptr::null(), std::ptr::null_mut(), std::ptr::null(), std::ptr::null())
        };
        let (hk_i, hv_i) = (i32::from(self.kv_hk_rot), i32::from(self.kv_hv_rot));
        // SAFETY: k/v projections, conv state, and KV arenas match documented extents.
        unsafe {
            inkwell_prefill_kv_conv(
                ch.k_proj.as_f32(), ch.v_proj.as_f32(), dynkv_ptr,
                g.k_conv_dev.as_f32(), g.v_conv_dev.as_f32(),
                self.kv_conv[v].as_f32(), self.kv_k[v].as_ptr(), self.kv_v[v].as_ptr(),
                mdst_ptr,
                i32_of(self.kv_cap[v])?, row0_i, c_i, i32::from(is_swa), conv_scale, self.cfg.qk_clip,
                128, 8, hk_i, hv_i, pkv_pat_c, pkv_idx_m, pkv_npat_c, self.stream.raw(),
            );
        }
        let tau_ptr = if is_swa { std::ptr::null() } else { ch.tau.as_const_ptr().cast::<f32>() };
        // SAFETY: q/r projections, clip/sink/rel tables, bias, and optional tau cover C tokens.
        unsafe {
            inkwell_prefill_qrbias(
                ch.q_proj.as_f32(), ch.r_proj.as_f32(), ch.in0.as_f32(),
                g.q_clip_dev.as_f32(), g.rel_clip_dev.as_f32(),
                g.sink_bf16.as_const_ptr(), g.rel_bf16.as_const_ptr(),
                tau_ptr, i32::from(!is_swa), ch.bias.as_f32(),
                self.cfg.qk_clip, self.cfg.rel_clip, c_i, self.stream.raw(),
            );
            inkwell_prefill_attn(
                self.kv_k[v].as_const_ptr(), self.kv_v[v].as_const_ptr(), meta_ptr,
                ch.q_proj.as_f32(), ch.bias.as_f32(), ch.attn_out.as_f32(),
                c_i, row0_i, 24, 8, i32_of(self.kv_cap[v])?, swa_win, ATTN_SCALE,
                hk_i, hv_i, pkv_pat_c, pkv_idx_c, self.stream.raw(),
            );
        }
        let wo = &self.ws.exl3[layer_ix][4];
        let (a, gate, suh, wo_k) = (ch.attn_out.as_f32(), ch.gate_lin.as_f32(), wo.suh.as_const_ptr(), i32_of(wo.k)?);
        let (t_s, out_s) = (ch.t_dense.range(0, c * wo.n * 4), ch.wo_out.range(0, c * wo.n * 4));
        if exl3::pf_q8_ready(&ch.xh_dense, c, wo.k, wo.n) {
            let (q, scales) = exl3::pf_q8_planes(&ch.xh_dense, c, wo.k);
            // SAFETY: attn_out, gate_lin, wo.suh and the Q8 planes cover c * 3072 elements.
            unsafe { inkwell_prefill_had_in_gated_q8(a, gate, suh, q.as_ptr().cast(), scales.as_f32(), c_i, wo_k, self.stream.raw()) };
            exl3::gemm_pf_q8(&wo.trel, &ch.xh_dense, &t_s, c, wo.k, wo.n, wo.rate, &self.stream)?;
        } else {
            let xh = ch.xh_dense.range(0, c * wo.k * 4);
            // SAFETY: attn_out, gate_lin, wo.suh and xh cover c * 3072 elements.
            unsafe { inkwell_prefill_had_in_gated(a, gate, suh, xh.as_f32(), c_i, wo_k, self.stream.raw()) };
            exl3::gemm_pf(&wo.trel, &ch.xh_dense, &t_s, c, wo.k, wo.n, wo.rate, &self.stream)?;
        }
        exl3::had_out_pf(&t_s, &wo.svh, &out_s, c, wo.n, &self.stream)?;
        let (ap_off, ap_len) = self.ws.g_attn_post(layer_ix);
        let ap = erng(&self.ws.glue_dev, ap_off, ap_len);
        let res_ptr = if boundary { std::ptr::null() } else { ch.cur.as_f32() };
        // SAFETY: conv_a state and glue taps match n=2304; res/out alias cur.
        unsafe {
            inkwell_prefill_conv_post(ch.wo_out.as_f32(), self.conv_a[v].as_f32(), ap.as_f32(), res_ptr, 1.0 / 5.0f32.sqrt(), ch.cur.as_f32(), c_i, i32_of(2304)?, self.stream.raw());
        }
        cp_add(1, tp1);
        if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().profiler_policy.host_prof) {
            let gs = Instant::now();
            self.stream.synchronize()?;
            cp_add(6, gs);
        }
        let tp2 = Instant::now();
        // 5. FFN mix, controllers, norm, router
        let (fq_off, _) = self.ws.g_ffn_query(layer_ix);
        let fcur = ch.fcur;
        self.mix_chunk_rows(ch, &plan.ffn_slots, 0, 0, fq_off, 1, [Some(fcur), None, None, None], 2304, c)?;
        if msgs {
            let li = layer_ix - 6;
            let (gate, fcur, msgs_base) = (slab(&ch.gate_all, 3 * c * 64, c * 64), ch.fcur, ch.msgs.as_f32());
            // SAFETY: narrow controller reads fcur and msg row 3, updates fcur in place.
            unsafe {
                inkwell_prefill_ctrl_down(
                    fcur.as_const_ptr(), msgs_base.add(3 * 2304).cast(), self.ws.ctrl_down[li][3].dev.as_const_ptr(), gate.as_ptr(),
                    std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null_mut(),
                    std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null_mut(),
                    i32_of(EMB)?, i32_of(4 * EMB)?, i32_of(64)?, 1, c_i, i32_of(2304)?, 1e-6, self.stream.raw(),
                );
                inkwell_prefill_ctrl_gf(
                    self.ws.ctrl_gf[li][3].0.dev.as_const_ptr(), self.ws.ctrl_gf[li][3].1.dev.as_const_ptr(),
                    gate.as_f32(), fcur.as_f32(), msgs_base.add(3 * 2304), fcur.as_f32(),
                    std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null_mut(),
                    std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null_mut(),
                    i32_of(EMB)?, i32_of(4 * EMB)?, i32_of(64)?, i32_of(EMB)?, 1, c_i, i32_of(2304)?, self.stream.raw(),
                );
            }
        }
        let (fn_off, _) = self.ws.g_ffn_norm(layer_ix);
        let fnorm = erng(&self.ws.glue_dev, fn_off, 2304);
        kernels::rmsnorm_f32(&ch.fcur, &fnorm, &ch.fcur_n, c, 2304, 1e-6, &self.stream)?;
        // SAFETY: router weight/bias and chunk logits/out cover C tokens.
        unsafe {
            inkwell_prefill_router_logits(self.ws.glue[layer_ix].gate_inp.dev.as_const_ptr(), ch.fcur_n.as_f32(), ch.logits.as_f32(), c_i, 128, 1152, self.stream.raw());
            inkwell_prefill_router_topk(ch.logits.as_f32(), self.ws.glue[layer_ix].gate_bias_dev.as_f32(), ch.route_out.as_f32(), c_i, 128, 8, self.cfg.expert_weights_scale, 6.103_515_6e-5, self.stream.raw());
        }
        cp_add(0, tp2);
        Ok(())
    }
    pub(super) fn visit_post_moe(
        &mut self,
        ch: &mut ChunkScratch,
        v: usize,
        layer: u32,
        pass: u32,
        c: usize,
        loopcd: Option<(LoopCdMode, u32, f32)>,
    ) -> Result<()> {
        let layer_ix = layer as usize;
        let c_i = i32_of(c)?;
        let (fp_off, fp_len) = self.ws.g_ffn_post(layer_ix);
        let fp = erng(&self.ws.glue_dev, fp_off, fp_len);
        // SAFETY: ffn post-conv reads moe_out and adds the cur residual.
        unsafe {
            inkwell_prefill_conv_post(ch.moe_out.as_f32(), self.conv_f[v].as_f32(), fp.as_f32(), ch.cur.as_f32(), 1.0 / 5.0f32.sqrt(), ch.cur.as_f32(), c_i, i32_of(2304)?, self.stream.raw());
        }
        if pass > 0 && layer + 1 == self.cfg.loop_end {
            if let Some((LoopCdMode::Hidden, reference, omega)) = loopcd {
                let snap = ch.loopcd_snap.ok_or_else(|| Error::Invalid("chunk LoopCD snapshot missing".into()))?;
                if pass == reference + 1 {
                    let cur = ch.cur;
                    self.d2d(&snap, &cur, c * EMB)?;
                }
                if pass == self.cfg.n_loop && pass != reference + 1 {
                    ink::loopcd(&ch.cur, &snap, None, None, c * EMB, omega, true, &self.stream)?;
                }
            }
        }
        Ok(())
    }
}
