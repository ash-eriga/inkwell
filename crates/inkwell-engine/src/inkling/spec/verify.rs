//! Bit-exact `B = 2..=4` block verification loop, visit body, LoopCD boundary,
//! head logits, and exact conv/pos rollback.

use inkwell_core::{Error, Result};
use inkwell_cuda::inkling::spec::{self as sk, MoeRaggedPager, SinkGatherB, SPEC_MAX_B};
use inkwell_cuda::{exl3, inkling as ink, kernels, sys};

use super::super::helpers::{rms_ng, shared_swa_input, ATTN_SCALE};
use super::super::scratch::position_fits_context;
use super::super::weights::{bf16_to_f32, erng, f32_bytes};
use super::super::{Head, InklingEngine};
use super::paged::{finish_ragged_paged, prepare_ragged_paged};
use super::paged_gu::run_paged_moe_split;
use super::{SpecState, EMB, LOGITS_PAD, VOCAB};

impl InklingEngine {
    #[expect(clippy::too_many_lines, reason = "mirrors visit_loop + head verbatim for bit-exactness")]
    pub(super) fn verify_block_inner(&mut self, tokens: &[u32], head: Head) -> Result<()> {
        let bsz = tokens.len();
        if !(2..=SPEC_MAX_B).contains(&bsz) {
            return Err(Error::Invalid(format!("verify_block: len {bsz} outside 2..={SPEC_MAX_B}")));
        }
        let pos0 = self.pos;
        if !position_fits_context(self.max_ctx, self.cfg.ctx_train as usize, pos0 as usize + bsz - 1) {
            return Err(Error::Invalid("context exhausted".into()));
        }
        if self.spec.as_ref().is_none_or(|s| s.max_b < bsz) {
            self.enable_spec(bsz)?;
        }
        let swa_row0 = self.reserve_swa_rows(bsz)?;

        let mut emb = Vec::with_capacity(bsz * EMB);
        let mut normed = vec![0f32; EMB];
        for &id in tokens {
            let off = self.ws.embed_off + id as usize * 4608;
            let row = self.ws.embed.get(off..off + 4608)
                .ok_or_else(|| Error::Invalid(format!("embed row {id} out of range")))?;
            let cur = bf16_to_f32(row);
            rms_ng(&cur, &mut normed);
            for i in 0..EMB { emb.push(normed[i] * self.ws.tok_norm[i]); }
        }
        let taus: Vec<f32> = (0..bsz).map(|b| {
            #[expect(clippy::cast_precision_loss, reason = "positions < 2^24 exact in f32")]
            let p = (pos0 as usize + b).max(8192) as f32;
            1.0 + 0.1 * (p / 8192.0).ln()
        }).collect();
        let nkv0_bytes: Vec<u8> = self.visits.iter().flat_map(|&(layer, _)| {
            let nkv0 = if self.cfg.is_full_attn(layer) { pos0 as usize + 1 } else { (pos0 as usize + 1).min(self.cfg.swa as usize) };
            u32::try_from(nkv0).unwrap_or(u32::MAX).to_le_bytes()
        }).collect();
        let head_slot = match head { Head::No => 0, Head::Greedy => 1, Head::Yes => 2 };
        let graph_ok = self.verify_graph_ok();

        let mut sp = self.spec.take().expect("spec initialized");
        let max_b = sp.max_b;
        let res = (|| -> Result<()> {
            sp.last_pos0 = pos0;
            sp.last_swa_row0 = swa_row0;
            sp.last_bsz = bsz;
            let upload_inputs = |eng: &mut Self, sp: &SpecState| -> Result<()> {
                Self::h2d(&mut eng.up, &eng.stream, &[
                    (sp.cur, f32_bytes(&emb)),
                    (sp.pos0_dev, pos0.to_le_bytes().to_vec()),
                    (sp.swa_row0_dev, u32::try_from(swa_row0).unwrap_or(u32::MAX).to_le_bytes().to_vec()),
                    (sp.tau_b_dev, f32_bytes(&taus)),
                    (sp.nkv0_all, nkv0_bytes.clone()),
                ])
            };
            let run_visits_and_head = |eng: &mut Self, sp: &mut SpecState| -> Result<()> {
                eng.block_slots.clear();
                eng.prelude_slots.clear();
                eng.bank_slots.clear();
                eng.bank_next = 0;
                eng.bank_out_ix = 0;
                eng.bank_out_active = None;
                let (mut loop_entered, mut ref_rows) = (false, 0usize);
                for (v, (layer, pass)) in eng.visits.clone().into_iter().enumerate() {
                    if pass >= 1 && layer == eng.cfg.loop_start {
                        if !loop_entered {
                            eng.d2d(&sp.prelude, &sp.cur, bsz * EMB)?;
                            eng.prelude_slots = eng.block_slots.clone();
                            loop_entered = true;
                        }
                        if pass >= 2 {
                            let k = eng.bank_out_ix % 6;
                            eng.bank_out_ix += 1;
                            eng.bank_slots = eng.block_slots[eng.prelude_slots.len() + 1..].to_vec();
                            eng.d2d(&erng(&sp.bank_outs, k * max_b * EMB, bsz * EMB), &sp.cur, bsz * EMB)?;
                            eng.d2d(&sp.cur, &sp.prelude, bsz * EMB)?;
                            eng.block_slots = eng.prelude_slots.clone();
                            eng.bank_out_active = Some(k);
                        }
                    }
                    let msgs = if pass >= 2 {
                        let i = (layer - eng.cfg.loop_start) as usize;
                        let mut rows: Vec<*const f32> = eng.bank_slots.iter()
                            .map(|&s| unsafe { sp.bank.as_f32().add(s * max_b * EMB).cast_const() })
                            .collect();
                        let bout_k = eng.bank_out_active.unwrap_or(0);
                        rows.push(unsafe { sp.bank_outs.as_f32().add(bout_k * max_b * EMB).cast_const() });
                        let (qoff, _) = eng.ws.g_msg_query(4 * i);
                        sk::mix_ptrs_b(&rows, &erng(&eng.ws.glue_dev, qoff, 4 * EMB), &sp.msgs,
                            EMB, rows.len(), 4, bsz, 1.0 / (EMB as f32).sqrt(), &eng.stream)?;
                        true
                    } else { false };
                    if let Some(mtp) = eng.mtp.as_ref() {
                        if let Some(tap) = match v { 5 => Some(0usize), 23 => Some(1), 41 => Some(2), _ => None } {
                            eng.d2d(&erng(&mtp.tap_buf(), tap * mtp.max_b() * EMB, bsz * EMB), &sp.cur, bsz * EMB)?;
                        }
                    }
                eng.verify_visit(sp, layer, v, v, bsz, pos0, msgs)?;
                    if pass > 0 && layer + 1 == eng.cfg.loop_end {
                        eng.verify_loopcd_boundary(sp, pass, head, bsz, &mut ref_rows)?;
                    }
                }
                eng.verify_head_logits(sp, head, bsz, ref_rows)?;
                if head == Head::Greedy {
                    for b in 0..bsz {
                        kernels::argmax_f32(&erng(&sp.logits, b * LOGITS_PAD, VOCAB),
                            &erng(&sp.arg_id, b, 1), &erng(&sp.arg_val, b, 1), VOCAB, 1, &eng.stream)?;
                    }
                }
                // The last visit's upkeep overlaps the head, before anything
                // else can reuse the staging ring.
                eng.finish_deferred_experts();
                Ok(())
            };
            if graph_ok {
                let exec = if let Some(exec) = sp.spec_exec[bsz - 2][head_slot] {
                    exec
                } else {
                    sys::graph_begin_capture(self.stream.raw())?;
                    if let Err(e) = run_visits_and_head(self, &mut sp) {
                        if let Ok(g) = sys::graph_end_capture(self.stream.raw()) {
                            // SAFETY: partial capture topology owned here.
                            unsafe { sys::graph_destroy(g); }
                        }
                        return Err(e);
                    }
                    let graph = sys::graph_end_capture(self.stream.raw())?;
                    let exec = sys::graph_instantiate(graph);
                    // SAFETY: topology is owned by the instantiated exec now.
                    unsafe { sys::graph_destroy(graph); }
                    let exec = exec?;
                    sp.spec_exec[bsz - 2][head_slot] = Some(exec);
                    exec
                };
                upload_inputs(self, &sp)?;
                sys::graph_launch(exec, self.stream.raw())?;
            } else {
                upload_inputs(self, &sp)?;
                run_visits_and_head(self, &mut sp)?;
            }
            self.pos = pos0 + u32::try_from(bsz).unwrap_or(0);
            Ok(())
        })();
        self.spec = Some(sp);
        res
    }

    #[expect(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn verify_visit(
        &mut self,
        sp: &mut SpecState,
        layer: u32,
        kv_slot: usize,
        conv_slot: usize,
        bsz: usize,
        pos0: u32,
        msgs: bool,
    ) -> Result<()> {
        let max_b = sp.max_b;
        let layer_ix = layer as usize;
        let is_swa = !self.cfg.is_full_attn(layer);
        let cap = self.kv_cap[kv_slot];
        let bstride = (sp.out_bstride - 5504) / 24;
        let nkv0 = if is_swa { (pos0 as usize + 1).min(self.cfg.swa as usize) } else { pos0 as usize + 1 };
        let nkv_max = if is_swa { (pos0 as usize + bsz).min(self.cfg.swa as usize) } else { pos0 as usize + bsz };
        let nkv0_v = erng(&sp.nkv0_all, kv_slot, 1);

        let boundary = layer_ix.is_multiple_of(self.cfg.attn_res_block_size as usize);
        let push_slot = if boundary {
            let slot = self.bank_next % 32;
            self.bank_next += 1;
            Some(slot)
        } else { None };
        let pre_graph_ok = self.pool.is_paged()
            && !super::super::profile::PROF_GPU.load(std::sync::atomic::Ordering::Relaxed)
            && self.cfg.swa as usize <= inkwell_cuda::inkling::EXACT_MAX_NKV
            && inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().graph_policy.graphs);

        let run_pre_moe = |eng: &mut Self, sp: &SpecState| -> Result<()> {
            if let Some(slot) = push_slot {
                eng.d2d(&erng(&sp.bank, slot * max_b * EMB, bsz * EMB), &sp.cur, bsz * EMB)?;
            }
            let (aw_off, _) = eng.ws.g_attn_norm(layer_ix);
            let weights = if is_swa { [aw_off; 3] } else { [eng.ws.g_q_inp(layer_ix).0, eng.ws.g_k_inp(layer_ix).0, eng.ws.g_v_inp(layer_ix).0] };
            let shared_swa = shared_swa_input((is_swa && !msgs).then_some(weights));
            let mix_scale = 1.0 / (EMB as f32).sqrt();
            let make_rows = |slots: &[usize]| -> Vec<*const f32> {
                let mut r: Vec<*const f32> = slots.iter()
                    .map(|&s| unsafe { sp.bank.as_f32().add(s * max_b * EMB).cast_const() }).collect();
                r.push(sp.cur.as_f32());
                r
            };
            // 1. Attention input mix
            if layer_ix >= 1 {
                let (qoff, _) = eng.ws.g_attn_query(layer_ix);
                let rows = make_rows(&eng.block_slots);
                if is_swa {
                    sk::mix_ptrs_b(&rows, &erng(&eng.ws.glue_dev, qoff, EMB), &sp.in0, EMB, rows.len(), 1, bsz, mix_scale, &eng.stream)?;
                    if !shared_swa {
                        eng.d2d(&sp.in1, &sp.in0, bsz * EMB)?;
                        eng.d2d(&sp.in2, &sp.in0, bsz * EMB)?;
                    }
                } else {
                    for (j, dst) in [&sp.in0, &sp.in1, &sp.in2].into_iter().enumerate() {
                        sk::mix_ptrs_b(&rows, &erng(&eng.ws.glue_dev, qoff + j * EMB, EMB), dst, EMB, rows.len(), 1, bsz, mix_scale, &eng.stream)?;
                    }
                }
            } else {
                eng.d2d(&sp.in0, &sp.cur, bsz * EMB)?;
                if !shared_swa {
                    eng.d2d(&sp.in1, &sp.cur, bsz * EMB)?;
                    eng.d2d(&sp.in2, &sp.cur, bsz * EMB)?;
                }
            }
            // Temporarily push slot for FFN mix inside this closure without mutating `eng.block_slots` permanently.
            let mut ffn_slots = eng.block_slots.clone();
            if let Some(slot) = push_slot { ffn_slots.push(slot); }

            // 2. Loop controllers (q/k/v)
            if msgs {
                let li = layer_ix - 6;
                let (m0, m1, m2) = (erng(&sp.msgs, 0, bsz * 4 * EMB), erng(&sp.msgs, EMB, bsz * 4 * EMB - EMB), erng(&sp.msgs, 2 * EMB, bsz * 4 * EMB - 2 * EMB));
                let (gq, gk, gv) = (erng(&sp.gate_all, 0, bsz * 256), erng(&sp.gate_all, 64, bsz * 256 - 64), erng(&sp.gate_all, 128, bsz * 256 - 128));
                let ios = [
                    ink::CtrlTriadIo { cur: &sp.in0, msg: &m0, down: &eng.ws.ctrl_down[li][0].dev, gate: &gq, gain: &eng.ws.ctrl_gf[li][0].0.dev, forget: &eng.ws.ctrl_gf[li][0].1.dev, dst: &sp.in0 },
                    ink::CtrlTriadIo { cur: &sp.in1, msg: &m1, down: &eng.ws.ctrl_down[li][1].dev, gate: &gk, gain: &eng.ws.ctrl_gf[li][1].0.dev, forget: &eng.ws.ctrl_gf[li][1].1.dev, dst: &sp.in1 },
                    ink::CtrlTriadIo { cur: &sp.in2, msg: &m2, down: &eng.ws.ctrl_down[li][2].dev, gate: &gv, gain: &eng.ws.ctrl_gf[li][2].0.dev, forget: &eng.ws.ctrl_gf[li][2].1.dev, dst: &sp.in2 },
                ];
                sk::ctrl_triad_b(&ios, EMB, EMB, 4 * EMB, 256, bsz, &eng.stream)?;
            }

            // 3. Input norms
            let legacy_norm = !inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|c| c.inkling().rms_mul3);
            if shared_swa && !legacy_norm {
                sk::rmsnorm_mul_b(&[&sp.in0], &[&erng(&eng.ws.glue_dev, aw_off, EMB)], &[&sp.in0], EMB, EMB, EMB, bsz, &eng.stream)?;
            } else if is_swa && legacy_norm {
                let w = erng(&eng.ws.glue_dev, aw_off, EMB);
                for dev in &[&sp.in0, &sp.in1, &sp.in2][..if shared_swa { 1 } else { 3 }] {
                    kernels::rmsnorm_f32(dev, &w, dev, bsz, EMB, 1e-6, &eng.stream)?;
                }
            } else {
                let (w0, w1, w2) = (erng(&eng.ws.glue_dev, weights[0], EMB), erng(&eng.ws.glue_dev, weights[1], EMB), erng(&eng.ws.glue_dev, weights[2], EMB));
                sk::rmsnorm_mul_b(&[&sp.in0, &sp.in1, &sp.in2], &[&w0, &w1, &w2], &[&sp.in0, &sp.in1, &sp.in2], EMB, EMB, EMB, bsz, &eng.stream)?;
            }

            // 4. Dense attention EXL3 projections (strided direct write into sp.t_d -> 0 D2D copies!)
            let kin = if shared_swa { &sp.in0 } else { &sp.in1 };
            let vin = if shared_swa { &sp.in0 } else { &sp.in2 };
            let tgt = i64::from(exl3::DenseGemvBatchArgs::split_k_target());
            let projs_meta = [
                (&eng.ws.exl3[layer_ix][0], &sp.in0, 3072usize, 0usize, 5 * 3072i32),
                (&eng.ws.exl3[layer_ix][1], kin, 1024, 3 * 3072, 5 * 3072),
                (&eng.ws.exl3[layer_ix][2], vin, 1024, 4 * 3072, 5 * 3072),
                (&eng.ws.exl3[layer_ix][3], &sp.in0, 384, 2 * 3072, 5 * 3072),
                (&eng.ws.exl3[layer_ix][5], &sp.in0, 3072, 0, 3072),
            ];
            let mut batch_projs = Vec::with_capacity(5);
            let mut y_bstrides = [0i32; 8];
            for (z, &(w, inp, n_out, td_off, y_bs)) in projs_meta.iter().enumerate() {
                let xh_z = erng(&sp.xh_proj, z * max_b * EMB, bsz * EMB);
                exl3::had_in_b(inp, &w.suh, &xh_z, EMB, bsz, &eng.stream)?;
                let y_z = if z == 4 { erng(&sp.gate_lin, 0, bsz * n_out) } else { erng(&sp.t_d, td_off, bsz * 5 * 3072 - td_off) };
                y_bstrides[z] = y_bs;
                let (t_z, ctr_z) = sp.dense_slot(z);
                let (tk, tn) = exl3::proj_shape(w.k, w.n)?;
                let nb = (tn + 7) / 8;
                let mut nky = 1i32;
                while i64::from(nb) * i64::from(nky) < tgt && nky < 8 && nky * 2 <= tk { nky *= 2; }
                batch_projs.push(exl3::DenseGemvProj {
                    trel: w.trel.as_const_ptr().cast(), xh: xh_z.as_f32(), svh: w.svh.as_const_ptr().cast(),
                    y: y_z.as_f32(), t: t_z.as_f32(), ctr: ctr_z.as_ptr().cast(),
                    tk, tn, ka: i32::from(w.rate.ka), halfk: i32::from(w.rate.halfk), nky, nb,
                });
            }
            let need_scatter = if let Some(mut args) = exl3::DenseGemvBatchArgs::build(&batch_projs) {
                if sk::dense_gemv_batchf_b_strided(&args, &y_bstrides, bsz, &eng.stream)? { false } else {
                    for z in 0..4 { args.p[z].y = erng(&sp.qkvr_proj, z * max_b * 3072, bsz * 3072).as_f32(); }
                    sk::dense_gemv_batchf_b(&args, bsz, &eng.stream)?;
                    true
                }
            } else {
                for (z, &(w, _, n_out, _, _)) in projs_meta.iter().enumerate() {
                    let (t_z, ctr_z) = sp.dense_slot(z);
                    let xh_z = erng(&sp.xh_proj, z * max_b * EMB, bsz * EMB);
                    let y_z = if z == 4 { erng(&sp.gate_lin, 0, bsz * n_out) } else { erng(&sp.qkvr_proj, z * max_b * 3072, bsz * 3072) };
                    sk::dense_gemv_sf_ch2_b(&w.trel, &xh_z, &w.svh, &y_z, &t_z, &ctr_z, w.k, w.n, w.rate, w.nky, bsz, &eng.stream)?;
                }
                true
            };
            if need_scatter {
                for b in 0..bsz {
                    let dst_b = erng(&sp.t_d, b * 5 * 3072, 5 * 3072);
                    eng.d2d(&erng(&dst_b, 0, 3072), &erng(&sp.qkvr_proj, b * 3072, 3072), 3072)?;
                    eng.d2d(&erng(&dst_b, 3 * 3072, 1024), &erng(&sp.qkvr_proj, max_b * 3072 + b * 1024, 1024), 1024)?;
                    eng.d2d(&erng(&dst_b, 4 * 3072, 1024), &erng(&sp.qkvr_proj, 2 * max_b * 3072 + b * 1024, 1024), 1024)?;
                    eng.d2d(&erng(&dst_b, 2 * 3072, 384), &erng(&sp.qkvr_proj, 3 * max_b * 3072 + b * 384, 384), 384)?;
                }
            }

            let g = &eng.ws.glue[layer_ix];
            if let (Some(kp), Some(vp)) = (&eng.ws.kconv_proj[layer_ix], &eng.ws.vconv_proj[layer_ix]) {
                sk::kv_sconv_b(&kp.dev, &vp.dev, kin, EMB, vin, EMB, &sp.dynkv, 64,
                    &erng(&sp.dynkv, 32, bsz * 64 - 32), 64, 32, 1152, bsz, &eng.stream)?;
            }
            let kv_scale = if is_swa { 1.0 / 5.0f32.sqrt() } else { 1.0 / 3.0 };
            let sink = SinkGatherB {
                w: &g.sink_bf16, inp: &sp.in0, inp_bstride: EMB, rel_bias: &g.rel_bf16,
                pos0: &sp.pos0_dev, nkv0: Some(&nkv0_v), bias_off: 5504, ystride: bstride,
                nkv_static: nkv0, ncols2: 1152, mode: if is_swa { 2 } else { 0 },
                swa: i32::try_from(eng.cfg.swa).unwrap_or(0),
                rel_extent: usize::try_from(eng.cfg.rel_extent).unwrap_or(0),
            };
            let is_k8v4 = eng.kv_fmt == ink::KvFormat::K8V4;
            let is_pkv = is_k8v4 && eng.kv_pkv;
            let meta_opt = is_k8v4.then(|| &eng.kv_m[kv_slot]);
            let k8v4_opt = is_k8v4.then(|| ink::K8v4Quality {
                hk_rot: eng.kv_hk_rot,
                hv_rot: eng.kv_hv_rot,
                pkv_pat: is_pkv.then(|| &eng.kv_pkv_pat[kv_slot]),
                pkv_idx: is_pkv.then(|| &eng.kv_pkv_idx[kv_slot]),
                pkv_npat: is_pkv.then(|| &eng.kv_pkv_npat[kv_slot]),
            });
            sk::attn_qkvr_prep_causal_b(&sp.t_d, 5 * 3072, 3072, (!is_swa).then_some(&sp.dynkv), 64,
                &g.k_conv_dev, &g.v_conv_dev, Some(&g.q_clip_dev), Some(&g.rel_clip_dev),
                (!is_swa).then_some(&sp.tau_b_dev), &eng.kv_conv[kv_slot], Some(&sp.conv_kv_snap[conv_slot]),
                0, 1024, &sp.qkvr_out, sp.out_bstride, if is_swa { &sp.swa_row0_dev } else { &sp.pos0_dev },
                Some(&eng.kv_k[kv_slot]), Some(&eng.kv_v[kv_slot]), meta_opt, cap, 128, 24, 8, 16,
                kv_scale, eng.cfg.qk_clip, eng.cfg.rel_clip, k8v4_opt, Some(sink), bsz, &eng.stream)?;

            let st = if is_k8v4 {
                ink::AttnStrides { k_s1: 128, k_s2: cap * 128, v_s1: 64, v_s2: cap * 64, m_s1: 12, m_s2: cap * 12, q_s2: 128, b_s2: bstride }
            } else {
                ink::AttnStrides { k_s1: 256, k_s2: cap * 256, v_s1: 256, v_s2: cap * 256, m_s1: 0, m_s2: 0, q_s2: 128, b_s2: bstride }
            };
            let bias_base = erng(&sp.qkvr_out, 5504, bsz * sp.out_bstride - 5504);
            let attn_split = inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|c| c.inkling().attention_policy.attn_split);
            let spec_kv_pair = inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|c| c.inkling().attention_policy.spec_kv_pair);
            let swa_win = if is_swa { eng.cfg.swa as usize } else { 0 };
            let nkv_arg_b1 = if is_swa { cap.min(eng.cfg.swa as usize) } else { cap };
            let chunk_len = 512;
            // Match B=1 `seg_attn_build`: SWA and K8V4 always use split attention
            // with `chunk_len = 512` (even when LoopCD is enabled), so every row
            // stays bit-identical to B=1 instead of diverging via `exact`.
            let use_split_all = is_k8v4 || is_swa || attn_split || nkv_arg_b1 > ink::EXACT_MAX_NKV;
            let use_exact_all = !use_split_all && (nkv_arg_b1 <= ink::EXACT_MAX_NKV || nkv_max <= ink::EXACT_MAX_NKV);
            if is_k8v4 {
                sk::attn_decode_split_causal_k8v4_b2(&eng.kv_k[kv_slot], &eng.kv_v[kv_slot], meta_opt.expect("k8v4 meta"),
                    &sp.qkvr_out, sp.out_bstride, &bias_base, sp.out_bstride, &sp.zeros, &sp.part, &sp.attn_out,
                    3072, 24, 8, nkv_arg_b1, Some(&nkv0_v), is_swa.then_some(&sp.swa_row0_dev), swa_win,
                    st, k8v4_opt.expect("k8v4 quality"), chunk_len, ATTN_SCALE, bsz, &eng.stream)?;
            } else if use_exact_all {
                let max_nkv_smem = if nkv_arg_b1 <= ink::EXACT_MAX_NKV { nkv_arg_b1 } else { nkv_max };
                sk::attn_decode_exact_causal_b(&eng.kv_k[kv_slot], &eng.kv_v[kv_slot], &sp.qkvr_out, sp.out_bstride,
                    &bias_base, sp.out_bstride, &sp.zeros, &sp.attn_out, 3072, 8, nkv0, Some(&nkv0_v),
                    is_swa.then_some(&sp.swa_row0_dev), swa_win, st, ATTN_SCALE, max_nkv_smem, bsz, &eng.stream)?;
            } else if use_split_all {
                if spec_kv_pair && bsz >= 2 {
                    sk::attn_decode_split_causal_b2(&eng.kv_k[kv_slot], &eng.kv_v[kv_slot], &sp.qkvr_out, sp.out_bstride,
                        &bias_base, sp.out_bstride, &sp.zeros, &sp.part, &sp.attn_out, 3072, 24, 8, nkv_arg_b1,
                        Some(&nkv0_v), is_swa.then_some(&sp.swa_row0_dev), swa_win, st, chunk_len, ATTN_SCALE, bsz, &eng.stream)?;
                } else {
                    sk::attn_decode_split_causal_b(&eng.kv_k[kv_slot], &eng.kv_v[kv_slot], &sp.qkvr_out, sp.out_bstride,
                        &bias_base, sp.out_bstride, &sp.zeros, &sp.part, &sp.attn_out, 3072, 24, 8, nkv_arg_b1,
                        Some(&nkv0_v), is_swa.then_some(&sp.swa_row0_dev), swa_win, st, chunk_len, ATTN_SCALE, bsz, &eng.stream)?;
                }
            } else {
                for b in 0..bsz {
                    let nkv_b = nkv0 + b;
                    let (q_b, b_b, o_b) = (erng(&sp.qkvr_out, b * sp.out_bstride, 3072), erng(&sp.qkvr_out, b * sp.out_bstride + 5504, 24 * bstride), erng(&sp.attn_out, b * 3072, 3072));
                    if nkv_b <= ink::EXACT_MAX_NKV {
                        ink::attn_decode_exact(&eng.kv_k[kv_slot], &eng.kv_v[kv_slot], &q_b, &b_b, &sp.zeros, &o_b, 8, nkv_b, None, None, st, ATTN_SCALE, &eng.stream)?;
                    } else {
                        ink::attn_decode_split(&eng.kv_k[kv_slot], &eng.kv_v[kv_slot], None, &q_b, &b_b, &sp.zeros, &sp.part, &o_b, 24, 8, nkv_b, None, None, st, ink::KvFormat::F16, None, chunk_len, ATTN_SCALE, &eng.stream)?;
                    }
                }
            }

            let wo = &eng.ws.exl3[layer_ix][4];
            sk::had_in_gated_b(&sp.attn_out, &sp.gate_lin, &wo.suh, &sp.xh_wo, 3072, bsz, &eng.stream)?;
            let (t_wo, ctr_wo) = sp.dense_slot(5);
            let (tk_wo, tn_wo) = exl3::proj_shape(wo.k, wo.n)?;
            let nb_wo = (tn_wo + 7) / 8;
            let mut nky_wo = 1usize;
            while i64::from(nb_wo) * i64::try_from(nky_wo).unwrap_or(i64::MAX) < tgt && nky_wo < 8 && nky_wo * 2 <= usize::try_from(tk_wo).unwrap_or(0) { nky_wo *= 2; }
            sk::dense_gemv_sf_ch2_b(&wo.trel, &sp.xh_wo, &wo.svh, &sp.wo_out, &t_wo, &ctr_wo, wo.k, wo.n, wo.rate, nky_wo, bsz, &eng.stream)?;
            let (ap_off, ap_len) = eng.ws.g_attn_post(layer_ix);
            sk::conv_post_b(&sp.wo_out, &eng.conv_a[conv_slot], Some(&sp.conv_a_snap[conv_slot]),
                &erng(&eng.ws.glue_dev, ap_off, ap_len), (!boundary).then_some(&sp.cur),
                1.0 / 5.0f32.sqrt(), &sp.cur, EMB, bsz, &eng.stream)?;

            // 5. FFN mix + ctrl + norm + router + compact ids
            let (fq_off, _) = eng.ws.g_ffn_query(layer_ix);
            let ffn_rows = make_rows(&ffn_slots);
            sk::mix_ptrs_b(&ffn_rows, &erng(&eng.ws.glue_dev, fq_off, EMB), &sp.fcur, EMB, ffn_rows.len(), 1, bsz, mix_scale, &eng.stream)?;
            if msgs {
                let li = layer_ix - 6;
                sk::ctrl_one_b(&sp.fcur, &erng(&sp.msgs, 3 * EMB, bsz * 4 * EMB - 3 * EMB), &eng.ws.ctrl_down[li][3].dev,
                    &erng(&sp.gate_all, 192, bsz * 256 - 192), &eng.ws.ctrl_gf[li][3].0.dev, &eng.ws.ctrl_gf[li][3].1.dev,
                    &sp.fcur, EMB, EMB, 4 * EMB, 256, bsz, &eng.stream)?;
            }
            let (fn_off, _) = eng.ws.g_ffn_norm(layer_ix);
            kernels::rmsnorm_f32(&sp.fcur, &erng(&eng.ws.glue_dev, fn_off, EMB), &sp.fcur_n, bsz, EMB, 1e-6, &eng.stream)?;
            sk::gate_router_fused_b(&g.gate_inp.dev, &sp.fcur_n, EMB, &g.gate_bias_dev, &sp.route_out, 16,
                128, 1152, eng.cfg.n_expert_used as usize, eng.cfg.expert_weights_scale, 6.103_515_6e-5, bsz, &eng.stream)?;
            sk::pack_route_ids(&sp.route_out, &sp.ids_compact, bsz, &eng.stream)
        };

        if pre_graph_ok {
            let exec = if let Some(exec) = sp.paged_pre_exec[bsz - 2][kv_slot] {
                exec
            } else {
                sys::graph_begin_capture(self.stream.raw())?;
                if let Err(e) = run_pre_moe(self, sp) {
                    if let Ok(g) = sys::graph_end_capture(self.stream.raw()) {
                        // SAFETY: partial capture owned here.
                        unsafe { sys::graph_destroy(g); }
                    }
                    return Err(e);
                }
                let graph = sys::graph_end_capture(self.stream.raw())?;
                let exec = sys::graph_instantiate(graph);
                // SAFETY: topology owned by `exec`.
                unsafe { sys::graph_destroy(graph); }
                let exec = exec?;
                sp.paged_pre_exec[bsz - 2][kv_slot] = Some(exec);
                exec
            };
            sys::graph_launch(exec, self.stream.raw())?;
        } else {
            run_pre_moe(self, sp)?;
        }
        if let Some(slot) = push_slot { self.block_slots.push(slot); }

        // 6. Ragged deduplicated MoE (byte-packed ring + LFU gate + resident experts first)
        let vram_stage = self.chunk.as_ref().and_then(|c| c.stage.map(|s| (s, c.stage_slots)));
        let mut paged_prep = if self.pool.is_paged() {
            Some(prepare_ragged_paged(&mut self.pool, &sp.ids_compact, &sp.desc_stage, vram_stage, &self.route_pin, &self.route_ev[0], layer_ix, kv_slot, bsz, &self.stream)?)
        } else { None };
        let rtab = erng(&self.pool.desc_rows, layer_ix * 128 * 9 * 2, 128 * 9 * 2);
        let ttab = self.pool.desc_rates.range(layer_ix * 128 * 8, 128 * 8);
        let cnt_off = self.pool.n_slots * 4;
        let n_keys = self.pool.geom.len() * 128;
        let tag_base = self.pool.base[layer_ix] as usize * 4;
        let nslots = self.pool.nsl[layer_ix];
        let tag_slice = self.pool.dp.range(tag_base, nslots * 4);
        let cnt_slice = self.pool.dp.range(cnt_off, n_keys * 4);
        let pager = self.pool.uses_dev_pager().then_some(MoeRaggedPager {
            tag: &tag_slice, cnt: &cnt_slice, mm_u: &sp.mm_u, cache: &self.pool.cache,
            region_off: self.pool.reg_off[layer_ix],
            small_stride: self.pool.small_strides[layer_ix] as u64,
            slot_stride: self.pool.strides[layer_ix] as u64,
            n_small: self.pool.nsl_s[layer_ix], nslots,
            slot_base: self.pool.base[layer_ix] as usize,
            key_base: layer_ix * 128, ring: kv_slot % 128,
            pctl: &self.pool.pctl, hm: &self.pool.hm, bytes_tab: &self.pool.bytes_tab,
        });
        let meta = sp.meta();
        let buckets = sp.buckets(paged_prep.as_ref().map(|p| p.m_cnt));
        let split = paged_prep.as_ref().map(|p| sp.split(p.miss_mask));
        sk::moe_ragged_build_bucketed(&sp.ids_compact, bsz, sp.max_u, &rtab, &ttab, meta, Some(buckets), split, pager,
            pager.is_some().then_some(&self.pool.fill_bytes), &self.stream)?;
        if let Some(ref mut prep) = paged_prep {
            run_paged_moe_split(
                &mut self.pool, prep, sp, layer_ix, bsz,
                self.cfg.situ_beta, self.cfg.situ_linear_beta, &self.stream,
            )?;
            finish_ragged_paged(&mut self.pool, &prep.overflows[..prep.n_ov], &self.stream)?;
        } else {
            sk::moe_ragged_had_in(&sp.fcur_n, meta, &sp.xh_g, &sp.xh_u, EMB, bsz, &self.stream)?;
            sk::moe_ragged_gemv_s_bucketed(meta, Some(buckets), &sp.xh_g, Some(&sp.xh_u), &sp.t_g, Some(&sp.t_u), 144, 72, true, sp.max_u, bsz, &self.stream)?;
            sk::moe_ragged_epilogue_gu_had_in(&sp.t_g, &sp.t_u, meta, &sp.xh_d, 1152, bsz, self.cfg.situ_beta, self.cfg.situ_linear_beta, &self.stream)?;
            sk::moe_ragged_gemv_s_bucketed(meta, Some(buckets), &sp.xh_d, None, &sp.t_d, None, 72, 144, false, sp.max_u, bsz, &self.stream)?;
            sk::moe_ragged_had_out_wsum(&sp.t_d, meta, &sp.route_out, &sp.moe_out, EMB, bsz, &self.stream)?;
        }

        // 7. FFN post-conv with conv_snap rollback
        let (fp_off, fp_len) = self.ws.g_ffn_post(layer_ix);
        sk::conv_post_b(&sp.moe_out, &self.conv_f[conv_slot], Some(&sp.conv_f_snap[conv_slot]),
            &erng(&self.ws.glue_dev, fp_off, fp_len), Some(&sp.cur), 1.0 / 5.0f32.sqrt(), &sp.cur, EMB, bsz, &self.stream)
    }
}
