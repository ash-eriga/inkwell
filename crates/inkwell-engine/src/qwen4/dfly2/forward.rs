//! DFly2 draft forward: 8-slot parallel trunk and sequential per-slot correction.

use inkwell_core::{Error, Result};
use inkwell_cuda::arena::{DeviceSlice, PinnedRing};
use inkwell_cuda::inkling::spec as dk;
use inkwell_cuda::qwen4 as k;
use inkwell_cuda::stream::CudaStream;
use inkwell_cuda::sys;
use inkwell_sampler::SampleDist;

use super::{CELL_BYTES, Dfly2, DH, EPS, FF, H, NKV, NH, N_LAYERS, SLOTS};
use crate::qwen4::mtp::Sampling;
use crate::qwen4::{bf16_to_f32, glue, ple, profile, step, weights::Weights, Plan, Scratch};

fn penalty_history(s: &Sampling<'_>) -> Option<Vec<u32>> {
    let p = s.penalties;
    let repeat_on = p.repeat > 0.0 && (p.repeat - 1.0).abs() > f32::EPSILON;
    (p.last_n != 0 && (repeat_on || p.frequency != 0.0 || p.presence != 0.0))
        .then(|| s.recent[s.recent.len().saturating_sub(p.last_n)..].to_vec())
}

fn sample_row(s: &mut Sampling<'_>, logits: &mut Vec<f32>, history: Option<&[u32]>) -> SampleDist {
    if let Some(recent) = history {
        inkwell_sampler::apply_penalties(logits, recent, s.penalties);
    }
    s.sampler.distribution(logits, s.scratch)
}

fn can_gpu_topk(sampler: &inkwell_sampler::Sampler, vocab: usize) -> bool {
    cfg!(not(feature = "host-glue"))
        && sampler.top_k >= 1
        && sampler.top_k <= 64
        && sampler.top_k < vocab
        && sampler.temperature.is_finite()
        && sampler.temperature > 0.0
}

fn row_embed_f32(w: &Weights, tok: u32, out: &mut [f32; H]) -> Result<()> {
    let row_b = H * 2;
    let data = w.dir.data(&w.global.embed)?;
    let at = tok as usize * row_b;
    let row = data
        .get(at..at + row_b)
        .ok_or_else(|| Error::Format(format!("token {tok} past embedding table")))?;
    for (dst, c) in out.iter_mut().zip(row.as_chunks::<2>().0) {
        *dst = bf16_to_f32(u16::from_le_bytes(*c));
    }
    Ok(())
}

fn upload_embed(
    ring: &mut PinnedRing, dst: &DeviceSlice, vals: &[f32; H], stream: &CudaStream,
) -> Result<()> {
    let mut block = ring.alloc(H * 4)?;
    let host = block.as_mut_slice();
    for (i, v) in vals.iter().enumerate() {
        host[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    sys::memcpy_async(
        dst.as_ptr().cast(), block.ptr().cast(), H * 4,
        sys::MEMCPY_H2D, stream.raw(),
    )?;
    Ok(())
}

#[expect(clippy::too_many_arguments, reason = "one line of the group's disjoint engine scratch")]
pub(crate) fn draft_forward(
    d: &mut Dfly2,
    w: &Weights,
    scratch: &Scratch,
    plan: &Plan,
    ring: &mut PinnedRing,
    stream: &CudaStream,
    committed: &[u32],
    t0: u32,
    pos: usize,
    kd: usize,
    mut sampling: Option<&mut Sampling<'_>>,
    proposals: &mut Vec<SampleDist>,
    drafts: &mut Vec<u32>,
    mut depth_ctrl: Option<&mut crate::depth_ctrl::DepthController>,
    slot_signals: &mut [crate::depth_ctrl::SlotSignal; crate::depth_ctrl::MAX_CTRL_DRAFTS],
) -> Result<()> {
    let mut survival = 1.0_f64;
    profile::mark("draft_gap", stream)?;
    ple::prefetch_token(w, plan, committed, &[], t0);
    let mut ple_prefix = Vec::with_capacity(kd + 1);
    ple_prefix.push(t0);
    let s = &mut d.sc;
    let mut anchor = [0.0f32; H];
    row_embed_f32(w, t0, &mut anchor)?;
    upload_embed(ring, &s.anchor_emb, &anchor, stream)?;
    // en / hn / eh_proj / slot0.
    k::dfly2_rmsnorm_f16g(&s.anchor_emb, &d.enorm, &s.eh_en, 1, H, EPS, stream)?;
    k::dfly2_rmsnorm_f16g(&d.tap_hidden, &d.hnorm, &s.eh_hn, 1, H, EPS, stream)?;
    k::dfly2_cat2(&s.eh_in, &s.eh_en, &s.eh_hn, H, stream)?;
    dk::dflash_quant_x_g128(&s.eh_in, &s.xq, &s.xs, 1, 2 * H, stream)?;
    dk::dflash_q4_g128_gemm(&[(d.eh_proj.view(), &s.eh_fused)], &s.xq, &s.xs, 1, stream)?;
    k::dfly2_mtp_slot0(
        &s.anchor_emb, &s.eh_fused, &d.mtp_gate, &d.mask_emb, &s.x, H, SLOTS, stream,
    )?;
    profile::mark("dfly_eh", stream)?;
    let eps = EPS;
    for (li, layer) in d.layers.iter().enumerate() {
        let tap = &d.tap_kv[li];
        let n_ctx = d.tap_n_ids;
        k::dfly2_rmsnorm_f16g(&s.x, &layer.in_ln, &s.xn, SLOTS, H, eps, stream)?;
        dk::dflash_quant_x_g128(&s.xn, &s.xq, &s.xs, SLOTS, H, stream)?;
        dk::dflash_q4_g128_gemm(
            &[
                (layer.q.view(), &s.qraw),
                (layer.k.view(), &s.kraw),
                (layer.v.view(), &s.v),
            ],
            &s.xq, &s.xs, SLOTS, stream,
        )?;
        k::dfly2_split_qgate(&s.qraw, &s.q, &s.gate, SLOTS, NH, DH, stream)?;
        k::dfly2_norm_rope(
            &s.q, &layer.q_norm, &plan.freq, &s.qrot, SLOTS, NH, DH, 64, pos, eps, stream,
        )?;
        k::dfly2_norm_rope(
            &s.kraw, &layer.k_norm, &plan.freq, &s.krot, SLOTS, NKV, DH, 64, pos, eps, stream,
        )?;
        k::dfly2_sigmoid(&s.gate, SLOTS * NH * DH, stream)?;
        let local_dst = tap.range(n_ctx * CELL_BYTES, SLOTS * CELL_BYTES);
        glue::kv_pack_f16(
            &local_dst, &s.krot, &s.v, NKV, DH, SLOTS, NKV * DH, NKV * DH, ring, stream,
        )?;
        let total = n_ctx + SLOTS;
        k::dfly2_attn_batch(tap, &s.qrot, total, &plan.attn_scr, stream)?;
        k::dfly2_attn_combine(&plan.attn_scr, &s.gate, &s.attn, stream)?;
        dk::dflash_quant_x_g128(&s.attn, &s.xq, &s.xs, SLOTS, NH * DH, stream)?;
        dk::dflash_q4_g128_gemm(&[(layer.o.view(), &s.o)], &s.xq, &s.xs, SLOTS, stream)?;
        k::dfly2_add_inplace(&s.x, &s.o, SLOTS * H, stream)?;
        k::dfly2_rmsnorm_f16g(&s.x, &layer.post_ln, &s.xn, SLOTS, H, eps, stream)?;
        dk::dflash_quant_x_g128(&s.xn, &s.xq, &s.xs, SLOTS, H, stream)?;
        dk::dflash_q4_g128_gate_up(
            layer.gate.view(), layer.up.view(), &s.xq, &s.xs, &s.act, SLOTS, stream,
        )?;
        dk::dflash_quant_x_g128(&s.act, &s.xq, &s.xs, SLOTS, FF, stream)?;
        dk::dflash_q4_g128_gemm(&[(layer.down.view(), &s.mlp)], &s.xq, &s.xs, SLOTS, stream)?;
        k::dfly2_add_inplace(&s.x, &s.mlp, SLOTS * H, stream)?;
    }
    profile::mark("dfly_trunk", stream)?;
    k::dfly2_rmsnorm_f16g(&s.x, &d.norm_w, &s.z, SLOTS, H, eps, stream)?;
    k::dfly2_rmsnorm_f16g(&s.z, &d.hc.hidden_norm, &s.hnorm, SLOTS, H, eps, stream)?;
    dk::dflash_quant_x_g128(&s.hnorm, &s.xq, &s.xs, SLOTS, H, stream)?;
    dk::dflash_q4_g128_gemm(
        &[(d.hc.k_in.view(), &s.hck_raw), (d.hc.v_in.view(), &s.hcv)],
        &s.xq, &s.xs, SLOTS, stream,
    )?;
    k::dfly2_norm_rope(
        &s.hck_raw, &d.hc.k_norm, &plan.freq, &s.hck_rot, SLOTS, NKV, DH, 64, pos, eps, stream,
    )?;
    glue::kv_pack_f16(
        &s.hc_local_kv, &s.hck_rot, &s.hcv, NKV, DH, SLOTS, NKV * DH, NKV * DH,
        ring, stream,
    )?;
    let dv = plan.draft_head.as_ref().map_or_else(
        || crate::qwen4::mtp::draft_vocab_rows(w.config.vocab as usize),
        |h| h.n,
    );
    profile::mark("dfly_hcprep", stream)?;
    let logits_row = scratch.row("logits", 0);
    let logits_dv = logits_row.range(0, dv * 4);
    let xh = scratch.row("xh", 0);
    let t_head = scratch.row("t_head", 0);
    let mut prev = t0;
    for slot_r in 1..=kd {
        let mut emb = [0.0f32; H];
        row_embed_f32(w, prev, &mut emb)?;
        upload_embed(ring, &s.pe, &emb, stream)?;
        k::dfly2_rmsnorm_f16g(&s.pe, &d.hc.embed_norm, &s.en, 1, H, eps, stream)?;
        k::dfly2_cat2(
            &s.hc_cat,
            &s.hnorm.range(slot_r * H * 4, H * 4),
            &s.en, H, stream,
        )?;
        dk::dflash_quant_x_g128(&s.hc_cat, &s.xq, &s.xs, 1, 2 * H, stream)?;
        dk::dflash_q4_g128_gemm(
            &[(d.hc.q_in.view(), &s.hc_qraw)], &s.xq, &s.xs, 1, stream,
        )?;
        dk::dflash_q4_g128_gate_up(
            d.hc.gate_proj.view(), d.hc.up_proj.view(), &s.xq, &s.xs,
            &s.hc_act, 1, stream,
        )?;
        k::dfly2_norm_rope(
            &s.hc_qraw, &d.hc.q_norm, &plan.freq, &s.hc_qrot, 1, NH, DH, 64,
            pos + slot_r, eps, stream,
        )?;
        dk::dflash_quant_x_g128(&s.hc_act, &s.xq, &s.xs, 1, H, stream)?;
        dk::dflash_q4_g128_gemm(
            &[(d.hc.down_proj.view(), &s.hc_down)], &s.xq, &s.xs, 1, stream,
        )?;
        let n_ctx = d.tap_n_ids;
        let tap = &d.tap_kv[N_LAYERS - 1];
        let local_words = (slot_r + 1) * CELL_BYTES / 4;
        k::conv_copy(
            &tap.range(n_ctx * CELL_BYTES, (slot_r + 1) * CELL_BYTES),
            &s.hc_local_kv,
            local_words, stream,
        )?;
        let total = n_ctx + slot_r + 1;
        let ids = d.ids.range(0, total * 4);
        k::attn_fp16(
            tap, &plan.bt, 1, &ids, total, total,
            &s.hc_qrot, &d.ones, &s.hc_attn, NH, NKV, DH, 0.0625, &plan.attn_scr, stream,
        )?;
        dk::dflash_quant_x_g128(&s.hc_attn, &s.xq, &s.xs, 1, NH * DH, stream)?;
        dk::dflash_q4_g128_gemm(
            &[(d.hc.o_proj.view(), &s.hc_o)], &s.xq, &s.xs, 1, stream,
        )?;
        k::dfly2_add3(
            &s.hc_h,
            &s.z.range(slot_r * H * 4, H * 4),
            &s.hc_down, &s.hc_o, H, stream,
        )?;
        k::dfly2_conf_sigmoid(&s.hc_h, &d.conf_w, &d.conf_b, H, &s.conf_prob, stream)?;
        match &plan.draft_head {
            Some(h) => step::exl3_proj(h, &s.hc_h, &xh, &t_head, &logits_dv, 1, None, stream)?,
            None => step::exl3_proj(&w.global.lm_head, &s.hc_h, &xh, &t_head, &logits_dv, 1, None, stream)?,
        }
        if let Some(sp) = sampling.as_deref_mut() {
            let mut recent = penalty_history(sp);
            let use_topk = recent.is_none() && can_gpu_topk(sp.sampler, dv);
            let logits_bytes = dv * 4;
            let (per_row, id_bytes) = if use_topk {
                let per_row = glue::topk_blocks(dv) * sp.sampler.top_k;
                let id_bytes = per_row * 4;
                glue::topk_rows(
                    &logits_dv,
                    &t_head.range(0, id_bytes),
                    &t_head.range(id_bytes, id_bytes),
                    dv, 1, sp.sampler.top_k, stream,
                )?;
                (per_row, id_bytes)
            } else {
                (0, 0)
            };
            let topk_bytes = 2 * id_bytes;
            let read_bytes = if use_topk { 4 + topk_bytes } else { 4 + logits_bytes };
            let block = ring.alloc(read_bytes)?;
            // SAFETY: `block` covers the copies; the stream sync bounds them.
            unsafe {
                sys::memcpy_async(
                    block.ptr().cast(), s.conf_prob.as_const_ptr().cast(), 4,
                    sys::MEMCPY_D2H, stream.raw(),
                )?;
                if use_topk {
                    sys::memcpy_async(
                        block.ptr().add(4).cast(), t_head.as_const_ptr().cast(), topk_bytes,
                        sys::MEMCPY_D2H, stream.raw(),
                    )?;
                } else {
                    sys::memcpy_async(
                        block.ptr().add(4).cast(), logits_row.as_const_ptr().cast(),
                        logits_bytes, sys::MEMCPY_D2H, stream.raw(),
                    )?;
                }
            }
            stream.synchronize()?;
            let raw = &block.as_slice()[..read_bytes];
            let conf = f32::from_le_bytes(raw[..4].try_into().expect("4-byte conf"));
            let q = if d.conf_clip > 0.0 && conf < d.conf_clip {
                ring.reset();
                break;
            } else if use_topk {
                let ids: Vec<u32> = raw[4..4 + id_bytes]
                    .as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
                let vals: Vec<f32> = raw[4 + id_bytes..4 + topk_bytes]
                    .as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
                debug_assert_eq!(ids.len(), per_row);
                sp.sampler.distribution_from_candidates(&ids, &vals, sp.scratch)
            } else {
                d.logit_buf.clear();
                d.logit_buf.extend(
                    raw[4..4 + logits_bytes].as_chunks::<4>().0.iter()
                        .map(|c| f32::from_le_bytes(*c)),
                );
                sample_row(sp, &mut d.logit_buf, recent.as_deref())
            };
            let sig = crate::depth_ctrl::SlotSignal {
                conf: Some(f64::from(conf)),
                max_prob: Some(q.max_prob()),
                entropy: Some(q.entropy()),
            };
            if let Some(ctrl) = depth_ctrl.as_deref_mut() {
                // Exact-distribution pre-draw gate: depends only on completed
                // history and proposal distribution q_j, never on the draw.
                match ctrl.decide_slot(slot_r - 1, survival, sig, kd) {
                    crate::depth_ctrl::SlotDecision::Clip => {
                        ring.reset();
                        break;
                    }
                    crate::depth_ctrl::SlotDecision::Extend { survival: s_next, .. } => {
                        survival = s_next;
                    }
                }
            }
            if slot_r - 1 < slot_signals.len() {
                slot_signals[slot_r - 1] = sig;
            }
            let tok = q.sample(sp.rng);
            ring.reset();
            proposals.push(q);
            drafts.push(tok);
            ple::prefetch_token(w, plan, committed, &ple_prefix, tok);
            ple_prefix.push(tok);
            prev = tok;
            if let Some(r) = &mut recent {
                r.push(tok);
            }
        } else {
            glue::argmax_rows(
                &logits_dv, &s.argmax, &s.argmax_val, dv, 1, ring, stream,
            )?;
            let block = ring.alloc(8)?;
            // SAFETY: 4-byte D2H into each half of the pinned 8-byte block.
            unsafe {
                sys::memcpy_async(
                    block.ptr().cast(), s.conf_prob.as_const_ptr().cast(), 4,
                    sys::MEMCPY_D2H, stream.raw(),
                )?;
                sys::memcpy_async(
                    block.ptr().add(4).cast(), s.argmax.as_const_ptr().cast(), 4,
                    sys::MEMCPY_D2H, stream.raw(),
                )?;
            }
            stream.synchronize()?;
            let raw = &block.as_slice()[..8];
            let conf = f32::from_le_bytes(raw[..4].try_into().expect("4-byte conf"));
            let tok = u32::from_le_bytes(raw[4..8].try_into().expect("4-byte id"));
            ring.reset();
            if d.conf_clip > 0.0 && conf < d.conf_clip {
                break;
            }
            let sig = crate::depth_ctrl::SlotSignal {
                conf: Some(f64::from(conf)),
                max_prob: None,
                entropy: None,
            };
            if let Some(ctrl) = depth_ctrl.as_deref_mut() {
                match ctrl.decide_slot(slot_r - 1, survival, sig, kd) {
                    crate::depth_ctrl::SlotDecision::Clip => break,
                    crate::depth_ctrl::SlotDecision::Extend { survival: s_next, .. } => {
                        survival = s_next;
                    }
                }
            }
            if slot_r - 1 < slot_signals.len() {
                slot_signals[slot_r - 1] = sig;
            }
            drafts.push(tok);
            prev = tok;
        }
    }
    profile::mark("dfly2_draft", stream)?;
    stream.synchronize()?;
    ring.reset();
    Ok(())
}

