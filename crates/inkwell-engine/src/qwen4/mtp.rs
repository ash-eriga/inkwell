//! The MTP drafter (the checkpoint's `mtp.*` node) and the verify group.
//!
//! The drafter runs one full node per proposal: the entry projection off the
//! trunk's four-stream residual, the node's attention half over its own fp16
//! ring, its `MoE` half, and the head — whose argmax is the proposal. A chain
//! of `k` proposals feeds each link the previous node's own output residual.
//!
//! The verify group runs `k + 1` rows (the anchor token plus the drafts)
//! through one layer-major pass, accepts the longest prefix of drafts the
//! trunk's own argmax reproduces, and gives back every store row `a + 1..`
//! touched: KV/QSA marks, the conv rings' per-row snapshots, the Engram
//! history, and the `DeltaNet` pending slots (folded in ascending order for
//! the accepted prefix, which leaves exactly the state `a` committed steps
//! write).

use inkwell_core::{Error, Result};
use inkwell_cuda::arena::{DeviceSlice, PinnedBlock};
use inkwell_cuda::qwen4 as k;
use inkwell_cuda::stream::CudaStream;
use inkwell_cuda::sys;

use std::time::{Duration, Instant};

use super::profile;
use super::state::{MTP_KV_POS, RowMarks};
use super::step;
use super::Engine;

/// Rows of the shared head the drafter scores (`INKWELL_DRAFT_VOCAB`, `0`
/// for the whole head). A proposal the verifier rejects costs nothing but
/// time, so a shorter prefix can only lower acceptance, never change a
/// token.
#[must_use]
pub fn draft_vocab(engine: &Engine) -> usize {
    draft_vocab_rows(engine.w.config.vocab as usize)
}

/// [`draft_vocab`] without an engine handle (the loader needs it first).
#[must_use]
pub(crate) fn draft_vocab_rows(vocab: usize) -> usize {
    let v = inkwell_core::runtime_config::startup_var("INKWELL_DRAFT_VOCAB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(32_768);
    if v == 0 {
        vocab
    } else {
        v.min(vocab)
    }
}

fn victim_count(len: usize, drafts: usize) -> usize {
    (len + drafts).saturating_sub(MTP_KV_POS)
}

#[test]
fn wrap_backup_covers_all_accepted_prefixes() {
    assert_eq!(ALPHA[super::MAX_DRAFTS - 1], "alpha_4");
    assert_eq!(super::MAX_ROWS, 5);
    for len in 8190..=8192 {
        let head = MTP_KV_POS - 2;
        let original: Vec<_> = (0..MTP_KV_POS).collect();
        let mut speculative = original.clone();
        for j in 0..super::MAX_DRAFTS {
            speculative[(head + len + j) % MTP_KV_POS] = usize::MAX;
        }
        for j in 0..victim_count(len, super::MAX_DRAFTS) {
            let slot = (head + j) % MTP_KV_POS;
            speculative[slot] = original[slot];
        }
        for accepted in 0..=super::MAX_DRAFTS {
            let live = len + accepted + 1;
            let evicted = live.saturating_sub(MTP_KV_POS);
            let mut replay = speculative.clone();
            for j in 0..=accepted {
                replay[(head + len + j) % MTP_KV_POS] = 10000 + j;
            }
            for j in evicted..live {
                let slot = (head + j) % MTP_KV_POS;
                assert_eq!(replay[slot], if j < len { original[slot] } else { 10000 + j - len });
            }
        }
    }
}

/// One verify group's outcome.
#[derive(Debug)]
pub struct GroupOut {
    /// the tokens the group committed (the anchor first)
    pub emitted: Vec<u32>,
    /// the trunk's own next token (the next group's anchor)
    pub next: u32,
}

/// Per-position acceptance counter names for the profile dump.
const ALPHA: [&str; super::MAX_DRAFTS] = ["alpha_1", "alpha_2", "alpha_3", "alpha_4"];

// ---------------------------------------------------------------------------
// The drafter's node, on row 0 of the engine's scratch.
// ---------------------------------------------------------------------------

/// Point the drafter's residual input at a device plane (D2D).
pub(crate) fn set_res_in(e: &mut Engine, res: &DeviceSlice) -> Result<()> {
    let dst = e.scratch.row("m_res_in", 0);
    k::conv_copy(&dst, res, 8192, &e.gpu.streams.compute)
}

/// Upload one token's embedding row (broadcast over the four streams).
pub(crate) fn upload_emb(e: &mut Engine, token: u32) -> Result<()> {
    let block = emb_host_block(e, token, false)?;
    let dst = e.scratch.row("m_emb", 0);
    // The m_emb row is a live device buffer of 8192 f32. The sync bounds the
    // transfer before the ring rewinds: a later refill of the same pinned
    // bytes must not race the copy still in flight.
    sys::memcpy_async(
        dst.as_ptr().cast(),
        block.ptr().cast(),
        8192 * 4,
        sys::MEMCPY_H2D,
        e.gpu.streams.compute.raw(),
    )?;
    e.gpu.streams.compute.synchronize()?;
    e.ring.reset();
    Ok(())
}

/// [`upload_emb`] for the draft chain: the same fill and copy, staged in a
/// `chain_ring` slot that is not reused before the group's verdict sync, so
/// no stream drain is needed. The copy is in-stream ordered ahead of the
/// entry kernels that read `m_emb`.
fn upload_emb_async(e: &mut Engine, token: u32) -> Result<()> {
    let block = emb_host_block(e, token, true)?;
    let dst = e.scratch.row("m_emb", 0);
    sys::memcpy_async(
        dst.as_ptr().cast(),
        block.ptr().cast(),
        8192 * 4,
        sys::MEMCPY_H2D,
        e.gpu.streams.compute.raw(),
    )
}

/// Fill a freshly staged pinned block with `token`'s embedding row
/// (broadcast over the four streams). `chain` stages in the draft chain's
/// own ring (reset once per verify group); otherwise the staging goes
/// through the main ring and the caller synchronizes before rewinding.
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "`chain` splits the draft chain's wait-free staging from the synced main-ring path, one call site each"
)]
fn emb_host_block(e: &mut Engine, token: u32, chain: bool) -> Result<PinnedBlock> {
    let emb = e.w.global.embed.clone();
    let data = e.w.dir.data(&emb)?;
    let row_b = e.w.config.n_embd as usize * 2;
    let at = token as usize * row_b;
    if at + row_b > data.len() {
        return Err(Error::Format(format!("token {token} past the embedding table")));
    }
    let mut vals = [0.0f32; 2048];
    for (i, c) in data[at..at + row_b].as_chunks::<2>().0.iter().enumerate() {
        vals[i] = super::bf16_to_f32(u16::from_le_bytes(*c));
    }
    let mut block = if chain {
        e.chain_ring.alloc(8192 * 4)?
    } else {
        e.ring.alloc(8192 * 4)?
    };
    let host = block.as_mut_slice();
    for s in 0..k::HC_MULT {
        for (i, v) in vals.iter().enumerate() {
            let at = (s * 2048 + i) * 4;
            host[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    Ok(block)
}

/// The drafter's entry: `[enorm(e) ; hnorm(res)_s]` through the two entry
/// matrices, per stream, combined in one pass.
fn entry(e: &mut Engine) -> Result<()> {
    let m = &e.w.mtp;
    let res_in = e.scratch.row("m_res_in", 0);
    let xn = e.scratch.row("m_xn", 0);
    let cat = e.scratch.row("m_cat", 0);
    let mvec = e.scratch.row("m_mvec", 0);
    let res_a0 = e.scratch.row("m_res_a", 0);
    k::grouped_norm(
        &res_in,
        &m.norm_hidden.w,
        &xn,
        k::HC_MULT,
        k::HC_MULT,
        k::N_EMBD,
        e.w.config.rms_eps,
        k::NormReduce::Parallel,
        &e.gpu.streams.compute,
    )?;
    // enorm(e) into cat[0..2048] (one 2048-wide stream)
    k::grouped_norm(
        &e.scratch.row("m_emb", 0),
        &m.norm_embed.w,
        &cat,
        1,
        1,
        k::N_EMBD,
        e.w.config.rms_eps,
        k::NormReduce::Parallel,
        &e.gpu.streams.compute,
    )?;
    let t2 = e.scratch.row("t2", 0);
    let xh = e.scratch.row("xh", 0);
    let one = e.plan.one;
    step::exl3_proj(
        &m.fc_embedding,
        &cat,
        &xh,
        &t2,
        &mvec,
        1,
        None,
        &e.gpu.streams.compute,
    )?;
    for s in 0..k::HC_MULT {
        // hidden half of cat = this stream's normalized residual
        // SAFETY: both slices are live planes inside the same arena.
        unsafe {
            sys::memcpy_async(
                cat.as_ptr().add(2048 * 4).cast(),
                xn.as_ptr().add(s * 2048 * 4).cast(),
                2048 * 4,
                sys::MEMCPY_D2D,
                e.gpu.streams.compute.raw(),
            )?;
        }
        // res_a[s] = fc_hidden @ hidden + fc_embedding @ emb, one combine
        step::exl3_proj(
            &m.fc_hidden,
            &cat.range(2048 * 4, 2048 * 4),
            &xh,
            &t2,
            &res_a0.range(s * 2048 * 4, 2048 * 4),
            1,
            None,
            &e.gpu.streams.compute,
        )?;
        k::moe_combine(
            &res_a0.range(s * 2048 * 4, 2048 * 4),
            &one,
            Some(&mvec),
            &res_a0.range(s * 2048 * 4, 2048 * 4),
            k::N_EMBD,
            1,
            1,
            &e.gpu.streams.compute,
        )?;
    }
    Ok(())
}

/// One of the node's hyper-connection mixers; returns the raw inject row.
fn hc_mix_one(e: &mut Engine, which: usize, src: &DeviceSlice) -> Result<DeviceSlice> {
    let l = &e.w.mtp.layer;
    let norm = &l.hc_norm[which];
    let down = &l.hc_down[which];
    let up = &l.hc_up[which];
    let inject = &l.inject[which];
    let xn = e.scratch.row("m_xn", 0);
    let li = e.scratch.row("li_rank", 0);
    let inj = e.scratch.row("li_inj", 0);
    let gate = e.scratch.row("m_gate", 0);
    let mixed = e.scratch.row("m_mixed", 0);
    k::grouped_norm(
        src,
        &norm.w,
        &xn,
        k::HC_MULT,
        k::HC_MULT,
        k::N_EMBD,
        e.w.config.rms_eps,
        k::NormReduce::Parallel,
        &e.gpu.streams.compute,
    )?;
    let dir = &e.w.dir;
    let ring = &mut e.ring;
    let s = &e.gpu.streams.compute;
    super::glue::gemv_f16(dir, down, &xn, &li, 1, k::HC_RANK, 8192, ring, s)?;
    super::glue::gemv_f16(dir, inject, &xn, &inj, 1, k::HC_MULT, 8192, ring, s)?;
    k::hc_pre_act(&li, 1, k::HC_RANK, k::HC_RANK, 0.25, s)?;
    super::glue::gemv_f16(dir, up, &li, &gate, 1, k::HC_MULT * k::N_EMBD, k::HC_RANK, ring, s)?;
    k::hc_pre(&xn, &gate, &mixed, 1, k::N_EMBD, k::HC_MULT, 0.25, s)?;
    Ok(inj)
}

/// The node's attention prefix: q/k/v, prep at `pos`, and the ring append.
fn attn_prefix(e: &mut Engine, pos: usize, slot: usize) -> Result<()> {
    let l = &e.w.mtp.layer;
    let q_proj = l
        .q_proj
        .as_ref()
        .ok_or_else(|| Error::Invalid("mtp node without q_proj".to_owned()))?;
    let k_proj = l
        .k_proj
        .as_ref()
        .ok_or_else(|| Error::Invalid("mtp node without k_proj".to_owned()))?;
    let v_proj = l
        .v_proj
        .as_ref()
        .ok_or_else(|| Error::Invalid("mtp node without v_proj".to_owned()))?;
    let q_norm = l
        .q_norm
        .as_ref()
        .ok_or_else(|| Error::Invalid("mtp node without q_norm".to_owned()))?;
    let k_norm = l
        .k_norm
        .as_ref()
        .ok_or_else(|| Error::Invalid("mtp node without k_norm".to_owned()))?;
    let mixed = e.scratch.row("m_mixed", 0);
    let qfull = e.scratch.row("qfull", 0);
    let kk = e.scratch.row("kk", 0);
    let vv = e.scratch.row("vv", 0);
    let xh = e.scratch.row("xh", 0);
    let t_wide = e.scratch.row("t_wide", 0);
    let t1 = e.scratch.row("t1", 0);
    let q = e.scratch.row("q", 0);
    let gsig = e.scratch.row("gsig", 0);
    let s = &e.gpu.streams.compute;
    step::exl3_proj(q_proj, &mixed, &xh, &t_wide, &qfull, 1, None, s)?;
    step::exl3_proj(k_proj, &mixed, &xh, &t1, &kk, 1, None, s)?;
    step::exl3_proj(v_proj, &mixed, &xh, &t1, &vv, 1, None, s)?;
    k::attn_qk_prep(
        &qfull,
        &q_norm.w,
        &kk,
        &k_norm.w,
        &q,
        &kk,
        &gsig,
        &e.plan.freq,
        pos,
        k::N_HEAD,
        k::N_HEAD_KV,
        k::HEAD_DIM,
        k::N_ROT,
        e.w.config.rms_eps,
        s,
    )?;
    let cell_b = super::state::MTP_CELL;
    super::glue::kv_pack_f16(
        &e.plan.mtp_kv.range(slot * cell_b, cell_b),
        &kk,
        &vv,
        k::N_HEAD_KV,
        k::HEAD_DIM,
        1,
        k::N_HEAD_KV * k::HEAD_DIM,
        k::N_HEAD_KV * k::HEAD_DIM,
        &mut e.ring,
        s,
    )
}

/// The node's attention output half: attend over the ring, `out_proj`, post.
fn attend(e: &mut Engine, inj: &DeviceSlice, input: CellInput) -> Result<()> {
    let chain = input == CellInput::Chain;
    let len = e.sess.mtp_len + 1;
    // the ring in chronological order; page_tokens = 1 maps a page id to a slot
    let mut cells = Vec::with_capacity(len);
    for j in 0..len {
        cells.push(i32::try_from((e.sess.mtp_head + j) % MTP_KV_POS).unwrap_or(0));
    }
    let mut block = if chain {
        // Draft-chain staging: the ids slot is not reused before the group's
        // verdict sync, and the copy is in-stream ordered ahead of the
        // `attn_fp16` that reads it, so no drain is needed.
        let mut ids = e.chain_ring.alloc(cells.len() * 4)?;
        for (v, c) in ids.as_mut_slice().as_chunks_mut::<4>().0.iter_mut().zip(&cells) {
            *v = c.to_le_bytes();
        }
        sys::memcpy_async(
            e.scratch.row("sel_ids", 0).as_ptr().cast(),
            ids.ptr().cast(),
            cells.len() * 4,
            sys::MEMCPY_H2D,
            e.gpu.streams.compute.raw(),
        )?;
        return attend_body(e, inj, &e.scratch.row("sel_ids", 0), len);
    } else {
        e.ring.alloc(cells.len() * 4)?
    };
    for (v, c) in block.as_mut_slice().as_chunks_mut::<4>().0.iter_mut().zip(&cells) {
        *v = c.to_le_bytes();
    }
    let ids = e.scratch.row("sel_ids", 0);
    // The ids plane holds 2056 i32. The sync bounds the transfer before the
    // ring rewinds: a later refill of the same pinned bytes must not race
    // the copy still in flight.
    sys::memcpy_async(
        ids.as_ptr().cast(),
        block.ptr().cast(),
        cells.len() * 4,
        sys::MEMCPY_H2D,
        e.gpu.streams.compute.raw(),
    )?;
    e.gpu.streams.compute.synchronize()?;
    e.ring.reset();
    attend_body(e, inj, &ids, len)
}

/// The attention read and output projection, after `attend` placed the
/// selected cell ids.
fn attend_body(e: &mut Engine, inj: &DeviceSlice, ids: &DeviceSlice, len: usize) -> Result<()> {
    let o_proj = e
        .w
        .mtp
        .layer
        .o_proj
        .as_ref()
        .ok_or_else(|| Error::Invalid("mtp node without o_proj".to_owned()))?;
    let q = e.scratch.row("q", 0);
    let gsig = e.scratch.row("gsig", 0);
    let attn_out = e.scratch.row("attn_out", 0);
    let y = e.scratch.row("y", 0);
    let xh = e.scratch.row("xh", 0);
    let t2 = e.scratch.row("t2", 0);
    let res_a = e.scratch.all("m_res_a");
    let s = &e.gpu.streams.compute;
    k::attn_fp16(
        &e.plan.mtp_kv,
        &e.plan.mtp_bt,
        1,
        ids,
        len,
        MTP_KV_POS,
        &q,
        &gsig,
        &attn_out,
        k::N_HEAD,
        k::N_HEAD_KV,
        k::HEAD_DIM,
        k::ATTN_SCALE,
        &e.plan.attn_scr,
        s,
    )?;
    step::exl3_proj(o_proj, &attn_out, &xh, &t2, &y, 1, None, s)?;
    k::hc_post(
        &res_a,
        &y,
        inj,
        1,
        k::N_EMBD,
        k::HC_MULT,
        0.25,
        s,
    )
}

/// The node's `MoE` half (router, routed experts off the MTP bank, shared
/// expert, combine, post).
fn moe_half(e: &mut Engine, inj: &DeviceSlice) -> Result<()> {
    let l = &e.w.mtp.layer;
    let mixed = e.scratch.row("m_mixed", 0);
    let router = e.scratch.row("router", 0);
    let ids = e.scratch.row("moe_ids", 0);
    let wts = e.scratch.row("moe_w", 0);
    let s = &e.gpu.streams.compute;
    super::glue::gemv_f16(
        &e.w.dir,
        &l.router,
        &mixed,
        &router,
        1,
        k::N_EXPERT,
        k::N_EMBD,
        &mut e.ring,
        s,
    )?;
    k::moe_route(
        &router,
        &ids,
        &wts,
        k::N_EXPERT,
        k::N_EXPERT_USE,
        1,
        k::RouterGate::Softmax,
        None,
        s,
    )?;
    // resolve early: the staging below overlaps the shared expert's compute
    let route = super::moe::route_ids(
        &mut e.mtp_pager,
        0,
        &ids,
        1,
        k::N_EXPERT_USE,
        &mut e.ring,
        s,
    )?;
    // shared expert
    let sh_gu = e.scratch.row("sh_gu", 0);
    let sh_act = e.scratch.row("sh_act", 0);
    let sh_y = e.scratch.row("sh_y", 0);
    let xh = e.scratch.row("xh", 0);
    let t1 = e.scratch.row("t1", 0);
    let t2 = e.scratch.row("t2", 0);
    step::exl3_proj(&l.sh_g, &mixed, &xh, &t1, &sh_gu.range(0, 512 * 4), 1, None, s)?;
    step::exl3_proj(&l.sh_u, &mixed, &xh, &t1, &sh_gu.range(512 * 4, 512 * 4), 1, None, s)?;
    exl3_swiglu(e, &sh_act, &sh_gu)?;
    step::exl3_proj(&l.sh_d, &sh_act, &xh, &t2, &sh_y, 1, None, s)?;
    let sg = e.scratch.row("gate", 0);
    super::glue::gemv_f16(
        &e.w.dir,
        &l.shexp_gate,
        &mixed,
        &sg,
        1,
        1,
        k::N_EMBD,
        &mut e.ring,
        s,
    )?;
    super::glue::gate_mul_f32(&sg, &sh_y, &sh_y, 1, k::N_EMBD, &mut e.ring, s)?;
    // routed experts through the drafter's own bank
    let dn = e.scratch.all("moe_dn");
    super::moe::experts_forward(
        &route,
        &e.mtp_sources,
        &e.w,
        &e.plan.mtp_bank,
        0,
        &e.w.mtp_expert_geom,
        &mixed,
        &dn,
        1,
        k::N_EXPERT_USE,
        &mut e.ring,
        &e.gpu.streams.h2d,
        s,
        &e.h2d_ev,
        &e.scratch,
        None,
    )?;
    let y = e.scratch.row("y", 0);
    k::moe_combine(
        &dn,
        &wts,
        Some(&sh_y),
        &y,
        k::N_EMBD,
        k::N_EXPERT_USE,
        1,
        s,
    )?;
    let res_a = e.scratch.all("m_res_a");
    k::hc_post(&res_a, &y, inj, 1, k::N_EMBD, k::HC_MULT, 0.25, s)
}

/// `exl3::swiglu_pair` over the node's single row.
fn exl3_swiglu(e: &Engine, act: &DeviceSlice, gu: &DeviceSlice) -> Result<()> {
    inkwell_cuda::exl3::swiglu_pair(act, gu, 1, 512, &e.gpu.streams.compute)
}

/// The node's head: mixer, `lm_head` prefix, argmax.
#[expect(
    clippy::many_single_char_names,
    reason = "e/m/s/g/v are the engine, node, stream, head mixer and logits"
)]
fn head_logits(e: &mut Engine) -> Result<(inkwell_cuda::DeviceSlice, usize)> {
    let m = &e.w.mtp;
    let res_a = e.scratch.all("m_res_a");
    let xn = e.scratch.row("m_xn", 0);
    let li = e.scratch.row("head_li", 0);
    let gate = e.scratch.row("m_gate", 0);
    let hidden = e.scratch.row("hidden", 0);
    let xh = e.scratch.row("xh", 0);
    let t_head = e.scratch.row("t_head", 0);
    let logits = e.scratch.row("logits", 0);
    let s = &e.gpu.streams.compute;
    // The compacted prefix head when one was built; its `n` is the draft
    // vocab, so the argmax width follows it.
    let dh = e.plan.draft_head;
    let dv = dh.as_ref().map_or_else(
        || draft_vocab_rows(e.w.config.vocab as usize),
        |h| h.n,
    );
    k::grouped_norm(
        &res_a,
        &m.head_norm.w,
        &xn,
        k::HC_MULT,
        k::HC_MULT,
        k::N_EMBD,
        e.w.config.rms_eps,
        k::NormReduce::Parallel,
        s,
    )?;
    super::glue::gemv_f16(
        &e.w.dir,
        &m.head_down,
        &xn,
        &li,
        1,
        k::HC_RANK,
        8192,
        &mut e.ring,
        s,
    )?;
    k::hc_pre_act(&li, 1, k::HC_RANK, k::HC_RANK, 0.25, s)?;
    super::glue::gemv_f16(
        &e.w.dir,
        &m.head_up,
        &li,
        &gate,
        1,
        k::HC_MULT * k::N_EMBD,
        k::HC_RANK,
        &mut e.ring,
        s,
    )?;
    k::hc_pre(&xn, &gate, &hidden, 1, k::N_EMBD, k::HC_MULT, 0.25, s)?;
    let g = &e.w.global;
    let logits_dv = logits.range(0, dv * 4);
    match &dh {
        // The compacted prefix: only `dv` output rows exist to compute.
        Some(h) => step::exl3_proj(h, &hidden, &xh, &t_head, &logits_dv, 1, None, s)?,
        None => step::exl3_proj(&g.lm_head, &hidden, &xh, &t_head, &logits_dv, 1, None, s)?,
    }
    Ok((logits_dv, dv))
}

fn head_one(e: &mut Engine) -> Result<DraftToken> {
    let (logits_dv, dv) = head_logits(e)?;
    let argmax_p = e.scratch.row("argmax", 0);
    let s = &e.gpu.streams.compute;
    let argmax_val = e.scratch.row("argmax_val", 0);
    super::glue::argmax_rows(&logits_dv, &argmax_p, &argmax_val, dv, 1, &mut e.ring, s)?;
    // (no ring rewind here: a pending MoE fill copy may still be in flight;
    // the group's verdict sync below is the safe drain point)
    issue_token_readback(e, &argmax_p)
}

/// A draft token still in flight: the 4-byte readback is armed and issued;
/// [`DraftToken::take`] spins until it lands.
struct DraftToken {
    slot: PinnedBlock,
}

impl DraftToken {
    /// Spin until the drafter's argmax reaches the host. A token id can
    /// never be `u32::MAX`, so the sentinel proves the copy landed; after
    /// 50 ms one full-stream drain guards against a wedged copy.
    fn take(self, s: &CudaStream) -> Result<u32> {
        #[expect(
            clippy::cast_ptr_alignment,
            reason = "the slot is a 256-byte aligned ring block; the 4-byte word is aligned"
        )]
        let p = self.slot.ptr().cast::<u32>();
        let deadline = Instant::now() + Duration::from_millis(50);
        loop {
            // SAFETY: a live pinned 4-byte slot; device writes to pinned
            // host memory are cache-coherent on x86.
            let v = unsafe { p.read_volatile() };
            if v != u32::MAX {
                return Ok(u32::from_le(v));
            }
            if Instant::now() >= deadline {
                s.synchronize()?;
                // SAFETY: as above.
                let value = u32::from_le(unsafe { p.read_volatile() });
                return (value != u32::MAX).then_some(value)
                    .ok_or_else(|| Error::Invalid("missing MTP proposal readback".into()));
            }
            std::hint::spin_loop();
        }
    }
}

/// Arm a `chain_ring` slot and issue the argmax word's D2H into it. The
/// slot is not reused before the group's verdict sync, so the caller may
/// keep enqueueing work and collect the value with [`DraftToken::take`].
fn issue_token_readback(e: &mut Engine, plane: &DeviceSlice) -> Result<DraftToken> {
    let mut slot = e.chain_ring.alloc(4)?;
    slot.as_mut_slice()[..4].copy_from_slice(&u32::MAX.to_le_bytes());
    sys::memcpy_async(
        slot.ptr().cast(),
        plane.as_const_ptr().cast(),
        4,
        sys::MEMCPY_D2H,
        e.gpu.streams.compute.raw(),
    )?;
    Ok(DraftToken { slot })
}

/// One draft node: the entry, the attention half (its own ring append), the
/// `MoE` half and the head; the proposal lands in the returned
/// [`DraftToken`] (the next link's residual hand-off is enqueued first, so
/// only the 4-byte argmax copy separates the nodes).
///
/// # Errors
/// Any kernel failure.
fn draft_node(e: &mut Engine, token: u32, pos: usize) -> Result<()> {
    // ring bookkeeping: the node appends at `base + len`
    if e.sess.mtp_len == 0 {
        e.sess.mtp_base = pos;
    }
    if e.sess.mtp_len == MTP_KV_POS {
        e.sess.mtp_head = (e.sess.mtp_head + 1) % MTP_KV_POS;
        e.sess.mtp_len -= 1;
        e.sess.mtp_base += 1;
    }
    let slot = (e.sess.mtp_head + e.sess.mtp_len) % MTP_KV_POS;
    upload_emb_async(e, token)?;
    entry(e)?;
    profile::mark("d_entry", &e.gpu.streams.compute)?;
    let inj = hc_mix_one(e, 0, &e.scratch.all("m_res_a"))?;
    attn_prefix(e, pos, slot)?;
    profile::mark("d_qkv", &e.gpu.streams.compute)?;
    attend(e, &inj, CellInput::Chain)?;
    profile::mark("d_attend", &e.gpu.streams.compute)?;
    // hc_post wrote the attention half in place, so the FFN half mixes the
    // same plane.
    let inj2 = hc_mix_one(e, 1, &e.scratch.all("m_res_a"))?;
    moe_half(e, &inj2)?;
    profile::mark("d_moe", &e.gpu.streams.compute)?;
    Ok(())
}

fn finish_node(e: &mut Engine) -> Result<()> {
    // The link's residual hand-off needs no token: enqueue the D2D while the
    // argmax copy is in flight, then spin for the proposal.
    let res_a = e.scratch.all("m_res_a");
    set_res_in(e, &res_a)?;
    profile::mark("d_head", &e.gpu.streams.compute)?;
    e.sess.mtp_len += 1;
    Ok(())
}

fn draft_next(e: &mut Engine, token: u32, pos: usize) -> Result<DraftToken> {
    draft_node(e, token, pos)?;
    let pending = head_one(e)?;
    finish_node(e)?;
    Ok(pending)
}

/// `k` proposals ahead of `pos`, one node pass each. Link 0 conditions on
/// the trunk's residual; every later link on the previous node's own output.
///
/// # Errors
/// Any kernel failure.
pub fn draft_chain(e: &mut Engine, token: u32, pos: usize, k: usize, out: &mut Vec<u32>) -> Result<()> {
    out.clear();
    let mut tok = token;
    for j in 0..k {
        let pending = draft_next(e, tok, pos + j)?;
        let d = pending.take(&e.gpu.streams.compute)?;
        out.push(d);
        tok = d;
    }
    Ok(())
}

/// Append the KV cell for `token` at `pos` without proposing: the node's
/// prefix only (entry, attention mixer, q/k/v, prep, append).
///
/// # Errors
/// Any kernel failure.
pub fn push_cell(e: &mut Engine, token: u32, pos: usize) -> Result<()> {
    push_cell_impl(e, token, pos, CellInput::Single)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CellInput { Single, Chain }

fn push_cell_impl(e: &mut Engine, token: u32, pos: usize, input: CellInput) -> Result<()> {
    let chain = input == CellInput::Chain;
    if e.sess.mtp_len == 0 {
        e.sess.mtp_base = pos;
    }
    if e.sess.mtp_len == MTP_KV_POS {
        e.sess.mtp_head = (e.sess.mtp_head + 1) % MTP_KV_POS;
        e.sess.mtp_len -= 1;
        e.sess.mtp_base += 1;
    }
    let slot = (e.sess.mtp_head + e.sess.mtp_len) % MTP_KV_POS;
    if chain { upload_emb_async(e, token)?; } else { upload_emb(e, token)?; }
    entry(e)?;
    let inj = hc_mix_one(e, 0, &e.scratch.all("m_res_a"))?;
    attn_prefix(e, pos, slot)?;
    let _ = inj;
    e.sess.mtp_len += 1;
    Ok(())
}

/// Drop every KV entry at or after `pos`; a rejected speculation reuses
/// those positions.
pub fn rollback(e: &mut Engine, pos: usize) {
    if pos <= e.sess.mtp_base {
        e.sess.mtp_head = 0;
        e.sess.mtp_len = 0;
        e.sess.mtp_base = 0;
        return;
    }
    if pos < e.sess.mtp_base + e.sess.mtp_len {
        e.sess.mtp_len = pos - e.sess.mtp_base;
    }
}

/// Empty the drafter's window.
pub fn reset(e: &mut Engine) {
    e.sess.mtp_head = 0;
    e.sess.mtp_len = 0;
    e.sess.mtp_base = 0;
}

// ---------------------------------------------------------------------------
// The verify group.
// ---------------------------------------------------------------------------

/// Fold `n_slots` withheld `DeltaNet` updates into every recurrent layer's
/// state, ascending (the accepted prefix's rows, slot `r - 1` = row `r`).
///
/// # Errors
/// Any kernel failure.
pub fn fold(e: &mut Engine, n_slots: usize) -> Result<()> {
    let s = &e.gpu.streams.compute;
    for st in e.plan.rec.iter_mut().flatten() {
        for slot in 0..n_slots {
            k::deltanet_fold(
                &st.state,
                &st.pending.range(
                    slot * k::DELTANET_PENDING * 4,
                    k::DELTANET_PENDING * 4,
                ),
                k::SSM_N_K_HEAD,
                k::SSM_N_V_HEAD,
                s,
            )?;
        }
    }
    Ok(())
}

/// Give back everything rows `a + 1..` of the last verify batch wrote,
/// leaving the engine where row `a` left it.
fn undo(e: &mut Engine, a: usize, marks: &RowMarks) -> Result<()> {
    let s = &e.gpu.streams.compute;
    let conv_f = (k::SSM_CONV_K - 1) * k::SSM_CONV_CHANNELS;
    let mut ai = 0usize;
    for (il, layer) in e.plan.attn.iter_mut().enumerate() {
        let Some(st) = layer.as_mut() else { continue };
        let _ = il;
        if let Some(m) = marks.rows.get(a).and_then(|r| r.get(ai)) {
            st.restore(*m);
        }
        ai += 1;
    }
    for st in e.plan.rec.iter_mut().flatten() {
        if let Some(snap) = st.snaps.get(a) {
            k::conv_copy(&st.conv, snap, conv_f, s)?;
        }
    }
    if let Some(dev) = e.plan.ple.as_mut() {
        if let Some(snap) = e.plan.ple_snaps.get(a) {
            k::conv_copy(&dev.hist[0], snap, 9 * 8192, s)?;
            dev.live = 0;
        }
    }
    Ok(())
}

/// One verify group at the session's next position: draft, verify in one
/// batched pass, accept the longest verified prefix, restore and fold.
///
/// # Errors
/// Any kernel failure.
pub fn group(e: &mut Engine, t0: u32) -> Result<GroupOut> {
    group_bounded(e, t0, usize::MAX)
}

pub(crate) fn group_bounded(e: &mut Engine, t0: u32, max_drafts: usize) -> Result<GroupOut> {
    group_impl(e, t0, max_drafts, None)
}

pub(crate) struct Sampling<'a> {
    pub sampler: &'a inkwell_sampler::Sampler,
    pub penalties: &'a inkwell_sampler::Penalties,
    pub rng: &'a mut inkwell_sampler::Rng,
    pub scratch: &'a mut inkwell_sampler::SamplerScratch,
    pub recent: &'a [u32],
}

fn read_sample_logits(e: &mut Engine, src: &inkwell_cuda::DeviceSlice, n: usize) -> Result<Vec<f32>> {
    e.copy_to_host(src, n * 4)
}

#[allow(clippy::too_many_lines)]
pub(crate) fn group_impl(e: &mut Engine, t0: u32, max_drafts: usize, mut sampling: Option<Sampling<'_>>) -> Result<GroupOut> {
    let pos = e.sess.tokens.len();
    super::check_context(e.plan.ctx_cap, pos, 1)?;
    let kd = if sampling.is_some() && e.force_reject { 0 } else {
        e.drafts.min(max_drafts).min(e.plan.ctx_cap - pos - 1)
    };
    if e.reclaim_mtp && kd > 0 {
        return Err(Error::Invalid("MTP bank was reclaimed at engine startup".to_owned()));
    }
    let mut proposals = Vec::new();
    let mut drafts: Vec<u32> = Vec::with_capacity(kd);
    let original = (e.sess.mtp_base, e.sess.mtp_head, e.sess.mtp_len);
    let victims = victim_count(original.2, kd);
    let anchor = e.scratch.all("m_anchor");
    let backup = e.scratch.all("m_victims");
    let cell = super::state::MTP_CELL;
    if kd > 0 {
        k::conv_copy(&anchor, &e.scratch.row("m_res_in", 0), 8192, &e.gpu.streams.compute)?;
        for j in 0..victims {
            let slot = (original.1 + j) % MTP_KV_POS;
            k::conv_copy(&backup.range(j * cell, cell), &e.plan.mtp_kv.range(slot * cell, cell),
                cell / 4, &e.gpu.streams.compute)?;
        }
        if let Some(s) = sampling.as_mut() {
            let mut recent = s.recent[s.recent.len().saturating_sub(s.penalties.last_n)..].to_vec();
            let mut tok = t0;
            for j in 0..kd {
                draft_node(e, tok, pos + j)?;
                let (plane, n) = head_logits(e)?;
                finish_node(e)?;
                let mut logits = read_sample_logits(e, &plane, n)?;
                e.chain_ring.reset();
                inkwell_sampler::apply_penalties(&mut logits, &recent, s.penalties);
                let q = s.sampler.distribution(&logits, s.scratch);
                tok = q.sample(s.rng);
                proposals.push(q);
                drafts.push(tok);
                recent.push(tok);
            }
        } else {
            draft_chain(e, t0, pos, kd, &mut drafts)?;
        }
    }
    let mut rows_tokens = vec![t0];
    rows_tokens.extend_from_slice(&drafts);
    let rows = rows_tokens.len();
    let mut marks = RowMarks::new(rows);
    step_forward_marked(e, &rows_tokens, pos, &mut marks)?;
    let (hits, a, next) = if let Some(s) = sampling {
        let n = e.scratch.width("logits");
        let plane = e.scratch.all("logits");
        let mut logits = read_sample_logits(e, &plane, rows * n)?;
        e.chain_ring.reset();
        let mut recent = s.recent[s.recent.len().saturating_sub(s.penalties.last_n)..].to_vec();
        let mut accepted = 0;
        let mut next = 0;
        for (j, row) in logits.chunks_exact_mut(n).enumerate() {
            inkwell_sampler::apply_penalties(row, &recent, s.penalties);
            let p = s.sampler.distribution(row, s.scratch);
            if j == kd { next = p.sample(s.rng); break; }
            match p.verify(&proposals[j], drafts[j], s.rng) {
                Ok(()) => { accepted += 1; recent.push(drafts[j]); }
                Err(token) => { next = token; break; }
            }
        }
        (accepted, accepted, next)
    } else {
        // verdicts: the trunk's own argmax per row, in one batched readback —
        // this sync is the group's single full-stream drain, and it retires
        // every chain_ring transfer staged by the draft chain before the rewind.
        let vb = e.chain_ring.alloc(rows * 4)?;
        sys::memcpy_async(
            vb.ptr().cast(), e.scratch.all("argmax").as_const_ptr().cast(), rows * 4,
            sys::MEMCPY_D2H, e.gpu.streams.compute.raw(),
        )?;
        e.gpu.streams.compute.synchronize()?;
        let verdict: Vec<u32> = vb.as_slice()[..rows * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        e.chain_ring.reset();
        let mut hits = 0usize;
        while hits < kd && verdict[hits] == drafts[hits] {
            hits += 1;
        }
        let accepted = if e.force_reject { 0 } else { hits };
        (hits, accepted, verdict[accepted])
    };
    profile::count("groups", 1);
    profile::count("drafts_proposed", kd as u64);
    profile::count("tokens_emitted", (a + 1) as u64);
    for (j, name) in ALPHA.iter().enumerate().take(kd) {
        // alpha_j = P(the trunk reproduces draft j); the denominator is
        // `groups` (the chain always proposes all kd drafts), so the dump's
        // alpha_j = hits_j / groups.
        profile::count(name, 0);
        if j < hits {
            profile::count(name, 1);
        }
    }
    if a + 1 < rows {
        undo(e, a, &marks)?;
    }
    fold(e, a)?;
    e.sess.tokens.extend_from_slice(&rows_tokens[..=a]);
    if kd > 0 {
        for j in 0..victims {
            let slot = (original.1 + j) % MTP_KV_POS;
            k::conv_copy(&e.plan.mtp_kv.range(slot * cell, cell), &backup.range(j * cell, cell),
                cell / 4, &e.gpu.streams.compute)?;
        }
        (e.sess.mtp_base, e.sess.mtp_head, e.sess.mtp_len) = original;
        set_res_in(e, &anchor)?;
        push_cell_impl(e, t0, pos, CellInput::Chain)?;
        for (j, d) in drafts[..a].iter().enumerate() {
            let res = e.scratch.row("res", j);
            set_res_in(e, &res)?;
            push_cell_impl(e, *d, pos + 1 + j, CellInput::Chain)?;
        }
    }
    let res = e.scratch.row("res", a);
    set_res_in(e, &res)?;
    let mut emitted = vec![t0];
    emitted.extend_from_slice(&drafts[..a]);
    Ok(GroupOut {
        emitted,
        next,
    })
}

/// The verify batch's pass (layers + head) with row marks collected.
fn step_forward_marked(
    e: &mut Engine,
    tokens: &[u32],
    pos0: usize,
    marks: &mut RowMarks,
) -> Result<()> {
    e.pass_marked(tokens, pos0, marks, true)
}

/// Run a sampled group with a bounded emitted prefix.
///
/// # Errors
/// Returns any model or CUDA error.
pub fn group_sampled(
    engine: &mut Engine, seed: u32, max_emit: usize, sampler: &inkwell_sampler::Sampler,
    rng: &mut inkwell_sampler::Rng, scratch: &mut inkwell_sampler::SamplerScratch, recent: &[u32],
) -> Result<GroupOut> {
    let penalties = inkwell_sampler::Penalties { repeat: 1.0, frequency: 0.0, presence: 0.0, last_n: 0 };
    group_impl(engine, seed, max_emit.saturating_sub(1), Some(Sampling { sampler, penalties: &penalties, rng, scratch, recent }))
}
