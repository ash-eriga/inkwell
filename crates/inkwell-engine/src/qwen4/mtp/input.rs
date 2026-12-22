use super::{Engine, DeviceSlice, Result, k, sys, PinnedBlock, Error, step, CellInput, MTP_KV_POS};

/// Point the drafter's residual input at a device plane (D2D).
pub(crate) fn set_res_in(e: &mut Engine, res: &DeviceSlice) -> Result<()> {
    set_res_in_body(&e.scratch, res, &e.gpu.streams.compute)
}

pub(super) fn set_res_in_body(
    scratch: &crate::qwen4::Scratch,
    res: &DeviceSlice,
    s: &inkwell_cuda::stream::CudaStream,
) -> Result<()> {
    let dst = scratch.row("m_res_in", 0);
    k::conv_copy(&dst, res, 8192, s)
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
pub(super) fn upload_emb_async(e: &mut Engine, token: u32) -> Result<()> {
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
pub(super) fn emb_host_block(e: &mut Engine, token: u32, chain: bool) -> Result<PinnedBlock> {
    let row_b = e.w.config.n_embd as usize * 2;
    let slot = token as usize % e.mtp_embed_cache.len();
    let cached = &mut e.mtp_embed_cache[slot];
    if cached.as_ref().is_none_or(|(key, _)| *key != token) {
        let data = e.w.dir.data(&e.w.global.embed)?;
        let at = token as usize * row_b;
        let raw = data.get(at..at + row_b)
            .and_then(|row| <&[u8; 4096]>::try_from(row).ok())
            .ok_or_else(|| Error::Format(format!("token {token} past the embedding table")))?;
        *cached = Some((token, Box::new(*raw)));
    }
    let mut vals = [0.0f32; 2048];
    if let Some((_, raw)) = cached {
        for (v, c) in vals.iter_mut().zip(raw.as_chunks::<2>().0) {
            *v = crate::qwen4::bf16_to_f32(u16::from_le_bytes(*c));
        }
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
pub(super) fn entry_body(
    w: &crate::qwen4::Weights,
    scratch: &crate::qwen4::Scratch,
    one: &DeviceSlice,
    s: &inkwell_cuda::stream::CudaStream,
) -> Result<()> {
    let m = &w.mtp;
    let res_in = scratch.row("m_res_in", 0);
    let xn = scratch.row("m_xn", 0);
    let cat = scratch.row("m_cat", 0);
    let mvec = scratch.row("m_mvec", 0);
    let res_a0 = scratch.row("m_res_a", 0);
    k::grouped_norm(
        &res_in,
        &m.norm_hidden.w,
        &xn,
        k::HC_MULT,
        k::HC_MULT,
        k::N_EMBD,
        w.config.rms_eps,
        k::NormReduce::ParallelF32,
        s,
    )?;
    // enorm(e) into cat[0..2048] (one 2048-wide stream)
    k::grouped_norm(
        &scratch.row("m_emb", 0),
        &m.norm_embed.w,
        &cat,
        1,
        1,
        k::N_EMBD,
        w.config.rms_eps,
        k::NormReduce::ParallelF32,
        s,
    )?;
    let t2 = scratch.row("t2", 0);
    let xh = scratch.row("xh", 0);
    step::exl3_proj(&m.fc_embedding, &cat, &xh, &t2, &mvec, 1, None, s)?;
    step::exl3_proj(
        &m.fc_hidden,
        &xn,
        &scratch.all("xh"),
        &scratch.all("t2"),
        &res_a0,
        k::HC_MULT,
        None,
        s,
    )?;
    // Single-launch broadcast add: res_a0[s] += mvec * 1.0 across all 4 streams.
    k::hc_post_w(&res_a0, &mvec, one, 1, k::N_EMBD, k::HC_MULT, s)
}

/// One of the node's hyper-connection mixers; returns the raw inject row.
pub(super) fn hc_mix_one_body(
    w: &crate::qwen4::Weights,
    scratch: &crate::qwen4::Scratch,
    ring: &mut inkwell_cuda::arena::PinnedRing,
    which: usize,
    src: &DeviceSlice,
    s: &inkwell_cuda::stream::CudaStream,
) -> Result<DeviceSlice> {
    let l = &w.mtp.layer;
    let norm = &l.hc_norm[which];
    let down = &l.hc_down[which];
    let up = &l.hc_up[which];
    let inject = &l.inject[which];
    let xn = scratch.row("m_xn", 0);
    let li = scratch.row("li_rank", 0);
    let inj = scratch.row("li_inj", 0);
    let gate = scratch.row("m_gate", 0);
    let mixed = scratch.row("m_mixed", 0);
    k::grouped_norm(
        src,
        &norm.w,
        &xn,
        k::HC_MULT,
        k::HC_MULT,
        k::N_EMBD,
        w.config.rms_eps,
        k::NormReduce::ParallelF32,
        s,
    )?;
    let dir = &w.dir;
    let down_fused = crate::qwen4::glue::try_hc_down_m(down, &xn, &li, 1, s)?;
    if !down_fused {
        crate::qwen4::glue::gemv_f16(dir, down, &xn, &li, 1, k::HC_RANK, 8192, ring, s)?;
        k::hc_pre_act(&li, 1, k::HC_RANK, k::HC_RANK, 0.25, s)?;
    }
    crate::qwen4::glue::gemv_f16(dir, inject, &xn, &inj, 1, k::HC_MULT, 8192, ring, s)?;
    #[cfg(not(feature = "host-glue"))]
    let up_fused = (up.n, up.k) == (8192, 256)
        && k::hc_up_pre_fused(&up.w, &li, &xn, &mixed, 1, s)?;
    #[cfg(feature = "host-glue")]
    let up_fused = false;
    if !up_fused {
        crate::qwen4::glue::gemv_f16(dir, up, &li, &gate, 1, k::HC_MULT * k::N_EMBD, k::HC_RANK, ring, s)?;
        k::hc_pre(&xn, &gate, &mixed, 1, k::N_EMBD, k::HC_MULT, 0.25, s)?;
    }
    Ok(inj)
}

pub(super) fn qkv_proj_body(
    w: &crate::qwen4::Weights,
    scratch: &crate::qwen4::Scratch,
    s: &inkwell_cuda::stream::CudaStream,
) -> Result<()> {
    let l = &w.mtp.layer;
    let q_proj = l.q_proj.as_ref().ok_or_else(|| Error::Invalid("mtp node without q_proj".to_owned()))?;
    let k_proj = l.k_proj.as_ref().ok_or_else(|| Error::Invalid("mtp node without k_proj".to_owned()))?;
    let v_proj = l.v_proj.as_ref().ok_or_else(|| Error::Invalid("mtp node without v_proj".to_owned()))?;
    let mixed = scratch.row("m_mixed", 0);
    let qfull = scratch.row("qfull", 0);
    let kk = scratch.row("kk", 0);
    let vv = scratch.row("vv", 0);
    let xh = scratch.row("xh", 0);
    let t_wide = scratch.row("t_wide", 0);
    let t1 = scratch.row("t1", 0);
    step::exl3_proj(q_proj, &mixed, &xh, &t_wide, &qfull, 1, None, s)?;
    step::exl3_proj(k_proj, &mixed, &xh, &t1, &kk, 1, None, s)?;
    step::exl3_proj(v_proj, &mixed, &xh, &t1, &vv, 1, None, s)
}

/// Static drafter prefix graph D0: entry + hc_mix(0) + q/k/v projections.
pub(super) fn run_d0(e: &mut Engine) -> Result<DeviceSlice> {
    let graphs_on = cfg!(not(feature = "host-glue")) && e.plan.graphs.on();
    let res_a = e.scratch.all("m_res_a");
    let inj = e.scratch.row("li_inj", 0);
    step::run_seg(
        &mut e.plan.graphs,
        (u32::MAX, 0, 0),
        &e.gpu.streams.compute,
        graphs_on,
        || {
            entry_body(&e.w, &e.scratch, &e.plan.one, &e.gpu.streams.compute)?;
            let _ = hc_mix_one_body(&e.w, &e.scratch, &mut e.ring, 0, &res_a, &e.gpu.streams.compute)?;
            qkv_proj_body(&e.w, &e.scratch, &e.gpu.streams.compute)
        },
    )?;
    Ok(inj)
}

/// The node's attention position-dependent prep + KV ring append.
pub(super) fn attn_prep_append(e: &mut Engine, pos: usize, slot: usize) -> Result<()> {
    let l = &e.w.mtp.layer;
    let q_norm = l
        .q_norm
        .as_ref()
        .ok_or_else(|| Error::Invalid("mtp node without q_norm".to_owned()))?;
    let k_norm = l
        .k_norm
        .as_ref()
        .ok_or_else(|| Error::Invalid("mtp node without k_norm".to_owned()))?;
    let qfull = e.scratch.row("qfull", 0);
    let kk = e.scratch.row("kk", 0);
    let vv = e.scratch.row("vv", 0);
    let q = e.scratch.row("q", 0);
    let gsig = e.scratch.row("gsig", 0);
    let s = &e.gpu.streams.compute;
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
    let cell_b = crate::qwen4::state::MTP_CELL;
    crate::qwen4::glue::kv_pack_f16(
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
pub(super) fn attend(e: &mut Engine, inj: &DeviceSlice, input: CellInput) -> Result<()> {
    let chain = input == CellInput::Chain;
    let len = e.sess.mtp_len + 1;
    if (e.sess.mtp_head == 0 || len == MTP_KV_POS) && len * 4 <= e.plan.ids_identity.len() {
        let ids = e.plan.ids_identity;
        return attend_read(e, &ids, len);
    }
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
        return attend_read(e, &e.scratch.row("sel_ids", 0), len);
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
    let _ = inj;
    attend_read(e, &ids, len)
}

/// The attention read only; `o_proj + hc_post` live inside the D1 graph.
pub(super) fn attend_read(e: &mut Engine, ids: &DeviceSlice, len: usize) -> Result<()> {
    let q = e.scratch.row("q", 0);
    let gsig = e.scratch.row("gsig", 0);
    let attn_out = e.scratch.row("attn_out", 0);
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
    )
}

/// Attention output projection + residual post (first op of drafter graph D1).
pub(super) fn attend_post_body(
    w: &crate::qwen4::Weights,
    scratch: &crate::qwen4::Scratch,
    inj: &DeviceSlice,
    s: &inkwell_cuda::stream::CudaStream,
) -> Result<()> {
    let o_proj = w
        .mtp
        .layer
        .o_proj
        .as_ref()
        .ok_or_else(|| Error::Invalid("mtp node without o_proj".to_owned()))?;
    let attn_out = scratch.row("attn_out", 0);
    let y = scratch.row("y", 0);
    let xh = scratch.row("xh", 0);
    let t2 = scratch.row("t2", 0);
    let res_a = scratch.all("m_res_a");
    step::exl3_proj(o_proj, &attn_out, &xh, &t2, &y, 1, None, s)?;
    k::hc_post(&res_a, &y, inj, 1, k::N_EMBD, k::HC_MULT, 0.25, s)
}
