use super::{Engine, Result, MTP_KV_POS, upload_emb_async, entry, profile, hc_mix_one, attn_prefix, attend, moe_half, set_res_in, DraftToken, head_one, upload_emb, k, RowMarks};

/// One draft node: the entry, the attention half (its own ring append), the
/// `MoE` half and the head; the proposal lands in the returned
/// [`DraftToken`] (the next link's residual hand-off is enqueued first, so
/// only the 4-byte argmax copy separates the nodes).
///
/// # Errors
/// Any kernel failure.
pub(super) fn draft_node(e: &mut Engine, token: u32, pos: usize) -> Result<()> {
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

pub(super) fn finish_node(e: &mut Engine) -> Result<()> {
    // The link's residual hand-off needs no token: enqueue the D2D while the
    // argmax copy is in flight, then spin for the proposal.
    let res_a = e.scratch.all("m_res_a");
    set_res_in(e, &res_a)?;
    profile::mark("d_head", &e.gpu.streams.compute)?;
    e.sess.mtp_len += 1;
    Ok(())
}

pub(super) fn draft_next(e: &mut Engine, token: u32, pos: usize) -> Result<DraftToken> {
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
pub(super) enum CellInput { Single, Chain }

pub(super) fn push_cell_impl(e: &mut Engine, token: u32, pos: usize, input: CellInput) -> Result<()> {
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
pub(super) fn undo(e: &mut Engine, a: usize, marks: &RowMarks) -> Result<()> {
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
