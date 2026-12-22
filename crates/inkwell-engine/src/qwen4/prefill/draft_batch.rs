use super::{Engine, Result, Scratch, advance_drafter_ring, k, mtp};
use crate::qwen4::{MTP_KV_POS, glue, state::MTP_CELL, step};

#[allow(clippy::too_many_lines)]
pub(super) fn warm(e: &mut Engine, scratch: &Scratch, chunk: &[u32], pos: usize, first: usize) -> Result<()> {
    // Keep projection dispatch independent of how many leading cells the
    // final window will discard. In particular, a short suffix uses GEMV.
    let rows = chunk.len();
    let width = k::N_EMBD * 4;
    let residual = width * k::HC_MULT;
    let previous = scratch.all("y");
    let res = scratch.all("res");
    let saved = e.scratch.row("m_res_in", 0);
    let embeddings = scratch.all("gate");
    e.place_embeddings_into(chunk, &embeddings)?;
    let stream = &e.gpu.streams.compute;
    k::conv_copy(&previous.range(0, residual), &saved, residual / 4, stream)?;
    if rows > 1 {
        inkwell_cuda::sys::memcpy_async(
            previous.range(residual, (rows - 1) * residual).as_ptr().cast(),
            res.as_const_ptr().cast(),
            (rows - 1) * residual,
            inkwell_cuda::sys::MEMCPY_D2D,
            stream.raw(),
        )?;
    }
    mtp::set_res_in(e, &scratch.row("res", chunk.len() - 1))?;
    let stream = &e.gpu.streams.compute;
    let m = &e.w.mtp;
    let xn = scratch.all("xn");
    let compact = scratch.all("mixed");
    let norm_embed = scratch.all("q");
    inkwell_cuda::sys::memcpy_2d_async(
        compact.as_ptr().cast(), width, embeddings.as_const_ptr().cast(), residual,
        width, rows, inkwell_cuda::sys::MEMCPY_D2D, stream.raw(),
    )?;
    k::grouped_norm(&previous, &m.norm_hidden.w, &xn, rows * k::HC_MULT,
        k::HC_MULT, k::N_EMBD, e.w.config.rms_eps, k::NormReduce::ParallelF32, stream)?;
    k::grouped_norm(&compact, &m.norm_embed.w, &norm_embed, rows,
        1, k::N_EMBD, e.w.config.rms_eps, k::NormReduce::ParallelF32, stream)?;
    let xh = scratch.all("xh");
    let temp = scratch.all("t_wide");
    step::exl3_proj(&m.fc_embedding, &norm_embed, &xh, &temp, &compact, rows, scratch.w_q8(), stream)?;
    for block in 0..k::HC_MULT {
        let offset = block * rows * width;
        step::exl3_proj(&m.fc_hidden, &xn.range(offset, rows * width), &xh, &temp,
            &res.range(offset, rows * width), rows, scratch.w_q8(), stream)?;
    }
    let li_inj = scratch.all("li_inj");
    inkwell_cuda::sys::memset_async(li_inj.as_ptr().cast(), 0, rows * k::HC_MULT * 4, stream.raw())?;
    k::hc_post(&res, &compact, &li_inj, rows, k::N_EMBD, k::HC_MULT, 0.25, stream)?;
    let l = &m.layer;
    let mut ctx = step::Ctx { w: &e.w, scratch, ring: &mut e.ring, fills: None, compute: stream,
        h2d: &e.gpu.streams.h2d, h2d_ev: &e.h2d_ev, h2d_evs: &e.h2d_evs };
    step::hc_mix(&mut ctx, &l.hc_norm[0], &l.hc_down[0], &l.hc_up[0], &l.inject[0], rows)?;
    let need = |name| inkwell_core::Error::Invalid(format!("MTP missing {name}"));
    let qfull = scratch.all("qfull");
    let kk = scratch.all("kk");
    let vv = scratch.all("vv");
    for (weight, out) in [(&l.q_proj, qfull), (&l.k_proj, kk), (&l.v_proj, vv)] {
        step::exl3_proj(weight.as_ref().ok_or_else(|| need("projection"))?, &compact,
            &xh, &temp, &out, rows, scratch.w_q8(), stream)?;
    }
    let q_elems = k::N_HEAD * k::HEAD_DIM;
    let kv_elems = k::N_HEAD_KV * k::HEAD_DIM;
    k::attn_qk_prep_rows(&qfull, &l.q_norm.as_ref().ok_or_else(|| need("q norm"))?.w,
        &kk, &l.k_norm.as_ref().ok_or_else(|| need("k norm"))?.w, &scratch.all("q"),
        &kk, &scratch.all("gsig"), &e.plan.freq, pos, rows,
        k::N_HEAD, k::N_HEAD_KV, k::HEAD_DIM, k::N_ROT, e.w.config.rms_eps,
        k::QkPitches { q_full: 2 * q_elems, k_raw: kv_elems, q: q_elems,
            k: kv_elems, gate_sig: q_elems }, stream)?;
    let slot = (e.sess.mtp_head + e.sess.mtp_len) % MTP_KV_POS;
    let retained = rows - first;
    let initial = retained.min(MTP_KV_POS - slot);
    for (at, slot, n) in [(first, slot, initial), (first + initial, 0, retained - initial)] {
        if n == 0 { continue; }
        let kv = |plane: inkwell_cuda::DeviceSlice| plane.range(at * kv_elems * 4, n * kv_elems * 4);
        glue::kv_pack_f16(&e.plan.mtp_kv.range(slot * MTP_CELL, n * MTP_CELL), &kv(kk), &kv(vv),
            k::N_HEAD_KV, k::HEAD_DIM, n, kv_elems, kv_elems, &mut e.ring, stream)?;
    }
    (e.sess.mtp_base, e.sess.mtp_head, e.sess.mtp_len) = advance_drafter_ring(
        e.sess.mtp_base, e.sess.mtp_head, e.sess.mtp_len, pos + first, retained);
    k::conv_copy(&scratch.row("res", chunk.len() - 1), &saved, residual / 4, stream)
}
