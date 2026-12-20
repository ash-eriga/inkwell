use super::{Engine, DeviceSlice, Result, k, step, draft_vocab_rows, PinnedBlock, CudaStream, Instant, Duration, Error, sys};

/// The node's `MoE` half (router, routed experts off the MTP bank, shared
/// expert, combine, post).
pub(super) fn moe_half(e: &mut Engine, inj: &DeviceSlice) -> Result<()> {
    let l = &e.w.mtp.layer;
    let mixed = e.scratch.row("m_mixed", 0);
    let router = e.scratch.row("router", 0);
    let ids = e.scratch.row("moe_ids", 0);
    let wts = e.scratch.row("moe_w", 0);
    let s = &e.gpu.streams.compute;
    crate::qwen4::glue::gemv_f16(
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
    let route = crate::qwen4::moe::route_ids(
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
    crate::qwen4::glue::gemv_f16(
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
    crate::qwen4::glue::gate_mul_f32(&sg, &sh_y, &sh_y, 1, k::N_EMBD, &mut e.ring, s)?;
    // routed experts through the drafter's own bank
    let dn = e.scratch.all("moe_dn");
    crate::qwen4::moe::experts_forward(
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
        &e.h2d_evs,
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
pub(super) fn exl3_swiglu(e: &Engine, act: &DeviceSlice, gu: &DeviceSlice) -> Result<()> {
    inkwell_cuda::exl3::swiglu_pair(act, gu, 1, 512, &e.gpu.streams.compute)
}

/// The node's head: mixer, `lm_head` prefix, argmax.
#[expect(
    clippy::many_single_char_names,
    reason = "e/m/s/g/v are the engine, node, stream, head mixer and logits"
)]
pub(super) fn head_logits(e: &mut Engine) -> Result<(inkwell_cuda::DeviceSlice, usize)> {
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
        k::NormReduce::ParallelF32,
        s,
    )?;
    crate::qwen4::glue::gemv_f16(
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
    crate::qwen4::glue::gemv_f16(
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

pub(super) fn head_one(e: &mut Engine) -> Result<DraftToken> {
    let (logits_dv, dv) = head_logits(e)?;
    let argmax_p = e.scratch.row("argmax", 0);
    let s = &e.gpu.streams.compute;
    let argmax_val = e.scratch.row("argmax_val", 0);
    crate::qwen4::glue::argmax_rows(&logits_dv, &argmax_p, &argmax_val, dv, 1, &mut e.ring, s)?;
    // (no ring rewind here: a pending MoE fill copy may still be in flight;
    // the group's verdict sync below is the safe drain point)
    issue_token_readback(e, &argmax_p)
}

/// A draft token still in flight: the 4-byte readback is armed and issued;
/// [`DraftToken::take`] spins until it lands.
pub(super) struct DraftToken {
    slot: PinnedBlock,
}

impl DraftToken {
    /// Spin until the drafter's argmax reaches the host. A token id can
    /// never be `u32::MAX`, so the sentinel proves the copy landed; after
    /// 50 ms one full-stream drain guards against a wedged copy.
    pub(super) fn take(self, s: &CudaStream) -> Result<u32> {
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
pub(super) fn issue_token_readback(e: &mut Engine, plane: &DeviceSlice) -> Result<DraftToken> {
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
