use super::{Engine, DeviceSlice, Result, k, step, draft_vocab_rows, PinnedBlock, CudaStream, Instant, Duration, Error, sys};

/// What head reduction (if any) runs inside the drafter's D1 CUDA graph.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HeadOut {
    Logits,
    Argmax,
    TopK(usize),
}

impl HeadOut {
    fn mode_id(self) -> usize {
        match self {
            Self::Logits => 0,
            Self::Argmax => 1,
            Self::TopK(k) => 100 + k,
        }
    }
}

/// The node's `MoE` half (100% device-side: router, `mtp_route`, routed
/// experts off the resident MTP bank, shared expert, combine, post).
#[allow(clippy::too_many_arguments, reason = "disjoint engine borrows allow CUDA graph capture")]
pub(super) fn moe_half_body(
    w: &crate::qwen4::Weights,
    scratch: &crate::qwen4::Scratch,
    mtp_bank: &DeviceSlice,
    ring: &mut crate::qwen4::PinnedRing,
    inj: &DeviceSlice,
    sm_count: usize,
    s: &CudaStream,
) -> Result<()> {
    let l = &w.mtp.layer;
    let mixed = scratch.row("m_mixed", 0);
    let router = scratch.row("router", 0);
    let ids = scratch.row("moe_ids", 0);
    let wts = scratch.row("moe_w", 0);
    crate::qwen4::glue::gemv_f16(
        &w.dir,
        &l.router,
        &mixed,
        &router,
        1,
        k::N_EXPERT,
        k::N_EMBD,
        ring,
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
    let islot = scratch.all("moe_islot");
    let ipairs = scratch.all("moe_ipairs");
    let inp = scratch.all("moe_inp");
    let seg = scratch.all("moe_seg");
    k::mtp_route(&ids, &islot, &ipairs, &inp, &seg, k::N_EXPERT_USE, crate::qwen4::moe::NP_MAX, s)?;
    // shared expert
    let sh_gu = scratch.row("sh_gu", 0);
    let sh_act = scratch.row("sh_act", 0);
    let sh_y = scratch.row("sh_y", 0);
    let xh = scratch.row("xh", 0);
    let t1 = scratch.row("t1", 0);
    let t2 = scratch.row("t2", 0);
    step::exl3_proj(&l.sh_g, &mixed, &xh, &t1, &sh_gu.range(0, 512 * 4), 1, None, sm_count, s)?;
    step::exl3_proj(&l.sh_u, &mixed, &xh, &t1, &sh_gu.range(512 * 4, 512 * 4), 1, None, sm_count, s)?;
    inkwell_cuda::exl3::swiglu_pair(&sh_act, &sh_gu, 1, 512, s)?;
    step::exl3_proj(&l.sh_d, &sh_act, &xh, &t2, &sh_y, 1, None, sm_count, s)?;
    let sg = scratch.row("gate", 0);
    crate::qwen4::glue::gemv_f16(
        &w.dir,
        &l.shexp_gate,
        &mixed,
        &sg,
        1,
        1,
        k::N_EMBD,
        ring,
        s,
    )?;
    crate::qwen4::glue::gate_mul_f32(&sg, &sh_y, &sh_y, 1, k::N_EMBD, ring, s)?;
    // routed experts directly off the fully-resident MTP bank (NP=1)
    let gu = scratch.all("moe_gu");
    let mxh = scratch.all("moe_xh");
    let act = scratch.all("moe_act");
    let dn = scratch.all("moe_dn");
    let geom = &w.mtp_expert_geom;
    let (g, u, d) = (&geom.gate, &geom.up, &geom.down);
    k::moe_gate_up(
        mtp_bank, geom.total, &islot, &ipairs, &inp, &seg, 1, &mixed, &gu, &mxh,
        k::N_EXPERT_USE, 1, k::N_EXPERT_USE, g.k, g.n, g.rate,
        [g.trel_off, g.suh_off, g.svh_off, u.trel_off, u.suh_off, u.svh_off], s,
    )?;
    inkwell_cuda::exl3::swiglu_pair(&act, &gu, k::N_EXPERT_USE, g.n, s)?;
    k::moe_down(
        mtp_bank, geom.total, &islot, &ipairs, &inp, &seg, 1, &act, &dn,
        k::N_EXPERT_USE, 1, k::N_EXPERT_USE, d.k, d.n, d.rate,
        [d.trel_off, d.suh_off, d.svh_off], s,
    )?;
    let y = scratch.row("y", 0);
    k::moe_combine(&dn, &wts, Some(&sh_y), &y, k::N_EMBD, k::N_EXPERT_USE, 1, s)?;
    let res_a = scratch.all("m_res_a");
    k::hc_post(&res_a, &y, inj, 1, k::N_EMBD, k::HC_MULT, 0.25, s)
}

/// The node's head: mixer, `lm_head` prefix, optional argmax/topk.
#[expect(
    clippy::many_single_char_names,
    reason = "w/m/s/g/v are the weights, node, stream, head mixer and logits"
)]
#[allow(clippy::too_many_arguments, reason = "disjoint engine borrows allow CUDA graph capture")]
pub(super) fn head_logits_body(
    w: &crate::qwen4::Weights,
    scratch: &crate::qwen4::Scratch,
    draft_head: Option<&crate::qwen4::weights::Exl3W>,
    ring: &mut crate::qwen4::PinnedRing,
    out: HeadOut,
    sm_count: usize,
    s: &CudaStream,
) -> Result<(inkwell_cuda::DeviceSlice, usize)> {
    let m = &w.mtp;
    let res_a = scratch.all("m_res_a");
    let xn = scratch.row("m_xn", 0);
    let li = scratch.row("head_li", 0);
    let gate = scratch.row("m_gate", 0);
    let hidden = scratch.row("hidden", 0);
    let xh = scratch.row("xh", 0);
    let t_head = scratch.row("t_head", 0);
    let logits = scratch.row("logits", 0);
    let dv = draft_head.map_or_else(
        || draft_vocab_rows(w.config.vocab as usize),
        |h| h.n,
    );
    k::grouped_norm(
        &res_a,
        &m.head_norm.w,
        &xn,
        k::HC_MULT,
        k::HC_MULT,
        k::N_EMBD,
        w.config.rms_eps,
        k::NormReduce::ParallelF32,
        s,
    )?;
    let down_fused = crate::qwen4::glue::try_hc_down_m(&m.head_down, &xn, &li, 1, s)?;
    if !down_fused {
        crate::qwen4::glue::gemv_f16(&w.dir, &m.head_down, &xn, &li, 1, k::HC_RANK, 8192, ring, s)?;
        k::hc_pre_act(&li, 1, k::HC_RANK, k::HC_RANK, 0.25, s)?;
    }
    #[cfg(not(feature = "host-glue"))]
    let up_fused = (m.head_up.n, m.head_up.k) == (8192, 256)
        && k::hc_up_pre_fused(&m.head_up.w, &li, &xn, &hidden, 1, s)?;
    #[cfg(feature = "host-glue")]
    let up_fused = false;
    if !up_fused {
        crate::qwen4::glue::gemv_f16(&w.dir, &m.head_up, &li, &gate, 1, k::HC_MULT * k::N_EMBD, k::HC_RANK, ring, s)?;
        k::hc_pre(&xn, &gate, &hidden, 1, k::N_EMBD, k::HC_MULT, 0.25, s)?;
    }
    let logits_dv = logits.range(0, dv * 4);
    match draft_head {
        Some(h) => step::exl3_proj(h, &hidden, &xh, &t_head, &logits_dv, 1, None, sm_count, s)?,
        None => step::exl3_proj(&w.global.lm_head, &hidden, &xh, &t_head, &logits_dv, 1, None, sm_count, s)?,
    }
    match out {
        HeadOut::Logits => {}
        HeadOut::Argmax => {
            let argmax_p = scratch.row("argmax", 0);
            let argmax_val = scratch.row("argmax_val", 0);
            crate::qwen4::glue::argmax_rows(&logits_dv, &argmax_p, &argmax_val, dv, 1, ring, s)?;
        }
        HeadOut::TopK(k) => {
            let per_row = crate::qwen4::glue::topk_blocks(dv) * k;
            let half = per_row * 4;
            let t_h = scratch.all("t_head");
            let out_id = t_h.range(0, half);
            let out_val = t_h.range(half, half);
            crate::qwen4::glue::topk_rows(&logits_dv, &out_id, &out_val, dv, 1, k, s)?;
        }
    }
    Ok((logits_dv, dv))
}

/// Static drafter tail graph D1: o_proj + hc_post + hc_mix(1) + moe_half +
/// head_logits + [argmax|topk] + set_res_in.
pub(super) fn run_d1(e: &mut Engine, inj: &DeviceSlice, out: HeadOut) -> Result<(DeviceSlice, usize)> {
    let graphs_on = cfg!(not(feature = "host-glue")) && e.plan.graphs.on();
    let dv = e.plan.draft_head.as_ref().map_or_else(
        || draft_vocab_rows(e.w.config.vocab as usize),
        |h| h.n,
    );
    let logits_dv = e.scratch.row("logits", 0).range(0, dv * 4);
    let res_a = e.scratch.all("m_res_a");
    let mode_id = out.mode_id();
    let draft_head = e.plan.draft_head;
    let sm_count = usize::try_from(e.gpu.info.sm_count).unwrap_or(10);
    step::run_seg(
        &mut e.plan.graphs,
        (u32::MAX, 1, mode_id),
        &e.gpu.streams.compute,
        graphs_on,
        || {
            let s = &e.gpu.streams.compute;
            super::input::attend_post_body(&e.w, &e.scratch, inj, sm_count, s)?;
            let inj2 = super::input::hc_mix_one_body(&e.w, &e.scratch, &mut e.ring, 1, &res_a, s)?;
            moe_half_body(&e.w, &e.scratch, &e.plan.mtp_bank, &mut e.ring, &inj2, sm_count, s)?;
            let _ = head_logits_body(&e.w, &e.scratch, draft_head.as_ref(), &mut e.ring, out, sm_count, s)?;
            super::input::set_res_in_body(&e.scratch, &res_a, s)
        },
    )?;
    Ok((logits_dv, dv))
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
