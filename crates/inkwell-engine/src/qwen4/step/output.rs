use super::{Ctx, Result, glue, k, exl3_proj_pf_raw, exl3, exl3_proj};

/// The FFN half's router (static segment tail): the router GEMV and the
/// top-k route into `moe_ids`/`moe_w`.
///
/// # Errors
/// Any kernel failure surfaces as [`Error`].
pub(super) fn ffn_route(ctx: &mut Ctx<'_>, l: &crate::qwen4::weights::LayerW, rows: usize) -> Result<()> {
    let mixed = ctx.scratch.all("mixed");
    let router = ctx.scratch.all("router");
    let ids = ctx.scratch.all("moe_ids");
    let wts = ctx.scratch.all("moe_w");
    glue::gemv_f16_pf(
        ctx.scratch.w_q8(),
        &ctx.w.dir,
        &l.router,
        &mixed,
        &router,
        rows,
        k::N_EXPERT,
        k::N_EMBD,
        ctx.ring,
        ctx.compute,
    )?;
    k::moe_route(
        &router,
        &ids,
        &wts,
        k::N_EXPERT,
        k::N_EXPERT_USE,
        rows,
        k::RouterGate::Softmax,
        None,
        ctx.compute,
    )
}

/// The shared expert chain (static segment): two batched gate/up
/// projections into contiguous blocks, one split swiglu, one batched down
/// chain, then the sigmoid shared gate and its multiply.
///
/// # Errors
/// Any kernel failure surfaces as [`Error`].
pub(super) fn ffn_shared(ctx: &mut Ctx<'_>, l: &crate::qwen4::weights::LayerW, rows: usize) -> Result<()> {
    let mixed = ctx.scratch.all("mixed");
    let sh_y = ctx.scratch.all("sh_y");
    ffn_shared_io(ctx, l, rows, &mixed, &sh_y)
}

/// Shared expert chain with explicit input (`mixed`) and output (`sh_y`)
/// planes so cross-tile prefill can read/write its pooled buffers directly
/// without extra D2D copies.
pub(super) fn ffn_shared_io(
    ctx: &mut Ctx<'_>,
    l: &crate::qwen4::weights::LayerW,
    rows: usize,
    mixed: &inkwell_cuda::arena::DeviceSlice,
    sh_y: &inkwell_cuda::arena::DeviceSlice,
) -> Result<()> {
    let sh_gu = ctx.scratch.all("sh_gu");
    let sh_act = ctx.scratch.all("sh_act");
    let xh = ctx.scratch.all("xh");
    let t1 = ctx.scratch.all("t1");
    let t2 = ctx.scratch.all("t2");
    let half = 512 * rows;
    let (gate, up, down) = (&l.sh_g, &l.sh_u, &l.sh_d);
    if rows > crate::qwen4::MAX_ROWS && gate.n == 512 && up.n == 512 && down.k == 512
        && [gate.k, up.k, down.n].iter().all(|v| v.is_multiple_of(128))
        // the fused chain never materializes the outputs a delta adds to
        && gate.lora.is_none() && up.lora.is_none() && down.lora.is_none()
    {
        let gt = sh_gu.range(0, half * 4);
        let ut = sh_gu.range(half * 4, half * 4);
        let w_q8 = ctx.scratch.w_q8();
        let s = ctx.compute;
        exl3_proj_pf_raw(gate, mixed, &xh, &gt, rows, w_q8, s)?;
        exl3_proj_pf_raw(up, mixed, &xh, &ut, rows, w_q8, s)?;
        let scales = [&gate.svh, &up.svh, &down.suh];
        if !exl3::try_pf_fused(exl3::PfInput::SwiGlu(&gt, &ut, scales), &down.trel,
            &xh, &t2, w_q8, rows, down.k, down.n, down.rate, s)? {
            exl3::pf_swiglu(&gt, &ut, scales, &xh, rows, s)?;
            exl3::gemm_pf(&down.trel, &xh, &t2, rows, down.k, down.n, down.rate, s)?;
        }
        exl3::had_out_pf(&t2, &down.svh, sh_y, rows, down.n, s)?;
    } else {
        exl3_proj(&l.sh_g, mixed, &xh, &t1, &sh_gu.range(0, half * 4), rows, ctx.scratch.w_q8(), ctx.sm_count, ctx.compute)?;
        exl3_proj(
            &l.sh_u,
            mixed,
            &xh,
            &t1,
            &sh_gu.range(half * 4, half * 4),
            rows, ctx.scratch.w_q8(),
            ctx.sm_count,
            ctx.compute,
        )?;
        exl3::swiglu_split(&sh_act, &sh_gu, half, rows, 512, ctx.compute)?;
        exl3_proj(&l.sh_d, &sh_act, &xh, &t2, sh_y, rows, ctx.scratch.w_q8(), ctx.sm_count, ctx.compute)?;
    }
    // the shared gate: sigmoid(dot(shexp_gate, mixed)) per row
    let sg = ctx.scratch.all("gate").range(0, rows * k::HC_MULT * 4);
    glue::gemv_f16(
        &ctx.w.dir,
        &l.shexp_gate,
        mixed,
        &sg,
        rows,
        1,
        k::N_EMBD,
        ctx.ring,
        ctx.compute,
    )?;
    crate::qwen4::glue::gate_mul_f32(&sg, sh_y, sh_y, rows, k::N_EMBD, ctx.ring, ctx.compute)
}

/// The head: mixer, `lm_head` chain, argmax per row.
///
/// # Errors
/// Any kernel failure surfaces as [`Error`].
pub(crate) fn head(ctx: &mut Ctx<'_>, rows: usize, mode: super::HeadMode) -> Result<()> {
    let res = ctx.scratch.all("res");
    let xn = ctx.scratch.all("xn");
    let li = ctx.scratch.all("head_li");
    let gate = ctx.scratch.all("head_gate");
    let hidden = ctx.scratch.all("hidden");
    let xh = ctx.scratch.all("xh");
    let t_head = ctx.scratch.all("t_head");
    let logits = ctx.scratch.all("logits");
    let argmax_p = ctx.scratch.all("argmax");
    let g = &ctx.w.global;
    k::grouped_norm(
        &res,
        &g.head_norm.w,
        &xn,
        rows * k::HC_MULT,
        k::HC_MULT,
        k::N_EMBD,
        ctx.w.config.rms_eps,
        k::NormReduce::ParallelF32,
        ctx.compute,
    )?;
    let down_fused = glue::try_hc_down_m(&g.head_down, &xn, &li, rows, ctx.compute)?;
    if !down_fused {
        glue::gemv_f16(
            &ctx.w.dir,
            &g.head_down,
            &xn,
            &li,
            rows,
            k::HC_RANK,
            k::HC_MULT * k::N_EMBD,
            ctx.ring,
            ctx.compute,
        )?;
        k::hc_pre_act(&li, rows, k::HC_RANK, k::HC_RANK, 0.25, ctx.compute)?;
    }
    #[cfg(not(feature = "host-glue"))]
    let up_fused = (g.head_up.n, g.head_up.k) == (8192, 256)
        && k::hc_up_pre_fused(&g.head_up.w, &li, &xn, &hidden, rows, ctx.compute)?;
    #[cfg(feature = "host-glue")]
    let up_fused = false;
    if !up_fused {
        glue::gemv_f16(
            &ctx.w.dir,
            &g.head_up,
            &li,
            &gate,
            rows,
            k::HC_MULT * k::N_EMBD,
            k::HC_RANK,
            ctx.ring,
            ctx.compute,
        )?;
        k::hc_pre(
            &xn,
            &gate,
            &hidden,
            rows,
            k::N_EMBD,
            k::HC_MULT,
            0.25,
            ctx.compute,
        )?;
    }
    exl3_proj(&g.lm_head, &hidden, &xh, &t_head, &logits, rows, ctx.scratch.w_q8(), ctx.sm_count, ctx.compute)?;
    if mode == super::HeadMode::Logits { return Ok(()); }
    glue::argmax_rows(
        &logits,
        &argmax_p,
        &ctx.scratch.all("argmax_val"),
        ctx.w.config.vocab as usize,
        rows,
        ctx.ring,
        ctx.compute,
    )?;
    Ok(())
}
