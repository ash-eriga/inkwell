use super::{glue, k, Ctx, F16W, F32W, Result};

/// One hyper-connection mixer for all rows: normalize, low-rank mix, inject
/// rows.
///
/// Reads the `res` plane, writes `xn`, `li_rank` (256 per row), `li_inj`
/// (4 per row), `gate`, and `mixed`.
pub(in crate::qwen4) fn hc_mix(
    ctx: &mut Ctx<'_>,
    norm: &F32W,
    down: &F16W,
    up: &F16W,
    inject: &F16W,
    rows: usize,
) -> Result<()> {
    let res = ctx.scratch.all("res");
    let xn = ctx.scratch.all("xn");
    let li_rank = ctx.scratch.all("li_rank");
    let li_inj = ctx.scratch.all("li_inj");
    let gate = ctx.scratch.all("gate");
    let mixed = ctx.scratch.all("mixed");
    k::grouped_norm(
        &res,
        &norm.w,
        &xn,
        rows * k::HC_MULT,
        k::HC_MULT,
        k::N_EMBD,
        ctx.w.config.rms_eps,
        k::NormReduce::ParallelF32,
        ctx.compute,
    )?;
    let fused = glue::try_hc_down_m5(down, &xn, &li_rank, rows, ctx.compute)?;
    if !fused {
        glue::gemv_f16_pf(
            ctx.scratch.w_q8(),
            &ctx.w.dir,
            down,
            &xn,
            &li_rank,
            rows,
            k::HC_RANK,
            k::HC_MULT * k::N_EMBD,
            ctx.ring,
            ctx.compute,
        )?;
    }
    glue::gemv_f16(
        &ctx.w.dir,
        inject,
        &xn,
        &li_inj,
        rows,
        k::HC_MULT,
        k::HC_MULT * k::N_EMBD,
        ctx.ring,
        ctx.compute,
    )?;
    if !fused {
        k::hc_pre_act(&li_rank, rows, k::HC_RANK, k::HC_RANK, 0.25, ctx.compute)?;
    }
    #[cfg(not(feature = "host-glue"))]
    if (up.n, up.k) == (8192, 256)
        && k::hc_up_pre_fused(&up.w, &li_rank, &xn, &mixed, rows, ctx.compute)?
    {
        return Ok(());
    }
    glue::gemv_f16_pf(
        ctx.scratch.w_q8(),
        &ctx.w.dir,
        up,
        &li_rank,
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
        &mixed,
        rows,
        k::N_EMBD,
        k::HC_MULT,
        0.25,
        ctx.compute,
    )?;
    Ok(())
}
