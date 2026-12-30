//! Reusable pre-MoE, shared-expert, and post-MoE phases of one Qwen4 layer.
//!
//! Shared by both the standard per-tile `step::run_layer` path and cross-tile
//! pooled MoE prefill (`prefill::cross_tile`) so there is one source of truth
//! for layer math and segment ordering.

use super::{
    Ctx, Dp, Error, ExpertSources, LayerBatch, LayerMode, Pager, Result, attn_proj,
    deltanet_conv, deltanet_delta, deltanet_proj, exl3_proj, ffn_route, ffn_shared,
    full_attn_rows, hc_mix, k, moe, need, ple, profile, run_seg,
};
use inkwell_cuda::arena::DeviceSlice;

/// Execute everything in one layer up to and including `ffn_route`.
/// Returns any speculatively prefetched bank slots queued on `ctx.h2d`.
#[expect(clippy::too_many_arguments, clippy::too_many_lines, reason = "mirrors step::run_layer phase inputs")]
pub(in crate::qwen4) fn run_layer_pre_moe(
    ctx: &mut Ctx<'_>,
    plan: &mut crate::qwen4::Plan,
    pager: &mut Pager,
    sources: &ExpertSources,
    dp: Option<&Dp>,
    batch: &LayerBatch<'_>,
    ple_snaps: Option<&[DeviceSlice]>,
    marks: Option<&mut crate::qwen4::state::RowMarks>,
    mode: &LayerMode,
    allow_prefetch: bool,
) -> Result<(DeviceSlice, Vec<u32>)> {
    let LayerBatch { layer: il, rows, pos0, committed, tokens: rows_tokens } = *batch;
    let (with_head, segs_on) = match mode {
        LayerMode::Prefill { .. } => (false, false),
        LayerMode::Batch { head_mode, segs_on } => (*head_mode != super::HeadMode::Skip, *segs_on),
    };
    let l = &ctx.w.layers[il as usize];
    if plan.ple.is_some() && il == 1 {
        ple::apply(
            ctx.w, plan, ctx.scratch, ctx.ring, ctx.compute, rows, committed, rows_tokens,
            ple_snaps,
        )?;
        profile::prefill_event("ple", ctx.compute)?;
    }
    let rec = ctx.w.config.is_recurrent(il);
    let dp_on = dp.is_some() && rows <= 4;
    let bank = plan
        .shared_bank
        .filter(|_| pager.n_slots() > plan.bank.len() / plan.slot_bytes)
        .unwrap_or(plan.bank);
    let mut pf_slots: Vec<u32> = Vec::new();
    if allow_prefetch
        && !dp_on
        && rows >= 64
        && sources.smart_enabled()
        && matches!(mode, LayerMode::Prefill { .. })
    {
        plan.pred_ev.record(ctx.compute)?;
        ctx.h2d.wait_event(&plan.pred_ev)?;
        let all_ids: Vec<u32> = (0..ctx.w.config.n_expert).collect();
        let direct_ids = sources.filter_direct_hits(il, &all_ids);
        if pager.prefetch_layer(il, &direct_ids, ctx.w.config.n_expert as usize) > 0 {
            let mut pf_fills = Vec::new();
            pager.drain_fills(&mut pf_fills);
            pf_slots.extend(pf_fills.iter().map(|&(_, _, slot)| slot));
            let geom = &ctx.w.expert_geom[il as usize];
            moe::stage_fills(
                ctx.w,
                sources,
                &bank,
                geom.total,
                geom,
                il,
                &pf_fills,
                ctx.ring,
                ctx.h2d,
                dp,
                matches!(mode, LayerMode::Prefill { scan: true }),
                None,
            )?;
            ctx.h2d_ev.record(ctx.h2d)?;
        }
    }
    // ---- segment 0: attention mixer + the half's input projections ----
    run_seg(&mut plan.graphs, (il, 0, rows), ctx.compute, segs_on, || {
        hc_mix(ctx, &l.hc_norm[0], &l.hc_down[0], &l.hc_up[0], &l.inject[0], rows)?;
        if rec { deltanet_proj(ctx, l, rows) } else { attn_proj(ctx, l, rows) }
    })?;
    profile::mark("hc_mix", ctx.compute)?;
    // ---- the position- and host-dependent middle: never captured ----
    if rec {
        let Some(st) = plan.rec[il as usize].as_ref() else {
            return Err(Error::Invalid("plan missing the layer's state".to_owned()));
        };
        let commit_chunk = rows > 1 && !with_head && marks.is_none();
        deltanet_conv(
            ctx,
            l,
            st,
            rows,
            pos0,
            commit_chunk.then_some(()),
            marks.as_ref().map(|_| ()),
        )?;
        let segment = if commit_chunk { 5 } else { 1 };
        run_seg(&mut plan.graphs, (il, segment, rows), ctx.compute, segs_on, || {
            deltanet_delta(ctx, st, l, rows, commit_chunk.then_some(()))
        })?;
    } else {
        full_attn_rows(ctx, plan, l, il, rows, pos0, marks)?;
        let o_proj = need(&l.o_proj, "o_proj")?;
        let attn_out = ctx.scratch.all("attn_out");
        let xh = ctx.scratch.all("xh");
        let t2 = ctx.scratch.all("t2");
        let y = ctx.scratch.all("y");
        run_seg(&mut plan.graphs, (il, 1, rows), ctx.compute, segs_on, || {
            exl3_proj(o_proj, &attn_out, &xh, &t2, &y, rows, ctx.scratch.w_q8(), ctx.compute)
        })?;
    }
    profile::prefill_event(if rec { "deltanet" } else { "full_attn" }, ctx.compute)?;
    profile::mark("attn", ctx.compute)?;
    // ---- segment 2: block epilogue, FFN mixer, router ----
    let res = ctx.scratch.all("res");
    let y = ctx.scratch.all("y");
    let li_inj = ctx.scratch.all("li_inj");
    run_seg(&mut plan.graphs, (il, 2, rows), ctx.compute, segs_on, || {
        k::hc_post(&res, &y, &li_inj, rows, k::N_EMBD, k::HC_MULT, 0.25, ctx.compute)?;
        hc_mix(ctx, &l.hc_norm[1], &l.hc_down[1], &l.hc_up[1], &l.inject[1], rows)?;
        ffn_route(ctx, l, rows)
    })?;
    profile::mark("hc_post", ctx.compute)?;
    Ok((bank, pf_slots))
}

/// Run the shared expert chain (segment 3).
pub(in crate::qwen4) fn run_layer_shared(
    ctx: &mut Ctx<'_>,
    plan: &mut crate::qwen4::Plan,
    layer: u32,
    rows: usize,
    segs_on: bool,
) -> Result<()> {
    let l = &ctx.w.layers[layer as usize];
    run_seg(&mut plan.graphs, (layer, 3, rows), ctx.compute, segs_on, || ffn_shared(ctx, l, rows))?;
    profile::mark("moe_shared", ctx.compute)?;
    Ok(())
}

/// Run the shared expert chain with explicit `mixed` input and `sh_y` output planes.
pub(in crate::qwen4) fn run_layer_shared_io(
    ctx: &mut Ctx<'_>,
    plan: &mut crate::qwen4::Plan,
    layer: u32,
    rows: usize,
    segs_on: bool,
    mixed: &DeviceSlice,
    sh_y: &DeviceSlice,
) -> Result<()> {
    let l = &ctx.w.layers[layer as usize];
    run_seg(&mut plan.graphs, (layer, 3, rows), ctx.compute, segs_on, || {
        super::output::ffn_shared_io(ctx, l, rows, mixed, sh_y)
    })?;
    profile::mark("moe_shared", ctx.compute)?;
    Ok(())
}

/// Combine routed + shared outputs and apply the FFN `hc_post` epilogue (segment 4).
#[expect(clippy::too_many_arguments, reason = "explicit planes allow cross-tile Stage 3 reuse")]
pub(in crate::qwen4) fn run_layer_post_moe(
    ctx: &mut Ctx<'_>,
    plan: &mut crate::qwen4::Plan,
    layer: u32,
    rows: usize,
    segs_on: bool,
    res: &DeviceSlice,
    dn: &DeviceSlice,
    wts: &DeviceSlice,
    sh_y: &DeviceSlice,
    li_inj: &DeviceSlice,
) -> Result<()> {
    run_seg(&mut plan.graphs, (layer, 4, rows), ctx.compute, segs_on && rows == 1, || {
        k::moe_combine(
            dn,
            wts,
            Some(sh_y),
            &ctx.scratch.all("y"),
            k::N_EMBD,
            k::N_EXPERT_USE,
            rows,
            ctx.compute,
        )?;
        k::hc_post(
            res,
            &ctx.scratch.all("y"),
            li_inj,
            rows,
            k::N_EMBD,
            k::HC_MULT,
            0.25,
            ctx.compute,
        )
    })?;
    profile::mark("ffn", ctx.compute)?;
    Ok(())
}
