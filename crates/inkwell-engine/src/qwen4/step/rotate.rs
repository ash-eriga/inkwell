use inkwell_core::{Error, Result};
use inkwell_cuda::arena::DeviceSlice;
use inkwell_cuda::qwen4 as k;
use inkwell_pager::Pager;

use super::attention::{attn_proj, full_attn_rows_in_slab};
use super::output::{ffn_route, ffn_shared};
use super::{Ctx, LayerBatch, exl3_proj, hc_mix, moe, need, profile};

#[derive(Clone, Copy)]
pub(in crate::qwen4) enum ScanMode {
    SingleTile,
    MultiTile,
}

/// Run only the attention half of a full-attention layer (`hc_mix -> attn_proj
/// -> full_attn -> o_proj -> hc_post`) against an identity-mapped rotating
/// NVFP4 KV slab borrowed from dead FFN scratch planes.
pub(in crate::qwen4) fn run_layer_attn_half(
    ctx: &mut Ctx<'_>,
    plan: &mut crate::qwen4::Plan,
    batch: &LayerBatch<'_>,
    rotating_slab: DeviceSlice,
) -> Result<()> {
    let LayerBatch { layer: il, rows, pos0, .. } = *batch;
    let l = &ctx.w.layers[il as usize];
    if ctx.w.config.is_recurrent(il) || il == 1 {
        return Err(Error::Invalid("rotating KV slab only supports full-attention layers".into()));
    }
    hc_mix(ctx, &l.hc_norm[0], &l.hc_down[0], &l.hc_up[0], &l.inject[0], rows)?;
    attn_proj(ctx, l, rows)?;
    profile::mark("hc_mix", ctx.compute)?;
    full_attn_rows_in_slab(ctx, plan, l, il, rows, pos0, None, Some(rotating_slab))?;
    let o_proj = need(&l.o_proj, "o_proj")?;
    let attn_out = ctx.scratch.all("attn_out");
    let xh = ctx.scratch.all("xh");
    let t2 = ctx.scratch.all("t2");
    let y = ctx.scratch.all("y");
    exl3_proj(o_proj, &attn_out, &xh, &t2, &y, rows, ctx.scratch.w_q8(), ctx.compute)?;
    k::hc_post(&ctx.scratch.all("res"), &y, &ctx.scratch.all("li_inj"), rows, k::N_EMBD, k::HC_MULT, 0.25, ctx.compute)?;
    profile::prefill_event("full_attn", ctx.compute)?;
    profile::mark("attn", ctx.compute)?;
    Ok(())
}

/// Run only the FFN/MoE half of a full-attention layer (`hc_mix -> ffn_route ->
/// route_ids -> stage_fills -> ffn_shared -> experts_forward -> moe_combine ->
/// hc_post`) after [`run_layer_attn_half`] has folded attention into `res`.
pub(in crate::qwen4) fn run_layer_ffn_half(
    ctx: &mut Ctx<'_>,
    plan: &mut crate::qwen4::Plan,
    pager: &mut Pager,
    sources: &moe::ExpertSources,
    batch: &LayerBatch<'_>,
    scan: ScanMode,
) -> Result<()> {
    let scan = matches!(scan, ScanMode::MultiTile);
    let LayerBatch { layer: il, rows, .. } = *batch;
    let l = &ctx.w.layers[il as usize];
    let bank = plan.shared_bank.filter(|_| pager.n_slots() > plan.bank.len() / plan.slot_bytes)
        .unwrap_or(plan.bank);
    let mut pf_slots: Vec<u32> = Vec::new();
    if rows >= 64 && sources.smart_enabled() {
        plan.pred_ev.record(ctx.compute)?;
        ctx.h2d.wait_event(&plan.pred_ev)?;
        let all_ids: Vec<u32> = (0..ctx.w.config.n_expert).collect();
        let direct_ids = sources.filter_direct_hits(il, &all_ids);
        if pager.prefetch_layer(il, &direct_ids, ctx.w.config.n_expert as usize) > 0 {
            let mut pf_fills = Vec::new();
            pager.drain_fills(&mut pf_fills);
            pf_slots.extend(pf_fills.iter().map(|&(_, _, slot)| slot));
            let geom = &ctx.w.expert_geom[il as usize];
            moe::stage_fills(ctx.w, sources, &bank, geom.total, geom, il, &pf_fills, ctx.ring, ctx.h2d, None, scan, None)?;
            ctx.h2d_ev.record(ctx.h2d)?;
        }
    }
    hc_mix(ctx, &l.hc_norm[1], &l.hc_down[1], &l.hc_up[1], &l.inject[1], rows)?;
    ffn_route(ctx, l, rows)?;
    profile::mark("hc_post", ctx.compute)?;
    let ids = ctx.scratch.all("moe_ids");
    let mut route = moe::route_ids(pager, il, &ids, rows, k::N_EXPERT_USE, ctx.ring, ctx.compute)?;
    if let Some(fills) = ctx.fills {
        fills.fetch_add(route.fills.len() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    route.scan = scan;
    route.inflight_slots = pf_slots;
    if rows > 5 && !route.fills.is_empty() {
        let geom = &ctx.w.expert_geom[il as usize];
        moe::stage_fills(ctx.w, sources, &bank, geom.total, geom, il, &route.fills, ctx.ring, ctx.h2d, None, route.scan, None)?;
        ctx.h2d_ev.record(ctx.h2d)?;
        route.staged = true;
    }
    ffn_shared(ctx, l, rows)?;
    profile::mark("moe_shared", ctx.compute)?;
    let dn = ctx.scratch.all("moe_dn");
    moe::experts_forward(
        &route,
        sources,
        ctx.w,
        &bank,
        il,
        &ctx.w.expert_geom[il as usize],
        &ctx.scratch.all("mixed"),
        &dn,
        rows,
        k::N_EXPERT_USE,
        ctx.ring,
        ctx.h2d,
        ctx.compute,
        ctx.h2d_ev,
        ctx.h2d_evs,
        ctx.scratch,
        None,
    ).inspect_err(|_| { let _ = ctx.h2d.synchronize(); })?;
    k::moe_combine(
        &dn,
        &ctx.scratch.all("moe_w"),
        Some(&ctx.scratch.all("sh_y")),
        &ctx.scratch.all("y"),
        k::N_EMBD,
        k::N_EXPERT_USE,
        rows,
        ctx.compute,
    )?;
    k::hc_post(
        &ctx.scratch.all("res"),
        &ctx.scratch.all("y"),
        &ctx.scratch.all("li_inj"),
        rows,
        k::N_EMBD,
        k::HC_MULT,
        0.25,
        ctx.compute,
    )?;
    profile::mark("ffn", ctx.compute)?;
    Ok(())
}
