//! The engine pass over the layer stack for one to four rows.
//!
//! Rows run layer-major (every row through layer `il` before any row enters
//! layer `il + 1`), which is what the MTP verify needs: the batched
//! `DeltaNet` step chains the rows through one state pass (row 0 commits,
//! rows 1.. withhold into their own pending slots), while full attention
//! stays per row — each row's `RoPE` turns by its own position and each
//! row's selection reads the pool state its predecessors left.
//!
//! The math order follows the Prometheus reference (`hc_mix -> block ->
//! hc_post`, per half), with the kernels' own bit-exact forms.

use inkwell_core::{Error, Result};
use inkwell_cuda::arena::{DeviceSlice, PinnedRing};
use inkwell_cuda::exl3;
use inkwell_cuda::graph::Graph;
use inkwell_cuda::qwen4 as k;
use inkwell_cuda::stream::{CudaEvent, CudaStream};
use inkwell_cuda::sys;
use inkwell_pager::Pager;

use super::glue;
use super::moe::{self, ExpertSources};
use super::ple;
use super::dp::Dp;
use super::profile;
use super::state::{nky_for_shape, SSM_D_INNER as SDI, Scratch};
use super::weights::{u32n, Exl3W, F16W, F32W, Weights};

/// Per-layer static segments captured as CUDA graphs (`INKWELL_Q4_GRAPHS=1`).
///
/// A segment's kernels are pointer-stable across passes (scratch planes,
/// weights and per-layer state live at fixed addresses), so a capture taken
/// on a segment's first use replays for every later pass of the same row
/// count: one graph launch replaces ~10-20 host-side kernel launches per
/// segment. Everything input-dependent — positions, router draws, the pager
/// fills, the attention indexer's host round trips — stays outside the
/// segments, between them, in stream order.
#[derive(Debug, Default)]
pub struct GraphCache {
    /// graphs on?
    on: bool,
    /// `(layer, segment, rows)` -> captured segment
    map: std::collections::HashMap<(u32, u8, usize), Graph>,
    /// `(layer, segment, rows)` -> seen count before capture (avoids capturing
    /// one-shot `rows` widths such as a final `rows=1` tail token)
    seen: std::collections::HashMap<(u32, u8, usize), u8>,
}

impl GraphCache {
    /// Arm from the environment (off under the profiler: a stream sync
    /// inside a capture is illegal, and the marks sync).
    #[must_use]
    pub fn from_env() -> Self {
        let on = inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.qwen4().graphs) && !profile::on();
        Self { on, map: std::collections::HashMap::new(), seen: std::collections::HashMap::new() }
    }

    /// Graphs active?
    #[must_use]
    pub fn on(&self) -> bool { self.on }
}

/// Run one static segment: replay its graph when one exists, capture +
/// launch on second use for trunk segments (first use for drafter segments),
/// or run bare when graphs are off or during prefill.
#[expect(clippy::fn_params_excessive_bools, reason = "`active` is the prefill-vs-decode arm, one call site per segment")]
pub(in crate::qwen4) fn run_seg(
    cache: &mut GraphCache, key: (u32, u8, usize), stream: &CudaStream,
    active: bool, seg: impl FnOnce() -> Result<()>,
) -> Result<()> {
    if !cache.on || !active {
        return seg();
    }
    if let Some(g) = cache.map.get(&key) {
        return g.launch(stream);
    }
    if key.0 != u32::MAX {
        let count = cache.seen.entry(key).or_insert(0);
        if *count == 0 {
            *count = 1;
            return seg();
        }
    }
    let g = Graph::capture(stream, seg)?;
    g.launch(stream)?;
    cache.map.insert(key, g);
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum HeadMode { Skip, Logits, Argmax }

/// The scratch bundle one pass runs against.
pub struct Ctx<'a> {
    /// weights
    pub w: &'a Weights,
    /// per-step scratch planes
    pub scratch: &'a Scratch,
    /// pinned staging ring
    pub ring: &'a mut PinnedRing,
    /// compute stream (everything queues here, in order)
    pub compute: &'a CudaStream,
    /// staging stream (the pager's bank fills)
    pub h2d: &'a CudaStream,
    /// the h2d-completion event the compute stream waits on (the `MoE` miss
    /// copies' ordering point)
    pub h2d_ev: &'a CudaEvent,
    /// per-chunk fill completion events (overlapped `MoE` decode)
    pub h2d_evs: &'a [CudaEvent],
    /// optional per-pass host-pager fill counter
    pub fills: Option<&'a std::sync::atomic::AtomicU64>,
    /// device streaming multiprocessor count for split-K heuristics
    pub sm_count: usize,
}

impl std::fmt::Debug for Ctx<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The ring and the streams are opaque handles: report the shape only.
        f.debug_struct("Ctx")
            .field("n_layer", &self.w.config.n_layer)
            .finish_non_exhaustive()
    }
}

/// The full layer stack for `rows` tokens whose embeddings are already in
/// the `res` plane, at absolute positions `pos0 + r`. On return the `res`
/// plane holds each row's post-stack residual and the logits/argmax planes
/// hold the head's outputs (when `with_head`).
///
/// `committed` is the token history before `pos0` (the Engram windows read
/// it); `rows_tokens` is the batch's own tokens in row order. `ple_snaps`,
/// when given, receives each row's Engram history snapshot. The caller has
/// already committed the batch's host KV rows (`Engine::ensure_host_kv`).
///
/// # Errors
/// Any kernel or loader failure surfaces as [`Error`].
#[expect(
    clippy::too_many_arguments,
    reason = "one batch shares layer state and final head policy"
)]
pub(crate) fn run_layers(
    ctx: &mut Ctx<'_>,
    plan: &mut super::Plan,
    pager: &mut Pager,
    sources: &ExpertSources,
    dp: Option<&Dp>,
    rows: usize,
    pos0: usize,
    committed: &[u32],
    rows_tokens: &[u32],
    ple_snaps: Option<&[DeviceSlice]>,
    mut marks: Option<&mut super::state::RowMarks>,
    head_mode: HeadMode,
    cancelled: &dyn Fn() -> bool,
) -> Result<()> {
    let with_head = head_mode != HeadMode::Skip;
    super::check_context(plan.ctx_cap, pos0, rows)?;
    if with_head && !ctx.scratch.has_head() {
        return Err(Error::Invalid("tiled prefill scratch does not support the head".into()));
    }
    // graphs pay off at decode row counts only: a prefill chunk's launch
    // overhead is already amortized over its rows, and tiled prefill scratch
    // is transient (it has no head planes). Decode/verify batches of
    // 1..=MAX_ROWS share the persistent scratch, weights and state, so every
    // static segment is pointer-stable and replayable for rows 2..=MAX_ROWS.
    let segs_on = graph_eligible((ctx.scratch.has_head() && plan.graphs.on()).then_some(rows));
    if rows > super::MAX_ROWS || !with_head {
        plan.flush_deltanet_pending(ctx.compute)?;
    }
    if plan.ple.is_some() && rows <= super::MAX_ROWS {
        ple::prefetch_rows(ctx.w, plan, committed, rows_tokens);
    }
    for il in 0..ctx.w.config.n_layer {
        if cancelled() {
            return Err(Error::Cancelled);
        }
        run_layer(ctx, plan, pager, sources, dp, LayerBatch {
            layer: il, rows, pos0, committed, tokens: rows_tokens,
        }, ple_snaps, marks.as_deref_mut(), LayerMode::Batch { head_mode, segs_on })?;
    }
    // The host pager path may have evicted or refilled bank slots the
    // device pager believed it owned: drop every tag so the next dp visit
    // re-fills from the pool instead of trusting stale slot contents.
    if let Some(d) = dp.filter(|_| rows > 4) {
        d.invalidate(ctx.compute)?;
    }
    if with_head {
        head(ctx, rows, head_mode)?;
        profile::mark("head", ctx.compute)?;
    }
    sources.flush_deferred_promote();
    sources.sample_memory(crate::smart_mem::Sample::Throttled);
    Ok(())
}

pub(super) struct LayerBatch<'a> {
    pub layer: u32,
    pub rows: usize,
    pub pos0: usize,
    pub committed: &'a [u32],
    pub tokens: &'a [u32],
}

pub(super) enum LayerMode {
    Prefill { scan: bool },
    Batch { head_mode: HeadMode, segs_on: bool },
}

#[expect(clippy::too_many_arguments, clippy::too_many_lines,
    reason = "one layer sequence with shared prefill and decode kernels")]
pub(super) fn run_layer(
    ctx: &mut Ctx<'_>,
    plan: &mut super::Plan,
    pager: &mut Pager,
    sources: &ExpertSources,
    dp: Option<&Dp>,
    batch: LayerBatch<'_>,
    ple_snaps: Option<&[DeviceSlice]>,
    marks: Option<&mut super::state::RowMarks>,
    mode: LayerMode,
) -> Result<()> {
    let LayerBatch { layer: il, rows, pos0, committed, tokens: rows_tokens } = batch;
    let (with_head, segs_on) = match mode {
        LayerMode::Prefill { .. } => (false, false),
        LayerMode::Batch { head_mode, segs_on } => (head_mode != HeadMode::Skip, segs_on),
    };
    let l = &ctx.w.layers[il as usize];
    if plan.ple.is_some() && il == 1 {
        ple::apply(
            ctx.w,
            plan,
            ctx.scratch,
            ctx.ring,
            ctx.compute,
            rows,
            committed,
            rows_tokens,
            ple_snaps,
        )?;
        profile::prefill_event("ple", ctx.compute)?;
    }
    let rec = ctx.w.config.is_recurrent(il);
    let dp_on = dp.is_some() && rows <= 4;
    let bank = plan.shared_bank.filter(|_| pager.n_slots() > plan.bank.len() / plan.slot_bytes)
        .unwrap_or(plan.bank);
    let mut pf_slots: Vec<u32> = Vec::new();
    if !dp_on && rows >= 64 && sources.smart_enabled() && matches!(mode, LayerMode::Prefill { .. }) {
        plan.pred_ev.record(ctx.compute)?;
        ctx.h2d.wait_event(&plan.pred_ev)?;
        let all_ids: Vec<u32> = (0..ctx.w.config.n_expert).collect();
        let direct_ids = sources.filter_direct_hits(il, &all_ids);
        if pager.prefetch_layer(il, &direct_ids, ctx.w.config.n_expert as usize) > 0 {
            let mut pf_fills = Vec::new();
            pager.drain_fills(&mut pf_fills);
            pf_slots.extend(pf_fills.iter().map(|&(_, _, slot)| slot));
            let geom = &ctx.w.expert_geom[il as usize];
            moe::stage_fills(ctx.w, sources, &bank, geom.total, geom, il, &pf_fills, ctx.ring, ctx.h2d, dp, matches!(mode, LayerMode::Prefill { scan: true }), None)?;
            ctx.h2d_ev.record(ctx.h2d)?;
        }
    }
    // ---- segment 0: attention mixer + the half's input projections ----
    run_seg(&mut plan.graphs, (il, 0, rows), ctx.compute, segs_on, || {
        hc_mix(ctx, &l.hc_norm[0], &l.hc_down[0], &l.hc_up[0], &l.inject[0], rows)?;
        if rec { deltanet_proj(ctx, l, rows) } else { attn_proj(ctx, l, rows) }
    })?;
    sources.flush_deferred_promote();
    profile::mark("hc_mix", ctx.compute)?;
    // ---- the position- and host-dependent middle: never captured ----
    if rec {
        let Some(st) = plan.rec[il as usize].as_ref() else {
            return Err(Error::Invalid("plan missing the layer's state".to_owned()));
        };
        let commit_chunk = rows > 1 && !with_head && marks.is_none();
        deltanet_conv(ctx, l, st, rows, pos0, commit_chunk.then_some(()), marks.as_ref().map(|_| ()))?;
        let segment = if commit_chunk { 5 } else { 1 };
        run_seg(&mut plan.graphs, (il, segment, rows), ctx.compute, segs_on && commit_chunk, || {
            deltanet_delta(ctx, st, l, rows, commit_chunk.then_some(()))
        })?;
        if rows <= super::MAX_ROWS && !commit_chunk {
            if let Some(st) = plan.rec[il as usize].as_mut() {
                st.pending_slots = 0;
            }
        }
    } else {
        full_attn_rows(ctx, plan, l, il, rows, pos0, marks)?;
        let o_proj = need(&l.o_proj, "o_proj")?;
        let attn_out = ctx.scratch.all("attn_out");
        let xh = ctx.scratch.all("xh");
        let t2 = ctx.scratch.all("t2");
        let y = ctx.scratch.all("y");
        run_seg(&mut plan.graphs, (il, 1, rows), ctx.compute, segs_on, || {
            exl3_proj(o_proj, &attn_out, &xh, &t2, &y, rows, ctx.scratch.w_q8(), ctx.sm_count, ctx.compute)
        })?;
    }
    profile::prefill_event(if rec { "deltanet" } else { "full_attn" }, ctx.compute)?;
    profile::mark("attn", ctx.compute)?;
    // ---- segment 2: block epilogue, FFN mixer, router, route ----
    let res = ctx.scratch.all("res");
    let y = ctx.scratch.all("y");
    let li_inj = ctx.scratch.all("li_inj");
    run_seg(&mut plan.graphs, (il, 2, rows), ctx.compute, segs_on, || {
        k::hc_post(&res, &y, &li_inj, rows, k::N_EMBD, k::HC_MULT, 0.25, ctx.compute)?;
        hc_mix(ctx, &l.hc_norm[1], &l.hc_down[1], &l.hc_up[1], &l.inject[1], rows)?;
        ffn_route(ctx, l, rows)
    })?;
    profile::mark("hc_post", ctx.compute)?;
    // ---- the router's draws: device pager on the decode path (no host
    // sync), else the host pager resolve ----
    // When running unprofiled on CUDA, launch `ffn_shared` immediately after
    // segment 2 and D2H `moe_ids` on `ctx.h2d` (waiting only on `pred_ev` after
    // segment 2). That eliminates the compute-stream sync bubble before
    // `ffn_shared` and overlaps `pager.resolve_into` + expert H2D fills with
    // the shared expert's GPU kernels.
    let ids = ctx.scratch.all("moe_ids");
    let overlap_route = !dp_on && rows <= super::MAX_ROWS && cfg!(not(feature = "host-glue")) && !profile::on();
    let route = if dp_on {
        run_seg(&mut plan.graphs, (il, 3, rows), ctx.compute, segs_on, || ffn_shared(ctx, l, rows))?;
        profile::mark("moe_shared", ctx.compute)?;
        None
    } else if overlap_route {
        plan.pred_ev.record(ctx.compute)?;
        run_seg(&mut plan.graphs, (il, 3, rows), ctx.compute, segs_on, || ffn_shared(ctx, l, rows))?;
        ctx.h2d.wait_event(&plan.pred_ev)?;
        let mut route = moe::route_ids(
            pager,
            il,
            &ids,
            rows,
            k::N_EXPERT_USE,
            ctx.ring,
            ctx.h2d,
        )?;
        if let Some(fills) = ctx.fills {
            fills.fetch_add(route.fills.len() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        route.scan = matches!(mode, LayerMode::Prefill { scan: true });
        route.inflight_slots = pf_slots;
        Some(route)
    } else {
        let mut route = moe::route_ids(
            pager,
            il,
            &ids,
            rows,
            k::N_EXPERT_USE,
            ctx.ring,
            ctx.compute,
        )?;
        if let Some(fills) = ctx.fills {
            fills.fetch_add(route.fills.len() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        route.scan = matches!(mode, LayerMode::Prefill { scan: true });
        route.inflight_slots = pf_slots;
        run_seg(&mut plan.graphs, (il, 3, rows), ctx.compute, segs_on, || ffn_shared(ctx, l, rows))?;
        profile::mark("moe_shared", ctx.compute)?;
        Some(route)
    };
    // ---- the miss fills + the fused routed-expert launches ----
    let dn = ctx.scratch.all("moe_dn");
    if let (Some(d), true) = (dp, dp_on) {
        moe::experts_forward_dp(
            d,
            &bank,
            il,
            &ctx.w.expert_geom[il as usize],
            &ids,
            &ctx.scratch.all("mixed"),
            &dn,
            rows,
            k::N_EXPERT_USE,
            ctx.scratch,
            ctx.compute,
        )?;
    } else if let Some(route) = &route {
        moe::experts_forward(
            route,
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
            dp,
        ).inspect_err(|_| { let _ = ctx.h2d.synchronize(); })?;
    }
    // ---- segment 4: combine + block epilogue ----
    // Segment 4 follows the cross-stream h2d_ev wait on multi-row passes;
    // keep it uncaptured for rows > 1 so replay never inherits an unrecorded
    // cross-stream dependency (CUDA 700), while segments 0..3 stay graphed.
    let wts = ctx.scratch.all("moe_w");
    run_seg(&mut plan.graphs, (il, 4, rows), ctx.compute, segs_on && rows == 1, || {
        k::moe_combine(
            &dn, &wts, Some(&ctx.scratch.all("sh_y")), &ctx.scratch.all("y"),
            k::N_EMBD, k::N_EXPERT_USE, rows, ctx.compute,
        )?;
        k::hc_post(
            &ctx.scratch.all("res"), &ctx.scratch.all("y"), &ctx.scratch.all("li_inj"),
            rows, k::N_EMBD, k::HC_MULT, 0.25, ctx.compute,
        )
    })?;
    profile::mark("ffn", ctx.compute)?;
    Ok(())
}

mod mix;
pub(super) use mix::hc_mix;
/// One EXL3 projection for `rows` contiguous rows: `had_in`, `gemv`, `had_out`.
///
/// `x` is `rows * w.k` f32, `y` `rows * w.n`; `t` holds `nky * rows * w.n` f32
/// and `xh` holds `rows * w.k`. Rows past `MAX_ROWS` use the tiled prefill GEMM.
///
/// An attached adapter then adds its delta to `y`, reusing `xh` as scratch;
/// `x` must therefore not overlap `xh`, `t` or `y`.
///
/// # Errors
/// Any kernel failure surfaces as [`Error`].
#[expect(clippy::too_many_arguments, reason = "Projection parameters mirror the device launch contract")]
pub fn exl3_proj(
    w: &Exl3W, x: &DeviceSlice, xh: &DeviceSlice, t: &DeviceSlice, y: &DeviceSlice,
    rows: usize, w_q8: Option<&DeviceSlice>, sm_count: usize, stream: &CudaStream,
) -> Result<()> {
    let nky = nky_for_shape(w.k, w.n, sm_count);
    if rows == 1 {
        exl3::had_in(x, &w.suh, xh, w.k, stream)?;
        if nky == 1 && exl3::gemv_fused_had(&w.trel, xh, &w.svh, y, 1, w.k, w.n, w.rate, stream)? {
            return Ok(());
        }
        exl3::gemv_m1(&w.trel, xh, t, w.k, w.n, w.rate, nky, stream)?;
        exl3::had_out(t, &w.svh, y, w.n, nky, w.n, stream)?;
    } else if rows <= super::MAX_ROWS {
        exl3::had_in_b(x, &w.suh, xh, w.k, rows, stream)?;
        if nky == 1 && exl3::gemv_fused_had(&w.trel, xh, &w.svh, y, rows, w.k, w.n, w.rate, stream)? {
            return Ok(());
        }
        exl3::gemv_batched(&w.trel, xh, t, rows, w.k, w.n, w.rate, nky, stream)?;
        exl3::had_out_b(t, &w.svh, y, w.n, nky, rows * w.n, rows, stream)?;
    } else {
        exl3_proj_pf_raw(w, x, xh, t, rows, w_q8, stream)?;
        exl3::had_out_pf(t, &w.svh, y, rows, w.n, stream)?;
    }
    match &w.lora {
        Some(lora) => lora.apply(x, xh, y, rows, stream),
        None => Ok(()),
    }
}

fn exl3_proj_pf_raw(
    w: &Exl3W, x: &DeviceSlice, xh: &DeviceSlice, t: &DeviceSlice, rows: usize,
    w_q8: Option<&DeviceSlice>, stream: &CudaStream,
) -> Result<()> {
    if !exl3::try_pf_fused(exl3::PfInput::Had(x, &w.suh), &w.trel, xh, t, w_q8,
        rows, w.k, w.n, w.rate, stream)? {
        exl3::had_in_pf(x, &w.suh, xh, rows, w.k, stream)?;
        exl3::gemm_pf(&w.trel, xh, t, rows, w.k, w.n, w.rate, stream)?;
    }
    Ok(())
}

mod recurrent;
use recurrent::{deltanet_proj, deltanet_conv, deltanet_delta};
mod attention;
use attention::{attn_proj, full_attn_rows};
mod selection;
use selection::{select_batch, select_top_batch, expand_cells};
mod output;
pub(crate) use output::head;
use output::{ffn_route, ffn_shared};
mod transfer;
pub use transfer::{q8_quantize, f16_bits, idx_rmsnorm, idx_rmsnorm_into};
use transfer::{need, d2h_i32, h2d_f32};

static ATTN_ONLINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn graph_eligible(rows: Option<usize>) -> bool {
    rows.is_some_and(|rows| (1..=super::MAX_ROWS).contains(&rows))
}

#[test]
fn graph_eligibility_covers_decode_rows_and_rejects_transient_scratch() {
    assert!(!graph_eligible(None));
    for rows in 1..=super::MAX_ROWS {
        assert!(graph_eligible(Some(rows)));
    }
    assert!(!graph_eligible(Some(super::MAX_ROWS + 1)));
}
