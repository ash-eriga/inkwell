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
use super::state::{nky_of, SSM_D_INNER as SDI, Scratch};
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
}

impl GraphCache {
    /// Arm from the environment (off under the profiler: a stream sync
    /// inside a capture is illegal, and the marks sync).
    #[must_use]
    pub fn from_env() -> Self {
        let on = inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.qwen4().graphs) && !profile::on();
        Self {
            on,
            map: std::collections::HashMap::new(),
        }
    }

    /// Graphs active?
    #[must_use]
    pub fn on(&self) -> bool {
        self.on
    }
}

/// Run one static segment: replay its graph when one exists, capture +
/// launch on first use, or run bare when graphs are off (or the batch is a
/// prefill chunk, whose launch overhead the row count already amortizes).
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "`active` is the prefill-vs-decode arm, one call site per segment"
)]
fn run_seg(
    cache: &mut GraphCache,
    key: (u32, u8, usize),
    stream: &CudaStream,
    active: bool,
    seg: impl FnOnce() -> Result<()>,
) -> Result<()> {
    if !cache.on || !active {
        return seg();
    }
    if let Some(g) = cache.map.get(&key) {
        return g.launch(stream);
    }
    let g = Graph::capture(stream, seg)?;
    g.launch(stream)?;
    cache.map.insert(key, g);
    Ok(())
}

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
/// when given, receives each row's Engram history snapshot.
///
/// # Errors
/// Any kernel or loader failure surfaces as [`Error`].
#[expect(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    clippy::too_many_lines,
    reason = "the engine pass's full context; `with_head` selects the final head; one coherent layer sequence of segments and dynamic stops"
)]
pub fn run_layers(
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
    with_head: bool,
) -> Result<()> {
    super::check_context(plan.ctx_cap, pos0, rows)?;
    if with_head && !ctx.scratch.has_head() {
        return Err(Error::Invalid("tiled prefill scratch does not support the head".into()));
    }
    // graphs pay off at decode row counts only: a prefill chunk's launch
    // overhead is already amortized over its rows. Single-row passes only:
    // the M=4 verify enqueues a cross-stream `h2d_ev` wait right before the
    // first segment-4 capture, and a capture that inherits the unrecorded
    // dependency crashes on replay (CUDA 700, deterministic at M=4).
    let segs_on = graph_eligible((ctx.scratch.has_head() && plan.graphs.on()).then_some(rows));
    for il in 0..ctx.w.config.n_layer {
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
        }
        let rec = ctx.w.config.is_recurrent(il);
        // ---- segment 0: attention mixer + the half's input projections ----
        run_seg(&mut plan.graphs, (il, 0, rows), ctx.compute, segs_on, || {
            hc_mix(ctx, &l.hc_norm[0], &l.hc_down[0], &l.hc_up[0], &l.inject[0], rows)?;
            if rec {
                deltanet_proj(ctx, l, rows)
            } else {
                attn_proj(ctx, l, rows)
            }
        })?;
        profile::mark("hc_mix", ctx.compute)?;
        // ---- the position- and host-dependent middle: never captured ----
        if rec {
            let Some(st) = plan.rec[il as usize].as_ref() else {
                return Err(Error::Invalid("plan missing the layer's state".to_owned()));
            };
            let commit_chunk = rows > 1 && !with_head && marks.is_none();
            deltanet_conv(ctx, l, st, rows, pos0, commit_chunk.then_some(()), marks.as_ref().map(|_| ()))?;
            let segment = if commit_chunk { 5 } else { 1 };
            run_seg(&mut plan.graphs, (il, segment, rows), ctx.compute, segs_on, || {
                deltanet_delta(ctx, st, l, rows, commit_chunk.then_some(()))
            })?;
        } else {
            full_attn_rows(ctx, plan, l, il, rows, pos0, marks.as_deref_mut())?;
            let o_proj = need(&l.o_proj, "o_proj")?;
            let attn_out = ctx.scratch.all("attn_out");
            let xh = ctx.scratch.all("xh");
            let t2 = ctx.scratch.all("t2");
            let y = ctx.scratch.all("y");
            run_seg(&mut plan.graphs, (il, 1, rows), ctx.compute, segs_on, || {
                exl3_proj(o_proj, &attn_out, &xh, &t2, &y, rows, ctx.scratch.w_q8(), ctx.compute)
            })?;
        }
        profile::mark("attn", ctx.compute)?;
        // ---- segment 2: block epilogue, FFN mixer, router, route ----
        let res = ctx.scratch.all("res");
        let y = ctx.scratch.all("y");
        let li_inj = ctx.scratch.all("li_inj");
        run_seg(&mut plan.graphs, (il, 2, rows), ctx.compute, segs_on, || {
            k::hc_post(
                &res,
                &y,
                &li_inj,
                rows,
                k::N_EMBD,
                k::HC_MULT,
                0.25,
                ctx.compute,
            )?;
            hc_mix(ctx, &l.hc_norm[1], &l.hc_down[1], &l.hc_up[1], &l.inject[1], rows)?;
            ffn_route(ctx, l, rows)
        })?;
        profile::mark("hc_post", ctx.compute)?;
        // ---- the router's draws: device pager on the decode path (no host
        // sync), else the host pager resolve ----
        let ids = ctx.scratch.all("moe_ids");
        let dp_on = dp.is_some() && rows <= 4;
        let route = if dp_on {
            None
        } else {
            Some(moe::route_ids(
                pager,
                il,
                &ids,
                rows,
                k::N_EXPERT_USE,
                ctx.ring,
                ctx.compute,
            )?)
        };
        // ---- segment 3: the shared expert ----
        run_seg(&mut plan.graphs, (il, 3, rows), ctx.compute, segs_on, || {
            ffn_shared(ctx, l, rows)
        })?;
        profile::mark("moe_shared", ctx.compute)?;
        // ---- the miss fills + the fused routed-expert launches ----
        let dn = ctx.scratch.all("moe_dn");
        let bank = plan.bank;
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
                ctx.scratch,
                dp,
            )?;
        }
        // ---- segment 4: combine + block epilogue ----
        let wts = ctx.scratch.all("moe_w");
        run_seg(&mut plan.graphs, (il, 4, rows), ctx.compute, segs_on, || {
            k::moe_combine(
                &dn,
                &wts,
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
            )
        })?;
        profile::mark("ffn", ctx.compute)?;
    }
    // The host pager path may have evicted or refilled bank slots the
    // device pager believed it owned: drop every tag so the next dp visit
    // re-fills from the pool instead of trusting stale slot contents.
    if let Some(d) = dp {
        if rows > super::MAX_ROWS {
            d.invalidate(ctx.compute)?;
        }
    }
    if with_head {
        head(ctx, rows)?;
        profile::mark("head", ctx.compute)?;
    }
    Ok(())
}

/// One hyper-connection mixer for all rows: normalize, low-rank mix, inject
/// rows.
///
/// Reads the `res` plane, writes `xn`, `li_rank` (256 per row), `li_inj`
/// (4 per row), `gate`, and `mixed`.
fn hc_mix(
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
        k::NormReduce::Parallel,
        ctx.compute,
    )?;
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
    k::hc_pre_act(&li_rank, rows, k::HC_RANK, k::HC_RANK, 0.25, ctx.compute)?;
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

/// One EXL3 projection for `rows` contiguous rows: `had_in`, `gemv`,
/// `had_out`.
///
/// `x` is `rows * w.k` f32, `y` `rows * w.n`; `t` must hold
/// `nky(w.k) * rows * w.n` f32 and `xh` `rows * w.k`. Rows past the batched
/// GEMV's 4-row arms take the tiled prefill GEMM (`t` then only needs
/// `rows * w.n`, which every caller's plane covers).
///
/// # Errors
/// Any kernel failure surfaces as [`Error`].
#[expect(clippy::too_many_arguments, reason = "Projection parameters mirror the device launch contract")]
pub fn exl3_proj(
    w: &Exl3W,
    x: &DeviceSlice,
    xh: &DeviceSlice,
    t: &DeviceSlice,
    y: &DeviceSlice,
    rows: usize,
    w_q8: Option<&DeviceSlice>,
    stream: &CudaStream,
) -> Result<()> {
    let nky = nky_of(w.k);
    if rows == 1 {
        exl3::had_in(x, &w.suh, xh, w.k, stream)?;
        exl3::gemv_m1(&w.trel, xh, t, w.k, w.n, w.rate, nky, stream)?;
        exl3::had_out(t, &w.svh, y, w.n, nky, w.n, stream)?;
    } else if rows <= super::MAX_ROWS {
        exl3::had_in_b(x, &w.suh, xh, w.k, rows, stream)?;
        exl3::gemv_batched(&w.trel, xh, t, rows, w.k, w.n, w.rate, nky, stream)?;
        exl3::had_out_b(t, &w.svh, y, w.n, nky, rows * w.n, rows, stream)?;
    } else {
        exl3_proj_pf_raw(w, x, xh, t, rows, w_q8, stream)?;
        exl3::had_out_pf(t, &w.svh, y, rows, w.n, stream)?;
    }
    Ok(())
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

/// The recurrent half's input projections and gate (static segment tail):
/// `qkv`/`z` EXL3 projections, the `beta`/`alpha` f16 GEMV, and the gate
/// kernel that folds `dt_bias` and `A_log` in.
///
/// Writes `qkv`, `z`, and `bg` (beta at `bg[r][0..32]`, gate at
/// `bg[r][32..64]`).
///
/// # Errors
/// Any kernel failure surfaces as [`Error`].
fn deltanet_proj(
    ctx: &mut Ctx<'_>,
    l: &super::weights::LayerW,
    rows: usize,
) -> Result<()> {
    let in_qkv = need(&l.in_qkv, "in_proj_qkv")?;
    let in_z = need(&l.in_z, "in_proj_z")?;
    let in_ab = need(&l.in_ab, "in_proj_a/b")?;
    let dt = need(&l.dt_bias, "dt_bias")?;
    let av = need(&l.a_vec, "A_log")?;

    let mixed = ctx.scratch.all("mixed");
    let qkv = ctx.scratch.all("qkv");
    let z = ctx.scratch.all("z");
    let xh = ctx.scratch.all("xh");
    let t_wide = ctx.scratch.all("t_wide");
    let t_z = ctx.scratch.all("t_z");
    let ba = ctx.scratch.all("ba");
    let bg = ctx.scratch.all("bg");

    exl3_proj(in_qkv, &mixed, &xh, &t_wide, &qkv, rows, ctx.scratch.w_q8(), ctx.compute)?;
    exl3_proj(in_z, &mixed, &xh, &t_z, &z, rows, ctx.scratch.w_q8(), ctx.compute)?;
    glue::gemv_f16_pf(
        ctx.scratch.w_q8(),
        &ctx.w.dir,
        in_ab,
        &mixed,
        &ba,
        rows,
        2 * k::SSM_N_V_HEAD,
        k::N_EMBD,
        ctx.ring,
        ctx.compute,
    )?;
    // beta/alpha gate over all rows: beta at bg[r][0..32], gate at bg[r][32..64].
    k::deltanet_gate(
        &ba,
        &dt.w,
        &av.w,
        &bg,
        &bg.range(32 * 4, rows * 64 * 4 - 32 * 4),
        k::SSM_N_V_HEAD,
        rows,
        2 * k::SSM_N_V_HEAD,
        2 * k::SSM_N_V_HEAD,
        ctx.compute,
    )
}

/// The conv pass over `q|k|v` stays outside the graphs because positions change.
///
/// # Errors
/// Any kernel failure surfaces as [`Error`].
#[allow(clippy::too_many_arguments, reason = "dispatch needs both commit and rollback modes")]
fn deltanet_conv(
    ctx: &mut Ctx<'_>,
    l: &super::weights::LayerW,
    st: &super::state::RecState,
    rows: usize,
    pos0: usize,
    commit_chunk: Option<()>,
    rollback: Option<()>,
) -> Result<()> {
    let conv_w = need(&l.conv_w, "conv1d")?;
    let qkv = ctx.scratch.all("qkv");
    let conv_out = ctx.scratch.all("conv_out");
    if commit_chunk.is_some() && rows > super::MAX_ROWS {
        return k::conv1d_rows(
            &st.conv, &qkv, &conv_w.w, &conv_out, k::SSM_CONV_CHANNELS,
            k::SSM_CONV_K, u32n(pos0), rows, k::SSM_CONV_CHANNELS,
            k::SSM_CONV_CHANNELS, ctx.compute,
        );
    }
    let conv_f = (k::SSM_CONV_K - 1) * k::SSM_CONV_CHANNELS;
    for r in 0..rows {
        // snapshot only the verify batch's rows: `snaps` holds MAX_ROWS - 1
        // rollback points and nothing rolls a prefill chunk back
        if rollback.is_some() && r > 0 && r - 1 < st.snaps.len() {
            k::conv_copy(&st.snaps[r - 1], &st.conv, conv_f, ctx.compute)?;
        }
        k::conv1d_ring(
            &st.conv,
            &qkv.range(r * k::SSM_CONV_CHANNELS * 4, k::SSM_CONV_CHANNELS * 4),
            &conv_w.w,
            &conv_out.range(r * k::SSM_CONV_CHANNELS * 4, k::SSM_CONV_CHANNELS * 4),
            k::SSM_CONV_CHANNELS,
            k::SSM_CONV_K,
            u32n(pos0 + r),
            ctx.compute,
        )?;
    }
    Ok(())
}

/// The recurrent half's delta step, gated norm and output projection
/// (static segment): the chained multi-row step (4-row groups with an
/// ascending fold past four rows, every row committing), then `out_proj`.
///
/// # Errors
/// Any kernel failure surfaces as [`Error`].
fn deltanet_delta(
    ctx: &mut Ctx<'_>,
    st: &super::state::RecState,
    l: &super::weights::LayerW,
    rows: usize,
    commit: Option<()>,
) -> Result<()> {
    let commit = commit.is_some();
    let ssm_norm = need(&l.ssm_norm, "norm")?;
    let out_proj = need(&l.out_proj, "out_proj")?;

    let bg = ctx.scratch.all("bg");
    let conv_out = ctx.scratch.all("conv_out");
    let dn_norm = ctx.scratch.all("dn_norm");
    let dn_out = ctx.scratch.all("dn_out");
    let xh = ctx.scratch.all("xh");
    let t2 = ctx.scratch.all("t2");
    let y = ctx.scratch.all("y");

    if commit && rows > 1 {
        k::deltanet_chunk(&st.state, &conv_out, &bg, &dn_out, rows, ctx.w.config.rms_eps, ctx.compute)?;
    } else {
        let qk = k::SSM_N_K_HEAD * k::SSM_D_STATE;
        let co = |r: usize| conv_out.range(r * k::SSM_CONV_CHANNELS * 4, k::SSM_CONV_CHANNELS * 4);
        let qs: Vec<DeviceSlice> = (0..rows).map(|r| co(r).range(0, qk * 4)).collect();
        let ks: Vec<DeviceSlice> = (0..rows).map(|r| co(r).range(qk * 4, qk * 4)).collect();
        let vs: Vec<DeviceSlice> =
            (0..rows).map(|r| co(r).range(2 * qk * 4, SDI * 4)).collect();
        let gs: Vec<DeviceSlice> = (0..rows)
            .map(|r| bg.range(r * 64 * 4 + 32 * 4, k::SSM_N_V_HEAD * 4))
            .collect();
        let bs: Vec<DeviceSlice> = (0..rows)
            .map(|r| bg.range(r * 64 * 4, k::SSM_N_V_HEAD * 4))
            .collect();
        let outs: Vec<DeviceSlice> = (0..rows)
            .map(|r| dn_out.range(r * SDI * 4, SDI * 4))
            .collect();
        let rows_abi = k::DeltaRows {
            q: &qs,
            k: &ks,
            v: &vs,
            gate: &gs,
            beta: &bs,
            out: &outs,
        };
        // The chained delta step caps at 4 rows: within a group, row 0 commits
        // and rows 1.. withhold into the pending slots, which the caller folds
        // (the verify's rollback semantics). A wider batch — prefill — runs
        // 4-row groups and folds each group's withheld updates right after it,
        // in ascending order, so every row commits exactly as a serial pass
        // would.
        if rows <= super::MAX_ROWS {
            k::deltanet_step_multi(
                &st.state,
                &rows_abi,
                &st.pending,
                k::DELTANET_PENDING,
                k::SSM_N_K_HEAD,
                k::SSM_N_V_HEAD,
                ctx.w.config.rms_eps,
                ctx.compute,
            )?;
        } else {
            for g in 0..rows.div_ceil(4) {
                let at = g * 4;
                let m = (rows - at).min(4);
                let group = k::DeltaRows {
                    q: &qs[at..at + m],
                    k: &ks[at..at + m],
                    v: &vs[at..at + m],
                    gate: &gs[at..at + m],
                    beta: &bs[at..at + m],
                    out: &outs[at..at + m],
                };
                k::deltanet_step_multi(
                    &st.state,
                    &group,
                    &st.pending,
                    k::DELTANET_PENDING,
                    k::SSM_N_K_HEAD,
                    k::SSM_N_V_HEAD,
                    ctx.w.config.rms_eps,
                    ctx.compute,
                )?;
                for slot in 0..m - 1 {
                    k::deltanet_fold(
                        &st.state,
                        &st.pending.range(
                            slot * k::DELTANET_PENDING * 4,
                            k::DELTANET_PENDING * 4,
                        ),
                        k::SSM_N_K_HEAD,
                        k::SSM_N_V_HEAD,
                        ctx.compute,
                    )?;
                }
            }
        }
    }
    // gated norm of the delta-rule output against the z gate, then out_proj
    let z = ctx.scratch.all("z");
    k::gated_rmsnorm(
        &dn_out,
        &z,
        &ssm_norm.w,
        &dn_norm,
        k::SSM_N_V_HEAD,
        k::SSM_D_STATE,
        rows,
        ctx.w.config.rms_eps,
        0,
        k::NormGate::Sigmoid,
        [SDI, SDI, SDI],
        ctx.compute,
    )?;
    exl3_proj(out_proj, &dn_norm, &xh, &t2, &y, rows, ctx.scratch.w_q8(), ctx.compute)
}

/// The full-attention half's input projections (static segment tail):
/// `q`/`k`/`v` and the indexer's `qk` projection.
///
/// # Errors
/// Any kernel failure surfaces as [`Error`].
fn attn_proj(ctx: &mut Ctx<'_>, l: &super::weights::LayerW, rows: usize) -> Result<()> {
    let q_proj = need(&l.q_proj, "q_proj")?;
    let k_proj = need(&l.k_proj, "k_proj")?;
    let v_proj = need(&l.v_proj, "v_proj")?;
    let idx_qk = need(&l.idx_qk, "index_qk_proj")?;

    let mixed = ctx.scratch.all("mixed");
    let qfull = ctx.scratch.all("qfull");
    let kk = ctx.scratch.all("kk");
    let vv = ctx.scratch.all("vv");
    let idx = ctx.scratch.all("idx");
    let xh = ctx.scratch.all("xh");
    let t_wide = ctx.scratch.all("t_wide");
    let t1 = ctx.scratch.all("t1");
    let t_idx = ctx.scratch.all("t_idx");

    exl3_proj(q_proj, &mixed, &xh, &t_wide, &qfull, rows, ctx.scratch.w_q8(), ctx.compute)?;
    exl3_proj(k_proj, &mixed, &xh, &t1, &kk, rows, ctx.scratch.w_q8(), ctx.compute)?;
    exl3_proj(v_proj, &mixed, &xh, &t1, &vv, rows, ctx.scratch.w_q8(), ctx.compute)?;
    exl3_proj(idx_qk, &mixed, &xh, &t_idx, &idx, rows, ctx.scratch.w_q8(), ctx.compute)
}

/// The full-attention half's per-row pipeline: the indexer D2H, then per-row
/// prep, KV append, indexer bookkeeping, selection and attend. The output
/// projection runs in the caller's next static segment.
///
/// The indexer's pooled keys are quantized on the host (the `Q8_0` block math
/// is host-exact by construction, and the device scores read that store), so
/// this half is the one place a pass stops for the compute stream.
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "one per-row attention pipeline; `idx_qn`/`idx_kn` are the checkpoint's norm names"
)]
fn full_attn_rows(
    ctx: &mut Ctx<'_>,
    plan: &mut super::Plan,
    l: &super::weights::LayerW,
    il: u32,
    rows: usize,
    pos0: usize,
    mut marks: Option<&mut super::state::RowMarks>,
) -> Result<()> {
    let q_norm = need(&l.q_norm, "q_norm")?;
    let k_norm = need(&l.k_norm, "k_norm")?;
    let idx_qn = l
        .idx_qn_host
        .as_ref()
        .ok_or_else(|| Error::Invalid("attention layer without indexer q norm".to_owned()))?;
    let idx_kn = l
        .idx_kn_host
        .as_ref()
        .ok_or_else(|| Error::Invalid("attention layer without indexer k norm".to_owned()))?;

    let qfull = ctx.scratch.all("qfull");
    let kk = ctx.scratch.all("kk");
    let vv = ctx.scratch.all("vv");
    let idx = ctx.scratch.all("idx");
    let q = ctx.scratch.all("q");
    let gsig = ctx.scratch.all("gsig");
    let attn_out = ctx.scratch.all("attn_out");

    let freq = plan.freq;
    let bt = plan.bt;
    let attn_scr = plan.attn_scr;
    let ids_identity = plan.ids_identity;
    let qsa_scores = plan.qsa_scores;
    let qsa_top = plan.qsa_top;

    let batched = rows > 1 && marks.is_none();
    let kv_elems = k::N_HEAD_KV * k::HEAD_DIM;
    let q_elems = k::N_HEAD * k::HEAD_DIM;
    if batched {
        let counts = ctx.scratch.all("attn_counts").range(0, rows * 4);
        sys::memset_async(counts.as_ptr().cast(), 0xff, counts.len(), ctx.compute.raw())?;
        k::attn_qk_prep_rows(
            &qfull, &q_norm.w, &kk, &k_norm.w, &q, &kk, &gsig, &freq, pos0, rows,
            k::N_HEAD, k::N_HEAD_KV, k::HEAD_DIM, k::N_ROT, ctx.w.config.rms_eps,
            k::QkPitches { q_full: 2 * q_elems, k_raw: kv_elems, q: q_elems,
                k: kv_elems, gate_sig: q_elems }, ctx.compute,
        )?;
        let layer = plan.attn[il as usize].as_mut()
            .ok_or_else(|| Error::Invalid("plan missing the layer's attention".into()))?;
        let cell_b = 4 * kv_elems;
        if layer.kv_ram.is_none() {
            glue::kv_pack_f16(&layer.kv.range(pos0 * cell_b, rows * cell_b), &kk, &vv,
            k::N_HEAD_KV, k::HEAD_DIM, rows, kv_elems, kv_elems, ctx.ring, ctx.compute)?;
        }
        let idx_q = ctx.scratch.all("idx_q");
        let qn = need(&l.idx_q_norm, "idx_q_norm")?;
        let kn = need(&l.idx_k_norm, "idx_k_norm")?;
        let carry = layer.acc_n;
        let end = layer.cells + rows;
        let pool_bytes = (carry + rows) / 4 * super::state::QSA_ROW;
        if !layer.acc_on_device && carry != 0 {
            let bytes: Vec<_> = layer.acc.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut block = ctx.ring.alloc(bytes.len())?;
            block.as_mut_slice()[..bytes.len()].copy_from_slice(&bytes);
            sys::memcpy_async(layer.acc_dev.as_ptr().cast(), block.ptr().cast(), bytes.len(),
                sys::MEMCPY_H2D, ctx.compute.raw())?;
        }
        k::qsa_indexer_prep(
            &idx, &qn.w, &kn.w, &idx_q, &layer.acc_dev,
            &layer.qsa.range(layer.pools * super::state::QSA_ROW, pool_bytes),
            rows, carry, ctx.compute,
        )?;
        let dense = super::state::QSA_DENSE_CELLS.saturating_sub(layer.cells).min(rows);
        let max_pools = end / 4;
        let batch = (ctx.scratch.all("attn_batch").len()
            / (4 * (max_pools + super::state::QSA_TOP_POOLS + 2))).clamp(1, 32);
        for first in (dense..rows).step_by(batch) {
            let n = (rows - first).min(batch);
            let stride = k::IDX_N_HEAD * k::IDX_DIM * 4;
            select_batch(ctx, layer, first, layer.cells + first + 1, n,
                &idx_q.range(first * stride, n * stride))?;
        }
        layer.cells = end;
        layer.pools = end / 4;
        layer.acc_n = end % 4;
        layer.acc_on_device = true;
        let counts_dev = ctx.scratch.all("attn_counts");
        let ids = ctx.scratch.all("sel_ids");
        if let (Some(work), Some(ram)) = (&plan.kv_ram_work, &mut layer.kv_ram) {
            let counts = d2h_i32(&counts_dev, rows, ctx.ring, ctx.compute)?;
            let selected = if dense == rows { Vec::new() } else {
                d2h_i32(&ids, rows * super::kv_ram::STRIDE, ctx.ring, ctx.compute)?
            };
            let cells = counts.iter().enumerate().map(|(r, &count)| {
                if r < dense {
                    let end = i32::try_from(pos0 + r + 1).map_err(|_| Error::Invalid("attention position exceeds i32".into()))?;
                    return Ok((0..end).collect());
                }
                let n = usize::try_from(count).ok().filter(|&n| n <= super::kv_ram::STRIDE)
                    .ok_or_else(|| Error::Invalid("invalid NVFP4 QSA count".into()))?;
                let at = r * super::kv_ram::STRIDE;
                Ok(selected[at..at + n].to_vec())
            }).collect::<Result<Vec<_>>>()?;
            return work.attend(ram, &layer.kv, pos0, &kk, &vv, &q, &gsig, &attn_out,
                &ctx.scratch.all("attn_batch"), &cells, if rows > super::MAX_ROWS { super::kv_ram::Attention::Online } else { super::kv_ram::Attention::Split }, ctx.ring, ctx.compute);
        }
        if rows >= 16 && *ATTN_ONLINE.get_or_init(|| {
            inkwell_core::runtime_config::startup_var("INKWELL_Q4_ATTN_ONLINE_PF").as_deref() == Ok("1")
        }) {
            return k::attn_online_fp16_rows(
                &layer.kv, &ids, &counts_dev, &q, &gsig, &attn_out, pos0, rows, ctx.compute,
            );
        }
        let scratch = ctx.scratch.all("attn_batch");
        let q_bytes = q_elems * 4;
        let split_cap = if rows >= 16 {
            static SPLITS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *SPLITS.get_or_init(|| match inkwell_core::runtime_config::startup_var("INKWELL_Q4_ATTN_PF_SPLITS").as_deref() {
                Ok("4") => 4,
                Ok("8") => 8,
                _ => 32,
            })
        } else {
            32
        };
        for r in (0..rows).step_by(8) {
            let n = (rows - r).min(8);
            k::attn_fp16_rows(&layer.kv, &ids.range(r * 2056 * 4, n * 2056 * 4),
                &counts_dev.range(r * 4, n * 4), &q.range(r * q_bytes, n * q_bytes),
                &gsig.range(r * q_bytes, n * q_bytes), &attn_out.range(r * q_bytes, n * q_bytes),
                &scratch, pos0 + r, n, split_cap, ctx.compute)?;
        }
        return Ok(());
    }

    let idx_h = d2h_f32(&idx, rows * 640, ctx.ring, ctx.compute)?;
    let layer = plan.attn[il as usize].as_mut()
        .ok_or_else(|| Error::Invalid("plan missing the layer's attention".into()))?;
    if layer.acc_on_device {
        if layer.acc_n == 0 {
            layer.acc.fill(0.0);
        } else {
            layer.acc = d2h_f32(&layer.acc_dev, k::IDX_DIM, ctx.ring, ctx.compute)?;
        }
        layer.acc_on_device = false;
    }

    let mut ram_cells = Vec::new();
    for r in 0..rows {
        let pos = pos0 + r;
        let layer = plan.attn[il as usize]
            .as_mut()
            .ok_or_else(|| Error::Invalid("plan missing the layer's attention".to_owned()))?;
        let qfull_r = qfull.range(r * 8192 * 4, 8192 * 4);
        let kkv = k::N_HEAD_KV * k::HEAD_DIM * 4;
        let kk_r = kk.range(r * kkv, kkv);
        let vv_r = vv.range(r * kkv, kkv);
        let attn_w = k::N_HEAD * k::HEAD_DIM * 4;
        let q_r = q.range(r * attn_w, attn_w);
        let gsig_r = gsig.range(r * attn_w, attn_w);
        let attn_r = attn_out.range(r * attn_w, attn_w);
        // sparse if this token's append takes the layer past the dense boundary
        let sparse = layer.cells + 1 > super::state::QSA_DENSE_CELLS;
        {
            k::attn_qk_prep(
                &qfull_r,
                &q_norm.w,
                &kk_r,
                &k_norm.w,
                &q_r,
                &kk_r,
                &gsig_r,
                &freq,
                pos,
                k::N_HEAD,
                k::N_HEAD_KV,
                k::HEAD_DIM,
                k::N_ROT,
                ctx.w.config.rms_eps,
                ctx.compute,
            )?;
            // append the KV cell (flat fp16: one cell per position)
            let cell_b = 2 * k::N_HEAD_KV * k::HEAD_DIM * 2;
            if layer.kv_ram.is_none() {
                glue::kv_pack_f16(
                &layer.kv.range(pos * cell_b, cell_b),
                &kk_r,
                &vv_r,
                k::N_HEAD_KV,
                k::HEAD_DIM,
                1,
                k::N_HEAD_KV * k::HEAD_DIM,
                k::N_HEAD_KV * k::HEAD_DIM,
                ctx.ring,
                ctx.compute,
                )?;
            }
        }
        // indexer: norm the key on the host, accumulate, flush every 4th cell
        let row_at = r * 640;
        let key = idx_rmsnorm(&idx_h[row_at + 512..row_at + 640], idx_kn)?;
        if sparse {
            let mut qn = [0.0f32; k::IDX_N_HEAD * k::IDX_DIM];
            for h in 0..k::IDX_N_HEAD {
                idx_rmsnorm_into(
                    &idx_h[row_at + h * k::IDX_DIM..row_at + (h + 1) * k::IDX_DIM],
                    idx_qn,
                    &mut qn[h * k::IDX_DIM..(h + 1) * k::IDX_DIM],
                );
            }
            let iq_w = k::IDX_N_HEAD * k::IDX_DIM * 4;
            h2d_f32(
                &ctx.scratch.all("idx_q").range(r * iq_w, iq_w),
                &qn,
                ctx.ring,
                ctx.compute,
            )?;
        }
        for (a, v) in layer.acc.iter_mut().zip(&key) {
            *a += *v;
        }
        layer.acc_n += 1;
        layer.cells += 1;
        if layer.acc_n == super::state::QSA_POOL {
            flush_pool(ctx, layer)?;
        }
        if let Some(marks) = marks.as_deref_mut() {
            marks.rows[r].push(layer.mark());
        }
        // attend: dense over every cell below the boundary, the top-k
        // selection above it
        let select = layer.pools > super::state::QSA_TOP_POOLS;
        if layer.kv_ram.is_some() {
            let cells = if select {
                select_cells(ctx, layer, r, &qsa_scores, &qsa_top)?
            } else {
                let end = i32::try_from(layer.cells).map_err(|_| Error::Invalid("attention cell count exceeds i32".into()))?;
                (0..end).collect()
            };
            ram_cells.push(cells);
            continue;
        }
        let (ids, n_ids) = if select {
            let iq_w = k::IDX_N_HEAD * k::IDX_DIM * 4;
            let query = ctx.scratch.all("idx_q").range(r * iq_w, iq_w);
            select_batch(ctx, layer, r, layer.cells, 1, &query)?;
            (
                ctx.scratch.all("sel_ids").range(r * 2056 * 4, 2056 * 4),
                super::state::QSA_TOP_POOLS * super::state::QSA_POOL + layer.acc_n,
            )
        } else {
            (ids_identity, layer.cells)
        };
        k::attn_fp16(
            &layer.kv,
            &bt,
            1,
            &ids,
            n_ids,
            layer.cells,
            &q_r,
            &gsig_r,
            &attn_r,
            k::N_HEAD,
            k::N_HEAD_KV,
            k::HEAD_DIM,
            k::ATTN_SCALE,
            &attn_scr,
            ctx.compute,
        )?;
    }
    let layer = plan.attn[il as usize].as_mut().expect("validated attention layer");
    if let (Some(work), Some(ram)) = (&plan.kv_ram_work, &mut layer.kv_ram) {
        let scratch = if rows == 1 { attn_scr } else { ctx.scratch.all("attn_batch") };
        work.attend(ram, &layer.kv, pos0, &kk, &vv, &q, &gsig, &attn_out,
            &scratch, &ram_cells, super::kv_ram::Attention::Split, ctx.ring, ctx.compute)?;
    }
    Ok(())
}

// The split-attention scratch is idle until selection for the whole chunk completes.
fn select_batch(
    ctx: &mut Ctx<'_>, layer: &super::state::AttnState,
    first: usize, end0: usize, rows: usize, queries: &DeviceSlice,
) -> Result<()> {
    const TOP: usize = super::state::QSA_TOP_POOLS;
    const STRIDE: usize = 2056;
    let max_pools = (end0 + rows - 1) / 4;
    let scratch = ctx.scratch.all("attn_batch");
    let score_bytes = rows * max_pools * 4;
    let top_bytes = rows * TOP * 4;
    let data_bytes = rows * 8;
    if score_bytes + top_bytes + data_bytes > scratch.len() {
        return Err(Error::Invalid("batched QSA scratch exhausted".into()));
    }
    let data = scratch.range(0, data_bytes);
    let scores = scratch.range(data_bytes, score_bytes);
    let ranked = scratch.range(data_bytes + score_bytes, top_bytes);
    let pools = data.range(0, rows * 4);
    let limits_dev = data.range(rows * 4, rows * 4);
    k::qsa_rows_metadata(&pools, &limits_dev, end0, rows, ctx.compute)?;
    let ids = ctx.scratch.all("sel_ids").range(first * STRIDE * 4, rows * STRIDE * 4);
    let counts = ctx.scratch.all("attn_counts").range(first * 4, rows * 4);
    // SAFETY: sparse rows have at least 512 completed pools; the captured
    // prefixes and limits_dev are generated on this stream. Top-k emits unique pool
    // IDs, and traversal flushes every four cells before recording the end.
    unsafe {
        k::qsa_rows(&layer.qsa, queries, &pools,
            &scores, &ranked, rows, max_pools, ctx.compute)?;
        k::qsa_expand_rows(&ranked, &pools, &limits_dev, &ids, &counts, rows, ctx.compute)
    }
}

/// Flush the pool being filled: quantize the mean of the accumulator into
/// the next 136-byte store row and upload it.
fn flush_pool(ctx: &mut Ctx<'_>, layer: &mut super::state::AttnState) -> Result<()> {
    let mut mean = [0.0f32; k::IDX_DIM];
    #[expect(
        clippy::cast_precision_loss,
        reason = "the accumulator holds at most QSA_POOL (4) cells"
    )]
    let inv = 1.0 / layer.acc_n as f32;
    for (m, a) in mean.iter_mut().zip(&layer.acc) {
        *m = a * inv;
    }
    let mut row = [0u8; super::state::QSA_ROW];
    q8_quantize(&mean, &mut row);
    let at = layer.pools * super::state::QSA_ROW;
    let dst = layer.qsa.range(at, super::state::QSA_ROW);
    let mut block = ctx.ring.alloc(row.len())?;
    block.as_mut_slice()[..row.len()].copy_from_slice(&row);
    // The scorer runs on compute too. Keep the block in the pinned ring
    // until the next synchronized readback instead of draining per pool.
    sys::memcpy_async(
        dst.as_ptr().cast(),
        block.ptr().cast(),
        row.len(),
        sys::MEMCPY_H2D,
        ctx.compute.raw(),
    )?;
    layer.pools += 1;
    layer.acc.iter_mut().for_each(|v| *v = 0.0);
    layer.acc_n = 0;
    Ok(())
}

/// Score every pool with the indexer query, take the top pools, and expand
/// them to the attended cell list (ascending, tail cells included).
fn select_cells(
    ctx: &mut Ctx<'_>,
    layer: &mut super::state::AttnState,
    r: usize,
    scores: &DeviceSlice,
    top_ids: &DeviceSlice,
) -> Result<Vec<i32>> {
    let n_top = super::state::QSA_TOP_POOLS.min(layer.pools);
    let iq_w = k::IDX_N_HEAD * k::IDX_DIM * 4;
    k::qsa_score_q8(
        &layer.qsa,
        &ctx.scratch.all("idx_q").range(r * iq_w, iq_w),
        scores,
        layer.pools,
        k::IDX_SCORE_SCALE,
        ctx.compute,
    )?;
    k::qsa_topk(scores, layer.pools, n_top, top_ids, ctx.compute)?;
    let top = d2h_i32(top_ids, n_top, ctx.ring, ctx.compute)?;
    expand_cells(top, layer.pools, layer.cells)
}

fn expand_cells(top: impl IntoIterator<Item = i32>, pools: usize, end: usize) -> Result<Vec<i32>> {
    // expand: each selected pool's four cells, then the incomplete tail
    let mut cells: Vec<i32> = Vec::with_capacity(super::state::QSA_TOP_POOLS * 4 + 4);
    for p in top {
        let p = usize::try_from(p).map_err(|_| Error::Invalid("pool id < 0".to_owned()))?;
        for c in 0..super::state::QSA_POOL {
            let cell = p * super::state::QSA_POOL + c;
            if cell < end {
                cells.push(i32::try_from(cell).unwrap_or(0));
            }
        }
    }
    for c in pools * super::state::QSA_POOL..end {
        cells.push(i32::try_from(c).unwrap_or(0));
    }
    Ok(cells)
}

/// The FFN half's router (static segment tail): the router GEMV and the
/// top-k route into `moe_ids`/`moe_w`.
///
/// # Errors
/// Any kernel failure surfaces as [`Error`].
fn ffn_route(ctx: &mut Ctx<'_>, l: &super::weights::LayerW, rows: usize) -> Result<()> {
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
fn ffn_shared(ctx: &mut Ctx<'_>, l: &super::weights::LayerW, rows: usize) -> Result<()> {
    let mixed = ctx.scratch.all("mixed");
    let sh_gu = ctx.scratch.all("sh_gu");
    let sh_act = ctx.scratch.all("sh_act");
    let sh_y = ctx.scratch.all("sh_y");
    let xh = ctx.scratch.all("xh");
    let t1 = ctx.scratch.all("t1");
    let t2 = ctx.scratch.all("t2");
    let half = 512 * rows;
    let (gate, up, down) = (&l.sh_g, &l.sh_u, &l.sh_d);
    if rows > super::MAX_ROWS && gate.n == 512 && up.n == 512 && down.k == 512
        && [gate.k, up.k, down.n].iter().all(|v| v.is_multiple_of(128))
    {
        let gt = sh_gu.range(0, half * 4);
        let ut = sh_gu.range(half * 4, half * 4);
        let w_q8 = ctx.scratch.w_q8();
        let s = ctx.compute;
        exl3_proj_pf_raw(gate, &mixed, &xh, &gt, rows, w_q8, s)?;
        exl3_proj_pf_raw(up, &mixed, &xh, &ut, rows, w_q8, s)?;
        let scales = [&gate.svh, &up.svh, &down.suh];
        if !exl3::try_pf_fused(exl3::PfInput::SwiGlu(&gt, &ut, scales), &down.trel,
            &xh, &t2, w_q8, rows, down.k, down.n, down.rate, s)? {
            exl3::pf_swiglu(&gt, &ut, scales, &xh, rows, s)?;
            exl3::gemm_pf(&down.trel, &xh, &t2, rows, down.k, down.n, down.rate, s)?;
        }
        exl3::had_out_pf(&t2, &down.svh, &sh_y, rows, down.n, s)?;
    } else {
        exl3_proj(&l.sh_g, &mixed, &xh, &t1, &sh_gu.range(0, half * 4), rows, ctx.scratch.w_q8(), ctx.compute)?;
        exl3_proj(
            &l.sh_u,
            &mixed,
            &xh,
            &t1,
            &sh_gu.range(half * 4, half * 4),
            rows, ctx.scratch.w_q8(),
            ctx.compute,
        )?;
        exl3::swiglu_split(&sh_act, &sh_gu, half, rows, 512, ctx.compute)?;
        exl3_proj(&l.sh_d, &sh_act, &xh, &t2, &sh_y, rows, ctx.scratch.w_q8(), ctx.compute)?;
    }
    // the shared gate: sigmoid(dot(shexp_gate, mixed)) per row
    let sg = ctx.scratch.all("gate").range(0, rows * k::HC_MULT * 4);
    glue::gemv_f16(
        &ctx.w.dir,
        &l.shexp_gate,
        &mixed,
        &sg,
        rows,
        1,
        k::N_EMBD,
        ctx.ring,
        ctx.compute,
    )?;
    super::glue::gate_mul_f32(&sg, &sh_y, &sh_y, rows, k::N_EMBD, ctx.ring, ctx.compute)
}

/// The head: mixer, `lm_head` chain, argmax per row.
///
/// # Errors
/// Any kernel failure surfaces as [`Error`].
pub fn head(ctx: &mut Ctx<'_>, rows: usize) -> Result<()> {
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
        k::NormReduce::Parallel,
        ctx.compute,
    )?;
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
    exl3_proj(&g.lm_head, &hidden, &xh, &t_head, &logits, rows, ctx.scratch.w_q8(), ctx.compute)?;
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

/// Option helper naming the missing tensor.
#[expect(
    clippy::ref_option,
    reason = "call sites all hold `&Option<T>` from a weight struct and pass it straight through"
)]
fn need<'a, T>(v: &'a Option<T>, what: &str) -> Result<&'a T> {
    v.as_ref()
        .ok_or_else(|| Error::Invalid(format!("layer missing {what}")))
}

/// Host-exact `Q8_0` quantization (the pooled indexer keys' block format):
/// per 32-value block, the signed max achieving the block's amax (earliest
/// win) over 127, the scale stored as `f16`, and round-to-nearest-ties-away
/// quants clamped to ±127.
pub fn q8_quantize(x: &[f32], out: &mut [u8]) {
    let nb = x.len().div_ceil(32);
    for b in 0..nb {
        let src = &x[b * 32..(b * 32 + 32).min(x.len())];
        let (max, amax) = amax_block(src);
        let d = if amax == 0.0 { 0.0 } else { max / 127.0 };
        let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
        let base = b * 34;
        out[base..base + 2].copy_from_slice(&f16_bits(d).to_le_bytes());
        for i in 0..32 {
            let q = if i < src.len() {
                let v = src[i] * inv;
                let r = v.round();
                #[expect(clippy::cast_possible_truncation, reason = "the clamp bounds it")]
                let r = r as i32;
                r.clamp(-127, 127)
            } else {
                0
            };
            #[expect(
                clippy::cast_sign_loss,
                clippy::cast_possible_truncation,
                reason = "stored as the i8's two's complement, clamped to ±127"
            )]
            {
                out[base + 2 + i] = q as u8;
            }
        }
    }
}

/// `(signed max achieving amax, amax)` over one 32-value block, earliest win.
fn amax_block(src: &[f32]) -> (f32, f32) {
    let mut m = 0.0f32;
    let mut a = 0.0f32;
    for &v in src {
        let av = v.abs();
        if av > a {
            a = av;
            m = v;
        }
    }
    (m, a)
}

/// `f32` -> `f16` bits, round-to-nearest-even: the glue converter.
#[must_use]
pub fn f16_bits(v: f32) -> u16 {
    super::glue::pack_f16_one(v)
}

/// Indexer norm on the host, the reference's f64 chain.
///
/// # Errors
/// Never in practice: the `Result` lets call sites `?` it between the
/// device calls that do fail.
pub fn idx_rmsnorm(x: &[f32], gamma: &[f32]) -> Result<Vec<f32>> {
    let mut out = vec![0.0; x.len()];
    idx_rmsnorm_into(x, gamma, &mut out);
    Ok(out)
}

/// [`idx_rmsnorm`] into a caller's buffer.
pub fn idx_rmsnorm_into(x: &[f32], gamma: &[f32], out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f64;
    for &v in x {
        ss += f64::from(v) * f64::from(v);
    }
    let inv = 1.0 / (ss / f64::from(u32::try_from(n).unwrap_or(1)) + 1e-6);
    for i in 0..n {
        let normed = f64::from(x[i]) * inv;
        #[expect(clippy::cast_possible_truncation, reason = "the reference narrows here too")]
        let narrowed = normed as f32;
        out[i] = narrowed * gamma[i];
    }
}

/// D2H a device f32 plane through the pinned ring (one sync).
fn d2h_f32(
    src: &DeviceSlice,
    n: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<Vec<f32>> {
    let block = read_to_host(src, n * 4, ring, stream)?;
    let v = block.as_slice()[..n * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    ring.reset();
    Ok(v)
}

/// D2H a device i32 plane through the pinned ring (one sync).
fn d2h_i32(
    src: &DeviceSlice,
    n: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<Vec<i32>> {
    let block = read_to_host(src, n * 4, ring, stream)?;
    let v = block.as_slice()[..n * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect();
    ring.reset();
    Ok(v)
}

/// Queue the D2H, sync, and hand back the host bytes (valid until the next
/// ring recycle; the block keeps its chunk alive either way).
fn read_to_host(
    src: &DeviceSlice,
    bytes: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<inkwell_cuda::arena::PinnedBlock> {
    let block = ring.alloc(bytes)?;
    // `src` is a live device buffer of at least `bytes`; the sync below
    // bounds the copy before the block's bytes are read.
    sys::memcpy_async(
        block.ptr().cast(),
        src.as_const_ptr().cast(),
        bytes,
        sys::MEMCPY_D2H,
        stream.raw(),
    )?;
    stream.synchronize()?;
    Ok(block)
}

/// H2D f32 values through the pinned ring onto the compute stream.
fn h2d_f32(
    dst: &DeviceSlice,
    vals: &[f32],
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    h2d_bytes(dst, &bytes, ring, stream)
}

/// H2D i32 values through the pinned ring onto the compute stream.
/// H2D raw bytes through the pinned ring onto the compute stream.
fn h2d_bytes(
    dst: &DeviceSlice,
    bytes: &[u8],
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    let mut block = ring.alloc(bytes.len())?;
    block.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
    // `dst` is a live device allocation of at least bytes.len(). The sync
    // bounds the transfer before the ring rewinds: a later refill of the
    // same pinned bytes must not race the copy still in flight.
    sys::memcpy_async(
        dst.as_ptr().cast(),
        block.ptr().cast(),
        bytes.len(),
        sys::MEMCPY_H2D,
        stream.raw(),
    )?;
    stream.synchronize()?;
    ring.reset();
    Ok(())
}

static ATTN_ONLINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn graph_eligible(rows: Option<usize>) -> bool {
    rows == Some(1)
}

#[test]
fn transient_scratch_cannot_capture_single_row_tail() {
    assert!(!graph_eligible(None));
    assert!(graph_eligible(Some(1)));
}
