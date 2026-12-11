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
use inkwell_cuda::qwen4 as k;
use inkwell_cuda::stream::CudaStream;
use inkwell_cuda::sys;
use inkwell_pager::Pager;

use super::glue;
use super::moe::{self, ExpertSources};
use super::ple;
use super::state::{nky_of, SSM_D_INNER as SDI, Scratch};
use super::weights::{u32n, Exl3W, F16W, F32W, Weights};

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
    reason = "the engine pass's full context; `with_head` selects the final head"
)]
pub fn run_layers(
    ctx: &mut Ctx<'_>,
    plan: &mut super::Plan,
    pager: &mut Pager,
    sources: &ExpertSources,
    rows: usize,
    pos0: usize,
    committed: &[u32],
    rows_tokens: &[u32],
    ple_snaps: Option<&[DeviceSlice]>,
    mut marks: Option<&mut super::state::RowMarks>,
    with_head: bool,
) -> Result<()> {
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
        // ---- attention half: one mixer for every row ----
        hc_mix(ctx, &l.hc_norm[0], &l.hc_down[0], &l.hc_up[0], &l.inject[0], rows)?;
        probe_mid(ctx, il, "attn", "mixed");
        probe_mid(ctx, il, "attn", "xn");
        probe_mid(ctx, il, "attn", "li_rank");
        probe_mid(ctx, il, "attn", "li_inj");
        probe_mid(ctx, il, "attn", "gate");
        if ctx.w.config.is_recurrent(il) {
            deltanet_half(ctx, plan, l, il, rows, pos0)?;
        } else {
            full_attn_half(ctx, plan, l, il, rows, pos0, marks.as_deref_mut())?;
        }
        probe_mid(ctx, il, "attn", "qkv");
        probe_mid(ctx, il, "attn", "conv_out");
        probe_mid(ctx, il, "attn", "dn_out");
        probe_mid(ctx, il, "attn", "dn_norm");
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
        probe_half(ctx, il, "attn");
        // ---- FFN half ----
        hc_mix(ctx, &l.hc_norm[1], &l.hc_down[1], &l.hc_up[1], &l.inject[1], rows)?;
        probe_mid(ctx, il, "ffn", "mixed");
        probe_mid(ctx, il, "ffn", "xn");
        probe_mid(ctx, il, "ffn", "li_rank");
        probe_mid(ctx, il, "ffn", "li_inj");
        probe_mid(ctx, il, "ffn", "gate");
        ffn_half(ctx, plan, pager, sources, l, il, rows)?;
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
        probe_half(ctx, il, "ffn");
    }
    if with_head {
        head(ctx, rows)?;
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
        k::NormReduce::Serial,
        ctx.compute,
    )?;
    glue::gemv_f16(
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
    glue::gemv_f16(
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
/// `nky(w.k) * rows * w.n` f32 and `xh` `rows * w.k`.
///
/// # Errors
/// Any kernel failure surfaces as [`Error`].
pub fn exl3_proj(
    w: &Exl3W,
    x: &DeviceSlice,
    xh: &DeviceSlice,
    t: &DeviceSlice,
    y: &DeviceSlice,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    let nky = nky_of(w.k);
    if rows == 1 {
        exl3::had_in(x, &w.suh, xh, w.k, stream)?;
        exl3::gemv_m1(&w.trel, xh, t, w.k, w.n, w.rate, nky, stream)?;
        exl3::had_out(t, &w.svh, y, w.n, nky, w.n, stream)?;
    } else {
        exl3::had_in_b(x, &w.suh, xh, w.k, rows, stream)?;
        exl3::gemv_batched(&w.trel, xh, t, rows, w.k, w.n, w.rate, nky, stream)?;
        exl3::had_out_b(t, &w.svh, y, w.n, nky, rows * w.n, rows, stream)?;
    }
    Ok(())
}

/// The recurrent half for all rows: projections, conv, gate, the chained
/// multi-row delta step, the gated norm and the output projection.
#[expect(
    clippy::too_many_lines,
    reason = "one recurrent half in the order the kernels must launch"
)]
fn deltanet_half(
    ctx: &mut Ctx<'_>,
    plan: &mut super::Plan,
    l: &super::weights::LayerW,
    il: u32,
    rows: usize,
    pos0: usize,
) -> Result<()> {
    let in_qkv = need(&l.in_qkv, "in_proj_qkv")?;
    let in_z = need(&l.in_z, "in_proj_z")?;
    let in_ab = need(&l.in_ab, "in_proj_a/b")?;
    let dt = need(&l.dt_bias, "dt_bias")?;
    let av = need(&l.a_vec, "A_log")?;
    let conv_w = need(&l.conv_w, "conv1d")?;
    let ssm_norm = need(&l.ssm_norm, "norm")?;
    let out_proj = need(&l.out_proj, "out_proj")?;
    let Some(st) = plan.rec[il as usize].as_ref() else {
        return Err(Error::Invalid("plan missing the layer's state".to_owned()));
    };

    let mixed = ctx.scratch.all("mixed");
    let qkv = ctx.scratch.all("qkv");
    let z = ctx.scratch.all("z");
    let xh = ctx.scratch.all("xh");
    let t_wide = ctx.scratch.all("t_wide");
    let t_z = ctx.scratch.all("t_z");
    let t2 = ctx.scratch.all("t2");
    let ba = ctx.scratch.all("ba");
    let bg = ctx.scratch.all("bg");
    let conv_out = ctx.scratch.all("conv_out");
    let dn_norm = ctx.scratch.all("dn_norm");
    let y = ctx.scratch.all("y");

    exl3_proj(in_qkv, &mixed, &xh, &t_wide, &qkv, rows, ctx.compute)?;
    exl3_proj(in_z, &mixed, &xh, &t_z, &z, rows, ctx.compute)?;
    glue::gemv_f16(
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
    )?;
    // conv over q|k|v, one launch per row: row `r >= 1` snapshots the ring
    // first (the rollback target after `a` accepted rows is the ring before
    // row `a + 1`), and the single-row launches advance the ring in row
    // order exactly as the batched kernel would.
    let conv_f = (k::SSM_CONV_K - 1) * k::SSM_CONV_CHANNELS;
    for r in 0..rows {
        if r > 0 {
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
    let dn_out = ctx.scratch.all("dn_out");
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
    // the chained delta step: row 0 commits, rows 1.. withhold per slot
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
    // gated norm of the value stream against the z gate, then out_proj
    k::gated_rmsnorm(
        &conv_out.range(2 * qk * 4, rows * k::SSM_CONV_CHANNELS * 4 - 2 * qk * 4),
        &z,
        &ssm_norm.w,
        &dn_norm,
        k::SSM_N_V_HEAD,
        k::SSM_D_STATE,
        rows,
        ctx.w.config.rms_eps,
        0,
        k::NormGate::Sigmoid,
        [k::SSM_CONV_CHANNELS, SDI, SDI],
        ctx.compute,
    )?;
    exl3_proj(out_proj, &dn_norm, &xh, &t2, &y, rows, ctx.compute)?;
    Ok(())
}

/// The full-attention half for all rows: batched projections, then per-row
/// prep, KV append, indexer bookkeeping, selection and attend; one batched
/// output projection.
///
/// The indexer's pooled keys are quantized on the host (the `Q8_0` block math
/// is host-exact by construction, and the device scores read that store), so
/// this half is the one place a pass stops for the compute stream.
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "one per-row attention pipeline; `idx_qn`/`idx_kn` are the checkpoint's norm names"
)]
fn full_attn_half(
    ctx: &mut Ctx<'_>,
    plan: &mut super::Plan,
    l: &super::weights::LayerW,
    il: u32,
    rows: usize,
    pos0: usize,
    mut marks: Option<&mut super::state::RowMarks>,
) -> Result<()> {
    let q_proj = need(&l.q_proj, "q_proj")?;
    let k_proj = need(&l.k_proj, "k_proj")?;
    let v_proj = need(&l.v_proj, "v_proj")?;
    let o_proj = need(&l.o_proj, "o_proj")?;
    let idx_qk = need(&l.idx_qk, "index_qk_proj")?;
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
    let Some(_st) = plan.attn[il as usize].as_ref() else {
        return Err(Error::Invalid("plan missing the layer's attention".to_owned()));
    };

    let mixed = ctx.scratch.all("mixed");
    let qfull = ctx.scratch.all("qfull");
    let kk = ctx.scratch.all("kk");
    let vv = ctx.scratch.all("vv");
    let idx = ctx.scratch.all("idx");
    let xh = ctx.scratch.all("xh");
    let t_wide = ctx.scratch.all("t_wide");
    let t1 = ctx.scratch.all("t1");
    let t_idx = ctx.scratch.all("t_idx");
    let q = ctx.scratch.all("q");
    let gsig = ctx.scratch.all("gsig");
    let attn_out = ctx.scratch.all("attn_out");
    let t2 = ctx.scratch.all("t2");
    let y = ctx.scratch.all("y");

    exl3_proj(q_proj, &mixed, &xh, &t_wide, &qfull, rows, ctx.compute)?;
    exl3_proj(k_proj, &mixed, &xh, &t1, &kk, rows, ctx.compute)?;
    exl3_proj(v_proj, &mixed, &xh, &t1, &vv, rows, ctx.compute)?;
    exl3_proj(idx_qk, &mixed, &xh, &t_idx, &idx, rows, ctx.compute)?;

    // The indexer outputs come back to the host once per pass: the pooled
    // keys and their Q8_0 quantization are host-exact by construction.
    let idx_h = d2h_f32(&idx, rows * 640, ctx.ring, ctx.compute)?;
    let freq = plan.freq;
    let bt = plan.bt;
    let attn_scr = plan.attn_scr;
    let ids_identity = plan.ids_identity;
    let qsa_scores = plan.qsa_scores;
    let qsa_top = plan.qsa_top;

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
        let (ids, n_ids) = if sparse {
            select_cells(ctx, layer, r, &qsa_scores, &qsa_top)?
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
    exl3_proj(o_proj, &attn_out, &xh, &t2, &y, rows, ctx.compute)?;
    Ok(())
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
    h2d_bytes(&layer.qsa.range(at, super::state::QSA_ROW), &row, ctx.ring, ctx.compute)?;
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
) -> Result<(DeviceSlice, usize)> {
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
    // expand: each selected pool's four cells, then the incomplete tail
    let mut cells: Vec<i32> = Vec::with_capacity(n_top * 4 + 4);
    for p in top {
        let p = usize::try_from(p).map_err(|_| Error::Invalid("pool id < 0".to_owned()))?;
        for c in 0..super::state::QSA_POOL {
            let cell = p * super::state::QSA_POOL + c;
            if cell < layer.cells {
                cells.push(i32::try_from(cell).unwrap_or(0));
            }
        }
    }
    for c in layer.pools * super::state::QSA_POOL..layer.cells {
        cells.push(i32::try_from(c).unwrap_or(0));
    }
    cells.sort_unstable();
    cells.dedup();
    let n_ids = cells.len();
    let sel = ctx
        .scratch
        .all("sel_ids")
        .range(r * 2056 * 4, n_ids * 4);
    h2d_i32(&sel, &cells, ctx.ring, ctx.compute)?;
    Ok((sel, n_ids))
}

/// The FFN half for all rows: router, routed experts through the pager
/// banks, shared expert, one combine per row.
fn ffn_half(
    ctx: &mut Ctx<'_>,
    plan: &mut super::Plan,
    pager: &mut Pager,
    sources: &ExpertSources,
    l: &super::weights::LayerW,
    il: u32,
    rows: usize,
) -> Result<()> {
    let mixed = ctx.scratch.all("mixed");
    let router = ctx.scratch.all("router");
    let ids = ctx.scratch.all("moe_ids");
    let wts = ctx.scratch.all("moe_w");
    glue::gemv_f16(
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
    )?;
    // shared expert: gate/up chains into adjacent halves per row, one
    // batched swiglu, one batched down chain
    let sh_gu = ctx.scratch.all("sh_gu");
    let sh_act = ctx.scratch.all("sh_act");
    let sh_y = ctx.scratch.all("sh_y");
    let xh = ctx.scratch.all("xh");
    let t1 = ctx.scratch.all("t1");
    let t2 = ctx.scratch.all("t2");
    for r in 0..rows {
        let xr = mixed.range(r * k::N_EMBD * 4, k::N_EMBD * 4);
        let xh_r = xh.range(r * 4096 * 4, 4096 * 4);
        let gu_r = sh_gu.range(r * 1024 * 4, 1024 * 4);
        let t1_r = t1.range(r * 1024 * 4, 1024 * 4);
        chain_half(&l.sh_g, &xr, &xh_r, &t1_r, &gu_r.range(0, 512 * 4), ctx.compute)?;
        chain_half(
            &l.sh_u,
            &xr,
            &xh_r,
            &t1_r,
            &gu_r.range(512 * 4, 512 * 4),
            ctx.compute,
        )?;
    }
    exl3::swiglu_pair(&sh_act, &sh_gu, rows, 512, ctx.compute)?;
    exl3_proj(&l.sh_d, &sh_act, &xh, &t2, &sh_y, rows, ctx.compute)?;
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
    glue::gate_mul_f32(&sg, &sh_y, &sh_y, rows, k::N_EMBD, ctx.ring, ctx.compute)?;
    // routed experts through the bank
    let dn = ctx.scratch.all("moe_dn");
    let bank = plan.bank;
    moe::experts_forward(
        pager,
        sources,
        ctx.w,
        &bank,
        il,
        &ctx.w.expert_geom[il as usize],
        &ids,
        &wts,
        &mixed,
        &dn,
        rows,
        k::N_EXPERT_USE,
        ctx.ring,
        ctx.h2d,
        ctx.compute,
        ctx.scratch,
    )?;
    // combine: routed weighted sum + the gated shared expert, per row
    let y = ctx.scratch.all("y");
    for r in 0..rows {
        k::moe_combine(
            &dn.range(
                r * k::N_EXPERT_USE * k::N_EMBD * 4,
                k::N_EXPERT_USE * k::N_EMBD * 4,
            ),
            &wts.range(r * k::N_EXPERT_USE * 4, k::N_EXPERT_USE * 4),
            Some(&sh_y.range(r * k::N_EMBD * 4, k::N_EMBD * 4)),
            &y.range(r * k::N_EMBD * 4, k::N_EMBD * 4),
            k::N_EMBD,
            k::N_EXPERT_USE,
            ctx.compute,
        )?;
    }
    Ok(())
}

/// Env-gated per-half stats probe (`INKWELL_PROBE`): row 0's `res` and `y`
/// mean / absmax / rms after each layer half, to localize a numeric
/// divergence. Cheap only when the env var is set.
fn probe_half(ctx: &mut Ctx<'_>, il: u32, half: &str) {
    if std::env::var_os("INKWELL_PROBE").is_none() {
        return;
    }
    let res = ctx.scratch.row("res", 0);
    let y = ctx.scratch.all("y");
    for (name, plane, n) in [
        ("res", &res, k::HC_MULT * k::N_EMBD),
        ("y", &y, k::HC_MULT * k::N_EMBD),
    ] {
        let Ok(v) = d2h_f32(plane, n, ctx.ring, ctx.compute) else {
            eprintln!("probe {il}/{half} {name}: d2h failed");
            continue;
        };
        let n = v.len() as f64;
        let mean = v.iter().map(|x| *x as f64).sum::<f64>() / n;
        let absmax = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let rms = (v
            .iter()
            .map(|x| (*x as f64) * (*x as f64))
            .sum::<f64>()
            / n)
            .sqrt();
        eprintln!(
            "probe row0 layer {il} {half} {name}: mean {mean:+.6} absmax {absmax:.4} rms {rms:.4}"
        );
    }
}

/// Env-gated mid-flight plane probe (`INKWELL_PROBE_MID`): row 0 stats of one
/// named scratch plane after a pipeline step, layers 0..=1 only. Temporary
/// bisection aid.
fn probe_mid(ctx: &mut Ctx<'_>, il: u32, half: &str, name: &str) {
    if std::env::var_os("INKWELL_PROBE_MID").is_none() || il > 1 {
        return;
    }
    let n = match name {
        "mixed" => k::N_EMBD,
        "xn" | "gate" => k::HC_MULT * k::N_EMBD,
        "li_rank" => k::HC_RANK,
        "li_inj" => k::HC_MULT,
        "qkv" => k::SSM_CONV_CHANNELS,
        "conv_out" => k::SSM_CONV_CHANNELS,
        "dn_out" | "dn_norm" => SDI,
        _ => return,
    };
    let _ = half;
    let is_rec = ctx.w.config.is_recurrent(il);
    if !is_rec && matches!(name, "qkv" | "conv_out" | "dn_out" | "dn_norm") {
        return;
    }
    let plane = ctx.scratch.all(name);
    let Ok(v) = d2h_f32(&plane, n, ctx.ring, ctx.compute) else {
        eprintln!("probe {il}/{half} {name}: d2h failed");
        return;
    };
    let nv = v.len() as f64;
    let mean = v.iter().map(|x| *x as f64).sum::<f64>() / nv;
    let absmax = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let rms = (v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>() / nv).sqrt();
    eprintln!(
        "probe row0 layer {il} {half} {name}: mean {mean:+.6} absmax {absmax:.4} rms {rms:.4}"
    );
}

/// One EXL3 chain into a single output half (the shared expert's gate/up).
fn chain_half(
    w: &Exl3W,
    x: &DeviceSlice,
    xh: &DeviceSlice,
    t: &DeviceSlice,
    y: &DeviceSlice,
    stream: &CudaStream,
) -> Result<()> {
    let nky = nky_of(w.k);
    exl3::had_in(x, &w.suh, xh, w.k, stream)?;
    exl3::gemv_m1(&w.trel, xh, t, w.k, w.n, w.rate, nky, stream)?;
    exl3::had_out(t, &w.svh, y, w.n, nky, w.n, stream)?;
    Ok(())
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
        k::NormReduce::Serial,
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
    exl3_proj(&g.lm_head, &hidden, &xh, &t_head, &logits, rows, ctx.compute)?;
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
                let r = if v >= 0.0 { v + 0.5 } else { v - 0.5 };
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
fn h2d_i32(
    dst: &DeviceSlice,
    vals: &[i32],
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    h2d_bytes(dst, &bytes, ring, stream)
}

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
