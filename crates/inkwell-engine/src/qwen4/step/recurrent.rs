use super::{Ctx, Result, need, exl3_proj, glue, k, u32n, DeviceSlice, SDI};

/// The recurrent half's input projections and gate (static segment tail):
/// `qkv`/`z` EXL3 projections, the `beta`/`alpha` f16 GEMV, and the gate
/// kernel that folds `dt_bias` and `A_log` in.
///
/// Writes `qkv`, `z`, and `bg` (beta at `bg[r][0..32]`, gate at
/// `bg[r][32..64]`).
///
/// # Errors
/// Any kernel failure surfaces as [`Error`].
pub(super) fn deltanet_proj(
    ctx: &mut Ctx<'_>,
    l: &crate::qwen4::weights::LayerW,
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
pub(super) fn deltanet_conv(
    ctx: &mut Ctx<'_>,
    l: &crate::qwen4::weights::LayerW,
    st: &crate::qwen4::state::RecState,
    rows: usize,
    pos0: usize,
    commit_chunk: Option<()>,
    rollback: Option<()>,
) -> Result<()> {
    let conv_w = need(&l.conv_w, "conv1d")?;
    let qkv = ctx.scratch.all("qkv");
    let conv_out = ctx.scratch.all("conv_out");
    if commit_chunk.is_some() && rows > crate::qwen4::MAX_ROWS {
        return k::conv1d_rows(
            &st.conv, &qkv, &conv_w.w, &conv_out, k::SSM_CONV_CHANNELS,
            k::SSM_CONV_K, u32n(pos0), rows, k::SSM_CONV_CHANNELS,
            k::SSM_CONV_CHANNELS, ctx.compute,
        );
    }
    if let Some(snaps) = <&[inkwell_cuda::arena::DeviceSlice; 4]>::try_from(st.snaps.as_slice())
        .ok().filter(|_| rows == 5 && rollback.is_some())
    {
        return k::conv_verify(&st.conv, &qkv, &conv_w.w, &conv_out, snaps,
            k::SSM_CONV_CHANNELS, u32n(pos0), ctx.compute);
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
pub(super) fn deltanet_delta(
    ctx: &mut Ctx<'_>,
    st: &crate::qwen4::state::RecState,
    l: &crate::qwen4::weights::LayerW,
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
        if rows == crate::qwen4::MAX_ROWS {
            k::deltanet_step_multi5_folded(
                &st.state,
                &rows_abi,
                &st.pending_cur(),
                &st.pending_prev(),
                st.pending_slots,
                k::SSM_N_K_HEAD,
                k::SSM_N_V_HEAD,
                ctx.w.config.rms_eps,
                ctx.compute,
            )?;
        } else if rows <= crate::qwen4::MAX_ROWS {
            k::deltanet_step_multi(
                &st.state,
                &rows_abi,
                &st.pending_cur(),
                k::DELTANET_PENDING,
                k::SSM_N_K_HEAD,
                k::SSM_N_V_HEAD,
                ctx.w.config.rms_eps,
                ctx.compute,
            )?;
        } else {
            let pending = st.pending_cur();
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
                    &pending,
                    k::DELTANET_PENDING,
                    k::SSM_N_K_HEAD,
                    k::SSM_N_V_HEAD,
                    ctx.w.config.rms_eps,
                    ctx.compute,
                )?;
                for slot in 0..m - 1 {
                    k::deltanet_fold(
                        &st.state,
                        &pending.range(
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
