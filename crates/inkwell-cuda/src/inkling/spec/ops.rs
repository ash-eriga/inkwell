//! Batched conv, controller, router, RMSNorm, and `LoopCD` launchers (`B = 2..=4`).

use super::super::{check, dim, invalid, opt_f32, spec_ffi as ffi, CtrlTriadIo, CudaStream, DeviceSlice, Result};
use super::check_b;

/// Batched post-conv (`attn_post` / `ffn_post`) with per-step rollback snapshot.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn conv_post_b(
    x_in: &DeviceSlice,
    state: &DeviceSlice,
    snap: Option<&DeviceSlice>,
    w: &DeviceSlice,
    res: Option<&DeviceSlice>,
    scale: f32,
    out: &DeviceSlice,
    n: usize,
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_conv_post_b";
    let b_i = check_b(ctx, bsz)?;
    // SAFETY: caller sizes x_in, out, res for `bsz * n`, state for `3 * n`.
    unsafe {
        ffi::inkwell_spec_conv_post_b(
            x_in.as_f32(), state.as_f32(), snap.map_or(std::ptr::null_mut(), DeviceSlice::as_f32),
            w.as_f32(), opt_f32(res), scale, out.as_f32(), dim(ctx, "n", n)?, b_i, stream.raw(),
        );
    }
    check(ctx)
}

/// Batched short-conv K/V dynamic tap projection.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn kv_sconv_b(
    wk: &DeviceSlice,
    wv: &DeviceSlice,
    xk: &DeviceSlice,
    xk_bstride: usize,
    xv: &DeviceSlice,
    xv_bstride: usize,
    dk: &DeviceSlice,
    dk_bstride: usize,
    dv: &DeviceSlice,
    dv_bstride: usize,
    nrows: usize,
    ncols2: usize,
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_kv_sconv_b";
    let b_i = check_b(ctx, bsz)?;
    // SAFETY: caller sizes inputs/outputs per documented batch strides.
    unsafe {
        ffi::inkwell_spec_kv_sconv_b(
            wk.as_const_ptr(), wv.as_const_ptr(), xk.as_f32(), dim(ctx, "xk_bstride", xk_bstride)?,
            xv.as_f32(), dim(ctx, "xv_bstride", xv_bstride)?, dk.as_f32(),
            dim(ctx, "dk_bstride", dk_bstride)?, dv.as_f32(), dim(ctx, "dv_bstride", dv_bstride)?,
            dim(ctx, "nrows", nrows)?, dim(ctx, "ncols2", ncols2)?, b_i, stream.raw(),
        );
    }
    check(ctx)
}

/// Batched attention controller triad (`rms2down` + `gf_apply`).
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn ctrl_triad_b(
    ios: &[CtrlTriadIo<'_>; 3],
    n: usize,
    cur_bs: usize,
    msg_bs: usize,
    gate_bs: usize,
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_ctrl_triad_b";
    let b_i = check_b(ctx, bsz)?;
    let mut x0 = [std::ptr::null(); 3];
    let mut x1 = [std::ptr::null(); 3];
    let mut down = [std::ptr::null(); 3];
    let mut gates = [std::ptr::null_mut(); 3];
    let mut wg = [std::ptr::null(); 3];
    let mut wf = [std::ptr::null(); 3];
    let mut cur = [std::ptr::null(); 3];
    let mut msg = [std::ptr::null(); 3];
    let mut dst = [std::ptr::null_mut(); 3];
    for (i, io) in ios.iter().enumerate() {
        x0[i] = io.cur.as_f32();
        x1[i] = io.msg.as_f32();
        down[i] = io.down.as_const_ptr();
        gates[i] = io.gate.as_f32();
        wg[i] = io.gain.as_const_ptr();
        wf[i] = io.forget.as_const_ptr();
        cur[i] = io.cur.as_f32();
        msg[i] = io.msg.as_f32();
        dst[i] = io.dst.as_f32();
    }
    // SAFETY: caller sizes all controller buffers for `bsz` rows with explicit strides.
    unsafe {
        ffi::inkwell_spec_ctrl_triad_b(
            x0.as_ptr(), x1.as_ptr(), down.as_ptr(), gates.as_ptr(), wg.as_ptr(), wf.as_ptr(),
            cur.as_ptr(), msg.as_ptr(), dst.as_ptr(), dim(ctx, "n", n)?, dim(ctx, "cur_bs", cur_bs)?,
            dim(ctx, "msg_bs", msg_bs)?, dim(ctx, "gate_bs", gate_bs)?, 1e-6, b_i, stream.raw(),
        );
    }
    check(ctx)
}

/// Batched single FFN controller (`rms2down` + `gf_apply`).
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn ctrl_one_b(
    cur: &DeviceSlice,
    msg: &DeviceSlice,
    down: &DeviceSlice,
    gate: &DeviceSlice,
    gain: &DeviceSlice,
    forget: &DeviceSlice,
    dst: &DeviceSlice,
    n: usize,
    cur_bs: usize,
    msg_bs: usize,
    gate_bs: usize,
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_ctrl_one_b";
    let b_i = check_b(ctx, bsz)?;
    // SAFETY: caller sizes buffers for `bsz` rows with explicit strides.
    unsafe {
        ffi::inkwell_spec_ctrl_one_b(
            cur.as_f32(), msg.as_f32(), down.as_const_ptr(), gate.as_f32(),
            gain.as_const_ptr(), forget.as_const_ptr(), cur.as_f32(), msg.as_f32(),
            dst.as_f32(), dim(ctx, "n", n)?, dim(ctx, "cur_bs", cur_bs)?,
            dim(ctx, "msg_bs", msg_bs)?, dim(ctx, "gate_bs", gate_bs)?, 1e-6, b_i, stream.raw(),
        );
    }
    check(ctx)
}

/// Batched fused `mlp.gate` BF16 GEMV + 128-expert top-k router.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn gate_router_fused_b(
    w: &DeviceSlice,
    x: &DeviceSlice,
    x_bstride: usize,
    bias: &DeviceSlice,
    out: &DeviceSlice,
    out_bstride: usize,
    nrows: usize,
    ncols2: usize,
    k: usize,
    wscale: f32,
    wfloor: f32,
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_gate_router_fused_b";
    let b_i = check_b(ctx, bsz)?;
    if nrows != 128 || ncols2 == 0 || k == 0 {
        return Err(invalid(ctx, "nrows must be 128; ncols2 and k positive"));
    }
    // SAFETY: caller sizes `x` and `out` for `bsz` rows with documented strides.
    unsafe {
        ffi::inkwell_spec_gate_router_fused_b(
            w.as_const_ptr(), x.as_f32(), dim(ctx, "x_bstride", x_bstride)?, bias.as_f32(),
            out.as_f32(), dim(ctx, "out_bstride", out_bstride)?, dim(ctx, "nrows", nrows)?,
            dim(ctx, "ncols2", ncols2)?, dim(ctx, "k", k)?, wscale, wfloor, b_i, stream.raw(),
        );
    }
    check(ctx)
}

/// Batched per-row `LoopCD` (exact margin + apply per token `b`).
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
pub fn loopcd_b(
    z: &DeviceSlice,
    reference: &DeviceSlice,
    mask: Option<&DeviceSlice>,
    weight: Option<&DeviceSlice>,
    n: usize,
    bstride: usize,
    omega: f32,
    hidden: bool,
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_loopcd_b";
    let b_i = check_b(ctx, bsz)?;
    if n == 0 || omega == 0.0 {
        return Ok(());
    }
    // SAFETY: caller sizes `z`, `reference`, and optional `weight` for `bsz`.
    unsafe {
        ffi::inkwell_spec_loopcd_b(
            z.as_f32(), reference.as_f32(),
            mask.map_or(std::ptr::null(), |m| m.as_const_ptr().cast()),
            weight.map_or(std::ptr::null_mut(), DeviceSlice::as_f32),
            dim(ctx, "n", n)?, dim(ctx, "bstride", bstride)?, omega,
            i32::from(hidden), b_i, stream.raw(),
        );
    }
    check(ctx)
}

/// Batched exact RMS-norm + multiply (`rows_per_tok` in `1..=3`, `bsz` in `1..=4`).
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_mul_b(
    xs: &[&DeviceSlice],
    ws: &[&DeviceSlice],
    outs: &[&DeviceSlice],
    n: usize,
    x_bs: usize,
    o_bs: usize,
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_rmsnorm_mul_b";
    let b_i = check_b(ctx, bsz)?;
    let r = xs.len();
    if r == 0 || r > 3 || ws.len() != r || outs.len() != r || n == 0 {
        return Err(invalid(ctx, "requires 1..=3 matching slices and positive n"));
    }
    let mut xp = [std::ptr::null(); 3];
    let mut wp = [std::ptr::null(); 3];
    let mut op = [std::ptr::null_mut(); 3];
    for i in 0..r {
        xp[i] = xs[i].as_f32();
        wp[i] = ws[i].as_f32();
        op[i] = outs[i].as_f32();
    }
    // SAFETY: caller sizes every slice for `bsz` rows with explicit strides.
    unsafe {
        let r_i = dim(ctx, "rows_per_tok", r)?;
        let n_i = dim(ctx, "n", n)?;
        let x_bs_i = dim(ctx, "x_bs", x_bs)?;
        let o_bs_i = dim(ctx, "o_bs", o_bs)?;
        let aux_on = n == 2304
            && inkwell_core::runtime_config::RuntimeConfig::global()
                .is_ok_and(|cfg| cfg.inkling().aux_policy.aux_rms3);
        let launched = aux_on
            && ffi::inkwell_rmsnorm_mul_b_launch(
                xp.as_ptr(), wp.as_ptr(), op.as_ptr(), r_i, n_i, x_bs_i, o_bs_i, 1e-6, b_i,
                stream.raw(),
            ) != 0;
        if !launched {
            ffi::inkwell_spec_rmsnorm_mul_b(
                xp.as_ptr(), wp.as_ptr(), op.as_ptr(), r_i, n_i, x_bs_i, o_bs_i, 1e-6, b_i,
                stream.raw(),
            );
        }
    }
    check(ctx)
}

/// Compact top-8 expert IDs from `[bsz][16]` router output into `[bsz * 8]`.
///
/// # Errors
/// Invalid batch size or CUDA launch failure.
pub fn pack_route_ids(
    route_out: &DeviceSlice,
    ids_out: &DeviceSlice,
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_pack_route_ids";
    let b_i = check_b(ctx, bsz)?;
    // SAFETY: `route_out` holds `bsz * 16` f32 and `ids_out` holds `bsz * 8` i32.
    unsafe {
        ffi::inkwell_spec_pack_route_ids(
            route_out.as_f32(), ids_out.as_ptr().cast(), b_i, stream.raw(),
        );
    }
    check(ctx)
}

/// One packed descriptor row update matching `SpecDescUpdate` (80 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SpecDescUpdate {
    /// Destination u64 index inside `desc_rows`.
    pub dest_idx: u32,
    /// Padding for 8-byte alignment.
    pub pad: u32,
    /// 9 expert pointer entries (`gate/up/down` × `trel/suh/svh`).
    pub row: [u64; 9],
}

/// Scatter `n` coalesced [`SpecDescUpdate`] records into `desc_rows` on GPU.
///
/// # Errors
/// Invalid count or CUDA launch failure.
pub fn scatter_desc_rows(
    updates: &DeviceSlice,
    desc_rows: &DeviceSlice,
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_scatter_desc_rows";
    if n == 0 {
        return Ok(());
    }
    let n_i = dim(ctx, "n", n)?;
    // SAFETY: caller sizes `updates` for `n * 80` bytes and `desc_rows` for targets.
    unsafe {
        ffi::inkwell_spec_scatter_desc_rows(
            updates.as_const_ptr().cast(),
            desc_rows.as_ptr().cast(),
            n_i,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Batched gated input Hadamard over `bsz` rows:
/// `xh[b] = H128 * (suh .* (a[b] .* sigmoid(gate[b]))) / sqrt(128)`.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
pub fn had_in_gated_b(
    a: &DeviceSlice,
    gate: &DeviceSlice,
    suh: &DeviceSlice,
    xh: &DeviceSlice,
    k: usize,
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_had_in_gated_b";
    let b_i = check_b(ctx, bsz)?;
    if k == 0 || !k.is_multiple_of(128) {
        return Err(invalid(ctx, "k must be a positive multiple of 128"));
    }
    // SAFETY: caller sizes `a`, `gate`, `xh` for `bsz * k` f32 and `suh` for `k` u16.
    unsafe {
        ffi::inkwell_spec_had_in_gated_b(
            a.as_f32(),
            gate.as_f32(),
            suh.as_const_ptr().cast(),
            xh.as_f32(),
            dim(ctx, "k", k)?,
            b_i,
            stream.raw(),
        );
    }
    check(ctx)
}
