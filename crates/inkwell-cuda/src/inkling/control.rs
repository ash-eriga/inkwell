use super::{inkwell_ctrl_triad, inkwell_ctrl_one, CudaStream, DeviceSlice, Result, check, dim, inkwell_ctrl_apply, inkwell_gate_router_fused, inkwell_gf_apply, inkwell_rmsnorm_mul3, inkwell_rmsnorm_mul3_launch, invalid};

/// Loop controller: `y[i] = (cur[i] - tanh(g3[ng+i]) * cur[i]) + tanh(g3[i]) * msg[i]`.
///
/// # Errors
/// [`Error::Invalid`] on a zero extent, [`Error::Cuda`] when the launch fails.
pub fn ctrl_apply(
    g3: &DeviceSlice,
    cur: &DeviceSlice,
    msg: &DeviceSlice,
    y: &DeviceSlice,
    n: usize,
    ng: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "ctrl_apply";
    if n == 0 {
        return Err(invalid(ctx, "n must be positive"));
    }
    let (n_i, ngroups_i) = (dim(ctx, "n", n)?, dim(ctx, "ng", ng)?);
    // SAFETY: `g3` holds n + ng f32; `cur`, `msg`, `y` hold n f32 each.
    unsafe {
        inkwell_ctrl_apply(
            g3.as_f32(),
            cur.as_f32(),
            msg.as_f32(),
            y.as_f32(),
            n_i,
            ngroups_i,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Loop controller with the gate GEMV folded in: `x` holds `2n` rows of 64
/// weights (gain rows `0..n`, forget rows `fo..fo+n`), `y` is the 64-wide
/// gate vector, and `y[i] = (cur[i] - tanh(f) * cur[i]) + tanh(g) * msg[i]`
/// with `g`/`f` the two dots of row `i` / row `fo + i`.
///
/// `x_is_bf16` selects bf16 (top-16-bits) or f32 weights.
///
/// # Errors
/// [`Error::Invalid`] on a zero extent, [`Error::Cuda`] when the launch fails.
#[allow(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    reason = "launch ABI mirrors the C signature"
)]
pub fn gf_apply(
    x: &DeviceSlice,
    x_is_bf16: bool,
    y: &DeviceSlice,
    cur: &DeviceSlice,
    msg: &DeviceSlice,
    dst: &DeviceSlice,
    n: usize,
    fo: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "gf_apply";
    if n == 0 {
        return Err(invalid(ctx, "n must be positive"));
    }
    let (n_i, fo_i) = (dim(ctx, "n", n)?, dim(ctx, "fo", fo)?);
    // SAFETY: `x` holds 2n rows of 64 weights, `y` 64 f32, `cur`/`msg`/`dst`
    // n f32 each.
    unsafe {
        inkwell_gf_apply(
            x.as_const_ptr(),
            i32::from(x_is_bf16),
            y.as_f32(),
            cur.as_f32(),
            msg.as_f32(),
            dst.as_f32(),
            n_i,
            fo_i,
            stream.raw(),
        );
    }
    check(ctx)
}

/// One controller in the fused rms2down + gain/forget launches (port of
/// master's controller triad): the down projection folds the two RMS norms,
/// the gain/forget dots fold the ctrl apply. All views are device buffers.
#[derive(Debug)]
pub struct CtrlTriadIo<'a> {
    /// Attention input the controller gates (rms-normed on the fly).
    pub cur: &'a DeviceSlice,
    /// Message the controller mixes in.
    pub msg: &'a DeviceSlice,
    /// Down projection, `[64][2n]` bf16 packed pairs.
    pub down: &'a DeviceSlice,
    /// 64 f32 gate: written by the down projection, read by the gain/forget
    /// dots.
    pub gate: &'a DeviceSlice,
    /// Gain weights, `[n][64]` bf16 packed pairs.
    pub gain: &'a DeviceSlice,
    /// Forget weights, `[n][64]` bf16 packed pairs.
    pub forget: &'a DeviceSlice,
    /// Output, `n` f32 (usually `cur`, in place).
    pub dst: &'a DeviceSlice,
}

const CTRL_EPS: f32 = 1e-6;

/// Three controllers in two launches: `rms2down` over the triad (one block
/// column each), then the gain/forget dots + ctrl apply (one warp per
/// element). Mirrors master's `ink_launch_ctrl_triad`.
///
/// # Errors
/// [`Error::Invalid`] on a zero extent, [`Error::Cuda`] when the launch fails.
pub fn ctrl_triad(ios: &[CtrlTriadIo<'_>; 3], n: usize, stream: &CudaStream) -> Result<()> {
    let ctx = "ctrl_triad";
    if n == 0 {
        return Err(invalid(ctx, "n must be positive"));
    }
    let n_i = dim(ctx, "n", n)?;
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
    // SAFETY: each `down` holds 64 * 2n bf16 pairs, each `gain`/`forget` n
    // rows of 64 pairs, each `gate` 64 f32, and each of `cur`/`msg`/`dst` n
    // f32; all are live device buffers for the duration of the launches.
    unsafe {
        inkwell_ctrl_triad(
            x0.as_ptr(),
            x1.as_ptr(),
            down.as_ptr(),
            gates.as_ptr(),
            wg.as_ptr(),
            wf.as_ptr(),
            cur.as_ptr(),
            msg.as_ptr(),
            dst.as_ptr(),
            n_i,
            CTRL_EPS,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Single controller (the FFN one) in the same two fused launches.
///
/// # Errors
/// [`Error::Invalid`] on a zero extent, [`Error::Cuda`] when the launch fails.
#[allow(
    clippy::too_many_arguments,
    reason = "launch ABI mirrors the C signature"
)]
pub fn ctrl_one(
    cur: &DeviceSlice,
    msg: &DeviceSlice,
    down: &DeviceSlice,
    gate: &DeviceSlice,
    gain: &DeviceSlice,
    forget: &DeviceSlice,
    dst: &DeviceSlice,
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "ctrl_one";
    if n == 0 {
        return Err(invalid(ctx, "n must be positive"));
    }
    let n_i = dim(ctx, "n", n)?;
    // SAFETY: same buffer contracts as `ctrl_triad`, for the single member.
    unsafe {
        inkwell_ctrl_one(
            cur.as_f32(),
            msg.as_f32(),
            down.as_const_ptr(),
            gate.as_f32(),
            gain.as_const_ptr(),
            forget.as_const_ptr(),
            cur.as_f32(),
            msg.as_f32(),
            dst.as_f32(),
            n_i,
            CTRL_EPS,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Three independent RMS-norm+multiply rows in one launch (the attention
/// input norms of a full-attn layer). Each `x[i]`/`out[i]` holds `n` f32 and
/// each `w[i]` the row's norm weights; `out[i]` may alias `x[i]`.
///
/// # Errors
/// [`Error::Invalid`] on a zero extent, [`Error::Cuda`] when the launch fails.
pub fn rmsnorm_mul3(
    xs: &[&DeviceSlice; 3],
    ws: &[&DeviceSlice; 3],
    outs: &[&DeviceSlice; 3],
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    rmsnorm_mul_rows(xs, ws, outs, n, stream)
}

/// One row using the same float4 reduction as [`rmsnorm_mul3`].
///
/// # Errors
/// Invalid extent or CUDA launch failure.
pub fn rmsnorm_mul1(x: &DeviceSlice, w: &DeviceSlice, out: &DeviceSlice, n: usize, stream: &CudaStream) -> Result<()> {
    rmsnorm_mul_rows(&[x], &[w], &[out], n, stream)
}

fn rmsnorm_mul_rows<const ROWS: usize>(
    xs: &[&DeviceSlice; ROWS],
    ws: &[&DeviceSlice; ROWS],
    outs: &[&DeviceSlice; ROWS],
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "rmsnorm_mul";
    let rows = dim(ctx, "rows", ROWS)?;
    if n == 0 {
        return Err(invalid(ctx, "n must be positive"));
    }
    let n_i = dim(ctx, "n", n)?;
    let mut xp = [std::ptr::null(); ROWS];
    let mut wp = [std::ptr::null(); ROWS];
    let mut op = [std::ptr::null_mut(); ROWS];
    for i in 0..ROWS {
        xp[i] = xs[i].as_f32();
        wp[i] = ws[i].as_f32();
        op[i] = outs[i].as_f32();
    }
    // SAFETY: each `x`/`out` holds n f32, each `w` n f32 of norm weights; all
    // are live device buffers for the launch. The nvcc module kernel is
    // bitwise-identical to the runtime kernel (startup selftest + per-call
    // host A/B verified) and used by default: one launch covers the three
    // attention input norms. `INKWELL_NO_AUX_RMS3=1` forces the runtime
    // kernel (the old host-pump NaN corruption it used to expose is gone
    // with the device pager's stream-ordered tables).
    unsafe {
        let module_used = inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().aux_policy.aux_rms3)
            && inkwell_rmsnorm_mul3_launch(
            xp.as_ptr(),
            wp.as_ptr(),
            op.as_ptr(),
            rows,
            n_i,
            1e-6,
            stream.raw(),
        ) != 0;
        if !module_used {
            inkwell_rmsnorm_mul3(xp.as_ptr(), wp.as_ptr(), op.as_ptr(), rows, n_i, 1e-6, stream.raw());
        }
    }
    check(ctx)
}

/// Fused mlp.gate: 128 bf16 rows dotted against the f32 gate vector, then the
/// 128-expert top-k router with sigmoid + bias + weight normalization, all in
/// one launch. `out[0..k)` receives the normalized weights scaled by
/// `wscale`, `out[k..2k)` the selected expert ids as i32 bit patterns.
///
/// # Errors
/// [`Error::Invalid`] on a shape other than 128 rows, [`Error::Cuda`] when
/// the launch fails.
#[allow(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "launch ABI mirrors the C signature (w/x are the kernel's names)"
)]
pub fn gate_router_fused(
    w: &DeviceSlice,
    x: &DeviceSlice,
    bias: &DeviceSlice,
    out: &DeviceSlice,
    nrows: usize,
    ncols2: usize,
    k: usize,
    wscale: f32,
    wfloor: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "gate_router_fused";
    if nrows != 128 || ncols2 == 0 || k == 0 {
        return Err(invalid(ctx, "nrows must be 128; ncols2 and k positive"));
    }
    let (r, c, k_i) = (
        dim(ctx, "nrows", nrows)?,
        dim(ctx, "ncols2", ncols2)?,
        dim(ctx, "k", k)?,
    );
    // SAFETY: `w` holds 128 * 2 * ncols2 bf16, `x` 2 * ncols2 f32, `bias` and
    // `out` 2 * k f32 each.
    unsafe {
        inkwell_gate_router_fused(
            w.as_const_ptr(),
            x.as_f32(),
            bias.as_f32(),
            out.as_f32(),
            r,
            c,
            k_i,
            wscale,
            wfloor,
            stream.raw(),
        );
    }
    check(ctx)
}
