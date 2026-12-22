use super::{CudaStream, DeviceSlice, NormReduce, Result, check, dim, inkwell_qwen4_grouped_norm, inkwell_qwen4_hc_post, inkwell_qwen4_hc_post_w, inkwell_qwen4_hc_pre, inkwell_qwen4_hc_pre_act, inkwell_qwen4_ple_conv, inkwell_qwen4_ple_norm_gate, inkwell_qwen4_ple_normed, inkwell_qwen4_ple_res_add};

unsafe extern "C" {
    fn inkwell_qwen4_hc_up_pre_fused(w: *const core::ffi::c_void, lo: *const f32,
        xn: *const f32, mixed: *mut f32, rows: i32, stream: crate::sys::cudaStream_t);
}

/// Try the fixed-shape HC up projection and mix without materializing gates.
///
/// # Errors
/// CUDA launch failure. Returns `false` for unsupported extents or alignment.
pub fn hc_up_pre_fused(w: &DeviceSlice, lo: &DeviceSlice, xn: &DeviceSlice,
    mixed: &DeviceSlice, rows: usize, stream: &CudaStream) -> Result<bool> {
    if !(1..=5).contains(&rows) || w.len() < 8192 * 256 * 2 || lo.len() < rows * 1024
        || xn.len() < rows * 8192 * 4 || mixed.len() < rows * 2048 * 4
        || (w.as_const_ptr() as usize | lo.as_const_ptr() as usize) & 15 != 0
        || (xn.as_const_ptr() as usize | mixed.as_const_ptr() as usize) & 3 != 0
    {
        return Ok(false);
    }
    // SAFETY: extents and vector alignment are checked; these are disjoint HC planes.
    let m = dim("hc_up_pre_fused", "rows", rows)?;
    unsafe {
        if crate::q4cubin::hc_up_pre_m(
            w.as_const_ptr().cast(), lo.as_f32(), xn.as_f32(), mixed.as_f32(), m, stream,
        ) {
            return Ok(true);
        }
        inkwell_qwen4_hc_up_pre_fused(w.as_const_ptr().cast(), lo.as_f32(), xn.as_f32(),
            mixed.as_f32(), m, stream.raw());
    }
    check("hc_up_pre_fused")?;
    Ok(true)
}

/// `mixed[r][e] = inv_hc * sum_s xn[r][s][e] * sigmoid(gate[r][s][e])` over
/// `rows` (M = 1..4) tokens of `hc` streams.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn hc_pre(
    xn: &DeviceSlice,
    gate: &DeviceSlice,
    mixed: &DeviceSlice,
    rows: usize,
    n: usize,
    hc: usize,
    inv_hc: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_hc_pre";
    let r = dim(ctx, "rows", rows)?;
    let nn = dim(ctx, "n", n)?;
    let h = dim(ctx, "hc", hc)?;
    // SAFETY: live device buffers of rows * hc * n elements.
    unsafe {
        inkwell_qwen4_hc_pre(
            xn.as_f32(),
            gate.as_f32(),
            mixed.as_f32(),
            r,
            nn,
            h,
            inv_hc,
            stream.raw(),
        );
    }
    check(ctx)
}

/// In-place `x[r][i] = silu(x[r][i] * inv_hc)` over the low-rank rows of each
/// row's inject GEMV output; `stride` is that output's row pitch.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
pub fn hc_pre_act(
    x: &DeviceSlice,
    rows: usize,
    stride: usize,
    n: usize,
    inv_hc: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_hc_pre_act";
    let r = dim(ctx, "rows", rows)?;
    let s = dim(ctx, "stride", stride)?;
    let nn = dim(ctx, "n", n)?;
    // SAFETY: live device buffer of rows * stride elements.
    unsafe { inkwell_qwen4_hc_pre_act(x.as_f32(), r, s, nn, inv_hc, stream.raw()) };
    check(ctx)
}

/// `res[r][s][e] += block[r][e] * 2*sigmoid(inject[r][s] * inv_hc)`, in place
/// over `rows` tokens of `hc` streams.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn hc_post(
    res: &DeviceSlice,
    block: &DeviceSlice,
    inject: &DeviceSlice,
    rows: usize,
    n: usize,
    hc: usize,
    inv_hc: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_hc_post";
    let r = dim(ctx, "rows", rows)?;
    let nn = dim(ctx, "n", n)?;
    let h = dim(ctx, "hc", hc)?;
    // SAFETY: live device buffers of rows * hc * n elements.
    unsafe {
        inkwell_qwen4_hc_post(
            res.as_f32(),
            block.as_f32(),
            inject.as_f32(),
            r,
            nn,
            h,
            inv_hc,
            stream.raw(),
        );
    }
    check(ctx)
}

/// The same add with the per-stream weights already formed
/// (`2*sigmoid(inject / hc)`, computed host-side).
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
pub fn hc_post_w(
    res: &DeviceSlice,
    block: &DeviceSlice,
    w: &DeviceSlice,
    rows: usize,
    n: usize,
    hc: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_hc_post_w";
    let r = dim(ctx, "rows", rows)?;
    let nn = dim(ctx, "n", n)?;
    let h = dim(ctx, "hc", hc)?;
    // SAFETY: live device buffers; `w` holds rows * hc weights.
    unsafe {
        inkwell_qwen4_hc_post_w(
            res.as_f32(),
            block.as_f32(),
            w.as_f32(),
            r,
            nn,
            h,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Grouped rmsnorm: `y = (((x as f64) * inv) as f32) * w[r % streams]` with
/// `inv = 1 / sqrt(sum(x^2) / n + eps)` from an ordered f64 chain.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape (including `n` past the 2048-float staged
/// row), [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn grouped_norm(
    x: &DeviceSlice,
    w: &DeviceSlice,
    y: &DeviceSlice,
    rows: usize,
    streams: usize,
    n: usize,
    eps: f32,
    reduce: NormReduce,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_grouped_norm";
    let policy = inkwell_core::runtime_config::RuntimeConfig::global()?.qwen4();
    let r = dim(ctx, "rows", rows)?;
    let s = dim(ctx, "streams", streams)?;
    let nn = dim(ctx, "n", n)?;
    // SAFETY: live device buffers of rows * n and streams * n elements.
    unsafe {
        inkwell_qwen4_grouped_norm(
            x.as_f32(),
            w.as_f32(),
            y.as_f32(),
            r,
            s,
            nn,
            eps,
            reduce.flag() | (i32::from(policy.norm_f32 || (policy.hc_norm_f32 && rows > 16)) << 1),
            stream.raw(),
        );
    }
    check(ctx)
}

/// The `PLE`/`Engram` gate pass over `rows` tokens: normalize the key and query
/// streams, gate `value` by the host sigmoid of the scaled f64 dot, and write
/// both `gated` and `qnorm` (the conv's input).
///
/// `rows * hc * n` elements per plane, `val` `rows * n`.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn ple_norm_gate(
    res: &DeviceSlice,
    key: &DeviceSlice,
    val: &DeviceSlice,
    gk: &DeviceSlice,
    gq: &DeviceSlice,
    gated: &DeviceSlice,
    qnorm: &DeviceSlice,
    eps: f32,
    scale: f32,
    rows: usize,
    n: usize,
    hc: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_ple_norm_gate";
    let r = dim(ctx, "rows", rows)?;
    let nn = dim(ctx, "n", n)?;
    let h = dim(ctx, "hc", hc)?;
    // SAFETY: live device buffers sized for rows * hc * n.
    unsafe {
        inkwell_qwen4_ple_norm_gate(
            res.as_f32(),
            key.as_f32(),
            val.as_f32(),
            gk.as_f32(),
            gq.as_f32(),
            gated.as_f32(),
            qnorm.as_f32(),
            eps,
            scale,
            r,
            nn,
            h,
            stream.raw(),
        );
    }
    check(ctx)
}

/// `normed = grouped_rmsnorm(gated, gc)` over the `[rows][hc][n]` plane.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn ple_normed(
    gated: &DeviceSlice,
    gc: &DeviceSlice,
    normed: &DeviceSlice,
    eps: f32,
    rows: usize,
    n: usize,
    hc: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_ple_normed";
    let r = dim(ctx, "rows", rows)?;
    let nn = dim(ctx, "n", n)?;
    let h = dim(ctx, "hc", hc)?;
    // SAFETY: live device buffers sized for rows * hc * n.
    unsafe {
        inkwell_qwen4_ple_normed(
            gated.as_f32(),
            gc.as_f32(),
            normed.as_f32(),
            eps,
            r,
            nn,
            h,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Depthwise causal conv (4 taps, dilation 3) over `rows` tokens in order,
/// carrying the 9-deep history, then `silu`. `convw` is `[channels][4]`,
/// `hist` planes are `[9][channels]`.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn ple_conv(
    normed: &DeviceSlice,
    convw: &DeviceSlice,
    hist_in: &DeviceSlice,
    conv_out: &DeviceSlice,
    hist_out: &DeviceSlice,
    rows: usize,
    channels: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_ple_conv";
    let r = dim(ctx, "rows", rows)?;
    let c = dim(ctx, "channels", channels)?;
    // SAFETY: live device buffers sized for rows x channels and 9 x channels.
    unsafe {
        inkwell_qwen4_ple_conv(
            normed.as_f32(),
            convw.as_f32(),
            hist_in.as_f32(),
            conv_out.as_f32(),
            hist_out.as_f32(),
            r,
            c,
            stream.raw(),
        );
    }
    check(ctx)
}

/// `res += gated + conv_out` over `total` values: the `PLE` residual add.
///
/// # Errors
/// [`Error::Invalid`] on a bad length, [`Error::Cuda`] on launch failure.
pub fn ple_res_add(
    gated: &DeviceSlice,
    conv_out: &DeviceSlice,
    res: &DeviceSlice,
    total: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_ple_res_add";
    let n = dim(ctx, "total", total)?;
    // SAFETY: live device buffers of total elements.
    unsafe {
        inkwell_qwen4_ple_res_add(
            gated.as_f32(),
            conv_out.as_f32(),
            res.as_f32(),
            n,
            stream.raw(),
        );
    }
    check(ctx)
}
