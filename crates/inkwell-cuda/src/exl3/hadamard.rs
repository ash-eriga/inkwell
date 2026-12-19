use super::{CudaStream, DeviceSlice, Error, Result, dim, inkwell_exl3_had_in_b, inkwell_exl3_had_in_gated, inkwell_exl3_had_out_b};

/// Batched input Hadamard over `m` rows: `xh[row] = H128 * (suh .* x[row]) /
/// sqrt(128)`; `x`/`xh` are `[m][k]` contiguous, `suh` is `k` f16 bits. A
/// partial trailing 128-block is zero-padded, exactly like the reference.
///
/// # Errors
/// [`Error::Invalid`] on bad shapes, [`Error::Cuda`] on launch failure.
pub fn had_in_b(
    x: &DeviceSlice,
    suh: &DeviceSlice,
    xh: &DeviceSlice,
    k: usize,
    m: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_had_in_b";
    if k == 0 {
        return Err(Error::Invalid(format!("{ctx}: k {k} must be positive")));
    }
    let (k, m) = (dim(ctx, "k", k)?, dim(ctx, "m", m)?);
    // SAFETY: slices are live device buffers of m*k / k elements.
    unsafe {
        inkwell_exl3_had_in_b(x.as_f32(), suh.as_const_ptr().cast(), xh.as_f32(), k, m, stream.raw());
    }
    crate::sys::check_launch(ctx)
}

/// M=1 input Hadamard (single row).
///
/// # Errors
/// As [`had_in_b`].
pub fn had_in(
    x: &DeviceSlice,
    suh: &DeviceSlice,
    xh: &DeviceSlice,
    k: usize,
    stream: &CudaStream,
) -> Result<()> {
    had_in_b(x, suh, xh, k, 1, stream)
}

/// Gated input Hadamard: `xh = H128 * (suh .* (a .* sigmoid(gate))) / sqrt(128)`.
///
/// # Errors
/// [`Error::Invalid`] on bad shapes, [`Error::Cuda`] on launch failure.
pub fn had_in_gated(
    a: &DeviceSlice,
    gate: &DeviceSlice,
    suh: &DeviceSlice,
    xh: &DeviceSlice,
    k: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_had_in_gated";
    if k == 0 || !k.is_multiple_of(128) {
        return Err(Error::Invalid(format!("{ctx}: k {k} must be a positive multiple of 128")));
    }
    let k = dim(ctx, "k", k)?;
    // SAFETY: slices are live device buffers of k elements.
    unsafe {
        inkwell_exl3_had_in_gated(
            a.as_f32(),
            gate.as_f32(),
            suh.as_const_ptr().cast(),
            xh.as_f32(),
            k,
            stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// Batched output Hadamard over `m` rows: `y[row] = svh .* (H128 * sum_z
/// t[z][row]) / sqrt(128)`; `t` is `[nky][m][n]` with `tstride = m*n`, `y` is
/// `[m][n]`.
///
/// # Errors
/// [`Error::Invalid`] on bad shapes, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn had_out_b(
    t: &DeviceSlice,
    svh: &DeviceSlice,
    y: &DeviceSlice,
    n: usize,
    nky: usize,
    tstride: usize,
    m: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_had_out_b";
    if n == 0 {
        return Err(Error::Invalid(format!("{ctx}: n {n} must be positive")));
    }
    let (n, nky, tstride, m) = (
        dim(ctx, "n", n)?,
        dim(ctx, "nky", nky)?,
        dim(ctx, "tstride", tstride)?,
        dim(ctx, "m", m)?,
    );
    // SAFETY: slices are live device buffers of nky*tstride / m*n elements.
    unsafe {
        inkwell_exl3_had_out_b(
            t.as_f32(),
            svh.as_const_ptr().cast(),
            y.as_f32(),
            n,
            nky,
            tstride,
            m,
            stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// M=1 output Hadamard: `y = svh .* (H128 * sum_z t[z]) / sqrt(128)`.
///
/// # Errors
/// As [`had_out_b`].
pub fn had_out(
    t: &DeviceSlice,
    svh: &DeviceSlice,
    y: &DeviceSlice,
    n: usize,
    nky: usize,
    tstride: usize,
    stream: &CudaStream,
) -> Result<()> {
    had_out_b(t, svh, y, n, nky, tstride, 1, stream)
}
