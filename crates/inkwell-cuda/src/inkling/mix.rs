use super::{CudaStream, DeviceSlice, Result, check, dim, inkwell_mix_dev_launch, inkwell_mix_launch, inkwell_mix_ptrs, inkwell_mix_ptrs_dev, invalid};

/// Maximum state columns the fused residual-stack mix accepts (the kernel
/// carries the pointer table in launch-parameter memory).
pub const MIX_MAX_ROWS: usize = 9;

/// Fused residual-stack softmax mix over `rows` state columns:
/// `out[:,qc] = sum_j normed(col_j) * softmax(scale * normed(col_j) . q[:,qc])[j]`.
///
/// `rowptr` holds up to [`MIX_MAX_ROWS`] host addresses of device columns
/// (`embd` f32 each, e.g. slices of one arena allocation); `q` is
/// `[qcols][embd]` f32 and `out` `[qcols][embd]` f32.
///
/// # Errors
/// [`Error::Invalid`] on an empty shape or too many rows, [`Error::Cuda`]
/// when the launch fails.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn mix_ptrs(
    rowptr: &[*const f32],
    q: &DeviceSlice,
    out: &DeviceSlice,
    embd: usize,
    rows: usize,
    qcols: usize,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "mix_ptrs";
    if rows == 0 || qcols == 0 || embd == 0 {
        return Err(invalid(ctx, "embd, rows and qcols must be positive"));
    }
    if rows > MIX_MAX_ROWS {
        return Err(invalid(ctx, "rows exceeds the fused mix limit"));
    }
    if qcols > 8 {
        return Err(invalid(ctx, "qcols exceeds the fused mix limit of 8"));
    }
    let (e, r, qc) = (
        dim(ctx, "embd", embd)?,
        dim(ctx, "rows", rows)?,
        dim(ctx, "qcols", qcols)?,
    );
    // SAFETY: each entry of `rowptr` is a live device buffer of `embd` f32;
    // `q`/`out` hold qcols * embd f32. The host pointer table is copied into
    // the launch parameters and needs no device lifetime. The module kernel
    // takes the pointer table by value (10 entries), so the table is padded
    // to the full struct size before the launch.
    unsafe {
        if embd == 2304 && inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().aux_policy.aux_mix) {
            let mut tbl = [std::ptr::null::<f32>(); MIX_MAX_ROWS + 1];
            for (i, &p) in rowptr.iter().enumerate() {
                tbl[i] = p;
            }
            if inkwell_mix_launch(
                tbl.as_ptr(),
                q.as_f32(),
                out.as_f32(),
                e,
                r,
                scale,
                if qc == 1 { 9 } else { 3 },
                u32::try_from(qc).unwrap_or(1),
                stream.raw(),
            ) == 0
            {
                inkwell_mix_ptrs(
                    rowptr.as_ptr(),
                    q.as_f32(),
                    out.as_f32(),
                    e,
                    r,
                    qc,
                    scale,
                    stream.raw(),
                );
            }
        } else {
            inkwell_mix_ptrs(
                rowptr.as_ptr(),
                q.as_f32(),
                out.as_f32(),
                e,
                r,
                qc,
                scale,
                stream.raw(),
            );
        }
    }
    check(ctx)
}

/// Graph-capture variant of [`mix_ptrs`]: the row pointer table and the
/// live row count are read from device memory at kernel run time, so a
/// captured launch replays with fresh rows. The embedding width is 2304.
/// `rows_dev` holds up to
/// [`MIX_MAX_ROWS`] consecutive device pointers and `nrows_dev` one i32.
///
/// # Errors
/// [`Error::Invalid`] on an unsupported shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn mix_ptrs_dev(
    rows_dev: &DeviceSlice,
    nrows_dev: &DeviceSlice,
    q: &DeviceSlice,
    out: &DeviceSlice,
    embd: usize,
    qcols: usize,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "mix_ptrs_dev";
    if embd != 2304 || qcols == 0 {
        return Err(invalid(ctx, "device-table mix requires embd=2304 and positive qcols"));
    }
    if rows_dev.len() < MIX_MAX_ROWS * 8 {
        return Err(invalid(ctx, "row table holds fewer than 9 pointers"));
    }
    if nrows_dev.len() < 4 {
        return Err(invalid(ctx, "row count buffer too small"));
    }
    if qcols > 8 {
        return Err(invalid(ctx, "qcols exceeds the fused mix limit of 8"));
    }
    let e = dim(ctx, "embd", embd)?;
    let qc = dim(ctx, "qcols", qcols)?;
    // SAFETY: `rows_dev` holds live device addresses of `embd`-f32 columns
    // and `nrows_dev` the live row count; `q`/`out` hold qcols * embd f32.
    // The nvcc module kernel (h2304 shape) is tried first.
    unsafe {
        let launched = inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().aux_policy.aux_mix)
            && inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().aux_policy.aux_mixdev)
            && inkwell_mix_dev_launch(
                rows_dev.as_const_ptr().cast(),
                nrows_dev.as_const_ptr().cast(),
                q.as_f32(),
                out.as_f32(),
                e,
                scale,
                if qc == 1 { 9 } else { 3 },
                u32::try_from(qc).unwrap_or(1),
                stream.raw(),
            ) != 0;
        if !launched {
            inkwell_mix_ptrs_dev(
                rows_dev.as_const_ptr().cast(),
                nrows_dev.as_const_ptr().cast(),
                q.as_f32(),
                out.as_f32(),
                e,
                qc,
                scale,
                stream.raw(),
            );
        }
    }
    check(ctx)
}
