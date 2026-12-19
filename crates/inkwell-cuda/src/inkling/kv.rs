use super::{CudaStream, DeviceSlice, Error, InkKvSlot, KvFormat, Result, check, dim, inkwell_clip, inkwell_clip_l2, inkwell_kv_append_e4m3, inkwell_kv_append_f16, inkwell_kv_quant_e4m3, inkwell_kv_sconv, inkwell_kv_write_batch_e4m3, inkwell_kv_write_batch_f16, inkwell_loopcd, inkwell_softcap, invalid, opt_f32, ptr, ptr_mut};

/// Append one token to the KV ring: `kcur`/`vcur` are
/// `[n_kv_head][HEAD_DIM]` f32 rows for position `*pos` (a device scalar), and
/// `dep`, when given, receives 1.0 from the last thread so a dependent launch
/// can order behind the write. The slot's format picks the kernel.
///
/// # Errors
/// [`Error::Cuda`] when the launch fails.
pub fn kv_append(
    slot: &InkKvSlot,
    kcur: &DeviceSlice,
    vcur: &DeviceSlice,
    pos: &DeviceSlice,
    dep: Option<&DeviceSlice>,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "kv_append";
    let dep = dep.map_or(std::ptr::null_mut(), ptr_mut::<f32>);
    if slot.fmt == KvFormat::E4M3.id() {
        // SAFETY: buffers are live device allocations, the slot describes
        // their layout, and `pos` is a device i32.
        unsafe {
            inkwell_kv_append_e4m3(
                kcur.as_f32(),
                vcur.as_f32(),
                ptr::<i32>(pos),
                slot,
                dep,
                stream.raw(),
            );
        }
    } else {
        // SAFETY: as above, FP16 ring payload.
        unsafe {
            inkwell_kv_append_f16(
                kcur.as_f32(),
                vcur.as_f32(),
                ptr::<i32>(pos),
                slot,
                dep,
                stream.raw(),
            );
        }
    }
    check(ctx)
}

/// Batch-write `count` prefill tokens starting at position `pos0` into the KV
/// ring, reproducing the single-token ring ordering exactly.
///
/// `k`/`v` are `[count][n_kv_head][HEAD_DIM]` f32 rows.
///
/// # Errors
/// [`Error::Invalid`] on a zero extent, [`Error::Cuda`] when the launch fails.
pub fn kv_write_batch(
    slot: &InkKvSlot,
    k: &DeviceSlice,
    v: &DeviceSlice,
    count: usize,
    pos0: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "kv_write_batch";
    if count == 0 {
        return Ok(());
    }
    let (count_i, pos0_i) = (dim(ctx, "count", count)?, dim(ctx, "pos0", pos0)?);
    if slot.fmt == KvFormat::E4M3.id() {
        // SAFETY: buffers are live device allocations matching the slot layout.
        unsafe {
            inkwell_kv_write_batch_e4m3(
                k.as_f32(),
                v.as_f32(),
                slot,
                count_i,
                pos0_i,
                stream.raw(),
            );
        }
    } else {
        // SAFETY: as above, FP16 ring payload.
        unsafe {
            inkwell_kv_write_batch_f16(k.as_f32(), v.as_f32(), slot, count_i, pos0_i, stream.raw());
        }
    }
    check(ctx)
}

/// E4M3 quantizer for the opt-in KV path: one byte per input element,
/// saturating at 448, round-to-nearest-even, `-0` preserved.
///
/// # Errors
/// [`Error::Invalid`] when `dst` is smaller than `n`, [`Error::Cuda`] when the
/// launch fails.
pub fn kv_quant_e4m3(
    src: &DeviceSlice,
    dst: &DeviceSlice,
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "kv_quant_e4m3";
    if n == 0 {
        return Ok(());
    }
    if dst.len() < n {
        return Err(invalid(ctx, "dst buffer smaller than n bytes"));
    }
    let n = dim(ctx, "n", n)?;
    // SAFETY: `src` holds n f32 and `dst` at least n bytes, both live.
    unsafe {
        inkwell_kv_quant_e4m3(src.as_f32(), dst.as_ptr(), n, stream.raw());
    }
    check(ctx)
}

/// In-place logit softcap: `x = cap * tanh(x / cap)`.
///
/// # Errors
/// [`Error::Cuda`] when the launch fails.
pub fn softcap(x: &DeviceSlice, n: usize, cap: f32, stream: &CudaStream) -> Result<()> {
    let ctx = "softcap";
    if n == 0 {
        return Ok(());
    }
    let n = dim(ctx, "n", n)?;
    // SAFETY: `x` is a live buffer of at least n f32.
    unsafe {
        inkwell_softcap(x.as_f32(), n, cap, stream.raw());
    }
    check(ctx)
}



/// Apply `LoopCD` to a residual or raw logits on the specified stream.
///
/// # Errors
/// Invalid buffer extents or a CUDA launch failure.
#[expect(clippy::too_many_arguments, clippy::fn_params_excessive_bools, reason = "Thin wrapper preserves the CUDA launch contract and its hidden-mode flag")]
pub fn loopcd(z: &DeviceSlice, reference: &DeviceSlice, mask: Option<&DeviceSlice>,
    weight: Option<&DeviceSlice>, n: usize, omega: f32, hidden: bool,
    stream: &CudaStream) -> Result<()> {
    if n == 0 || omega == 0.0 { return Ok(()); }
    if n > z.len() / 4 || n > reference.len() / 4
        || mask.is_some_and(|m| m.len() / 4 < n.div_ceil(32))
        || weight.is_some_and(|w| w.len() < 4) {
        return Err(Error::Invalid("LoopCD buffer is too short".into()));
    }
    // SAFETY: Device slices are owned by the engine and sized for the supplied
    // vocabulary or residual; all uses remain on the engine stream.
    unsafe {
        inkwell_loopcd(z.as_f32(), reference.as_f32(), mask.map_or(std::ptr::null(),
            |m| m.as_const_ptr().cast()), weight.map_or(std::ptr::null_mut(), DeviceSlice::as_f32),
            dim("loopcd", "n", n)?, omega, i32::from(hidden), stream.raw());
    }
    check("loopcd")
}

/// In-place row clip to an L2 norm of at most `threshold`, after an optional
/// per-channel `scale` (`[dim]`) is applied.
///
/// # Errors
/// [`Error::Invalid`] on a zero extent, [`Error::Cuda`] when the launch fails.
pub fn clip(
    x: &DeviceSlice,
    scale: Option<&DeviceSlice>,
    width: usize,
    n_rows: usize,
    threshold: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "clip";
    if width == 0 || n_rows == 0 {
        return Err(invalid(ctx, "width and n_rows must be positive"));
    }
    let (d, r) = (dim(ctx, "width", width)?, dim(ctx, "n_rows", n_rows)?);
    // SAFETY: `x` holds n_rows * dim f32 and `scale`, when present, dim f32.
    unsafe {
        inkwell_clip(x.as_f32(), opt_f32(scale), d, r, threshold, stream.raw());
    }
    check(ctx)
}

/// Per-column clip: `y = x * w * min(1, thr / (|x * w|[col] + 1e-6))` over
/// `rows` columns of `len` elements. `weights` is optional.
///
/// # Errors
/// [`Error::Invalid`] on a zero extent, [`Error::Cuda`] when the launch fails.
pub fn clip_l2(
    x: &DeviceSlice,
    weights: Option<&DeviceSlice>,
    y: &DeviceSlice,
    len: usize,
    rows: usize,
    threshold: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "clip_l2";
    if len == 0 || rows == 0 {
        return Err(invalid(ctx, "len and rows must be positive"));
    }
    let (len_i, rows_i) = (dim(ctx, "len", len)?, dim(ctx, "rows", rows)?);
    // SAFETY: `x`, `y` and optional `weights` are live buffers of rows * len f32.
    unsafe {
        inkwell_clip_l2(
            x.as_f32(),
            opt_f32(weights),
            y.as_f32(),
            len_i,
            rows_i,
            threshold,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Short-conv K/V projection: `k_out[r] = sum_c bf16(k_w[r][c]) * k_x[c]` over
/// `2 * ncols2` interleaved columns, and the same for V in one launch.
///
/// `wk`/`wv` are `[nrows][2 * ncols2]` bf16 (the top 16 bits of an f32),
/// `xk`/`xv` are `2 * ncols2` f32, and `dk`/`dv` receive `nrows` f32 each.
///
/// # Errors
/// [`Error::Invalid`] on a zero extent, [`Error::Cuda`] when the launch fails.
#[allow(
    clippy::too_many_arguments,
    reason = "launch ABI mirrors the C signature"
)]
pub fn kv_sconv(
    wk: &DeviceSlice,
    wv: &DeviceSlice,
    xk: &DeviceSlice,
    xv: &DeviceSlice,
    dk: &DeviceSlice,
    dv: &DeviceSlice,
    nrows: usize,
    ncols2: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "kv_sconv";
    if nrows == 0 || ncols2 == 0 {
        return Err(invalid(ctx, "nrows and ncols2 must be positive"));
    }
    let (r, c) = (dim(ctx, "nrows", nrows)?, dim(ctx, "ncols2", ncols2)?);
    // SAFETY: weight rows hold 2 * ncols2 bf16, inputs 2 * ncols2 f32, outputs
    // nrows f32; all are live device buffers.
    unsafe {
        inkwell_kv_sconv(
            wk.as_const_ptr(),
            wv.as_const_ptr(),
            xk.as_f32(),
            xv.as_f32(),
            dk.as_f32(),
            dv.as_f32(),
            r,
            c,
            stream.raw(),
        );
    }
    check(ctx)
}
