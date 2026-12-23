use super::{CudaStream, DeviceSlice, Error, IDX_SCORE_SCALE, Result, check, dim, inkwell_qwen4_qsa_expand_rows, inkwell_qwen4_qsa_indexer_prep, inkwell_qwen4_qsa_indexer_prep_snaps, inkwell_qwen4_qsa_rows, inkwell_qwen4_qsa_rows_metadata};

/// Batched QSA scoring and top-512; pool counts must be in `512..=stride`.
///
/// # Safety
/// Device pool counts must satisfy the specified bounds for every row.
///
/// # Errors
/// Invalid buffer extents or CUDA launch failure.
#[expect(clippy::too_many_arguments, reason = "Thin CUDA wrapper exposes the required device planes and launch dimensions")]
pub unsafe fn qsa_rows(
    idx: &DeviceSlice, q: &DeviceSlice, pools: &DeviceSlice, scores: &DeviceSlice,
    top: &DeviceSlice, rows: usize, stride: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_qsa_rows";
    let nr = dim(ctx, "rows", rows)?;
    let ns = dim(ctx, "stride", stride)?;
    if !(1..=32).contains(&rows) || stride < 512 || idx.len() / 136 < stride
        || pools.len() / 4 < rows || q.len() / (512 * 4) < rows
        || scores.len() / (rows * 4) < stride || top.len() / (512 * 4) < rows
    {
        return Err(Error::Invalid("invalid batched QSA extents".into()));
    }
    unsafe {
        inkwell_qwen4_qsa_rows(idx.as_const_ptr().cast(), q.as_f32(), pools.as_const_ptr().cast(),
            scores.as_f32(), top.as_ptr().cast(), nr, ns, IDX_SCORE_SCALE, stream.raw());
    }
    check(ctx)
}

/// Normalize indexer projections and append completed pools, preserving the residual.
///
/// # Errors
/// Invalid extents or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn qsa_indexer_prep(
    idx: &DeviceSlice, qn: &DeviceSlice, kn: &DeviceSlice, q: &DeviceSlice,
    acc: &DeviceSlice, qsa: &DeviceSlice, rows: usize, carry: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_qsa_indexer_prep";
    if !(1..=256).contains(&rows) || carry >= 4 || idx.len() < rows * 640 * 4
        || q.len() < rows * 512 * 4 || qsa.len() < (carry + rows) / 4 * 136
        || [qn, kn, acc].iter().any(|x| x.len() < 128 * 4)
    {
        return Err(Error::Invalid("invalid indexer preparation extents".into()));
    }
    unsafe {
        inkwell_qwen4_qsa_indexer_prep(
            idx.as_f32(), qn.as_f32(), kn.as_f32(), q.as_f32(), acc.as_f32(),
            qsa.as_ptr().cast(), dim(ctx, "rows", rows)?, dim(ctx, "carry", carry)?,
            i32::from(super::norm_f32()?),
            stream.raw(),
        );
    }
    check(ctx)
}

/// Normalize `rows` (`1..=5`) indexer projections, flush completed pools, and
/// record each row's post-row residual accumulator snapshot in one launch pair.
///
/// # Errors
/// Invalid extents or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn qsa_indexer_prep_snaps(
    idx: &DeviceSlice, qn: &DeviceSlice, kn: &DeviceSlice, q: &DeviceSlice,
    acc: &DeviceSlice, qsa: &DeviceSlice, snaps: &[DeviceSlice],
    rows: usize, carry: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_qsa_indexer_prep_snaps";
    if !(1..=5).contains(&rows) || carry >= 4 || snaps.len() < rows
        || idx.len() < rows * 640 * 4 || q.len() < rows * 512 * 4
        || qsa.len() < (carry + rows) / 4 * 136
        || [qn, kn, acc].iter().any(|x| x.len() < 128 * 4)
        || snaps.iter().take(rows).any(|x| x.len() < 128 * 4)
    {
        return Err(Error::Invalid("invalid indexer snap preparation extents".into()));
    }
    let mut ptrs = [core::ptr::null_mut::<f32>(); 5];
    for (dst, s) in ptrs.iter_mut().zip(snaps.iter().take(rows)) {
        *dst = s.as_f32();
    }
    unsafe {
        inkwell_qwen4_qsa_indexer_prep_snaps(
            idx.as_f32(), qn.as_f32(), kn.as_f32(), q.as_f32(), acc.as_f32(),
            qsa.as_ptr().cast(), ptrs.as_ptr(), dim(ctx, "rows", rows)?,
            dim(ctx, "carry", carry)?, i32::from(super::norm_f32()?),
            stream.raw(),
        );
    }
    check(ctx)
}

/// Write completed-pool prefixes and exclusive cell ends for consecutive rows.
///
/// # Errors
/// Invalid extents or CUDA launch failure.
pub fn qsa_rows_metadata(
    pools: &DeviceSlice, ends: &DeviceSlice, end0: usize, rows: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_qsa_rows_metadata";
    if !(1..=32).contains(&rows) || pools.len() < rows * 4 || ends.len() < rows * 4
        || end0.saturating_add(rows - 1) > i32::MAX as usize
    {
        return Err(Error::Invalid("invalid QSA metadata extents".into()));
    }
    unsafe {
        inkwell_qwen4_qsa_rows_metadata(
            pools.as_ptr().cast(), ends.as_ptr().cast(), dim(ctx, "end0", end0)?,
            dim(ctx, "rows", rows)?, stream.raw(),
        );
    }
    check(ctx)
}

/// Expand sorted cell lists from the batched selector's top-512 pool IDs.
///
/// # Safety
/// Each row must contain 512 unique pool IDs in `0..pools[row]`. Its
/// exclusive end must be in `4 * pools[row]..=4 * pools[row] + 3`.
///
/// # Errors
/// Invalid extents or CUDA launch failure.
pub unsafe fn qsa_expand_rows(
    top: &DeviceSlice, pools: &DeviceSlice, ends: &DeviceSlice, ids: &DeviceSlice,
    counts: &DeviceSlice, rows: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_qsa_expand_rows";
    if !(1..=32).contains(&rows) || top.len() / (512 * 4) < rows
        || ids.len() / (2056 * 4) < rows || !(ids.as_ptr() as usize).is_multiple_of(16)
        || [pools, ends, counts].iter().any(|x| x.len() / 4 < rows)
    {
        return Err(Error::Invalid("invalid QSA expansion extents".into()));
    }
    unsafe {
        inkwell_qwen4_qsa_expand_rows(
            top.as_const_ptr().cast(), pools.as_const_ptr().cast(), ends.as_const_ptr().cast(),
            ids.as_ptr().cast(), counts.as_ptr().cast(), dim(ctx, "rows", rows)?, stream.raw(),
        );
    }
    check(ctx)
}
