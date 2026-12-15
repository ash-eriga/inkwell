use super::{CudaStream, DeviceSlice, Error, Result, check, dim, inkwell_qwen4_qsa_scatter, inkwell_qwen4_qsa_score_q8, inkwell_qwen4_qsa_topk};

/// Indexer scores off the `Q8_0` index store: `scale * sum_h relu(q[h] . k_pool[p][h])`
/// for 4 heads of 128 dims. One pooled key is `4 * 34` bytes (`IDX_N_HEAD` `Q8_0`
/// blocks), so `idx` holds `n_pool * 136` bytes.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
pub fn qsa_score_q8(
    idx: &DeviceSlice,
    q: &DeviceSlice,
    score: &DeviceSlice,
    n_pool: usize,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_qsa_score_q8";
    let np = dim(ctx, "n_pool", n_pool)?;
    // SAFETY: live device buffers: `idx` holds n_pool key rows, `q` IDX_N_HEAD * 128.
    unsafe {
        inkwell_qwen4_qsa_score_q8(
            idx.as_const_ptr().cast(),
            q.as_f32(),
            score.as_f32(),
            np,
            scale,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Deterministic top-`n_top` of `n_pool` scores, entirely on the device: largest
/// first, ties to the lower pool index, non-finite last. The selection is a
/// radix select on the order-preserving bit key, so it does not depend on thread
/// scheduling.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
pub fn qsa_topk(
    scores: &DeviceSlice,
    n_pool: usize,
    n_top: usize,
    out: &DeviceSlice,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_qsa_topk";
    if n_top > n_pool {
        return Err(Error::Invalid(format!(
            "{ctx}: n_top {n_top} exceeds n_pool {n_pool}"
        )));
    }
    let np = dim(ctx, "n_pool", n_pool)?;
    let nt = dim(ctx, "n_top", n_top)?;
    // SAFETY: live device buffers of n_pool scores and n_top ids.
    unsafe {
        inkwell_qwen4_qsa_topk(scores.as_f32(), np, nt, out.as_ptr().cast(), stream.raw());
    }
    check(ctx)
}

/// Copy `n` compact `cell_bytes`-sized cells into the resident slab at
/// `slots[i]`: the new cells a `QSA` selection admitted since the last token, put
/// down in free-list order without a host gather.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
pub fn qsa_scatter(
    dst: &DeviceSlice,
    src: &DeviceSlice,
    slots: &DeviceSlice,
    n: usize,
    cell_bytes: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_qsa_scatter";
    let nn = dim(ctx, "n", n)?;
    let cb = dim(ctx, "cell_bytes", cell_bytes)?;
    // SAFETY: live device buffers; `slots` holds n i32 and the slab is large
    // enough for every slot.
    unsafe {
        inkwell_qwen4_qsa_scatter(
            dst.as_ptr().cast(),
            src.as_const_ptr().cast(),
            slots.as_const_ptr().cast(),
            nn,
            cb,
            stream.raw(),
        );
    }
    check(ctx)
}
