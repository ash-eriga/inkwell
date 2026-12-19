use super::{Ctx, DeviceSlice, Result, Error, k, q8_quantize, sys, d2h_i32};

// The split-attention scratch is idle until selection for the whole chunk completes.
pub(super) fn select_batch(
    ctx: &mut Ctx<'_>, layer: &crate::qwen4::state::AttnState,
    first: usize, end0: usize, rows: usize, queries: &DeviceSlice,
) -> Result<()> {
    const TOP: usize = crate::qwen4::state::QSA_TOP_POOLS;
    const STRIDE: usize = 2056;
    let max_pools = (end0 + rows - 1) / 4;
    let scratch = ctx.scratch.all("attn_batch");
    let score_bytes = rows * max_pools * 4;
    let top_bytes = rows * TOP * 4;
    let data_bytes = rows * 8;
    if score_bytes + top_bytes + data_bytes > scratch.len() {
        return Err(Error::Invalid("batched QSA scratch exhausted".into()));
    }
    let data = scratch.range(0, data_bytes);
    let scores = scratch.range(data_bytes, score_bytes);
    let ranked = scratch.range(data_bytes + score_bytes, top_bytes);
    let pools = data.range(0, rows * 4);
    let limits_dev = data.range(rows * 4, rows * 4);
    k::qsa_rows_metadata(&pools, &limits_dev, end0, rows, ctx.compute)?;
    let ids = ctx.scratch.all("sel_ids").range(first * STRIDE * 4, rows * STRIDE * 4);
    let counts = ctx.scratch.all("attn_counts").range(first * 4, rows * 4);
    // SAFETY: sparse rows have at least 512 completed pools; the captured
    // prefixes and limits_dev are generated on this stream. Top-k emits unique pool
    // IDs, and traversal flushes every four cells before recording the end.
    unsafe {
        k::qsa_rows(&layer.qsa, queries, &pools,
            &scores, &ranked, rows, max_pools, ctx.compute)?;
        k::qsa_expand_rows(&ranked, &pools, &limits_dev, &ids, &counts, rows, ctx.compute)
    }
}

/// Flush the pool being filled: quantize the mean of the accumulator into
/// the next 136-byte store row and upload it.
pub(super) fn flush_pool(ctx: &mut Ctx<'_>, layer: &mut crate::qwen4::state::AttnState) -> Result<()> {
    let mut mean = [0.0f32; k::IDX_DIM];
    #[expect(
        clippy::cast_precision_loss,
        reason = "the accumulator holds at most QSA_POOL (4) cells"
    )]
    let inv = 1.0 / layer.acc_n as f32;
    for (m, a) in mean.iter_mut().zip(&layer.acc) {
        *m = a * inv;
    }
    let mut row = [0u8; crate::qwen4::state::QSA_ROW];
    q8_quantize(&mean, &mut row);
    let at = layer.pools * crate::qwen4::state::QSA_ROW;
    let dst = layer.qsa.range(at, crate::qwen4::state::QSA_ROW);
    let mut block = ctx.ring.alloc(row.len())?;
    block.as_mut_slice()[..row.len()].copy_from_slice(&row);
    // The scorer runs on compute too. Keep the block in the pinned ring
    // until the next synchronized readback instead of draining per pool.
    sys::memcpy_async(
        dst.as_ptr().cast(),
        block.ptr().cast(),
        row.len(),
        sys::MEMCPY_H2D,
        ctx.compute.raw(),
    )?;
    layer.pools += 1;
    layer.acc.iter_mut().for_each(|v| *v = 0.0);
    layer.acc_n = 0;
    Ok(())
}

/// Score every pool with the indexer query, take the top pools, and expand
/// them to the attended cell list (ascending, tail cells included).
pub(super) fn select_cells(
    ctx: &mut Ctx<'_>,
    layer: &mut crate::qwen4::state::AttnState,
    r: usize,
    scores: &DeviceSlice,
    top_ids: &DeviceSlice,
) -> Result<Vec<i32>> {
    let n_top = crate::qwen4::state::QSA_TOP_POOLS.min(layer.pools);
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
    expand_cells(top, layer.pools, layer.cells)
}

pub(super) fn expand_cells(top: impl IntoIterator<Item = i32>, pools: usize, end: usize) -> Result<Vec<i32>> {
    // expand: each selected pool's four cells, then the incomplete tail
    let mut cells: Vec<i32> = Vec::with_capacity(crate::qwen4::state::QSA_TOP_POOLS * 4 + 4);
    for p in top {
        let p = usize::try_from(p).map_err(|_| Error::Invalid("pool id < 0".to_owned()))?;
        for c in 0..crate::qwen4::state::QSA_POOL {
            let cell = p * crate::qwen4::state::QSA_POOL + c;
            if cell < end {
                cells.push(i32::try_from(cell).unwrap_or(0));
            }
        }
    }
    for c in pools * crate::qwen4::state::QSA_POOL..end {
        cells.push(i32::try_from(c).unwrap_or(0));
    }
    Ok(cells)
}
