use super::{Ctx, DeviceSlice, Result, Error, k, d2h_i32};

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

pub(super) fn select_top_batch(
    ctx: &mut Ctx<'_>,
    layer: &crate::qwen4::state::AttnState,
    end0: usize,
    rows: usize,
    queries: &DeviceSlice,
    qsa_scores: &DeviceSlice,
    qsa_top: &DeviceSlice,
) -> Result<Vec<i32>> {
    const TOP: usize = crate::qwen4::state::QSA_TOP_POOLS;
    let max_pools = (end0 + rows - 1) / 4;
    let scratch = ctx.scratch.all("attn_batch");
    let score_bytes = rows * max_pools * 4;
    let top_bytes = rows * TOP * 4;
    let data_bytes = rows * 8;
    if rows == 1 && scratch.len() < data_bytes + score_bytes + top_bytes {
        let n_pool = end0 / 4;
        k::qsa_score_q8(&layer.qsa, queries, qsa_scores, n_pool, k::IDX_SCORE_SCALE, ctx.compute)?;
        k::qsa_topk(qsa_scores, n_pool, TOP.min(n_pool), qsa_top, ctx.compute)?;
        return d2h_i32(qsa_top, TOP.min(n_pool), ctx.ring, ctx.compute);
    }
    if score_bytes + top_bytes + data_bytes > scratch.len() {
        return Err(Error::Invalid("batched QSA scratch exhausted".into()));
    }
    let data = scratch.range(0, data_bytes);
    let scores = scratch.range(data_bytes, score_bytes);
    let ranked = scratch.range(data_bytes + score_bytes, top_bytes);
    let pools = data.range(0, rows * 4);
    let limits_dev = data.range(rows * 4, rows * 4);
    k::qsa_rows_metadata(&pools, &limits_dev, end0, rows, ctx.compute)?;
    // SAFETY: sparse rows have at least 512 completed pools; pools and limits_dev
    // are populated on this stream before qsa_rows reads them.
    unsafe {
        k::qsa_rows(&layer.qsa, queries, &pools, &scores, &ranked, rows, max_pools, ctx.compute)?;
    }
    d2h_i32(&ranked, rows * TOP, ctx.ring, ctx.compute)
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
