use super::{Ctx, DeviceSlice, Result, Error, k, d2h_i32};

/// Bytes one sparse row needs in `attn_batch`: its score row, its top-pool
/// row, and its pool-limit metadata.
fn sparse_row_bytes(max_pools: usize) -> usize {
    4 * (max_pools + crate::qwen4::state::QSA_TOP_POOLS + 2)
}

/// Sparse rows that fit in `scratch_bytes`, preserving the prefill batch cap.
fn sparse_batch_rows(scratch_bytes: usize, max_pools: usize) -> usize {
    (scratch_bytes / sparse_row_bytes(max_pools)).clamp(1, 32)
}

// The split-attention scratch is idle until selection for the whole chunk completes.
pub(super) fn select_batch(
    ctx: &mut Ctx<'_>, layer: &crate::qwen4::state::AttnState,
    first: usize, end0: usize, rows: usize, queries: &DeviceSlice,
) -> Result<()> {
    const TOP: usize = crate::qwen4::state::QSA_TOP_POOLS;
    const STRIDE: usize = 2056;
    if rows == 0 {
        return Ok(());
    }
    let max_pools = (end0 + rows - 1) / 4;
    let batch = sparse_batch_rows(ctx.scratch.all("attn_batch").len(), max_pools);
    if batch < rows {
        let stride = k::IDX_N_HEAD * k::IDX_DIM * 4;
        for off in (0..rows).step_by(batch) {
            let n = (rows - off).min(batch);
            select_batch(ctx, layer, first + off, end0 + off, n,
                &queries.range(off * stride, n * stride))?;
        }
        return Ok(());
    }
    let scratch = ctx.scratch.all("attn_batch");
    let score_bytes = rows * max_pools * 4;
    let top_bytes = rows * TOP * 4;
    let data_bytes = rows * 8;
    if rows * sparse_row_bytes(max_pools) > scratch.len() {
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
    if rows == 0 {
        return Ok(Vec::new());
    }
    let max_pools = (end0 + rows - 1) / 4;
    let scratch_len = ctx.scratch.all("attn_batch").len();
    if rows == 1 && scratch_len < sparse_row_bytes(max_pools) {
        let n_pool = end0 / 4;
        k::qsa_score_q8(&layer.qsa, queries, qsa_scores, n_pool, k::IDX_SCORE_SCALE, ctx.compute)?;
        k::qsa_topk(qsa_scores, n_pool, TOP.min(n_pool), qsa_top, ctx.compute)?;
        return d2h_i32(qsa_top, TOP.min(n_pool), ctx.ring, ctx.compute);
    }
    let batch = sparse_batch_rows(scratch_len, max_pools);
    if batch < rows {
        let stride = k::IDX_N_HEAD * k::IDX_DIM * 4;
        let mut top = Vec::with_capacity(rows * TOP);
        for off in (0..rows).step_by(batch) {
            let n = (rows - off).min(batch);
            top.extend(select_top_batch(ctx, layer, end0 + off, n,
                &queries.range(off * stride, n * stride), qsa_scores, qsa_top)?);
        }
        return Ok(top);
    }
    let scratch = ctx.scratch.all("attn_batch");
    let score_bytes = rows * max_pools * 4;
    let top_bytes = rows * TOP * 4;
    let data_bytes = rows * 8;
    if rows * sparse_row_bytes(max_pools) > scratch.len() {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::state::plane_specs;

    #[test]
    fn sparse_verify_rows_batch_to_decode_workspace() {
        let attn_batch_bytes = plane_specs(crate::qwen4::MAX_ROWS)
            .into_iter()
            .find(|(name, _, _)| *name == "attn_batch")
            .map(|(_, elems, eb)| elems * eb)
            .expect("attn_batch plane");
        assert_eq!(attn_batch_bytes, 2_641_920);

        // Five sparse verify rows ending at 600,000 cells.
        let rows = 5;
        let end0 = 599_996;
        let max_pools = (end0 + rows - 1) / 4;
        assert_eq!(max_pools, 150_000);
        let single_call = rows * sparse_row_bytes(max_pools);
        assert_eq!(single_call, 3_010_280);
        assert!(single_call > attn_batch_bytes);

        let batch = sparse_batch_rows(attn_batch_bytes, max_pools);
        assert_eq!(batch, 4);
        let mut start = 0;
        let mut chunks = Vec::new();
        while start < rows {
            let n = (rows - start).min(batch);
            let pools = (end0 + start + n - 1) / 4;
            let need = n * sparse_row_bytes(pools);
            assert!(need <= attn_batch_bytes, "chunk at row {start} needs {need} bytes");
            chunks.push((start, n));
            start += n;
        }
        assert_eq!(chunks, [(0, 4), (4, 1)]);
    }

    #[test]
    fn sparse_batch_rows_clamps_to_valid_range() {
        assert_eq!(sparse_batch_rows(0, 150_000), 1);
        assert_eq!(sparse_batch_rows(2_641_920, 767), 32);
        assert_eq!(sparse_batch_rows(602_056, 150_000), 1);
        assert_eq!(sparse_batch_rows(602_055, 150_000), 1);
        assert_eq!(sparse_batch_rows(602_056 * 2, 150_000), 2);
    }
}
