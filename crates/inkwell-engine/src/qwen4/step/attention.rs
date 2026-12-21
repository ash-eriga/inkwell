use super::{Ctx, Result, need, exl3_proj, Error, k, sys, glue, select_batch, ATTN_ONLINE, d2h_f32, idx_rmsnorm, idx_rmsnorm_into, h2d_f32, flush_pool, select_cells};

/// The full-attention half's input projections (static segment tail):
/// `q`/`k`/`v` and the indexer's `qk` projection.
///
/// # Errors
/// Any kernel failure surfaces as [`Error`].
pub(super) fn attn_proj(ctx: &mut Ctx<'_>, l: &crate::qwen4::weights::LayerW, rows: usize) -> Result<()> {
    let q_proj = need(&l.q_proj, "q_proj")?;
    let k_proj = need(&l.k_proj, "k_proj")?;
    let v_proj = need(&l.v_proj, "v_proj")?;
    let idx_qk = need(&l.idx_qk, "index_qk_proj")?;

    let mixed = ctx.scratch.all("mixed");
    let qfull = ctx.scratch.all("qfull");
    let kk = ctx.scratch.all("kk");
    let vv = ctx.scratch.all("vv");
    let idx = ctx.scratch.all("idx");
    let xh = ctx.scratch.all("xh");
    let t_wide = ctx.scratch.all("t_wide");
    let t1 = ctx.scratch.all("t1");
    let t_idx = ctx.scratch.all("t_idx");

    exl3_proj(q_proj, &mixed, &xh, &t_wide, &qfull, rows, ctx.scratch.w_q8(), ctx.compute)?;
    exl3_proj(k_proj, &mixed, &xh, &t1, &kk, rows, ctx.scratch.w_q8(), ctx.compute)?;
    exl3_proj(v_proj, &mixed, &xh, &t1, &vv, rows, ctx.scratch.w_q8(), ctx.compute)?;
    exl3_proj(idx_qk, &mixed, &xh, &t_idx, &idx, rows, ctx.scratch.w_q8(), ctx.compute)
}

/// The full-attention half's per-row pipeline: the indexer D2H, then per-row
/// prep, KV append, indexer bookkeeping, selection and attend. The output
/// projection runs in the caller's next static segment.
///
/// The indexer's pooled keys are quantized on the host (the `Q8_0` block math
/// is host-exact by construction, and the device scores read that store), so
/// this half is the one place a pass stops for the compute stream.
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "one per-row attention pipeline; `idx_qn`/`idx_kn` are the checkpoint's norm names"
)]
pub(super) fn full_attn_rows(
    ctx: &mut Ctx<'_>,
    plan: &mut crate::qwen4::Plan,
    l: &crate::qwen4::weights::LayerW,
    il: u32,
    rows: usize,
    pos0: usize,
    mut marks: Option<&mut crate::qwen4::state::RowMarks>,
) -> Result<()> {
    let q_norm = need(&l.q_norm, "q_norm")?;
    let k_norm = need(&l.k_norm, "k_norm")?;
    let idx_qn = l
        .idx_qn_host
        .as_ref()
        .ok_or_else(|| Error::Invalid("attention layer without indexer q norm".to_owned()))?;
    let idx_kn = l
        .idx_kn_host
        .as_ref()
        .ok_or_else(|| Error::Invalid("attention layer without indexer k norm".to_owned()))?;

    let qfull = ctx.scratch.all("qfull");
    let kk = ctx.scratch.all("kk");
    let vv = ctx.scratch.all("vv");
    let idx = ctx.scratch.all("idx");
    let q = ctx.scratch.all("q");
    let gsig = ctx.scratch.all("gsig");
    let attn_out = ctx.scratch.all("attn_out");

    let freq = plan.freq;
    let bt = plan.bt;
    let attn_scr = plan.attn_scr;
    let ids_identity = plan.ids_identity;
    let qsa_scores = plan.qsa_scores;
    let qsa_top = plan.qsa_top;

    let batched = rows > 1 && marks.is_none();
    let kv_elems = k::N_HEAD_KV * k::HEAD_DIM;
    let q_elems = k::N_HEAD * k::HEAD_DIM;
    if batched {
        let counts = ctx.scratch.all("attn_counts").range(0, rows * 4);
        sys::memset_async(counts.as_ptr().cast(), 0xff, counts.len(), ctx.compute.raw())?;
        k::attn_qk_prep_rows(
            &qfull, &q_norm.w, &kk, &k_norm.w, &q, &kk, &gsig, &freq, pos0, rows,
            k::N_HEAD, k::N_HEAD_KV, k::HEAD_DIM, k::N_ROT, ctx.w.config.rms_eps,
            k::QkPitches { q_full: 2 * q_elems, k_raw: kv_elems, q: q_elems,
                k: kv_elems, gate_sig: q_elems }, ctx.compute,
        )?;
        let layer = plan.attn[il as usize].as_mut()
            .ok_or_else(|| Error::Invalid("plan missing the layer's attention".into()))?;
        let cell_b = 4 * kv_elems;
        if layer.kv_ram.is_none() {
            glue::kv_pack_f16(&layer.kv.range(pos0 * cell_b, rows * cell_b), &kk, &vv,
            k::N_HEAD_KV, k::HEAD_DIM, rows, kv_elems, kv_elems, ctx.ring, ctx.compute)?;
        }
        let idx_q = ctx.scratch.all("idx_q");
        let qn = need(&l.idx_q_norm, "idx_q_norm")?;
        let kn = need(&l.idx_k_norm, "idx_k_norm")?;
        let carry = layer.acc_n;
        let end = layer.cells + rows;
        let pool_bytes = (carry + rows) / 4 * crate::qwen4::state::QSA_ROW;
        if !layer.acc_on_device && carry != 0 {
            let bytes: Vec<_> = layer.acc.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut block = ctx.ring.alloc(bytes.len())?;
            block.as_mut_slice()[..bytes.len()].copy_from_slice(&bytes);
            sys::memcpy_async(layer.acc_dev.as_ptr().cast(), block.ptr().cast(), bytes.len(),
                sys::MEMCPY_H2D, ctx.compute.raw())?;
        }
        k::qsa_indexer_prep(
            &idx, &qn.w, &kn.w, &idx_q, &layer.acc_dev,
            &layer.qsa.range(layer.pools * crate::qwen4::state::QSA_ROW, pool_bytes),
            rows, carry, ctx.compute,
        )?;
        let dense = crate::qwen4::state::QSA_DENSE_CELLS.saturating_sub(layer.cells).min(rows);
        let max_pools = end / 4;
        let batch = (ctx.scratch.all("attn_batch").len()
            / (4 * (max_pools + crate::qwen4::state::QSA_TOP_POOLS + 2))).clamp(1, 32);
        for first in (dense..rows).step_by(batch) {
            let n = (rows - first).min(batch);
            let stride = k::IDX_N_HEAD * k::IDX_DIM * 4;
            select_batch(ctx, layer, first, layer.cells + first + 1, n,
                &idx_q.range(first * stride, n * stride))?;
        }
        layer.cells = end;
        layer.pools = end / 4;
        layer.acc_n = end % 4;
        layer.acc_on_device = true;
        let counts_dev = ctx.scratch.all("attn_counts");
        let ids = ctx.scratch.all("sel_ids");
        if let (Some(work), Some(ram)) = (&plan.kv_ram_work, &mut layer.kv_ram) {
            if rows > crate::qwen4::MAX_ROWS
                && work.attend_identity(ram, &layer.kv, pos0, rows, dense, &kk, &vv,
                    &q, &gsig, &attn_out, &ids, &counts_dev, &ctx.scratch.all("attn_batch"),
                    crate::qwen4::kv_ram::Attention::Online, ctx.ring, ctx.compute)?
            {
                return Ok(());
            }
            let sparse = rows - dense;
            let (counts, selected) = super::transfer::d2h_selection(
                &counts_dev, &ids, dense, sparse, ctx.ring, ctx.compute)?;
            let cells = (0..rows).map(|r| {
                if r < dense {
                    let end = i32::try_from(pos0 + r + 1).map_err(|_| Error::Invalid("attention position exceeds i32".into()))?;
                    return Ok((0..end).collect());
                }
                let n = usize::try_from(counts[r - dense]).ok().filter(|&n| n <= crate::qwen4::kv_ram::STRIDE)
                    .ok_or_else(|| Error::Invalid("invalid NVFP4 QSA count".into()))?;
                let at = (r - dense) * crate::qwen4::kv_ram::STRIDE;
                Ok(selected[at..at + n].to_vec())
            }).collect::<Result<Vec<_>>>()?;
            return work.attend(ram, &layer.kv, pos0, &kk, &vv, &q, &gsig, &attn_out,
                &ctx.scratch.all("attn_batch"), &cells, if rows > crate::qwen4::MAX_ROWS { crate::qwen4::kv_ram::Attention::Online } else { crate::qwen4::kv_ram::Attention::Split }, ctx.ring, ctx.compute);
        }
        if rows >= 16 && *ATTN_ONLINE.get_or_init(|| {
            inkwell_core::runtime_config::startup_var("INKWELL_Q4_ATTN_ONLINE_PF").as_deref() != Ok("0")
        }) {
            return k::attn_online_fp16_rows(
                &layer.kv, &ids, &counts_dev, &q, &gsig, &attn_out, pos0, rows, ctx.compute,
            );
        }
        let scratch = ctx.scratch.all("attn_batch");
        let q_bytes = q_elems * 4;
        let split_cap = if rows >= 16 {
            static SPLITS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *SPLITS.get_or_init(|| match inkwell_core::runtime_config::startup_var("INKWELL_Q4_ATTN_PF_SPLITS").as_deref() {
                Ok("4") => 4,
                Ok("8") => 8,
                _ => 32,
            })
        } else {
            32
        };
        for r in (0..rows).step_by(8) {
            let n = (rows - r).min(8);
            k::attn_fp16_rows(&layer.kv, &ids.range(r * 2056 * 4, n * 2056 * 4),
                &counts_dev.range(r * 4, n * 4), &q.range(r * q_bytes, n * q_bytes),
                &gsig.range(r * q_bytes, n * q_bytes), &attn_out.range(r * q_bytes, n * q_bytes),
                &scratch, pos0 + r, n, split_cap, ctx.compute)?;
        }
        return Ok(());
    }

    if rows > 1 {
        k::attn_qk_prep_rows(
            &qfull, &q_norm.w, &kk, &k_norm.w, &q, &kk, &gsig, &freq, pos0, rows,
            k::N_HEAD, k::N_HEAD_KV, k::HEAD_DIM, k::N_ROT, ctx.w.config.rms_eps,
            k::QkPitches { q_full: 2 * q_elems, k_raw: kv_elems, q: q_elems,
                k: kv_elems, gate_sig: q_elems }, ctx.compute,
        )?;
        let layer = plan.attn[il as usize].as_ref()
            .ok_or_else(|| Error::Invalid("plan missing the layer's attention".into()))?;
        let cell_b = 4 * kv_elems;
        if layer.kv_ram.is_none() {
            glue::kv_pack_f16(&layer.kv.range(pos0 * cell_b, rows * cell_b), &kk, &vv,
                k::N_HEAD_KV, k::HEAD_DIM, rows, kv_elems, kv_elems, ctx.ring, ctx.compute)?;
        }
    }
    let layer = plan.attn[il as usize].as_mut()
        .ok_or_else(|| Error::Invalid("plan missing the layer's attention".into()))?;
    // Dense decode stays entirely on GPU: run qsa_indexer_prep per row with
    // acc_snaps[r] rollback points, avoiding the d2h_f32 sync on all 10 layers.
    if layer.cells + rows <= crate::qwen4::state::QSA_DENSE_CELLS {
        let qn = need(&l.idx_q_norm, "idx_q_norm")?;
        let kn = need(&l.idx_k_norm, "idx_k_norm")?;
        if rows == 1 {
            k::attn_qk_prep(
                &qfull, &q_norm.w, &kk, &k_norm.w, &q, &kk, &gsig, &freq, pos0,
                k::N_HEAD, k::N_HEAD_KV, k::HEAD_DIM, k::N_ROT, ctx.w.config.rms_eps, ctx.compute,
            )?;
            let cell_b = 4 * kv_elems;
            if layer.kv_ram.is_none() {
                glue::kv_pack_f16(&layer.kv.range(pos0 * cell_b, cell_b), &kk, &vv,
                    k::N_HEAD_KV, k::HEAD_DIM, 1, kv_elems, kv_elems, ctx.ring, ctx.compute)?;
            }
        }
        if !layer.acc_on_device {
            if layer.acc_n != 0 {
                h2d_f32(&layer.acc_dev, &layer.acc, ctx.ring, ctx.compute)?;
            } else {
                sys::memset_async(layer.acc_dev.as_ptr().cast(), 0, k::IDX_DIM * 4, ctx.compute.raw())?;
            }
            layer.acc_on_device = true;
        }
        let iq_w = k::IDX_N_HEAD * k::IDX_DIM * 4;
        for r in 0..rows {
            let carry = layer.acc_n;
            let pool_bytes = (carry + 1) / 4 * crate::qwen4::state::QSA_ROW;
            k::qsa_indexer_prep(
                &idx.range(r * 640 * 4, 640 * 4),
                &qn.w,
                &kn.w,
                &ctx.scratch.all("idx_q").range(r * iq_w, iq_w),
                &layer.acc_dev,
                &layer.qsa.range(layer.pools * crate::qwen4::state::QSA_ROW, pool_bytes),
                1,
                carry,
                ctx.compute,
            )?;
            if let Some(snap) = layer.acc_snaps.get(r) {
                k::conv_copy(snap, &layer.acc_dev, k::IDX_DIM, ctx.compute)?;
            }
            layer.cells += 1;
            layer.pools = layer.cells / 4;
            layer.acc_n = layer.cells % 4;
            if let Some(marks) = marks.as_deref_mut() {
                marks.rows[r].push(layer.mark());
            }
        }
        if let (Some(work), Some(ram)) = (&plan.kv_ram_work, &mut layer.kv_ram) {
            let scratch = if rows == 1 { attn_scr } else { ctx.scratch.all("attn_batch") };
            let counts_dev = ctx.scratch.all("attn_counts");
            let ids = ctx.scratch.all("sel_ids");
            if work.attend_identity(ram, &layer.kv, pos0, rows, rows, &kk, &vv,
                &q, &gsig, &attn_out, &ids, &counts_dev, &scratch,
                crate::qwen4::kv_ram::Attention::Split, ctx.ring, ctx.compute)?
            {
                return Ok(());
            }
            let cells: Vec<Vec<i32>> = (0..rows).map(|r| {
                let end = i32::try_from(pos0 + r + 1).expect("attention cell fits i32");
                (0..end).collect()
            }).collect();
            return work.attend(ram, &layer.kv, pos0, &kk, &vv, &q, &gsig, &attn_out,
                &scratch, &cells, crate::qwen4::kv_ram::Attention::Split, ctx.ring, ctx.compute);
        }
        let attn_w = k::N_HEAD * k::HEAD_DIM * 4;
        for r in 0..rows {
            k::attn_fp16(
                &layer.kv, &bt, 1, &ids_identity, pos0 + r + 1, pos0 + r + 1,
                &q.range(r * attn_w, attn_w), &gsig.range(r * attn_w, attn_w),
                &attn_out.range(r * attn_w, attn_w),
                k::N_HEAD, k::N_HEAD_KV, k::HEAD_DIM, k::ATTN_SCALE, &attn_scr, ctx.compute,
            )?;
        }
        return Ok(());
    }
    let idx_h = d2h_f32(&idx, rows * 640, ctx.ring, ctx.compute)?;
    let layer = plan.attn[il as usize].as_mut()
        .ok_or_else(|| Error::Invalid("plan missing the layer's attention".into()))?;
    if layer.acc_on_device {
        if layer.acc_n == 0 {
            layer.acc.fill(0.0);
        } else {
            layer.acc = d2h_f32(&layer.acc_dev, k::IDX_DIM, ctx.ring, ctx.compute)?;
        }
        layer.acc_on_device = false;
    }

    let mut ram_cells = Vec::new();
    for r in 0..rows {
        let pos = pos0 + r;
        let layer = plan.attn[il as usize]
            .as_mut()
            .ok_or_else(|| Error::Invalid("plan missing the layer's attention".to_owned()))?;
        let qfull_r = qfull.range(r * 8192 * 4, 8192 * 4);
        let kkv = k::N_HEAD_KV * k::HEAD_DIM * 4;
        let kk_r = kk.range(r * kkv, kkv);
        let vv_r = vv.range(r * kkv, kkv);
        let attn_w = k::N_HEAD * k::HEAD_DIM * 4;
        let q_r = q.range(r * attn_w, attn_w);
        let gsig_r = gsig.range(r * attn_w, attn_w);
        let attn_r = attn_out.range(r * attn_w, attn_w);
        // sparse if this token's append takes the layer past the dense boundary
        let sparse = layer.cells + 1 > crate::qwen4::state::QSA_DENSE_CELLS;
        if rows == 1 {
            k::attn_qk_prep(
                &qfull_r,
                &q_norm.w,
                &kk_r,
                &k_norm.w,
                &q_r,
                &kk_r,
                &gsig_r,
                &freq,
                pos,
                k::N_HEAD,
                k::N_HEAD_KV,
                k::HEAD_DIM,
                k::N_ROT,
                ctx.w.config.rms_eps,
                ctx.compute,
            )?;
            // append the KV cell (flat fp16: one cell per position)
            let cell_b = 2 * k::N_HEAD_KV * k::HEAD_DIM * 2;
            if layer.kv_ram.is_none() {
                glue::kv_pack_f16(
                &layer.kv.range(pos * cell_b, cell_b),
                &kk_r,
                &vv_r,
                k::N_HEAD_KV,
                k::HEAD_DIM,
                1,
                k::N_HEAD_KV * k::HEAD_DIM,
                k::N_HEAD_KV * k::HEAD_DIM,
                ctx.ring,
                ctx.compute,
                )?;
            }
        }
        // indexer: norm the key on the host, accumulate, flush every 4th cell
        let row_at = r * 640;
        let key = idx_rmsnorm(&idx_h[row_at + 512..row_at + 640], idx_kn)?;
        if sparse {
            let mut qn = [0.0f32; k::IDX_N_HEAD * k::IDX_DIM];
            for h in 0..k::IDX_N_HEAD {
                idx_rmsnorm_into(
                    &idx_h[row_at + h * k::IDX_DIM..row_at + (h + 1) * k::IDX_DIM],
                    idx_qn,
                    &mut qn[h * k::IDX_DIM..(h + 1) * k::IDX_DIM],
                );
            }
            let iq_w = k::IDX_N_HEAD * k::IDX_DIM * 4;
            h2d_f32(
                &ctx.scratch.all("idx_q").range(r * iq_w, iq_w),
                &qn,
                ctx.ring,
                ctx.compute,
            )?;
        }
        for (a, v) in layer.acc.iter_mut().zip(&key) {
            *a += *v;
        }
        layer.acc_n += 1;
        layer.cells += 1;
        if layer.acc_n == crate::qwen4::state::QSA_POOL {
            flush_pool(ctx, layer)?;
        }
        if let Some(marks) = marks.as_deref_mut() {
            marks.rows[r].push(layer.mark());
        }
        // attend: dense over every cell below the boundary, the top-k
        // selection above it
        let select = layer.pools > crate::qwen4::state::QSA_TOP_POOLS;
        if layer.kv_ram.is_some() {
            let cells = if select {
                select_cells(ctx, layer, r, &qsa_scores, &qsa_top)?
            } else {
                let end = i32::try_from(layer.cells).map_err(|_| Error::Invalid("attention cell count exceeds i32".into()))?;
                (0..end).collect()
            };
            ram_cells.push(cells);
            continue;
        }
        let (ids, n_ids) = if select {
            let iq_w = k::IDX_N_HEAD * k::IDX_DIM * 4;
            let query = ctx.scratch.all("idx_q").range(r * iq_w, iq_w);
            select_batch(ctx, layer, r, layer.cells, 1, &query)?;
            (
                ctx.scratch.all("sel_ids").range(r * 2056 * 4, 2056 * 4),
                crate::qwen4::state::QSA_TOP_POOLS * crate::qwen4::state::QSA_POOL + layer.acc_n,
            )
        } else {
            (ids_identity, layer.cells)
        };
        k::attn_fp16(
            &layer.kv,
            &bt,
            1,
            &ids,
            n_ids,
            layer.cells,
            &q_r,
            &gsig_r,
            &attn_r,
            k::N_HEAD,
            k::N_HEAD_KV,
            k::HEAD_DIM,
            k::ATTN_SCALE,
            &attn_scr,
            ctx.compute,
        )?;
    }
    let layer = plan.attn[il as usize].as_mut().expect("validated attention layer");
    if let (Some(work), Some(ram)) = (&plan.kv_ram_work, &mut layer.kv_ram) {
        let scratch = if rows == 1 { attn_scr } else { ctx.scratch.all("attn_batch") };
        work.attend(ram, &layer.kv, pos0, &kk, &vv, &q, &gsig, &attn_out,
            &scratch, &ram_cells, crate::qwen4::kv_ram::Attention::Split, ctx.ring, ctx.compute)?;
    }
    Ok(())
}
