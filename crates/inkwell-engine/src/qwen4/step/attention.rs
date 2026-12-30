use super::{Ctx, Result, need, exl3_proj, Error, k, sys, glue, select_batch, select_top_batch, expand_cells, ATTN_ONLINE, h2d_f32};

/// Copy sparse QSA selection rows for the DFly2 tap out of the per-pass
/// scratch into the plan's persistent per-QSA-layer buffers.
#[expect(clippy::too_many_arguments, reason = "capture hook kept explicit at each selection site")]
fn capture_dfly_row(
    compute: &inkwell_cuda::stream::CudaStream,
    capture_abs: Option<usize>,
    capture_all: bool,
    il: u32,
    slot: Option<usize>,
    dst: Option<inkwell_cuda::arena::DeviceSlice>,
    mask: &std::cell::Cell<u32>,
    pos0: usize,
    rows: usize,
    ids: &inkwell_cuda::arena::DeviceSlice,
) -> Result<()> {
    let (Some(q), Some(dst)) = (slot, dst) else { return Ok(()) };
    if capture_all {
        for row in 0..rows {
            let end = pos0 + row + 1;
            if end <= crate::qwen4::dfly2::QSA_DENSE || row >= crate::qwen4::MAX_ROWS {
                continue;
            }
            let n_ids = crate::qwen4::state::QSA_TOP_POOLS * crate::qwen4::state::QSA_POOL
                + end % crate::qwen4::state::QSA_POOL;
            let src = ids.range(row * 2056 * 4, n_ids * 4);
            let d = dst.range(row * 2056 * 4, n_ids * 4);
            k::conv_copy(&d, &src, n_ids, compute)?;
            mask.set(mask.get() | (1u32 << q));
        }
        return Ok(());
    }
    let Some(abs) = capture_abs else { return Ok(()) };
    if abs < pos0 || abs >= pos0.saturating_add(rows) {
        return Ok(());
    }
    let end = abs + 1;
    if end <= crate::qwen4::dfly2::QSA_DENSE {
        return Ok(());
    }
    let n_ids = crate::qwen4::state::QSA_TOP_POOLS * crate::qwen4::state::QSA_POOL
        + end % crate::qwen4::state::QSA_POOL;
    let row = abs - pos0;
    let target_slot = crate::qwen4::MAX_ROWS;
    let src = ids.range(row * 2056 * 4, n_ids * 4);
    let d = dst.range(target_slot * 2056 * 4, n_ids * 4);
    k::conv_copy(&d, &src, n_ids, compute)?;
    mask.set(mask.get() | (1u32 << q));
    let _ = il;
    Ok(())
}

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

    exl3_proj(q_proj, &mixed, &xh, &t_wide, &qfull, rows, ctx.scratch.w_q8(), ctx.sm_count, ctx.compute)?;
    exl3_proj(k_proj, &mixed, &xh, &t1, &kk, rows, ctx.scratch.w_q8(), ctx.sm_count, ctx.compute)?;
    exl3_proj(v_proj, &mixed, &xh, &t1, &vv, rows, ctx.scratch.w_q8(), ctx.sm_count, ctx.compute)?;
    exl3_proj(idx_qk, &mixed, &xh, &t_idx, &idx, rows, ctx.scratch.w_q8(), ctx.sm_count, ctx.compute)
}

/// The full-attention half's per-row pipeline: the indexer D2H, then per-row
/// prep, KV append, indexer bookkeeping, selection and attend. The output
/// projection runs in the caller's next static segment.
///
/// The indexer's pooled keys are quantized on the host (the `Q8_0` block math
/// is host-exact by construction, and the device scores read that store), so
/// this half is the one place a pass stops for the compute stream.
pub(super) fn full_attn_rows(
    ctx: &mut Ctx<'_>,
    plan: &mut crate::qwen4::Plan,
    l: &crate::qwen4::weights::LayerW,
    il: u32,
    rows: usize,
    pos0: usize,
    marks: Option<&mut crate::qwen4::state::RowMarks>,
) -> Result<()> {
    full_attn_rows_in_slab(ctx, plan, l, il, rows, pos0, marks, None)
}

#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "one per-row attention pipeline shared by flat and rotating KV slabs"
)]
pub(super) fn full_attn_rows_in_slab(
    ctx: &mut Ctx<'_>,
    plan: &mut crate::qwen4::Plan,
    l: &crate::qwen4::weights::LayerW,
    il: u32,
    rows: usize,
    pos0: usize,
    mut marks: Option<&mut crate::qwen4::state::RowMarks>,
    rotating_slab: Option<inkwell_cuda::arena::DeviceSlice>,
) -> Result<()> {
    let q_norm = need(&l.q_norm, "q_norm")?;
    let k_norm = need(&l.k_norm, "k_norm")?;
    let _ = (
        l.idx_qn_host.as_ref().ok_or_else(|| Error::Invalid("attention layer without indexer q norm".to_owned()))?,
        l.idx_kn_host.as_ref().ok_or_else(|| Error::Invalid("attention layer without indexer k norm".to_owned()))?,
    );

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
    let dfly_capture_abs = plan.dfly_capture_abs;
    let dfly_capture_all = plan.dfly_capture_all;
    let dfly_capture_slot = crate::qwen4::dfly2::QSA_LAYERS
        .iter()
        .position(|&l| l == il as usize);
    let dfly_capture_dst = dfly_capture_slot.map(|q| plan.dfly_sel[q]);
    let dfly_mask = &plan.dfly_sel_mask;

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
        let sparse = rows - dense;
        if sparse > 0 {
            let stride = k::IDX_N_HEAD * k::IDX_DIM * 4;
            let ids_plane = ctx.scratch.all("sel_ids");
            select_batch(ctx, layer, dense, layer.cells + dense + 1, sparse,
                &idx_q.range(dense * stride, sparse * stride))?;
            capture_dfly_row(ctx.compute, dfly_capture_abs, dfly_capture_all, il,
                dfly_capture_slot, dfly_capture_dst, dfly_mask, pos0, rows, &ids_plane)?;
        }
        layer.cells = end;
        layer.pools = end / 4;
        layer.acc_n = end % 4;
        layer.acc_on_device = true;
        let counts_dev = ctx.scratch.all("attn_counts");
        let ids = ctx.scratch.all("sel_ids");
        if let (Some(work), Some(ram)) = (&plan.kv_ram_work, &mut layer.kv_ram) {
            if let Some(rot_slab) = rotating_slab.filter(|_| rows > crate::qwen4::MAX_ROWS) {
                return work.attend_rotating(
                    ram, &rot_slab, pos0, rows, dense, &kk, &vv, &q, &gsig, &attn_out,
                    &ids, &counts_dev, &ctx.scratch.all("attn_batch"),
                    crate::qwen4::kv_ram::Attention::Online, ctx.ring, ctx.compute,
                );
            }
            if rows > crate::qwen4::MAX_ROWS
                && work.attend_identity(ram, &layer.kv, pos0, rows, dense, &kk, &vv,
                    &q, &gsig, &attn_out, &ids, &counts_dev, &ctx.scratch.all("attn_batch"),
                    crate::qwen4::kv_ram::Attention::Online, ctx.ring, ctx.compute)?
            {
                return Ok(());
            }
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
            let attn_mode = if rows > crate::qwen4::MAX_ROWS {
                crate::qwen4::kv_ram::Attention::Online
            } else {
                crate::qwen4::kv_ram::Attention::Split
            };
            let compact = &mut plan.dfly_compact;
            let wave_cap = dfly_capture_slot
                .filter(|_| compact.is_allocated() && (dfly_capture_all || dfly_capture_abs.is_some()))
                .map(|q_idx| crate::qwen4::dfly2::WaveCapture {
                    q_idx, abs_target: dfly_capture_abs, capture_all: dfly_capture_all, tap: compact,
                });
            return work.attend(ram, &layer.kv, pos0, &kk, &vv, &q, &gsig, &attn_out,
                &ctx.scratch.all("attn_batch"), &cells, attn_mode, wave_cap, ctx.ring, ctx.compute);
        }
        if rows >= 16 && *ATTN_ONLINE.get_or_init(|| {
            inkwell_core::runtime_config::startup_var("INKWELL_Q4_ATTN_ONLINE_PF").as_deref() != Ok("0")
        }) {
            if inkwell_core::runtime_config::RuntimeConfig::global()?.qwen4().attn_dp4a {
                return k::attn_dp4a_fp16_rows(
                    &layer.kv, &ids, &counts_dev, &q, &gsig, &attn_out, pos0, dense, rows, ctx.compute,
                );
            }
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
    // Decode stays GPU-resident for both dense and sparse positions: run
    // qsa_indexer_prep per row with acc_snaps[r] rollback points, avoiding
    // d2h_f32 / host rmsnorm / per-row h2d_f32 syncs across all 10 layers.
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
    if layer.acc_snaps.len() >= rows {
        let carry = layer.acc_n;
        let pool_bytes = (carry + rows) / 4 * crate::qwen4::state::QSA_ROW;
        k::qsa_indexer_prep_snaps(
            &idx,
            &qn.w,
            &kn.w,
            &ctx.scratch.all("idx_q"),
            &layer.acc_dev,
            &layer.qsa.range(layer.pools * crate::qwen4::state::QSA_ROW, pool_bytes),
            &layer.acc_snaps,
            rows,
            carry,
            ctx.compute,
        )?;
        for r in 0..rows {
            layer.cells += 1;
            layer.pools = layer.cells / 4;
            layer.acc_n = layer.cells % 4;
            if let Some(marks) = marks.as_deref_mut() {
                marks.rows[r].push(layer.mark());
            }
        }
    } else {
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
    }
    let dense = (crate::qwen4::state::QSA_TOP_POOLS * crate::qwen4::state::QSA_POOL + 3)
        .saturating_sub(pos0)
        .min(rows);
    let sparse = rows - dense;
    if let (Some(work), Some(ram)) = (&plan.kv_ram_work, layer.kv_ram.as_ref()) {
        let scratch = if rows == 1 { attn_scr } else { ctx.scratch.all("attn_batch") };
        if work.can_attend_identity(ram, pos0, rows) {
            if sparse > 0 {
                let queries = ctx.scratch.all("idx_q").range(dense * iq_w, sparse * iq_w);
                select_batch(ctx, layer, dense, pos0 + dense + 1, sparse, &queries)?;
                let ids_plane = ctx.scratch.all("sel_ids");
                capture_dfly_row(ctx.compute, dfly_capture_abs, dfly_capture_all, il,
                    dfly_capture_slot, dfly_capture_dst, dfly_mask, pos0, rows, &ids_plane)?;
            }
            let counts_dev = ctx.scratch.all("attn_counts");
            let ids = ctx.scratch.all("sel_ids");
            let ram = layer.kv_ram.as_mut().expect("checked kv_ram");
            let ok = work.attend_identity(
                ram, &layer.kv, pos0, rows, dense, &kk, &vv, &q, &gsig, &attn_out,
                &ids, &counts_dev, &scratch, crate::qwen4::kv_ram::Attention::Split,
                ctx.ring, ctx.compute,
            )?;
            debug_assert!(ok);
            return Ok(());
        }
        let mut ram_cells = Vec::with_capacity(rows);
        for r in 0..dense {
            let end = i32::try_from(pos0 + r + 1).map_err(|_| Error::Invalid("attention cell count exceeds i32".into()))?;
            ram_cells.push((0..end).collect());
        }
        if sparse > 0 {
            let queries = ctx.scratch.all("idx_q").range(dense * iq_w, sparse * iq_w);
            let top = select_top_batch(ctx, layer, pos0 + dense + 1, sparse, &queries, &qsa_scores, &qsa_top)?;
            let top_k = crate::qwen4::state::QSA_TOP_POOLS;
            for i in 0..sparse {
                let end_r = pos0 + dense + i + 1;
                ram_cells.push(expand_cells(
                    top[i * top_k..(i + 1) * top_k].iter().copied(),
                    end_r / crate::qwen4::state::QSA_POOL,
                    end_r,
                )?);
            }
        }
        let ram = layer.kv_ram.as_mut().expect("checked kv_ram");
        let compact = &mut plan.dfly_compact;
        let wave_cap = dfly_capture_slot
            .filter(|_| compact.is_allocated() && (dfly_capture_all || dfly_capture_abs.is_some()))
            .map(|q_idx| crate::qwen4::dfly2::WaveCapture {
                q_idx, abs_target: dfly_capture_abs, capture_all: dfly_capture_all, tap: compact,
            });
        return work.attend(
            ram, &layer.kv, pos0, &kk, &vv, &q, &gsig, &attn_out, &scratch, &ram_cells,
            crate::qwen4::kv_ram::Attention::Split, wave_cap, ctx.ring, ctx.compute,
        );
    }
    if sparse > 0 {
        let queries = ctx.scratch.all("idx_q").range(dense * iq_w, sparse * iq_w);
        select_batch(ctx, layer, dense, pos0 + dense + 1, sparse, &queries)?;
        let ids_plane = ctx.scratch.all("sel_ids");
        capture_dfly_row(ctx.compute, dfly_capture_abs, dfly_capture_all, il,
            dfly_capture_slot, dfly_capture_dst, dfly_mask, pos0, rows, &ids_plane)?;
    }
    let attn_w = k::N_HEAD * k::HEAD_DIM * 4;
    let sel_ids = ctx.scratch.all("sel_ids");
    for r in 0..rows {
        let end_r = pos0 + r + 1;
        let (ids, n_ids) = if r < dense {
            (ids_identity, end_r)
        } else {
            (
                sel_ids.range(r * 2056 * 4, 2056 * 4),
                crate::qwen4::state::QSA_TOP_POOLS * crate::qwen4::state::QSA_POOL
                    + (end_r % crate::qwen4::state::QSA_POOL),
            )
        };
        k::attn_fp16(
            &layer.kv, &bt, 1, &ids, n_ids, end_r,
            &q.range(r * attn_w, attn_w), &gsig.range(r * attn_w, attn_w),
            &attn_out.range(r * attn_w, attn_w),
            k::N_HEAD, k::N_HEAD_KV, k::HEAD_DIM, k::ATTN_SCALE, &attn_scr, ctx.compute,
        )?;
    }
    Ok(())
}
