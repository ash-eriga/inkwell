//! Cross-tile pooled `MoE` prefill orchestration and decoupled `(B, T)` VRAM budget.
//!
//! Decouples the outer block size `B` (residual planes retained across all 40
//! layers so 1K/2K/4K match baseline layer-revisit counts) from the inner pool
//! group size `T` (tiles pooled together for `MoE` within one layer, `2..=4`).
//! Everything is carved strictly out of the spare tail inside the pre-reserved
//! prefill `storage` slice (omitting the unused single-tile `moe_dn` plane), so
//! zero extra VRAM is allocated beyond the Desktop 1024 MiB reserve.
//!
//! Per layer, for each balanced sub-group of up to `T` tiles inside the block:
//! - Stage 1a: run causal attention/`DeltaNet` + router + `read_route_ids` per
//!   tile and copy `mixed`, `li_inj`, `moe_w` into the pooled buffers.
//! - Stage 1b: resolve routed IDs once and eagerly stage H2D/SSD demand fills
//!   on `h2d` so transfers overlap the GPU shared-expert compute below.
//! - Stage 1c: run `ffn_shared` directly from `pooled_x` into `pooled_sh_y`.
//! - Stage 2: wait once on `h2d_ev` and run `dispatch_pooled` across all `T`
//!   tiles into `pooled_dn`.
//! - Stage 3: fold each tile's MoE + shared output back into its residual in
//!   deterministic tile order.

use inkwell_core::Result;
use inkwell_cuda::arena::DeviceSlice;
use inkwell_cuda::qwen4 as k;
use inkwell_cuda::sys;

use super::super::moe;
use super::super::prefix::Checkpoint;
use super::super::state::Scratch;
use super::super::step;
use super::super::Engine;
use super::{check_cancelled, chunk_history, drafter_window_end, warm_drafter};

/// Upper bound on tiles pooled into one cross-tile `MoE` group.
pub(super) const MAX_CROSS_TILES: usize = 4;

/// Byte offsets (relative to `spare`) for block size `B` and pool size `T`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CrossTileLayout {
    /// Residual planes retained across all 40 layers (tile 0 lives in `scratch`).
    pub block_tiles: usize,
    /// Max tiles pooled together for `MoE` within one layer (`2..=block_tiles`).
    pub pool_tiles: usize,
    pub tile_rows: usize,
    pub tile_res_bytes: usize,
    pub tile_x_bytes: usize,
    pub tile_inj_bytes: usize,
    pub tile_wt_bytes: usize,
    pub tile_dn_bytes: usize,
    /// Offset of `(block_tiles - 1)` extra residual planes.
    pub extra_res_off: usize,
    /// Contiguous `[pool_tiles * tile_rows][N_EMBD]` f32 `MoE` inputs (`mixed`).
    pub pooled_x_off: usize,
    /// Contiguous `[pool_tiles * tile_rows][N_EMBD]` f32 shared outputs (`sh_y`).
    pub pooled_sh_y_off: usize,
    /// Contiguous `[pool_tiles * tile_rows][HC_MULT]` f32 inject weights (`li_inj`).
    pub pooled_inj_off: usize,
    /// Contiguous `[pool_tiles * tile_rows][N_EXPERT_USE]` f32 router weights (`moe_w`).
    pub pooled_wt_off: usize,
    /// Contiguous `[pool_tiles * tile_rows * N_EXPERT_USE][N_EMBD]` f32 outputs (`dn`).
    pub pooled_dn_off: usize,
    /// Total bytes consumed from `spare`.
    pub total_bytes: usize,
}

impl CrossTileLayout {
    /// Choose `(block_tiles, pool_tiles)` inside `spare_bytes`: minimize total
    /// outer blocks (`total_tiles.div_ceil(B)`) first to avoid extra layer
    /// revisits, then maximize `pool_tiles` (`T >= 2`), then maximize `B`.
    #[must_use]
    pub(super) fn plan(
        spare_bytes: usize,
        alignment: usize,
        tile_rows: usize,
        total_tiles: usize,
        max_group: usize,
    ) -> Option<Self> {
        let upper = total_tiles.min(max_group).min(MAX_CROSS_TILES);
        if upper < 2 || tile_rows == 0 || alignment == 0 {
            return None;
        }
        let mut best: Option<(usize, Self)> = None;
        for pool_tiles in 2..=upper {
            let tile_res_bytes = tile_rows.checked_mul(k::HC_MULT * k::N_EMBD * 4)?;
            let probe = Self::for_bt(spare_bytes, alignment, tile_rows, pool_tiles, pool_tiles);
            let Some(min_lay) = probe else { continue };
            let extra_res_cap = (spare_bytes - (min_lay.total_bytes - (pool_tiles - 1) * tile_res_bytes))
                .checked_div(tile_res_bytes)?;
            let block_tiles = (1 + extra_res_cap).min(total_tiles);
            let Some(lay) = Self::for_bt(spare_bytes, alignment, tile_rows, block_tiles, pool_tiles) else {
                continue;
            };
            let blocks = total_tiles.div_ceil(block_tiles);
            let replace = match best {
                None => true,
                Some((best_blocks, best_lay)) => {
                    (blocks, std::cmp::Reverse(pool_tiles), std::cmp::Reverse(block_tiles))
                        < (best_blocks, std::cmp::Reverse(best_lay.pool_tiles), std::cmp::Reverse(best_lay.block_tiles))
                }
            };
            if replace {
                best = Some((blocks, lay));
            }
        }
        best.map(|(_, lay)| lay)
    }

    fn for_bt(
        spare_bytes: usize,
        alignment: usize,
        tile_rows: usize,
        block_tiles: usize,
        pool_tiles: usize,
    ) -> Option<Self> {
        if block_tiles < pool_tiles || pool_tiles < 2 {
            return None;
        }
        let align = |off: usize| off.checked_next_multiple_of(alignment);
        let tile_res_bytes = tile_rows.checked_mul(k::HC_MULT * k::N_EMBD * 4)?;
        let tile_x_bytes = tile_rows.checked_mul(k::N_EMBD * 4)?;
        let tile_inj_bytes = tile_rows.checked_mul(k::HC_MULT * 4)?;
        let tile_wt_bytes = tile_rows.checked_mul(k::N_EXPERT_USE * 4)?;
        let tile_dn_bytes = tile_rows.checked_mul(k::N_EXPERT_USE * k::N_EMBD * 4)?;

        let extra_res_off = 0usize;
        let off = extra_res_off.checked_add(tile_res_bytes.checked_mul(block_tiles - 1)?)?;
        let pooled_x_off = align(off)?;
        let off = pooled_x_off.checked_add(tile_x_bytes.checked_mul(pool_tiles)?)?;
        let pooled_sh_y_off = align(off)?;
        let off = pooled_sh_y_off.checked_add(tile_x_bytes.checked_mul(pool_tiles)?)?;
        let pooled_inj_off = align(off)?;
        let off = pooled_inj_off.checked_add(tile_inj_bytes.checked_mul(pool_tiles)?)?;
        let pooled_wt_off = align(off)?;
        let off = pooled_wt_off.checked_add(tile_wt_bytes.checked_mul(pool_tiles)?)?;
        let pooled_dn_off = align(off)?;
        let total_bytes = pooled_dn_off.checked_add(tile_dn_bytes.checked_mul(pool_tiles)?)?;

        (total_bytes <= spare_bytes).then_some(Self {
            block_tiles,
            pool_tiles,
            tile_rows,
            tile_res_bytes,
            tile_x_bytes,
            tile_inj_bytes,
            tile_wt_bytes,
            tile_dn_bytes,
            extra_res_off,
            pooled_x_off,
            pooled_sh_y_off,
            pooled_inj_off,
            pooled_wt_off,
            pooled_dn_off,
            total_bytes,
        })
    }
}

/// Partition `len` tiles into `ceil(len / max_group)` balanced sub-groups so
/// we avoid unnecessary 1-tile tails (e.g., `10` with `T=3` becomes `[3,3,2,2]`).
pub(super) fn balanced_group_ranges(len: usize, max_group: usize) -> Vec<std::ops::Range<usize>> {
    if len == 0 {
        return Vec::new();
    }
    if max_group <= 1 || len <= max_group {
        return vec![0..len];
    }
    let groups = len.div_ceil(max_group);
    let base = len / groups;
    let rem = len % groups;
    let mut out = Vec::with_capacity(groups);
    let mut start = 0;
    for g in 0..groups {
        let size = base + usize::from(g < rem);
        out.push(start..start + size);
        start += size;
    }
    out
}

/// Active VRAM slices carved from the spare tail inside `storage`.
pub(super) struct CrossTileBuffers {
    pub layout: CrossTileLayout,
    pub residuals: Vec<DeviceSlice>,
    pub pooled_x: DeviceSlice,
    pub pooled_sh_y: DeviceSlice,
    pub pooled_inj: DeviceSlice,
    pub pooled_w: DeviceSlice,
    pub pooled_dn: DeviceSlice,
}

impl CrossTileBuffers {
    pub(super) fn carve(
        first_res: DeviceSlice,
        spare: DeviceSlice,
        layout: CrossTileLayout,
    ) -> Self {
        debug_assert!(layout.total_bytes <= spare.len());
        let mut residuals = Vec::with_capacity(layout.block_tiles);
        residuals.push(first_res);
        for t in 0..layout.block_tiles - 1 {
            residuals.push(spare.range(
                layout.extra_res_off + t * layout.tile_res_bytes,
                layout.tile_res_bytes,
            ));
        }
        let p = layout.pool_tiles;
        let pooled_x = spare.range(layout.pooled_x_off, p * layout.tile_x_bytes);
        let pooled_sh_y = spare.range(layout.pooled_sh_y_off, p * layout.tile_x_bytes);
        let pooled_inj = spare.range(layout.pooled_inj_off, p * layout.tile_inj_bytes);
        let pooled_w = spare.range(layout.pooled_wt_off, p * layout.tile_wt_bytes);
        let pooled_dn = spare.range(layout.pooled_dn_off, p * layout.tile_dn_bytes);
        Self { layout, residuals, pooled_x, pooled_sh_y, pooled_inj, pooled_w, pooled_dn }
    }
}

fn d2d_copy(
    dst: &DeviceSlice,
    src: &DeviceSlice,
    bytes: usize,
    stream: &inkwell_cuda::stream::CudaStream,
) -> Result<()> {
    sys::memcpy_async(
        dst.as_ptr().cast(),
        src.as_const_ptr().cast(),
        bytes,
        sys::MEMCPY_D2D,
        stream.raw(),
    )
}

/// Run one multi-tile block of up to `block_tiles` tiles, pooling routed `MoE`
/// inside each balanced sub-group of up to `pool_tiles` tiles per layer.
#[expect(clippy::too_many_arguments, clippy::too_many_lines, reason = "mirrors run_tiled_block inputs plus pooled and rotating KV buffers")]
pub(super) fn run_block(
    e: &mut Engine,
    scratch: &mut Scratch,
    bufs: &CrossTileBuffers,
    tokens: &[u32],
    block: std::ops::Range<usize>,
    rotate_slab: Option<DeviceSlice>,
    mut capture: Option<(&mut Checkpoint, usize)>,
    cancelled: &dyn Fn() -> bool,
) -> Result<()> {
    let rows = e.prefill_rows;
    let pos0 = e.sess.tokens.len();
    let lay = bufs.layout;
    let chunks: Vec<(usize, usize)> = (block.start..block.end).step_by(rows).enumerate().collect();
    debug_assert!(chunks.len() <= lay.block_tiles);
    let groups = balanced_group_ranges(chunks.len(), lay.pool_tiles);

    for &(tile, i) in &chunks {
        check_cancelled(e, cancelled)?;
        let end = (i + rows).min(block.end);
        e.place_embeddings_into(&tokens[i..end], &bufs.residuals[tile])?;
        super::super::profile::prefill_event("embeddings", &e.gpu.streams.compute)?;
    }
    if let Some((slot, _)) = capture
        .as_mut()
        .filter(|(_, at)| (pos0 + block.start + 1..=pos0 + block.end).contains(at))
    {
        slot.begin_capture();
    }

    let scan = block.len() > rows;
    let mut tile_lens = Vec::with_capacity(lay.pool_tiles);
    let mut tile_ids: Vec<Vec<u32>> = Vec::with_capacity(lay.pool_tiles);
    let mut pooled_ids = Vec::with_capacity(lay.pool_tiles * rows * k::N_EXPERT_USE);

    for layer in 0..e.w.config.n_layer {
        if super::rotate::try_run_rotating_layer(
            e, scratch, &bufs.residuals, tokens, block.clone(), layer, rotate_slab,
            Some(bufs.pooled_dn.range(0, lay.tile_dn_bytes)),
            capture.as_mut(), cancelled,
        )? {
            continue;
        }
        let fused = moe::fused_enabled(&e.w.expert_geom[layer as usize]);

        for (g_idx, g_range) in groups.iter().enumerate() {
            let group = &chunks[g_range.clone()];
            tile_lens.clear();
            tile_ids.clear();
            pooled_ids.clear();
            let mut bank = e.plan.bank;
            let mut pf_slots: Vec<u32> = Vec::new();

            // Stage 1a: causal attention/DeltaNet + router + host route IDs.
            for (local_t, &(tile, i)) in group.iter().enumerate() {
                check_cancelled(e, cancelled)?;
                scratch.set_res(bufs.residuals[tile]);
                let chunk = &tokens[i..(i + rows).min(block.end)];
                let (history, start) = chunk_history(&e.sess.tokens, &tokens[..i]);
                let batch = step::LayerBatch {
                    layer,
                    rows: chunk.len(),
                    pos0: pos0 + i,
                    committed: &history[start..],
                    tokens: chunk,
                };
                let mode = step::LayerMode::Prefill { scan };
                let mut ctx = step::Ctx {
                    w: &e.w,
                    scratch,
                    ring: &mut e.ring,
                    compute: &e.gpu.streams.compute,
                    h2d: &e.gpu.streams.h2d,
                    h2d_ev: &e.h2d_ev,
                    h2d_evs: &e.h2d_evs,
                    fills: None,
                    sm_count: usize::try_from(e.gpu.info.sm_count).unwrap_or(10),
                };
                let (layer_bank, slots) = step::run_layer_pre_moe(
                    &mut ctx, &mut e.plan, &mut e.pager, &e.sources, &batch, None, None,
                    &mode, g_idx == 0 && local_t == 0,
                )?;
                if local_t == 0 {
                    bank = layer_bank;
                    pf_slots = slots;
                }
                let ids = moe::read_route_ids(
                    &ctx.scratch.all("moe_ids"), chunk.len(), k::N_EXPERT_USE, ctx.ring,
                    ctx.compute,
                )?;
                let x_bytes = chunk.len() * k::N_EMBD * 4;
                let inj_bytes = chunk.len() * k::HC_MULT * 4;
                let w_bytes = chunk.len() * k::N_EXPERT_USE * 4;
                d2d_copy(&bufs.pooled_x.range(local_t * lay.tile_x_bytes, x_bytes), &scratch.all("mixed"), x_bytes, &e.gpu.streams.compute)?;
                d2d_copy(&bufs.pooled_inj.range(local_t * lay.tile_inj_bytes, inj_bytes), &scratch.all("li_inj"), inj_bytes, &e.gpu.streams.compute)?;
                d2d_copy(&bufs.pooled_w.range(local_t * lay.tile_wt_bytes, w_bytes), &scratch.all("moe_w"), w_bytes, &e.gpu.streams.compute)?;

                if let Some((slot, _)) = capture.as_mut().filter(|(_, at)| pos0 + i + chunk.len() == *at) {
                    slot.capture_layer(e, layer as usize)?;
                }
                pooled_ids.extend_from_slice(&ids);
                tile_ids.push(ids);
                tile_lens.push(chunk.len());
            }

            // Stage 1b: resolve routed IDs once and eagerly stage H2D/SSD fills
            // BEFORE ffn_shared so transfers overlap GPU shared-expert compute.
            let mut pooled_route = None;
            let mut single_route = None;
            if fused && tile_lens.len() >= 2 {
                let mut route = moe::resolve_route(
                    &mut e.pager, layer, std::mem::take(&mut pooled_ids),
                    std::mem::take(&mut pf_slots), scan, &e.gpu.streams.compute,
                )?;
                if !route.fills.is_empty() {
                    let geom = &e.w.expert_geom[layer as usize];
                    moe::stage_fills(
                        &e.w, &e.sources, &bank, geom.total, geom, layer, &route.fills,
                        &mut e.ring, &e.gpu.streams.h2d, route.scan, None,
                    )
                    .inspect_err(|_| { let _ = e.gpu.streams.h2d.synchronize(); })?;
                    e.h2d_ev.record(&e.gpu.streams.h2d)?;
                    route.staged = true;
                }
                pooled_route = Some(route);
            } else if tile_lens.len() == 1 {
                let ids = tile_ids.pop().unwrap_or_default();
                let mut route = moe::resolve_route(
                    &mut e.pager, layer, ids, std::mem::take(&mut pf_slots), scan,
                    &e.gpu.streams.compute,
                )?;
                if !route.fills.is_empty() {
                    let geom = &e.w.expert_geom[layer as usize];
                    moe::stage_fills(
                        &e.w, &e.sources, &bank, geom.total, geom, layer, &route.fills,
                        &mut e.ring, &e.gpu.streams.h2d, route.scan, None,
                    )
                    .inspect_err(|_| { let _ = e.gpu.streams.h2d.synchronize(); })?;
                    e.h2d_ev.record(&e.gpu.streams.h2d)?;
                    route.staged = true;
                }
                single_route = Some(route);
            }

            // Stage 1c: shared expert directly on pooled buffers (overlaps h2d).
            for (local_t, &rows_t) in tile_lens.iter().enumerate() {
                let tile_x = bufs.pooled_x.range(local_t * lay.tile_x_bytes, rows_t * k::N_EMBD * 4);
                let tile_sh_y = bufs.pooled_sh_y.range(local_t * lay.tile_x_bytes, rows_t * k::N_EMBD * 4);
                let mut ctx = step::Ctx {
                    w: &e.w,
                    scratch,
                    ring: &mut e.ring,
                    compute: &e.gpu.streams.compute,
                    h2d: &e.gpu.streams.h2d,
                    h2d_ev: &e.h2d_ev,
                    h2d_evs: &e.h2d_evs,
                    fills: None,
                    sm_count: usize::try_from(e.gpu.info.sm_count).unwrap_or(10),
                };
                step::run_layer_shared_io(&mut ctx, &mut e.plan, layer, rows_t, false, &tile_x, &tile_sh_y)?;
            }

            // Stage 2: wait on h2d_ev and execute pooled (or fallback) MoE.
            let geom = &e.w.expert_geom[layer as usize];
            if let Some(route) = pooled_route {
                moe::dispatch_pooled(
                    &e.w, &e.sources, &bank, layer, geom, &route,
                    &bufs.pooled_x, &bufs.pooled_dn, &tile_lens, lay.tile_rows, k::N_EXPERT_USE,
                    &mut e.ring, &e.gpu.streams.h2d, &e.gpu.streams.compute, &e.h2d_ev, scratch,
                )
                .inspect_err(|_| { let _ = e.gpu.streams.h2d.synchronize(); })?;
            } else if let Some(route) = single_route {
                let rows_t = tile_lens[0];
                let tile_x = bufs.pooled_x.range(0, rows_t * k::N_EMBD * 4);
                let tile_dn = bufs.pooled_dn.range(0, rows_t * k::N_EXPERT_USE * k::N_EMBD * 4);
                moe::experts_forward(
                    &route, &e.sources, &e.w, &bank, layer, geom, &tile_x, &tile_dn,
                    rows_t, k::N_EXPERT_USE, &mut e.ring, &e.gpu.streams.h2d,
                    &e.gpu.streams.compute, &e.h2d_ev, &e.h2d_evs, scratch,
                )
                .inspect_err(|_| { let _ = e.gpu.streams.h2d.synchronize(); })?;
            } else {
                for (local_t, ids) in tile_ids.drain(..).enumerate() {
                    let rows_t = tile_lens[local_t];
                    let route = moe::resolve_route(
                        &mut e.pager, layer, ids,
                        if local_t == 0 { std::mem::take(&mut pf_slots) } else { Vec::new() },
                        scan, &e.gpu.streams.compute,
                    )?;
                    let tile_x = bufs.pooled_x.range(local_t * lay.tile_x_bytes, rows_t * k::N_EMBD * 4);
                    let tile_dn = bufs.pooled_dn.range(local_t * lay.tile_dn_bytes, rows_t * k::N_EXPERT_USE * k::N_EMBD * 4);
                    moe::experts_forward(
                        &route, &e.sources, &e.w, &bank, layer, geom, &tile_x, &tile_dn,
                        rows_t, k::N_EXPERT_USE, &mut e.ring, &e.gpu.streams.h2d,
                        &e.gpu.streams.compute, &e.h2d_ev, &e.h2d_evs, scratch,
                    )
                    .inspect_err(|_| { let _ = e.gpu.streams.h2d.synchronize(); })?;
                }
            }

            // Stage 3: deterministic per-tile combine + residual epilogue.
            for (local_t, &(tile, _)) in group.iter().enumerate() {
                let rows_t = tile_lens[local_t];
                scratch.set_res(bufs.residuals[tile]);
                let tile_dn = bufs.pooled_dn.range(local_t * lay.tile_dn_bytes, rows_t * k::N_EXPERT_USE * k::N_EMBD * 4);
                let tile_w = bufs.pooled_w.range(local_t * lay.tile_wt_bytes, rows_t * k::N_EXPERT_USE * 4);
                let tile_sh_y = bufs.pooled_sh_y.range(local_t * lay.tile_x_bytes, rows_t * k::N_EMBD * 4);
                let tile_inj = bufs.pooled_inj.range(local_t * lay.tile_inj_bytes, rows_t * k::HC_MULT * 4);
                let mut ctx = step::Ctx {
                    w: &e.w,
                    scratch,
                    ring: &mut e.ring,
                    compute: &e.gpu.streams.compute,
                    h2d: &e.gpu.streams.h2d,
                    h2d_ev: &e.h2d_ev,
                    h2d_evs: &e.h2d_evs,
                    fills: None,
                    sm_count: usize::try_from(e.gpu.info.sm_count).unwrap_or(10),
                };
                step::run_layer_post_moe(
                    &mut ctx, &mut e.plan, layer, rows_t, false, &bufs.residuals[tile],
                    &tile_dn, &tile_w, &tile_sh_y, &tile_inj,
                )?;
            }
        }
    }

    for &(tile, i) in &chunks {
        check_cancelled(e, cancelled)?;
        scratch.set_res(bufs.residuals[tile]);
        let end = (i + rows).min(block.end);
        let draft_end = drafter_window_end(
            pos0 + end,
            pos0 + tokens.len(),
            capture.as_ref().map(|(_, at)| *at),
        );
        warm_drafter(e, Some(scratch), &tokens[i..end], pos0 + i, draft_end)?;
        super::super::profile::prefill_event("warm_drafter", &e.gpu.streams.compute)?;
        if let Some((slot, at)) = capture.as_mut().filter(|(_, at)| pos0 + end == *at) {
            slot.finish_capture(e, *at)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
