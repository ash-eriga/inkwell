//! Cross-tile pooled `MoE` prefill orchestration and VRAM budget math.
//!
//! Splits each layer across a bounded group of `T` tiles (`2..=4`) carved
//! strictly out of the spare tail inside the pre-reserved prefill `storage`
//! slice (never allocating above the Desktop 1024 MiB VRAM reserve):
//! - Stage 1: run attention/`DeltaNet` + router + shared expert per tile in
//!   strict causal order, preserving each tile's `mixed`, `sh_y`, `li_inj`,
//!   `moe_w`, and host router IDs.
//! - Stage 2: resolve all tiles' routed IDs once, pool routed pairs by expert
//!   across the `T` tiles, and execute the existing EXL3 grouped/panel/NP
//!   kernels into a contiguous `pooled_dn` slab.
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
/// At 256 tokens/tile and 256 experts (top-8), `T = 2..=4` raises average
/// expert multiplicity from `8` to `16..=32` pairs/expert.
pub(super) const MAX_CROSS_TILES: usize = 4;

/// Byte offsets (relative to `spare`) for a cross-tile group of `tiles` tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CrossTileLayout {
    pub tiles: usize,
    pub tile_rows: usize,
    pub tile_res_bytes: usize,
    pub tile_x_bytes: usize,
    pub tile_inj_bytes: usize,
    pub tile_wt_bytes: usize,
    pub tile_dn_bytes: usize,
    /// Offset of `(tiles - 1)` extra residual planes (tile 0 lives in `scratch`).
    pub extra_res_off: usize,
    /// Contiguous `[tiles * tile_rows][N_EMBD]` f32 `MoE` inputs (`mixed`).
    pub pooled_x_off: usize,
    /// Contiguous `[tiles * tile_rows][N_EMBD]` f32 shared outputs (`sh_y`).
    pub pooled_sh_y_off: usize,
    /// Contiguous `[tiles * tile_rows][HC_MULT]` f32 FFN inject weights (`li_inj`).
    pub pooled_inj_off: usize,
    /// Contiguous `[tiles * tile_rows][N_EXPERT_USE]` f32 router weights (`moe_w`).
    pub pooled_wt_off: usize,
    /// Contiguous `[tiles * tile_rows * N_EXPERT_USE][N_EMBD]` f32 routed outputs (`dn`).
    pub pooled_dn_off: usize,
    /// Total bytes consumed from `spare`.
    pub total_bytes: usize,
}

impl CrossTileLayout {
    /// Compute the largest cross-tile group `T` in `2..=max_group` that fits
    /// strictly inside `spare_bytes` with `alignment`-byte alignment.
    /// Returns `None` when fewer than 2 tiles fit or are available.
    #[must_use]
    pub(super) fn plan(
        spare_bytes: usize,
        alignment: usize,
        tile_rows: usize,
        remaining_tiles: usize,
        max_group: usize,
    ) -> Option<Self> {
        let upper = remaining_tiles.min(max_group).min(MAX_CROSS_TILES);
        if upper < 2 || tile_rows == 0 || alignment == 0 {
            return None;
        }
        (2..=upper)
            .rev()
            .find_map(|tiles| Self::for_tiles(spare_bytes, alignment, tile_rows, tiles))
    }

    fn for_tiles(
        spare_bytes: usize,
        alignment: usize,
        tile_rows: usize,
        tiles: usize,
    ) -> Option<Self> {
        let align = |off: usize| off.checked_next_multiple_of(alignment);
        let tile_res_bytes = tile_rows.checked_mul(k::HC_MULT * k::N_EMBD * 4)?;
        let tile_x_bytes = tile_rows.checked_mul(k::N_EMBD * 4)?;
        let tile_inj_bytes = tile_rows.checked_mul(k::HC_MULT * 4)?;
        let tile_wt_bytes = tile_rows.checked_mul(k::N_EXPERT_USE * 4)?;
        let tile_dn_bytes = tile_rows.checked_mul(k::N_EXPERT_USE * k::N_EMBD * 4)?;

        let extra_res_off = 0usize;
        let off = extra_res_off.checked_add(tile_res_bytes.checked_mul(tiles - 1)?)?;
        let pooled_x_off = align(off)?;
        let off = pooled_x_off.checked_add(tile_x_bytes.checked_mul(tiles)?)?;
        let pooled_sh_y_off = align(off)?;
        let off = pooled_sh_y_off.checked_add(tile_x_bytes.checked_mul(tiles)?)?;
        let pooled_inj_off = align(off)?;
        let off = pooled_inj_off.checked_add(tile_inj_bytes.checked_mul(tiles)?)?;
        let pooled_wt_off = align(off)?;
        let off = pooled_wt_off.checked_add(tile_wt_bytes.checked_mul(tiles)?)?;
        let pooled_dn_off = align(off)?;
        let total_bytes = pooled_dn_off.checked_add(tile_dn_bytes.checked_mul(tiles)?)?;

        (total_bytes <= spare_bytes).then_some(Self {
            tiles,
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
        let mut residuals = Vec::with_capacity(layout.tiles);
        residuals.push(first_res);
        for t in 0..layout.tiles - 1 {
            residuals.push(spare.range(
                layout.extra_res_off + t * layout.tile_res_bytes,
                layout.tile_res_bytes,
            ));
        }
        let pooled_x = spare.range(layout.pooled_x_off, layout.tiles * layout.tile_x_bytes);
        let pooled_sh_y = spare.range(layout.pooled_sh_y_off, layout.tiles * layout.tile_x_bytes);
        let pooled_inj = spare.range(layout.pooled_inj_off, layout.tiles * layout.tile_inj_bytes);
        let pooled_w = spare.range(layout.pooled_wt_off, layout.tiles * layout.tile_wt_bytes);
        let pooled_dn = spare.range(layout.pooled_dn_off, layout.tiles * layout.tile_dn_bytes);
        Self { layout, residuals, pooled_x, pooled_sh_y, pooled_inj, pooled_w, pooled_dn }
    }
}

fn d2d_copy(dst: &DeviceSlice, src: &DeviceSlice, bytes: usize, stream: &inkwell_cuda::stream::CudaStream) -> Result<()> {
    sys::memcpy_async(
        dst.as_ptr().cast(),
        src.as_const_ptr().cast(),
        bytes,
        sys::MEMCPY_D2D,
        stream.raw(),
    )
}

/// Run one multi-tile block with cross-tile pooled routed MoE execution.
#[expect(clippy::too_many_arguments, clippy::too_many_lines, reason = "mirrors run_tiled_block inputs plus pooled buffers")]
pub(super) fn run_block(
    e: &mut Engine,
    scratch: &mut Scratch,
    bufs: &CrossTileBuffers,
    tokens: &[u32],
    block: std::ops::Range<usize>,
    mut capture: Option<(&mut Checkpoint, usize)>,
    cancelled: &dyn Fn() -> bool,
) -> Result<()> {
    let rows = e.prefill_rows;
    let pos0 = e.sess.tokens.len();
    let lay = bufs.layout;
    let chunks: Vec<(usize, usize)> = (block.start..block.end).step_by(rows).enumerate().collect();
    debug_assert!(chunks.len() <= lay.tiles);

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
    let mut tile_lens = Vec::with_capacity(chunks.len());
    let mut tile_ids: Vec<Vec<u32>> = Vec::with_capacity(chunks.len());
    let mut pooled_ids = Vec::with_capacity(block.len() * k::N_EXPERT_USE);

    for layer in 0..e.w.config.n_layer {
        tile_lens.clear();
        tile_ids.clear();
        pooled_ids.clear();
        let mut bank = e.plan.bank;
        let mut pf_slots: Vec<u32> = Vec::new();

        // Stage 1: causal attention/DeltaNet + router + shared expert per tile.
        for &(tile, i) in &chunks {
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
                &mut ctx, &mut e.plan, &mut e.pager, &e.sources, &batch, None, None, &mode,
                tile == 0,
            )?;
            if tile == 0 {
                bank = layer_bank;
                pf_slots = slots;
            }
            let ids = moe::read_route_ids(
                &ctx.scratch.all("moe_ids"), chunk.len(), k::N_EXPERT_USE, ctx.ring,
                ctx.compute,
            )?;
            let x_bytes = chunk.len() * k::N_EMBD * 4;
            let sh_y_tile = bufs.pooled_sh_y.range(tile * lay.tile_x_bytes, x_bytes);
            let mixed = ctx.scratch.all("mixed");
            step::run_layer_shared_io(
                &mut ctx, &mut e.plan, layer, chunk.len(), false, &mixed, &sh_y_tile,
            )?;

            let inj_bytes = chunk.len() * k::HC_MULT * 4;
            let w_bytes = chunk.len() * k::N_EXPERT_USE * 4;
            d2d_copy(&bufs.pooled_x.range(tile * lay.tile_x_bytes, x_bytes), &scratch.all("mixed"), x_bytes, &e.gpu.streams.compute)?;
            d2d_copy(&bufs.pooled_inj.range(tile * lay.tile_inj_bytes, inj_bytes), &scratch.all("li_inj"), inj_bytes, &e.gpu.streams.compute)?;
            d2d_copy(&bufs.pooled_w.range(tile * lay.tile_wt_bytes, w_bytes), &scratch.all("moe_w"), w_bytes, &e.gpu.streams.compute)?;

            if let Some((slot, _)) = capture.as_mut().filter(|(_, at)| pos0 + i + chunk.len() == *at) {
                slot.capture_layer(e, layer as usize)?;
            }
            pooled_ids.extend_from_slice(&ids);
            tile_ids.push(ids);
            tile_lens.push(chunk.len());
        }

        // Stage 2: single pager resolve + pooled MoE execution across all T tiles.
        let geom = &e.w.expert_geom[layer as usize];
        let fused = moe::fused_supported(geom)
            && !*moe::NO_FUSED
                .get_or_init(|| inkwell_core::runtime_config::startup_var("INKWELL_Q4_NOFUSED").is_ok());
        if fused && tile_lens.len() >= 2 {
            let route = moe::resolve_route(
                &mut e.pager,
                layer,
                std::mem::take(&mut pooled_ids),
                pf_slots,
                scan,
                &e.gpu.streams.compute,
            )?;
            moe::dispatch_pooled(
                &e.w,
                &e.sources,
                &bank,
                layer,
                geom,
                &route,
                &bufs.pooled_x,
                &bufs.pooled_dn,
                &tile_lens,
                lay.tile_rows,
                k::N_EXPERT_USE,
                &mut e.ring,
                &e.gpu.streams.h2d,
                &e.gpu.streams.compute,
                &e.h2d_ev,
                scratch,
            )
            .inspect_err(|_| {
                let _ = e.gpu.streams.h2d.synchronize();
            })?;
        } else {
            // Non-fused or single-tile fallback keeps exact per-tile dispatch.
            for (tile, ids) in tile_ids.drain(..).enumerate() {
                let rows_t = tile_lens[tile];
                let route = moe::resolve_route(
                    &mut e.pager,
                    layer,
                    ids,
                    if tile == 0 { std::mem::take(&mut pf_slots) } else { Vec::new() },
                    scan,
                    &e.gpu.streams.compute,
                )?;
                let tile_x = bufs.pooled_x.range(tile * lay.tile_x_bytes, rows_t * k::N_EMBD * 4);
                let tile_dn = bufs.pooled_dn.range(tile * lay.tile_dn_bytes, rows_t * k::N_EXPERT_USE * k::N_EMBD * 4);
                moe::experts_forward(
                    &route,
                    &e.sources,
                    &e.w,
                    &bank,
                    layer,
                    geom,
                    &tile_x,
                    &tile_dn,
                    rows_t,
                    k::N_EXPERT_USE,
                    &mut e.ring,
                    &e.gpu.streams.h2d,
                    &e.gpu.streams.compute,
                    &e.h2d_ev,
                    &e.h2d_evs,
                    scratch,
                )
                .inspect_err(|_| {
                    let _ = e.gpu.streams.h2d.synchronize();
                })?;
            }
        }

        // Stage 3: deterministic per-tile combine + residual epilogue.
        for (tile, &rows_t) in tile_lens.iter().enumerate() {
            scratch.set_res(bufs.residuals[tile]);
            let tile_dn = bufs.pooled_dn.range(tile * lay.tile_dn_bytes, rows_t * k::N_EXPERT_USE * k::N_EMBD * 4);
            let tile_w = bufs.pooled_w.range(tile * lay.tile_wt_bytes, rows_t * k::N_EXPERT_USE * 4);
            let tile_sh_y = bufs.pooled_sh_y.range(tile * lay.tile_x_bytes, rows_t * k::N_EMBD * 4);
            let tile_inj = bufs.pooled_inj.range(tile * lay.tile_inj_bytes, rows_t * k::HC_MULT * 4);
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
mod tests {
    use super::*;

    const ALIGN: usize = inkwell_cuda::arena::ARENA_ALIGN;

    fn assert_disjoint_and_aligned(lay: &CrossTileLayout) {
        let mut regions = [
            (lay.extra_res_off, (lay.tiles - 1) * lay.tile_res_bytes),
            (lay.pooled_x_off, lay.tiles * lay.tile_x_bytes),
            (lay.pooled_sh_y_off, lay.tiles * lay.tile_x_bytes),
            (lay.pooled_inj_off, lay.tiles * lay.tile_inj_bytes),
            (lay.pooled_wt_off, lay.tiles * lay.tile_wt_bytes),
            (lay.pooled_dn_off, lay.tiles * lay.tile_dn_bytes),
        ];
        regions.sort_by_key(|&(off, _)| off);
        let mut cursor = 0usize;
        for (off, len) in regions {
            assert_eq!(off % ALIGN, 0, "region offset {off} not aligned to {ALIGN}");
            assert!(off >= cursor, "region at {off} overlaps previous end {cursor}");
            cursor = off + len;
        }
        assert_eq!(cursor, lay.total_bytes);
    }

    #[test]
    fn vram_budget_fits_four_tiles_inside_compact_spare_at_256_and_128() {
        // Compact moe_xh frees 128 - 9 = 119 MiB inside the pre-reserved
        // prefill slice (already bounded by the Desktop 1024 MiB reserve).
        let spare_256 = (128 - 9) * 1024 * 1024;
        let lay_256 = CrossTileLayout::plan(spare_256, ALIGN, 256, 8, MAX_CROSS_TILES)
            .expect("T=4 fits in 119 MiB spare");
        assert_eq!(lay_256.tiles, 4);
        assert!(lay_256.total_bytes <= spare_256);
        assert_disjoint_and_aligned(&lay_256);

        // At rows = 128, compact saves 64 - 4.5 = 59.5 MiB.
        let spare_128 = 59 * 1024 * 1024 + 512 * 1024;
        let lay_128 = CrossTileLayout::plan(spare_128, ALIGN, 128, 8, MAX_CROSS_TILES)
            .expect("T=4 fits in 59.5 MiB spare");
        assert_eq!(lay_128.tiles, 4);
        assert!(lay_128.total_bytes <= spare_128);
        assert_disjoint_and_aligned(&lay_128);
    }

    #[test]
    fn vram_budget_steps_down_cleanly_at_exact_boundaries() {
        let t4 = CrossTileLayout::for_tiles(usize::MAX, ALIGN, 256, 4).expect("t4 fits");
        let t3 = CrossTileLayout::for_tiles(usize::MAX, ALIGN, 256, 3).expect("t3 fits");
        let t2 = CrossTileLayout::for_tiles(usize::MAX, ALIGN, 256, 2).expect("t2 fits");

        assert_eq!(CrossTileLayout::plan(t4.total_bytes, ALIGN, 256, 4, 4).map(|l| l.tiles), Some(4));
        assert_eq!(CrossTileLayout::plan(t4.total_bytes - 1, ALIGN, 256, 4, 4).map(|l| l.tiles), Some(3));
        assert_eq!(CrossTileLayout::plan(t3.total_bytes, ALIGN, 256, 4, 4).map(|l| l.tiles), Some(3));
        assert_eq!(CrossTileLayout::plan(t3.total_bytes - 1, ALIGN, 256, 4, 4).map(|l| l.tiles), Some(2));
        assert_eq!(CrossTileLayout::plan(t2.total_bytes, ALIGN, 256, 4, 4).map(|l| l.tiles), Some(2));
        assert!(CrossTileLayout::plan(t2.total_bytes - 1, ALIGN, 256, 4, 4).is_none());

        // Respects remaining_tiles, max_group, zero inputs, and overflow safety.
        assert!(CrossTileLayout::plan(t4.total_bytes, ALIGN, 256, 1, 4).is_none());
        assert_eq!(CrossTileLayout::plan(t4.total_bytes, ALIGN, 256, 3, 4).map(|l| l.tiles), Some(3));
        assert_eq!(CrossTileLayout::plan(t4.total_bytes, ALIGN, 256, 8, 2).map(|l| l.tiles), Some(2));
        assert!(CrossTileLayout::plan(t4.total_bytes, ALIGN, 0, 4, 4).is_none());
        assert!(CrossTileLayout::plan(t4.total_bytes, 0, 256, 4, 4).is_none());
        assert!(CrossTileLayout::plan(usize::MAX, ALIGN, usize::MAX / 4, 4, 4).is_none());
    }
}
