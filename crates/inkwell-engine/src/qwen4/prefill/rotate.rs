pub(super) fn carve_slab(
    scratch: &Scratch,
    storage: &DeviceSlice,
    start: &mut usize,
    alignment: usize,
    rotate_on: bool,
    need: Option<usize>,
) -> Option<DeviceSlice> {
    let dead = scratch.dead_ffn_slab();
    if rotate_on && need.is_some_and(|need| dead.is_none_or(|s| need > s.len())) {
        if let Some(need) = need {
            let aligned = need.next_multiple_of(alignment);
            let spare = storage.len().saturating_sub(*start);
            if spare >= aligned {
                let slab = storage.range(*start, need);
                *start += aligned;
                return Some(slab);
            }
        }
    }
    dead
}

use inkwell_core::{Error, Result};
use inkwell_cuda::arena::DeviceSlice;
use inkwell_cuda::qwen4 as k;

use super::super::prefix::Checkpoint;
use super::super::state::Scratch;
use super::super::{Engine, step};
use super::{check_cancelled, chunk_history};

fn split_plan(
    e: &Engine,
    tile_list: &[(usize, usize)],
    block_end: usize,
    pos0: usize,
    rows: usize,
    layer: u32,
    slab_len: usize,
) -> Option<usize> {
    let work = e.plan.kv_ram_work.as_ref()?;
    let ram = e.plan.attn[layer as usize].as_ref()?.kv_ram.as_ref()?;
    let first = tile_list.first()?;
    let first_len = (first.1 + rows).min(block_end) - first.1;
    let split_tile = if work.can_attend_identity(ram, pos0 + first.1, first_len) {
        // Sequential identity tiles extend `identity_len` contiguously until `seats` fills.
        let seats = work.seat_capacity(ram);
        tile_list.iter().position(|&(_, i)| {
            let chunk_end = pos0 + (i + rows).min(block_end);
            chunk_end > seats
        }).unwrap_or(tile_list.len())
    } else {
        0
    };
    let remaining = tile_list.len() - split_tile;
    work.should_rotate(remaining, pos0 + block_end, slab_len).then_some(split_tile)
}

macro_rules! make_ctx {
    ($e:expr, $scratch:expr) => {
        step::Ctx {
            w: &$e.w,
            scratch: $scratch,
            ring: &mut $e.ring,
            compute: &$e.gpu.streams.compute,
            h2d: &$e.gpu.streams.h2d,
            h2d_ev: &$e.h2d_ev,
            h2d_evs: &$e.h2d_evs,
            fills: None,
            sm_count: usize::try_from($e.gpu.info.sm_count).unwrap_or(10),
        }
    };
}

/// Validate that a rotating full layer has a tile-sized `moe_dn` plane from
/// scratch or from cross-tile's pooled `dn` slab (whose scratch omits `moe_dn`).
#[must_use]
pub(super) fn rotate_dn_available(
    pooled_tile_dn_bytes: Option<usize>,
    needed_bytes: usize,
) -> bool {
    pooled_tile_dn_bytes.is_some_and(|bytes| bytes >= needed_bytes)
}

/// Try running one full-attention layer over a macro-block using an
/// identity-mapped rotating NVFP4 KV slab. Returns `Ok(true)` if the layer
/// was executed, or `Ok(false)` to fall back to the normal tile-by-tile path.
#[expect(clippy::too_many_arguments, reason = "mirrors run_tiled_block layer state")]
pub(super) fn try_run_rotating_layer(
    e: &mut Engine,
    scratch: &mut Scratch,
    residuals: &[DeviceSlice],
    tokens: &[u32],
    block: std::ops::Range<usize>,
    layer: u32,
    rotate_slab: Option<DeviceSlice>,
    moe_dn: Option<DeviceSlice>,
    mut capture: Option<&mut (&mut Checkpoint, usize)>,
    cancelled: &dyn Fn() -> bool,
) -> Result<bool> {
    if e.w.config.is_recurrent(layer) {
        return Ok(false);
    }
    let Some(slab) = rotate_slab else {
        return Ok(false);
    };
    let rows = e.prefill_rows;
    let pos0 = e.sess.tokens.len();
    let tile_list: Vec<(usize, usize)> = (block.start..block.end).step_by(rows).enumerate().collect();
    let Some(split_tile) = split_plan(e, &tile_list, block.end, pos0, rows, layer, slab.len()) else {
        return Ok(false);
    };
    // If a prefix checkpoint falls inside the rotating slice before the block's
    // end, bypass rotation so attention state is never advanced past `at` before
    // `capture_layer` snapshots it.
    if capture.as_deref().is_some_and(|&(_, at)| at > pos0 + tile_list[split_tile].1 && at < pos0 + block.end) {
        return Ok(false);
    }
    let moe_dn = {
        let needed = rows * k::N_EXPERT_USE * k::N_EMBD * 4;
        let has_scratch = scratch.has_plane("moe_dn");
        if !has_scratch && !rotate_dn_available(moe_dn.as_ref().map(DeviceSlice::len), needed) {
            return Err(Error::Invalid("rotating KV layer requires a moe_dn plane".into()));
        }
        moe_dn.unwrap_or_else(|| scratch.all("moe_dn"))
    };
    let scan = block.len() > rows;
    for &(tile, i) in &tile_list[..split_tile] {
        check_cancelled(e, cancelled)?;
        scratch.set_res(residuals[tile]);
        let chunk = &tokens[i..(i + rows).min(block.end)];
        let (history, start) = chunk_history(&e.sess.tokens, &tokens[..i]);
        let mut ctx = make_ctx!(e, scratch);
        step::run_layer_with_moe_dn(
            &mut ctx, &mut e.plan, &mut e.pager, &e.sources,
            step::LayerBatch { layer, rows: chunk.len(), pos0: pos0 + i, committed: &history[start..], tokens: chunk },
            None, None, step::LayerMode::Prefill { scan }, &moe_dn,
        )?;
        if let Some((slot, _)) = capture.as_deref_mut().filter(|(_, at)| pos0 + i + chunk.len() == *at) {
            slot.capture_layer(e, layer as usize)?;
        }
    }
    let ram = e.plan.attn[layer as usize].as_mut().and_then(|a| a.kv_ram.as_mut()).expect("checked kv_ram");
    let upload_end = pos0 + tile_list[split_tile].1;
    super::super::kv_ram::Work::upload_full_layer(ram, &slab, upload_end, &mut e.ring, &e.gpu.streams.compute)?;
    let attn_result = (|| -> Result<()> {
        for &(tile, i) in &tile_list[split_tile..] {
            check_cancelled(e, cancelled)?;
            scratch.set_res(residuals[tile]);
            let chunk = &tokens[i..(i + rows).min(block.end)];
            let (history, start) = chunk_history(&e.sess.tokens, &tokens[..i]);
            let batch = step::LayerBatch { layer, rows: chunk.len(), pos0: pos0 + i, committed: &history[start..], tokens: chunk };
            let mut ctx = make_ctx!(e, scratch);
            step::run_layer_attn_half(&mut ctx, &mut e.plan, &batch, slab)?;
        }
        Ok(())
    })();
    let finish_result = e.plan.kv_ram_work.as_ref()
        .map_or(Ok(()), |work| work.finish_rotating(&e.gpu.streams.compute));
    attn_result?;
    finish_result?;
    let scan_mode = if scan { step::ScanMode::MultiTile } else { step::ScanMode::SingleTile };
    for &(tile, i) in &tile_list[split_tile..] {
        check_cancelled(e, cancelled)?;
        scratch.set_res(residuals[tile]);
        let chunk = &tokens[i..(i + rows).min(block.end)];
        let (history, start) = chunk_history(&e.sess.tokens, &tokens[..i]);
        let batch = step::LayerBatch { layer, rows: chunk.len(), pos0: pos0 + i, committed: &history[start..], tokens: chunk };
        let mut ctx = make_ctx!(e, scratch);
        step::run_layer_ffn_half(
            &mut ctx, &mut e.plan, &mut e.pager, &e.sources, &batch, scan_mode, &moe_dn,
        )?;
        if let Some((slot, _)) = capture.as_deref_mut().filter(|(_, at)| pos0 + i + chunk.len() == *at) {
            slot.capture_layer(e, layer as usize)?;
        }
    }
    Ok(true)
}
