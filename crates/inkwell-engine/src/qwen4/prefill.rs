//! The chunked exact prefill. The trunk runs in sub-batches of
//! [`pf_rows`] rows through the layer-major pass: the projections take the
//! tiled prefill GEMM (`M > 4`), the `DeltaNet` step chains 4-row groups
//! with an ascending fold after each (every row commits), and the routed
//! experts run the fused batched kernels over the whole sub-batch. Full
//! attention keeps its per-row pipeline (the indexer's pooled keys are
//! host-exact by construction).
//!
//! The drafter's window warms alongside, one `push_cell` per prompt token,
//! so the first speculative group conditions on the prompt the way the
//! trunk does. The host pager can reuse the wide scratch for decode slots.

use inkwell_core::Result;
use inkwell_cuda::arena::{DeviceSlice, VramArena};
use inkwell_cuda::qwen4 as k;

use super::mtp;
use super::prefix::Checkpoint;
use super::state::Scratch;
use super::{Engine, MAX_ROWS};
mod cross_tile;
mod draft_batch;
mod rotate;

/// Prefill sub-batch rows (`INKWELL_Q4_PF_ROWS`; `<= 4` restores the legacy
/// 4-row decode-kernel pass).
const PF_ROWS_DEFAULT: usize = 256;

pub(super) fn scratch_budget(rows: usize) -> usize {
    if rows > MAX_ROWS { Scratch::tiled_bytes(rows) } else { 0 }
}

/// The sub-batch the tiled prefill runs.
#[must_use]
pub fn pf_rows() -> usize {
    inkwell_core::runtime_config::startup_var("INKWELL_Q4_PF_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(PF_ROWS_DEFAULT)
        .clamp(1, 256)
}
/// Prefill `tokens`; returns the last token's logits.
///
/// # Errors
/// Any kernel, loader, or arena failure surfaces as [`Error`].
pub fn run(e: &mut Engine, tokens: &[u32]) -> Result<Vec<f32>> {
    run_interruptible(e, tokens, &|| false)
}

pub(super) fn run_interruptible(
    e: &mut Engine, tokens: &[u32], cancelled: &dyn Fn() -> bool,
) -> Result<Vec<f32>> {
    e.prefix = None;
    run_with_checkpoint(e, tokens, None, cancelled)
}

pub(super) fn run_with_checkpoint(
    e: &mut Engine, tokens: &[u32], capture: Option<(&mut Checkpoint, usize)>,
    cancelled: &dyn Fn() -> bool,
) -> Result<Vec<f32>> {
    check_cancelled(e, cancelled)?;
    let pf_rows = e.prefill_rows;
    let pos0 = e.sess.tokens.len();
    super::check_context(e.plan.ctx_cap, pos0, tokens.len())?;
    if tokens.is_empty() {
        return Err(inkwell_core::Error::Invalid("empty prompt".into()));
    }
    e.ensure_host_kv(pos0 + tokens.len())?;
    if e.dfly2.is_some() {
        e.plan.dfly_capture_abs = Some(pos0 + tokens.len() - 1);
        e.plan.dfly_capture_all = false;
        e.plan.dfly_sel_mask.set(0);
        e.plan.dfly_compact.reset();
    }
    // the drafter's entry residual: the embedding broadcast at position 0,
    // otherwise the residual after the previous committed token (still in
    // the drafter's input plane from the last pass)
    if pos0 == 0 && !e.reclaim_mtp {
        set_emb_res_in(e, tokens[0])?;
    }
    let result = if pf_rows <= MAX_ROWS {
        run_legacy(e, tokens, pf_rows, pos0, cancelled)
    } else {
        run_tiled(e, tokens, pf_rows, capture, cancelled)
    };
    if result.is_err() {
        e.plan.dfly_capture_abs = None;
        e.plan.dfly_capture_all = false;
        e.plan.dfly_sel_mask.set(0);
        e.plan.dfly_compact.reset();
    }
    result
}

fn check_cancelled(e: &Engine, cancelled: &dyn Fn() -> bool) -> Result<()> {
    if !cancelled() { return Ok(()); }
    fence_cancelled_prefill(e)?;
    Err(inkwell_core::Error::Cancelled)
}

fn fence_cancelled_prefill(e: &Engine) -> Result<()> {
    e.fence_shared_bank()
}

/// The Engram window needs at most the two IDs before the chunk.
fn chunk_history(committed: &[u32], prefix: &[u32]) -> ([u32; 2], usize) {
    let mut tail = [0; 2];
    let mut start = tail.len();
    for &id in prefix.iter().rev().chain(committed.iter().rev()).take(2) {
        start -= 1;
        tail[start] = id;
    }
    (tail, start)
}

#[test]
fn engram_windows_are_invariant_to_chunk_boundaries() {
    let prompt: Vec<u32> = (10..531).collect();
    let eos = 0;
    for committed in [&[][..], &[1][..], &[1, 2, 3][..]] {
        let reference = [committed, &prompt].concat();
        for rows in [1, 3, 4, 64, 128, 256] {
            for (chunk, tokens) in prompt.chunks(rows).enumerate() {
                let i = chunk * rows;
                let (history, start) = chunk_history(committed, &prompt[..i]);
                let local = [&history[start..], tokens].concat();
                for (r, _) in tokens.iter().enumerate() {
                    let triple = |ids: &[u32], at: usize| {
                        [at.checked_sub(2).map_or(eos, |j| ids[j]),
                         at.checked_sub(1).map_or(eos, |j| ids[j]), ids[at]]
                    };
                    assert_eq!(triple(&local, 2 - start + r),
                        triple(&reference, committed.len() + i + r));
                }
            }
        }
    }
}

/// The legacy 4-row pass (decode kernels end to end).
fn run_legacy(
    e: &mut Engine,
    tokens: &[u32],
    rows: usize,
    pos0: usize,
    cancelled: &dyn Fn() -> bool,
) -> Result<Vec<f32>> {
    let mut i = 0usize;
    while i < tokens.len() {
        check_cancelled(e, cancelled)?;
        let b = (tokens.len() - i).min(rows);
        let (history, start) = chunk_history(&e.sess.tokens, &tokens[..i]);
        e.pass_no_head(&tokens[i..i + b], pos0 + i, &history[start..])?;
        warm_drafter(e, None, &tokens[i..i + b], pos0 + i, pos0 + tokens.len())?;
        i += b;
    }
    // bring the final row's residual into the decode scratch's row 0
    let last = e.scratch.row("res", (tokens.len() - 1) % rows);
    let res0 = e.scratch.row("res", 0);
    k::conv_copy(&res0, &last, 8192, &e.gpu.streams.compute)?;
    finish_head(e, tokens)
}

/// The tiled pass: `rows`-wide sub-batches on a transient wide scratch.
fn run_tiled(
    e: &mut Engine,
    tokens: &[u32],
    rows: usize,
    mut capture: Option<(&mut Checkpoint, usize)>,
    cancelled: &dyn Fn() -> bool,
) -> Result<Vec<f32>> {
    let mut pf_arena;
    let alignment = inkwell_cuda::arena::ARENA_ALIGN;
    let storage = if let Some(bank) = e.plan.shared_bank {
        e.fence_shared_bank()?;
        let permanent = e.plan.bank.len() / e.plan.slot_bytes;
        e.pager.resize(permanent);
        let offset = (permanent * e.plan.slot_bytes).next_multiple_of(alignment);
        bank.range(offset, bank.len() - offset)
    } else {
        pf_arena = VramArena::with_capacity(e.gpu.device, scratch_budget(rows))?;
        pf_arena.alloc(scratch_budget(rows))?
    };
    let compact = e.w.expert_geom.iter().all(|g| {
        g.gate.k <= k::N_EMBD && g.gate.n <= 512 && g.down.n <= k::N_EMBD
    });
    let cross_tile_on = inkwell_core::runtime_config::RuntimeConfig::global()
        .is_ok_and(|cfg| cfg.qwen4().cross_tile_moe);
    let can_multitile = tokens.len().div_ceil(rows) >= 2
        && e.plan.bank.len() / e.plan.slot_bytes >= k::N_EXPERT;
    let total_tiles = tokens.len().div_ceil(rows);
    let rotate_on = e.plan.kv_ram_work.as_ref()
        .is_some_and(super::kv_ram::Work::rotate_enabled);
    let end_pos = e.sess.tokens.len() + tokens.len();
    let need_kv_bytes = end_pos.checked_mul(k::KV_NVFP4_CELL_BYTES);
    let (mut scratch, start, cross_bufs, rotate_slab) = if cross_tile_on && can_multitile {
        // Omit the unused single-tile moe_dn plane (16 MiB at rows=256) so
        // cross-tile pooling keeps baseline block counts with zero extra VRAM.
        let (scratch_ct, used_ct) = Scratch::new_tiled_in(&storage, rows, compact, true)?;
        let mut start_ct = used_ct.next_multiple_of(alignment);
        let rotate_ct = rotate::carve_slab(
            &scratch_ct, &storage, &mut start_ct, alignment, rotate_on, need_kv_bytes,
        );
        let spare_ct = storage.len().saturating_sub(start_ct);
        if let Some(layout) = cross_tile::CrossTileLayout::plan(
            spare_ct,
            alignment,
            rows,
            total_tiles,
            cross_tile::MAX_CROSS_TILES,
        ) {
            let first_res = scratch_ct.all("res");
            let bufs = cross_tile::CrossTileBuffers::carve(
                first_res,
                storage.range(start_ct, spare_ct),
                layout,
            );
            (scratch_ct, start_ct, Some(bufs), rotate_ct)
        } else {
            let (scratch_fb, used_fb) = Scratch::new_tiled_in(&storage, rows, compact, false)?;
            let mut start_fb = used_fb.next_multiple_of(alignment);
            let rotate_fb = rotate::carve_slab(
                &scratch_fb, &storage, &mut start_fb, alignment, rotate_on, need_kv_bytes,
            );
            (scratch_fb, start_fb, None, rotate_fb)
        }
    } else {
        let (scratch_fb, used_fb) = Scratch::new_tiled_in(&storage, rows, compact, false)?;
        let mut start_fb = used_fb.next_multiple_of(alignment);
        let rotate_fb = rotate::carve_slab(
            &scratch_fb, &storage, &mut start_fb, alignment, rotate_on, need_kv_bytes,
        );
        (scratch_fb, start_fb, None, rotate_fb)
    };
    let mut i = 0;
    e.plan.flush_deltanet_pending(&e.gpu.streams.compute)?;
    if let Some(bufs) = cross_bufs {
        if super::profile::on() {
            super::profile::count("cross_tile_block_tiles", bufs.layout.block_tiles as u64);
            super::profile::count("cross_tile_pool_tiles", bufs.layout.pool_tiles as u64);
        }
        while i < tokens.len() {
            let end = (i + bufs.layout.block_tiles * rows).min(tokens.len());
            let block_capture = capture.as_mut().map(|(slot, at)| (&mut **slot, *at));
            cross_tile::run_block(
                e, &mut scratch, &bufs, tokens, i..end, rotate_slab, block_capture, cancelled,
            )?;
            i = end;
        }
    } else {
        let first_res = scratch.all("res");
        let spare_bytes = storage.len().saturating_sub(start);
        let extra_chunks = if can_multitile && tokens.len() / rows >= 2 {
            (spare_bytes / first_res.len()).min(total_tiles.saturating_sub(1))
        } else {
            0
        };
        let res_len = first_res.len();
        let mut residuals = vec![first_res];
        for tile in 0..extra_chunks {
            residuals.push(storage.range(start + tile * res_len, res_len));
        }
        while i < tokens.len() {
            let end = (i + residuals.len() * rows).min(tokens.len());
            let block_capture = capture.as_mut()
                .map(|(slot, at)| (&mut **slot, *at));
            run_tiled_block(
                e, &mut scratch, &residuals, tokens, i..end, rotate_slab, block_capture, cancelled,
            )?;
            i = end;
        }
    }
    e.pager.decay_uses();
    // the head runs on the decode scratch: bring the final row's residual
    // into its row 0
    let last_at = (tokens.len() - 1) % rows;
    let last = scratch.row("res", last_at);
    let res0 = e.scratch.row("res", 0);
    k::conv_copy(&res0, &last, 8192, &e.gpu.streams.compute)?;
    finish_head(e, tokens)
}

#[expect(clippy::too_many_arguments, reason = "macro-block execution shares prefill buffers and checkpoint slot")]
fn run_tiled_block(
    e: &mut Engine,
    scratch: &mut Scratch,
    residuals: &[DeviceSlice],
    tokens: &[u32],
    block: std::ops::Range<usize>,
    rotate_slab: Option<DeviceSlice>,
    mut capture: Option<(&mut Checkpoint, usize)>,
    cancelled: &dyn Fn() -> bool,
) -> Result<()> {
    let rows = e.prefill_rows;
    let pos0 = e.sess.tokens.len();
    let chunks = (block.start..block.end).step_by(rows).enumerate();
    for (tile, i) in chunks.clone() {
        check_cancelled(e, cancelled)?;
        let end = (i + rows).min(block.end);
        e.place_embeddings_into(&tokens[i..end], &residuals[tile])?;
        super::profile::prefill_event("embeddings", &e.gpu.streams.compute)?;
    }
    if let Some((slot, _)) = capture.as_mut()
        .filter(|(_, at)| (pos0 + block.start + 1..=pos0 + block.end).contains(at))
    {
        slot.begin_capture();
    }
    let scan = block.len() > rows;
    let lookahead_on = e.sources.lookahead_has_headroom();
    for layer in 0..e.w.config.n_layer {
        if rotate::try_run_rotating_layer(
            e, scratch, residuals, tokens, block.clone(), layer, rotate_slab, None, capture.as_mut(), cancelled,
        )? {
            continue;
        }
        // Overlap SATA NCQ readahead for the next layer's non-resident experts
        // with GPU compute only when >= 2 GiB headroom remains above reserve.
        if lookahead_on && layer + 1 < e.w.config.n_layer {
            e.sources.prefetch_layer_lookahead(&e.w.dir, &e.pager, layer + 1, e.w.config.n_expert);
        }
        for (tile, i) in chunks.clone() {
            check_cancelled(e, cancelled)?;
            scratch.set_res(residuals[tile]);
            let chunk = &tokens[i..(i + rows).min(block.end)];
            let (history, start) = chunk_history(&e.sess.tokens, &tokens[..i]);
            let mut ctx = super::step::Ctx {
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
            super::step::run_layer(
                &mut ctx, &mut e.plan, &mut e.pager, &e.sources,
                super::step::LayerBatch { layer, rows: chunk.len(), pos0: pos0 + i,
                    committed: &history[start..], tokens: chunk },
                None, None, super::step::LayerMode::Prefill { scan },
            )?;
            if let Some((slot, _)) = capture.as_mut().filter(|(_, at)| pos0 + i + chunk.len() == *at) {
                // Snapshot before the next tile advances this layer's recurrent state.
                slot.capture_layer(e, layer as usize)?;
            }
        }
    }
    for (tile, i) in chunks {
        check_cancelled(e, cancelled)?;
        scratch.set_res(residuals[tile]);
        let end = (i + rows).min(block.end);
        let draft_end = drafter_window_end(pos0 + end, pos0 + tokens.len(),
            capture.as_ref().map(|(_, at)| *at));
        warm_drafter(e, Some(scratch), &tokens[i..end], pos0 + i, draft_end)?;
        super::profile::prefill_event("warm_drafter", &e.gpu.streams.compute)?;
        if let Some((slot, at)) = capture.as_mut().filter(|(_, at)| pos0 + end == *at) {
            slot.finish_capture(e, *at)?;
        }
    }
    Ok(())
}

fn drafter_window_end(chunk_end: usize, prompt_end: usize, checkpoint: Option<usize>) -> usize {
    // A shorter next prompt can read any cell live at the checkpoint, even
    // if the current prompt will eventually evict that cell.
    checkpoint.filter(|&at| chunk_end <= at).unwrap_or(prompt_end)
}

#[test]
fn checkpoint_drafter_window_is_independent_of_the_old_suffix() {
    const ROWS: usize = 256;
    let cap = super::MTP_KV_POS;
    let boundary = cap + ROWS * 2;
    let new_end = boundary + 1;
    for old_end in [boundary, boundary + ROWS - 1, boundary + cap] {
        let mut ring = vec![None; cap];
        for pos in (0..boundary).step_by(ROWS) {
            let end = drafter_window_end(pos + ROWS, old_end, Some(boundary));
            for at in pos.max(end.saturating_sub(cap))..pos + ROWS {
                ring[at % cap] = Some(at);
            }
        }
        ring[boundary % cap] = Some(boundary);
        for at in new_end - cap..new_end {
            assert_eq!(ring[at % cap], Some(at));
        }
        assert_eq!(drafter_window_end(new_end, new_end, Some(boundary)), new_end);
    }
}

/// One `push_cell` per prompt token, each conditioned on the trunk residual
/// before it. `scratch` holds the chunk's trunk residuals; `None` reads the
/// engine's own decode scratch (the legacy 4-row pass).
fn warm_drafter(e: &mut Engine, scratch: Option<&Scratch>, chunk: &[u32], pos: usize, end: usize) -> Result<()> {
    if e.reclaim_mtp {
        return Ok(());
    }
    let keep = end.saturating_sub(super::MTP_KV_POS);
    if keep >= pos {
        skip_drafter_cells(e, keep.saturating_sub(pos).min(chunk.len()), pos);
    }
    if let Some(scratch) = scratch.filter(|_| {
        inkwell_core::runtime_config::startup_var("INKWELL_Q4_BATCH_DRAFTER").as_deref() != Ok("0")
    }) {
        let first = keep.saturating_sub(pos).min(chunk.len());
        if first < chunk.len() {
            return draft_batch::warm(e, scratch, chunk, pos, first);
        }
    }
    for (r, &t) in chunk.iter().enumerate().skip(keep.saturating_sub(pos)) {
        if r > 0 {
            let res = match scratch {
                Some(s) => s.row("res", r - 1),
                None => e.scratch.row("res", r - 1),
            };
            mtp::set_res_in(e, &res)?;
        }
        mtp::push_cell(e, t, pos + r)?;
    }
    if let Some(last) = chunk.len().checked_sub(1) {
        let res = scratch.unwrap_or(&e.scratch).row("res", last);
        mtp::set_res_in(e, &res)?;
    }
    Ok(())
}

fn skip_drafter_cells(e: &mut Engine, count: usize, pos: usize) {
    if count == 0 { return; }
    let (base, head, len) = advance_drafter_ring(e.sess.mtp_base, e.sess.mtp_head, e.sess.mtp_len, pos, count);
    (e.sess.mtp_base, e.sess.mtp_head, e.sess.mtp_len) = (base, head, len);
}

fn advance_drafter_ring(base: usize, head: usize, len: usize, pos: usize, count: usize) -> (usize, usize, usize) {
    let cap = super::MTP_KV_POS;
    let overflow = (len + count).saturating_sub(cap);
    ((if len == 0 { pos } else { base }) + overflow, (head + overflow) % cap, (len + count).min(cap))
}

#[test]
fn skipped_cells_keep_serial_ring_coordinates() {
    let cap = super::MTP_KV_POS;
    for end in [cap - 1, cap, 10_240] {
        let skip = end.saturating_sub(cap);
        let (base, head, len) = advance_drafter_ring(0, 0, 0, 0, skip);
        assert_eq!(advance_drafter_ring(base, head, len, skip, end - skip),
            (skip, skip % cap, end.min(cap)));
    }
}

/// Head over the final row only: it is already in the decode scratch's row
/// 0.
fn finish_head(e: &mut Engine, tokens: &[u32]) -> Result<Vec<f32>> {
    {
        let mut ctx = super::step::Ctx {
            w: &e.w,
            scratch: &e.scratch,
            ring: &mut e.ring,
            compute: &e.gpu.streams.compute,
            h2d: &e.gpu.streams.h2d,
            h2d_ev: &e.h2d_ev,
            h2d_evs: &e.h2d_evs,
            fills: None,
            sm_count: usize::try_from(e.gpu.info.sm_count).unwrap_or(10),
        };
        super::step::head(&mut ctx, 1, super::step::HeadMode::Argmax)?;
    }
    let dfly_target = e.plan.dfly_capture_abs.take();
    if let (Some(d), Some(target_pos)) = (e.dfly2.as_mut(), dfly_target) {
        super::dfly2::capture_tap(
            d, &e.plan, &e.scratch, &e.gpu.streams.compute, target_pos, 0,
            super::MAX_ROWS, 0,
        )?;
    }
    e.plan.dfly_sel_mask.set(0);
    e.plan.dfly_compact.reset();
    e.sess.tokens.extend_from_slice(tokens);
    e.sess.prefilled_until = e.sess.tokens.len();
    let last_res = e.read_res(0)?;
    e.sess.last_res = last_res;
    e.read_logits(0)
}

/// The drafter's entry residual at position 0: the first token's embedding
/// broadcast over the four streams.
fn set_emb_res_in(e: &mut Engine, token: u32) -> Result<()> {
    // reuse the drafter's own embedding upload, then broadcast it
    mtp::upload_emb(e, token)?;
    let emb = e.scratch.row("m_emb", 0);
    let dst = e.scratch.row("m_res_in", 0);
    // Both are live 8192-f32 planes in the same arena.
    inkwell_cuda::sys::memcpy_async(
        dst.as_ptr().cast(),
        emb.as_ptr().cast(),
        8192 * 4,
        inkwell_cuda::sys::MEMCPY_D2D,
        e.gpu.streams.compute.raw(),
    )?;
    Ok(())
}
