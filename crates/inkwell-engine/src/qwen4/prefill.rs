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
//! trunk does. The wide scratch is a transient arena: it is dropped when
//! prefill returns, returning its VRAM to the decode budget.

use inkwell_core::Result;
use inkwell_cuda::arena::VramArena;
use inkwell_cuda::qwen4 as k;
use inkwell_pager::Pager;

use super::mtp;
use super::state::Scratch;
use super::{Engine, MAX_ROWS};

/// Prefill sub-batch rows (`INKWELL_Q4_PF_ROWS`; `<= 4` restores the legacy
/// 4-row decode-kernel pass).
const PF_ROWS_DEFAULT: usize = 64;

/// Transient wide-scratch arena cap (the planes need ~275 MB at 64 rows).
const PF_SCRATCH_CAP: usize = 288 * 1024 * 1024;

/// The sub-batch the tiled prefill runs.
#[must_use]
pub fn pf_rows() -> usize {
    std::env::var("INKWELL_Q4_PF_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(PF_ROWS_DEFAULT)
        .clamp(1, 128)
}

/// Prefill `tokens`; returns the last token's logits.
///
/// # Errors
/// Any kernel, loader, or arena failure surfaces as [`Error`].
pub fn run(e: &mut Engine, tokens: &[u32]) -> Result<Vec<f32>> {
    let pf_rows = pf_rows();
    let pos0 = e.sess.tokens.len();
    // the drafter's entry residual: the embedding broadcast at position 0,
    // otherwise the residual after the previous committed token (still in
    // the drafter's input plane from the last pass)
    if pos0 == 0 {
        set_emb_res_in(e, tokens[0])?;
    }
    if pf_rows <= MAX_ROWS {
        return run_legacy(e, tokens, pf_rows, pos0);
    }
    run_tiled(e, tokens, pf_rows, pos0)
}

/// The legacy 4-row pass (decode kernels end to end).
fn run_legacy(
    e: &mut Engine,
    tokens: &[u32],
    rows: usize,
    pos0: usize,
) -> Result<Vec<f32>> {
    let mut i = 0usize;
    while i < tokens.len() {
        let b = (tokens.len() - i).min(rows);
        e.pass_no_head(&tokens[i..i + b], pos0 + i)?;
        // every prefill row commits: fold the withheld updates (slots
        // 0..b-2 hold rows 1..b-1)
        if b > 1 {
            mtp::fold(e, b - 1)?;
        }
        warm_drafter(e, None, &tokens[i..i + b], pos0 + i)?;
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
    pos0: usize,
) -> Result<Vec<f32>> {
    // The trunk slots are device-pager-managed between prefills (its tags
    // and the host pager's slot map have drifted apart): reset the host
    // pager so this pass re-fills what it routes, and drop the device tags
    // afterwards so the next decode re-fills too.
    if e.dp.is_some() {
        e.pager = Pager::new(
            e.w.pager_layout(),
            e.w.config.n_layer as usize,
            e.plan.bank.len(),
        );
    }
    let mut pf_arena = VramArena::with_capacity(e.gpu.device, PF_SCRATCH_CAP)?;
    let pf_scratch = Scratch::new(&mut pf_arena, rows)?;
    let mut i = 0usize;
    while i < tokens.len() {
        let b = (tokens.len() - i).min(rows);
        {
            let res = pf_scratch.all("res");
            e.place_embeddings_into(&tokens[i..i + b], &res)?;
            let mut ctx = super::step::Ctx {
                w: &e.w,
                scratch: &pf_scratch,
                ring: &mut e.ring,
                compute: &e.gpu.streams.compute,
                h2d: &e.gpu.streams.h2d,
                h2d_ev: &e.h2d_ev,
            };
            super::step::run_layers(
                &mut ctx,
                &mut e.plan,
                &mut e.pager,
                &e.sources,
                e.dp.as_ref(),
                b,
                pos0 + i,
                &e.sess.tokens,
                &tokens[i..i + b],
                None,
                None,
                false,
            )?;
        }
        // every row committed (the DeltaNet step folded its groups' updates
        // internally for b > 4)
        if b <= 4 && b > 1 {
            mtp::fold(e, b - 1)?;
        }
        warm_drafter(e, Some(&pf_scratch), &tokens[i..i + b], pos0 + i)?;
        i += b;
    }
    // the head runs on the decode scratch: bring the final row's residual
    // into its row 0
    let last_at = (tokens.len() - 1) % rows;
    let last = pf_scratch.row("res", last_at);
    let res0 = e.scratch.row("res", 0);
    k::conv_copy(&res0, &last, 8192, &e.gpu.streams.compute)?;
    if let Some(d) = &e.dp {
        d.invalidate(&e.gpu.streams.compute)?;
    }
    finish_head(e, tokens)
}

/// One `push_cell` per prompt token, each conditioned on the trunk residual
/// before it. `scratch` holds the chunk's trunk residuals; `None` reads the
/// engine's own decode scratch (the legacy 4-row pass).
fn warm_drafter(e: &mut Engine, scratch: Option<&Scratch>, chunk: &[u32], pos: usize) -> Result<()> {
    for (r, &t) in chunk.iter().enumerate() {
        if r > 0 {
            let res = match scratch {
                Some(s) => s.row("res", r - 1),
                None => e.scratch.row("res", r - 1),
            };
            mtp::set_res_in(e, &res)?;
        }
        mtp::push_cell(e, t, pos + r)?;
    }
    Ok(())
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
        };
        super::step::head(&mut ctx, 1)?;
    }
    e.sess.tokens.extend_from_slice(tokens);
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
