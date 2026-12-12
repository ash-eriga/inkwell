//! The chunked exact prefill: the prompt runs through the same layer-major
//! pass the verify uses, in sub-batches of the engine's row count, with
//! every row committing its `DeltaNet` update (the pending slots fold after
//! each sub-batch). The drafter's window warms alongside, one `push_cell`
//! per prompt token, so the first speculative group conditions on the prompt
//! the way the trunk does.

use inkwell_core::Result;
use inkwell_cuda::qwen4 as k;

use super::mtp;
use super::{Engine, MAX_ROWS};

/// Prefill `tokens`; returns the last token's logits.
///
/// # Errors
/// Any kernel failure.
pub fn run(e: &mut Engine, tokens: &[u32]) -> Result<Vec<f32>> {
    let pos0 = e.sess.tokens.len();
    // the drafter's entry residual: the embedding broadcast at position 0,
    // otherwise the residual after the previous committed token (still in
    // the drafter's input plane from the last pass)
    if pos0 == 0 {
        set_emb_res_in(e, tokens[0])?;
    }
    let mut i = 0usize;
    while i < tokens.len() {
        let b = (tokens.len() - i).min(MAX_ROWS);
        e.pass_no_head(&tokens[i..i + b], pos0 + i)?;
        // every prefill row commits: fold the withheld updates (slots
        // 0..b-2 hold rows 1..b-1)
        if b > 1 {
            mtp::fold(e, b - 1)?;
        }
        // warm the drafter's window: one cell per prompt token, each
        // conditioned on the trunk residual before it
        for r in 0..b {
            if r > 0 {
                let res = e.scratch.row("res", r - 1);
                mtp::set_res_in(e, &res)?;
            }
            mtp::push_cell(e, tokens[i + r], pos0 + i + r)?;
        }
        // carry the last row's residual into the drafter's input plane for
        // the next sub-batch
        let last = e.scratch.row("res", b - 1);
        mtp::set_res_in(e, &last)?;
        i += b;
    }
    // head over the final row only: bring it into the plane's row 0
    let last = e.scratch.row("res", (tokens.len() - 1) % MAX_ROWS);
    let res0 = e.scratch.row("res", 0);
    k::conv_copy(&res0, &last, 8192, &e.gpu.streams.compute)?;
    {
        let mut ctx = super::step::Ctx {
            w: &e.w,
            scratch: &e.scratch,
            ring: &mut e.ring,
            compute: &e.gpu.streams.compute,
            h2d: &e.gpu.streams.h2d,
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
