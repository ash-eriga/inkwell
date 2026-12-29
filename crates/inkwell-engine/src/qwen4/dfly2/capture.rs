//! Capture of the target hidden state and QSA KV tap for the DFly2 drafter.

use inkwell_core::Result;
use inkwell_cuda::stream::CudaStream;
use inkwell_cuda::sys;

use super::{Dfly2, H, QSA_DENSE, QSA_LAYERS, TAP_CAP};
use crate::qwen4::{Plan, Scratch};

/// Copy the committed target row's hidden state and selected QSA KV into the
/// drafter tap. Leaves `tap_ready = false` when the target KV mapping is not
/// the identity prefix (wave mode / eviction) or a sparse selection is absent.
pub(crate) fn capture_tap(
    d: &mut Dfly2,
    plan: &Plan,
    scratch: &Scratch,
    stream: &CudaStream,
    target_pos: usize,
    hidden_row: usize,
    sel_slot: usize,
) -> Result<()> {
    let end = target_pos + 1;
    let hidden = scratch.row("hidden", hidden_row);
    sys::memcpy_async(
        d.tap_hidden.as_ptr().cast(), hidden.as_const_ptr().cast(),
        H * 4, sys::MEMCPY_D2D, stream.raw(),
    )?;
    let dense = end <= QSA_DENSE;
    if !dense && (plan.dfly_sel_mask.get() & 0x1f) != 0x1f {
        d.tap_ready = false;
        return Ok(());
    }
    let n_ids = if dense { end } else { 2048 + end % 4 };
    if n_ids == 0 || n_ids > TAP_CAP || end > plan.ctx_cap {
        d.tap_ready = false;
        return Ok(());
    }
    for (q_idx, &il) in QSA_LAYERS.iter().enumerate() {
        let Some(at) = plan.attn[il].as_ref() else {
            d.tap_ready = false;
            return Ok(());
        };
        let (ids, src_cells) = if dense {
            (plan.ids_identity.range(0, n_ids * 4), end)
        } else {
            (plan.dfly_sel[q_idx].range(sel_slot * 2056 * 4, n_ids * 4), end)
        };
        if at.kv_ram.is_some() {
            if !at.kv_ram.as_ref().is_some_and(|ram| ram.identity_through(end)) {
                d.tap_ready = false;
                return Ok(());
            }
            inkwell_cuda::qwen4::dfly2_capture_nvfp4(
                &at.kv, &ids, &d.tap_kv[q_idx], n_ids, src_cells, stream,
            )?;
        } else {
            inkwell_cuda::qwen4::dfly2_capture_fp16(
                &at.kv, &ids, &d.tap_kv[q_idx], n_ids, src_cells, stream,
            )?;
        }
    }
    d.tap_n_ids = n_ids;
    d.tap_pos = target_pos;
    d.tap_ready = true;
    Ok(())
}

