//! Capture of the target hidden state and QSA KV tap for the DFly2 drafter.

use inkwell_core::{Error, Result};
use inkwell_cuda::arena::{DeviceSlice, VramArena};
use inkwell_cuda::qwen4 as k;
use inkwell_cuda::stream::CudaStream;
use inkwell_cuda::sys;

use super::{Dfly2, H, N_LAYERS, QSA_DENSE, QSA_LAYERS, TAP_CAP, TAP_ROWS};
use crate::qwen4::{Plan, Scratch};

const COMPACT_ROW_BYTES: usize = QSA_DENSE * k::KV_NVFP4_CELL_BYTES;

/// Immutable per-row compact NVFP4 tap captured during `kv_ram` attention waves
/// while each wave still owns its resolved physical seats.
#[derive(Debug)]
pub struct CompactTap {
    /// Per QSA tap layer: `TAP_ROWS * QSA_DENSE * 576` bytes when allocated,
    /// zero-length in FP16 VRAM or pure-identity configurations.
    pub kv: [DeviceSlice; N_LAYERS],
    /// Exact captured cell count per `[q_idx][row_slot]`.
    pub counts: [[usize; TAP_ROWS]; N_LAYERS],
    /// Absolute sequence length (`pos + 1`) captured for `row_slot`.
    pub end_pos: [usize; TAP_ROWS],
    /// Bitmask of QSA tap layers (`0..5`) captured for `row_slot`.
    pub mask: [u32; TAP_ROWS],
}

impl CompactTap {
    #[must_use]
    pub fn empty() -> Self {
        Self {
            kv: [crate::qwen4::plan::empty(); N_LAYERS],
            counts: [[0; TAP_ROWS]; N_LAYERS],
            end_pos: [0; TAP_ROWS],
            mask: [0; TAP_ROWS],
        }
    }

    pub fn alloc(&mut self, perm: &mut VramArena) -> Result<()> {
        for slot in &mut self.kv {
            *slot = perm.alloc(TAP_ROWS * COMPACT_ROW_BYTES)?;
        }
        self.reset();
        Ok(())
    }

    pub fn reset(&mut self) {
        self.counts = [[0; TAP_ROWS]; N_LAYERS];
        self.end_pos = [0; TAP_ROWS];
        self.mask = [0; TAP_ROWS];
    }

    #[must_use]
    pub fn is_allocated(&self) -> bool {
        !self.kv[0].is_empty()
    }

    #[must_use]
    pub fn bytes(&self) -> usize {
        self.kv.iter().map(DeviceSlice::len).sum()
    }

    #[must_use]
    pub fn slot_view(&self, q_idx: usize, row_slot: usize) -> DeviceSlice {
        self.kv[q_idx].range(row_slot * COMPACT_ROW_BYTES, COMPACT_ROW_BYTES)
    }
}

/// Borrowed capture request passed into `kv_ram::Work::attend`.
pub(crate) struct WaveCapture<'a> {
    pub q_idx: usize,
    pub abs_target: Option<usize>,
    pub capture_all: bool,
    pub tap: &'a mut CompactTap,
}

/// Gather selected NVFP4 cells for matching rows inside an active `kv_ram`
/// attention wave using the wave's resolved physical slot IDs before a later
/// wave or speculative rollback can evict those seats.
#[expect(clippy::too_many_arguments, reason = "wave-local capture keeps device borrows explicit")]
pub(crate) fn capture_wave(
    cap: &mut WaveCapture<'_>,
    slab: &DeviceSlice,
    ids: &DeviceSlice,
    active: &[Vec<i32>],
    pos: usize,
    first: usize,
    src_slots: usize,
    id_stride: usize,
    stream: &CudaStream,
) -> Result<()> {
    let stride_b = id_stride * 4;
    for (r, row_cells) in active.iter().enumerate() {
        let abs_pos = pos + first + r;
        let row_slot = if cap.capture_all {
            let slot = first + r;
            if slot >= TAP_ROWS {
                continue;
            }
            slot
        } else if cap.abs_target == Some(abs_pos) {
            0
        } else {
            continue;
        };
        let n_ids = row_cells.len();
        if n_ids == 0 || n_ids > QSA_DENSE {
            return Err(Error::Invalid(format!(
                "dfly2 compact tap cell count {n_ids} out of range 1..={QSA_DENSE}"
            )));
        }
        let end = abs_pos + 1;
        if cap.tap.mask[row_slot] != 0 && cap.tap.end_pos[row_slot] != end {
            return Err(Error::Invalid(format!(
                "dfly2 compact tap slot {row_slot} position mismatch: {} vs {end}",
                cap.tap.end_pos[row_slot]
            )));
        }
        let slot_ids = ids.range(r * stride_b, n_ids * 4);
        let dst = cap.tap.slot_view(cap.q_idx, row_slot);
        k::dfly2_gather_nvfp4(slab, &slot_ids, &dst, n_ids, src_slots, stream)?;
        cap.tap.counts[cap.q_idx][row_slot] = n_ids;
        cap.tap.end_pos[row_slot] = end;
        cap.tap.mask[row_slot] |= 1u32 << cap.q_idx;
    }
    Ok(())
}

/// Copy the committed target row's hidden state and materialize its selected
/// QSA KV into the drafter tap. Prefers the immutable per-row compact NVFP4
/// capture when populated (supporting seat eviction and speculative rollback);
/// otherwise falls back to the identity-mapped KV arena or FP16 VRAM store.
#[expect(clippy::too_many_arguments, reason = "explicit tap indices prevent prefill/verify aliasing")]
pub(crate) fn capture_tap(
    d: &mut Dfly2,
    plan: &Plan,
    scratch: &Scratch,
    stream: &CudaStream,
    target_pos: usize,
    hidden_row: usize,
    sel_slot: usize,
    compact_slot: usize,
) -> Result<()> {
    let end = target_pos + 1;
    let hidden = scratch.row("hidden", hidden_row);
    sys::memcpy_async(
        d.tap_hidden.as_ptr().cast(), hidden.as_const_ptr().cast(),
        H * 4, sys::MEMCPY_D2D, stream.raw(),
    )?;
    let dense = end <= QSA_DENSE;
    let n_ids = if dense { end } else { 2048 + end % 4 };
    if n_ids == 0 || n_ids > TAP_CAP || end > plan.ctx_cap {
        d.tap_ready = false;
        return Ok(());
    }
    let compact = &plan.dfly_compact;
    if compact.is_allocated()
        && compact_slot < TAP_ROWS
        && (compact.mask[compact_slot] & 0x1f) == 0x1f
        && compact.end_pos[compact_slot] == end
    {
        if compact.counts.iter().any(|c| c[compact_slot] != n_ids) {
            d.tap_ready = false;
            crate::qwen4::profile::count("dfly_tap_miss", 1);
            return Ok(());
        }
        for q_idx in 0..QSA_LAYERS.len() {
            let src = compact.slot_view(q_idx, compact_slot);
            k::dfly2_dequant_nvfp4_compact(&src, &d.tap_kv[q_idx], n_ids, stream)?;
        }
        d.tap_n_ids = n_ids;
        d.tap_pos = target_pos;
        d.tap_ready = true;
        crate::qwen4::profile::count("dfly_tap_ready", 1);
        crate::qwen4::profile::count("dfly_tap_compact", 1);
        return Ok(());
    }
    if !dense && (plan.dfly_sel_mask.get() & 0x1f) != 0x1f {
        d.tap_ready = false;
        crate::qwen4::profile::count("dfly_tap_miss", 1);
        return Ok(());
    }
    for (q_idx, &il) in QSA_LAYERS.iter().enumerate() {
        let Some(at) = plan.attn[il].as_ref() else {
            d.tap_ready = false;
            crate::qwen4::profile::count("dfly_tap_miss", 1);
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
                crate::qwen4::profile::count("dfly_tap_miss", 1);
                return Ok(());
            }
            k::dfly2_capture_nvfp4(
                &at.kv, &ids, &d.tap_kv[q_idx], n_ids, src_cells, stream,
            )?;
        } else {
            k::dfly2_capture_fp16(
                &at.kv, &ids, &d.tap_kv[q_idx], n_ids, src_cells, stream,
            )?;
        }
    }
    d.tap_n_ids = n_ids;
    d.tap_pos = target_pos;
    d.tap_ready = true;
    crate::qwen4::profile::count("dfly_tap_ready", 1);
    crate::qwen4::profile::count("dfly_tap_identity", 1);
    Ok(())
}

