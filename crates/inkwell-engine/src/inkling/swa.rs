//! Device side of the sliding-window KV row mapping: compaction before an
//! append, and the host copy of the live rows a prefix checkpoint needs once
//! compaction can overwrite them (`INKWELL_INK_SWA_BOUNDED=1`).

use inkwell_core::{runtime_config::RuntimeConfig, Error, Result};
use inkwell_cuda::{sys, DeviceSlice};

use super::scratch::OwnedPinned;
use super::InklingEngine;
use crate::swa_window::{append_shift, host_ram_fits, tail_start, KEEP_ROWS};

const KV_HEADS: usize = 8;
/// One FP16 head row: 128 halves.
const ROW_BYTES: usize = 256;
/// Kept bytes of one head.
const HEAD_TAIL_BYTES: usize = KEEP_ROWS * ROW_BYTES;
/// Kept bytes of one K or V arena.
const ARENA_TAIL_BYTES: usize = KV_HEADS * HEAD_TAIL_BYTES;

impl InklingEngine {
    /// Sliding-window arena row of the current position.
    pub(super) fn swa_row(&self) -> usize {
        self.pos as usize - self.swa_base
    }

    /// Whether the sliding-window arenas are shorter than the context, so
    /// their rows are not append-only.
    pub(super) fn swa_is_bounded(&self) -> bool {
        self.swa_cap < self.max_ctx
    }

    /// K and V arenas of every sliding-window visit.
    fn swa_arenas(&self) -> Vec<DeviceSlice> {
        self.visits
            .iter()
            .zip(self.kv_k.iter().zip(&self.kv_v))
            .filter(|(visit, _)| !self.cfg.is_full_attn(visit.0))
            .flat_map(|(_, (k, v))| [*k, *v])
            .collect()
    }

    /// Make room for `n_append` sliding-window rows and return the row of the
    /// first one. The copies are queued on the compute stream, so this must
    /// run before the token's first launch and outside any graph capture.
    ///
    /// # Errors
    /// CUDA failures, or an append no compaction can make room for.
    pub(super) fn reserve_swa_rows(&mut self, n_append: usize) -> Result<usize> {
        let shift = append_shift(self.swa_row(), n_append, self.swa_cap)
            .ok_or_else(|| Error::Invalid("sliding-window KV cannot hold the append".into()))?;
        if shift > 0 {
            let pitch = self.swa_cap * ROW_BYTES;
            for arena in self.swa_arenas() {
                let off = shift * ROW_BYTES;
                let tail = arena.range(off, arena.len() - off);
                arena.copy_2d_d2d(pitch, &tail, pitch, HEAD_TAIL_BYTES, KV_HEADS, &self.stream)?;
            }
            self.swa_base += shift;
        }
        Ok(self.swa_row())
    }
}

#[derive(Clone, Copy)]
enum Transfer {
    Save,
    Restore,
}

/// Pinned host copy of the live sliding-window rows at a checkpoint.
#[derive(Default)]
pub(super) struct SwaTail {
    host: Option<OwnedPinned>,
    /// `swa_base` once the saved rows sit at row 0.
    base: usize,
}

impl SwaTail {
    /// Copy the live rows to host RAM. Returns `false`, releasing the buffer,
    /// when that would cut into the configured host RAM reserve.
    pub(super) fn save(&mut self, engine: &InklingEngine) -> Result<bool> {
        let arenas = engine.swa_arenas();
        let bytes = arenas.len() * ARENA_TAIL_BYTES;
        let reserve = RuntimeConfig::global()?.resources().host_ram_reserve_mib.saturating_mul(1 << 20);
        let missing = if self.host.is_some() { 0 } else { bytes };
        if !host_ram_fits(missing, crate::smart_mem::available_bytes(), reserve) {
            self.host = None;
            return Ok(false);
        }
        if self.host.is_none() {
            self.host = OwnedPinned::new(bytes).ok();
        }
        let Some(host) = &self.host else {
            return Ok(false);
        };
        let start = tail_start(engine.swa_row());
        transfer(engine, &arenas, host, start, Transfer::Save)?;
        self.base = engine.swa_base + start;
        Ok(true)
    }

    /// Put the saved rows back at row 0 and restore the matching base.
    pub(super) fn restore(&self, engine: &mut InklingEngine) -> Result<()> {
        let host = self
            .host
            .as_ref()
            .ok_or_else(|| Error::Invalid("sliding-window checkpoint rows missing".into()))?;
        transfer(engine, &engine.swa_arenas(), host, 0, Transfer::Restore)?;
        engine.swa_base = self.base;
        Ok(())
    }
}

/// Copy [`KEEP_ROWS`] rows per head between the arenas, from row `start`, and
/// the packed host buffer. The stream is drained even on error, so `host` can
/// be released as soon as this returns.
fn transfer(
    engine: &InklingEngine,
    arenas: &[DeviceSlice],
    host: &OwnedPinned,
    start: usize,
    direction: Transfer,
) -> Result<()> {
    let pitch = engine.swa_cap * ROW_BYTES;
    let off = start * ROW_BYTES;
    let queued = arenas.iter().enumerate().try_for_each(|(i, arena)| {
        let dev = arena.range(off, arena.len() - off);
        // SAFETY: `host` holds ARENA_TAIL_BYTES per arena, and
        // `start + KEEP_ROWS <= swa_cap` keeps every head's rows in its arena.
        unsafe {
            let packed = host.as_ptr().add(i * ARENA_TAIL_BYTES);
            match direction {
                Transfer::Save => sys::memcpy_2d_async(
                    packed.cast(), HEAD_TAIL_BYTES, dev.as_const_ptr().cast(), pitch,
                    HEAD_TAIL_BYTES, KV_HEADS, sys::MEMCPY_D2H, engine.stream.raw(),
                ),
                Transfer::Restore => sys::memcpy_2d_async(
                    dev.as_ptr().cast(), pitch, packed.cast_const().cast(), HEAD_TAIL_BYTES,
                    HEAD_TAIL_BYTES, KV_HEADS, sys::MEMCPY_H2D, engine.stream.raw(),
                ),
            }
        }
    });
    let drained = engine.stream.synchronize();
    queued.and(drained)
}
