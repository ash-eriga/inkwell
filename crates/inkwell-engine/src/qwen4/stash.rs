//! A host copy of one long session, kept while an unrelated request runs
//! (`INKWELL_Q4_SESSION_STASH=1`).
//!
//! A [`Checkpoint`] owns the recurrent state at its boundary, but relies on
//! the append-only stores (host KV rows, QSA pools and, when the context
//! cannot wrap it, the drafter ring) staying in place. An unrelated prompt
//! overwrites those from position zero, so the stash copies them as well.
//!
//! The stash owns plain bytes only: no device pointers, seats or mappings.
//! A resumed session is always a freshly reset one, plus the copied bytes,
//! plus the ordinary [`Checkpoint::restore`].

use std::ops::Range;

use inkwell_core::runtime_config::{KvMode, RuntimeConfig};
use inkwell_core::Result;
use inkwell_cuda::arena::DeviceSlice;
use inkwell_cuda::qwen4 as k;

use super::prefix::Checkpoint;
use super::state::{AttnState, QSA_POOL, QSA_ROW};
use super::{moe, Engine};

/// Shorter sessions are cheaper to prefill again than to protect.
pub(super) const STASH_MIN_TOKENS: usize = 4096;

/// The stash threshold for this process, or `None` when stashing is off.
/// FP16 KV lives in VRAM and is never stashed.
pub(super) fn min_tokens(runtime: &RuntimeConfig) -> Option<usize> {
    let enabled = runtime.qwen4().residency_policy.session_stash
        && runtime.resources().kv_mode == KvMode::Nvfp4Ram;
    enabled.then_some(STASH_MIN_TOKENS)
}

/// Whether a displaced session of `active` tokens takes the slot from one of
/// `held` tokens (zero when the slot is empty). The longer session wins: it
/// costs the most to prefill again.
pub(super) fn should_stash(active: usize, held: usize, min_tokens: usize) -> bool {
    active >= min_tokens.max(held).max(1)
}

/// Whether `bytes` more fit while leaving `reserve` available.
pub(super) fn has_room(bytes: usize, available: usize, reserve: usize) -> bool {
    available.checked_sub(reserve).is_some_and(|free| bytes <= free)
}

/// Free host memory until `needed` bytes are available: drop the stash first,
/// then ask `reclaim` for the remaining deficit. Returns whether they are.
pub(super) fn free_until<S>(
    needed: usize,
    stash: &mut Option<S>,
    mut available: impl FnMut() -> usize,
    reclaim: impl FnOnce(usize),
) -> bool {
    let mut free = available();
    if free >= needed {
        return true;
    }
    if let Some(held) = stash.take() {
        drop(held);
        free = available();
        if free >= needed {
            return true;
        }
    }
    reclaim(needed - free);
    available() >= needed
}

/// Where each plane sits in a [`Payload`]: every layer's KV rows, then every
/// layer's QSA pools, then the drafter cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Layout {
    layers: usize,
    kv: usize,
    qsa: usize,
    drafter: usize,
}

impl Layout {
    /// The planes of `layers` full-attention layers holding `boundary` cells,
    /// and `drafter` bytes of drafter ring.
    pub(super) fn new(layers: usize, boundary: usize, drafter: usize) -> Self {
        Self {
            layers,
            kv: boundary * k::KV_NVFP4_CELL_BYTES,
            qsa: boundary / QSA_POOL * QSA_ROW,
            drafter,
        }
    }

    pub(super) fn bytes(self) -> usize {
        self.layers * (self.kv + self.qsa) + self.drafter
    }

    fn kv_range(self, layer: usize) -> Range<usize> {
        layer * self.kv..(layer + 1) * self.kv
    }

    fn qsa_range(self, layer: usize) -> Range<usize> {
        let start = self.layers * self.kv + layer * self.qsa;
        start..start + self.qsa
    }

    fn drafter_range(self) -> Range<usize> {
        self.bytes() - self.drafter..self.bytes()
    }
}

/// The copied append-only stores, in one allocation so that dropping it
/// returns the memory to the system at once.
pub(super) struct Payload {
    layout: Layout,
    bytes: Vec<u8>,
}

impl Payload {
    /// A zeroed payload, or `None` when the host cannot allocate it.
    pub(super) fn new(layout: Layout) -> Option<Self> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(layout.bytes()).ok()?;
        bytes.resize(layout.bytes(), 0);
        Some(Self { layout, bytes })
    }

    /// Copy every layer's host KV rows, landing pending writebacks first.
    pub(super) fn copy_rows_out(&mut self, attn: &mut [Option<AttnState>]) -> Result<()> {
        let rams = attn.iter_mut().flatten().filter_map(|at| at.kv_ram.as_mut());
        for (layer, ram) in rams.enumerate() {
            ram.retire_all()?;
            self.bytes[self.layout.kv_range(layer)].copy_from_slice(&ram.bytes[..self.layout.kv]);
        }
        Ok(())
    }

    /// Copy the rows back into committed host KV.
    pub(super) fn copy_rows_in(&self, attn: &mut [Option<AttnState>]) {
        let rams = attn.iter_mut().flatten().filter_map(|at| at.kv_ram.as_mut());
        for (layer, ram) in rams.enumerate() {
            ram.bytes[..self.layout.kv].copy_from_slice(&self.bytes[self.layout.kv_range(layer)]);
        }
    }

    pub(super) fn qsa(&self, layer: usize) -> &[u8] {
        &self.bytes[self.layout.qsa_range(layer)]
    }

    pub(super) fn qsa_mut(&mut self, layer: usize) -> &mut [u8] {
        &mut self.bytes[self.layout.qsa_range(layer)]
    }

    pub(super) fn drafter(&self) -> &[u8] {
        &self.bytes[self.layout.drafter_range()]
    }

    pub(super) fn drafter_mut(&mut self) -> &mut [u8] {
        &mut self.bytes[self.layout.drafter_range()]
    }
}

/// One stashed session.
pub(super) struct SessionStash {
    checkpoint: Checkpoint,
    payload: Payload,
}

impl SessionStash {
    pub(super) fn new(checkpoint: Checkpoint, payload: Payload) -> Self {
        Self { checkpoint, payload }
    }

    /// The tokens the session resumes after.
    pub(super) fn tokens(&self) -> &[u32] {
        self.checkpoint.tokens()
    }

    /// Host bytes that dropping the stash frees.
    pub(super) fn stash_bytes(&self) -> usize {
        self.payload.bytes.capacity() + self.checkpoint.heap_bytes()
    }
}

impl Engine {
    /// Stash the live session behind `slot` before an unrelated prompt resets
    /// it. Returns the checkpoint whose buffers the next capture may reuse:
    /// an empty one after stashing, else `slot` itself.
    ///
    /// Stashing is an optimization, so a shortage or a failed copy skips it.
    pub(super) fn stash_session(&mut self, slot: Checkpoint) -> Checkpoint {
        let Some(min_tokens) = self.stash_min_tokens else {
            return slot;
        };
        let boundary = slot.tokens().len();
        let held = self.stash.as_ref().map_or(0, |stash| stash.tokens().len());
        if !should_stash(boundary, held, min_tokens) {
            return slot;
        }
        let layers = self.plan.attn.iter().flatten().count();
        let layout = Layout::new(layers, boundary, slot.device_drafter_bytes(self));
        let Ok(reserve) = moe::host_reserve() else {
            return slot;
        };
        let replaced = self.stash.as_ref().map_or(0, SessionStash::stash_bytes);
        let available = moe::mem_available().saturating_add(replaced);
        if !has_room(layout.bytes() + slot.heap_bytes(), available, reserve) {
            return slot;
        }
        self.stash = None;
        if let Ok(Some(payload)) = self.copy_stores_out(layout) {
            self.stash = Some(SessionStash::new(slot, payload));
            return Checkpoint::default();
        }
        slot
    }

    /// Replace the live session with the stashed one, stashing `outgoing`
    /// in its place when that qualifies.
    ///
    /// Returns `None`, with the sequence reset, when the host can no longer
    /// hold the session's KV rows.
    pub(super) fn swap_stash(&mut self, outgoing: Option<Checkpoint>) -> Result<Option<Checkpoint>> {
        let incoming = self.stash.take();
        if let Some(slot) = outgoing {
            drop(self.stash_session(slot));
        }
        self.reset_sequence();
        let Some(SessionStash { checkpoint, payload }) = incoming else {
            return Ok(None);
        };
        if self.ensure_host_kv(checkpoint.tokens().len()).is_err() {
            return Ok(None);
        }
        if let Err(error) = self.load_session(&checkpoint, &payload) {
            self.reset_sequence();
            return Err(error);
        }
        Ok(Some(checkpoint))
    }

    fn copy_stores_out(&mut self, layout: Layout) -> Result<Option<Payload>> {
        let Some(mut payload) = Payload::new(layout) else {
            return Ok(None);
        };
        self.gpu.streams.compute.synchronize()?;
        self.ring.reset();
        payload.copy_rows_out(&mut self.plan.attn)?;
        for (layer, plane) in self.qsa_planes(layout).into_iter().enumerate() {
            self.download_plane(plane, payload.qsa_mut(layer))?;
        }
        if layout.drafter != 0 {
            let cells = self.plan.mtp_kv.range(0, layout.drafter);
            self.download_plane(cells, payload.drafter_mut())?;
        }
        Ok(Some(payload))
    }

    /// Copy a stashed session into a freshly reset engine whose host KV rows
    /// are committed, then run the ordinary checkpoint restore.
    fn load_session(&mut self, checkpoint: &Checkpoint, payload: &Payload) -> Result<()> {
        self.gpu.streams.compute.synchronize()?;
        self.ring.reset();
        payload.copy_rows_in(&mut self.plan.attn);
        for (layer, plane) in self.qsa_planes(payload.layout).into_iter().enumerate() {
            self.upload_plane(plane, payload.qsa(layer))?;
        }
        if payload.layout.drafter != 0 {
            let cells = self.plan.mtp_kv.range(0, payload.layout.drafter);
            self.upload_plane(cells, payload.drafter())?;
        }
        // `restore` only truncates the committed tokens, and both positions
        // and the Engram window are read from them.
        self.sess.tokens.extend_from_slice(checkpoint.tokens());
        checkpoint.restore(self)
    }

    /// The completed QSA pools of every full-attention layer.
    fn qsa_planes(&self, layout: Layout) -> Vec<DeviceSlice> {
        self.plan.attn.iter().flatten().map(|at| at.qsa.range(0, layout.qsa)).collect()
    }
}
