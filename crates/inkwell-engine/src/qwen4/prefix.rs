use inkwell_core::Result;
use inkwell_cuda::arena::DeviceSlice;

use super::{Engine, MAX_ROWS, MTP_CELL, MTP_KV_POS, prefill, state::{QsaMark, RecState}};
use super::{ladder::PrefixLadder, stash::SessionStash};

pub(super) const MAX_BYTES: usize = 64 * 1024 * 1024;
const MTP_RING_BYTES: usize = MTP_KV_POS * MTP_CELL;

/// Recurrent state at a prefill boundary. Outside a run, `boundary` equals
/// `tokens.len()`, and both are zero when there is nothing to restore.
#[derive(Default)]
pub(super) struct Checkpoint {
    tokens: Vec<u32>,
    boundary: usize,
    bytes: Vec<u8>,
    captured: usize,
    qsa: Vec<(QsaMark, bool)>,
    ple_live: Option<usize>,
    mtp: (usize, usize, usize),
}

pub(super) fn reusable_boundary(checkpoint_tokens: &[u32], incoming: &[u32]) -> usize {
    if incoming.len() > checkpoint_tokens.len() && incoming.starts_with(checkpoint_tokens) {
        checkpoint_tokens.len()
    } else {
        0
    }
}

/// Where to checkpoint a prompt of `len` tokens: the last chunk boundary
/// strictly inside it, so that an exact retry can resume there too.
pub(super) fn capture_boundary(len: usize, rows: usize) -> usize {
    len.saturating_sub(1) / rows * rows
}

/// Where a prompt's reusable state comes from, and how many tokens it covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Source {
    Active(usize),
    Stash(usize),
    Fresh,
}

/// Pick the longest reusable prefix, preferring the live session on a tie.
pub(super) fn reuse_source(active: &[u32], stashed: &[u32], incoming: &[u32]) -> Source {
    let live = reusable_boundary(active, incoming);
    let parked = reusable_boundary(stashed, incoming);
    if parked > live {
        Source::Stash(parked)
    } else if live != 0 {
        Source::Active(live)
    } else {
        Source::Fresh
    }
}

/// Whether a capture of `required` bytes may run. The slot is bounded, and
/// only `growth` (bytes it has yet to allocate) needs host RAM.
pub(super) fn admit_capture(
    required: usize, growth: usize, ring_bytes: usize, make_room: impl FnOnce(usize) -> bool,
) -> bool {
    required <= MAX_BYTES + ring_bytes && (growth == 0 || make_room(growth))
}

fn copy_draft_ring(ctx: usize, reclaim_mtp: bool) -> bool {
    ctx > MTP_KV_POS && !reclaim_mtp
}

/// Clear withheld DeltaNet updates on every recurrent layer: a restored
/// snapshot already holds their folded effect.
fn clear_pending_slots(rec: &mut [Option<RecState>]) {
    for st in rec.iter_mut().flatten() {
        st.pending_slots = 0;
        st.pending_bank = 0;
    }
}

impl Checkpoint {
    #[cfg(test)]
    pub(super) fn synthetic(tokens: Vec<u32>, boundary: usize) -> Self {
        Self { tokens, boundary, ..Self::default() }
    }

    /// The tokens this checkpoint covers.
    pub(super) fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Host bytes the checkpoint's buffers hold.
    pub(super) fn heap_bytes(&self) -> usize {
        self.bytes.capacity()
            + self.tokens.capacity() * size_of::<u32>()
            + self.qsa.capacity() * size_of::<(QsaMark, bool)>()
    }

    /// Bytes still to allocate before the buffers hold these element counts.
    pub(super) fn growth(&self, bytes: usize, tokens: usize, layers: usize) -> usize {
        bytes.saturating_sub(self.bytes.capacity())
            + tokens.saturating_sub(self.tokens.capacity()) * size_of::<u32>()
            + layers.saturating_sub(self.qsa.capacity()) * size_of::<(QsaMark, bool)>()
    }

    /// Allocate the buffers for a capture, leaving the current snapshot
    /// intact. Returns whether the allocation succeeded.
    pub(super) fn reserve(&mut self, bytes: usize, tokens: usize, layers: usize) -> bool {
        let reserved = self.bytes.try_reserve_exact(bytes.saturating_sub(self.bytes.len())).is_ok()
            && self.tokens.try_reserve_exact(tokens.saturating_sub(self.tokens.len())).is_ok()
            && self.qsa.try_reserve_exact(layers.saturating_sub(self.qsa.len())).is_ok();
        if reserved {
            self.bytes.resize(bytes, 0);
        }
        reserved
    }

    /// Forget the snapshot but keep its buffers.
    pub(super) fn clear(&mut self) {
        self.boundary = 0;
        self.tokens.clear();
    }

    /// The checkpoint to keep after `tokens` ran to completion: the new
    /// capture, or the one the run started from.
    pub(super) fn committed(mut self, tokens: &[u32]) -> Option<Self> {
        if self.boundary == 0 {
            return None;
        }
        self.tokens.clear();
        self.tokens.extend_from_slice(&tokens[..self.boundary]);
        Some(self)
    }

    /// The checkpoint to keep after a failed run: the one it started from,
    /// unless a capture began overwriting it. A finished capture is dropped
    /// too, because the session never committed the tokens it covers.
    pub(super) fn surviving(self) -> Option<Self> {
        (self.boundary != 0 && self.boundary == self.tokens.len()).then_some(self)
    }

    /// Drafter ring bytes this checkpoint leaves on the device: a ring that
    /// cannot wrap is append-only, so `bytes` holds no copy of it.
    pub(super) fn device_drafter_bytes(&self, e: &Engine) -> usize {
        if e.reclaim_mtp || copy_draft_ring(e.plan.ctx_cap, e.reclaim_mtp) {
            return 0;
        }
        let (_, head, len) = self.mtp;
        (head + len).min(MTP_KV_POS) * MTP_CELL
    }

    fn planes(&self, e: &Engine) -> Vec<DeviceSlice> {
        let mut planes = Vec::new();
        let mut qsa = self.qsa.iter();
        for (layer, (rec, attn)) in e.plan.rec.iter().zip(&e.plan.attn).enumerate() {
            if let Some(live) = self.ple_live.filter(|_| layer == 1) {
                planes.push(e.plan.ple.as_ref().expect("checkpoint PLE").hist[live]);
            }
            if let Some(rec) = rec {
                planes.extend([rec.state, rec.conv]);
            }
            if let Some(attn) = attn {
                let (mark, on_device) = qsa.next().expect("checkpoint attention layer");
                if *on_device && mark.acc_n != 0 {
                    planes.push(attn.acc_dev);
                }
            }
        }
        if !e.reclaim_mtp {
            planes.push(e.scratch.row("m_res_in", 0));
        }
        if copy_draft_ring(e.plan.ctx_cap, e.reclaim_mtp) {
            planes.push(e.plan.mtp_kv);
        }
        planes
    }

    pub(super) fn begin_capture(&mut self) {
        // A capture in progress overwrites these bytes, so the previous
        // snapshot is no longer restorable if this run fails.
        self.boundary = 0;
        self.qsa.clear();
        self.ple_live = None;
        self.captured = 0;
    }

    fn capture_plane(&mut self, e: &mut Engine, plane: DeviceSlice) -> Result<()> {
        let end = self.captured + plane.len();
        e.download_plane(plane, &mut self.bytes[self.captured..end])?;
        self.captured = end;
        Ok(())
    }

    pub(super) fn capture_layer(&mut self, e: &mut Engine, layer: usize) -> Result<()> {
        e.gpu.streams.compute.synchronize()?;
        e.ring.reset();
        if let Some(ple) = e.plan.ple.as_ref().filter(|_| layer == 1) {
            self.ple_live = Some(ple.live);
            self.capture_plane(e, ple.hist[ple.live])?;
        }
        if e.plan.rec[layer].as_ref().is_some_and(|st| st.pending_slots > 0) {
            e.plan.flush_deltanet_pending(&e.gpu.streams.compute)?;
        }
        if let Some(rec) = &e.plan.rec[layer] {
            for plane in [rec.state, rec.conv] {
                self.capture_plane(e, plane)?;
            }
        }
        if let Some(attn) = &e.plan.attn[layer] {
            let mark = attn.mark();
            let on_device = attn.acc_on_device;
            self.qsa.push((mark, on_device));
            if on_device && mark.acc_n != 0 {
                self.capture_plane(e, attn.acc_dev)?;
            }
        }
        Ok(())
    }

    pub(super) fn finish_capture(&mut self, e: &mut Engine, pos: usize) -> Result<()> {
        self.mtp = (e.sess.mtp_base, e.sess.mtp_head, e.sess.mtp_len);
        if !e.reclaim_mtp {
            e.gpu.streams.compute.synchronize()?;
            e.ring.reset();
            self.capture_plane(e, e.scratch.row("m_res_in", 0))?;
        }
        if copy_draft_ring(e.plan.ctx_cap, e.reclaim_mtp) {
            self.capture_plane(e, e.plan.mtp_kv)?;
        }
        self.boundary = pos;
        Ok(())
    }

    pub(super) fn restore(&self, e: &mut Engine) -> Result<()> {
        e.gpu.streams.compute.synchronize()?;
        e.ring.reset();
        let mut offset = 0;
        for plane in self.planes(e) {
            let end = offset + plane.len();
            e.upload_plane(plane, &self.bytes[offset..end])?;
            offset = end;
        }
        debug_assert_eq!(offset, self.captured);
        clear_pending_slots(&mut e.plan.rec);
        for (at, &(mark, on_device)) in e.plan.attn.iter_mut().flatten().zip(&self.qsa) {
            // Backing cells and completed QSA pools are append-only; discard
            // later seats and pending writeback without copying the prefix.
            at.restore(mark);
            // Batched prefill leaves the host accumulator stale; acc_dev is
            // authoritative when the restored pool has a device-side carry.
            at.acc_on_device = on_device;
        }
        if let (Some(ple), Some(live)) = (&mut e.plan.ple, self.ple_live) {
            ple.live = live;
        }
        (e.sess.mtp_base, e.sess.mtp_head, e.sess.mtp_len) = self.mtp;
        e.sess.tokens.truncate(self.boundary);
        e.sess.prefilled_until = self.boundary;
        Ok(())
    }
}

impl Engine {
    pub(crate) fn prefix_checkpoint_len(&self) -> usize {
        self.prefix.as_ref().map_or(0, |ladder| ladder.newest().tokens.len())
    }

    pub(crate) fn prefill_continuation(&mut self, tokens: &[u32], cancelled: &dyn Fn() -> bool) -> Result<(Vec<f32>, usize)> {
        if tokens.is_empty() {
            return Err(inkwell_core::Error::Invalid("empty prompt".into()));
        }
        super::check_context(self.plan.ctx_cap, 0, tokens.len())?;
        if cancelled() {
            return Err(inkwell_core::Error::Cancelled);
        }
        let rows = self.prefill_rows;
        let capture_at = capture_boundary(tokens.len(), rows);
        if rows <= MAX_ROWS || capture_at == 0 {
            // Too short to match any checkpoint, but it still displaces one.
            let slot = self.prefix.take().map(PrefixLadder::into_newest).unwrap_or_default();
            drop(self.stash_session(slot));
            self.reset_sequence();
            return self.prefill_interruptible(tokens, cancelled).map(|logits| (logits, tokens.len()));
        }
        self.sources.sample_memory(crate::smart_mem::Sample::Immediate);
        if self.prefix_slots > 1 {
            return self.prefill_laddered(tokens, capture_at, cancelled);
        }
        let (slot, boundary) = self.resume_prefix(tokens)?;
        self.prefill_single(tokens, slot, boundary, capture_at, cancelled)
    }

    /// Prefill `tokens` past `boundary` in one run, recapturing `slot` in
    /// place at `capture_at`.
    pub(super) fn prefill_single(
        &mut self, tokens: &[u32], mut slot: Checkpoint, boundary: usize, capture_at: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(Vec<f32>, usize)> {
        let capture = if capture_at != boundary && self.prepare_capture(&mut slot, capture_at) {
            Some((&mut slot, capture_at))
        } else {
            None
        };
        match prefill::run_with_checkpoint(self, &tokens[boundary..], capture, cancelled) {
            Ok(logits) => {
                self.prefix = slot.committed(tokens).map(PrefixLadder::single);
                Ok((logits, tokens.len() - boundary))
            }
            Err(error) => {
                self.prefix = slot.surviving().map(PrefixLadder::single);
                Err(error)
            }
        }
    }

    /// Bring the session to the longest reusable prefix of `tokens`. Returns
    /// its checkpoint and length, or an empty checkpoint and zero after a
    /// reset. Restoring reuses existing bytes, so RAM never gates it.
    fn resume_prefix(&mut self, tokens: &[u32]) -> Result<(Checkpoint, usize)> {
        let slot = self.prefix.take().map(PrefixLadder::into_newest).unwrap_or_default();
        let stashed = self.stash.as_ref().map_or(&[][..], |stash| stash.tokens());
        match reuse_source(&slot.tokens, stashed, tokens) {
            Source::Active(boundary) => {
                if let Err(error) = slot.restore(self) {
                    self.prefix = Some(PrefixLadder::single(slot));
                    return Err(error);
                }
                Ok((slot, boundary))
            }
            Source::Stash(boundary) => {
                // A live session this prompt also extends is a shorter copy
                // of the stashed one, so only an unrelated session is kept.
                let unrelated = reusable_boundary(&slot.tokens, tokens) == 0;
                let resumed = self.swap_stash(unrelated.then_some(slot))?;
                Ok(resumed.map_or_else(|| (Checkpoint::default(), 0), |slot| (slot, boundary)))
            }
            Source::Fresh => {
                let mut slot = self.stash_session(slot);
                self.reset_sequence();
                slot.clear();
                Ok((slot, 0))
            }
        }
    }

    /// Size `slot` for a capture at `capture_at`, reclaiming host RAM (the
    /// stashed session first) only if its buffers must grow. On `false` the
    /// slot's snapshot is untouched.
    pub(super) fn prepare_capture(&mut self, slot: &mut Checkpoint, capture_at: usize) -> bool {
        let mut stash = self.stash.take();
        let ready = self.prepare_slot(slot, capture_at, &mut stash);
        self.stash = stash;
        ready
    }

    /// [`Self::prepare_capture`], dropping only the session in `expendable`
    /// when RAM is short.
    pub(super) fn prepare_slot(
        &self, slot: &mut Checkpoint, capture_at: usize, expendable: &mut Option<SessionStash>,
    ) -> bool {
        // A context that can wrap the drafter ring needs its cells backed up,
        // not just its coordinates. Trunk KV stays append-only at every context.
        let ring_bytes = if copy_draft_ring(self.plan.ctx_cap, self.reclaim_mtp) { MTP_RING_BYTES } else { 0 };
        let device_bytes = ring_bytes
            + self.plan.rec.iter().flatten().map(|s| s.state.len() + s.conv.len()).sum::<usize>()
            + self.plan.attn.iter().flatten().map(|at| at.acc_dev.len()).sum::<usize>()
            + self.plan.ple.as_ref().map_or(0, |ple| ple.hist[0].len())
            + if self.reclaim_mtp { 0 } else { self.scratch.row("m_res_in", 0).len() };
        let layers = self.plan.attn.iter().flatten().count();
        let required = device_bytes + capture_at * size_of::<u32>()
            + layers * size_of::<(QsaMark, bool)>()
            + size_of::<Checkpoint>();
        // Tokens for the whole context are reserved up front: a growing
        // conversation then recaptures without allocating anything.
        let ctx = self.plan.ctx_cap;
        let growth = slot.growth(device_bytes, ctx, layers);
        let admitted = admit_capture(required, growth, ring_bytes, |bytes| {
            self.sources.make_room(bytes, expendable).unwrap_or(false)
        });
        admitted && slot.reserve(device_bytes, ctx, layers)
    }
}

#[test]
fn checkpoint_accepts_divergent_and_shorter_suffixes() {
    let incoming: Vec<_> = (0..1047).collect();
    let checkpoint = &incoming[..768];
    for len in [769, 807, 808, 1047] {
        let mut divergent = incoming[..len].to_vec();
        divergent[768..].fill(2048);
        assert_eq!(reusable_boundary(checkpoint, &divergent), 768);
        divergent[767] = 2048;
        assert_eq!(reusable_boundary(checkpoint, &divergent), 0);
    }
    assert_eq!(reusable_boundary(&[], &incoming), 0);
    assert_eq!(reusable_boundary(checkpoint, &incoming[..768]), 0);
    assert_eq!(reusable_boundary(checkpoint, &incoming[..767]), 0);
}

#[test]
fn restore_clears_withheld_deltanet_updates() {
    let empty = || {
        // SAFETY: tests inspect these zero-length slices as fields only.
        unsafe { DeviceSlice::from_raw(std::ptr::null_mut(), 0) }
    };
    let mut rec = vec![
        None,
        Some(RecState {
            state: empty(),
            conv: empty(),
            pending: empty(),
            pending_bank: 1,
            pending_slots: 3,
            snaps: Vec::new(),
        }),
    ];
    clear_pending_slots(&mut rec);
    let st = rec[1].as_ref().expect("recurrent layer");
    assert_eq!((st.pending_slots, st.pending_bank), (0, 0));
}

#[test]
fn long_context_checkpoints_match_extensions_and_save_the_wrapping_ring() {
    assert!(!copy_draft_ring(8192, false));
    for ctx in [32768, 64000] {
        assert!(copy_draft_ring(ctx, false));
        assert!(!copy_draft_ring(ctx, true));
        for (first, second) in [(5_101, 7_003), (24_013, 25_007)] {
            let tokens: Vec<_> = (0..second).collect();
            let boundary = capture_boundary(first, 256);
            assert_eq!(reusable_boundary(&tokens[..boundary], &tokens), boundary);
        }
    }
}
