use inkwell_core::{Result, runtime_config::RuntimeConfig};
use inkwell_cuda::{arena::DeviceSlice, sys};

use super::{Engine, MAX_ROWS, MTP_CELL, MTP_KV_POS, moe, prefill, state::QsaMark};

const MAX_BYTES: usize = 64 * 1024 * 1024;
const MTP_RING_BYTES: usize = MTP_KV_POS * MTP_CELL;

#[derive(Default)]
pub(super) struct Checkpoint {
    prompt: Vec<u32>,
    boundary: usize,
    bytes: Vec<u8>,
    captured: usize,
    qsa: Vec<(QsaMark, bool)>,
    ple_live: Option<usize>,
    mtp: (usize, usize, usize),
}

fn reusable_boundary(previous: &[u32], incoming: &[u32], boundary: usize) -> usize {
    // A shared system prompt is not a continuation of the previous request.
    if boundary != 0 && boundary <= previous.len() && incoming.len() > previous.len()
        && incoming.starts_with(previous)
    {
        boundary
    } else {
        0
    }
}

fn fits(bytes: usize, allocated: usize, available: usize, reserve: usize, ring_bytes: usize) -> bool {
    bytes <= MAX_BYTES + ring_bytes
        && available >= reserve.saturating_add(bytes.saturating_sub(allocated))
}

fn copy_draft_ring(ctx: usize, reclaim_mtp: bool) -> bool {
    ctx > MTP_KV_POS && !reclaim_mtp
}

impl Checkpoint {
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
        self.qsa.clear();
        self.ple_live = None;
        self.captured = 0;
    }

    fn capture_plane(&mut self, e: &mut Engine, plane: DeviceSlice) -> Result<()> {
        let stream = &e.gpu.streams.compute;
        let len = plane.len();
        let stage = e.ring.alloc(len)?;
        sys::memcpy_async(stage.ptr().cast(), plane.as_const_ptr().cast(), len,
            sys::MEMCPY_D2H, stream.raw())?;
        stream.synchronize()?;
        let end = self.captured + len;
        self.bytes[self.captured..end].copy_from_slice(&stage.as_slice()[..len]);
        self.captured = end;
        e.ring.reset();
        Ok(())
    }

    pub(super) fn capture_layer(&mut self, e: &mut Engine, layer: usize) -> Result<()> {
        e.gpu.streams.compute.synchronize()?;
        e.ring.reset();
        if let Some(ple) = e.plan.ple.as_ref().filter(|_| layer == 1) {
            self.ple_live = Some(ple.live);
            self.capture_plane(e, ple.hist[ple.live])?;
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

    fn restore(&mut self, e: &mut Engine) -> Result<()> {
        let stream = &e.gpu.streams.compute;
        stream.synchronize()?;
        e.ring.reset();
        let mut offset = 0;
        for plane in self.planes(e) {
            let len = plane.len();
            let mut stage = e.ring.alloc(len)?;
            stage.as_mut_slice()[..len].copy_from_slice(&self.bytes[offset..offset + len]);
            sys::memcpy_async(plane.as_ptr().cast(), stage.ptr().cast(), len,
                sys::MEMCPY_H2D, stream.raw())?;
            stream.synchronize()?;
            e.ring.reset();
            offset += len;
        }
        debug_assert_eq!(offset, self.captured);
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
    pub(crate) fn prefill_continuation(&mut self, tokens: &[u32], cancelled: &dyn Fn() -> bool) -> Result<(Vec<f32>, usize)> {
        if tokens.is_empty() {
            return Err(inkwell_core::Error::Invalid("empty prompt".into()));
        }
        super::check_context(self.plan.ctx_cap, 0, tokens.len())?;
        let rows = self.prefill_rows;
        let capture_at = tokens.len() / rows * rows;
        if rows <= MAX_ROWS || capture_at == 0 {
            self.reset_sequence();
            return self.prefill_interruptible(tokens, cancelled).map(|logits| (logits, tokens.len()));
        }
        self.sources.sample_memory(crate::smart_mem::Sample::Immediate);
        // A context that can wrap the drafter ring needs its cells backed up,
        // not just its coordinates. Trunk KV stays append-only at every context.
        let ring_bytes = if copy_draft_ring(self.plan.ctx_cap, self.reclaim_mtp) { MTP_RING_BYTES } else { 0 };
        let device_bytes = ring_bytes
            + self.plan.rec.iter().flatten().map(|s| s.state.len() + s.conv.len()).sum::<usize>()
            + self.plan.attn.iter().flatten().map(|at| at.acc_dev.len()).sum::<usize>()
            + self.plan.ple.as_ref().map_or(0, |ple| ple.hist[0].len())
            + if self.reclaim_mtp { 0 } else { self.scratch.row("m_res_in", 0).len() };
        let attention_layers = self.plan.attn.iter().flatten().count();
        let required = device_bytes + self.plan.ctx_cap * size_of::<u32>()
            + attention_layers * size_of::<(QsaMark, bool)>()
            + size_of::<Checkpoint>();
        let reserve = RuntimeConfig::global()?.resources().host_ram_reserve_mib.saturating_mul(1024 * 1024);
        let allocated = self.prefix.as_ref().map_or(0, |slot|
            slot.bytes.capacity() + slot.prompt.capacity() * size_of::<u32>()
                + slot.qsa.capacity() * size_of::<(QsaMark, bool)>() + size_of::<Checkpoint>()
        );
        if !fits(required, allocated, moe::mem_available(), reserve, ring_bytes) {
            self.reset_sequence();
            return prefill::run_interruptible(self, tokens, cancelled).map(|logits| (logits, tokens.len()));
        }
        let mut slot = self.prefix.take().unwrap_or_default();
        let boundary = reusable_boundary(&slot.prompt, tokens, slot.boundary);
        if boundary == 0 {
            self.reset_sequence();
        } else {
            slot.restore(self)?;
        }
        let capture = if capture_at == boundary {
            None
        } else if slot.bytes.try_reserve_exact(device_bytes.saturating_sub(slot.bytes.len())).is_ok()
            && slot.prompt.try_reserve_exact(self.plan.ctx_cap.saturating_sub(slot.prompt.len())).is_ok()
            && slot.qsa.try_reserve_exact(attention_layers.saturating_sub(slot.qsa.len())).is_ok()
        {
            slot.bytes.resize(device_bytes, 0);
            Some((&mut slot, capture_at))
        } else {
            slot.boundary = 0;
            None
        };
        let logits = prefill::run_with_checkpoint(self, &tokens[boundary..], capture, cancelled)?;
        if slot.boundary != 0 {
            slot.prompt.clear();
            slot.prompt.extend_from_slice(tokens);
            self.prefix = Some(slot);
        }
        Ok((logits, tokens.len() - boundary))
    }
}

#[test]
fn exact_extension_reuses_only_the_checkpoint_boundary() {
    let previous: Vec<_> = (0..808).collect();
    let incoming: Vec<_> = (0..1047).collect();
    let third: Vec<_> = (0..1147).collect();
    assert_eq!(reusable_boundary(&previous, &incoming, 768), 768);
    assert_eq!(reusable_boundary(&incoming, &third, 1024), 1024);
    assert_eq!(reusable_boundary(&previous, &incoming, 0), 0);
    assert_eq!(reusable_boundary(&previous, &incoming, 809), 0);
    assert_eq!(reusable_boundary(&previous, &incoming[..808], 768), 0);
    assert_eq!(reusable_boundary(&previous, &incoming[..807], 768), 0);
    let mut unrelated = incoming.clone();
    unrelated[807] = 2048;
    assert_eq!(reusable_boundary(&previous, &unrelated, 768), 0);
    unrelated[0] = 2048;
    assert_eq!(reusable_boundary(&previous, &unrelated, 768), 0);
}

#[test]
fn snapshot_requires_both_a_bounded_slot_and_spare_ram() {
    let reserve = 3072 * 1024 * 1024;
    for ring in [0, MTP_RING_BYTES] {
        let limit = MAX_BYTES + ring;
        assert!(fits(limit, 0, reserve + limit, reserve, ring));
        assert!(!fits(limit, 0, reserve + limit - 1, reserve, ring));
        assert!(!fits(limit + 1, 0, usize::MAX, reserve, ring));
        assert!(fits(limit, limit, reserve, reserve, ring));
        assert!(!fits(limit, limit, reserve - 1, reserve, ring));
    }
}

#[test]
fn long_context_checkpoints_match_extensions_and_save_the_wrapping_ring() {
    assert!(!copy_draft_ring(8192, false));
    for ctx in [32768, 64000] {
        assert!(copy_draft_ring(ctx, false));
        assert!(!copy_draft_ring(ctx, true));
        for (first, second) in [(5_101, 7_003), (24_013, 25_007)] {
            let tokens: Vec<_> = (0..second).collect();
            let boundary = tokens[..first].len() / 256 * 256;
            assert_eq!(reusable_boundary(&tokens[..first], &tokens, boundary), boundary);
        }
    }
}
