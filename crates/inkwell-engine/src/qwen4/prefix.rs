use inkwell_core::{Result, runtime_config::RuntimeConfig};
use inkwell_cuda::{arena::DeviceSlice, sys};

use super::{Engine, MAX_ROWS, MTP_CELL, MTP_KV_POS, moe, prefill, state::QsaMark};

const MAX_BYTES: usize = 64 * 1024 * 1024;
const MTP_RING_BYTES: usize = MTP_KV_POS * MTP_CELL;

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

fn reusable_boundary(checkpoint_tokens: &[u32], incoming: &[u32]) -> usize {
    if incoming.len() > checkpoint_tokens.len() && incoming.starts_with(checkpoint_tokens) {
        checkpoint_tokens.len()
    } else {
        0
    }
}

fn fits(bytes: usize, allocated: usize, available: usize, reserve: usize, ring_bytes: usize) -> bool {
    bytes <= MAX_BYTES + ring_bytes
        && available >= reserve.saturating_add(bytes.saturating_sub(allocated))
}

pub(super) fn copy_draft_ring(ctx: usize, reclaim_mtp: bool) -> bool {
    ctx > MTP_KV_POS && !reclaim_mtp
}

impl Checkpoint {
    pub(super) fn boundary(&self) -> usize { self.boundary }
    pub(super) fn bytes(&self) -> &[u8] { &self.bytes }
    pub(super) fn bytes_mut(&mut self) -> &mut [u8] { &mut self.bytes }
    pub(super) fn qsa(&self) -> &[(QsaMark, bool)] { &self.qsa }
    pub(super) fn ple_live(&self) -> Option<usize> { self.ple_live }
    pub(super) fn mtp(&self) -> (usize, usize, usize) { self.mtp }

    pub(super) fn prepare_from_disk(
        &mut self,
        device_bytes: usize,
        boundary: usize,
        ple_live: Option<usize>,
        mtp: (usize, usize, usize),
        qsa: Vec<(QsaMark, bool)>,
    ) {
        self.bytes.resize(device_bytes, 0);
        self.captured = device_bytes;
        self.boundary = boundary;
        self.ple_live = ple_live;
        self.mtp = mtp;
        self.qsa = qsa;
    }

    pub(super) fn set_tokens(&mut self, tokens: &[u32]) {
        self.tokens.clear();
        self.tokens.extend_from_slice(tokens);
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
    pub(crate) fn prefix_checkpoint_len(&self) -> usize {
        self.prefix.as_ref().map_or(0, |slot| slot.tokens.len())
    }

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
        let required = device_bytes + capture_at * size_of::<u32>()
            + attention_layers * size_of::<(QsaMark, bool)>()
            + size_of::<Checkpoint>();
        let reserve = RuntimeConfig::global()?.resources().host_ram_reserve_mib.saturating_mul(1024 * 1024);
        let allocated = self.prefix.as_ref().map_or(0, |slot|
            slot.bytes.capacity() + slot.tokens.capacity() * size_of::<u32>()
                + slot.qsa.capacity() * size_of::<(QsaMark, bool)>() + size_of::<Checkpoint>()
        );
        let mut slot = self.prefix.take().unwrap_or_default();
        let mut boundary = reusable_boundary(&slot.tokens, tokens);
        let mut disk_promote: Option<usize> = None;
        let can_cache_ram = fits(required, allocated, moe::mem_available(), reserve, ring_bytes);
        let mut disk_restored = false;
        if boundary == 0 {
            if let Some(store) = self.disk_prefix.take() {
                match store.lookup_or_promote(tokens) {
                    crate::prefix_disk::Lookup::Hit(hit) => {
                        let slot_opt = can_cache_ram.then_some(&mut slot);
                        let restored = super::prefix_disk::restore(self, slot_opt, &hit, tokens)
                            .unwrap_or(false);
                        if restored {
                            boundary = hit.boundary;
                            disk_restored = true;
                        } else {
                            store.warn_corrupt(std::path::Path::new("qwen4"), "checkpoint geometry mismatch");
                        }
                    }
                    crate::prefix_disk::Lookup::Promote(target) => {
                        if target > 0 && target <= capture_at {
                            disk_promote = Some(target);
                        }
                    }
                    crate::prefix_disk::Lookup::Miss => {}
                }
                self.disk_prefix = Some(store);
            }
            if !disk_restored {
                self.reset_sequence();
            }
        } else if can_cache_ram {
            slot.restore(self)?;
            if let Some(store) = self.disk_prefix.take() {
                let lookup = store.lookup_or_promote(tokens);
                self.disk_prefix = Some(store);
                match lookup {
                    crate::prefix_disk::Lookup::Promote(target)
                        if target == boundary && slot.boundary == boundary =>
                    {
                        if let Err(err) = super::prefix_disk::save(self, &slot, tokens) {
                            if let Some(store) = self.disk_prefix.as_ref() {
                                store.warn_corrupt(std::path::Path::new("qwen4"), &err.to_string());
                            }
                        }
                    }
                    crate::prefix_disk::Lookup::Promote(target)
                        if target > boundary && target <= capture_at =>
                    {
                        disk_promote = Some(target);
                    }
                    crate::prefix_disk::Lookup::Hit(_)
                    | crate::prefix_disk::Lookup::Promote(_)
                    | crate::prefix_disk::Lookup::Miss => {}
                }
            }
        } else {
            self.reset_sequence();
            boundary = 0;
        }
        if !can_cache_ram {
            let logits = prefill::run_with_checkpoint(self, &tokens[boundary..], None, cancelled)?;
            return Ok((logits, tokens.len() - boundary));
        }
        let target_at = disk_promote.unwrap_or(capture_at);
        let capture = if target_at == boundary {
            None
        } else if slot.bytes.try_reserve_exact(device_bytes.saturating_sub(slot.bytes.len())).is_ok()
            && slot.tokens.try_reserve_exact(target_at.saturating_sub(slot.tokens.len())).is_ok()
            && slot.qsa.try_reserve_exact(attention_layers.saturating_sub(slot.qsa.len())).is_ok()
        {
            slot.bytes.resize(device_bytes, 0);
            Some((&mut slot, target_at))
        } else {
            slot.boundary = 0;
            None
        };
        let logits = prefill::run_with_checkpoint(self, &tokens[boundary..], capture, cancelled)?;
        if slot.boundary != 0 {
            if let Some(promote_at) = disk_promote {
                if slot.boundary == promote_at {
                    if let Err(err) = super::prefix_disk::save(self, &slot, tokens) {
                        if let Some(store) = self.disk_prefix.as_ref() {
                            store.warn_corrupt(std::path::Path::new("qwen4"), &err.to_string());
                        }
                    }
                }
            }
            slot.tokens.clear();
            slot.tokens.extend_from_slice(&tokens[..slot.boundary]);
            self.prefix = Some(slot);
        }
        Ok((logits, tokens.len() - boundary))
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
            assert_eq!(reusable_boundary(&tokens[..boundary], &tokens), boundary);
        }
    }
}
