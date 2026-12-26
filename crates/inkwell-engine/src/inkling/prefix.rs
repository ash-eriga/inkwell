use inkwell_core::{Error, Result};
use inkwell_cuda::{DeviceSlice, VramArena, sys};

use super::InklingEngine;

pub(super) struct Checkpoint {
    prompt: Vec<u32>,
    arena: VramArena,
    state: DeviceSlice,
    /// Host-RAM snapshot of the 40 SWA visits' `kv_k` + `kv_v` rings (zero VRAM).
    swa_kv: Vec<u8>,
}

fn continuation(previous: &[u32], incoming: &[u32]) -> bool {
    !previous.is_empty() && incoming.len() > previous.len() && incoming.starts_with(previous)
}

fn swa_ring_overwritten(boundary: usize, current_pos: usize, swa: usize, swa_cap: usize) -> bool {
    boundary > 0 && current_pos > boundary + swa_cap.saturating_sub(boundary.min(swa))
}

fn swa_kv_bytes(engine: &InklingEngine) -> usize {
    engine
        .visits
        .iter()
        .enumerate()
        .filter(|(_, &(layer, _))| !engine.cfg.is_full_attn(layer))
        .map(|(v, _)| {
            engine.kv_k[v].len()
                + engine.kv_v[v].len()
                + engine.kv_m.get(v).map_or(0, DeviceSlice::len)
                + engine.kv_pkv_pat.get(v).map_or(0, DeviceSlice::len)
                + engine.kv_pkv_idx.get(v).map_or(0, DeviceSlice::len)
                + engine.kv_pkv_npat.get(v).map_or(0, DeviceSlice::len)
        })
        .sum()
}

impl Checkpoint {
    pub(super) fn new(bytes: usize) -> Result<Self> {
        let mut arena = VramArena::with_capacity(0, bytes)?;
        let state = arena.alloc(bytes)?;
        Ok(Self { prompt: Vec::new(), arena, state, swa_kv: Vec::new() })
    }

    pub(super) fn bytes(&self) -> usize {
        self.arena.cap()
    }

    pub(super) fn invalidate(&mut self) {
        self.prompt.clear();
    }

    fn copy_state(&self, engine: &InklingEngine, restore: bool) -> Result<()> {
        let mut offset = 0;
        for plane in engine.conv_a.iter().chain(&engine.conv_f).chain(&engine.kv_conv) {
            let saved = self.state.range(offset, plane.len());
            let (dst, src) = if restore { (*plane, saved) } else { (saved, *plane) };
            sys::memcpy_async(dst.as_ptr().cast(), src.as_const_ptr().cast(), src.len(),
                sys::MEMCPY_D2D, engine.stream.raw())?;
            offset += plane.len();
        }
        engine.stream.synchronize()
    }

    fn copy_swa_kv(&mut self, engine: &InklingEngine, restore: bool) -> Result<()> {
        let needed = swa_kv_bytes(engine);
        if restore {
            if self.swa_kv.len() != needed {
                return Err(Error::Invalid("SWA checkpoint buffer size mismatch".into()));
            }
        } else if self.swa_kv.len() != needed {
            self.swa_kv.resize(needed, 0);
        }
        let mut offset = 0;
        for (v, &(layer, _)) in engine.visits.iter().enumerate() {
            if engine.cfg.is_full_attn(layer) {
                continue;
            }
            for plane in [
                Some(&engine.kv_k[v]),
                Some(&engine.kv_v[v]),
                engine.kv_m.get(v),
                engine.kv_pkv_pat.get(v),
                engine.kv_pkv_idx.get(v),
                engine.kv_pkv_npat.get(v),
            ]
            .into_iter()
            .flatten()
            {
                let len = plane.len();
                // SAFETY: `self.swa_kv` is sized to the exact sum of all SWA
                // plane byte lengths, and the stream sync below completes all
                // transfers before returning or mutating the host buffer.
                unsafe {
                    if restore {
                        sys::memcpy_async(
                            plane.as_ptr().cast(),
                            self.swa_kv.as_ptr().add(offset).cast(),
                            len,
                            sys::MEMCPY_H2D,
                            engine.stream.raw(),
                        )?;
                    } else {
                        sys::memcpy_async(
                            self.swa_kv.as_mut_ptr().add(offset).cast(),
                            plane.as_const_ptr().cast(),
                            len,
                            sys::MEMCPY_D2H,
                            engine.stream.raw(),
                        )?;
                    }
                }
                offset += len;
            }
        }
        engine.stream.synchronize()
    }
}

impl InklingEngine {
    pub(crate) fn prefill_logits(&mut self, ids: &[u32], cancelled: &dyn Fn() -> bool) -> Result<Vec<f32>> {
        let (&last, prefix) = ids.split_last().ok_or_else(|| Error::Invalid("empty prompt".into()))?;
        let step = self.prefill_step_len().max(1);
        for part in prefix.chunks(step) {
            self.check_prefill_cancelled(cancelled)?;
            self.prefill(part)?;
        }
        self.check_prefill_cancelled(cancelled)?;
        self.step_logits(last)
    }

    fn check_prefill_cancelled(&self, cancelled: &dyn Fn() -> bool) -> Result<()> {
        if !cancelled() { return Ok(()); }
        self.stream.synchronize()?;
        Err(Error::Cancelled)
    }

    pub(crate) fn prefill_continuation(&mut self, ids: &[u32], cancelled: &dyn Fn() -> bool) -> Result<(Vec<f32>, usize)> {
        if ids.is_empty() || ids.len() > self.max_ctx.min(self.cfg.ctx_train as usize) {
            return Err(Error::Invalid("prompt exceeds the Inkling context or is empty".into()));
        }
        let Some(mut prefix) = self.prefix.take() else {
            self.reset();
            return self.prefill_logits(ids, cancelled).map(|logits| (logits, ids.len()));
        };
        let result = self.prefill_from_checkpoint(ids, &mut prefix, cancelled);
        if result.is_err() {
            prefix.invalidate();
        }
        self.prefix = Some(prefix);
        result
    }

    fn prefill_from_checkpoint(
        &mut self, ids: &[u32], prefix: &mut Checkpoint, cancelled: &dyn Fn() -> bool,
    ) -> Result<(Vec<f32>, usize)> {
        let boundary = if continuation(&prefix.prompt, ids) {
            let boundary = prefix.prompt.len();
            let current_pos = self.pos as usize;
            let swa_cap = self
                .visits
                .iter()
                .zip(&self.kv_cap)
                .find(|((layer, _), _)| !self.cfg.is_full_attn(*layer))
                .map_or(self.max_ctx, |(_, &c)| c);
            // Full-attention KV is append-only; convolution histories and any
            // wrapped SWA ring rows overwritten by later tokens must be restored.
            prefix.copy_state(self, true)?;
            if swa_ring_overwritten(boundary, current_pos, self.cfg.swa as usize, swa_cap) {
                prefix.copy_swa_kv(self, true)?;
            }
            self.pos = u32::try_from(boundary)
                .map_err(|_| Error::Invalid("Inkling position exceeds u32".into()))?;
            boundary
        } else {
            self.reset();
            0
        };
        let logits = self.prefill_logits(&ids[boundary..], cancelled)?;
        prefix.copy_state(self, false)?;
        prefix.copy_swa_kv(self, false)?;
        prefix.prompt.clear();
        prefix.prompt.extend_from_slice(ids);
        Ok((logits, ids.len() - boundary))
    }
}

#[test]
fn only_full_prompt_extensions_reuse_the_checkpoint() {
    let previous = [1, 2, 3];
    assert!(continuation(&previous, &[1, 2, 3, 4]));
    assert!(!continuation(&previous, &previous));
    assert!(!continuation(&previous, &[1, 2]));
    assert!(!continuation(&previous, &[1, 2, 4, 5]));
    assert!(!continuation(&[], &previous));
}

#[test]
fn swa_ring_overwritten_tracks_wrap_slack() {
    // Empty boundary never requires an SWA restore.
    assert!(!swa_ring_overwritten(0, 2000, 1024, 1152));
    // Short prefix inside a 1152-row ring: slack is 1152 - 100 = 1052 tokens.
    assert!(!swa_ring_overwritten(100, 1152, 1024, 1152));
    assert!(swa_ring_overwritten(100, 1153, 1024, 1152));
    // Full window prefix: slack is 1152 - 1024 = 128 tokens past boundary.
    assert!(!swa_ring_overwritten(1024, 1152, 1024, 1152));
    assert!(swa_ring_overwritten(1024, 1153, 1024, 1152));
    assert!(!swa_ring_overwritten(2000, 2128, 1024, 1152));
    assert!(swa_ring_overwritten(2000, 2129, 1024, 1152));
    // Zero slack when swa_cap == swa and boundary >= swa.
    assert!(!swa_ring_overwritten(1024, 1024, 1024, 1024));
    assert!(swa_ring_overwritten(1024, 1025, 1024, 1024));
}
