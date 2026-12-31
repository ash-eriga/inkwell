use inkwell_core::{Error, Result};
use inkwell_cuda::{DeviceSlice, VramArena, sys};

use super::InklingEngine;

/// Session state after every prompt token but the last. The final token always
/// replays, because its logits seed decode, so retrying the same prompt costs
/// one token.
pub(super) struct Checkpoint {
    prompt: Vec<u32>,
    arena: VramArena,
    state: DeviceSlice,
    /// Host-RAM snapshot of the SWA visits' KV rings (zero VRAM).
    swa_kv: Vec<u8>,
}

/// Leading `incoming` tokens the checkpoint covers: all of `previous`, or none.
/// At least one token is always left to replay.
fn reusable_len(previous: &[u32], incoming: &[u32]) -> usize {
    if incoming.len() > previous.len() && incoming.starts_with(previous) {
        previous.len()
    } else {
        0
    }
}

fn split_prompt(ids: &[u32]) -> Result<(u32, &[u32])> {
    ids.split_last()
        .map(|(&last, head)| (last, head))
        .ok_or_else(|| Error::Invalid("empty prompt".into()))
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

impl Checkpoint {
    /// Checkpoint the engine, which has just processed exactly `prompt`.
    fn capture(&mut self, engine: &InklingEngine, prompt: &[u32]) -> Result<()> {
        self.invalidate();
        self.copy_state(engine, false)?;
        self.copy_swa_kv(engine, false)?;
        self.prompt.extend_from_slice(prompt);
        Ok(())
    }

    /// Return the engine to the checkpointed position. Full-attention KV, and
    /// sliding-window KV that spans the context, is append-only at absolute
    /// rows, so later tokens only overwrite the convolution histories. A
    /// wrapped SWA ring also needs its rows back.
    fn restore(&mut self, engine: &mut InklingEngine) -> Result<()> {
        let boundary = self.prompt.len();
        let current_pos = engine.pos as usize;
        let swa_cap = engine
            .visits
            .iter()
            .zip(&engine.kv_cap)
            .find(|((layer, _), _)| !engine.cfg.is_full_attn(*layer))
            .map_or(engine.max_ctx, |(_, &c)| c);
        self.copy_state(engine, true)?;
        if swa_ring_overwritten(boundary, current_pos, engine.cfg.swa as usize, swa_cap) {
            self.copy_swa_kv(engine, true)?;
        }
        engine.pos = u32::try_from(boundary)
            .map_err(|_| Error::Invalid("Inkling position exceeds u32".into()))?;
        Ok(())
    }
}

impl InklingEngine {
    pub(crate) fn prefill_logits(&mut self, ids: &[u32], cancelled: &dyn Fn() -> bool) -> Result<Vec<f32>> {
        let (last, head) = split_prompt(ids)?;
        self.prefill_head(head, cancelled)?;
        self.replay_last(last, cancelled)
    }

    /// Prefill every prompt token but the last, without logits.
    fn prefill_head(&mut self, head: &[u32], cancelled: &dyn Fn() -> bool) -> Result<()> {
        if head.is_empty() {
            return Ok(());
        }
        if self.chunk_active() {
            self.check_prefill_cancelled(cancelled)?;
            return self.prefill_interruptible(head, cancelled);
        }
        let step = self.prefill_step_len().max(1);
        for part in head.chunks(step) {
            self.check_prefill_cancelled(cancelled)?;
            self.prefill(part)?;
        }
        Ok(())
    }

    /// Feed the final prompt token and return its logits.
    fn replay_last(&mut self, last: u32, cancelled: &dyn Fn() -> bool) -> Result<Vec<f32>> {
        self.check_prefill_cancelled(cancelled)?;
        self.step_logits(last)
    }

    pub(super) fn check_prefill_cancelled(&self, cancelled: &dyn Fn() -> bool) -> Result<()> {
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
        let (last, head) = split_prompt(ids)?;
        // When MTP is active, skip checkpoint reuse so its FP16 KV cache and
        // `tap_last` stay strictly aligned with the prompt.
        let boundary = if self.mtp.is_some() { 0 } else { reusable_len(&prefix.prompt, ids) };
        if boundary == 0 {
            // The new prompt overwrites the KV rows the checkpoint relies on.
            prefix.invalidate();
            self.reset();
            if !head.is_empty() {
                self.prefill_head(head, cancelled)?;
                prefix.capture(self, head)?;
            }
        } else {
            prefix.restore(self)?;
            // Nothing to capture for a retried prompt: it is already
            // checkpointed at this exact position.
            if boundary < head.len() {
                // `head[boundary]` was the previous prompt's final token and
                // went through the replay path, so replay it the same way;
                // feeding it as prefill would change the kernel path and drift
                // an extension away from a fresh run.
                let _ = self.replay_last(head[boundary], cancelled)?;
                self.prefill_head(&head[boundary + 1..], cancelled)?;
                prefix.capture(self, head)?;
            }
        }
        let logits = self.replay_last(last, cancelled)?;
        Ok((logits, ids.len() - boundary))
    }
}

#[test]
fn checkpoint_before_the_last_token_replays_one_token_on_retry() {
    let prompt = [1, 2, 3];
    let (last, captured) = split_prompt(&prompt).expect("nonempty prompt");
    assert_eq!((last, captured), (3, &[1, 2][..]));
    // An identical retry replays only the final token.
    assert_eq!(prompt.len() - reusable_len(captured, &prompt), 1);
    // Extensions, and a different final token, still reuse the checkpoint.
    assert_eq!(reusable_len(captured, &[1, 2, 3, 4]), 2);
    assert_eq!(reusable_len(captured, &[1, 2, 9]), 2);
    // Shorter or diverging prompts start over.
    assert_eq!(reusable_len(captured, captured), 0);
    assert_eq!(reusable_len(captured, &[1]), 0);
    assert_eq!(reusable_len(captured, &[1, 4, 3]), 0);
}

#[test]
fn one_token_prompts_have_no_checkpoint() {
    let (last, captured) = split_prompt(&[7]).expect("nonempty prompt");
    assert_eq!(last, 7);
    assert!(captured.is_empty());
    assert_eq!(reusable_len(captured, &[7]), 0);
    assert_eq!(reusable_len(captured, &[7, 8]), 0);
    assert!(split_prompt(&[]).is_err());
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
