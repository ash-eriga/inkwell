use inkwell_core::{Error, Result};
use inkwell_cuda::{DeviceSlice, VramArena, sys};

use super::InklingEngine;

pub(super) struct Checkpoint {
    prompt: Vec<u32>,
    arena: VramArena,
    state: DeviceSlice,
}

fn continuation(previous: &[u32], incoming: &[u32]) -> bool {
    !previous.is_empty() && incoming.len() > previous.len() && incoming.starts_with(previous)
}

impl Checkpoint {
    pub(super) fn new(bytes: usize) -> Result<Self> {
        let mut arena = VramArena::with_capacity(0, bytes)?;
        let state = arena.alloc(bytes)?;
        Ok(Self { prompt: Vec::new(), arena, state })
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
            // Forward only appends KV at absolute positions. The convolution
            // histories are the only prefix state overwritten by later tokens.
            prefix.copy_state(self, true)?;
            self.pos = u32::try_from(prefix.prompt.len())
                .map_err(|_| Error::Invalid("Inkling position exceeds u32".into()))?;
            prefix.prompt.len()
        } else {
            self.reset();
            0
        };
        let logits = self.prefill_logits(&ids[boundary..], cancelled)?;
        prefix.copy_state(self, false)?;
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
