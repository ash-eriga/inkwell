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
    pub(crate) fn prefix_checkpoint_len(&self) -> usize {
        self.prefix.as_ref().map_or(0, |p| p.prompt.len())
    }

    fn prefill_range(&mut self, ids: &[u32], cancelled: &dyn Fn() -> bool) -> Result<()> {
        let step = self.prefill_step_len().max(1);
        for part in ids.chunks(step) {
            self.check_prefill_cancelled(cancelled)?;
            self.prefill(part)?;
        }
        Ok(())
    }

    pub(crate) fn prefill_logits(&mut self, ids: &[u32], cancelled: &dyn Fn() -> bool) -> Result<Vec<f32>> {
        let (&last, prefix) = ids.split_last().ok_or_else(|| Error::Invalid("empty prompt".into()))?;
        self.prefill_range(prefix, cancelled)?;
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
        let mut disk_promote: Option<usize> = None;
        let boundary = if continuation(&prefix.prompt, ids) {
            // Forward only appends KV at absolute positions. The convolution
            // histories are the only prefix state overwritten by later tokens.
            prefix.copy_state(self, true)?;
            self.pos = u32::try_from(prefix.prompt.len())
                .map_err(|_| Error::Invalid("Inkling position exceeds u32".into()))?;
            let at = prefix.prompt.len();
            if let Some(store) = self.disk_prefix.take() {
                let lookup = store.lookup_or_promote(ids);
                self.disk_prefix = Some(store);
                match lookup {
                    crate::prefix_disk::Lookup::Promote(target) if target == at => {
                        if let Err(err) = super::prefix_disk::save(self, &ids[..at]) {
                            if let Some(store) = self.disk_prefix.as_ref() {
                                store.warn_corrupt(std::path::Path::new("inkling"), &err.to_string());
                            }
                        }
                    }
                    crate::prefix_disk::Lookup::Promote(target)
                        if target > at && target <= ids.len() =>
                    {
                        disk_promote = Some(target);
                    }
                    crate::prefix_disk::Lookup::Hit(_)
                    | crate::prefix_disk::Lookup::Promote(_)
                    | crate::prefix_disk::Lookup::Miss => {}
                }
            }
            at
        } else {
            let mut restored = None;
            if let Some(store) = self.disk_prefix.take() {
                match store.lookup_or_promote(ids) {
                    crate::prefix_disk::Lookup::Hit(hit) => {
                        if super::prefix_disk::restore(self, &hit).unwrap_or(false) {
                            restored = Some(hit.boundary);
                        } else {
                            store.warn_corrupt(std::path::Path::new("inkling"), "checkpoint geometry mismatch");
                        }
                    }
                    crate::prefix_disk::Lookup::Promote(target) => {
                        if target > 0 && target <= ids.len() {
                            disk_promote = Some(target);
                        }
                    }
                    crate::prefix_disk::Lookup::Miss => {}
                }
                self.disk_prefix = Some(store);
            }
            if let Some(at) = restored {
                at
            } else {
                self.reset();
                0
            }
        };
        let logits = if let Some(target) = disk_promote.filter(|&t| t > boundary && t < ids.len()) {
            self.prefill_range(&ids[boundary..target], cancelled)?;
            if let Err(err) = super::prefix_disk::save(self, &ids[..target]) {
                if let Some(store) = self.disk_prefix.as_ref() {
                    store.warn_corrupt(std::path::Path::new("inkling"), &err.to_string());
                }
            }
            self.prefill_logits(&ids[target..], cancelled)?
        } else {
            let logits = self.prefill_logits(&ids[boundary..], cancelled)?;
            if disk_promote == Some(ids.len()) {
                if let Err(err) = super::prefix_disk::save(self, ids) {
                    if let Some(store) = self.disk_prefix.as_ref() {
                        store.warn_corrupt(std::path::Path::new("inkling"), &err.to_string());
                    }
                }
            }
            logits
        };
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
