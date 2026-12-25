//! Startup copy of the Inkling experts from the checkpoint mmaps into host
//! memory: descriptor lookup, bounds-checked projection copy, and the
//! parallel per-layer fill, plus the page-cache decision that follows it.
//!
//! Safe code over plain byte slices, built without CUDA so the CPU gate
//! covers it.

use std::sync::atomic::{AtomicBool, Ordering};

use inkwell_core::{Error, Result};
use inkwell_st::{Exl3Tensor, ExpertDesc, ModelDir};

/// Upper bound on the layer fill threads.
const MAX_FILL_THREADS: usize = 4;
/// Host RAM that must stay available beyond the configured reserve for the
/// checkpoint shards to stay in the page cache.
const SHARD_CACHE_HEADROOM: usize = 2 << 30;

/// Whether the shard page cache must be dropped once the experts are pinned.
/// It is kept only while `available_bytes` exceeds `reserve_bytes` by more
/// than [`SHARD_CACHE_HEADROOM`]; an unreadable (zero) availability drops.
pub(crate) fn should_drop_shard_cache(available_bytes: usize, reserve_bytes: usize) -> bool {
    available_bytes
        .checked_sub(reserve_bytes)
        .is_none_or(|spare| spare <= SHARD_CACHE_HEADROOM)
}

/// Expert descriptors addressed by `(layer, expert)` in constant time.
pub(crate) struct ExpertIndex<'a> {
    slots: Vec<Option<&'a ExpertDesc>>,
    per_layer: usize,
}

impl<'a> ExpertIndex<'a> {
    /// Index `experts`, in any order. The first descriptor wins when two
    /// name the same expert.
    ///
    /// # Errors
    /// [`Error::Format`] for a descriptor outside `layers` x `per_layer`.
    pub(crate) fn new(experts: &'a [ExpertDesc], layers: usize, per_layer: usize) -> Result<Self> {
        let mut slots = vec![None; layers * per_layer];
        for e in experts {
            let (layer, expert) = (e.layer as usize, e.expert as usize);
            if layer >= layers || expert >= per_layer {
                return Err(Error::Format(format!("expert {layer}.{expert} out of range")));
            }
            slots[layer * per_layer + expert].get_or_insert(e);
        }
        Ok(Self { slots, per_layer })
    }

    /// The descriptor of one expert.
    ///
    /// # Errors
    /// [`Error::Format`] when the checkpoint has no such expert.
    pub(crate) fn get(&self, layer: usize, expert: usize) -> Result<&'a ExpertDesc> {
        if expert >= self.per_layer {
            return Err(Error::Format(format!("expert {layer}.{expert} not classified")));
        }
        layer
            .checked_mul(self.per_layer)
            .and_then(|base| base.checked_add(expert))
            .and_then(|at| self.slots.get(at).copied().flatten())
            .ok_or_else(|| Error::Format(format!("expert {layer}.{expert} not classified")))
    }
}

/// Copy one expert projection into `layer` at `off`: trellis, suh, then svh,
/// back to back. `lens` holds the byte length the blob layout gives each.
///
/// # Errors
/// [`Error::Format`] when a piece is missing, its stored length differs from
/// the layout, or it does not fit in `layer`.
pub(crate) fn copy_projection(
    md: &ModelDir,
    proj: &Exl3Tensor,
    layer: &mut [u8],
    off: usize,
    lens: [usize; 3],
) -> Result<()> {
    let pieces = [("trellis", Some(proj.trellis)), ("suh", proj.suh), ("svh", proj.svh)];
    let mut at = off;
    for ((piece, id), len) in pieces.into_iter().zip(lens) {
        let tensor = id
            .and_then(|id| md.tensors().get(id as usize))
            .ok_or_else(|| Error::Format(format!("missing tensor {}.{piece}", proj.base)))?;
        let src = md.data(tensor)?;
        if src.len() != len {
            return Err(Error::Format(format!(
                "{}.{piece}: {} bytes, expected {len}",
                proj.base,
                src.len()
            )));
        }
        let room = layer.len();
        let end = at.saturating_add(len);
        layer
            .get_mut(at..end)
            .ok_or_else(|| {
                Error::Format(format!("{}.{piece}: {at}..{end} leaves the {room}-byte layer", proj.base))
            })?
            .copy_from_slice(src);
        at = end;
    }
    Ok(())
}

/// Run `fill(index, buffer)` for every layer buffer on up to
/// [`MAX_FILL_THREADS`] threads, each owning one contiguous run of layers.
/// The buffers are disjoint, so the result does not depend on scheduling.
///
/// # Errors
/// An error stops every worker before its next layer. The lowest-layer error
/// raised is returned unchanged; buffer contents are then unspecified.
pub(crate) fn fill_layers<F>(layers: &mut [&mut [u8]], fill: F) -> Result<()>
where
    F: Fn(usize, &mut [u8]) -> Result<()> + Sync,
{
    let per = layers.len().div_ceil(MAX_FILL_THREADS).max(1);
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| -> Result<()> {
        let (stop, fill) = (&stop, &fill);
        let workers: Vec<_> = layers
            .chunks_mut(per)
            .enumerate()
            .map(|(i, chunk)| scope.spawn(move || fill_chunk(i * per, chunk, stop, fill)))
            .collect();
        // Joined in layer order; the scope still joins the rest on an error.
        for worker in workers {
            worker.join().expect("layer fill worker panicked")?;
        }
        Ok(())
    })
}

/// One worker: fill `chunk`, whose first buffer is layer `first`, until done
/// or `stop` is raised.
fn fill_chunk<F>(first: usize, chunk: &mut [&mut [u8]], stop: &AtomicBool, fill: &F) -> Result<()>
where
    F: Fn(usize, &mut [u8]) -> Result<()>,
{
    for (i, layer) in chunk.iter_mut().enumerate() {
        // The flag only cuts work short; joining the threads orders the data.
        if stop.load(Ordering::Relaxed) {
            break;
        }
        fill(first + i, layer).inspect_err(|_| stop.store(true, Ordering::Relaxed))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
