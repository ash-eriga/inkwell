//! Startup copy of the Inkling experts from the checkpoint mmaps into host
//! memory: descriptor lookup, bounds-checked projection copy, and the
//! parallel per-layer fill, plus the page-cache decision that follows it.
//!
//! Safe code over plain byte slices, built without CUDA so the CPU gate
//! covers it.

use std::sync::atomic::{AtomicBool, Ordering};

use inkwell_core::{Error, Result};
use inkwell_core::runtime_config::{HostRam, ResourceConfig};
use inkwell_st::{Exl3Tensor, ExpertDesc, ModelDir, TensorEntry};

/// Upper bound on the layer fill threads.
const MAX_FILL_THREADS: usize = 4;
/// Host RAM that must stay available beyond the configured reserve for the
/// checkpoint shards to stay in the page cache.
const SHARD_CACHE_HEADROOM: usize = 2 << 30;

/// Host-RAM backing mode for Inkling's routed experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InklingHostMode {
    /// Pin all experts up front via `cudaHostAlloc` for the zero-copy device
    /// pager path.
    Pinned,
    /// Adaptive evictable `SmartMemory` (or direct SSD reads under
    /// [`HostRam::Off`]) with a small pinned H2D staging ring.
    Paged,
}

/// Requested preload and device-pager flags for [`select_host_mode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HostModeRequest {
    pub(crate) preload: bool,
    pub(crate) dev_pager: bool,
}

/// Choose Inkling's host-RAM backing mode.
///
/// [`InklingHostMode::Pinned`] is allowed only when the caller explicitly
/// asked for `HostRam::All`, host RAM preload, the fused device pager, and
/// the full expert set fits inside the host RAM budget. Every other case —
/// including desktop `HostRam::Auto`, `HostRam::Off`, explicit MiB caps,
/// disabled device pager, or insufficient host RAM — selects
/// [`InklingHostMode::Paged`].
pub(crate) fn select_host_mode(
    required_host: usize,
    available_bytes: usize,
    resources: &ResourceConfig,
    request: HostModeRequest,
) -> InklingHostMode {
    if resources.host_ram_mb == HostRam::All
        && request.preload
        && request.dev_pager
        && required_host <= crate::smart_mem::expert_pin_budget(available_bytes, resources)
    {
        InklingHostMode::Pinned
    } else {
        InklingHostMode::Paged
    }
}

/// Whether the shard page cache must be dropped once the experts are pinned.
/// It is kept only while `available_bytes` exceeds `reserve_bytes` by more
/// than [`SHARD_CACHE_HEADROOM`]; an unreadable (zero) availability drops.
pub(crate) fn should_drop_shard_cache(available_bytes: usize, reserve_bytes: usize) -> bool {
    available_bytes
        .checked_sub(reserve_bytes)
        .is_none_or(|spare| spare <= SHARD_CACHE_HEADROOM)
}

/// Whether shard page-cache pages must be dropped incrementally while copying
/// experts into host memory.
///
/// Returns `true` unless `available_bytes` strictly exceeds
/// `required_host + shard_bytes + reserve_bytes + SHARD_CACHE_HEADROOM`.
/// Overflow or zero availability returns `true`.
pub(crate) fn should_stream_drop_shard_cache(
    available_bytes: usize,
    required_host: usize,
    shard_bytes: usize,
    reserve_bytes: usize,
) -> bool {
    required_host
        .checked_add(shard_bytes)
        .and_then(|sum| sum.checked_add(reserve_bytes))
        .and_then(|sum| sum.checked_add(SHARD_CACHE_HEADROOM))
        .is_none_or(|needed| available_bytes <= needed)
}

/// Resolve an expert's nine checkpoint tensors in blob order:
/// `[gate.trellis, gate.suh, gate.svh, up.trellis, up.suh, up.svh,
/// down.trellis, down.suh, down.svh]`.
///
/// # Errors
/// [`Error::Format`] when any piece tensor is missing from `md`.
pub(crate) fn expert_tensor_entries(md: &ModelDir, desc: &ExpertDesc) -> Result<[TensorEntry; 9]> {
    let fetch = |proj: &Exl3Tensor, piece: &str, id: Option<u32>| -> Result<TensorEntry> {
        id.and_then(|id| md.tensors().get(id as usize))
            .cloned()
            .ok_or_else(|| Error::Format(format!("missing tensor {}.{piece}", proj.base)))
    };
    Ok([
        fetch(&desc.gate, "trellis", Some(desc.gate.trellis))?,
        fetch(&desc.gate, "suh", desc.gate.suh)?,
        fetch(&desc.gate, "svh", desc.gate.svh)?,
        fetch(&desc.up, "trellis", Some(desc.up.trellis))?,
        fetch(&desc.up, "suh", desc.up.suh)?,
        fetch(&desc.up, "svh", desc.up.svh)?,
        fetch(&desc.down, "trellis", Some(desc.down.trellis))?,
        fetch(&desc.down, "suh", desc.down.suh)?,
        fetch(&desc.down, "svh", desc.down.svh)?,
    ])
}

/// Copy one expert's nine tensors into `dst` at the byte offsets `offs`,
/// verifying each piece fits in `dst` and ends inside `dst.len()`.
///
/// # Errors
/// [`Error::Format`] when a read fails or a piece does not fit in `dst`.
pub(crate) fn copy_expert_from_entries(
    md: &ModelDir,
    entries: &[TensorEntry; 9],
    offs: &[usize; 9],
    dst: &mut [u8],
) -> Result<()> {
    let room = dst.len();
    for (entry, &off) in entries.iter().zip(offs) {
        let src = md.data(entry)?;
        let end = off.saturating_add(src.len());
        dst.get_mut(off..end)
            .ok_or_else(|| {
                Error::Format(format!(
                    "{}: {off}..{end} leaves the {room}-byte expert blob",
                    entry.name
                ))
            })?
            .copy_from_slice(src);
    }
    Ok(())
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
