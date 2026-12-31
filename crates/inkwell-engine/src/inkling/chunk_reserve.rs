//! VRAM reservation for chunked prefill. The scratch and the expert staging
//! arena are allocated before the expert pool is sized, so the pool only
//! claims what is left and cannot push prefill onto the serial path.

use inkwell_core::Result;
use inkwell_cuda::{sys, DeviceSlice};
use inkwell_st::ModelDir;

use super::chunk::{ChunkDevice, ChunkScratch, CudaDevice, MOE_STAGE_SLOTS};
use super::residency::max_slot_stride;

/// Smaller chunks to try when the configured one does not fit.
const RETRY_CHUNKS: [usize; 3] = [128, 64, 32];

/// The configured chunk size followed by the smaller retry sizes.
fn chunk_sizes(first: usize) -> impl Iterator<Item = usize> {
    std::iter::once(first).chain(RETRY_CHUNKS.into_iter().filter(move |&c| c < first))
}

/// Measures an allocation sequence without touching the device.
struct SizeProbe;

impl SizeProbe {
    fn slice(bytes: usize) -> DeviceSlice {
        // SAFETY: the slice only carries a length and is never dereferenced
        // or freed.
        unsafe { DeviceSlice::from_raw(std::ptr::null_mut(), bytes) }
    }
}

impl ChunkDevice for SizeProbe {
    fn alloc_f32(&mut self, n: usize) -> Result<DeviceSlice> {
        Ok(Self::slice(n.max(1) * 4))
    }

    fn alloc_bytes(&mut self, n: usize) -> Result<DeviceSlice> {
        Ok(Self::slice(n.max(256)))
    }

    fn free(&mut self, _slice: DeviceSlice) {}
}

impl ChunkScratch {
    /// Device bytes of a `c`-token scratch plus its staging arena, for expert
    /// slots of `max_stride` bytes.
    pub(super) fn required_bytes(c: usize, hidden_loopcd: bool, max_stride: usize) -> usize {
        Self::try_alloc_with(c, hidden_loopcd, &mut SizeProbe).map_or(0, |mut ch| {
            ch.set_stage(SizeProbe::slice(MOE_STAGE_SLOTS * max_stride), MOE_STAGE_SLOTS, 0);
            let bytes = ch.bytes();
            // The probe allocated nothing, so there is nothing to free.
            std::mem::forget(ch);
            bytes
        })
    }

    /// Allocate the staging arena and the largest chunk scratch that fits.
    /// Everything allocated along the way is released when none does.
    pub(super) fn reserve_with<D: ChunkDevice>(
        first: usize,
        hidden_loopcd: bool,
        max_stride: usize,
        dev: &mut D,
    ) -> Option<Self> {
        // The arena depends on the experts only, so one serves every size.
        let stage = dev.alloc_bytes(MOE_STAGE_SLOTS * max_stride).ok()?;
        for c in chunk_sizes(first) {
            if let Some(mut ch) = Self::try_alloc_with(c, hidden_loopcd, dev) {
                ch.set_stage(stage, MOE_STAGE_SLOTS, MOE_STAGE_SLOTS / 2 * max_stride);
                return Some(ch);
            }
        }
        dev.free(stage);
        None
    }
}

/// Reserve chunked prefill for `first`-token chunks, warning once when no
/// size fits and the engine has to prefill serially.
///
/// # Errors
/// Unsupported expert geometry.
pub(super) fn reserve(md: &ModelDir, first: usize, hidden_loopcd: bool) -> Result<Option<ChunkScratch>> {
    let max_stride = max_slot_stride(md)?;
    let chunk = ChunkScratch::reserve_with(first, hidden_loopcd, max_stride, &mut CudaDevice);
    if chunk.is_none() {
        let smallest = chunk_sizes(first).last().unwrap_or(first);
        let free = sys::device_info(0).map_or(0, |i| i.free_mem);
        eprintln!(
            "warning: Inkling chunked prefill disabled: {first}-token chunks requested {} bytes and {smallest}-token chunks {} bytes, but only {free} bytes of VRAM are free. Prompts will prefill serially, about 5x slower. Free VRAM or lower the context size; INKWELL_INK_PREFILL_CHUNK=0 selects serial prefill without this warning.",
            ChunkScratch::required_bytes(first, hidden_loopcd, max_stride),
            ChunkScratch::required_bytes(smallest, hidden_loopcd, max_stride),
        );
    }
    Ok(chunk)
}
