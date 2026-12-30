use inkwell_core::{Error, Result};
use inkwell_cuda::arena::{DeviceSlice, PinnedRing};
use inkwell_cuda::{qwen4 as k, stream::CudaStream, sys};

use super::{Attention, B, Layer, Work, profile, upload_ids};

/// Minimum overflowing tiles in a macro-block before rotating one full KV
/// layer through VRAM beats wave-by-wave seat paging.
pub(in crate::qwen4) const ROTATE_MIN_TILES: usize = 2;

/// Single-slab pinned staging cap for pipelined full-layer H2D uploads.
/// Keeps `PinnedRing::standard()` (48 MiB slabs) from growing beyond one slab.
const UPLOAD_CHUNK_BYTES: usize = 8 * 1024 * 1024;
const UPLOAD_RING_BUDGET: usize = 40 * 1024 * 1024;

pub(in crate::qwen4) fn should_rotate(
    remaining_tiles: usize,
    block_end: usize,
    slab_bytes: usize,
) -> bool {
    remaining_tiles >= ROTATE_MIN_TILES
        && block_end.checked_mul(B).is_some_and(|need| need <= slab_bytes)
}

impl Work {
    pub(in crate::qwen4) fn rotate_enabled(&self) -> bool {
        self.keep && self.rotate_slab
    }

    pub(in crate::qwen4) fn should_rotate(
        &self,
        remaining_tiles: usize,
        block_end: usize,
        slab_bytes: usize,
    ) -> bool {
        self.rotate_enabled() && should_rotate(remaining_tiles, block_end, slab_bytes)
    }

    /// Upload `layer.bytes[0..upload_end * B]` contiguously into `slab` once
    /// for a macro-block of overflowing prefill tiles.
    ///
    /// Caller must ensure `ring` has no in-flight H2D transfers (e.g. before
    /// `moe::prefetch_layer`).
    pub(in crate::qwen4) fn upload_full_layer(
        layer: &mut Layer,
        slab: &DeviceSlice,
        upload_end: usize,
        ring: &mut PinnedRing,
        stream: &CudaStream,
    ) -> Result<()> {
        let total = upload_end.checked_mul(B)
            .ok_or_else(|| Error::Invalid("rotating KV upload byte count overflow".into()))?;
        if total > slab.len() || total > layer.bytes.len() {
            return Err(Error::Invalid("rotating KV upload exceeds slab or host backing".into()));
        }
        for slot in layer.pending.iter_mut().flatten() {
            if !slot.live.is_empty() {
                slot.retire(&mut layer.bytes)?;
            }
        }
        // Subsequent decode lazily refills its bounded seat table from host RAM.
        layer.seats.invalidate(0);
        if total == 0 {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        stream.synchronize()?;
        ring.reset();
        let mut off = 0usize;
        let mut staged = 0usize;
        while off < total {
            let chunk = (total - off).min(UPLOAD_CHUNK_BYTES);
            if staged != 0 && staged + chunk > UPLOAD_RING_BUDGET {
                stream.synchronize()?;
                ring.reset();
                staged = 0;
            }
            let mut pinned = ring.alloc(chunk)?;
            pinned.as_mut_slice()[..chunk].copy_from_slice(&layer.bytes[off..off + chunk]);
            let dst = slab.range(off, chunk);
            sys::memcpy_async(
                dst.as_ptr().cast(),
                pinned.ptr().cast(),
                chunk,
                sys::MEMCPY_H2D,
                stream.raw(),
            )?;
            off += chunk;
            staged += chunk;
        }
        stream.synchronize()?;
        ring.reset();
        profile::prefill_event("kv_ram_rotate_h2d", stream)?;
        profile::count("kv_ram_rotate_layers", 1);
        profile::count("kv_ram_rotate_bytes_h2d", total as u64);
        profile::count("kv_ram_rotate_us", u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX));
        Ok(())
    }

    /// Pack one tile directly into the identity-mapped rotating `slab`, queue
    /// async D2H writeback to host RAM, and attend using device-resident IDs.
    #[allow(clippy::too_many_arguments, reason = "attention operates on existing device planes")]
    pub(in crate::qwen4) fn attend_rotating(
        &self,
        layer: &mut Layer,
        slab: &DeviceSlice,
        pos: usize,
        rows: usize,
        dense: usize,
        k_raw: &DeviceSlice,
        v: &DeviceSlice,
        q: &DeviceSlice,
        gate: &DeviceSlice,
        out: &DeviceSlice,
        ids: &DeviceSlice,
        counts: &DeviceSlice,
        scratch: &DeviceSlice,
        attention: Attention,
        ring: &mut PinnedRing,
        stream: &CudaStream,
    ) -> Result<()> {
        let end = pos.checked_add(rows)
            .ok_or_else(|| Error::Invalid("rotating KV end overflow".into()))?;
        if end > layer.bytes.len() / B || end * B > slab.len() {
            return Err(Error::Invalid("rotating KV tile exceeds slab or backing".into()));
        }
        let dst = slab.range(pos * B, rows * B);
        profile::prefill_event("full_attn", stream)?;
        k::kv_pack_nvfp4(k_raw, v, &dst, rows, stream)?;
        self.writeback(layer, &dst, pos, rows, stream)?;
        profile::prefill_event("kv_append", stream)?;
        if dense > 0 {
            let first = i32::try_from(pos)
                .map_err(|_| Error::Invalid("KV position exceeds i32".into()))?;
            upload_ids(
                &counts.range(0, dense * 4),
                dense,
                (0..dense).map(|r| -(first + i32::try_from(r).expect("row fits i32") + 1)),
                ring,
                stream,
            )?;
        }
        if attention == Attention::Online && self.attn_dp4a {
            k::attn_dp4a_nvfp4_rows(slab, ids, counts, q, gate, out, pos, dense, rows, stream)?;
        } else if attention == Attention::Online {
            k::attn_online_nvfp4_rows(slab, ids, counts, q, gate, out, rows, stream)?;
        } else {
            k::attn_nvfp4_rows(slab, ids, counts, q, gate, out, scratch, rows, 32, stream)?;
        }
        profile::prefill_event("attn_nvfp4_kernel", stream)?;
        profile::count("kv_ram_rotate_tiles", 1);
        Ok(())
    }

    /// Order the compute stream after the final rotating-slab writeback DMA so
    /// Sub-pass B can safely overwrite dead FFN scratch planes.
    pub(in crate::qwen4) fn finish_rotating(&self, stream: &CudaStream) -> Result<()> {
        self.copied.wait(stream)
    }
}

#[test]
fn rotate_policy_respects_tiles_and_capacity() {
    let cap = 64 * 1024 * B;
    assert!(!should_rotate(1, 65_536, cap));
    assert!(should_rotate(2, 65_536, cap));
    assert!(!should_rotate(15, 65_537, cap));
    assert!(should_rotate(15, 65_536, cap));
    assert!(!should_rotate(15, usize::MAX, cap));
}
