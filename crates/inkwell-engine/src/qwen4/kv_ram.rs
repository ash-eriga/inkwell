#[cfg(test)]
use std::collections::BTreeSet;

use inkwell_core::{Error, Result};
use inkwell_cuda::arena::{DeviceSlice, PinnedRing, VramArena};
use inkwell_cuda::{CudaEvent, PinnedBlock, qwen4 as k, stream::CudaStream, sys};

use super::profile;
mod backing;
mod rotate;
mod seats;
pub(super) use backing::{host_tile_end, HOST_TILE_ROWS};
use seats::Seats;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Attention { Split, Online }

pub(super) const MIN_SEATS: usize = STRIDE;
#[cfg(test)]
const SEATS: usize = 4224;
pub(super) const STRIDE: usize = 2056;
const B: usize = k::KV_NVFP4_CELL_BYTES;

#[derive(Debug, Default)]
struct Wave {
    seen: Vec<u16>,
    stamp: u16,
    cells: Vec<i32>,
    entrants: Vec<(usize, i32)>,
}

impl Wave {
    fn select(&mut self, rows: &[Vec<i32>], capacity: usize, end: usize, sort_cells: bool) -> usize {
        self.seen.resize(end, 0);
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.seen.fill(0);
            self.stamp = 1;
        }
        self.cells.clear();
        for (r, row) in rows.iter().enumerate() {
            let before = self.cells.len();
            for &cell in row {
                let at = usize::try_from(cell).expect("validated cell");
                if self.seen[at] != self.stamp {
                    self.cells.push(cell);
                    self.seen[at] = self.stamp;
                }
            }
            if self.cells.len() > capacity {
                self.cells.truncate(before);
                if sort_cells {
                    self.cells.sort_unstable();
                }
                return r;
            }
        }
        if sort_cells {
            self.cells.sort_unstable();
        }
        rows.len()
    }
}

#[cfg(test)]
fn wave(rows: &[Vec<i32>], capacity: usize) -> (usize, BTreeSet<i32>) {
    let end = rows.iter().flatten().copied().max().map_or(0, |v| usize::try_from(v).unwrap() + 1);
    let mut w = Wave::default();
    let n = w.select(rows, capacity, end, true);
    (n, w.cells.into_iter().collect())
}

#[derive(Debug)]
pub(super) struct Layer {
    pub(super) bytes: backing::Bytes,
    seats: Seats,
    pending: [Option<Writeback>; 2],
    next: usize,
}

#[derive(Debug)]
struct Writeback {
    block: PinnedBlock,
    done: CudaEvent,
    live: std::ops::Range<usize>,
}

impl Writeback {
    fn retire(&mut self, bytes: &mut [u8]) -> Result<()> {
        self.done.synchronize()?;
        let range = self.live.start * B..self.live.end * B;
        let len = range.len();
        bytes[range].copy_from_slice(&self.block.as_slice()[..len]);
        self.live.end = self.live.start;
        Ok(())
    }
}

fn truncate_live(live: &mut std::ops::Range<usize>, end: usize) {
    live.end = live.end.min(end).max(live.start);
}

#[test]
fn writeback_rewind_preserves_only_pending_prefix() {
    let mut first = 8..12;
    let mut second = 12..16;
    truncate_live(&mut first, 10);
    truncate_live(&mut second, 10);
    assert_eq!(first, 8..10);
    assert!(second.is_empty());
    truncate_live(&mut first, 0);
    assert!(first.is_empty());
}

impl Drop for Writeback {
    fn drop(&mut self) {
        // A pending DMA still owns the pinned destination, even after rewind.
        let _ = self.done.synchronize();
    }
}

impl Layer {
    pub(super) fn new(cap: usize, seats: usize) -> Result<Self> {
        Ok(Self {
            bytes: backing::Bytes::new(cap)?, seats: Seats::new(cap, seats),
            pending: [None, None], next: 0,
        })
    }

    pub(super) fn identity_through(&self, end: usize) -> bool {
        self.seats.identity_through(end)
    }

    pub(super) fn seats_len(&self) -> usize {
        self.seats.slot_owner.len()
    }

    pub(super) fn truncate(&mut self, end: usize) {
        self.seats.invalidate(end);
        for slot in self.pending.iter_mut().flatten() {
            truncate_live(&mut slot.live, end);
        }
    }

    /// Land every pending writeback, so `bytes` holds all appended rows.
    pub(super) fn retire_all(&mut self) -> Result<()> {
        for slot in self.pending.iter_mut().flatten() {
            if !slot.live.is_empty() {
                slot.retire(&mut self.bytes)?;
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(super) struct Work {
    wave: std::cell::RefCell<Wave>,
    packed: DeviceSlice,
    stage: DeviceSlice,
    scatter_ids: DeviceSlice,
    ids: DeviceSlice,
    keep: bool,
    attn_dp4a: bool,
    rotate_slab: bool,
    copy: CudaStream,
    ready: CudaEvent,
    copied: CudaEvent,
    writeback: std::cell::RefCell<PinnedRing>,
}

impl Work {
    pub(super) fn synchronize(&self) -> Result<()> {
        self.copy.synchronize()
    }

    pub(super) fn bytes(&self) -> usize {
        self.packed.len() + self.stage.len() + self.scatter_ids.len()
            + self.ids.len()
    }

    pub(super) fn cache_enabled(&self) -> bool {
        self.keep
    }

    pub(super) fn new(arena: &mut VramArena, rows: usize, seats: usize) -> Result<Self> {
        Ok(Self {
            wave: std::cell::RefCell::new(Wave::default()),
            packed: arena.alloc(rows * B)?,
            stage: arena.alloc(seats * B)?,
            scatter_ids: arena.alloc(seats * 4)?,
            ids: arena.alloc(rows * (STRIDE + 1) * 4)?,
            keep: inkwell_core::runtime_config::startup_var("INKWELL_Q4_KV_CACHE").as_deref() != Ok("0"),
            attn_dp4a: inkwell_core::runtime_config::RuntimeConfig::global()?.qwen4().attn_dp4a,
            rotate_slab: inkwell_core::runtime_config::RuntimeConfig::global()?.qwen4().kv_rotate_slab,
            copy: CudaStream::new()?,
            ready: CudaEvent::dependency()?,
            copied: CudaEvent::dependency()?,
            writeback: std::cell::RefCell::new(PinnedRing::new(24 * (rows * B + 256), rows * B + 256)?),
        })
    }

    fn writeback(&self, layer: &mut Layer, packed: &DeviceSlice, pos: usize, rows: usize,
                 stream: &CudaStream) -> Result<()> {
        let slot = &mut layer.pending[layer.next];
        if slot.is_none() {
            *slot = Some(Writeback {
                block: self.writeback.borrow_mut().alloc(self.packed.len())?,
                done: CudaEvent::dependency()?,
                live: 0..0,
            });
        }
        let slot = slot.as_mut().expect("writeback slot initialized");
        if slot.live.is_empty() {
            slot.done.synchronize()?;
        } else {
            slot.retire(&mut layer.bytes)?;
        }
        self.ready.record(stream)?;
        self.ready.wait(&self.copy)?;
        let queued = sys::memcpy_async(slot.block.ptr().cast(), packed.as_const_ptr().cast(),
            rows * B, sys::MEMCPY_D2H, self.copy.raw())
            .and_then(|()| slot.done.record(&self.copy))
            .and_then(|()| self.copied.record(&self.copy));
        if let Err(error) = queued {
            self.copy.synchronize()?;
            return Err(error);
        }
        slot.live = pos..pos + rows;
        layer.next = (layer.next + 1) % layer.pending.len();
        Ok(())
    }

    pub(super) fn can_attend_identity(&self, layer: &Layer, pos: usize, rows: usize) -> bool {
        self.keep && layer.seats.is_identity(pos, rows)
    }

    pub(super) fn seat_capacity(&self, layer: &Layer) -> usize {
        layer.seats.slot_owner.len()
    }

    #[allow(clippy::too_many_arguments, reason = "attention operates on existing device planes")]
    pub(super) fn attend_identity(
        &self, layer: &mut Layer, slab: &DeviceSlice, pos: usize, rows: usize, dense: usize,
        k_raw: &DeviceSlice, v: &DeviceSlice, q: &DeviceSlice, gate: &DeviceSlice,
        out: &DeviceSlice, ids: &DeviceSlice, counts: &DeviceSlice, scratch: &DeviceSlice,
        attention: Attention, ring: &mut PinnedRing, stream: &CudaStream,
    ) -> Result<bool> {
        let end = pos + rows;
        if !self.keep || !layer.seats.is_identity(pos, rows) {
            return Ok(false);
        }
        let seats = &mut layer.seats;
        let dst = slab.range(pos * B, rows * B);
        k::kv_pack_nvfp4(k_raw, v, &dst, rows, stream)?;
        let appended = seats.plan_sorted(rows, (pos..end).map(|c| i32::try_from(c).expect("seat fits i32")));
        debug_assert_eq!(appended.len(), rows);
        self.writeback(layer, &dst, pos, rows, stream)?;
        profile::prefill_event("kv_append", stream)?;
        if dense > 0 {
            let first = i32::try_from(pos).map_err(|_| Error::Invalid("KV position exceeds i32".into()))?;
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
            if dense == rows && rows >= 2 {
                k::attn_online_nvfp4_rows_dense(slab, ids, counts, q, gate, out, rows, stream)?;
            } else {
                k::attn_online_nvfp4_rows(slab, ids, counts, q, gate, out, rows, stream)?;
            }
        } else {
            k::attn_nvfp4_rows(slab, ids, counts, q, gate, out, scratch, rows, 32, stream)?;
        }
        profile::prefill_event("attn_nvfp4_kernel", stream)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend(
        &self, layer: &mut Layer, slab: &DeviceSlice, pos: usize, k_raw: &DeviceSlice,
        v: &DeviceSlice, q: &DeviceSlice, gate: &DeviceSlice, out: &DeviceSlice,
        scratch: &DeviceSlice, selected: &[Vec<i32>], attention: Attention,
        mut dfly_cap: Option<crate::qwen4::dfly2::WaveCapture<'_>>,
        ring: &mut PinnedRing, stream: &CudaStream,
    ) -> Result<()> {
        let rows = selected.len();
        let end = pos + rows;
        if end > layer.bytes.len() / B || selected.iter().enumerate().any(|(r, ids)| {
            debug_assert!(ids.windows(2).all(|p| p[0] < p[1]));
            ids.is_empty() || ids.len() > STRIDE
                || ids[0] < 0
                || usize::try_from(ids[ids.len() - 1]).map_or(true, |cell| cell > pos + r)
        }) {
            return Err(Error::Invalid("invalid NVFP4 KV selection".into()));
        }
        let packed = self.packed.range(0, rows * B);
        profile::prefill_event("full_attn", stream)?;
        // The preceding copy can overlap attention, but not overwrite of its source.
        self.copied.wait(stream)?;
        k::kv_pack_nvfp4(k_raw, v, &packed, rows, stream)?;
        if !self.keep { layer.seats.invalidate(0); }
        let first = i32::try_from(pos).map_err(|_| Error::Invalid("KV position exceeds i32".into()))?;
        let limit = i32::try_from(end).map_err(|_| Error::Invalid("KV end exceeds i32".into()))?;
        let new = layer.seats.plan_sorted(rows, first..limit);
        debug_assert_eq!(new.len(), rows);
        upload_ids(&self.scatter_ids, new.len(), new.iter().map(|&(_, s)| s), ring, stream)?;
        k::kv_scatter_nvfp4(&packed, &self.scatter_ids, slab, rows, stream)?;
        self.writeback(layer, &packed, pos, rows, stream)?;
        profile::prefill_event("kv_append", stream)?;

        let row_bytes = k::N_HEAD * k::HEAD_DIM * 4;
        let mut first = 0;
        let mut waves = 0;
        while first < rows {
            let mut planner = self.wave.borrow_mut();
            let sort_cells = layer.seats.is_identity_prefix();
            let n = planner.select(&selected[first..], layer.seats.slot_owner.len(), end, sort_cells);
            let Wave { cells: needed, entrants, .. } = &mut *planner;
            layer.seats.plan_sorted_into(needed.len(), needed.iter().copied(), entrants);
            if !sort_cells && entrants.len() > 1 {
                entrants.sort_unstable_by_key(|&(c, _)| c);
            }
            profile::prefill_event("kv_ram_wave_cpu", stream)?;
            profile::count("kv_ram_waves", 1);
            profile::count("kv_ram_lookups", needed.len() as u64);
            profile::count("kv_ram_hits", (needed.len() - entrants.len()) as u64);
            profile::count("kv_ram_entrants", entrants.len() as u64);
            let old_count = entrants.iter().take_while(|&&(c, _)| c < pos).count();
            profile::count("kv_ram_bytes_h2d", (old_count * B) as u64);
            if old_count != 0 {
                let old = &entrants[..old_count];
                for slot in layer.pending.iter_mut().flatten() {
                    let lo = old.partition_point(|&(cell, _)| cell < slot.live.start);
                    if old.get(lo).is_some_and(|&(cell, _)| cell < slot.live.end) {
                        slot.retire(&mut layer.bytes)?;
                    }
                }
                let mut pinned = ring.alloc(old_count * B)?;
                for (i, &(c, _)) in entrants[..old_count].iter().enumerate() {
                    pinned.as_mut_slice()[i * B..(i + 1) * B]
                        .copy_from_slice(&layer.bytes[c * B..(c + 1) * B]);
                }
                sys::memcpy_async(self.stage.as_ptr().cast(), pinned.ptr().cast(),
                    old_count * B, sys::MEMCPY_H2D, stream.raw())?;
            }
            for (i, &(c, _)) in entrants.iter().enumerate().skip(old_count) {
                let src = packed.range((c - pos) * B, B);
                let dst = self.stage.range(i * B, B);
                sys::memcpy_async(dst.as_ptr().cast(), src.as_const_ptr().cast(), B,
                    sys::MEMCPY_D2D, stream.raw())?;
            }
            if !entrants.is_empty() {
                upload_ids(&self.scatter_ids, entrants.len(), entrants.iter().map(|&(_, s)| s), ring, stream)?;
                k::kv_scatter_nvfp4(&self.stage, &self.scatter_ids, slab, entrants.len(), stream)?;
            }
            let active = &selected[first..first + n];
            let ids = self.ids.range(0, n * STRIDE * 4);
            let counts = self.ids.range(ids.len(), n * 4);
            upload_active_ids(&self.ids, active, &layer.seats.cell_to_slot, ring, stream)?;
            let start = first * row_bytes;
            let len = n * row_bytes;
            let (q, gate, out) = (q.range(start, len), gate.range(start, len), out.range(start, len));
            profile::prefill_event("kv_ram_h2d", stream)?;
            if attention == Attention::Online && self.attn_dp4a {
                // Seats are arbitrary here, so every row goes through its slot list.
                k::attn_dp4a_nvfp4_rows(slab, &ids, &counts, &q, &gate, &out, 0, 0, n, stream)?;
            } else if attention == Attention::Online {
                k::attn_online_nvfp4_rows(slab, &ids, &counts, &q, &gate, &out, n, stream)?;
            } else {
                k::attn_nvfp4_rows(slab, &ids, &counts, &q, &gate, &out, scratch, n, 32, stream)?;
            }
            profile::prefill_event("attn_nvfp4_kernel", stream)?;
            if let Some(cap) = dfly_cap.as_mut() {
                crate::qwen4::dfly2::capture_wave(
                    cap, slab, &ids, active, pos, first,
                    layer.seats.slot_owner.len(), STRIDE, stream,
                )?;
            }
            first += n;
            waves += 1;
            if waves % 8 == 0 && first < rows {
                stream.synchronize()?;
                ring.reset();
            }
        }
        Ok(())
    }
}

fn upload_active_ids(
    dst: &DeviceSlice, active: &[Vec<i32>], cell_to_slot: &[i32], ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    let n = active.len();
    let count = n * (STRIDE + 1);
    let bytes = count * 4;
    let mut pinned = ring.alloc(bytes)?;
    let slice = &mut pinned.as_mut_slice()[..bytes];
    if cfg!(target_endian = "little") {
        // SAFETY: `PinnedRing` hands out 256-byte aligned buffers; fallback handles unaligned case.
        let (pre, out, post) = unsafe { slice.align_to_mut::<i32>() };
        if pre.is_empty() && post.is_empty() {
            for (r, row) in active.iter().enumerate() {
                let dst_row = &mut out[r * STRIDE..r * STRIDE + row.len()];
                for (slot, &c) in dst_row.iter_mut().zip(row) {
                    *slot = cell_to_slot[usize::try_from(c).expect("cell index is nonnegative")];
                }
                out[n * STRIDE + r] = i32::try_from(row.len()).expect("attention row fits i32");
            }
            return sys::memcpy_async(dst.as_ptr().cast(), pinned.ptr().cast(), bytes,
                sys::MEMCPY_H2D, stream.raw());
        }
    }
    let chunks = slice.as_chunks_mut::<4>().0;
    for (r, row) in active.iter().enumerate() {
        for (slot, &c) in chunks[r * STRIDE..r * STRIDE + row.len()].iter_mut().zip(row) {
            let s = cell_to_slot[usize::try_from(c).expect("cell index is nonnegative")];
            slot.copy_from_slice(&s.to_le_bytes());
        }
        chunks[n * STRIDE + r].copy_from_slice(
            &i32::try_from(row.len()).expect("attention row fits i32").to_le_bytes(),
        );
    }
    sys::memcpy_async(dst.as_ptr().cast(), pinned.ptr().cast(), bytes,
        sys::MEMCPY_H2D, stream.raw())
}

fn upload_ids(
    dst: &DeviceSlice, count: usize, ids: impl Iterator<Item = i32>, ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    let bytes = count * 4;
    let mut pinned = ring.alloc(bytes)?;
    for (slot, id) in pinned.as_mut_slice()[..bytes].as_chunks_mut::<4>().0.iter_mut().zip(ids) {
        slot.copy_from_slice(&id.to_le_bytes());
    }
    sys::memcpy_async(dst.as_ptr().cast(), pinned.ptr().cast(), bytes,
        sys::MEMCPY_H2D, stream.raw())
}

#[cfg(test)]
mod tests;
