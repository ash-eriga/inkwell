use std::collections::BTreeSet;

use inkwell_core::{Error, Result};
use inkwell_cuda::arena::{DeviceSlice, PinnedRing, VramArena};
use inkwell_cuda::{CudaEvent, PinnedBlock, qwen4 as k, stream::CudaStream, sys};

use super::profile;
mod backing;
pub(super) use backing::{host_tile_end, HOST_TILE_ROWS};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Attention { Split, Online }

pub(super) const MIN_SEATS: usize = STRIDE;
#[cfg(test)]
const SEATS: usize = 4224;
pub(super) const STRIDE: usize = 2056;
const B: usize = k::KV_NVFP4_CELL_BYTES;

#[derive(Debug)]
struct Seats {
    cell_to_slot: Vec<i32>,
    slot_owner: Vec<i32>,
    slot_stamp: Vec<u64>,
    free_list: Vec<u32>,
    stamp: u64,
}

impl Seats {
    fn new(cap: usize, seats: usize) -> Self {
        Self {
            cell_to_slot: vec![-1; cap],
            slot_owner: vec![-1; seats],
            slot_stamp: vec![0; seats],
            free_list: (0..u32::try_from(seats).expect("seat count fits u32")).rev().collect(),
            stamp: 0,
        }
    }

    fn invalidate(&mut self, end: usize) {
        for (s, owner) in self.slot_owner.iter_mut().enumerate().rev() {
            if *owner >= 0 && usize::try_from(*owner).expect("live owner is nonnegative") >= end {
                self.cell_to_slot[usize::try_from(*owner).expect("live owner is nonnegative")] = -1;
                *owner = -1;
                self.free_list.push(u32::try_from(s).expect("slot index fits u32"));
            }
        }
    }

    fn plan_wave(&mut self, needed: &BTreeSet<i32>) -> Vec<(usize, i32)> {
        self.plan_sorted(needed.len(), needed.iter().copied())
    }

    fn plan_sorted(&mut self, count: usize, needed: impl Iterator<Item = i32>) -> Vec<(usize, i32)> {
        assert!(count <= self.slot_owner.len());
        self.stamp += 1;
        let mut misses = Vec::new();
        for c in needed {
            let s = self.cell_to_slot[usize::try_from(c).expect("cell index is nonnegative")];
            if s < 0 {
                misses.push(c);
            } else {
                self.slot_stamp[usize::try_from(s).expect("live slot is nonnegative")] = self.stamp;
            }
        }
        let mut victims = Vec::new();
        if misses.len() > self.free_list.len() {
            victims.extend((0..self.slot_owner.len()).filter(|&s| {
                self.slot_owner[s] >= 0 && self.slot_stamp[s] != self.stamp
            }));
            victims.sort_unstable_by_key(|&s| (self.slot_stamp[s], s));
        }
        let mut victims = victims.into_iter();
        misses.into_iter().map(|c| {
            let s = self.free_list.pop().map_or_else(
                || victims.next().expect("wave fits"), |s| usize::try_from(s).expect("slot index fits usize"));
            let old = self.slot_owner[s];
            if old >= 0 {
                self.cell_to_slot[usize::try_from(old).expect("live owner is nonnegative")] = -1;
            }
            self.slot_owner[s] = c;
            self.slot_stamp[s] = self.stamp;
            self.cell_to_slot[usize::try_from(c).expect("cell index is nonnegative")] = i32::try_from(s).expect("slot index fits i32");
            (usize::try_from(c).expect("cell index is nonnegative"), i32::try_from(s).expect("slot index fits i32"))
        }).collect()
    }
}

#[derive(Debug, Default)]
struct Wave {
    seen: Vec<u32>,
    stamp: u32,
    cells: Vec<i32>,
}

impl Wave {
    fn select(&mut self, rows: &[Vec<i32>], capacity: usize, end: usize) -> usize {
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
                self.cells.sort_unstable();
                return r;
            }
        }
        self.cells.sort_unstable();
        rows.len()
    }
}

#[cfg(test)]
fn wave(rows: &[Vec<i32>], capacity: usize) -> (usize, BTreeSet<i32>) {
    let end = rows.iter().flatten().copied().max().map_or(0, |v| usize::try_from(v).unwrap() + 1);
    let mut w = Wave::default();
    let n = w.select(rows, capacity, end);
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

    pub(super) fn truncate(&mut self, end: usize) {
        self.seats.invalidate(end);
        for slot in self.pending.iter_mut().flatten() {
            truncate_live(&mut slot.live, end);
        }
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

    pub(super) fn new(arena: &mut VramArena, rows: usize, seats: usize) -> Result<Self> {
        Ok(Self {
            wave: std::cell::RefCell::new(Wave::default()),
            packed: arena.alloc(rows * B)?,
            stage: arena.alloc(seats * B)?,
            scatter_ids: arena.alloc(seats * 4)?,
            ids: arena.alloc(rows * (STRIDE + 1) * 4)?,
            keep: inkwell_core::runtime_config::startup_var("INKWELL_Q4_KV_CACHE").as_deref() != Ok("0"),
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

    #[allow(clippy::too_many_arguments, reason = "attention operates on existing device planes")]
    pub(super) fn attend_identity(
        &self, layer: &mut Layer, slab: &DeviceSlice, pos: usize, rows: usize, dense: usize,
        k_raw: &DeviceSlice, v: &DeviceSlice, q: &DeviceSlice, gate: &DeviceSlice,
        out: &DeviceSlice, ids: &DeviceSlice, counts: &DeviceSlice,
        ring: &mut PinnedRing, stream: &CudaStream,
    ) -> Result<bool> {
        let end = pos + rows;
        let seats = &mut layer.seats;
        if !self.keep || end > seats.slot_owner.len()
            || !seats.slot_owner[..pos].iter().enumerate().all(|(i, &c)| usize::try_from(c) == Ok(i))
            || !seats.free_list.iter().rev().take(rows).map(|&i| i as usize).eq(pos..end)
        {
            return Ok(false);
        }
        self.copied.wait(stream)?;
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
        k::attn_online_nvfp4_rows(slab, ids, counts, q, gate, out, rows, stream)?;
        profile::prefill_event("attn_nvfp4_kernel", stream)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend(
        &self, layer: &mut Layer, slab: &DeviceSlice, pos: usize, k_raw: &DeviceSlice,
        v: &DeviceSlice, q: &DeviceSlice, gate: &DeviceSlice, out: &DeviceSlice,
        scratch: &DeviceSlice, selected: &[Vec<i32>], attention: Attention,
        ring: &mut PinnedRing, stream: &CudaStream,
    ) -> Result<()> {
        let rows = selected.len();
        let end = pos + rows;
        if end > layer.bytes.len() / B || selected.iter().enumerate().any(|(r, ids)| {
            ids.is_empty() || ids.len() > STRIDE
                || ids.windows(2).any(|p| p[0] >= p[1])
                || ids.iter().any(|&id| usize::try_from(id).map_or(true, |cell| cell > pos + r))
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
        let new_cells = (first..limit).collect();
        let new = layer.seats.plan_wave(&new_cells);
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
            let n = planner.select(&selected[first..], layer.seats.slot_owner.len(), end);
            let needed = &planner.cells;
            let entrants = layer.seats.plan_sorted(needed.len(), needed.iter().copied());
            profile::prefill_event("kv_ram_wave_cpu", stream)?;
            profile::count("kv_ram_lookups", needed.len() as u64);
            profile::count("kv_ram_hits", (needed.len() - entrants.len()) as u64);
            profile::count("kv_ram_entrants", entrants.len() as u64);
            let old_count = entrants.iter().take_while(|&&(c, _)| c < pos).count();
            profile::count("kv_ram_bytes_h2d", (old_count * B) as u64);
            if old_count != 0 {
                for slot in layer.pending.iter_mut().flatten() {
                    if entrants[..old_count].iter().any(|&(cell, _)| slot.live.contains(&cell)) {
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
            upload_ids(&self.ids, n * (STRIDE + 1), active.iter().flat_map(|row| {
                row.iter().map(|&c| layer.seats.cell_to_slot[usize::try_from(c).expect("cell index is nonnegative")])
                    .chain(std::iter::repeat_n(0, STRIDE - row.len()))
            }).chain(active.iter().map(|row| i32::try_from(row.len()).expect("attention row fits i32"))), ring, stream)?;
            let start = first * row_bytes;
            let len = n * row_bytes;
            let (q, gate, out) = (q.range(start, len), gate.range(start, len), out.range(start, len));
            profile::prefill_event("kv_ram_h2d", stream)?;
            if attention == Attention::Online {
                k::attn_online_nvfp4_rows(slab, &ids, &counts, &q, &gate, &out, n, stream)?;
            } else {
                k::attn_nvfp4_rows(slab, &ids, &counts, &q, &gate, &out, scratch, n, 32, stream)?;
            }
            profile::prefill_event("attn_nvfp4_kernel", stream)?;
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
mod tests {
    use super::*;

    #[test]
    fn seeded_wave_and_rollback_keep_seat_bijection() {
        let mut seats = Seats::new(64, 8);
        let mut seed = 23_u32;
        for step in 0..200 {
            let mut needed = BTreeSet::new();
            for _ in 0..8 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                needed.insert(i32::try_from(seed >> 26).unwrap());
            }
            if step % 3 == 0 { seats.invalidate(step % 64); }
            let misses = needed.iter().filter(|&&id| seats.cell_to_slot[usize::try_from(id).unwrap()] < 0).count();
            assert_eq!(seats.plan_wave(&needed).len(), misses);
            for id in needed {
                let slot = usize::try_from(seats.cell_to_slot[usize::try_from(id).unwrap()]).unwrap();
                assert_eq!(seats.slot_owner[slot], id);
            }
            for (slot, &id) in seats.slot_owner.iter().enumerate() {
                if id < 0 {
                    assert!(seats.free_list.contains(&u32::try_from(slot).unwrap()));
                } else {
                    assert_eq!(seats.cell_to_slot[usize::try_from(id).unwrap()], i32::try_from(slot).unwrap());
                }
            }
            assert_eq!(seats.free_list.len(), seats.slot_owner.iter().filter(|&&id| id < 0).count());
        }
    }

    #[test]
    fn wave_protects_hits_and_evicts_oldest() {
        let mut s = Seats::new(10, 3);
        assert_eq!(s.plan_wave(&[0, 1, 2].into()), [(0, 0), (1, 1), (2, 2)]);
        assert_eq!(s.plan_wave(&[0].into()), [] as [(usize, i32); 0]);
        assert_eq!(s.plan_wave(&[1, 3].into()), [(3, 2)]);
        assert_eq!(s.cell_to_slot[1], 1);
        assert_eq!(s.cell_to_slot[2], -1);
    }

    #[test]
    fn cache_off_reuploads_previous_visit_but_reuses_within_visit() {
        let mut s = Seats::new(16, 8);
        let cells = [0, 1, 2].into();
        assert_eq!(s.plan_wave(&cells).len(), 3);
        assert_eq!(s.plan_wave(&cells), [] as [(usize, i32); 0]);
        s.invalidate(0);
        assert_eq!(s.plan_wave(&cells).len(), 3);
        assert_eq!(s.plan_wave(&cells), [] as [(usize, i32); 0]);
    }

    #[test]
    fn disjoint_five_rows_split_without_dropping_cells() {
        let rows: Vec<Vec<i32>> = (0..5).map(|r| (r * 2051..(r + 1) * 2051).collect()).collect();
        let mut start = 0;
        for expected in [2, 2, 1] {
            let (n, cells) = wave(&rows[start..], SEATS);
            assert_eq!(n, expected);
            assert_eq!(cells.len(), n * 2051);
            start += n;
        }
        assert_eq!(start, rows.len());
    }

    #[test]
    fn rollback_preserves_accepted_then_reset_reuploads_all() {
        for accepted in 1..=5 {
            let mut s = Seats::new(16, 8);
            let batch: BTreeSet<_> = (0..5).collect();
            assert_eq!(s.plan_wave(&batch).len(), 5);
            s.invalidate(accepted);
            for c in 0..5 {
                assert_eq!(s.cell_to_slot[c] >= 0, c < accepted);
            }
            assert_eq!(s.plan_wave(&batch).len(), 5 - accepted);
            s.invalidate(0);
            s.invalidate(0);
            assert_eq!(s.free_list.len(), 8);
            assert_eq!(s.plan_wave(&batch).len(), 5);
        }
    }
}
