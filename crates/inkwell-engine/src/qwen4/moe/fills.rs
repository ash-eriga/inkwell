use super::{Weights, ExpertSources, DeviceSlice, ExpertGeom, PinnedRing, CudaStream, CudaEvent, Dp, Error, Result, sys, PinnedBlock, profile, fill_block};

/// A raw destination pointer into a pinned ring block.
///
/// Send because the block's memory is owned by the caller's ring, which
/// only recycles after the H2D copies enqueued below complete — and the
/// writing threads join before those are enqueued.
pub(super) struct SlotDst(*mut u8);

impl SlotDst {
    /// The block's bytes, valid until the staging scope joins.
    ///
    /// # Safety
    /// `len` must be the block's byte length and no other thread may alias
    /// the block while the slice is live.
    unsafe fn bytes_of(self, len: usize) -> &'static mut [u8] {
        // SAFETY: see the type's doc comment; the caller upholds `len` and
        // exclusivity.
        unsafe { std::slice::from_raw_parts_mut(self.0, len) }
    }
}

// SAFETY: see the type's doc comment; the pointer is never dereferenced
// outside the writing threads' joined scope and the enqueued copies.
unsafe impl Send for SlotDst {}

/// Split a layer's unique fill slots into chunk plans that preserve fill
/// order and keep direct-pinned hits in the leading chunks.
pub(super) fn plan_chunks(fills: &[(u32, u32, u32)], direct_count: usize, count: usize) -> Vec<Vec<(u32, u32)>> {
    let pairs = |slice: &[(u32, u32, u32)]| -> Vec<(u32, u32)> { slice.iter().map(|&(_, expert, slot)| (expert, slot)).collect() };
    if count >= 2 && direct_count > 0 && direct_count < fills.len() {
        // Keep Chunk 0 purely direct-pinned so its H2D + compute wave fires
        // immediately while CopyPool copies unpinned resident fills in parallel.
        let rem = fills.len() - direct_count;
        let direct_chunks = if count == 2 {
            1
        } else {
            ((direct_count * count + fills.len() / 2) / fills.len()).clamp(1, count - 1)
        };
        let rest_chunks = (count - direct_chunks).max(1).min(rem);
        let mut out = Vec::with_capacity(direct_chunks + rest_chunks);
        let d_size = direct_count.div_ceil(direct_chunks).max(1);
        for chunk in fills[..direct_count].chunks(d_size) {
            out.push(pairs(chunk));
        }
        let r_size = rem.div_ceil(rest_chunks).max(1);
        for chunk in fills[direct_count..].chunks(r_size) {
            out.push(pairs(chunk));
        }
        out
    } else {
        let chunk_size = fills.len().div_ceil(count).max(1);
        fills.chunks(chunk_size).map(pairs).collect()
    }
}

/// Tracks one event per chunk of a layer's fills. The chunks are fixed
/// slices of the fill list; `push` is called once per enqueued copy, and the
/// chunk's completion event is recorded on the H2D stream as soon as its last
/// slot has been queued (regardless of staging order).
pub struct ChunkSink<'a> {
    events: &'a [CudaEvent],
    h2d: &'a CudaStream,
    chunks: Vec<Vec<(u32, u32)>>,
    slot_chunk: Vec<(u32, usize)>,
    remaining: Vec<usize>,
    recorded: Vec<bool>,
}

impl<'a> ChunkSink<'a> {
    pub(super) fn new_tiered(fills: &[(u32, u32, u32)], direct_count: usize, events: &'a [CudaEvent], h2d: &'a CudaStream, target: usize) -> Self {
        let count = target.min(events.len()).max(1).min(fills.len().max(1));
        let chunks = plan_chunks(fills, direct_count, count);
        let mut slot_chunk: Vec<(u32, usize)> = chunks.iter().enumerate()
            .flat_map(|(ci, chunk)| chunk.iter().map(move |&(_, slot)| (slot, ci)))
            .collect();
        slot_chunk.sort_unstable_by_key(|&(slot, _)| slot);
        let remaining = chunks.iter().map(Vec::len).collect();
        let recorded = vec![false; chunks.len()];
        Self { events, h2d, chunks, slot_chunk, remaining, recorded }
    }

    pub(super) fn chunks(&self) -> &[Vec<(u32, u32)>] {
        &self.chunks
    }

    pub(super) fn push(&mut self, slot: u32) -> Result<Option<usize>> {
        let Ok(index) = self.slot_chunk.binary_search_by_key(&slot, |&(s, _)| s) else {
            return Err(Error::Invalid(format!("fill slot {slot} outside its chunk plan")));
        };
        let ci = self.slot_chunk[index].1;
        self.remaining[ci] = self.remaining[ci]
            .checked_sub(1)
            .ok_or_else(|| Error::Invalid(format!("fill slot {slot} enqueued twice")))?;
        if self.remaining[ci] == 0 && !self.recorded[ci] {
            let Some(event) = self.events.get(ci) else {
                return Err(Error::Invalid(format!("fill chunk {ci} has no completion event")));
            };
            event.record(self.h2d)?;
            self.recorded[ci] = true;
            return Ok(Some(ci));
        }
        Ok(None)
    }

    pub(super) fn finish(self) -> Result<Vec<Vec<(u32, u32)>>> {
        if let Some(i) = self.remaining.iter().position(|&left| left != 0) {
            return Err(Error::Invalid(format!("fill chunk {i} never completed staging")));
        }
        if let Some(i) = self.recorded.iter().position(|&done| !done) {
            return Err(Error::Invalid(format!("fill chunk {i} has no completion event")));
        }
        Ok(self.chunks)
    }
}

/// Stage `fills` in parallel: allocate one pinned slot block per miss, copy
/// the nine mmap pieces into the blocks on a small thread pool (the copies
/// are disjoint and dominate warm-cache fill latency), then enqueue the H2D
/// copies in fill order.
#[expect(clippy::too_many_arguments, reason = "one batch's staging needs the full (weight, source, bank, geometry) bundle")]
pub(crate) fn stage_fills(
    w: &Weights, sources: &ExpertSources, bank: &DeviceSlice, slot_bytes: usize,
    geom: &ExpertGeom, layer: u32, fills: &[(u32, u32, u32)], ring: &mut PinnedRing,
    h2d: &CudaStream, dp: Option<&Dp>, scan: bool, chunks: Option<&mut ChunkSink<'_>>,
) -> Result<()> {
    stage_fills_streaming(w, sources, bank, slot_bytes, geom, layer, fills, ring, h2d, dp, scan, chunks, |_, _| Ok(()))
}

#[expect(clippy::too_many_arguments, reason = "one batch's staging needs the full (weight, source, bank, geometry) bundle")]
#[expect(clippy::too_many_lines, reason = "Keep the DMA ordering and descriptor publication in a single auditable sequence")]
pub(crate) fn stage_fills_streaming(
    w: &Weights, sources: &ExpertSources, bank: &DeviceSlice, slot_bytes: usize,
    geom: &ExpertGeom, layer: u32, fills: &[(u32, u32, u32)], ring: &mut PinnedRing,
    h2d: &CudaStream, dp: Option<&Dp>, scan: bool, mut chunks: Option<&mut ChunkSink<'_>>,
    mut on_chunk: impl FnMut(usize, &mut PinnedRing) -> Result<()>,
) -> Result<()> {
    if fills.is_empty() {
        return Ok(());
    }
    // With the device pager's pinned pool resident, a miss is one DMA from
    // the pool (pinned, slot-laid-out) into its bank slot: no staging
    // threads, no page-cache dependence.
    if let Some(d) = dp {
        for &(_, fe, slot) in fills {
            let src = d.pool_region(layer, fe)?;
            // SAFETY: the bank is a live device buffer with room for every
            // slot; the pool region outlives the copy (engine-owned).
            unsafe {
                sys::memcpy_async(
                    bank.as_ptr().add(slot as usize * slot_bytes).cast(),
                    src.as_const_ptr().cast(),
                    slot_bytes,
                    sys::MEMCPY_H2D,
                    h2d.raw(),
                )?;
                if let Some(sink) = chunks.as_deref_mut() {
                    if let Some(ci) = sink.push(slot)? {
                        on_chunk(ci, ring)?;
                    }
                }
            }
        }
        return Ok(());
    }
    let md = &w.dir;
    if let Some(cache) = &sources.smart {
        // Stage chunk by chunk in plan order so each chunk's completion event
        // fires before later chunks' copies, even though the cache serves
        // direct leases first inside a chunk.
        let chunk_slots: Vec<Vec<(u32, u32)>> = match chunks.as_deref() {
            Some(sink) => sink.chunks().to_vec(),
            None => vec![fills.iter().map(|&(_, expert, slot)| (expert, slot)).collect()],
        };
        let mut stage = || -> Result<()> {
            let mut guard = cache.lock().expect("smart cache poisoned");
            guard.reap_direct()?;
            if scan {
                guard.sample(crate::smart_mem::Sample::Throttled);
            }
            let enqueue = |slot: u32, block: &PinnedBlock| -> Result<()> {
                let dst = bank.range(slot as usize * slot_bytes, slot_bytes);
                sys::memcpy_async(dst.as_ptr().cast(), block.ptr().cast(), slot_bytes,
                    sys::MEMCPY_H2D, h2d.raw())?;
                Ok(())
            };
            let mut notify = |slot: u32, chunks: &mut Option<&mut ChunkSink<'_>>, ring: &mut PinnedRing| -> Result<()> {
                if let Some(sink) = chunks.as_deref_mut() {
                    if let Some(ci) = sink.push(slot)? {
                        on_chunk(ci, ring)?;
                    }
                }
                Ok(())
            };
            #[cfg(target_os = "linux")]
            {
                md.prefetch_tensors(fills.iter()
                    .filter(|&&(l, e, _)| !guard.has_hit((l, e)))
                    .flat_map(|&(_, e, _)| sources.get(layer, e)));
            }
            let mut direct_hits = 0usize;
            let mut resident_hits = 0usize;
            let mut promote_slot: Option<usize> = None;
            for chunk in &chunk_slots {
                let mut direct = Vec::new();
                let mut remaining = Vec::new();
                for &(expert, slot) in chunk {
                    if let Some(lease) = guard.lease_direct((layer, expert)) {
                        direct.push((expert, slot, lease));
                    } else {
                        remaining.push((expert, slot));
                    }
                }
                for (expert, slot, lease) in direct {
                    let transfer = lease.enqueue(&bank.range(slot as usize * slot_bytes, slot_bytes), h2d)?;
                    guard.retain_direct(transfer);
                    if (slot as usize) < sources.exclusive_slots {
                        guard.drop_exclusive((layer, expert));
                    }
                    direct_hits += 1;
                    notify(slot, &mut chunks, ring)?;
                }
                let (resident, cold): (Vec<_>, Vec<_>) = remaining.into_iter()
                    .partition(|&(expert, _)| guard.has_hit((layer, expert)));
                resident_hits += resident.len();
                if sources.fill_threads > 1 && !resident.is_empty() {
                    let mut pool = sources.fill_pool.as_ref().expect("enabled copy pool")
                        .lock().expect("expert copy pool poisoned");
                    if resident.len() == 1 {
                        let (expert, slot) = resident[0];
                        let mut block = ring.alloc(slot_bytes)?;
                        let p = guard.touch_hit_deferred((layer, expert));
                        if promote_slot.is_none() { promote_slot = p; }
                        let dst = block.as_mut_slice();
                        pool.copy_slice(guard.resident_bytes((layer, expert), dst.len()), dst);
                        ring.mark_h2d();
                        enqueue(slot, &block)?;
                        if (slot as usize) < sources.exclusive_slots {
                            guard.drop_exclusive((layer, expert));
                        }
                        notify(slot, &mut chunks, ring)?;
                    } else {
                        for wave in resident.chunks(sources.fill_threads) {
                            let mut blocks = (0..wave.len()).map(|_| ring.alloc(slot_bytes))
                                .collect::<Result<Vec<_>>>()?;
                            for &(expert, _) in wave {
                                let p = guard.touch_hit_deferred((layer, expert));
                                if promote_slot.is_none() { promote_slot = p; }
                            }
                            pool.copy_wave(wave.iter().zip(blocks.iter_mut().map(PinnedBlock::as_mut_slice))
                                .map(|(&(expert, _), dst)| (guard.resident_bytes((layer, expert), dst.len()), dst)));
                            ring.mark_h2d();
                            for (&(expert, slot), block) in wave.iter().zip(&blocks) {
                                enqueue(slot, block)?;
                                if (slot as usize) < sources.exclusive_slots {
                                    guard.drop_exclusive((layer, expert));
                                }
                                notify(slot, &mut chunks, ring)?;
                            }
                        }
                    }
                } else {
                    for (expert, slot) in resident {
                        let mut block = ring.alloc(slot_bytes)?;
                        let (hit, p) = guard.copy_hit_deferred((layer, expert), block.as_mut_slice());
                        debug_assert!(hit);
                        if promote_slot.is_none() { promote_slot = p; }
                        ring.mark_h2d();
                        enqueue(slot, &block)?;
                        if (slot as usize) < sources.exclusive_slots {
                            guard.drop_exclusive((layer, expert));
                        }
                        notify(slot, &mut chunks, ring)?;
                    }
                }
                let cold_wave = sources.fill_threads.max(2);
                for wave in cold.chunks(cold_wave) {
                    let mut blocks = (0..wave.len()).map(|_| ring.alloc(slot_bytes))
                        .collect::<Result<Vec<_>>>()?;
                    let mut ssd_flags = vec![false; wave.len()];
                    if sources.fill_threads > 1 && wave.len() >= 2 {
                        for (sub_wave, (sub_blocks, sub_flags)) in wave.chunks(sources.fill_threads)
                            .zip(blocks.chunks_mut(sources.fill_threads).zip(ssd_flags.chunks_mut(sources.fill_threads)))
                        {
                            let mut err = None;
                            std::thread::scope(|scope| {
                                let handles: Vec<_> = sub_wave.iter().zip(sub_blocks.iter_mut())
                                    .map(|(&(expert, _), block)| {
                                        let host = block.as_mut_slice();
                                        scope.spawn(move || fill_block(md, sources, geom, layer, expert, host))
                                    })
                                    .collect();
                                for (flag, h) in sub_flags.iter_mut().zip(handles) {
                                    match h.join().expect("cold fill worker panicked") {
                                        Ok(did_ssd) => *flag = did_ssd,
                                        Err(e) if err.is_none() => err = Some(e),
                                        Err(_) => {}
                                    }
                                }
                            });
                            if let Some(e) = err { return Err(e); }
                        }
                    } else {
                        for ((&(expert, _), block), flag) in wave.iter().zip(&mut blocks).zip(&mut ssd_flags) {
                            *flag = fill_block(md, sources, geom, layer, expert, block.as_mut_slice())?;
                        }
                    }
                    // Queue H2D + compute wave first so the GPU starts immediately,
                    // then admit into SmartMemory and drop page-cache pages while DMA runs.
                    ring.mark_h2d();
                    for (&(_, slot), block) in wave.iter().zip(&blocks) {
                        enqueue(slot, block)?;
                        notify(slot, &mut chunks, ring)?;
                    }
                    for ((&(expert, slot), block), &did_ssd) in wave.iter().zip(&blocks).zip(&ssd_flags) {
                        if did_ssd {
                            sources.ssd_expert_reads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        let host = &block.as_slice()[..slot_bytes];
                        let admitted = if (slot as usize) < sources.exclusive_slots { false }
                            else if scan { guard.admit_scan((layer, expert), host) }
                            else { guard.admit((layer, expert), host) };
                        if admitted || (slot as usize) < sources.exclusive_slots {
                            md.advise_dontneed_tensors(sources.get(layer, expert).iter());
                        }
                    }
                }
            }
            if let Some(slot) = promote_slot {
                if scan {
                    guard.promote_if_hot(slot);
                } else {
                    sources.set_deferred_promote(slot);
                }
            }
            profile::count("ram_lookups", fills.len() as u64);
            profile::count("ram_direct_hits", direct_hits as u64);
            profile::count("ram_hits", (direct_hits + resident_hits) as u64);
            Ok(())
        };
        return stage().inspect_err(|_| {
            // Earlier fills may already be queued without the caller's event.
            let _ = h2d.synchronize();
        });
    }
    // the copies are disjoint and host-bandwidth-bound; a layer visit has
    // only a handful of misses, so stay single-threaded below a batch whose
    // memcpy time beats the thread-spawn tax
    let threads = if fills.len() >= if sources.preload_enabled { 2 } else { 8 } {
        std::thread::available_parallelism()
            .map_or(2, std::num::NonZero::get)
            .min(4).min(fills.len())
    } else {
        1
    };
    let mut blocks = (0..fills.len()).map(|_| ring.alloc(slot_bytes)).collect::<Result<Vec<_>>>()?;
    let mut pool = sources.hot.as_ref().map(|p| p.lock().expect("expert cache poisoned"));
    let hits = pool.as_mut().map(|pool| {
        fills.iter().zip(&mut blocks).map(|(&(_, expert, _), block)| {
            pool.copy_hit((layer, expert), block.as_mut_slice())
        }).collect::<Vec<_>>()
    });
    if threads == 1 {
        for (i, (block, &(_, expert, _))) in blocks.iter_mut().zip(fills).enumerate() {
            if hits.as_ref().is_some_and(|h| h[i]) { continue; }
            let host = block.as_mut_slice();
            if hits.is_some() { host.fill(0); }
            if fill_block(md, sources, geom, layer, expert, host)? {
                sources.ssd_expert_reads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    } else {
        let per = fills.len().div_ceil(threads);
        std::thread::scope(|scope| -> Result<()> {
            let mut workers = Vec::with_capacity(threads);
            for (batch, (chunk, chunk_fills)) in blocks.chunks_mut(per).zip(fills.chunks(per)).enumerate() {
                let jobs: Vec<_> = chunk
                    .iter_mut()
                    .zip(chunk_fills)
                    .enumerate()
                    .filter(|(i, _)| !hits.as_ref().is_some_and(|h| h[batch * per + i]))
                    .map(|(_, (block, &(_, expert, _)))| (SlotDst(block.ptr()), block.len(), expert))
                    .collect();
                if jobs.is_empty() { continue; }
                let cache_enabled = hits.is_some();
                workers.push(scope.spawn(move || -> Result<()> {
                    for (dst, len, expert) in jobs {
                        // SAFETY: each job owns a disjoint pinned block.
                        // The ring is not reused until the scope joins and DMA retires.
                        let host = unsafe { dst.bytes_of(len) };
                        if cache_enabled { host.fill(0); }
                        if fill_block(md, sources, geom, layer, expert, host)? {
                            sources.ssd_expert_reads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    Ok(())
                }));
            }
            for worker in workers {
                worker.join().expect("expert staging worker panicked")?;
            }
            Ok(())
        })?;
    }
    if let (Some(pool), Some(hits)) = (pool.as_mut(), hits) {
        let n_hits = hits.iter().filter(|&&hit| hit).count();
        profile::count("ram_hits", n_hits as u64);
        profile::count("ram_lookups", fills.len() as u64);
        for ((&(_, expert, _), block), hit) in fills.iter().zip(&mut blocks).zip(hits) {
            if !hit { pool.admit((layer, expert), block.as_mut_slice()); }
        }
    }
    drop(pool);
    if sources.preload_enabled {
        profile::count("ram_lookups", fills.len() as u64);
        profile::count("ram_hits", fills.iter().filter(|&&(_, e, _)| sources.preloaded(layer, e).is_some()).count() as u64);
    }
    ring.mark_h2d();
    for (&(_, _, slot), block) in fills.iter().zip(&blocks) {
        debug_assert_eq!(slot_bytes, block.len());
        // SAFETY: the bank is a live device buffer with room for every
        // slot; the pinned block outlives the copy until the next ring
        // recycle (the caller's event/sync discipline bounds it).
        unsafe {
            sys::memcpy_async(
                bank.as_ptr().add(slot as usize * slot_bytes).cast(),
                block.ptr().cast(),
                slot_bytes,
                sys::MEMCPY_H2D,
                h2d.raw(),
            )?;
        }
        if let Some(sink) = chunks.as_deref_mut() {
            if let Some(ci) = sink.push(slot)? {
                on_chunk(ci, ring)?;
            }
        }
    }
    Ok(())
}

/// Stage one expert's nine pieces into pinned memory in slot layout and
/// enqueue one async H2D into its bank slot.
#[expect(
    clippy::too_many_arguments,
    reason = "the slot addressing and the staging ring are all caller context"
)]
/// Stage one expert's nine pieces into pinned memory in slot layout and
/// async-H2D it into its bank slot. Also the loader's priming path (the
/// MTP bank's full-residency staging).
pub(crate) fn stage_expert_pub(
    w: &Weights,
    sources: &ExpertSources,
    bank: &DeviceSlice,
    slot_bytes: usize,
    geom: &ExpertGeom,
    layer: u32,
    expert: u32,
    slot: u32,
    ring: &mut PinnedRing,
    h2d: &CudaStream,
) -> Result<()> {
    stage_expert(w, sources, bank, slot_bytes, geom, layer, expert, slot, ring, h2d)
}

#[expect(
    clippy::too_many_arguments,
    reason = "one slot's staging needs the full (weight, source, bank, geometry) bundle"
)]
pub(super) fn stage_expert(
    w: &Weights,
    sources: &ExpertSources,
    bank: &DeviceSlice,
    slot_bytes: usize,
    geom: &ExpertGeom,
    layer: u32,
    expert: u32,
    slot: u32,
    ring: &mut PinnedRing,
    h2d: &CudaStream,
) -> Result<()> {
    let mut block = ring.alloc(slot_bytes)?;
    if fill_block(&w.dir, sources, geom, layer, expert, block.as_mut_slice())? {
        sources.ssd_expert_reads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    // SAFETY: the bank is a live device buffer with room for every slot; the
    // pinned block outlives the copy until the next ring recycle.
    unsafe {
        sys::memcpy_async(
            bank.as_ptr().add(slot as usize * slot_bytes).cast(),
            block.ptr().cast(),
            slot_bytes,
            sys::MEMCPY_H2D,
            h2d.raw(),
        )?;
    }
    ring.mark_h2d();
    Ok(())
}
