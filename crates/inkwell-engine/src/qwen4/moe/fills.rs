use super::{Weights, ExpertSources, DeviceSlice, ExpertGeom, PinnedRing, CudaStream, Dp, Result, sys, PinnedBlock, profile, fill_block};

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

/// Stage `fills` in parallel: allocate one pinned slot block per miss, copy
/// the nine mmap pieces into the blocks on a small thread pool (the copies
/// are disjoint and dominate warm-cache fill latency), then enqueue the H2D
/// copies in fill order.
#[expect(
    clippy::too_many_arguments,
    reason = "one batch's staging needs the full (weight, source, bank, geometry) bundle"
)]
#[expect(clippy::too_many_lines, reason = "Keep the DMA ordering and descriptor publication in a single auditable sequence")]
pub(crate) fn stage_fills(
    w: &Weights,
    sources: &ExpertSources,
    bank: &DeviceSlice,
    slot_bytes: usize,
    geom: &ExpertGeom,
    layer: u32,
    fills: &[(u32, u32, u32)],
    ring: &mut PinnedRing,
    h2d: &CudaStream,
    dp: Option<&Dp>,
    scan: bool,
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
            }
        }
        return Ok(());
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
    let md = &w.dir;
    if let Some(cache) = &sources.smart {
        let mut stage = || -> Result<()> {
            let mut guard = cache.lock().expect("smart cache poisoned");
            guard.reap_direct()?;
            guard.sample(crate::smart_mem::Sample::Throttled);
            let enqueue = |slot: u32, block: &PinnedBlock| -> Result<()> {
                let dst = bank.range(slot as usize * slot_bytes, slot_bytes);
                sys::memcpy_async(dst.as_ptr().cast(), block.ptr().cast(), slot_bytes,
                    sys::MEMCPY_H2D, h2d.raw())?;
                Ok(())
            };
            let mut direct = Vec::new();
            let mut remaining = Vec::new();
            for &(_, expert, slot) in fills {
                if let Some(lease) = guard.lease_direct((layer, expert)) {
                    direct.push((slot, lease));
                } else {
                    remaining.push((expert, slot));
                }
            }
            drop(guard);
            let mut transfers = Vec::with_capacity(direct.len());
            for (slot, lease) in direct {
                transfers.push(lease.enqueue(&bank.range(slot as usize * slot_bytes, slot_bytes), h2d)?);
            }
            let mut guard = cache.lock().expect("smart cache poisoned");
            let direct_hits = transfers.len();
            for transfer in transfers { guard.retain_direct(transfer); }
            profile::count("ram_lookups", fills.len() as u64);
            profile::count("ram_direct_hits", direct_hits as u64);
            let (resident, cold): (Vec<_>, Vec<_>) = remaining.into_iter()
                .partition(|&(expert, _)| guard.has_hit((layer, expert)));
            profile::count("ram_hits", (direct_hits + resident.len()) as u64);
            if sources.fill_threads > 1 && resident.len() >= 2 {
                let mut pool = sources.fill_pool.as_ref().expect("enabled copy pool")
                    .lock().expect("expert copy pool poisoned");
                for wave in resident.chunks(sources.fill_threads) {
                    let mut blocks = (0..wave.len()).map(|_| ring.alloc(slot_bytes))
                        .collect::<Result<Vec<_>>>()?;
                    for &(expert, _) in wave { guard.touch_hit((layer, expert)); }
                    pool.copy_wave(wave.iter().zip(blocks.iter_mut().map(PinnedBlock::as_mut_slice))
                        .map(|(&(expert, _), dst)| (guard.resident_bytes((layer, expert), dst.len()), dst)));
                    for (&(_, slot), block) in wave.iter().zip(&blocks) { enqueue(slot, block)?; }
                }
            } else {
                for (expert, slot) in resident {
                    let mut block = ring.alloc(slot_bytes)?;
                    let hit = guard.copy_hit((layer, expert), block.as_mut_slice());
                    debug_assert!(hit);
                    enqueue(slot, &block)?;
                }
            }
            for wave in cold.chunks(8) {
                #[cfg(target_os = "linux")]
                md.prefetch_tensors(wave.iter().flat_map(|&(expert, _)| sources.get(layer, expert)));
                for &(expert, slot) in wave {
                    let mut block = ring.alloc(slot_bytes)?;
                    let host = block.as_mut_slice();
                    host.fill(0);
                    if fill_block(md, sources, geom, layer, expert, host)? {
                        sources.ssd_expert_reads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    let admitted = if (slot as usize) < sources.exclusive_slots { false }
                        else if scan { guard.admit_scan((layer, expert), host) }
                        else { guard.admit((layer, expert), host) };
                    if admitted || (slot as usize) < sources.exclusive_slots {
                        md.advise_dontneed_tensors(sources.get(layer, expert).iter());
                    }
                    enqueue(slot, &block)?;
                }
            }
            Ok(())
        };
        return stage().inspect_err(|_| {
            // Earlier fills may already be queued without the caller's event.
            let _ = h2d.synchronize();
        });
    }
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
    Ok(())
}
