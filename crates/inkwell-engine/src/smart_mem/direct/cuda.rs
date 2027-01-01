use std::{collections::HashMap, sync::Arc};

use inkwell_core::Result;
use inkwell_cuda::{CudaEvent, CudaStream, DeviceSlice, PinnedBlock, sys};

use crate::smart_mem::MIB;
use crate::smart_mem::{Key, SmartMemory};

#[derive(Debug)]
pub(super) struct Resident {
    epoch: u64,
    bytes: PinnedBlock,
}

/// Spare host RAM above the reserve needed before any slab slot is page-locked
/// in place. A 7 GiB desktop therefore locks none.
const IN_PLACE_HEADROOM: usize = 4096 * MIB;
/// Spare host RAM above the reserve that in-place locking never touches.
const IN_PLACE_MARGIN: usize = 2048 * MIB;

#[derive(Debug, Default)]
pub(in crate::smart_mem) struct Direct {
    slots: HashMap<usize, Arc<Resident>>,
    /// Slab slots page-locked where they lie: zero-copy like `slots`, but
    /// still evictable, so they never count toward [`Self::cap`].
    in_place: HashMap<usize, Arc<Resident>>,
    in_place_bytes: usize,
    in_place_cap: usize,
    pending: Vec<Transfer>,
    free: Vec<PinnedBlock>,
    events: Vec<CudaEvent>,
    stride: usize,
    epoch: u64,
}

impl Direct {
    pub(in crate::smart_mem) fn free_slots(&self) -> usize { self.free.len() }
    pub(in crate::smart_mem) fn resident_slots(&self) -> usize { self.slots.len() }
    pub(in crate::smart_mem) fn cap(&self) -> usize { self.slots.len() + self.free.len() }
    pub(in crate::smart_mem) fn max_len(&self) -> usize { self.stride }
    pub(in crate::smart_mem) fn has_free(&self) -> bool { !self.free.is_empty() }
    /// Whether `slot` owns a block of the fixed pinned pool.
    pub(in crate::smart_mem) fn is_pinned(&self, slot: usize) -> bool { self.slots.contains_key(&slot) }
    /// Whether `slot` can be read by DMA without a staging copy.
    pub(in crate::smart_mem) fn is_direct(&self, slot: usize) -> bool { self.resident(slot).is_some() }

    fn resident(&self, slot: usize) -> Option<&Arc<Resident>> {
        self.slots.get(&slot).or_else(|| self.in_place.get(&slot))
    }

    /// Page-lock slab slot `slot` in place; a driver refusal stops further tries.
    ///
    /// # Safety
    /// `ptr..ptr + len` must be `slot`'s own page-aligned slab range, and
    /// [`Self::release`] must run before those pages are discarded or unmapped.
    unsafe fn lock_in_place(&mut self, slot: usize, ptr: *mut u8, len: usize) -> bool {
        // SAFETY: forwarded from the caller's contract.
        let Ok(bytes) = (unsafe { PinnedBlock::register_in_place(ptr, len) }) else {
            self.in_place_cap = self.in_place_bytes;
            return false;
        };
        self.epoch = self.epoch.wrapping_add(1);
        self.in_place_bytes += len;
        self.in_place.insert(slot, Arc::new(Resident { bytes, epoch: self.epoch }));
        true
    }

    pub(in crate::smart_mem) fn configure(&mut self, slots: usize, stride: usize) {
        if slots == 0 {
            self.free.clear();
            self.events.clear();
            return;
        }
        let Ok(events) = (0..1024).map(|_| CudaEvent::dependency()).collect::<Result<Vec<_>>>() else { return; };
        let Ok(free) = PinnedBlock::fixed_pool(slots, stride) else { return; };
        self.free = free;
        self.events = events;
        self.stride = stride;
    }

    pub(in crate::smart_mem) fn bytes(&self, slot: usize, len: usize) -> Option<&[u8]> {
        self.slots.get(&slot).map(|r| &r.bytes.as_slice()[..len])
    }

    pub(in crate::smart_mem) fn leased(&self, slot: usize) -> bool {
        self.resident(slot).is_some_and(|r| Arc::strong_count(r) > 1)
    }

    pub(in crate::smart_mem) fn release(&mut self, slot: usize) {
        if let Some(r) = self.slots.remove(&slot) {
            self.free.push(Arc::try_unwrap(r).expect("leased slots cannot be evicted").bytes);
        }
        if let Some(r) = self.in_place.remove(&slot) {
            let bytes = Arc::try_unwrap(r).expect("leased slots cannot be evicted").bytes;
            self.in_place_bytes -= bytes.len();
        }
    }

    pub(in crate::smart_mem) fn admit(&mut self, slot: usize, src: &[u8], _reserve: usize) -> bool {
        if src.len() > self.stride { return false; }
        let Some(mut bytes) = self.free.pop() else { return false; };
        bytes.as_mut_slice()[..src.len()].copy_from_slice(src);
        self.epoch = self.epoch.wrapping_add(1);
        self.slots.insert(slot, Arc::new(Resident { bytes, epoch: self.epoch }));
        true
    }

    pub(in crate::smart_mem) fn swap_pin(
        &mut self,
        hot_slot: usize,
        hot_src: &[u8],
        victim_slot: usize,
        vic_len: usize,
        mut write_victim: impl FnMut(&[u8]),
    ) -> bool {
        if self.leased(victim_slot) {
            return false;
        }
        if self.slots.get(&victim_slot).is_none_or(|v| hot_src.len() > v.bytes.len()) {
            return false;
        }
        let Some(victim) = self.slots.remove(&victim_slot) else {
            return false;
        };
        let mut bytes = Arc::try_unwrap(victim).expect("leased slots cannot be evicted").bytes;
        let out_len = vic_len.min(bytes.len());
        write_victim(&bytes.as_slice()[..out_len]);
        bytes.as_mut_slice()[..hot_src.len()].copy_from_slice(hot_src);
        self.epoch = self.epoch.wrapping_add(1);
        self.slots.insert(hot_slot, Arc::new(Resident { bytes, epoch: self.epoch }));
        true
    }
    pub(in crate::smart_mem) fn replace_pin(&mut self, hot_slot: usize, hot_src: &[u8], victim_slot: usize) -> bool {
        if self.leased(victim_slot) || self.slots.get(&victim_slot).is_none_or(|v| hot_src.len() > v.bytes.len()) { return false; }
        let Some(victim) = self.slots.remove(&victim_slot) else { return false; };
        let mut bytes = Arc::try_unwrap(victim).expect("leased slots cannot be evicted").bytes;
        bytes.as_mut_slice()[..hot_src.len()].copy_from_slice(hot_src);
        self.epoch = self.epoch.wrapping_add(1);
        self.slots.insert(hot_slot, Arc::new(Resident { bytes, epoch: self.epoch }));
        true
    }
}
impl SmartMemory {
    pub(crate) fn configure_direct(&mut self, cap_mib: Option<usize>) {
        self.configure_direct_with_stride(cap_mib, self.slab.max_stride());
    }
    pub(crate) fn configure_direct_with_stride(&mut self, cap_mib: Option<usize>, stride: usize) {
        let aligned = stride.next_multiple_of(4096).min(self.slab.max_stride());
        if aligned == 0 { return; }
        let available = crate::smart_mem::available_bytes();
        let slots = self.pin_budget_with_stride(cap_mib, available, aligned);
        self.direct.configure(slots, aligned);
        self.sample(crate::smart_mem::Sample::Immediate);
    }

    /// Allow hot slab slots to be page-locked in place, sized from the
    /// `available` host RAM measured before this cache filled any of it.
    pub(crate) fn enable_in_place(&mut self, available: usize) {
        if !self.direct.events.is_empty() {
            self.direct.in_place_cap = in_place_budget(available, self.reserve);
        }
    }

    /// Whether `slot` holds an expert that may be page-locked in place now.
    pub(crate) fn can_lock_in_place(&self, slot: usize) -> bool {
        self.tier == Some(crate::smart_mem::MemoryTier::RamActive)
            && self.slots.get(slot).is_some_and(Option::is_some)
            && !self.direct.is_direct(slot)
            && self.direct.in_place_bytes + self.locked_len(slot) <= self.direct.in_place_cap
    }

    /// Page-lock a hot slab slot where it lies, making later hits zero-copy.
    pub(crate) fn lock_in_place(&mut self, slot: usize) -> bool {
        if !self.can_lock_in_place(slot) { return false; }
        #[cfg(unix)]
        {
            let (len, off) = (self.locked_len(slot), self.slab.range(slot).0);
            // SAFETY: `slot` is a live slab index, so its range is in bounds.
            let ptr = unsafe { self.slab.map.as_mut_ptr().add(off) };
            // SAFETY: slab ranges are page-aligned and disjoint. Every path that
            // discards a slot releases it first, and `direct` drops before `slab`.
            unsafe { self.direct.lock_in_place(slot, ptr, len) }
        }
        #[cfg(not(unix))]
        { false }
    }
    fn locked_len(&self, slot: usize) -> usize {
        self.slot_len[slot].next_multiple_of(4096).min(self.slab.cap(slot))
    }

    pub(crate) fn reap_direct(&mut self) -> Result<()> {
        let mut i = 0;
        while i < self.direct.pending.len() {
            if self.direct.pending[i].done.as_ref().expect("pending event").query()? {
                let mut retired = self.direct.pending.swap_remove(i);
                self.direct.events.push(retired.done.take().expect("completed event"));
            } else {
                i += 1;
            }
        }
        Ok(())
    }

    pub(crate) fn has_direct_hit(&self, key: Key) -> bool {
        self.keys.get(&key).is_some_and(|&slot| self.direct.is_direct(slot))
    }

    pub(crate) fn lease_direct(&mut self, key: Key) -> Option<Lease> {
        let slot = *self.keys.get(&key)?;
        let resident = Arc::clone(self.direct.resident(slot)?);
        let done = self.direct.events.pop()?;
        self.touch_hit(key);
        Some(Lease { epoch: resident.epoch, resident, done })
    }
    pub(crate) fn retain_direct(&mut self, transfer: Transfer) {
        self.direct.pending.push(transfer);
    }
}
#[test]
fn split_raw_dma_copies_bit_identically_and_reaps_cleanly() {
    let _gpu = inkwell_cuda::GpuContext::open(0).expect("native CUDA test");
    let mut cache = SmartMemory::new("auto", 2, 4096).expect("cache");
    cache.direct.configure(1, cache.slab.stride);
    let src: Vec<u8> = (0..4096usize).map(|i| u8::try_from((i * 37 + 13) & 0xff).unwrap()).collect();
    assert!(cache.admit((0, 0), &src));
    assert!(cache.has_direct_hit((0, 0)));
    let stream = CudaStream::with_priority(0).expect("stream");
    let mut arena = inkwell_cuda::VramArena::with_capacity(0, 4096).expect("dev arena");
    let dev = arena.alloc(4096).expect("dev alloc");
    let lease = cache.lease_direct((0, 0)).expect("lease");
    // SAFETY: `dev` is a live 4096-byte device allocation.
    let tr = unsafe {
        lease.enqueue_part_raw(dev.as_ptr(), 0, 2560, stream.raw()).expect("part 1");
        lease.enqueue_finish_raw(dev.as_ptr().add(2560), 2560, 1536, stream.raw()).expect("part 2")
    };
    cache.retain_direct(tr);
    stream.synchronize().expect("sync");
    cache.reap_direct().expect("reap");
    let mut got = vec![0u8; 4096];
    sys::memcpy(got.as_mut_ptr().cast(), dev.as_const_ptr().cast(), 4096, sys::MEMCPY_D2H).expect("d2h");
    assert_eq!(got, src);
    assert_eq!(cache.direct.pending.len(), 0);
}
#[test]
fn compact_pin_stride_and_exact_slot_len_swap() {
    let _gpu = inkwell_cuda::GpuContext::open(0).expect("native CUDA test");
    let mut cache = SmartMemory::new("auto", 4, 8192).expect("cache");
    cache.direct.configure(1, 4096);
    assert_eq!(cache.direct.max_len(), 4096);
    cache.reserve = 0;
    cache.tier = Some(crate::smart_mem::MemoryTier::RamActive);
    cache.target = 4;
    let vic_src = vec![0x11u8; 1536];
    let big_src = vec![0x22u8; 6144];
    let hot_src = vec![0x33u8; 3072];
    assert!(cache.admit((0, 0), &vic_src));
    assert!(cache.has_direct_hit((0, 0)));
    assert!(cache.admit((0, 1), &big_src));
    assert!(!cache.has_direct_hit((0, 1)));
    assert!(cache.admit((0, 2), &hot_src));
    assert!(!cache.has_direct_hit((0, 2)));
    let (vic_slot, big_slot, hot_slot) = (cache.keys[&(0, 0)], cache.keys[&(0, 1)], cache.keys[&(0, 2)]);
    assert!(cache.can_pin_slot(hot_slot));
    assert!(!cache.can_pin_slot(big_slot));
    // Oversized promotion is a no-op.
    cache.promote_if_hot(big_slot);
    assert!(cache.has_direct_hit((0, 0)));
    assert!(!cache.has_direct_hit((0, 1)));
    // Mark sentinel bytes past `vic_len` inside victim's slab slot and verify swap doesn't touch them.
    cache.promote_if_hot(hot_slot);
    assert!(cache.has_direct_hit((0, 2)));
    assert!(!cache.has_direct_hit((0, 0)));
    assert_eq!(cache.slab.slice(vic_slot, 1536), vic_src.as_slice());
    assert_eq!(&cache.slab.slice(vic_slot, 4096)[1536..], &vec![0u8; 4096 - 1536][..]);
    let mut got_hot = vec![0u8; 3072];
    assert!(cache.copy_hit((0, 2), &mut got_hot));
    assert_eq!(got_hot, hot_src);
    let mut got_vic = vec![0u8; 1536];
    assert!(cache.copy_hit((0, 0), &mut got_vic));
    assert_eq!(got_vic, vic_src);
}
#[cfg(test)]
fn pinned_slots(cap_mib: Option<usize>, total: usize, stride: usize, available: usize, reserve: usize) -> usize {
    let cap = cap_mib.unwrap_or(5120).saturating_mul(MIB);
    let headroom = if cap_mib.is_some() { 512 * MIB } else { 1024 * MIB };
    let spare = available.saturating_sub(reserve).saturating_sub(headroom);
    total.min(cap.min(spare) / stride)
}
/// Nothing until [`IN_PLACE_HEADROOM`] is spare, then 2 bytes per further spare
/// byte, always leaving [`IN_PLACE_MARGIN`] above the reserve unlocked.
fn in_place_budget(available: usize, reserve: usize) -> usize {
    let spare = available.saturating_sub(reserve);
    let ramp = spare.saturating_sub(IN_PLACE_HEADROOM).saturating_mul(2);
    ramp.min(spare.saturating_sub(IN_PLACE_MARGIN))
}
#[test]
fn in_place_budget_is_zero_on_a_tight_desktop_and_grows_with_headroom() {
    let budget = |available_gib: usize| in_place_budget(available_gib * 1024 * MIB, 3072 * MIB) / MIB;
    assert_eq!([0, 3, 7, 8, 10, 11].map(budget), [0, 0, 0, 2048, 5120, 6144]);
}
#[test]
fn in_place_slots_dma_without_copying_and_stay_evictable() {
    let _gpu = inkwell_cuda::GpuContext::open(0).expect("native CUDA test");
    let mut cache = SmartMemory::new("auto", 3, 8192).expect("cache");
    cache.direct.configure(1, 4096);
    cache.reserve = 0;
    cache.tier = Some(crate::smart_mem::MemoryTier::RamActive);
    cache.target = 3;
    // Larger than the pinned pool's stride, so only in-place locking fits it.
    let src: Vec<u8> = (0..6000usize).map(|i| u8::try_from((i * 31 + 7) & 0xff).unwrap()).collect();
    assert!(cache.admit((0, 0), &src));
    assert!(cache.admit((0, 1), &src));
    let (slot, other) = (cache.keys[&(0, 0)], cache.keys[&(0, 1)]);
    assert!(!cache.lock_in_place(slot), "disabled until a budget is set");
    cache.direct.in_place_cap = 8192;
    assert!(cache.lock_in_place(slot));
    assert!(!cache.can_lock_in_place(other), "budget is spent");
    assert!(cache.has_direct_hit((0, 0)) && !cache.direct.is_pinned(slot));
    let stream = CudaStream::with_priority(0).expect("stream");
    let mut arena = inkwell_cuda::VramArena::with_capacity(0, 8192).expect("dev arena");
    let dev = arena.alloc(6000).expect("dev alloc");
    let lease = cache.lease_direct((0, 0)).expect("lease");
    // SAFETY: `dev` is a live device allocation of `src.len()` bytes.
    let tr = unsafe { lease.enqueue_finish_raw(dev.as_ptr(), 0, src.len(), stream.raw()).expect("dma") };
    cache.retain_direct(tr);
    cache.drop_exclusive((0, 0));
    assert!(cache.has_hit((0, 0)), "an in-flight slot cannot be dropped");
    stream.synchronize().expect("sync");
    cache.reap_direct().expect("reap");
    let mut got = vec![0u8; src.len()];
    sys::memcpy(got.as_mut_ptr().cast(), dev.as_const_ptr().cast(), src.len(), sys::MEMCPY_D2H).expect("d2h");
    assert_eq!(got, src);
    cache.drop_exclusive((0, 0));
    assert!(!cache.has_hit((0, 0)));
    assert_eq!(cache.direct.in_place_bytes, 0);
    assert_eq!(cache.slab.slice(slot, 8192), [0; 8192]);
    assert!(cache.admit((0, 2), &[9; 6000]));
    assert!(cache.lock_in_place(cache.keys[&(0, 2)]));
}
#[test]
fn pool_budget_preserves_reserve_and_cache_cap() {
    assert_eq!(pinned_slots(Some(1800), 300, MIB, 4096 * MIB, 3072 * MIB), 300);
    assert_eq!(pinned_slots(Some(1800), 900, MIB, 4096 * MIB, 3072 * MIB), 512);
    assert_eq!(pinned_slots(Some(0), 900, MIB, 4096 * MIB, 3072 * MIB), 0);
}
#[test]
fn pressure_discards_anonymous_slots_before_pinned_slots() {
    let _gpu = inkwell_cuda::GpuContext::open(0).expect("native CUDA test");
    let mut cache = SmartMemory::new("auto", 4, 4096).expect("cache");
    cache.direct.configure(2, cache.slab.stride);
    assert_eq!(cache.direct.free_slots(), 2);
    cache.reserve = 3072 * MIB;
    cache.tier = Some(crate::smart_mem::MemoryTier::RamActive);
    cache.target = 4;
    for expert in 0..4 {
        assert!(cache.admit((0, expert), &[u8::try_from(expert).unwrap(); 4096]));
    }
    cache.update(&crate::smart_mem::PressureSample { available: 3071 * MIB, ..Default::default() });
    assert_eq!(cache.target, 2);
    assert_eq!(cache.resident(), 2);
    assert_eq!(cache.direct.resident_slots(), 2);
    let mut out = [0; 4096];
    assert!(cache.copy_hit((0, 1), &mut out));
    assert_eq!(out, [1; 4096]);
    assert!(!cache.has_hit((0, 2)));
    assert!(!cache.has_hit((0, 3)));
}
#[test]
fn configure_zero_clears_previous_blocks_and_events() {
    let _gpu = inkwell_cuda::GpuContext::open(0).expect("native CUDA test");
    let mut cache = SmartMemory::new("auto", 4, 4096).expect("cache");
    cache.direct.configure(2, cache.slab.stride);
    assert_eq!((cache.direct.free_slots(), cache.direct.events.is_empty()), (2, false));
    cache.direct.configure(0, cache.slab.stride);
    assert_eq!((cache.direct.free_slots(), cache.direct.cap(), cache.direct.events.is_empty()), (0, 0, true));
}
#[test]
fn paid_pinned_slots_stay_usable_under_pressure_and_hot_slab_promotes() {
    let _gpu = inkwell_cuda::GpuContext::open(0).expect("native CUDA test");
    let mut cache = SmartMemory::new("auto", 4, 4096).expect("cache");
    cache.direct.configure(2, cache.slab.stride);
    cache.reserve = 3072 * MIB;
    cache.update(&crate::smart_mem::PressureSample { available: 2048 * MIB, ..Default::default() });
    assert_eq!(cache.target, 2);
    assert!(cache.admit((0, 0), &[10; 4096]) && cache.admit((0, 1), &[11; 4096]));
    assert_eq!(cache.direct.resident_slots(), 2);
    cache.tier = Some(crate::smart_mem::MemoryTier::RamActive);
    cache.target = 4;
    assert!(cache.admit((0, 2), &[12; 4096]) && cache.admit((0, 3), &[13; 4096]));
    assert!(!cache.has_direct_hit((0, 2)));
    let mut out = [0; 4096];
    assert!(cache.copy_hit((0, 2), &mut out)); // 1st hit sets touched
    assert_eq!(out, [12; 4096]);
    assert!(!cache.has_direct_hit((0, 2)));
    let hot = cache.keys[&(0, 2)];
    assert!(cache.copy_hit((0, 2), &mut out)); // 2nd hit swaps into a pinned slot
    assert_eq!(out, [12; 4096]);
    assert!(cache.has_direct_hit((0, 2)));
    assert!(!cache.has_direct_hit((0, 0)));
    // The promoted slot's anonymous pages are discarded, not left behind as dead RSS.
    assert_eq!(cache.slab.slice(hot, 4096), [0; 4096]);
    // Both promoted and demoted experts preserve exact bytes.
    assert!(cache.copy_hit((0, 0), &mut out));
    assert_eq!(out, [10; 4096]);
    assert!(cache.copy_hit((0, 2), &mut out));
    assert_eq!(out, [12; 4096]);
}
pub(crate) struct Lease {
    resident: Arc<Resident>,
    epoch: u64,
    done: CudaEvent,
}
#[derive(Debug)]
pub(crate) struct Transfer {
    resident: Option<Arc<Resident>>,
    done: Option<CudaEvent>,
}
impl Lease {
    #[expect(clippy::panic_in_result_fn, reason = "the destination must fit the resident allocation before raw DMA")]
    pub(crate) fn enqueue(self, dst: &DeviceSlice, stream: &CudaStream) -> Result<Transfer> {
        debug_assert_eq!(self.epoch, self.resident.epoch);
        assert!(dst.len() <= self.resident.bytes.len());
        let result = sys::memcpy_async(dst.as_ptr().cast(), self.resident.bytes.ptr().cast(),
            dst.len(), sys::MEMCPY_H2D, stream.raw()).and_then(|()| self.done.record(stream));
        if let Err(error) = result {
            if stream.synchronize().is_err() {
                std::mem::forget(self.resident);
            }
            return Err(error);
        }
        Ok(Transfer { resident: Some(self.resident), done: Some(self.done) })
    }
    /// Queue a partial H2D DMA copy from `off..off+len` of the pinned resident
    /// without consuming the lease. Caller must finish with [`Self::enqueue_finish_raw`].
    ///
    /// # Safety
    /// `dst` must be a valid device allocation covering at least `len` bytes.
    pub(crate) unsafe fn enqueue_part_raw(
        &self,
        dst: *mut u8,
        off: usize,
        len: usize,
        stream: sys::cudaStream_t,
    ) -> Result<()> {
        debug_assert_eq!(self.epoch, self.resident.epoch);
        let end = off.checked_add(len).ok_or_else(|| inkwell_core::Error::Invalid("direct DMA range overflow".into()))?;
        if end > self.resident.bytes.len() {
            return Err(inkwell_core::Error::Invalid(format!(
                "direct DMA range {off}..{end} exceeds resident len {}",
                self.resident.bytes.len()
            )));
        }
        // SAFETY: bounds checked above; `self.resident` remains alive while `&self` is held.
        let src = unsafe { self.resident.bytes.ptr().add(off) };
        sys::memcpy_async(dst.cast(), src.cast(), len, sys::MEMCPY_H2D, stream)
    }
    /// Queue the final H2D DMA copy from `off..off+len`, record the completion
    /// event on `stream`, and return the retained [`Transfer`].
    ///
    /// # Safety
    /// `dst` must be a valid device allocation covering at least `len` bytes.
    pub(crate) unsafe fn enqueue_finish_raw(
        self,
        dst: *mut u8,
        off: usize,
        len: usize,
        stream: sys::cudaStream_t,
    ) -> Result<Transfer> {
        debug_assert_eq!(self.epoch, self.resident.epoch);
        let end = off.checked_add(len).ok_or_else(|| inkwell_core::Error::Invalid("direct DMA range overflow".into()))?;
        if end > self.resident.bytes.len() {
            return Err(inkwell_core::Error::Invalid(format!(
                "direct DMA range {off}..{end} exceeds resident len {}",
                self.resident.bytes.len()
            )));
        }
        // SAFETY: bounds checked above; `self.resident` stays pinned inside `Transfer`.
        let src = unsafe { self.resident.bytes.ptr().add(off) };
        let result = sys::memcpy_async(dst.cast(), src.cast(), len, sys::MEMCPY_H2D, stream)
            .and_then(|()| sys::event_record(self.done.raw(), stream));
        if let Err(error) = result {
            if sys::stream_sync(stream).is_err() {
                std::mem::forget(self.resident);
            }
            return Err(error);
        }
        Ok(Transfer { resident: Some(self.resident), done: Some(self.done) })
    }
}
impl Drop for Transfer {
    fn drop(&mut self) {
        if self.done.as_ref().is_some_and(|done| done.synchronize().is_err()) {
            // CUDA could not prove completion; keep the source allocation alive.
            std::mem::forget(self.resident.take());
        }
    }
}
