use std::{collections::HashMap, sync::Arc};

use inkwell_core::Result;
use inkwell_cuda::{CudaEvent, CudaStream, DeviceSlice, PinnedBlock, sys};

use crate::smart_mem::{Key, MIB, SmartMemory};

#[derive(Debug)]
pub(super) struct Resident {
    epoch: u64,
    bytes: PinnedBlock,
}

#[derive(Debug, Default)]
pub(in crate::smart_mem) struct Direct {
    slots: HashMap<usize, Arc<Resident>>,
    pending: Vec<Transfer>,
    free: Vec<PinnedBlock>,
    events: Vec<CudaEvent>,
    epoch: u64,
}

impl Direct {
    pub(in crate::smart_mem) fn free_slots(&self) -> usize { self.free.len() }
    pub(in crate::smart_mem) fn resident_slots(&self) -> usize { self.slots.len() }
    pub(in crate::smart_mem) fn cap(&self) -> usize { self.slots.len() + self.free.len() }
    pub(in crate::smart_mem) fn has_free(&self) -> bool { !self.free.is_empty() }
    pub(in crate::smart_mem) fn is_pinned(&self, slot: usize) -> bool { self.slots.contains_key(&slot) }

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
    }

    pub(in crate::smart_mem) fn bytes(&self, slot: usize, len: usize) -> Option<&[u8]> {
        self.slots.get(&slot).map(|r| &r.bytes.as_slice()[..len])
    }

    pub(in crate::smart_mem) fn leased(&self, slot: usize) -> bool {
        self.slots.get(&slot).is_some_and(|r| Arc::strong_count(r) > 1)
    }

    pub(in crate::smart_mem) fn release(&mut self, slot: usize) {
        if let Some(r) = self.slots.remove(&slot) {
            self.free.push(Arc::try_unwrap(r).expect("leased slots cannot be evicted").bytes);
        }
    }

    pub(in crate::smart_mem) fn admit(&mut self, slot: usize, src: &[u8], _reserve: usize) -> bool {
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
        mut write_victim: impl FnMut(&[u8]),
    ) -> bool {
        if self.leased(victim_slot) {
            return false;
        }
        let Some(victim) = self.slots.remove(&victim_slot) else {
            return false;
        };
        let mut bytes = Arc::try_unwrap(victim).expect("leased slots cannot be evicted").bytes;
        let len = hot_src.len();
        write_victim(&bytes.as_slice()[..len]);
        bytes.as_mut_slice()[..len].copy_from_slice(hot_src);
        self.epoch = self.epoch.wrapping_add(1);
        self.slots.insert(hot_slot, Arc::new(Resident { bytes, epoch: self.epoch }));
        true
    }
}

impl SmartMemory {

    pub(crate) fn configure_direct(&mut self, cap_mib: Option<usize>) {
        let stride = self.slab.stride;
        let slots = pinned_slots(cap_mib, self.slots.len(), stride, crate::smart_mem::available_bytes(), self.reserve);
        self.direct.configure(slots, stride);
        self.sample(crate::smart_mem::Sample::Immediate);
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
        self.keys.get(&key).is_some_and(|&slot| self.direct.is_pinned(slot))
    }

    pub(crate) fn lease_direct(&mut self, key: Key) -> Option<Lease> {
        let slot = *self.keys.get(&key)?;
        let resident = Arc::clone(self.direct.slots.get(&slot)?);
        let done = self.direct.events.pop()?;
        self.touch_hit(key);
        Some(Lease { epoch: resident.epoch, resident, done })
    }

    pub(crate) fn retain_direct(&mut self, transfer: Transfer) {
        self.direct.pending.push(transfer);
    }
}

fn pinned_slots(cap_mib: Option<usize>, total: usize, stride: usize, available: usize, reserve: usize) -> usize {
    let cap = cap_mib.unwrap_or(5120).saturating_mul(MIB);
    let headroom = if cap_mib.is_some() { 512 * MIB } else { 1024 * MIB };
    let spare = available.saturating_sub(reserve).saturating_sub(headroom);
    total.min(cap.min(spare) / stride)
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
    assert_eq!(cache.direct.free_slots(), 2);
    assert!(!cache.direct.events.is_empty());
    cache.direct.configure(0, cache.slab.stride);
    assert_eq!(cache.direct.free_slots(), 0);
    assert_eq!(cache.direct.cap(), 0);
    assert!(cache.direct.events.is_empty());
}

#[test]
fn paid_pinned_slots_stay_usable_under_pressure_and_hot_slab_promotes() {
    let _gpu = inkwell_cuda::GpuContext::open(0).expect("native CUDA test");
    let mut cache = SmartMemory::new("auto", 4, 4096).expect("cache");
    cache.direct.configure(2, cache.slab.stride);
    cache.reserve = 3072 * MIB;
    // Severe pressure before any admission must still allow filling the 2 paid-for pinned slots.
    cache.update(&crate::smart_mem::PressureSample { available: 2048 * MIB, ..Default::default() });
    assert_eq!(cache.target, 2);
    assert!(cache.admit((0, 0), &[10; 4096]));
    assert!(cache.admit((0, 1), &[11; 4096]));
    assert_eq!(cache.direct.resident_slots(), 2);
    // Admit two more into the slab while Active, then hit (0, 2) twice to promote it.
    cache.tier = Some(crate::smart_mem::MemoryTier::RamActive);
    cache.target = 4;
    assert!(cache.admit((0, 2), &[12; 4096]));
    assert!(cache.admit((0, 3), &[13; 4096]));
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
}

impl Drop for Transfer {
    fn drop(&mut self) {
        if self.done.as_ref().is_some_and(|done| done.synchronize().is_err()) {
            // CUDA could not prove completion; keep the source allocation alive.
            std::mem::forget(self.resident.take());
        }
    }
}
