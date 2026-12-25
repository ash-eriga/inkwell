use super::chunk::{ChunkDevice, ChunkScratch, MOE_STAGE_SLOTS};
use super::chunk_pool::PoolCache;
use super::staging::{ST_MIX, ST_MIX_SLICE, ST_VSCALAR, ST_VSLICE, ST_TOTSIZE};
use super::helpers::shared_swa_input;
use super::scratch::OwnedAllocs;
use inkwell_core::{Error, Result};
use inkwell_cuda::DeviceSlice;
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn shared_swa_requires_unmodified_inputs_with_equal_weights() {
    assert!(shared_swa_input(Some([1; 3])));
    assert!(!shared_swa_input(None));
    assert!(!shared_swa_input(None));
    assert!(!shared_swa_input(Some([1, 2, 1])));
    assert!(!shared_swa_input(Some([1, 1, 2])));
}

#[test]
fn token_staging_covers_each_visit_without_overlap() {
    let arena = std::hint::black_box(ST_TOTSIZE);
    let mix = ST_MIX..ST_MIX + 48 * ST_MIX_SLICE;
    let scalars = ST_VSCALAR..ST_VSCALAR + 48 * ST_VSLICE;
    assert_eq!(mix.end, scalars.start);
    assert_eq!(scalars.end, arena);
    for v in 0..48 {
        assert!(mix.contains(&(mix.start + v * ST_MIX_SLICE)));
        assert!(scalars.contains(&(scalars.start + v * ST_VSLICE)));
    }
}

struct BudgetDevice {
    budget: usize,
    used: usize,
    live: Vec<(usize, usize)>,
    next: usize,
}

impl BudgetDevice {
    fn new(budget: usize) -> Self {
        Self { budget, used: 0, live: Vec::new(), next: 0 }
    }

    fn bump(&mut self, bytes: usize) -> Result<DeviceSlice> {
        if self.used + bytes > self.budget {
            return Err(Error::Cuda {
                code: 2,
                context: "cudaMalloc",
                message: "out of memory".to_owned(),
            });
        }
        self.used += bytes;
        let ptr = std::ptr::without_provenance_mut::<u8>(0x1000 + self.next * 0x1000);
        self.next += 1;
        self.live.push((ptr as usize, bytes));
        // SAFETY: the synthetic pointer is only an allocation id for this
        // device; no kernel dereferences it.
        Ok(unsafe { DeviceSlice::from_raw(ptr, bytes) })
    }
}

impl ChunkDevice for BudgetDevice {
    fn alloc_f32(&mut self, n: usize) -> Result<DeviceSlice> {
        self.bump(n.max(1) * 4)
    }

    fn alloc_bytes(&mut self, n: usize) -> Result<DeviceSlice> {
        self.bump(n.max(256))
    }

    fn free(&mut self, slice: DeviceSlice) {
        let key = slice.as_ptr() as usize;
        let pos = self.live.iter().position(|&(p, _)| p == key).expect("foreign slice");
        let (_, bytes) = self.live.remove(pos);
        assert_eq!(bytes, slice.len());
        self.used -= bytes;
    }
}

static DEVICE_FREES: AtomicUsize = AtomicUsize::new(0);
static PINNED_FREES: AtomicUsize = AtomicUsize::new(0);

unsafe fn count_device_free(ptr: *mut u8) {
    if !ptr.is_null() {
        DEVICE_FREES.fetch_add(1, Ordering::SeqCst);
    }
}

unsafe fn count_pinned_free(ptr: *mut u8) {
    if !ptr.is_null() {
        PINNED_FREES.fetch_add(1, Ordering::SeqCst);
    }
}

fn fake_slice(addr: usize) -> DeviceSlice {
    // SAFETY: synthetic allocation id only; no kernel dereferences it.
    unsafe { DeviceSlice::from_raw(std::ptr::without_provenance_mut::<u8>(addr), 256) }
}

fn failing_load(mut allocs: OwnedAllocs) -> Result<()> {
    allocs.adopt_device(fake_slice(0x4000));
    allocs.adopt_pinned(fake_slice(0x5000));
    Err(Error::Invalid("load failed".into()))?;
    Ok(())
}

#[test]
fn owned_allocs_frees_registered_buffers_on_drop_and_error_unwind() {
    DEVICE_FREES.store(0, Ordering::SeqCst);
    PINNED_FREES.store(0, Ordering::SeqCst);
    {
        let mut allocs = OwnedAllocs::with_frees(count_device_free, count_pinned_free);
        allocs.adopt_device(fake_slice(0x1000));
        allocs.adopt_device(fake_slice(0x2000));
        allocs.adopt_pinned(fake_slice(0x3000));
    }
    assert_eq!(DEVICE_FREES.load(Ordering::SeqCst), 2);
    assert_eq!(PINNED_FREES.load(Ordering::SeqCst), 1);

    DEVICE_FREES.store(0, Ordering::SeqCst);
    PINNED_FREES.store(0, Ordering::SeqCst);
    let allocs = OwnedAllocs::with_frees(count_device_free, count_pinned_free);
    assert!(failing_load(allocs).is_err());
    assert_eq!(DEVICE_FREES.load(Ordering::SeqCst), 1);
    assert_eq!(PINNED_FREES.load(Ordering::SeqCst), 1);
}

#[test]
fn pool_cache_decay_clears_lfu_counters_but_keeps_residency() {
    let mut cnt = vec![0i32; 128];
    cnt[0] = 11;
    cnt[1] = 7;
    let mut cache = PoolCache {
        nsl: vec![2],
        nsl_s: vec![1],
        base: vec![0],
        strides: vec![512],
        small_strides: vec![256],
        reg_off: vec![1024],
        tags: vec![0, 1],
        cnt,
        map: vec![vec![None; 128]],
        slot_expert: vec![vec![Some(0), Some(1)]],
        hits: 5,
        misses: 2,
        fill_bytes: 1024,
    };
    assert_eq!(cache.slot_off(0, 0), 1024);
    assert_eq!(cache.slot_off(0, 1), 1024 + 256);
    cache.map[0][0] = Some(0);
    cache.decay();
    assert!(cache.cnt.iter().all(|&c| c == 0));
    assert_eq!(cache.tags, vec![0, 1]);
    assert_eq!(cache.map[0][0], Some(0));
    assert_eq!(cache.slot_expert[0], vec![Some(0), Some(1)]);
    assert_eq!(cache.hits, 5);
    assert_eq!(cache.misses, 2);
    assert_eq!(cache.fill_bytes, 1024);
}

#[test]
fn chunk_reservation_retries_smaller_chunks_without_leaking() {
    const STRIDE: usize = 4096;
    let need = |c| ChunkScratch::required_bytes(c, true, STRIDE);
    assert!(need(32) < need(64) && need(64) < need(128));
    let stage = MOE_STAGE_SLOTS * STRIDE;

    // (configured size, VRAM budget, size that ends up reserved)
    for (first, budget, expected) in [
        (128, need(128), Some(128)),
        (128, need(128) - 1, Some(64)),
        (128, need(64) - 1, Some(32)),
        (128, need(32) - 1, None),
        (128, stage, None),
        (128, stage - 1, None),
        (48, need(48) - 1, Some(32)),
        (16, need(16), Some(16)),
        (16, need(16) - 1, None),
    ] {
        let mut dev = BudgetDevice::new(budget);
        let chunk = ChunkScratch::reserve_with(first, true, STRIDE, &mut dev);
        assert_eq!(chunk.as_ref().map(|ch| ch.c), expected, "first {first} budget {budget}");
        if let Some(ch) = chunk {
            // Only the returned scratch and its stage are live: failed
            // attempts gave everything back.
            assert_eq!(dev.used, ch.bytes());
            assert_eq!(dev.used, need(ch.c));
            assert_eq!((ch.stage_slots, ch.stage_buf_bytes), (MOE_STAGE_SLOTS, stage / 2));
            // Synthetic pointers are not CUDA allocations; skip Drop.
            std::mem::forget(ch);
        } else {
            assert_eq!(dev.used, 0, "first {first} budget {budget}");
            assert!(dev.live.is_empty(), "first {first} budget {budget}");
        }
    }

    // A direct attempt that fails leaves the budget to the next size.
    let mut dev = BudgetDevice::new(need(32));
    assert!(ChunkScratch::try_alloc_with(128, true, &mut dev).is_none());
    assert_eq!((dev.used, dev.live.len()), (0, 0));
}

#[test]
fn chunk_scratch_oom_releases_partials_and_falls_back_to_serial() {
    let mut full = BudgetDevice::new(usize::MAX / 2);
    let chunk = ChunkScratch::try_alloc_with(8, true, &mut full).expect("generous budget fits");
    let chunk_bytes = chunk.bytes();
    assert_eq!(chunk_bytes, full.used);
    // Synthetic pointers are not CUDA allocations; skip ChunkScratch::drop.
    std::mem::forget(chunk);

    for budget in [0, chunk_bytes / 2, chunk_bytes - 1] {
        let mut constrained = BudgetDevice::new(budget);
        let chunk: Option<ChunkScratch> = ChunkScratch::try_alloc_with(8, true, &mut constrained);
        assert!(chunk.is_none(), "budget {budget}");
        assert_eq!(constrained.used, 0, "budget {budget}");
        assert!(constrained.live.is_empty(), "budget {budget}");
        if budget >= 4096 {
            // The rolled-back budget stays available to the serial fallback.
            let serial = constrained.alloc_f32(1024).expect("serial path fits");
            assert_eq!(serial.len(), 4096);
            constrained.free(serial);
            assert_eq!(constrained.used, 0);
        }
    }
}
