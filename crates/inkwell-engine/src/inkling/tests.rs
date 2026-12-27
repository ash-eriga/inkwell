use super::chunk::{ChunkDevice, ChunkScratch};
use super::chunk_pool::PoolCache;
use super::staging::{ST_MIX, ST_MIX_SLICE, ST_VSCALAR, ST_VSLICE, ST_TOTSIZE};
use super::helpers::shared_swa_input;
use super::residency::{decay_lfu_in, lfu_counter_range};
use super::owned::OwnedAllocs;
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
        base: vec![0],
        strides: vec![256],
        reg_off: vec![0],
        tags: vec![0, 1],
        cnt,
        map: vec![vec![None; 128]],
        slot_expert: vec![vec![Some(0), Some(1)]],
        hits: 5,
        misses: 2,
        fill_bytes: 1024,
    };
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
fn lfu_counter_range_checks_layout_and_bounds() {
    let (n_slots, n_layers) = (3usize, 2usize);
    let tail = 16usize;
    let dp_len = n_slots * 4 + n_layers * 128 * 4 + tail * 4;
    assert_eq!(
        lfu_counter_range(dp_len, n_slots, n_layers).expect("in bounds"),
        (n_slots * 4, n_layers * 128 * 4),
    );
    let cnt_end = n_slots * 4 + n_layers * 128 * 4;
    assert_eq!(
        lfu_counter_range(cnt_end, n_slots, n_layers).expect("exact fit"),
        (n_slots * 4, n_layers * 128 * 4),
    );
    assert!(lfu_counter_range(cnt_end - 1, n_slots, n_layers).is_err());
    assert!(lfu_counter_range(0, 1, 1).is_err());
    assert!(lfu_counter_range(usize::MAX, usize::MAX, 1).is_err());
    assert!(lfu_counter_range(usize::MAX, 0, usize::MAX).is_err());
}

#[test]
#[ignore = "native CUDA parity; run on the GPU validation queue"]
fn decay_lfu_in_zeroes_only_counters_and_leaves_tags_and_rings() {
    let (n_slots, n_layers, tail) = (3usize, 2usize, 16usize);
    let n_keys = n_layers * 128;
    let mut host = Vec::with_capacity(n_slots + n_keys + tail);
    host.extend_from_slice(&[0x1234, -2, 77]);
    host.extend((0..n_keys).map(|i| 1 + i32::try_from(i).expect("test index fits i32")));
    host.extend((0..tail).map(|i| -100 - i32::try_from(i).expect("test index fits i32")));
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut c = crate::test_device::TestDevice::open();
    let dp = c.upload(&bytes);
    decay_lfu_in(&dp, n_slots, n_layers, &c.gpu.streams.compute).expect("decay in bounds");
    c.gpu.streams.compute.synchronize().expect("decay sync");
    let got: Vec<i32> = c.read_f32(dp).into_iter().map(|v| v.to_bits().cast_signed()).collect();
    let cnt_start = n_slots;
    let cnt_end = n_slots + n_keys;
    assert_eq!(&got[..cnt_start], &host[..cnt_start], "tags must stay untouched");
    assert!(got[cnt_start..cnt_end].iter().all(|&v| v == 0), "LFU counters must be zeroed");
    assert_eq!(&got[cnt_end..], &host[cnt_end..], "rings must stay untouched");

    // One i32 short of the counter table must fail before touching memory.
    let short_len = (n_slots + n_keys - 1) * 4;
    let short = c.upload(&bytes[..short_len]);
    assert!(decay_lfu_in(&short, n_slots, n_layers, &c.gpu.streams.compute).is_err());
    let untouched: Vec<i32> = c.read_f32(short).into_iter().map(|v| v.to_bits().cast_signed()).collect();
    assert_eq!(untouched, host[..short_len / 4], "rejected decay must not write");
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
