use super::chunk::{dp4a_xh_elems, ChunkDevice, ChunkScratch, MOE_STAGE_SLOTS};
use super::chunk_macro_dp4a::{
    moe_vram_slabs, next_dp4a_slice, partition_wave_dp4a, MAX_VRAM_MOE_SLABS,
};
use super::chunk_macro_io::{
    choose_macro_chunks, macro_chunk_host_bytes, MACRO_RESERVE_MARGIN_BYTES,
};
use super::chunk_moe::group_router_ids;
use super::chunk_pool::PoolCache;
use super::paged_wave::{
    allow_lookahead_prefetch, cold_sort_key, should_drop_cold_pages_with_avail,
    COLD_CACHE_SLACK_BYTES, LOOKAHEAD_CACHE_SLACK_BYTES,
};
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
        arena: None,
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

#[test]
fn xh_dense_covers_dp4a_for_all_dense_projections() {
    assert_eq!(dp4a_xh_elems(1, 2304), 3024);
    assert_eq!(dp4a_xh_elems(1, 3072), 4032);
    for c in [1usize, 16, 32, 64, 128, 256] {
        let mut dev = BudgetDevice::new(usize::MAX / 2);
        let ch = ChunkScratch::try_alloc_with(c, true, &mut dev).expect("chunk scratch fits");
        assert!(ch.xh_dense.len() >= dp4a_xh_elems(c, 2304) * 4, "k=2304 c={c}");
        assert!(ch.xh_dense.len() >= dp4a_xh_elems(c, 3072) * 4, "k=3072 c={c}");
        let xh_end = ch.xh_rows.as_ptr() as usize + ch.xh_rows.len();
        let dense_end = ch.xh_dense.as_ptr() as usize + ch.xh_dense.len();
        let t_end = ch.t_dense.as_ptr() as usize + ch.t_dense.len();
        assert!(dense_end <= xh_end && t_end <= xh_end, "c={c}");
        std::mem::forget(ch);
    }
}

#[test]
fn macro_block_sizing_respects_cap_and_host_ram_headroom() {
    const MIB: usize = 1 << 20;
    let reserve = 3072 * MIB;
    let per = macro_chunk_host_bytes(256, false, false);
    // moe_out (2.25 MiB) replaces dn_all (18 MiB), so worst case is ~31.5 MiB/chunk.
    assert!(per > 30 * MIB && per < 34 * MIB);
    assert!(macro_chunk_host_bytes(256, true, false) > per);
    assert!(macro_chunk_host_bytes(256, false, true) > per);

    // Single chunk or disabled macro-blocking stays at M = 1.
    assert_eq!(choose_macro_chunks(256, 256, 16, 12 * 1024 * MIB, 0, reserve, false, false), 1);
    assert_eq!(choose_macro_chunks(3584, 256, 1, 12 * 1024 * MIB, 0, reserve, false, false), 1);
    // Tight RAM with no reclaimable SmartMemory falls back cleanly to M = 1.
    assert_eq!(choose_macro_chunks(3584, 256, 16, reserve, 0, reserve, false, false), 1);
    assert_eq!(choose_macro_chunks(3584, 256, 16, reserve + MACRO_RESERVE_MARGIN_BYTES, 0, reserve, false, false), 1);
    assert_eq!(choose_macro_chunks(3584, 256, 16, 0, 0, reserve, false, false), 1);
    // When SmartMemory fills RAM down to ~3.8 GiB available, reclaimable slab bytes keep M = 14..16.
    assert_eq!(choose_macro_chunks(3584, 256, 16, 3900 * MIB, 2048 * MIB, reserve, false, false), 14);
    assert_eq!(choose_macro_chunks(5120, 256, 16, 3900 * MIB, 2048 * MIB, reserve, false, false), 16);
    // Partial headroom picks the largest M that fits within effective spare headroom.
    let avail_for_3 = reserve + MACRO_RESERVE_MARGIN_BYTES + 3 * per;
    assert_eq!(choose_macro_chunks(3584, 256, 16, avail_for_3, 0, reserve, false, false), 3);
}

#[test]
fn cold_page_drop_and_sort_key_policies() {
    const MIB: usize = 1 << 20;
    let reserve = 3072 * MIB;
    assert!(should_drop_cold_pages_with_avail(true, true, 12 * 1024 * MIB, reserve));
    assert!(should_drop_cold_pages_with_avail(false, false, 12 * 1024 * MIB, reserve));
    assert!(should_drop_cold_pages_with_avail(false, true, reserve + COLD_CACHE_SLACK_BYTES - 1, reserve));
    assert!(should_drop_cold_pages_with_avail(false, true, 0, reserve));
    assert!(!should_drop_cold_pages_with_avail(false, true, reserve + COLD_CACHE_SLACK_BYTES, reserve));
    assert!(!allow_lookahead_prefetch(reserve + LOOKAHEAD_CACHE_SLACK_BYTES - 1, reserve));
    assert!(allow_lookahead_prefetch(reserve + LOOKAHEAD_CACHE_SLACK_BYTES, reserve));

    let entry = |shard: u32, offset: u64| -> [inkwell_st::TensorEntry; 9] {
        std::array::from_fn(|_| inkwell_st::TensorEntry {
            name: "t".into(),
            dtype: inkwell_st::StDType::I16,
            shape: vec![16],
            offset,
            len: 32,
            shard,
        })
    };
    let a = entry(0, 100);
    let b = entry(0, 200);
    let c = entry(1, 50);
    assert!(cold_sort_key(Some(&a)) < cold_sort_key(Some(&b)));
    assert!(cold_sort_key(Some(&b)) < cold_sort_key(Some(&c)));
    assert!(cold_sort_key(Some(&c)) < cold_sort_key(None));
}

#[test]
fn group_router_ids_groups_pairs_and_validates_range() {
    let mut rb = vec![0.0f32; 32];
    for s in 0..8usize {
        rb[8 + s] = f32::from_bits(u32::try_from(s).unwrap());
        rb[16 + 8 + s] = f32::from_bits(u32::try_from(s % 2).unwrap());
    }
    let (groups, counts) = group_router_ids(&rb, 2).expect("valid ids");
    assert_eq!(counts[0], 5);
    assert_eq!(counts[1], 5);
    assert_eq!(groups[0], vec![0, 8, 10, 12, 14]);
    assert_eq!(groups[1], vec![1, 9, 11, 13, 15]);
    rb[8] = f32::from_bits(128);
    assert!(group_router_ids(&rb, 2).is_err());
}

#[test]
fn pool_cache_account_layer_tracks_lfu_and_hit_miss_without_promoting() {
    let mut cache = PoolCache {
        nsl: vec![2],
        nsl_s: vec![1],
        base: vec![0],
        strides: vec![512],
        small_strides: vec![256],
        reg_off: vec![0],
        tags: vec![0, -1],
        cnt: vec![0i32; 128],
        map: vec![vec![None; 128]],
        slot_expert: vec![vec![Some(0), None]],
        hits: 0,
        misses: 0,
        fill_bytes: 0,
        arena: None,
    };
    cache.map[0][0] = Some(0);
    let mut counts = [0usize; 128];
    counts[0] = 7;
    counts[3] = 4;
    cache.account_layer(0, &counts);
    assert_eq!(cache.cnt[0], 7);
    assert_eq!(cache.cnt[3], 4);
    assert_eq!(cache.hits, 7);
    assert_eq!(cache.misses, 4);
    assert_eq!(cache.fill_bytes, 0);
    assert_eq!(cache.map[0][3], None);
}

#[test]
fn moe_vram_slabs_are_disjoint_from_phase_b_and_c_buffers() {
    struct DisjointDevice(usize);
    impl ChunkDevice for DisjointDevice {
        fn alloc_f32(&mut self, n: usize) -> Result<DeviceSlice> {
            self.alloc_bytes(n.max(1) * 4)
        }
        fn alloc_bytes(&mut self, n: usize) -> Result<DeviceSlice> {
            let len = n.max(256).next_multiple_of(256);
            let ptr = std::ptr::without_provenance_mut::<u8>(self.0);
            self.0 += len;
            // SAFETY: synthetic disjoint address ranges only; never dereferenced.
            Ok(unsafe { DeviceSlice::from_raw(ptr, len) })
        }
        fn free(&mut self, _slice: DeviceSlice) {}
    }
    let mut dev = DisjointDevice(0x1_0000);
    let ch = ChunkScratch::try_alloc_with(256, true, &mut dev).expect("chunk scratch fits");
    let slabs = moe_vram_slabs(&ch, MAX_VRAM_MOE_SLABS);
    assert_eq!(slabs.len(), 16);
    let range = |s: &DeviceSlice| (s.as_ptr() as usize, s.as_ptr() as usize + s.len());
    let overlaps = |a: (usize, usize), b: (usize, usize)| a.0 < b.1 && b.0 < a.1;
    let protected = [
        range(&ch.cur), range(&ch.moe_out), range(&ch.fcur_n), range(&ch.x_batch),
        range(&ch.xh_rows), range(&ch.t_rows), range(&ch.dn_all), range(&ch.meta),
        range(&ch.logits), range(&ch.route_out), range(&ch.loopcd_snap.expect("snap")),
    ];
    for (i, a) in slabs.iter().enumerate() {
        let ra = range(a);
        assert_eq!(a.len(), 256 * 2304 * 4);
        for b in &slabs[i + 1..] {
            assert!(!overlaps(ra, range(b)), "slab overlap");
        }
        for &p in &protected {
            assert!(!overlaps(ra, p), "slab overlaps protected buffer");
        }
    }
    std::mem::forget(ch);
}

#[test]
fn dp4a_wave_partition_and_tail_slicing() {
    let mut counts = [0usize; 128];
    counts[2] = 15;
    counts[5] = 16;
    counts[9] = 265;
    let (dp4a, fp32) = partition_wave_dp4a(&[2, 5, 9], &counts, true);
    assert_eq!(dp4a, vec![5, 9]);
    assert_eq!(fp32, vec![2]);
    let (dp4a_off, fp32_off) = partition_wave_dp4a(&[2, 5, 9], &counts, false);
    assert!(dp4a_off.is_empty());
    assert_eq!(fp32_off, vec![2, 5, 9]);
    assert_eq!(next_dp4a_slice(265, 256), 249);
    assert_eq!(next_dp4a_slice(256, 256), 256);
    assert_eq!(next_dp4a_slice(280, 256), 256);
    assert_eq!(next_dp4a_slice(16, 256), 16);
}

#[test]
fn macro_vram_alt_borrow_slices_are_disjoint_from_all_live_and_moe_slab_buffers() {
    use super::chunk_macro_vram::alt_borrow_slices;
    use super::chunk_macro_vram_plan::{verify_non_overlapping, ALT_BORROW_SLOTS};
    struct DisjointDevice(usize);
    impl ChunkDevice for DisjointDevice {
        fn alloc_f32(&mut self, n: usize) -> Result<DeviceSlice> {
            self.alloc_bytes(n.max(1) * 4)
        }
        fn alloc_bytes(&mut self, n: usize) -> Result<DeviceSlice> {
            let len = n.max(256).next_multiple_of(256);
            let ptr = std::ptr::without_provenance_mut::<u8>(self.0);
            self.0 += len;
            // SAFETY: synthetic disjoint address ranges only; never dereferenced.
            Ok(unsafe { DeviceSlice::from_raw(ptr, len) })
        }
        fn free(&mut self, _slice: DeviceSlice) {}
    }
    let mut dev = DisjointDevice(0x1_0000);
    let ch = ChunkScratch::try_alloc_with(256, true, &mut dev).expect("chunk scratch fits");
    let alt = alt_borrow_slices(&ch);
    assert_eq!(alt.len(), ALT_BORROW_SLOTS);
    let slabs = moe_vram_slabs(&ch, MAX_VRAM_MOE_SLABS);
    let range = |s: &DeviceSlice| (s.as_ptr() as usize, s.len());
    let borrowed: Vec<(usize, usize)> = alt.iter().map(range).collect();
    let mut protected = vec![
        range(&ch.cur), range(&ch.prelude), range(&ch.fcur), range(&ch.fcur_n),
        range(&ch.msgs), range(&ch.bank), range(&ch.bank_outs), range(&ch.tau),
        range(&ch.logits), range(&ch.route_out), range(&ch.x_batch), range(&ch.meta),
        range(&ch.dn_all), range(&ch.xh_rows), range(&ch.t_rows), range(&ch.gate_all),
        range(&ch.moe_out), range(&ch.loopcd_snap.expect("snap")),
    ];
    protected.extend(slabs.iter().map(range));
    assert!(verify_non_overlapping(&borrowed, &protected));
    for a in &alt {
        assert_eq!(a.len(), 256 * 2304 * 4);
    }
    std::mem::forget(ch);
}
