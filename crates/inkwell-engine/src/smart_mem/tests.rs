use super::*;

#[test]
fn admission_keeps_cushion_before_using_three_quarters_of_spare_ram() {
    let mut cache = SmartMemory::new("all", 512, 2 * MIB).expect("cache");
    cache.reserve = 3072 * MIB;
    cache.tier = Some(MemoryTier::RamActive);
    cache.update(&PressureSample { available: 4100 * MIB, ..PressureSample::default() });
    assert_eq!(cache.target, 193);
    assert!(cache.admit((0, 0), &[1]));
    cache.update(&PressureSample { available: 4000 * MIB, ..PressureSample::default() });
    assert_eq!(cache.target, 157);
    cache.update(&PressureSample { available: 3572 * MIB, ..PressureSample::default() });
    assert_eq!(cache.target, 1);
    assert_eq!(cache.resident(), 1);
}

#[test]
fn high_headroom_ignores_partial_stalls_but_not_full_stalls() {
    for (spare, some, full, expected) in [
        (1024, Some(25.0), None, 192),
        (1024, None, Some(25.0), 64),
        (1023, Some(20.0), None, 64),
    ] {
        let mut cache = SmartMemory::new("all", 192, 2 * MIB).unwrap();
        cache.reserve = 1024 * MIB;
        cache.update(&PressureSample { available: 2560 * MIB, ..PressureSample::default() });
        for id in 0..192 {
            cache.admit((0, id), &[1]);
        }
        assert_eq!(cache.resident(), 192);
        cache.update(&PressureSample {
            available: (1024 + spare) * MIB, some, full, ..PressureSample::default()
        });
        assert_eq!(cache.resident(), expected);
        assert_eq!(cache.tier, Some(if expected == 192 {
            MemoryTier::RamActive
        } else {
            MemoryTier::RamConstrained
        }));
    }
}

#[test]
fn some_threshold_stays_one_gib_independent_of_reserve() {
    for (spare, some, full, expected) in [
        (1536, Some(25.0), None, 192),
        (512, Some(25.0), None, 64),
        (1536, None, Some(25.0), 64),
    ] {
        let mut cache = SmartMemory::new("all", 192, 2 * MIB).unwrap();
        cache.reserve = 2048 * MIB;
        cache.update(&PressureSample { available: 4096 * MIB, ..PressureSample::default() });
        for id in 0..192 {
            cache.admit((0, id), &[1]);
        }
        assert_eq!(cache.resident(), 192);
        cache.update(&PressureSample {
            available: (2048 + spare) * MIB, some, full, ..PressureSample::default()
        });
        assert_eq!(cache.resident(), expected);
        assert_eq!(cache.tier, Some(if expected == 192 {
            MemoryTier::RamActive
        } else {
            MemoryTier::RamConstrained
        }));
    }
}

#[test]
fn replacement_reuses_the_cold_slot_in_both_ram_tiers() {
    for tier in [MemoryTier::RamActive, MemoryTier::RamConstrained] {
        let mut cache = SmartMemory::new("all", 3, 4096).unwrap();
        cache.tier = Some(MemoryTier::RamActive);
        cache.target = 2;
        assert!(cache.can_preload());
        cache.admit((0, 0), &[1; 4096]);
        cache.admit((0, 1), &[2; 4096]);
        let cold = cache.keys[&(0, 1)];
        let mut out = [0; 4096];
        assert!(cache.copy_hit((0, 0), &mut out));
        cache.tier = Some(tier);
        assert!(!cache.can_preload());
        let free = cache.free.clone();
        cache.admit((0, 2), &[3; 4096]);
        assert_eq!(cache.keys.len(), 2);
        assert_eq!(cache.free, free);
        assert_eq!(cache.keys[&(0, 2)], cold);
        assert!(!cache.copy_hit((0, 1), &mut out));
        assert!(cache.copy_hit((0, 2), &mut out));
        assert_eq!(out, [3; 4096]);
    }
}

#[test]
fn scan_admits_only_into_active_headroom() {
    let mut cache = SmartMemory::new("all", 3, 4096).unwrap();
    cache.tier = Some(MemoryTier::RamActive);
    cache.target = 2;
    cache.admit((0, 0), &[1; 4096]);
    cache.admit_scan((1, 0), &[2; 4096]);
    let original = cache.keys.clone();
    for tier in [MemoryTier::RamActive, MemoryTier::RamConstrained, MemoryTier::SsdOffload] {
        cache.tier = Some(tier);
        for id in 1..10 { cache.admit_scan((1, id), &[3; 4096]); }
        assert_eq!(cache.keys, original);
        assert_eq!(cache.hand, 0);
    }
    let mut out = [0; 4096];
    assert!(cache.copy_hit((1, 0), &mut out));
    assert_eq!(out, [2; 4096]);
    cache.tier = Some(MemoryTier::RamConstrained);
    cache.admit((2, 0), &[3; 4096]);
    assert!(!cache.has_hit((0, 0)));
    assert!(cache.has_hit((2, 0)));
    cache.target = 3;
    cache.admit_scan((2, 1), &[4; 4096]);
    assert!(!cache.has_hit((2, 1)));
}

#[test]
fn constrained_and_ssd_never_grow() {
    let mut cache = SmartMemory::new("all", 3, 4096).unwrap();
    for (tier, target) in [
        (MemoryTier::RamConstrained, 2),
        (MemoryTier::RamConstrained, 0),
        (MemoryTier::SsdOffload, 0),
    ] {
        cache.tier = Some(tier);
        cache.target = target;
        assert!(!cache.can_preload());
        assert!(!cache.admit((0, 1), &[1; 4096]));
        assert!(cache.keys.is_empty());
        assert_eq!(cache.free.len(), 3);
    }
}

#[test]
fn admission_reports_only_newly_stored_experts() {
    let mut cache = SmartMemory::new("all", 3, 4096).unwrap();
    cache.tier = Some(MemoryTier::RamActive);
    cache.target = 0;
    assert!(!cache.admit((0, 0), &[1; 4096]));
    cache.target = 2;
    cache.tier = Some(MemoryTier::SsdOffload);
    assert!(!cache.admit((0, 0), &[1; 4096]));
    assert!(cache.keys.is_empty());
    cache.tier = Some(MemoryTier::RamActive);
    assert!(cache.admit((0, 0), &[1; 4096]));
    assert!(!cache.admit((0, 0), &[9; 4096]));
    let mut out = [0; 4096];
    assert!(cache.copy_hit((0, 0), &mut out));
    assert_eq!(out, [1; 4096]);
    assert!(cache.admit((0, 1), &[2; 4096]));
    assert!(!cache.can_preload());
    cache.tier = Some(MemoryTier::RamConstrained);
    cache.target = 3;
    assert!(!cache.admit((0, 2), &[3; 4096]));
    assert_eq!(cache.resident(), 2);
    cache.target = 2;
    assert!(cache.admit((0, 2), &[3; 4096]));
    assert_eq!(cache.resident(), 2);
    assert!(cache.has_hit((0, 0)));
    assert!(!cache.has_hit((0, 1)));
    assert!(cache.copy_hit((0, 2), &mut out));
    assert_eq!(out, [3; 4096]);
}

#[test]
fn seeded_pressure_stress_and_all_preload() {
    let mut cache = SmartMemory::new("all", 512, 2 * MIB).unwrap();
    cache.reserve = 3072 * MIB;
    cache.tier = None;
    let mut seed = 42_u32;
    for step in 0..1000_u32 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let (avail, psi) = match step % 10 {
            0 => (3840, 0.0),
            1 => (4864, 0.0),
            2 => (3072 - 1 - seed as usize % 50, 0.0),
            3..=6 => (3456 + seed as usize % 256, 0.0),
            7 => (3900, 20.0),
            8 => (500, 0.0),
            _ => (3700, 0.0),
        };
        let before = cache.keys.len();
        let warning = cache.last_warning;
        cache.update(&PressureSample { available: avail * MIB, some: Some(psi), ..PressureSample::default() });
        if step % 10 == 2 {
            let trim = ((3072 - avail + 256) * MIB).div_ceil(cache.slab.stride);
            assert!(before > trim);
            assert_eq!(cache.keys.len(), before - trim);
            assert_eq!(cache.tier, Some(MemoryTier::RamConstrained));
        }
        if (avail * MIB) + before * cache.slab.stride < cache.reserve {
            assert_eq!(cache.tier, Some(MemoryTier::SsdOffload));
            assert_eq!(cache.target, 0);
        }
        if (3..=6).contains(&(step % 10)) {
            assert_eq!(cache.tier, Some(MemoryTier::RamConstrained));
            assert_eq!(cache.last_warning, warning);
        }
        let mut id = 0;
        while cache.can_preload() {
            cache.admit((step, id), &[1]);
            id += 1;
        }
        if step == 0 { assert_eq!(cache.keys.len(), 96); }
        if step % 10 == 1 { assert_eq!(cache.keys.len(), 512); }
        assert_eq!(cache.keys.len(), cache.slots.iter().flatten().count());
        assert_eq!(cache.keys.len() + cache.free.len(), cache.slots.len());
    }
}

#[test]
fn explicit_off_does_not_create_cache_and_empty_eviction_returns() {
    assert!(SmartMemory::new("off", 3, 4096).is_none());
    assert!(SmartMemory::new("0", 3, 4096).is_none());
    let mut cache = SmartMemory::new("auto", 3, 4096).unwrap();
    cache.evict();
    assert_eq!(cache.free.len(), 3);
}

#[test]
fn pressure_hysteresis_and_clock_trim() {
    let mut cache = SmartMemory::new("auto", 3, 4096).unwrap();
    cache.reserve = 3072 * MIB;
    cache.tier = None;
    let sample = |spare: usize, psi| PressureSample {
        available: (3072 + spare) * MIB, some: Some(psi), ..PressureSample::default()
    };
    cache.update(&sample(1100, 0.0));
    assert_eq!(cache.tier, Some(MemoryTier::RamActive));
    for id in 0..3 { cache.admit((0, id), &[u8::try_from(id).expect("fixture ID fits"); 4096]); }
    assert!(cache.copy_hit((0, 0), &mut [0; 4096]));
    cache.evict();
    assert!(cache.keys.contains_key(&(0, 0)));
    assert!(!cache.keys.contains_key(&(0, 1)));
    cache.update(&sample(1, 11.0));
    assert_eq!(cache.tier, Some(MemoryTier::RamConstrained));
    assert_eq!(cache.target, 2);
    assert_eq!(cache.keys.len(), 2);
    cache.last_warning = None;
    for (spare, expected) in [(383, MemoryTier::RamConstrained), (410, MemoryTier::RamConstrained),
        (639, MemoryTier::RamConstrained), (640, MemoryTier::RamActive),
        (620, MemoryTier::RamActive), (400, MemoryTier::RamActive)] {
        cache.update(&sample(spare, 0.0));
        assert_eq!(cache.tier, Some(expected));
        assert!(cache.last_warning.is_none());
    }
    cache.update(&sample(600, 20.0));
    assert_eq!(cache.tier, Some(MemoryTier::SsdOffload));
    assert!(cache.keys.is_empty());
    cache.update(&sample(767, 0.0));
    cache.update(&sample(800, 8.0));
    assert_eq!(cache.tier, Some(MemoryTier::SsdOffload));
    cache.update(&sample(800, 7.0));
    assert_eq!(cache.tier, Some(MemoryTier::RamActive));
}

#[test]
fn one_mib_dip_trims_only_deficit_and_exhaustion_evicts_rest() {
    let stride = 2 * MIB;
    let mut cache = SmartMemory::new("auto", 1000, stride).unwrap();
    cache.reserve = 3072 * MIB;
    cache.tier = Some(MemoryTier::RamActive);
    cache.last_warning = None;
    for id in 0..1000 {
        let slot = cache.free.pop().unwrap();
        cache.keys.insert((0, id), slot);
        cache.slots[slot] = Some(((0, id), false));
    }
    cache.update(&PressureSample { available: 3071 * MIB, ..PressureSample::default() });
    assert_eq!(cache.target, 1000 - (257 * MIB).div_ceil(stride));
    assert_eq!(cache.keys.len(), cache.target);
    assert_eq!(cache.tier, Some(MemoryTier::RamConstrained));
    assert!(cache.last_warning.is_none());
    cache.update(&PressureSample { available: 500 * MIB, ..PressureSample::default() });
    assert_eq!(cache.target, 0);
    assert!(cache.keys.is_empty());
    assert_eq!(cache.tier, Some(MemoryTier::SsdOffload));
    assert!(cache.last_warning.is_some());
}

#[cfg(target_os = "linux")]
#[test]
fn discarded_pages_are_zero_and_reusable() {
    let mut slab = SmartRamSlab::new(2, 4096).unwrap();
    slab.write(0, &[91; 4096]);
    slab.write(1, &[123; 4096]);
    slab.release(0);
    let mut out = [0; 4096];
    slab.copy(0, &mut out);
    assert_eq!(out, [0; 4096]);
    slab.copy(1, &mut out);
    assert_eq!(out, [123; 4096]);
    slab.write(0, &[231; 4096]);
    slab.copy(0, &mut out);
    assert_eq!(out, [231; 4096]);
}


#[cfg(target_os = "linux")]
const MINCORE_PAGE: usize = 4096;

#[cfg(target_os = "linux")]
fn test_payload(id: u32, len: usize) -> Vec<u8> {
    vec![u8::try_from(id % 251).expect("payload byte").wrapping_add(1); len]
}

#[cfg(target_os = "linux")]
fn slab_resident_pages(slab: &SmartRamSlab) -> Vec<usize> {
    use std::os::raw::{c_int, c_void};
    extern "C" {
        fn getpagesize() -> c_int;
        fn mincore(addr: *mut c_void, length: usize, vec: *mut u8) -> c_int;
    }
    // SAFETY: getpagesize has no arguments or preconditions.
    let page = usize::try_from(unsafe { getpagesize() }).expect("positive page size");
    assert_eq!(page, MINCORE_PAGE, "mincore invariants count 4 KiB pages");
    assert_eq!(slab.stride % page, 0);
    let slots = slab.map.len() / slab.stride;
    let pages_per_slot = slab.stride / page;
    let mut counts = Vec::with_capacity(slots);
    for slot in 0..slots {
        let offset = slot.checked_mul(slab.stride).expect("slot offset");
        let addr = slab.map.as_ptr().wrapping_add(offset).cast_mut().cast::<c_void>();
        let mut residency = vec![0_u8; pages_per_slot];
        // SAFETY: the range lies inside the live slab mapping and `residency`
        // holds one byte per page in that range.
        let rc = unsafe { mincore(addr, slab.stride, residency.as_mut_ptr()) };
        assert_eq!(rc, 0, "mincore failed for slab slot {slot}");
        counts.push(residency.iter().filter(|&&byte| byte & 1 != 0).count());
    }
    counts
}

#[cfg(target_os = "linux")]
fn assert_slab_mincore_invariant(cache: &SmartMemory, context: &str) {
    let resident = slab_resident_pages(&cache.slab);
    assert_eq!(resident.len(), cache.slots.len(), "{context}: slot count");
    let pages_per_slot = cache.slab.stride / MINCORE_PAGE;
    let mut total = 0usize;
    let mut live_unpinned = 0usize;
    for (slot, &pages) in resident.iter().enumerate() {
        total += pages;
        match cache.slots[slot] {
            None => assert_eq!(pages, 0, "{context}: free slot {slot} retains {pages} slab pages"),
            Some(_) if cache.direct.is_pinned(slot) => {
                assert_eq!(pages, 0, "{context}: pinned slot {slot} retains {pages} slab pages");
            }
            Some(_) => {
                live_unpinned += 1;
                assert_eq!(
                    pages, pages_per_slot,
                    "{context}: live unpinned slot {slot} has {pages}/{pages_per_slot} slab pages"
                );
            }
        }
    }
    assert_eq!(total, live_unpinned * pages_per_slot, "{context}: total resident slab pages");
    assert_eq!(cache.keys.len(), cache.slots.iter().flatten().count(), "{context}: keys/slots mismatch");
    assert_eq!(cache.keys.len() + cache.free.len(), cache.slots.len(), "{context}: slot accounting mismatch");
    for (&key, &slot) in &cache.keys {
        assert_eq!(cache.slots[slot].map(|(stored, _)| stored), Some(key), "{context}: key slot mismatch");
    }
    let pinned = (0..cache.slots.len()).filter(|&slot| cache.direct.is_pinned(slot)).count();
    assert_eq!(pinned, cache.direct.resident_slots(), "{context}: pinned slot count mismatch");
}

#[cfg(all(target_os = "linux", not(feature = "cuda")))]
#[test]
fn cpu_mincore_ram_active_and_constrained_pin_swaps_release_slab_pages() {
    const PAGES: usize = 16;
    const SLOT_BYTES: usize = MINCORE_PAGE * PAGES;
    for tier in [MemoryTier::RamActive, MemoryTier::RamConstrained] {
        let mut cache = SmartMemory::new("all", 4, SLOT_BYTES).expect("cache");
        cache.reserve = 3072 * MIB;
        cache.tier = Some(MemoryTier::RamActive);
        cache.target = 4;
        cache.configure_test_pins(2);
        for id in 0..4_u32 {
            assert!(cache.admit((0, id), &test_payload(id, SLOT_BYTES)));
        }
        cache.tier = Some(tier);
        assert_eq!(cache.direct.resident_slots(), 2);
        assert_slab_mincore_invariant(&cache, "filled");
        let mut out = vec![0; SLOT_BYTES];
        for (hot_id, hot_slot, victim_id, victim_slot) in
            [(2_u32, 2_usize, 0_u32, 0_usize), (3, 3, 1, 1)]
        {
            let hot = (0, hot_id);
            let victim = (0, victim_id);
            assert!(cache.copy_hit(hot, &mut out));
            assert_eq!(out, test_payload(hot_id, SLOT_BYTES));
            assert!(!cache.direct.is_pinned(cache.keys[&hot]));
            assert!(cache.copy_hit(hot, &mut out));
            assert_eq!(out, test_payload(hot_id, SLOT_BYTES));
            assert!(cache.direct.is_pinned(cache.keys[&hot]), "{tier:?}: hot slot pinned");
            assert_eq!(cache.keys[&hot], hot_slot);
            assert_eq!(cache.keys[&victim], victim_slot);
            assert!(!cache.direct.is_pinned(cache.keys[&victim]));
            assert_slab_mincore_invariant(&cache, "after pin swap");
            assert!(cache.copy_hit(victim, &mut out));
            assert_eq!(out, test_payload(victim_id, SLOT_BYTES));
        }
    }
}

#[cfg(all(target_os = "linux", not(feature = "cuda")))]
#[expect(clippy::too_many_lines, reason = "single deterministic stress schedule with per-step mincore assertions")]
#[test]
fn cpu_mincore_slab_residency_stress_never_leaks_pages() {
    const PAGES: usize = 16;
    const SLOT_BYTES: usize = MINCORE_PAGE * PAGES;
    const SLOT_COUNT: usize = 24;
    const PINS: usize = 5;
    let mut cache = SmartMemory::new("all", SLOT_COUNT, SLOT_BYTES).expect("cache");
    cache.reserve = 3072 * MIB;
    cache.tier = Some(MemoryTier::RamActive);
    cache.target = SLOT_COUNT;
    cache.configure_test_pins(PINS);
    for id in 0..u32::try_from(SLOT_COUNT).expect("slot count fits u32") {
        assert!(cache.admit((0, id), &test_payload(id, SLOT_BYTES)));
    }
    assert_eq!(cache.direct.resident_slots(), PINS);
    assert_slab_mincore_invariant(&cache, "stress initial");

    let pressure = |available_mib: usize, some: Option<f32>, full: Option<f32>| PressureSample {
        available: available_mib * MIB,
        total: 0,
        some,
        full,
    };
    let mut seed = 0x5eed_1234_u32;
    let mut next_id = u32::try_from(SLOT_COUNT).expect("slot count fits u32");
    let mut swaps = 0usize;
    let mut evictions = 0usize;
    for step in 0..400 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let context = format!("stress step {step}");
        match step % 8 {
            0 => {
                let id = next_id;
                next_id += 1;
                assert!(cache.admit((1, id), &test_payload(id, SLOT_BYTES)), "{context}: admit");
            }
            1 => {
                let before = cache.resident();
                cache.evict();
                evictions += usize::from(cache.resident() < before);
            }
            2 => {
                let mut keys: Vec<Key> = cache.keys.keys().copied().collect();
                keys.sort_unstable();
                if !keys.is_empty() {
                    let key = keys[usize::try_from(seed).expect("seed fits usize") % keys.len()];
                    cache.drop_exclusive(key);
                }
            }
            3 => {
                cache.reclaim_bytes(cache.slab.stride + 1);
            }
            4 => {
                cache.update(&pressure(3072 + 2048, None, Some(25.0)));
                assert_eq!(cache.tier, Some(MemoryTier::RamConstrained), "{context}: severe tier");
                assert_eq!(cache.resident(), PINS, "{context}: shrink until only pins remain");
            }
            5 => {
                cache.update(&pressure(3072 + 128, None, None));
                assert_eq!(cache.tier, Some(MemoryTier::RamConstrained), "{context}: constrained tier");
                let id = next_id;
                next_id += 1;
                assert!(cache.admit((2, id), &test_payload(id, SLOT_BYTES)), "{context}: constrained replacement");
            }
            6 => {
                cache.update(&pressure(3072 + 2048, None, None));
                assert_eq!(cache.tier, Some(MemoryTier::RamActive), "{context}: regrow tier");
                let mut unpinned: Vec<Key> = cache.keys.iter()
                    .filter(|(_, &slot)| !cache.direct.is_pinned(slot))
                    .map(|(&key, _)| key).collect();
                if unpinned.is_empty() {
                    let id = next_id;
                    next_id += 1;
                    assert!(cache.admit((3, id), &test_payload(id, SLOT_BYTES)), "{context}: refill slab");
                    unpinned.push((3, id));
                }
                unpinned.sort_unstable();
                let key = unpinned[usize::try_from(seed).expect("seed fits usize") % unpinned.len()];
                let slot = cache.keys[&key];
                let mut out = vec![0; SLOT_BYTES];
                assert!(cache.copy_hit(key, &mut out), "{context}: hot hit 1");
                assert_eq!(out, test_payload(key.1, SLOT_BYTES));
                assert!(cache.copy_hit(key, &mut out), "{context}: hot hit 2");
                assert_eq!(out, test_payload(key.1, SLOT_BYTES));
                assert!(cache.direct.is_pinned(slot), "{context}: RAM-active promote swapped a pin");
                swaps += 1;
            }
            _ => {
                cache.update(&pressure(3072 + 2048, None, None));
                let id = next_id;
                next_id += 1;
                assert!(cache.admit((4, id), &test_payload(id, SLOT_BYTES)), "{context}: admit branch 7");
            }
        }
        assert_slab_mincore_invariant(&cache, &context);
    }
    assert!(swaps >= 10, "stress loop exercised {swaps} pin swaps");
    assert!(evictions > 0, "stress loop exercised no evictions");
    cache.update(&pressure(3072 + 128, None, None));
    cache.update(&pressure(3072 + 2048, Some(25.0), Some(25.0)));
    assert_eq!(cache.tier, Some(MemoryTier::RamConstrained));
    assert_eq!(cache.resident(), PINS);
    assert_slab_mincore_invariant(&cache, "stress drained to pins");
    cache.reclaim_bytes(usize::MAX);
    cache.update(&pressure(3072 + 128, None, None));
    cache.update(&pressure(3072 + 2048, None, Some(25.0)));
    cache.drop_exclusive((99, 99));
    assert_slab_mincore_invariant(&cache, "stress final");
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
#[expect(clippy::too_many_lines, reason = "single deterministic native-GPU pin-swap and eviction schedule")]
#[test]
fn cuda_mincore_pin_swaps_drop_evict_and_pressure_leave_no_slab_pages() {
    const PAGES: usize = 16;
    const SLOT_BYTES: usize = MINCORE_PAGE * PAGES;
    const SLOT_COUNT: usize = 12;
    const PINS: usize = 4;
    let _gpu = inkwell_cuda::GpuContext::open(0).expect("native CUDA test");
    let mut cache = SmartMemory::new("auto", SLOT_COUNT, SLOT_BYTES).expect("cache");
    cache.reserve = 3072 * MIB;
    cache.tier = Some(MemoryTier::RamActive);
    cache.target = SLOT_COUNT;
    cache.direct.configure(PINS, cache.slab.stride);
    assert_eq!(cache.direct.free_slots(), PINS);
    for id in 0..u32::try_from(SLOT_COUNT).expect("slot count fits u32") {
        assert!(cache.admit((0, id), &test_payload(id, SLOT_BYTES)));
    }
    assert_eq!(cache.direct.resident_slots(), PINS);
    assert_slab_mincore_invariant(&cache, "cuda initial");
    let mut out = vec![0; SLOT_BYTES];
    for (tier_index, tier) in [MemoryTier::RamActive, MemoryTier::RamConstrained].into_iter().enumerate() {
        cache.tier = Some(tier);
        cache.target = SLOT_COUNT;
        for round in 0..16_u32 {
            let mut unpinned: Vec<Key> = cache.keys.iter()
                .filter(|(_, &slot)| !cache.direct.is_pinned(slot))
                .map(|(&key, _)| key).collect();
            unpinned.sort_unstable();
            assert!(!unpinned.is_empty(), "{tier:?}: unpinned slots available");
            let key = unpinned[usize::try_from(round).expect("round fits usize") % unpinned.len()];
            let pinned_before: Vec<Key> = cache.keys.iter()
                .filter(|(_, &slot)| cache.direct.is_pinned(slot))
                .map(|(&key, _)| key).collect();
            assert!(!cache.has_direct_hit(key));
            let mut promoted = false;
            for _ in 0..2 {
                assert!(cache.copy_hit(key, &mut out));
                assert_eq!(out, test_payload(key.1, SLOT_BYTES));
                if cache.has_direct_hit(key) {
                    promoted = true;
                    break;
                }
            }
            assert!(promoted, "{tier:?}: round {round} did not swap pin");
            assert!(cache.copy_hit(key, &mut out));
            assert_eq!(out, test_payload(key.1, SLOT_BYTES), "{tier:?}: pinned payload");
            let demoted: Vec<Key> = pinned_before.into_iter()
                .filter(|&old| !cache.has_direct_hit(old)).collect();
            assert_eq!(demoted.len(), 1, "{tier:?}: exactly one demoted pin");
            assert!(cache.copy_hit(demoted[0], &mut out));
            assert_eq!(out, test_payload(demoted[0].1, SLOT_BYTES), "{tier:?}: demoted payload");
            assert_slab_mincore_invariant(&cache, &format!("cuda {tier:?} round {round}"));
        }
        let mut unpinned: Vec<Key> = cache.keys.iter()
            .filter(|(_, &slot)| !cache.direct.is_pinned(slot))
            .map(|(&key, _)| key).collect();
        unpinned.sort_unstable();
        let freed = unpinned[usize::try_from(tier_index).expect("tier index fits usize") % unpinned.len()];
        cache.drop_exclusive(freed);
        assert!(!cache.has_hit(freed));
        assert_slab_mincore_invariant(&cache, "cuda after drop_exclusive");
        let before = cache.resident();
        assert!(cache.evict());
        assert!(cache.resident() < before);
        assert_slab_mincore_invariant(&cache, "cuda after evict");
        let pinned = cache.keys.iter()
            .find(|(_, &slot)| cache.direct.is_pinned(slot))
            .map(|(&key, _)| key).expect("pinned key");
        cache.drop_exclusive(pinned);
        assert!(cache.has_direct_hit(pinned));
        assert_slab_mincore_invariant(&cache, "cuda after pinned drop_exclusive");
        cache.update(&PressureSample {
            available: (3072 + 128) * MIB, some: None, full: Some(25.0),
            ..PressureSample::default()
        });
        assert_eq!(cache.tier, Some(MemoryTier::RamConstrained));
        assert_eq!(cache.resident(), PINS);
        assert_slab_mincore_invariant(&cache, "cuda after pressure drain");
        assert!(cache.copy_hit(pinned, &mut out));
        assert_eq!(out, test_payload(pinned.1, SLOT_BYTES));
        assert!(!cache.evict());
        cache.reclaim_bytes(usize::MAX);
        assert_slab_mincore_invariant(&cache, "cuda pinned-only");
        // Refill slab pages for the next tier's swap schedule.
        cache.tier = Some(MemoryTier::RamActive);
        cache.target = SLOT_COUNT;
        cache.update(&PressureSample {
            available: (3072 + 2048) * MIB, ..PressureSample::default()
        });
        let mut id = 100_u32 + u32::try_from(tier_index).expect("tier index fits u32") * 16;
        while cache.resident() < SLOT_COUNT {
            assert!(cache.admit((9, id), &test_payload(id, SLOT_BYTES)));
            id += 1;
        }
        assert_slab_mincore_invariant(&cache, "cuda refilled");
    }
}
