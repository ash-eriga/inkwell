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
