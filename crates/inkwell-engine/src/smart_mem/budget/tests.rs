use super::*;
use crate::smart_mem::{MemoryTier, PressureSample};

const STRIDE: usize = 2 * MIB;
const SLOTS: usize = 1000;
/// 4,096 rows x 10 attention layers x 576 bytes.
const KV_TILE: usize = 4096 * 10 * 576;
const KV_64K: usize = 16 * KV_TILE;
const RESERVE: usize = 3072 * MIB;

/// A desktop whose `MemAvailable` falls by exactly what the cache and KV hold.
struct Host {
    cache: SmartMemory,
    open: usize,
    kv: usize,
    next: u32,
}

impl Host {
    fn new(open_mib: usize) -> Self {
        let mut cache = SmartMemory::new("auto", SLOTS, STRIDE).expect("cache");
        cache.reserve = RESERVE;
        cache.tier = None;
        cache.set_pending_kv_bytes(KV_64K);
        Self { cache, open: open_mib * MIB, kv: 0, next: 0 }
    }

    fn available(&self) -> usize {
        self.open - (self.cache.resident() + self.cache.direct.free_slots()) * STRIDE - self.kv
    }

    fn sample(&mut self, desktop_use: usize) {
        let available = self.available() - desktop_use;
        self.pressure(available, 0.0);
    }

    fn pressure(&mut self, available: usize, psi_some: f32) {
        self.cache.update(&PressureSample {
            available, some: Some(psi_some), full: Some(0.0), ..PressureSample::default()
        });
    }

    fn admit_new(&mut self) -> bool {
        self.next += 1;
        self.cache.admit((0, self.next), &[1])
    }

    /// Sample and fill until the target stops moving.
    fn settle(&mut self) {
        for _ in 0..16 {
            self.sample(0);
            while self.cache.can_preload() { assert!(self.admit_new()); }
        }
    }

    /// The order used by `Plan::ensure_host_kv`.
    fn commit_tile(&mut self) {
        assert!(self.available() >= RESERVE + KV_TILE, "KV growth must not need a reclaim");
        self.kv += KV_TILE;
        self.cache.set_pending_kv_bytes(KV_64K - self.kv);
        self.sample(0);
    }

    fn commit_all(&mut self) {
        while self.kv < KV_64K { self.commit_tile(); }
    }

    fn assert_free_slab_is_discarded(&self) {
        if cfg!(target_os = "linux") {
            for &slot in &self.cache.free {
                assert_eq!(self.cache.slab.slice(slot, 1), [0], "free slot {slot} kept its page");
            }
        }
    }
}

#[test]
fn desktop_64k_kv_growth_keeps_the_expert_cache_resident() {
    // 7500 falls to about 5100 MiB; the others are tight at open.
    for open_mib in [7500, 5000, 4200, 3900] {
        let mut host = Host::new(open_mib);
        host.settle();
        host.commit_tile();
        host.settle();
        let resident = host.cache.resident();
        assert!(resident > 0, "{open_mib}: warm cache at 4K");
        while host.kv < KV_64K {
            let pending = host.cache.pending_kv;
            host.commit_tile();
            assert_eq!(host.cache.pending_kv, pending - KV_TILE);
            // Ordinary desktop activity comes and goes between tiles.
            for desktop_use in [200 * MIB, 0] {
                host.sample(desktop_use);
                assert!(host.available() - desktop_use >= RESERVE);
                assert!(host.cache.target >= resident, "{open_mib}: target {}", host.cache.target);
                assert_eq!(host.cache.resident(), resident, "{open_mib}: resident");
                assert_ne!(host.cache.tier, Some(MemoryTier::SsdOffload));
            }
            assert!(host.admit_new(), "{open_mib}: misses still enter RAM");
            assert_eq!(host.cache.resident(), resident);
        }
        assert_eq!(host.cache.pending_kv, 0);
    }
}

#[test]
fn a_reset_does_not_lend_the_released_kv_to_the_cache() {
    let mut host = Host::new(5000);
    host.settle();
    host.commit_all();
    host.settle();
    let resident = host.cache.resident();
    host.kv = 0;
    host.cache.set_pending_kv_bytes(KV_64K);
    host.settle();
    assert_eq!(host.cache.resident(), resident);
    host.commit_all();
    assert_eq!(host.cache.resident(), resident);
}

#[test]
fn reserve_deficit_still_shrinks_and_releases_the_slab() {
    let mut host = Host::new(5000);
    host.settle();
    host.commit_all();
    let before = host.cache.resident();
    host.pressure(RESERVE - 100 * MIB, 0.0);
    assert_eq!(host.cache.resident(), before - (356 * MIB).div_ceil(STRIDE));
    assert_eq!(host.cache.tier, Some(MemoryTier::RamConstrained));
    assert!(!host.cache.can_preload());
    host.assert_free_slab_is_discarded();

    let before = host.cache.resident();
    host.cache.reclaim_bytes(KV_TILE);
    assert_eq!(host.cache.resident(), before - KV_TILE.div_ceil(STRIDE));
    assert_eq!(host.cache.target, host.cache.resident());
    host.assert_free_slab_is_discarded();

    host.pressure(500 * MIB, 0.0);
    assert_eq!(host.cache.tier, Some(MemoryTier::SsdOffload));
    assert_eq!((host.cache.target, host.cache.resident()), (0, 0));
    host.assert_free_slab_is_discarded();

    host.pressure(RESERVE + 768 * MIB, 0.0);
    assert_eq!(host.cache.tier, Some(MemoryTier::RamActive));
    assert!(host.cache.target > 0);
}

#[test]
fn psi_pressure_stops_growth_then_shrinks() {
    let mut host = Host::new(5000);
    host.settle();
    host.commit_all();
    let before = host.cache.resident();
    host.pressure(host.available(), 12.0);
    assert_eq!(host.cache.tier, Some(MemoryTier::RamConstrained));
    assert_eq!(host.cache.target, before);
    assert!(!host.cache.can_preload());
    host.pressure(host.available(), 20.0);
    assert_eq!(host.cache.tier, Some(MemoryTier::RamConstrained));
    assert!(host.cache.resident() <= before - (256 * MIB).div_ceil(STRIDE));
    host.assert_free_slab_is_discarded();
}

#[test]
fn a_shallow_dip_does_not_flush_a_small_cache() {
    let mut host = Host::new(3900);
    host.settle();
    let before = host.cache.resident();
    assert!(before * STRIDE <= WARM_FLOOR);
    host.pressure(RESERVE - MIB, 0.0);
    let after = host.cache.resident();
    assert!(after > 0 && after < before);
    assert_eq!(host.cache.tier, Some(MemoryTier::RamConstrained));

    assert_eq!(reserve_trim(0, 100, STRIDE), 0);
    // A deficit larger than the slab takes everything.
    assert!(reserve_trim(1024 * MIB, 100, STRIDE) >= 100);
    // A large slab gives up the deficit plus the whole cushion.
    assert_eq!(reserve_trim(MIB, SLOTS, STRIDE), (257 * MIB).div_ceil(STRIDE));
}

#[test]
fn pin_budget_holds_back_only_uncommitted_kv() {
    let mut cache = SmartMemory::new("auto", SLOTS, STRIDE).expect("cache");
    cache.reserve = RESERVE;
    assert_eq!(cache.pin_budget(None, 5000 * MIB), 452);
    cache.set_pending_kv_bytes(KV_64K);
    assert_eq!(cache.pin_budget(None, 5000 * MIB), 272);
    cache.set_pending_kv_bytes(KV_64K - KV_TILE);
    assert_eq!(cache.pin_budget(None, 5000 * MIB), 283);
    assert_eq!(cache.pin_budget(None, RESERVE), 0);
}

#[test]
fn pool_budget_preserves_reserve_and_cache_cap() {
    assert_eq!(pinned_slots(Some(1800), 300, MIB, 4096 * MIB, 3072 * MIB), 300);
    assert_eq!(pinned_slots(Some(1800), 900, MIB, 4096 * MIB, 3072 * MIB), 512);
    assert_eq!(pinned_slots(Some(0), 900, MIB, 4096 * MIB, 3072 * MIB), 0);
}

#[test]
fn dedicated_capacity_is_unchanged_at_4k_and_64k() {
    // Without pending KV, growth is the original three quarters of spare.
    for spare in [0, 512, 700, 1028, 4428, 8192] {
        for held in [0, 100, 5120] {
            assert_eq!(growth_slots(spare * MIB, 0, held * MIB, MIB),
                spare.saturating_sub(512) * 3 / 4);
        }
    }
    // 14 GiB available, 1 GiB reserve, and a 10,000 MiB expert set.
    let (total, available, reserve) = (10_000, 14_336 * MIB, 1024 * MIB);
    for pending in [0, KV_64K] {
        let pins = pinned_slots(None, total, MIB, available, reserve + pending);
        assert_eq!(pins, 5120, "the automatic pin cap still binds");
        let spare = available - reserve - pins * MIB;
        let slab = growth_slots(spare, pending, pins * MIB, MIB);
        assert!(pins + slab >= total, "every expert still fits");
    }
}

#[cfg(not(feature = "cuda"))]
#[test]
fn desktop_pins_and_slab_survive_64k_and_pins_outlive_pressure() {
    let mut host = Host::new(5000);
    let pins = host.cache.pin_budget(None, host.open);
    host.cache.configure_test_pins(pins);
    host.settle();
    let resident = host.cache.resident();
    assert_eq!(host.cache.direct.resident_slots(), pins);
    assert!(resident > pins);
    host.commit_all();
    assert_eq!(host.cache.resident(), resident);
    assert_eq!(host.cache.direct.resident_slots(), pins);
    host.pressure(RESERVE - 2000 * MIB, 0.0);
    assert_eq!(host.cache.resident(), pins);
    assert_eq!(host.cache.tier, Some(MemoryTier::RamConstrained));
    host.assert_free_slab_is_discarded();
}
