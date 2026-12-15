use std::{collections::HashMap, time::{Duration, Instant}};
pub(crate) mod fill;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sample { Immediate, Throttled }

const MIB: usize = 1 << 20;
type Key = (u32, u32);

pub(crate) fn expert_pin_budget(available: usize, resources: &inkwell_core::runtime_config::ResourceConfig) -> usize {
    use inkwell_core::runtime_config::HostRam;
    let spare = available.saturating_sub(resources.host_ram_reserve_mib.saturating_mul(MIB));
    match resources.host_ram_mb {
        HostRam::Auto | HostRam::All => spare,
        HostRam::Off => 0,
        HostRam::Megabytes(mib) => spare.min(mib.saturating_mul(MIB)),
    }
}

pub(crate) fn available_bytes() -> usize {
    PressureSample::read().available
}

#[test]
fn expert_pin_budget_leaves_the_configured_reserve() {
    use inkwell_core::runtime_config::{HostRam, ResourceConfig};
    let mut resources: ResourceConfig = *inkwell_core::runtime_config::RuntimeConfig::from_pairs([("INKWELL_Q4_HOST_RAM_RESERVE_MB", "3072")])
        .expect("valid desktop settings").resources();
    assert_eq!(expert_pin_budget(4096 * MIB, &resources), 1024 * MIB);
    assert_eq!(expert_pin_budget(3072 * MIB, &resources), 0);
    resources.host_ram_reserve_mib = 1024;
    assert!(expert_pin_budget(14336 * MIB, &resources) >= 6452 * MIB);
    resources.host_ram_mb = HostRam::Megabytes(512);
    assert_eq!(expert_pin_budget(14336 * MIB, &resources), 512 * MIB);
    resources.host_ram_mb = HostRam::Off;
    assert_eq!(expert_pin_budget(14336 * MIB, &resources), 0);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MemoryTier { RamActive, RamConstrained, SsdOffload }

#[derive(Debug, Default)]
struct PressureSample {
    available: usize,
    total: usize,
    some: Option<f32>,
    full: Option<f32>,
}

impl PressureSample {
    fn read() -> Self {
        let mem = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let psi = std::fs::read_to_string("/proc/pressure/memory").unwrap_or_default();
        let bytes = |key| mem.lines().find_map(|line| line.strip_prefix(key))
            .and_then(|line| line.split_whitespace().next()?.parse::<usize>().ok())
            .unwrap_or(0).saturating_mul(1024);
        let avg = |key| psi.lines().find_map(|line| line.strip_prefix(key))
            .and_then(|line| line.split_whitespace().find_map(|field| field.strip_prefix("avg10=")))
            .and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite());
        Self { available: bytes("MemAvailable:"), total: bytes("MemTotal:"),
            some: avg("some "), full: avg("full ") }
    }
}

#[derive(Debug)]
struct SmartRamSlab {
    #[cfg(unix)]
    map: memmap2::MmapMut,
    #[cfg(not(unix))]
    map: Vec<Option<Box<[u8]>>>,
    stride: usize,
}

impl SmartRamSlab {
    fn new(slots: usize, bytes: usize) -> Option<Self> {
        #[cfg(unix)]
        {
            extern "C" { fn getpagesize() -> std::ffi::c_int; }
            // SAFETY: getpagesize has no preconditions.
            let page = usize::try_from(unsafe { getpagesize() }).ok()?;
            let stride = bytes.checked_add(page - 1)? / page * page;
            let map = memmap2::MmapOptions::new().len(stride.checked_mul(slots)?).map_anon().ok()?;
            Some(Self { map, stride })
        }
        #[cfg(not(unix))]
        { Some(Self { map: vec![None; slots], stride: bytes }) }
    }
    fn copy(&self, slot: usize, dst: &mut [u8]) {
        #[cfg(unix)]
        dst.copy_from_slice(&self.map[slot * self.stride..slot * self.stride + dst.len()]);
        #[cfg(not(unix))]
        dst.copy_from_slice(self.map[slot].as_deref().expect("resident slot"));
    }
    fn write(&mut self, slot: usize, src: &[u8]) {
        #[cfg(unix)]
        self.map[slot * self.stride..slot * self.stride + src.len()].copy_from_slice(src);
        #[cfg(not(unix))]
        { self.map[slot] = Some(src.into()); }
    }
    fn release(&mut self, slot: usize) {
        #[cfg(target_os = "linux")]
        {
            // SAFETY: exclusive access; no references escape and the slot is logically dead.
            let _ = unsafe { self.map.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed,
                slot * self.stride, self.stride) };
        }
        #[cfg(not(unix))]
        { self.map[slot] = None; }
        #[cfg(all(unix, not(target_os = "linux")))]
        let _ = slot;
    }
}

#[derive(Debug)]
pub(crate) struct SmartMemory {
    slab: SmartRamSlab,
    keys: HashMap<Key, usize>,
    slots: Vec<Option<(Key, bool)>>,
    free: Vec<usize>,
    hand: usize,
    reserve: usize,
    target: usize,
    tier: Option<MemoryTier>,
    last: Instant,
    last_warning: Option<Instant>,
}

impl SmartMemory {
    pub(crate) fn new(value: &str, total: usize, bytes: usize) -> Option<Self> {
        let reserve = inkwell_core::runtime_config::startup_var("INKWELL_Q4_HOST_RAM_RESERVE_MB").ok()
            .and_then(|s| s.parse::<usize>().ok()).unwrap_or(3072).saturating_mul(MIB);
        let max = match value {
            "auto" | "smart" | "all" => total,
            "off" => 0,
            n => n.parse::<usize>().ok()?.saturating_mul(MIB).checked_div(bytes)?.min(total),
        };
        if max == 0 { return None; }
        let mut cache = Self { slab: SmartRamSlab::new(max, bytes)?, keys: HashMap::new(),
            slots: vec![None; max], free: (0..max).rev().collect(), hand: 0, reserve,
            target: 0, tier: None, last: Instant::now(), last_warning: None };
        cache.sample(Sample::Immediate);
        Some(cache)
    }

    pub(crate) fn sample(&mut self, sample: Sample) {
        let now = Instant::now();
        if sample == Sample::Throttled && now.duration_since(self.last) < Duration::from_millis(500) { return; }
        self.last = now;
        self.update(&PressureSample::read());
    }

    fn update(&mut self, pressure: &PressureSample) {
        let avail = if pressure.total == 0 { pressure.available } else { pressure.available.min(pressure.total) };
        let spare = avail.saturating_sub(self.reserve);
        // `memory.some` rises during mmap SSD page-faults even with gigabytes of
        // spare RAM; only treat `some` as RAM pressure when spare headroom is < 1 GiB.
        let psi_full = pressure.full.unwrap_or(0.0);
        let psi_some = if spare < 1024 * MIB { pressure.some.unwrap_or(0.0) } else { 0.0 };
        let psi = psi_full.max(psi_some);
        let old_tier = self.tier;
        let resident = self.keys.len();
        let severe = avail < self.reserve || psi >= 20.0;
        let mut target = resident;
        let tier = if self.slots.is_empty() {
            target = 0;
            MemoryTier::SsdOffload
        } else if severe {
            let mut deficit = if avail < self.reserve { (self.reserve - avail).saturating_add(256 * MIB) } else { 0 };
            if psi >= 20.0 {
                deficit = deficit.max(resident.saturating_mul(self.slab.stride) / 4).max(256 * MIB);
            }
            target = resident.saturating_sub(deficit.div_ceil(self.slab.stride));
            if target == 0 { MemoryTier::SsdOffload } else { MemoryTier::RamConstrained }
        } else {
            match old_tier {
                Some(MemoryTier::SsdOffload) if spare < 768 * MIB || psi >= 8.0 => {
                    target = 0;
                    MemoryTier::SsdOffload
                }
                Some(MemoryTier::RamConstrained) if spare < 640 * MIB || psi >= 8.0 => MemoryTier::RamConstrained,
                _ if spare < 384 * MIB || psi >= 12.0 => MemoryTier::RamConstrained,
                _ => {
                    let grow = spare.saturating_sub(256 * MIB).saturating_mul(3) / 4 / self.slab.stride;
                    target = resident.saturating_add(grow).min(self.slots.len());
                    MemoryTier::RamActive
                }
            }
        };
        if old_tier != Some(tier) {
            match tier {
                MemoryTier::SsdOffload if self.last_warning.is_none_or(|last| last.elapsed() >= Duration::from_secs(10)) => {
                    self.last_warning = Some(Instant::now());
                    eprintln!("inkwell: host RAM constrained ({} MiB available, {} MiB reserve) — offloading cold experts to SSD (reduced decode speed)", avail / MIB, self.reserve / MIB);
                }
                MemoryTier::RamActive if old_tier == Some(MemoryTier::SsdOffload) => {
                    eprintln!("inkwell: host RAM recovered ({} MiB available) — resuming adaptive RAM expert cache", avail / MIB);
                }
                _ => {}
            }
            self.tier = Some(tier);
            crate::qwen4::profile::count("smart_tier", match tier { MemoryTier::RamActive => 1, MemoryTier::RamConstrained => 2, MemoryTier::SsdOffload => 3 });
        }
        self.target = target;
        for _ in 0..resident.saturating_sub(target) { self.evict(); }
        crate::qwen4::profile::count("smart_ram_slots", self.keys.len() as u64);
    }

    fn evict(&mut self) {
        if let Some(i) = self.take_victim() {
            self.slab.release(i);
            self.free.push(i);
        }
    }

    fn take_victim(&mut self) -> Option<usize> {
        if self.keys.is_empty() { return None; }
        loop {
            let i = self.hand;
            self.hand = (i + 1) % self.slots.len();
            let Some((key, touched)) = self.slots[i].as_mut() else { continue; };
            if std::mem::replace(touched, false) { continue; }
            self.keys.remove(key);
            self.slots[i] = None;
            crate::qwen4::profile::count("smart_ram_evictions", 1);
            return Some(i);
        }
    }

    pub(crate) fn copy_hit(&mut self, key: Key, dst: &mut [u8]) -> bool {
        let Some(&i) = self.keys.get(&key) else { return false; };
        self.slab.copy(i, dst);
        self.slots[i].as_mut().expect("resident slot").1 = true;
        true
    }

    pub(crate) fn admit(&mut self, key: Key, src: &[u8]) {
        if self.target == 0 || self.keys.contains_key(&key) { return; }
        let full = self.keys.len() >= self.target;
        match self.tier {
            Some(MemoryTier::RamActive) => {}
            Some(MemoryTier::RamConstrained) if full => {}
            _ => return,
        }
        // Replacement reuses the resident pages; only pressure trimming discards them.
        let i = if full {
            self.take_victim().expect("full cache has a victim")
        } else {
            self.free.pop().expect("free slot")
        };
        self.slab.write(i, src);
        self.slots[i] = Some((key, false));
        self.keys.insert(key, i);
        crate::qwen4::profile::count("smart_ram_promotions", 1);
    }

    pub(crate) fn can_preload(&self) -> bool {
        self.tier == Some(MemoryTier::RamActive) && self.keys.len() < self.target
    }
}


impl SmartMemory {
    pub(crate) fn resident(&self) -> usize { self.keys.len() }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_headroom_ignores_partial_stalls_but_not_full_stalls() {
        for (spare, some, full, expected) in [
            (1024, Some(25.0), None, 192),
            (1024, None, Some(25.0), 64),
            (1023, Some(20.0), None, 64),
        ] {
            let mut cache = SmartMemory::new("all", 192, 2 * MIB).unwrap();
            cache.reserve = 1024 * MIB;
            cache.update(&PressureSample { available: 2048 * MIB, ..PressureSample::default() });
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
            cache.admit((0, 1), &[1; 4096]);
            assert!(cache.keys.is_empty());
            assert_eq!(cache.free.len(), 3);
        }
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
                0 | 1 => (4096, 0.0),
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
            if step == 0 { assert_eq!(cache.keys.len(), 288); }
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
        cache.update(&sample(800, 0.0));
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
}
