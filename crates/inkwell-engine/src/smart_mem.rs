use std::{collections::HashMap, time::{Duration, Instant}};
pub(crate) mod fill;
pub(crate) mod preload;
mod budget;
mod direct;
#[cfg(feature = "cuda")]
pub(crate) use direct::Lease as DirectLease;

fn count_metric(name: &'static str, delta: u64) {
    #[cfg(feature = "cuda")]
    crate::qwen4::profile::count(name, delta);
    #[cfg(not(feature = "cuda"))]
    let _ = (name, delta);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sample { Immediate, Throttled }

const MIB: usize = 1 << 20;
const FILE_CACHE_HEADROOM: usize = 1024 * MIB;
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
    fn slice(&self, slot: usize, len: usize) -> &[u8] {
        #[cfg(unix)]
        { &self.map[slot * self.stride..slot * self.stride + len] }
        #[cfg(not(unix))]
        { &self.map[slot].as_deref().expect("resident slot")[..len] }
    }
    fn copy(&self, slot: usize, dst: &mut [u8]) {
        dst.copy_from_slice(self.slice(slot, dst.len()));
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
    direct: direct::Direct,
    slab: SmartRamSlab,
    keys: HashMap<Key, usize>,
    slots: Vec<Option<(Key, bool)>>,
    slot_len: Vec<usize>,
    free: Vec<usize>,
    hand: usize,
    pin_hand: usize,
    reserve: usize,
    pending_kv: usize,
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
        let mut cache = Self { direct: direct::Direct::default(), slab: SmartRamSlab::new(max, bytes)?, keys: HashMap::new(),
            slots: vec![None; max], slot_len: vec![0; max], free: (0..max).rev().collect(), hand: 0, pin_hand: 0, reserve,
            pending_kv: 0, target: 0, tier: None, last: Instant::now(), last_warning: None };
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
        let psi_some = if spare < FILE_CACHE_HEADROOM { pressure.some.unwrap_or(0.0) } else { 0.0 };
        let psi = psi_full.max(psi_some);
        let old_tier = self.tier;
        let resident = self.keys.len();
        let direct_cap = self.direct.cap();
        let severe = avail < self.reserve || psi >= 20.0;
        let target;
        let tier = if self.slots.is_empty() {
            target = 0;
            MemoryTier::SsdOffload
        } else if severe {
            let slab_slots = resident.saturating_sub(self.direct.resident_slots());
            let reserve_trim = budget::reserve_trim(self.reserve.saturating_sub(avail), slab_slots, self.slab.stride);
            // Cap single-tick PSI shrink to 512 MiB so brief reclaim bursts
            // do not flush gigabytes and trigger SSD read storms.
            let psi_deficit = if psi >= 20.0 {
                (resident.saturating_mul(self.slab.stride) / 4).clamp(256 * MIB, 512 * MIB)
            } else {
                0
            };
            let trim = reserve_trim.max(psi_deficit.div_ceil(self.slab.stride));
            // Pre-allocated pinned slots are already deducted from MemAvailable.
            target = resident.saturating_sub(trim).max(direct_cap);
            if target == 0 { MemoryTier::SsdOffload } else { MemoryTier::RamConstrained }
        } else {
            match old_tier {
                Some(MemoryTier::SsdOffload) if spare < 768 * MIB || psi >= 8.0 => {
                    target = direct_cap;
                    if target == 0 { MemoryTier::SsdOffload } else { MemoryTier::RamConstrained }
                }
                Some(MemoryTier::RamConstrained) if spare < 640 * MIB || psi >= 8.0 => {
                    target = resident.max(direct_cap);
                    MemoryTier::RamConstrained
                }
                _ if spare < 384 * MIB || psi >= 12.0 => {
                    target = resident.max(direct_cap);
                    MemoryTier::RamConstrained
                }
                _ => {
                    // Resident and free pinned slots already left MemAvailable.
                    let held = resident.saturating_add(self.direct.free_slots());
                    let grow = budget::growth_slots(spare, self.pending_kv, held.saturating_mul(self.slab.stride), self.slab.stride);
                    target = held.saturating_add(grow).max(direct_cap).min(self.slots.len());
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
            count_metric("smart_tier", match tier { MemoryTier::RamActive => 1, MemoryTier::RamConstrained => 2, MemoryTier::SsdOffload => 3 });
        }
        self.target = target;
        for _ in 0..resident.saturating_sub(target) {
            if !self.evict() { break; }
        }
        count_metric("smart_ram_slots", self.keys.len() as u64);
    }

    pub(crate) fn reclaim_bytes(&mut self, bytes: usize) {
        for _ in 0..bytes.div_ceil(self.slab.stride).min(self.keys.len()) {
            if !self.evict() { break; }
        }
        self.target = self.target.min(self.keys.len());
    }

    fn evict(&mut self) -> bool {
        if let Some(i) = self.take_victim(false) {
            self.slab.release(i);
            self.free.push(i);
            true
        } else {
            false
        }
    }

    #[expect(clippy::fn_params_excessive_bools, reason = "selects whether pinned slots may be replaced")]
    fn take_victim(&mut self, allow_pinned: bool) -> Option<usize> {
        if self.keys.is_empty() { return None; }
        for _ in 0..self.slots.len().saturating_mul(2) {
            let i = self.hand;
            self.hand = (i + 1) % self.slots.len();
            if self.direct.leased(i) || (!allow_pinned && self.direct.is_pinned(i)) { continue; }
            let Some((key, touched)) = self.slots[i].as_mut() else { continue; };
            if std::mem::replace(touched, false) { continue; }
            self.keys.remove(key);
            self.slots[i] = None;
            self.slot_len[i] = 0;
            self.direct.release(i);
            count_metric("smart_ram_evictions", 1);
            return Some(i);
        }
        None
    }

    pub(crate) fn drop_exclusive(&mut self, key: Key) {
        let Some(&i) = self.keys.get(&key) else { return; };
        if self.direct.is_pinned(i) || self.direct.leased(i) {
            // Leave active DMA leases intact, but make pinned duplicates
            // first-in-line for replacement by hot rolling experts.
            if let Some((_, touched)) = self.slots[i].as_mut() {
                *touched = false;
            }
            return;
        }
        self.keys.remove(&key);
        self.slots[i] = None;
        self.slot_len[i] = 0;
        self.direct.release(i);
        self.slab.release(i);
        self.free.push(i);
    }

    pub(crate) fn promote_if_hot(&mut self, hot_slot: usize) {
        let hot_len = self.slot_len[hot_slot];
        if self.slots[hot_slot].is_none()
            || self.direct.is_direct(hot_slot)
            || hot_len == 0
            || hot_len > self.direct.max_len()
        {
            return;
        }
        if self.direct.has_free() {
            if self.direct.admit(hot_slot, self.slab.slice(hot_slot, hot_len), self.reserve) {
                self.slab.release(hot_slot);
            }
            return;
        }
        let n = self.slots.len();
        for _ in 0..n.saturating_mul(2) {
            let v = self.pin_hand;
            self.pin_hand = (v + 1) % n;
            if v == hot_slot || !self.direct.is_pinned(v) || self.direct.leased(v) {
                continue;
            }
            let Some((_, touched)) = self.slots[v].as_mut() else {
                continue;
            };
            if std::mem::replace(touched, false) {
                continue;
            }
            let vic_len = self.slot_len[v];
            let slab = &mut self.slab;
            #[cfg(unix)]
            let swapped = {
                // SAFETY: `hot_slot` and `v` are distinct slot indices; `slab.stride >= max(hot_len, vic_len)`.
                let base = slab.map.as_mut_ptr();
                let hot_ptr = unsafe { base.add(hot_slot * slab.stride) };
                let vic_ptr = unsafe { base.add(v * slab.stride) };
                let hot_slice = unsafe { std::slice::from_raw_parts(hot_ptr, hot_len) };
                let vic_slice = unsafe { std::slice::from_raw_parts_mut(vic_ptr, vic_len) };
                self.direct.swap_pin(hot_slot, hot_slice, v, vic_len, |pin_bytes| {
                    vic_slice[..pin_bytes.len()].copy_from_slice(pin_bytes);
                })
            };
            #[cfg(not(unix))]
            let swapped = {
                let hot_buf = slab.map[hot_slot].as_deref().expect("resident hot slot")[..hot_len].to_vec();
                self.direct.swap_pin(hot_slot, &hot_buf, v, vic_len, |pin_bytes| {
                    slab.map[v] = Some(pin_bytes.into());
                })
            };
            if swapped {
                // The hot bytes now live in the pinned slot; the old anonymous copy is dead in every tier.
                slab.release(hot_slot);
                count_metric("smart_pin_swaps", 1);
            }
            return;
        }
    }

    pub(crate) fn tier_rank(&self, key: Key) -> u8 {
        match self.keys.get(&key) {
            Some(&slot) if self.direct.is_direct(slot) => 0,
            Some(_) => 1,
            None => 2,
        }
    }

    pub(crate) fn copy_hit_deferred(&mut self, key: Key, dst: &mut [u8]) -> (bool, Option<usize>) {
        let Some(&i) = self.keys.get(&key) else { return (false, None); };
        if let Some(bytes) = self.direct.bytes(i, dst.len()) { dst.copy_from_slice(bytes); }
        else { self.slab.copy(i, dst); }
        let was_touched = std::mem::replace(&mut self.slots[i].as_mut().expect("resident slot").1, true);
        let promote = (was_touched && !self.direct.is_direct(i)).then_some(i);
        (true, promote)
    }

    #[cfg(test)]
    pub(crate) fn copy_hit(&mut self, key: Key, dst: &mut [u8]) -> bool {
        let (hit, promote) = self.copy_hit_deferred(key, dst);
        if let Some(i) = promote {
            self.promote_if_hot(i);
        }
        hit
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn direct_cap(&self) -> usize {
        self.direct.cap()
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn has_free_direct(&self) -> bool {
        self.direct.has_free()
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn can_pin_slot(&self, slot: usize) -> bool {
        self.slot_len
            .get(slot)
            .is_some_and(|&len| len > 0 && len <= self.direct.max_len())
    }

    pub(crate) fn admit(&mut self, key: Key, src: &[u8]) -> bool {
        self.admit_inner(key, src, PinPolicy::Allow)
    }

    /// Admit directly into the anonymous RAM slab without consuming a direct
    /// pinned slot (used during preload to distribute pinned slots evenly
    /// across all layers).
    #[cfg(feature = "cuda")]
    pub(crate) fn admit_slab_only(&mut self, key: Key, src: &[u8]) -> bool {
        self.admit_inner(key, src, PinPolicy::SlabOnly)
    }

    fn admit_inner(&mut self, key: Key, src: &[u8], pin: PinPolicy) -> bool {
        let allow_pin = matches!(pin, PinPolicy::Allow);
        let free_pin = allow_pin && self.direct.has_free();
        if (!free_pin && self.target == 0) || self.keys.contains_key(&key) { return false; }
        let full = self.keys.len() >= self.target;
        match self.tier {
            Some(MemoryTier::RamActive) => {}
            Some(MemoryTier::RamConstrained) if full || free_pin => {}
            _ if free_pin => {}
            _ => return false,
        }
        // Replacement reuses the resident pages; only pressure trimming discards them.
        let i = if full {
            let Some(i) = self.take_victim(true) else { return false; };
            i
        } else {
            self.free.pop().expect("free slot")
        };
        if allow_pin && self.direct.admit(i, src, self.reserve) { self.slab.release(i); }
        else { self.slab.write(i, src); }
        self.slots[i] = Some((key, false));
        self.slot_len[i] = src.len();
        self.keys.insert(key, i);
        count_metric("smart_ram_promotions", 1);
        true
    }

    pub(crate) fn can_preload(&self) -> bool {
        self.tier == Some(MemoryTier::RamActive) && self.keys.len() < self.target
    }

    pub(crate) fn admit_scan(&mut self, key: Key, src: &[u8]) -> bool {
        (self.can_preload() || self.direct.has_free()) && self.admit(key, src)
    }
}

#[derive(Clone, Copy)]
enum PinPolicy { Allow, #[cfg(feature = "cuda")] SlabOnly }


impl SmartMemory {
    #[cfg(all(test, not(feature = "cuda")))]
    fn configure_test_pins(&mut self, slots: usize) {
        self.direct.configure(slots, self.slab.stride);
    }

    pub(crate) fn resident(&self) -> usize { self.keys.len() }

    /// Bytes held in evictable anonymous `SmartMemory` slab slots (excludes
    /// direct-pinned slots already deducted from `MemAvailable`).
    pub(crate) fn reclaimable_bytes(&self) -> usize {
        self.keys
            .len()
            .saturating_sub(self.direct.resident_slots())
            .saturating_mul(self.slab.stride)
    }

    pub(crate) fn audit(&self, gpu: impl Iterator<Item = Key>) -> (usize, usize, usize, usize, usize, usize) {
        let (gpu, shared) = gpu.fold((0, 0), |(count, shared), key| {
            (count + 1, shared + usize::from(self.keys.contains_key(&key)))
        });
        let pinned = self.direct.free_slots();
        let payload = self.direct.resident_slots();
        (gpu, shared, self.keys.len(), self.target, pinned + payload, payload)
    }
}
#[cfg(test)]
mod tests;
