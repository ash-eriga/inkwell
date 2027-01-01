use std::{collections::HashMap, time::{Duration, Instant}};
pub(crate) mod fill;
pub(crate) mod preload;
mod budget;
mod direct;
mod packed;
mod slab;
#[cfg(feature = "cuda")]
pub(crate) use direct::Lease as DirectLease;
use slab::SmartRamSlab;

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
pub(crate) struct SmartMemory {
    direct: direct::Direct,
    slab: SmartRamSlab,
    keys: HashMap<Key, usize>,
    slots: Vec<Option<(Key, bool)>>,
    slot_len: Vec<usize>,
    free: Vec<usize>,
    free_by_cap: HashMap<usize, Vec<usize>>,
    slab_bytes: usize,
    byte_cap: Option<usize>,
    target_bytes: usize,
    exclusive_mode: bool,
    /// Optional 1-bit-per-slot VRAM residency bitmap (packed mode only).
    /// Eviction always prefers VRAM-backed duplicates before non-VRAM experts.
    vram_bits: Option<Vec<u64>>,
    dup_hand: usize,
    hand: usize,
    pin_hand: usize,
    reserve: usize,
    pending_kv: usize,
    target: usize,
    tier: Option<MemoryTier>,
    last: Instant,
    last_warning: Option<Instant>,
}

fn parse_reserve() -> usize {
    inkwell_core::runtime_config::startup_var("INKWELL_Q4_HOST_RAM_RESERVE_MB").ok()
        .and_then(|s| s.parse::<usize>().ok()).unwrap_or(3072).saturating_mul(MIB)
}

impl SmartMemory {
    pub(crate) fn new(value: &str, total: usize, bytes: usize) -> Option<Self> {
        let reserve = parse_reserve();
        let max = match value {
            "auto" | "smart" | "all" => total,
            "off" => 0,
            n => n.parse::<usize>().ok()?.saturating_mul(MIB).checked_div(bytes)?.min(total),
        };
        if max == 0 { return None; }
        let mut cache = Self { direct: direct::Direct::default(), slab: SmartRamSlab::new(max, bytes)?, keys: HashMap::new(),
            slots: vec![None; max], slot_len: vec![0; max], free: (0..max).rev().collect(),
            free_by_cap: HashMap::new(),
            slab_bytes: 0, byte_cap: None, target_bytes: 0, exclusive_mode: false,
            vram_bits: None, dup_hand: 0, hand: 0, pin_hand: 0, reserve,
            pending_kv: 0, target: 0, tier: None, last: Instant::now(), last_warning: None };
        cache.sample(Sample::Immediate);
        Some(cache)
    }

    /// Create a tightly packed, exact page-aligned `SmartMemory` cache sized
    /// to each expert's actual byte length (eliminating max-stride waste).
    pub(crate) fn new_packed(value: &str, n_layers: usize, experts_per_layer: usize, sizes: &[usize]) -> Option<Self> {
        let reserve = parse_reserve();
        let byte_cap = match value {
            "auto" | "smart" | "all" => None,
            "off" => return None,
            n => {
                let cap = n.parse::<usize>().ok()?.saturating_mul(MIB);
                if cap == 0 { return None; }
                Some(cap)
            }
        };
        let slab = SmartRamSlab::new_packed(n_layers, experts_per_layer, sizes)?;
        let total = sizes.len();
        let mut free_by_cap: HashMap<usize, Vec<usize>> = HashMap::new();
        for i in (0..total).rev() {
            let cap = slab.cap(i);
            if cap > 0 { free_by_cap.entry(cap).or_default().push(i); }
        }
        let mut cache = Self { direct: direct::Direct::default(), slab, keys: HashMap::new(),
            slots: vec![None; total], slot_len: vec![0; total], free: Vec::new(), free_by_cap,
            slab_bytes: 0, byte_cap, target_bytes: 0, exclusive_mode: false,
            vram_bits: Some(vec![0u64; total.div_ceil(64)]), dup_hand: 0, hand: 0, pin_hand: 0, reserve,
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
        let severe = avail < self.reserve || psi >= 20.0;
        if self.slab.is_packed() {
            let level = if severe { packed::PressureLevel::Severe } else { packed::PressureLevel::Normal };
            self.update_packed(old_tier, avail, spare, psi, level);
            return;
        }
        let resident = self.keys.len();
        let direct_cap = self.direct.cap();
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
        self.log_tier_change(old_tier, tier, avail);
        self.target = target;
        self.target_bytes = target.saturating_mul(self.slab.stride);
        for _ in 0..resident.saturating_sub(target) {
            if !self.evict() { break; }
        }
        count_metric("smart_ram_slots", self.keys.len() as u64);
    }

    pub(crate) fn reclaim_bytes(&mut self, bytes: usize) {
        if self.slab.is_packed() {
            let start = self.slab_bytes;
            while start.saturating_sub(self.slab_bytes) < bytes {
                if !self.evict() { break; }
            }
            self.target_bytes = self.target_bytes.min(self.slab_bytes.saturating_add(self.direct_pool_bytes()));
            return;
        }
        for _ in 0..bytes.div_ceil(self.slab.stride).min(self.keys.len()) {
            if !self.evict() { break; }
        }
        self.target = self.target.min(self.keys.len());
    }

    fn evict(&mut self) -> bool {
        if let Some(i) = self.take_victim(false) {
            self.slab.release(i);
            self.return_free_slot(i);
            true
        } else {
            false
        }
    }

    #[expect(clippy::fn_params_excessive_bools, reason = "selects whether pinned slots may be replaced")]
    fn take_victim(&mut self, allow_pinned: bool) -> Option<usize> {
        if self.keys.is_empty() { return None; }
        let pin_mode = if allow_pinned { PinFilter::AllowPinned } else { PinFilter::UnpinnedOnly };
        if self.vram_bits.is_some() {
            if let Some(i) = self.take_victim_filtered(pin_mode, VictimFilter::VramDuplicate) {
                return Some(i);
            }
        }
        self.take_victim_filtered(pin_mode, VictimFilter::Any)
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
        self.slab_bytes = self.slab_bytes.saturating_sub(self.slab.cap(i));
        self.return_free_slot(i);
    }

    pub(crate) fn promote_if_hot(&mut self, hot_slot: usize) {
        self.promote_if_hot_excl(hot_slot, |_| false);
    }

    /// Like [`Self::promote_if_hot`], but drops any pinned victim already
    /// resident in VRAM instead of writing its duplicate back into the slab.
    pub(crate) fn promote_if_hot_excl(&mut self, hot_slot: usize, is_vram_resident: impl Fn(Key) -> bool) {
        let hot_len = self.slot_len[hot_slot];
        if self.slots[hot_slot].is_none() || self.direct.is_direct(hot_slot) || hot_len == 0 || hot_len > self.direct.max_len() {
            return;
        }
        if self.direct.has_free() {
            if self.direct.admit(hot_slot, self.slab.slice(hot_slot, hot_len), self.reserve) {
                self.slab.release(hot_slot);
                self.slab_bytes = self.slab_bytes.saturating_sub(self.slab.cap(hot_slot));
            }
            return;
        }
        let n = self.slots.len();
        for _ in 0..n.saturating_mul(2) {
            let v = self.pin_hand;
            self.pin_hand = (v + 1) % n;
            if v == hot_slot || !self.direct.is_pinned(v) || self.direct.leased(v) { continue; }
            let Some((vic_key, touched)) = self.slots[v].as_mut() else { continue; };
            if std::mem::replace(touched, false) { continue; }
            let vic_key = *vic_key;
            if is_vram_resident(vic_key) {
                if self.direct.replace_pin(hot_slot, self.slab.slice(hot_slot, hot_len), v) {
                    self.keys.remove(&vic_key);
                    self.slots[v] = None;
                    self.slot_len[v] = 0;
                    self.return_free_slot(v);
                    self.slab.release(hot_slot);
                    self.slab_bytes = self.slab_bytes.saturating_sub(self.slab.cap(hot_slot));
                    count_metric("smart_pin_swaps", 1);
                }
                return;
            }
            let vic_len = self.slot_len[v];
            let slab = &mut self.slab;
            #[cfg(unix)]
            let swapped = slab.with_pair_mut(hot_slot, hot_len, v, vic_len, |hot_slice, vic_slice| {
                self.direct.swap_pin(hot_slot, hot_slice, v, vic_len, |pin_bytes| {
                    vic_slice[..pin_bytes.len()].copy_from_slice(pin_bytes);
                })
            });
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
                self.slab_bytes = self.slab_bytes.saturating_sub(slab.cap(hot_slot)).saturating_add(slab.cap(v));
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
        if self.slab.is_packed() {
            return self.admit_packed(key, src, pin);
        }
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
        if allow_pin && self.direct.admit(i, src, self.reserve) {
            self.slab.release(i);
        } else {
            self.slab.write(i, src);
            self.slab_bytes = self.slab_bytes.saturating_add(self.slab.cap(i));
        }
        self.slots[i] = Some((key, false));
        self.slot_len[i] = src.len();
        self.keys.insert(key, i);
        count_metric("smart_ram_promotions", 1);
        true
    }

    pub(crate) fn can_preload(&self) -> bool {
        if self.tier != Some(MemoryTier::RamActive) { return false; }
        if self.slab.is_packed() {
            self.slab_bytes.saturating_add(self.direct_pool_bytes()) < self.target_bytes
        } else {
            self.keys.len() < self.target
        }
    }

    pub(crate) fn admit_scan(&mut self, key: Key, src: &[u8]) -> bool {
        (self.can_preload() || self.direct.has_free()) && self.admit(key, src)
    }
}

#[derive(Clone, Copy)]
enum PinPolicy { Allow, #[cfg(feature = "cuda")] SlabOnly }

#[derive(Clone, Copy, PartialEq, Eq)]
enum PinFilter { UnpinnedOnly, AllowPinned }

#[derive(Clone, Copy, PartialEq, Eq)]
enum VictimFilter { VramDuplicate, Any }


impl SmartMemory {
    #[cfg(all(test, not(feature = "cuda")))]
    fn configure_test_pins(&mut self, slots: usize) {
        self.direct.configure(slots, self.slab.max_stride());
    }

    pub(crate) fn resident(&self) -> usize { self.keys.len() }

    /// Bytes held in evictable anonymous `SmartMemory` slab slots (excludes
    /// direct-pinned slots already deducted from `MemAvailable`).
    pub(crate) fn reclaimable_bytes(&self) -> usize {
        self.slab_bytes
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
