use super::{TensorEntry, Weights, Result, fill_block, ModelDir, Error};
use crate::qwen4::stash::{free_until, SessionStash};

/// Per-layer routed-expert tensors, cached for the demand fills.
#[derive(Debug)]
pub struct ExpertSources {
    pub(in crate::qwen4) exclusive_slots: usize,
    pub(super) smart: Option<std::sync::Mutex<crate::smart_mem::SmartMemory>>,
    pending_promote: std::sync::atomic::AtomicUsize,
    promote_ticks: std::sync::atomic::AtomicU64,
    pub(super) fill_threads: usize,
    pub(super) fill_pool: Option<std::sync::Mutex<crate::smart_mem::fill::CopyPool>>,
    pub(super) cold_pool: Option<std::sync::Mutex<super::cold::ColdPool>>,
    pub(in crate::qwen4) ssd_expert_reads: std::sync::atomic::AtomicU64,
    pub(super) preload_enabled: bool,
    pub(super) preloaded: Vec<Box<[u8]>>,
    pub(super) hot: Option<std::sync::Mutex<HotRamPool>>,
    /// `(layer * n_expert + expert)` -> the nine piece entries in slot order
    pub(super) pieces: Vec<[TensorEntry; PIECES]>,
    /// experts per layer
    pub(super) n_expert: usize,
}

pub(super) type ExpertKey = (u32, u32);

#[derive(Debug)]
pub(super) struct HotRamPool {
    cap_slots: usize,
    hand: usize,
    keys: std::collections::HashMap<ExpertKey, usize>,
    slots: Vec<(ExpertKey, bool, Box<[u8]>)>,
}

impl HotRamPool {
    fn new(cap_bytes: usize, slot_bytes: usize) -> Option<Self> {
        let cap_slots = cap_bytes.checked_div(slot_bytes)?;
        (cap_slots != 0).then(|| Self {
            cap_slots, hand: 0, keys: std::collections::HashMap::default(), slots: Vec::new(),
        })
    }

    pub(super) fn copy_hit(&mut self, key: ExpertKey, dst: &mut [u8]) -> bool {
        let Some(&id) = self.keys.get(&key) else { return false; };
        let (_, touched, image) = &mut self.slots[id];
        dst.copy_from_slice(image);
        *touched = true;
        true
    }

    pub(super) fn admit(&mut self, key: ExpertKey, src: &[u8]) {
        if let Some(&id) = self.keys.get(&key) {
            self.slots[id].1 = true;
            return;
        }
        let id = if self.slots.len() < self.cap_slots {
            let id = self.slots.len();
            self.slots.push((key, true, src.into()));
            id
        } else {
            loop {
                let id = self.hand;
                self.hand = (id + 1) % self.cap_slots;
                let (old, touched, image) = &mut self.slots[id];
                if std::mem::replace(touched, false) { continue; }
                self.keys.remove(old);
                *old = key;
                *touched = true;
                image.copy_from_slice(src);
                break id;
            }
        };
        self.keys.insert(key, id);
    }
}

pub(super) const MIB: usize = 1024 * 1024;

#[cfg(test)]
mod host_ram_tests {
    use super::*;

    #[test]
    fn cap_and_reserve_preserve_legacy_defaults() {
        assert_eq!(legacy_ram_cap(""), 0);
        assert_eq!(legacy_ram_cap("all"), 0);
        assert_eq!(legacy_ram_cap("2"), 2 * MIB);
        assert_eq!(preload_budget("2", 9 * MIB, 6 * MIB, MIB), 2 * MIB);
        assert_eq!(preload_budget("all", 9 * MIB, 6 * MIB, MIB), 5 * MIB);
        assert_eq!(preload_budget("all", 9 * MIB, MIB, 2 * MIB), 0);
    }

    #[test]
    fn partial_prefix_returns_exact_bytes_or_misses() {
        let sources = ExpertSources {
            exclusive_slots: 0,
            smart: None,
            pending_promote: std::sync::atomic::AtomicUsize::new(usize::MAX),
            promote_ticks: std::sync::atomic::AtomicU64::new(0),
            fill_threads: 1,
            fill_pool: None,
            cold_pool: None,
            ssd_expert_reads: std::sync::atomic::AtomicU64::new(0),
            preload_enabled: true,
            preloaded: vec![Box::new([1, 2]), Box::new([3, 4]), Box::new([5, 6])],
            hot: None,
            pieces: Vec::new(),
            n_expert: 2,
        };
        assert_eq!(sources.preloaded(0, 1), Some([3, 4].as_slice()));
        assert_eq!(sources.preloaded(1, 0), Some([5, 6].as_slice()));
        assert_eq!(sources.preloaded(1, 1), None);
        assert_eq!(sources.preloaded(0, 2), None);
    }
}

pub(super) fn legacy_ram_cap(value: &str) -> usize {
    value.parse::<usize>().ok().and_then(|mb| mb.checked_mul(MIB)).unwrap_or(0)
}

pub(super) fn preload_budget(value: &str, total_bytes: usize, available: usize, reserve: usize) -> usize {
    let cap = if value == "all" { total_bytes } else { legacy_ram_cap(value) };
    cap.min(available.saturating_sub(reserve))
}

pub(in crate::qwen4) fn mem_available() -> usize {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|text| {
            let line = text.lines().find_map(|line| line.strip_prefix("MemAvailable:"))?;
            line.split_whitespace().next()?.parse::<usize>().ok()
        })
        .unwrap_or(0)
        .saturating_mul(1024)
}

/// Host bytes that must stay available to other processes.
pub(in crate::qwen4) fn host_reserve() -> Result<usize> {
    let runtime = inkwell_core::runtime_config::RuntimeConfig::global()?;
    Ok(runtime.resources().host_ram_reserve_mib.saturating_mul(MIB))
}

impl ExpertSources {
    pub(in crate::qwen4) fn smart_enabled(&self) -> bool {
        self.smart.is_some()
    }

    pub(super) fn set_deferred_promote(&self, slot: usize) {
        // Throttle decode-time pin swaps to at most 1 per 16 layer visits to
        // prevent memcpy + page-fault + MADV_DONTNEED TLB-shootdown thrashing.
        if !self.promote_ticks.fetch_add(1, std::sync::atomic::Ordering::Relaxed).is_multiple_of(16) {
            return;
        }
        let _ = self.pending_promote.compare_exchange(
            usize::MAX,
            slot,
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    pub(in crate::qwen4) fn flush_deferred_promote(&self) {
        let Some(cache) = &self.smart else { return; };
        let slot = self.pending_promote.swap(usize::MAX, std::sync::atomic::Ordering::Relaxed);
        if slot == usize::MAX {
            return;
        }
        cache.lock().expect("smart cache poisoned").promote_if_hot(slot);
    }

    /// Sort `fills` by `SmartMemory` tier (0 = direct pinned, 1 = anon RAM, 2 = cold)
    /// and return how many leading fills are direct-pinned hits.
    pub(super) fn sort_fills_by_tier(&self, layer: u32, fills: &mut [(u32, u32, u32)]) -> usize {
        let Some(cache) = &self.smart else { return 0; };
        let guard = cache.lock().expect("smart cache poisoned");
        fills.sort_by_key(|&(_, expert, _)| guard.tier_rank((layer, expert)));
        fills.iter().take_while(|&&(_, expert, _)| guard.tier_rank((layer, expert)) == 0).count()
    }

    pub(in crate::qwen4) fn filter_direct_hits(&self, layer: u32, ids: &[u32]) -> Vec<u32> {
        let Some(cache) = &self.smart else { return Vec::new(); };
        let guard = cache.lock().expect("smart cache poisoned");
        let mut out = Vec::with_capacity(ids.len());
        let mut seen = [false; 256];
        for &e in ids {
            if let Some(flag) = seen.get_mut(e as usize) {
                if !*flag && guard.has_direct_hit((layer, e)) {
                    *flag = true;
                    out.push(e);
                }
            }
        }
        out
    }

    /// Issue one coalesced `MADV_WILLNEED` sweep for a layer's experts that
    /// are neither VRAM-resident nor cached in `SmartMemory`, overlapping OS
    /// readahead with GPU compute on the preceding layer.
    ///
    /// Skipped whenever `MemAvailable` is less than 2 GiB above the configured
    /// host RAM reserve so speculative page-cache faults never evict hot
    /// `SmartMemory` experts on constrained hosts.
    #[cfg(target_os = "linux")]
    pub(in crate::qwen4) fn lookahead_has_headroom(&self) -> bool {
        if self.smart.is_none() {
            return false;
        }
        let reserve = inkwell_core::runtime_config::RuntimeConfig::global()
            .map_or(3072 * MIB, |cfg| cfg.resources().host_ram_reserve_mib.saturating_mul(MIB));
        mem_available() >= reserve.saturating_add(2048 * MIB)
    }

    #[cfg(not(target_os = "linux"))]
    pub(in crate::qwen4) fn lookahead_has_headroom(&self) -> bool {
        false
    }

    #[cfg(target_os = "linux")]
    pub(in crate::qwen4) fn prefetch_layer_lookahead(
        &self, md: &ModelDir, pager: &inkwell_pager::Pager, layer: u32, n_expert: u32,
    ) {
        let Some(cache) = &self.smart else { return; };
        if !self.lookahead_has_headroom() {
            return;
        }
        let guard = cache.lock().expect("smart cache poisoned");
        md.prefetch_tensors((0..n_expert)
            .filter(|&e| !pager.is_resident(layer, e) && !guard.has_hit((layer, e)))
            .flat_map(|e| self.get(layer, e)));
    }

    #[cfg(not(target_os = "linux"))]
    pub(in crate::qwen4) fn prefetch_layer_lookahead(
        &self, _md: &ModelDir, _pager: &inkwell_pager::Pager, _layer: u32, _n_expert: u32,
    ) {}

    #[cfg(target_os = "linux")]
    pub(in crate::qwen4) fn configure_demand_reads(&self, w: &Weights) {
        if self.smart.is_some() {
            let shards: std::collections::BTreeSet<_> = self.pieces.iter().flatten()
                .map(|t| t.shard).collect();
            for shard in shards {
                let _ = w.dir.advise_shard(shard as usize, memmap2::Advice::Random);
            }
        }
    }

    pub(in crate::qwen4) fn sample_memory(&self, sample: crate::smart_mem::Sample) {
        if let Some(cache) = &self.smart {
            cache.lock().expect("smart cache poisoned").sample(sample);
        }
    }

    /// Free host RAM until `bytes` more fit above the reserve, dropping the
    /// stashed session before evicting any cached expert. Returns whether
    /// they fit.
    pub(in crate::qwen4) fn make_room(&self, bytes: usize, stash: &mut Option<SessionStash>) -> Result<bool> {
        let needed = host_reserve()?.saturating_add(bytes);
        Ok(free_until(needed, stash, mem_available, |deficit| {
            if let Some(cache) = &self.smart {
                cache.lock().expect("smart cache poisoned").reclaim_bytes(deficit);
            }
        }))
    }

    pub(in crate::qwen4) fn make_room_for_kv(&self, bytes: usize, stash: &mut Option<SessionStash>) -> Result<()> {
        if self.make_room(bytes, stash)? { return Ok(()); }
        Err(inkwell_core::Error::Invalid(format!(
            "cannot grow NVFP4 RAM KV by {} MiB while preserving the {} MiB host reserve",
            bytes.div_ceil(MIB), host_reserve()? / MIB,
        )))
    }

    pub(in crate::qwen4) fn preload_host_ram(&mut self, w: &Weights, pending_kv: usize) -> Result<()> {
        let slot = w.pager_layout().slot_bytes();
        if let Ok(value) = inkwell_core::runtime_config::startup_var("INKWELL_Q4_HOST_RAM_MB") {
            if let Some(mut cache) = crate::smart_mem::SmartMemory::new(&value, self.pieces.len(), slot) {
                cache.set_pending_kv_bytes(pending_kv);
                cache.configure_direct(inkwell_core::runtime_config::RuntimeConfig::global()?.qwen4().moe_policy.smart_pinned_mib);
                if inkwell_core::runtime_config::startup_var("INKWELL_Q4_HOST_RAM_PRELOAD").as_deref() == Ok("1") && cache.can_preload() {
                    self.preload_smart(w, &mut cache, &value)?;
                }
                self.fill_threads = inkwell_core::runtime_config::RuntimeConfig::global()?.qwen4().moe_policy.fill_threads;
                if self.fill_threads > 1 {
                    self.fill_pool = crate::smart_mem::fill::CopyPool::new(self.fill_threads)
                        .ok().map(std::sync::Mutex::new);
                    if self.fill_pool.is_none() { self.fill_threads = 1; }
                }
                if self.fill_threads > 1 {
                    self.cold_pool = super::cold::ColdPool::new(self.fill_threads)
                        .ok().map(std::sync::Mutex::new);
                }
                self.smart = Some(std::sync::Mutex::new(cache));
            }
            return Ok(());
        }
        if inkwell_core::runtime_config::startup_var_os("INKWELL_Q4_HOST_RAM_PRELOAD").as_deref() != Some(std::ffi::OsStr::new("1")) {
            self.enable_hot_pool(slot);
            return Ok(());
        }
        self.preload_enabled = true;
        let start = std::time::Instant::now();
        let total = self.pieces.len();
        let requested = inkwell_core::runtime_config::startup_var("INKWELL_Q4_HOST_RAM_MB").unwrap_or_default();
        let reserve = inkwell_core::runtime_config::startup_var("INKWELL_Q4_HOST_RAM_RESERVE_MB").ok()
            .and_then(|v| v.parse::<usize>().ok()).unwrap_or(2048).saturating_mul(MIB);
        let budget = preload_budget(&requested, total.saturating_mul(slot), mem_available(), reserve);
        for i in 0..total.min(budget.checked_div(slot).unwrap_or(0)) {
            if mem_available().saturating_sub(reserve) < slot.saturating_add(4096) { break; }
            let layer = u32::try_from(i / self.n_expert).expect("layer fits u32");
            let expert = u32::try_from(i % self.n_expert).expect("expert fits u32");
            let mut image = Vec::new();
            if image.try_reserve_exact(slot).is_err() || self.preloaded.try_reserve(1).is_err() {
                break;
            }
            image.resize(slot, 0);
            fill_block(&w.dir, self, &w.expert_geom[layer as usize], layer, expert, &mut image)?;
            self.preloaded.push(image.into_boxed_slice());
            for piece in &self.pieces[i] {
                w.dir.advise_dontneed_range(piece);
            }
        }
        if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.qwen4().telemetry_policy.memdbg) {
            let loaded = self.preloaded.len();
            eprintln!("host_ram_preload: slots={loaded}/{total} mib={} budget_mib={} elapsed={:.2}s",
                loaded * slot / MIB, budget / MIB, start.elapsed().as_secs_f64());
        }
        Ok(())
    }

    pub(super) fn preloaded(&self, layer: u32, expert: u32) -> Option<&[u8]> {
        if expert as usize >= self.n_expert {
            return None;
        }
        self.preloaded.get(layer as usize * self.n_expert + expert as usize).map(AsRef::as_ref)
    }

    pub(super) fn enable_hot_pool(&mut self, slot_bytes: usize) {
        let cap = legacy_ram_cap(&inkwell_core::runtime_config::startup_var("INKWELL_Q4_HOST_RAM_MB").unwrap_or_default());
        self.hot = HotRamPool::new(cap, slot_bytes).map(std::sync::Mutex::new);
    }
}

#[test]
pub(super) fn packed_host_pool_clock_and_cap() {
    assert!(HotRamPool::new(0, 4).is_none());
    assert!(HotRamPool::new(3, 4).is_none());
    let mut p = HotRamPool::new(9, 4).unwrap();
    p.admit((0, 3), &[0, 2, 4, 6]);
    p.admit((1, 3), &[1, 3, 5, 7]);
    p.admit((2, 3), &[8, 9, 10, 11]);
    let mut dst = [0; 4];
    assert!(!p.copy_hit((0, 3), &mut dst));
    assert!(p.copy_hit((1, 3), &mut dst));
    assert_eq!(dst, [1, 3, 5, 7]);
    p.admit((3, 3), &[12, 13, 14, 15]);
    assert!(!p.copy_hit((1, 3), &mut dst));
    assert!(p.copy_hit((3, 3), &mut dst));
    assert_eq!(dst, [12, 13, 14, 15]);
    assert_eq!(p.slots.len(), 2);
    assert_eq!(p.keys.len(), 2);
}

/// Slot piece order: gate trellis, up trellis, down trellis, then the
/// gate/up/down suh+svh pairs.
pub(super) const PIECES: usize = 9;

impl ExpertSources {
    /// Index every routed expert's nine tensors for `n_layer` layers.
    ///
    /// # Errors
    /// [`Error::Format`] when a piece tensor is missing.
    pub fn build(md: &ModelDir, n_layer: u32, n_expert: usize) -> Result<Self> {
        let mut pieces = Vec::with_capacity(n_layer as usize * n_expert);
        for l in 0..n_layer {
            for e in 0..n_expert {
                let base = format!("model.language_model.layers.{l}.mlp.experts.{e}");
                pieces.push(Self::one(md, &base)?);
            }
        }
        Ok(Self {
            exclusive_slots: 0,
            smart: None,
            pending_promote: std::sync::atomic::AtomicUsize::new(usize::MAX),
            promote_ticks: std::sync::atomic::AtomicU64::new(0),
            fill_threads: 1,
            fill_pool: None,
            cold_pool: None,
            ssd_expert_reads: std::sync::atomic::AtomicU64::new(0),
            preload_enabled: false,
            preloaded: Vec::new(),
            hot: None,
            pieces,
            n_expert,
        })
    }

    /// The MTP node's experts (its own prefix, one layer).
    ///
    /// # Errors
    /// [`Error::Format`] when a piece tensor is missing.
    pub fn build_mtp(md: &ModelDir, n_expert: usize) -> Result<Self> {
        let mut pieces = Vec::with_capacity(n_expert);
        for e in 0..n_expert {
            let base = format!("mtp.layers.0.mlp.experts.{e}");
            pieces.push(Self::one(md, &base)?);
        }
        Ok(Self {
            exclusive_slots: 0,
            smart: None,
            pending_promote: std::sync::atomic::AtomicUsize::new(usize::MAX),
            promote_ticks: std::sync::atomic::AtomicU64::new(0),
            fill_threads: 1,
            fill_pool: None,
            cold_pool: None,
            ssd_expert_reads: std::sync::atomic::AtomicU64::new(0),
            preload_enabled: false,
            preloaded: Vec::new(),
            hot: None,
            pieces,
            n_expert,
        })
    }

    fn one(md: &ModelDir, base: &str) -> Result<[TensorEntry; PIECES]> {
        let want = |s: &str| -> Result<TensorEntry> {
            md.tensor(s)
                .cloned()
                .ok_or_else(|| Error::Format(format!("missing tensor {s}")))
        };
        Ok([
            want(&format!("{base}.gate_proj.trellis"))?,
            want(&format!("{base}.up_proj.trellis"))?,
            want(&format!("{base}.down_proj.trellis"))?,
            want(&format!("{base}.gate_proj.suh"))?,
            want(&format!("{base}.gate_proj.svh"))?,
            want(&format!("{base}.up_proj.suh"))?,
            want(&format!("{base}.up_proj.svh"))?,
            want(&format!("{base}.down_proj.suh"))?,
            want(&format!("{base}.down_proj.svh"))?,
        ])
    }

    /// The nine piece entries of one expert.
    #[must_use]
    pub fn get(&self, layer: u32, expert: u32) -> &[TensorEntry; PIECES] {
        let at = layer as usize * self.n_expert + expert as usize;
        &self.pieces[at]
    }

    #[cfg(test)]
    pub(super) fn from_pieces_for_test(pieces: Vec<[TensorEntry; PIECES]>, n_expert: usize) -> Self {
        Self {
            exclusive_slots: 0,
            smart: None,
            pending_promote: std::sync::atomic::AtomicUsize::new(usize::MAX),
            promote_ticks: std::sync::atomic::AtomicU64::new(0),
            fill_threads: 1,
            fill_pool: None,
            cold_pool: None,
            ssd_expert_reads: std::sync::atomic::AtomicU64::new(0),
            preload_enabled: false,
            preloaded: Vec::new(),
            hot: None,
            pieces,
            n_expert,
        }
    }

    pub(in crate::qwen4) fn set_pending_kv_bytes(&self, bytes: usize) {
        if let Some(cache) = &self.smart {
            cache.lock().expect("smart cache poisoned").set_pending_kv_bytes(bytes);
        }
    }

    pub(in crate::qwen4) fn residency(&self) -> (usize, usize) {
        let count = self.smart.as_ref().map_or(0, |s| s.lock().expect("smart cache poisoned").resident());
        (count.saturating_add(self.preloaded.len()).min(self.pieces.len()), self.pieces.len())
    }

    pub(in crate::qwen4) fn log_residency(&self, pager: &inkwell_pager::Pager) {
        if let Some(cache) = &self.smart {
            let (gpu, shared, host, target, pool, pinned) =
                cache.lock().expect("smart cache poisoned").audit(pager.resident_keys());
            let unique = gpu + host - shared;
            let exclusive = pager.fixed_resident();
            eprintln!("moe_residency: union={unique}/{} gpu={gpu} exclusive={exclusive}/{} host={host} shared={shared} target={target} pool={pool} pinned={pinned} gpu_hits={} gpu_misses={}",
                self.pieces.len(), self.exclusive_slots, pager.hits, pager.misses);
    }
}
}
