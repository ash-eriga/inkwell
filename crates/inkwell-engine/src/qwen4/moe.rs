//! Routed-expert dispatch: the host LFU pager over per-layer VRAM banks,
//! demand fills through pinned staging, and the per-expert EXL3 decode chain
//! (`had_in -> gemv -> had_out -> swiglu -> had_in -> gemv -> had_out`).
//!
//! The pager (inkwell-pager) is the single source of truth for slot
//! ownership; the fused `inkwell_exl3_moe_experts` kernel later replaces the
//! per-expert chain at this one call site (`experts_forward`), with the
//! descriptor table built host-side from the same slot math.

use inkwell_core::{Error, Result};
use inkwell_cuda::arena::{DeviceSlice, PinnedBlock, PinnedRing};
use inkwell_cuda::exl3;
use inkwell_cuda::qwen4 as k;
use inkwell_cuda::stream::{CudaEvent, CudaStream};
use inkwell_cuda::sys;
use inkwell_pager::Pager;
use inkwell_st::{ModelDir, TensorEntry};

use super::dp::Dp;
use super::profile;
use super::state::{nky_of, Scratch};
use super::weights::{ExpertGeom, Weights};

/// Per-layer routed-expert tensors, cached for the demand fills.
#[derive(Debug)]
pub struct ExpertSources {
    smart: Option<std::sync::Mutex<crate::smart_mem::SmartMemory>>,
    preload_enabled: bool,
    preloaded: Vec<Box<[u8]>>,
    hot: Option<std::sync::Mutex<HotRamPool>>,
    /// `(layer * n_expert + expert)` -> the nine piece entries in slot order
    pieces: Vec<[TensorEntry; PIECES]>,
    /// experts per layer
    n_expert: usize,
}

type ExpertKey = (u32, u32);

#[derive(Debug)]
struct HotRamPool {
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

    fn copy_hit(&mut self, key: ExpertKey, dst: &mut [u8]) -> bool {
        let Some(&id) = self.keys.get(&key) else { return false; };
        let (_, touched, image) = &mut self.slots[id];
        dst.copy_from_slice(image);
        *touched = true;
        true
    }

    fn admit(&mut self, key: ExpertKey, src: &[u8]) {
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

const MIB: usize = 1024 * 1024;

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
            smart: None,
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

fn legacy_ram_cap(value: &str) -> usize {
    value.parse::<usize>().ok().and_then(|mb| mb.checked_mul(MIB)).unwrap_or(0)
}

fn preload_budget(value: &str, total_bytes: usize, available: usize, reserve: usize) -> usize {
    let cap = if value == "all" { total_bytes } else { legacy_ram_cap(value) };
    cap.min(available.saturating_sub(reserve))
}

pub(super) fn mem_available() -> usize {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|text| {
            let line = text.lines().find_map(|line| line.strip_prefix("MemAvailable:"))?;
            line.split_whitespace().next()?.parse::<usize>().ok()
        })
        .unwrap_or(0)
        .saturating_mul(1024)
}

impl ExpertSources {
    pub(super) fn sample_memory(&self, sample: crate::smart_mem::Sample) {
        if let Some(cache) = &self.smart {
            cache.lock().expect("smart cache poisoned").sample(sample);
        }
    }

    pub(super) fn preload_host_ram(&mut self, w: &Weights) -> Result<()> {
        let slot = w.pager_layout().slot_bytes();
        if let Ok(value) = inkwell_core::runtime_config::startup_var("INKWELL_Q4_HOST_RAM_MB") {
            if let Some(mut cache) = crate::smart_mem::SmartMemory::new(&value, self.pieces.len(), slot) {
                if inkwell_core::runtime_config::startup_var("INKWELL_Q4_HOST_RAM_PRELOAD").as_deref() == Ok("1") && cache.can_preload() {
                    let mut image = vec![0; slot];
                    for i in 0..self.pieces.len() {
                        cache.sample(crate::smart_mem::Sample::Throttled);
                        if value == "all" && !cache.can_preload() {
                            cache.sample(crate::smart_mem::Sample::Immediate);
                        }
                        if !cache.can_preload() { break; }
                        let l = u32::try_from(i / self.n_expert).expect("layer index");
                        let e = u32::try_from(i % self.n_expert).expect("expert index");
                        image.fill(0);
                        fill_block(&w.dir, self, &w.expert_geom[l as usize], l, e, &mut image)?;
                        cache.admit((l, e), &image);
                        for piece in self.get(l, e) { w.dir.advise_dontneed_range(piece); }
                    }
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

    fn preloaded(&self, layer: u32, expert: u32) -> Option<&[u8]> {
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
fn packed_host_pool_clock_and_cap() {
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
const PIECES: usize = 9;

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
            smart: None,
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
            smart: None,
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
}

/// The host-resolved router draws one `experts_forward` runs against.
#[derive(Debug)]
pub struct Route {
    /// the deduped expert ids in draw order
    pub ids: Vec<u32>,
    /// the pager slot per draw
    pub slots: Vec<u32>,
    /// `(layer, expert, slot)` misses to stage
    pub fills: Vec<(u32, u32, u32)>,
}

/// The router's draws to the host: one D2H sync plus the pager's slot
/// resolution. Called before the layer's shared-expert enqueue so the miss
/// staging in [`experts_forward`] overlaps that compute instead of running
/// after it.
///
/// # Errors
/// [`Error::Invalid`] for a negative expert id.
pub fn route_ids(
    pager: &mut Pager,
    layer: u32,
    ids_dev: &DeviceSlice,
    rows: usize,
    n_use: usize,
    ring: &mut PinnedRing,
    compute: &CudaStream,
) -> Result<Route> {
    // 1. ids to host (one tiny sync on the route kernels alone).
    let ids_h = d2h_i32(ids_dev, rows * n_use, ring, compute)?;
    profile::mark("moe_ids_d2h", compute)?;
    let mut ids_u32 = Vec::with_capacity(ids_h.len());
    for v in ids_h {
        ids_u32.push(u32::try_from(v).map_err(|_| Error::Invalid("expert id < 0".to_owned()))?);
    }
    let mut slots = Vec::with_capacity(ids_u32.len());
    pager.resolve_into(layer, &ids_u32, &mut slots);
    let mut fills: Vec<(u32, u32, u32)> = Vec::new();
    pager.drain_fills(&mut fills);
    profile::count("moe_fills", fills.len() as u64);
    profile::mark("moe_pager", compute)?;
    Ok(Route {
        ids: ids_u32,
        slots,
        fills,
    })
}

/// The routed half of one `MoE` layer for `rows` tokens.
///
/// `route` is the pre-resolved router output ([`route_ids`]); the misses are
/// staged and copied into the bank on the `h2d` stream, and the decode chain
/// runs off the bank's device addresses into `dn`
/// (`rows * n_use * n_embd`, unweighted; the caller combines). The chain is
/// ordered against the copies by a `h2d` event the compute stream waits on,
/// so the host never blocks on the transfers — the staged pinned blocks
/// stay live until the next compute-stream sync rewinds the ring, which
/// every caller reaches only after the event wait is enqueued.
///
/// # Errors
/// [`Error::Format`] when a staged piece overflows its slot, [`Error::Cuda`]
/// on a copy failure.
#[expect(
    clippy::too_many_arguments,
    reason = "the engine context (weights, pager, bank, sources) is one coherent bundle"
)]
pub fn experts_forward(
    route: &Route,
    sources: &ExpertSources,
    w: &Weights,
    bank: &DeviceSlice,
    layer: u32,
    geom: &ExpertGeom,
    x: &DeviceSlice,
    dn: &DeviceSlice,
    rows: usize,
    n_use: usize,
    ring: &mut PinnedRing,
    h2d: &CudaStream,
    compute: &CudaStream,
    ev: &CudaEvent,
    scratch: &Scratch,
    dp: Option<&Dp>,
) -> Result<()> {
    let slots = &route.slots;
    let fills = &route.fills;
    let slot_bytes = geom.total;
    let fused = fused_supported(geom)
        && !*NO_FUSED.get_or_init(|| inkwell_core::runtime_config::startup_var("INKWELL_Q4_NOFUSED").is_ok());
    if fused {
        run_fused(
            w, sources, bank, layer, geom, route, x, dn, rows, n_use, ring, h2d, compute, ev,
            scratch, dp,
        )?;
        profile::mark("moe_chain", compute)?;
        return Ok(());
    }
    // Fallback for rates the fused kernels don't ship: hits decode right
    // away (their kernels queue behind this layer's glue and run while the
    // host stages the misses below); miss items wait for the fill sync.
    let mut item_is_fill = vec![false; slots.len()];
    for (_, _, slot) in fills {
        for (i, s) in slots.iter().enumerate() {
            if *s == *slot {
                item_is_fill[i] = true;
            }
        }
    }
    let run_chain = |want_fill: bool,
                     slots: &[u32],
                     dn: &DeviceSlice,
                     x: &DeviceSlice,
                     scratch: &Scratch,
                     compute: &CudaStream|
     -> Result<()> {
        for r in 0..rows {
            let xr = x.range(r * k::N_EMBD * 4, k::N_EMBD * 4);
            let xh = scratch.all("xh").range(r * 4096 * 4, 4096 * 4);
            let xd = scratch.all("xd").range(r * 512 * 4, 512 * 4);
            let gu = scratch.all("r_gu").range(r * 1024 * 4, 1024 * 4);
            let act = scratch.all("r_act").range(r * 512 * 4, 512 * 4);
            let t1 = scratch.all("t1").range(r * 1024 * 4, 1024 * 4);
            let t2 = scratch.all("t2").range(r * 4096 * 4, 4096 * 4);
            let dn_r = dn.range(r * n_use * k::N_EMBD * 4, n_use * k::N_EMBD * 4);
            for s in 0..n_use {
                let i = r * n_use + s;
                if item_is_fill[i] != want_fill {
                    continue;
                }
                let slot = slots[i] as usize;
                let base = slot * slot_bytes;
                if base + slot_bytes > bank.len() {
                    return Err(Error::Invalid(format!(
                        "slot {slot} (base {base}) past bank {} (slot_bytes {slot_bytes}, layer {layer})",
                        bank.len()
                    )));
                }
                let dn_s = dn_r.range(s * k::N_EMBD * 4, k::N_EMBD * 4);
                expert_chain(
                    bank, base, geom, &xr, &xh, &xd, &gu, &act, &t1, &t2, &dn_s, compute,
                )?;
            }
        }
        Ok(())
    };
    // hits first (their banks are already resident)
    run_chain(false, slots, dn, x, scratch, compute)?;
    profile::mark("moe_hits", compute)?;
    // 3. stage + copy the misses (pinned -> bank, async on the h2d stream,
    // host copies in parallel).
    stage_fills(
        w, sources, bank, slot_bytes, geom, layer, fills, ring, h2d, dp,
    )?;
    // The bank writes land on the h2d stream; the event the compute stream
    // waits on orders them before the miss decodes below read the bank, and
    // bounds the staged pinned blocks before the ring rewinds. The host
    // moves on immediately: the copy tail overlaps the hit chains still
    // running on the compute stream.
    if !fills.is_empty() {
        ev.record(h2d)?;
        compute.wait_event(ev)?;
    }
    profile::mark("moe_fill", compute)?;
    // 4. the miss items, off the filled slots.
    run_chain(true, slots, dn, x, scratch, compute)?;
    profile::mark("moe_chain", compute)?;
    Ok(())
}

/// Debug kill-switch: `INKWELL_Q4_NOFUSED=1` forces the per-expert chain.
static NO_FUSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// The fused kernels ship the trunk tiers' rates and need the chain shapes
/// the fused smem staging holds: gate/up `n <= 512` (one output row), down
/// `k <= 512` (one activation row) and every width a 128 multiple (the
/// butterfly block).
fn fused_supported(geom: &ExpertGeom) -> bool {
    let (g, u, d) = (&geom.gate, &geom.up, &geom.down);
    let rate_ok = |r: &inkwell_cuda::exl3::Rate| !r.halfk && (2..=4).contains(&r.ka);
    let mult128 = |v: usize| v.is_multiple_of(128);
    let mult256 = |v: usize| v.is_multiple_of(256); // even 128-block count: the in-block butterflies run two halves in lockstep
    rate_ok(&g.rate)
        && rate_ok(&u.rate)
        && rate_ok(&d.rate)
        && g.k == u.k
        && g.n == u.n
        && mult256(g.k)
        && mult128(g.n)
        && g.n <= 512
        && d.k == g.n
        && d.k <= 512
        && mult256(d.k)
        && mult128(d.n)
}

/// The fused routed-expert path: dedupe the batch's draws into items
/// (unique experts, all their rows), group the items by row count, stage
/// the misses and the item descriptors on the h2d stream, then run the
/// whole routed half in three launches per row-count group (gate/up,
/// swiglu, down).
/// The kernels' max rows per item (NP template arms 1..=4).
const NP_MAX: usize = 4;

#[expect(
    clippy::too_many_arguments,
    reason = "the engine context (weights, pager, bank, sources) is one coherent bundle"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one coherent staging + launch sequence; splitting it scatters the invariants"
)]
#[allow(clippy::similar_names, reason = "islot/ipairs/inp are one descriptor triple")]
#[expect(
    clippy::many_single_char_names,
    reason = "the engine context bundle's conventional short bindings"
)]
fn run_fused(
    w: &Weights,
    sources: &ExpertSources,
    bank: &DeviceSlice,
    layer: u32,
    geom: &ExpertGeom,
    route: &Route,
    x: &DeviceSlice,
    dn: &DeviceSlice,
    rows: usize,
    n_use: usize,
    ring: &mut PinnedRing,
    h2d: &CudaStream,
    compute: &CudaStream,
    ev: &CudaEvent,
    scratch: &Scratch,
    dp: Option<&Dp>,
) -> Result<()> {
    let ids_u32 = &route.ids;
    let slots = &route.slots;
    let fills = &route.fills;
    let slot_bytes = geom.total;
    // items: unique experts in draw order; pair ids are r*n_use + s (the
    // row-major layout of the dn/act/gu planes). An expert drawn by more
    // than NP_MAX rows splits into several <=NP_MAX-pair items (same slot,
    // disjoint pairs) so every launch's NP covers all its rows.
    let panel_min = (rows > NP_MAX).then(|| {
        inkwell_core::runtime_config::startup_var("INKWELL_Q4_MOE_PANEL_MIN").ok()
            .and_then(|v| v.parse::<usize>().ok()).filter(|&v| v >= 16)
    }).flatten();
    let gu = scratch.all("moe_gu");
    let xh = scratch.all("moe_xh");
    let raw = scratch.all("moe_act");
    let desc = scratch.all("moe_ipairs");
    let cap = grouped_cap_for::<16>(xh.len(), gu.len(), raw.len(), desc.len());
    let grouped_range = (cap != 0 && exl3::pf_dp4a_enabled()
        && inkwell_core::runtime_config::startup_var("INKWELL_Q4_MOE_NARROW_DP4A").as_deref() == Ok("1")
        && [(geom.gate.k, geom.gate.n), (geom.up.k, geom.up.n), (geom.down.k, geom.down.n)]
            == [(2048, 512), (2048, 512), (512, 2048)]
        && exl3::grouped_supported()).then(|| {
            let setting = |key, default| inkwell_core::runtime_config::startup_var(key).ok()
                .and_then(|v| v.parse::<usize>().ok()).unwrap_or(default);
            let min = setting("INKWELL_Q4_MOE_NARROW_MIN", 2).clamp(1, 15);
            let max = setting("INKWELL_Q4_MOE_NARROW_MAX", 15).clamp(min, 63);
            (min, max)
        });
    let wide_cap = grouped_cap_for::<64>(xh.len(), gu.len(), raw.len(), desc.len());
    let wide_max = (wide_cap != 0 && exl3::pf_dp4a_enabled()
        && inkwell_core::runtime_config::startup_var("INKWELL_Q4_MOE_WIDE_GROUPED").as_deref() == Ok("1")
        && [(geom.gate.k, geom.gate.n), (geom.up.k, geom.up.n), (geom.down.k, geom.down.n)]
            == [(2048, 512), (2048, 512), (512, 2048)]
        && exl3::grouped_supported()).then(|| inkwell_core::runtime_config::startup_var("INKWELL_Q4_MOE_WIDE_GROUPED_MAX")
            .ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(128).clamp(32, 128));
    let mut wide = Vec::<(u32, Vec<i32>)>::new();
    let mut grouped = Vec::<(u32, Vec<i32>)>::new();
    let mut panels = Vec::<(u32, Vec<i32>)>::new();
    let mut counts = [0usize; k::N_EXPERT];
    if panel_min.is_some() || grouped_range.is_some() || wide_max.is_some() {
        for &id in ids_u32 {
            counts[id as usize] += 1;
        }
    }
    let mut items: Vec<(u32, u32, Vec<i32>)> = Vec::new();
    for (i, e) in ids_u32.iter().enumerate() {
        let r = i / n_use;
        let s = i % n_use;
        #[expect(clippy::cast_possible_truncation, reason = "pair ids fit i32")]
        #[expect(clippy::cast_possible_wrap, reason = "pair ids fit i32")]
        let pair = (r * n_use + s) as i32;
        let count = counts[*e as usize];
        let target = if let Some(max) = wide_max.filter(|_| count >= 16) {
            if count <= max { Some(&mut wide) } else { Some(&mut panels) }
        } else if let Some((min, max)) = grouped_range {
            if count > max { Some(&mut panels) }
            else if count >= min { Some(&mut grouped) }
            else { None }
        } else if panel_min.is_some_and(|min| count >= min) {
            Some(&mut panels)
        } else {
            None
        };
        if let Some(target) = target {
            match target.iter_mut().find(|(slot, _)| *slot == slots[i]) {
                Some((_, pairs)) => pairs.push(pair),
                None => target.push((slots[i], vec![pair])),
            }
            continue;
        }
        match items.iter_mut().find(|(ie, _, ps)| *ie == *e && ps.len() < NP_MAX) {
            Some((_, _, ps)) => ps.push(pair),
            None => items.push((*e, slots[i], vec![pair])),
        }
    }
    // group items by row count; every launch's NP matches exactly
    let mut groups: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for (idx, (_, _, pairs)) in items.iter().enumerate() {
        groups[pairs.len() - 1].push(idx);
    }
    // stage the misses on the h2d stream (parallel host copies)
    stage_fills(
        w, sources, bank, slot_bytes, geom, layer, fills, ring, h2d, dp,
    )?;
    // item descriptors: per group, compacted [slot | pairs | np] arrays at
    // group bases inside the descriptor planes; one pinned upload, three
    // async copies, covered by the fill sync below.
    let n_items: usize = items.len();
    let islot = scratch.all("moe_islot");
    let ipairs = scratch.all("moe_ipairs");
    let inp = scratch.all("moe_inp");
    let mut group_spans: Vec<(usize, usize)> = Vec::new();
    // one pinned upload, laid out per group as [slot | pairs | np | seg];
    // the plane destinations follow the same order.
    let mut blob: Vec<u8> = Vec::new();
    let mut items_so_far = 0usize;
    for (npg, group) in groups.iter().enumerate() {
        let np = npg + 1;
        if group.is_empty() {
            continue;
        }
        group_spans.push((group.len(), np));
        let seg_base = items_so_far;
        items_so_far += group.len();
        for &idx in group {
            #[expect(clippy::cast_possible_wrap, reason = "slots fit i32")]
            blob.extend_from_slice(&(items[idx].1 as i32).to_le_bytes());
        }
        // pairs: 4 slots per item (the kernel indexes item*4), -1 pad
        for &idx in group {
            for p in &items[idx].2 {
                blob.extend_from_slice(&p.to_le_bytes());
            }
            for _ in items[idx].2.len()..4 {
                blob.extend_from_slice(&(-1i32).to_le_bytes());
            }
        }
        for _ in group {
            #[expect(clippy::cast_possible_truncation, reason = "np <= 4")]
            #[expect(clippy::cast_possible_wrap, reason = "np <= 4")]
            blob.extend_from_slice(&(np as i32).to_le_bytes());
        }
        // the launch's [segment base, count] pair (the kernel maps its
        // block index through it)
        #[expect(clippy::cast_possible_truncation, reason = "item count <= 32")]
        #[expect(clippy::cast_possible_wrap, reason = "item count <= 32")]
        blob.extend_from_slice(&(seg_base as i32).to_le_bytes());
        #[expect(clippy::cast_possible_truncation, reason = "group size <= 32")]
        #[expect(clippy::cast_possible_wrap, reason = "group size <= 32")]
        blob.extend_from_slice(&(group.len() as i32).to_le_bytes());
    }
    // upload the blob through the pinned ring, then the four plane copies
    let seg = scratch.all("moe_seg");
    if !blob.is_empty() {
        let mut block = ring.alloc(blob.len())?;
        block.as_mut_slice()[..blob.len()].copy_from_slice(&blob);
        let mut at = 0usize;
        let mut islot_at = 0usize;
        let mut pairs_at = 0usize;
        let mut inp_at = 0usize;
        for (n_g, np) in group_spans.iter().map(|(n, np)| (*n, *np)) {
            let n_i32 = n_g * 4;
            let pairs_i32 = n_g * 4 * 4; // 4 pair slots per item
            // SAFETY: the descriptor planes are live device buffers sized
            // rows*n_use (x4 for pairs); the pinned block outlives the
            // copies until the sync below.
            unsafe {
                sys::memcpy_async(
                    islot.range(islot_at, n_i32).as_ptr().cast(),
                    block.ptr().add(at).cast(),
                    n_i32,
                    sys::MEMCPY_H2D,
                    h2d.raw(),
                )?;
                at += n_i32;
                sys::memcpy_async(
                    ipairs.range(pairs_at, pairs_i32).as_ptr().cast(),
                    block.ptr().add(at).cast(),
                    pairs_i32,
                    sys::MEMCPY_H2D,
                    h2d.raw(),
                )?;
                at += pairs_i32;
                sys::memcpy_async(
                    inp.range(inp_at, n_i32).as_ptr().cast(),
                    block.ptr().add(at).cast(),
                    n_i32,
                    sys::MEMCPY_H2D,
                    h2d.raw(),
                )?;
                at += n_i32;
                // the seg pair lands at its class slot: the kernels index
                // `seg` by their template np
                sys::memcpy_async(
                    seg.range((np - 1) * 8, 8).as_ptr().cast(),
                    block.ptr().add(at).cast(),
                    8,
                    sys::MEMCPY_H2D,
                    h2d.raw(),
                )?;
                at += 8;
            }
            islot_at += n_i32;
            pairs_at += pairs_i32;
            inp_at += n_i32;
        }
    }
    // The bank writes and the descriptor copies land on the h2d stream; the
    // event the compute stream waits on orders them before the fused
    // launches read the bank, and bounds the staged pinned blocks before
    // the ring rewinds. The host does not wait for the copies: it proceeds
    // to enqueue the launches, and the copy tail overlaps the shared-expert
    // compute ahead of them on the compute stream.
    if !fills.is_empty() || !blob.is_empty() {
        ev.record(h2d)?;
        compute.wait_event(ev)?;
    }
    profile::mark("moe_fill", compute)?;

    let _ = n_items;
    let gu = scratch.all("moe_gu");
    let xh = scratch.all("moe_xh");
    let act = scratch.all("moe_act");
    let (g, u, d) = (&geom.gate, &geom.up, &geom.down);
    let gu_offs = [
        g.trel_off, g.suh_off, g.svh_off, u.trel_off, u.suh_off, u.svh_off,
    ];
    let d_offs = [d.trel_off, d.suh_off, d.svh_off];
    // per row-count group: gate/up (both projections, decode amortized over
    // the group's rows), then one swiglu over every pair, then down.
    let mut launched = false;
    // the kernels index the descriptor planes absolutely (item = seg base +
    // block) and read their class's seg pair from the full plane
    for (n_g, np) in group_spans.iter().map(|(n, np)| (*n, *np)) {
        let _ = np;
        k::moe_gate_up(
            bank,
            slot_bytes,
            &islot,
            &ipairs,
            &inp,
            &seg,
            np,
            x,
            &gu,
            &xh,
            n_g,
            rows,
            n_use,
            g.k,
            g.n,
            g.rate,
            gu_offs,
            compute,
        )?;
        launched = true;
    }
    if launched {
        exl3::swiglu_pair(&act, &gu, rows * n_use, g.n, compute)?;
    }
    for (n_g, np) in group_spans.iter().map(|(n, np)| (*n, *np)) {
        k::moe_down(
            bank,
            slot_bytes,
            &islot,
            &ipairs,
            &inp,
            &seg,
            np,
            &act,
            dn,
            n_g,
            rows,
            n_use,
            d.k,
            d.n,
            d.rate,
            d_offs,
            compute,
        )?;

    }
    if !grouped.is_empty() || !wide.is_empty() {
        let proj = |p: &super::weights::ProjGeom| exl3::GroupedProj {
            trel: p.trel_off, suh: p.suh_off, svh: p.svh_off,
            ka: i32::from(p.rate.ka), hk: i32::from(p.rate.halfk),
        };
        let spec = exl3::GroupedGeom {
            proj: [proj(g), proj(u), proj(d)], slot_bytes,
        };
        if !grouped.is_empty() {
            grouped_batches::<16>(&grouped, cap, &spec, bank, x, dn, &xh, &gu, &raw, &desc, n_use, ring, compute)?;
        }
        if !wide.is_empty() {
            grouped_batches::<64>(&wide, wide_cap, &spec, bank, x, dn, &xh, &gu, &raw, &desc, n_use, ring, compute)?;
        }
    }
    for (slot, pairs) in panels {
        run_panel(bank, slot as usize, geom, x, dn, n_use, &pairs, scratch, ring, compute)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn grouped_batches<const R: usize>(
    groups: &[(u32, Vec<i32>)], cap: usize, spec: &exl3::GroupedGeom,
    bank: &DeviceSlice, x: &DeviceSlice, dn: &DeviceSlice, xh: &DeviceSlice,
    gu: &DeviceSlice, raw: &DeviceSlice, desc: &DeviceSlice, n_use: usize,
    ring: &mut PinnedRing, compute: &CudaStream,
) -> Result<()> {
    let tiles: Vec<_> = groups.iter().flat_map(|(slot, pairs)| {
        pairs.chunks(R).map(|part| grouped_desc_for::<R>(*slot, part))
    }).collect();
    for batch in tiles.chunks(cap) {
        let bytes = batch.len() * (R + 2) * 4;
        let mut host = ring.alloc(bytes)?;
        for (dst, entry) in host.as_mut_slice()[..bytes].as_chunks_mut::<4>().0.iter_mut()
            .zip(batch.iter().flat_map(|d| &d[..R+2])) {
            dst.copy_from_slice(&entry.to_le_bytes());
        }
        sys::memcpy_async(desc.as_ptr().cast(), host.ptr().cast(), bytes,
            sys::MEMCPY_H2D, compute.raw())?;
        // SAFETY: slots came from the live bank, draw IDs are unique,
        // and the cap bounds all four reused scratch planes.
        unsafe { exl3::grouped(x, bank, desc, xh, gu, raw, dn,
            spec, batch.len(), n_use, R, compute)?; }
    }
    Ok(())
}

fn grouped_cap_for<const R: usize>(xh: usize, gu: usize, raw: usize, desc: usize) -> usize {
    32.min(xh / (R * 5120)).min(gu / (R * 4096)).min(raw / (R * 8192)).min(desc / ((R + 2) * 4))
}

fn grouped_desc_for<const R: usize>(slot: u32, pairs: &[i32]) -> [i32; 66] {
    debug_assert!(pairs.len() <= R && R <= 64);
    let mut out = [-1; 66];
    out[0] = i32::try_from(slot).expect("slot fits i32");
    out[1] = i32::try_from(pairs.len()).expect("tile has at most 64 rows");
    out[2..2 + pairs.len()].copy_from_slice(pairs);
    out
}

#[test]
fn grouped_panel_tiles_preserve_pair_ids() {
    assert_eq!(grouped_cap_for::<16>(81_919, 65_536, 131_072, 72), 0);
    assert_eq!(grouped_cap_for::<16>(81_920, 65_536, 131_071, 72), 0);
    assert_eq!(grouped_cap_for::<16>(81_920 * 100, 65_536 * 100, 131_072 * 100, 72 * 100), 32);
    assert_eq!(grouped_cap_for::<16>(81_920 * 4, 65_536 * 3, 65_536 * 2, 72), 1);
    for m in 1usize..=63 {
        let pairs: Vec<_> = (0..i32::try_from(m).unwrap()).map(|i| i * 8 + 3).collect();
        let tiles: Vec<_> = pairs.chunks(16).map(|part| grouped_desc_for::<16>(7, part)).collect();
        assert_eq!(tiles.len(), m.div_ceil(16));
        assert_eq!(tiles.iter().flat_map(|d| d[2..2 + usize::try_from(d[1]).unwrap()].iter().copied())
            .collect::<Vec<_>>(), pairs);
    }
}

#[test]
fn wide_grouped_tiles_preserve_draw_order() {
    assert_eq!(grouped_cap_for::<64>(327_679, 262_144, 524_288, 264), 0);
    assert_eq!(grouped_cap_for::<64>(327_680, 262_144, 524_287, 264), 0);
    assert_eq!(grouped_cap_for::<64>(327_680 * 3, 262_144 * 3, 524_288 * 2, 264 * 3), 2);
    for m in 16usize..=128 {
        let pairs: Vec<_> = (0..i32::try_from(m).unwrap()).map(|i| i * 8 + 5).collect();
        let tiles: Vec<_> = pairs.chunks(64).map(|part| grouped_desc_for::<64>(7, part)).collect();
        assert_eq!(tiles.len(), m.div_ceil(64));
        assert_eq!(tiles.iter().flat_map(|d| d[2..2 + usize::try_from(d[1]).unwrap()].iter().copied())
            .collect::<Vec<_>>(), pairs);
    }
}

#[expect(clippy::too_many_arguments, reason = "one expert panel over the staged bank and scratch")]
fn run_panel(
    bank: &DeviceSlice, slot: usize, geom: &ExpertGeom, x: &DeviceSlice, dn: &DeviceSlice,
    n_use: usize, pairs: &[i32], scratch: &Scratch, ring: &mut PinnedRing,
    compute: &CudaStream,
) -> Result<()> {
    let rows = pairs.len();
    let (gate, up, down) = (&geom.gate, &geom.up, &geom.down);
    let wide = rows * gate.k.max(down.n) * 4;
    let narrow = rows * gate.n * 4;
    // The fused chain has retired its uses of these planes on the same stream.
    let work = scratch.all("moe_xh");
    let io = work.range(0, wide);
    let xh_bytes = wide + if exl3::pf_dp4a_enabled() { wide / 4 + wide / 16 } else { 0 };
    let xh = work.range(wide, xh_bytes);
    let tmp = work.range(wide + xh_bytes, wide);
    let gu = work.range(2 * wide + xh_bytes, 2 * narrow);
    let act = work.range(2 * wide + xh_bytes + 2 * narrow, narrow);
    let buf = scratch.all("moe_ipairs");
    let pair_ids = buf.range(0, rows * 4);
    let row_ids = buf.range(rows * 4, rows * 4);
    let mut host = ring.alloc(2 * rows * 4)?;
    for (r, &pair) in pairs.iter().enumerate() {
        host.as_mut_slice()[r * 4..r * 4 + 4].copy_from_slice(&pair.to_le_bytes());
        let row = pair / i32::try_from(n_use).expect("expert uses fit i32");
        let at = (rows + r) * 4;
        host.as_mut_slice()[at..at + 4].copy_from_slice(&row.to_le_bytes());
    }
    // Keep the host ring live until the next compute-stream drain.
    sys::memcpy_async(buf.as_ptr().cast(), host.ptr().cast(), 2 * rows * 4,
        sys::MEMCPY_H2D, compute.raw())?;
    k::moe_gather(&io, x, &row_ids, rows, gate.k, compute)?;
    let at = |off, len| bank.range(slot * geom.total + off, len);
    if gate.n == 512 && up.n == 512 && down.k == 512
        && inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.qwen4().moe_policy.panel_fuse)
    {
        let gt = gu.range(0, narrow);
        let ut = gu.range(narrow, narrow);
        for (p, out) in [(gate, &gt), (up, &ut)] {
            let suh = at(p.suh_off, p.k * 2);
            let trel = at(p.trel_off, p.trel_b);
            if !exl3::try_pf_fused(exl3::PfInput::Had(&io, &suh), &trel, &xh, out, scratch.w_q8(),
                rows, p.k, p.n, p.rate, compute)? {
                exl3::had_in_pf(&io, &suh, &xh, rows, p.k, compute)?;
                exl3::gemm_pf(&trel, &xh, out, rows, p.k, p.n, p.rate, compute)?;
            }
        }
        let scales = [&at(gate.svh_off, 1024), &at(up.svh_off, 1024), &at(down.suh_off, 1024)];
        if !exl3::try_pf_fused(exl3::PfInput::SwiGlu(&gt, &ut, scales),
            &at(down.trel_off, down.trel_b), &xh, &tmp, scratch.w_q8(), rows, down.k, down.n, down.rate, compute)? {
            exl3::pf_swiglu(&gt, &ut, [&at(gate.svh_off, 1024), &at(up.svh_off, 1024),
                &at(down.suh_off, 1024)], &xh, rows, compute)?;
            exl3::gemm_pf(&at(down.trel_off, down.trel_b), &xh, &tmp, rows, down.k, down.n, down.rate, compute)?;
        }
        exl3::had_out_pf(&tmp, &at(down.svh_off, down.n * 2), &io, rows, down.n, compute)?;
        // SAFETY: pairs are unique draw indices into the existing combine plane.
        return unsafe { k::moe_scatter(dn, &io, &pair_ids, rows, down.n, compute) };
    }
    let proj = |p: &super::weights::ProjGeom, src: &DeviceSlice, dst: &DeviceSlice| {
        let suh = at(p.suh_off, p.k * 2);
        let trel = at(p.trel_off, p.trel_b);
        if !exl3::try_pf_fused(exl3::PfInput::Had(src, &suh), &trel, &xh, &tmp, scratch.w_q8(),
            rows, p.k, p.n, p.rate, compute)? {
            exl3::had_in_pf(src, &suh, &xh, rows, p.k, compute)?;
            exl3::gemm_pf(&trel, &xh, &tmp, rows, p.k, p.n, p.rate, compute)?;
        }
        exl3::had_out_pf(&tmp, &at(p.svh_off, p.n * 2), dst, rows, p.n, compute)
    };
    proj(gate, &io, &gu.range(0, narrow))?;
    proj(up, &io, &gu.range(narrow, narrow))?;
    exl3::swiglu_split(&act, &gu, rows * gate.n, rows, gate.n, compute)?;
    proj(down, &act, &io)?;
    // SAFETY: pairs are unique draw indices into the existing combine plane.
    unsafe { k::moe_scatter(dn, &io, &pair_ids, rows, down.n, compute) }
}

/// One expert's gate/up/down chain from its bank slot into `dn_s` (unweighted;
/// the caller's `moe_combine` applies the router weights and the shared term).
#[expect(clippy::too_many_arguments, reason = "one expert pass over the scratch planes")]
fn expert_chain(
    bank: &DeviceSlice,
    base: usize,
    geom: &ExpertGeom,
    x: &DeviceSlice,
    xh: &DeviceSlice,
    xd: &DeviceSlice,
    gu: &DeviceSlice,
    act: &DeviceSlice,
    t1: &DeviceSlice,
    t2: &DeviceSlice,
    dn_s: &DeviceSlice,
    stream: &CudaStream,
) -> Result<()> {
    let at = |off: usize, len: usize| bank.range(base + off, len);
    let g = &geom.gate;
    let u = &geom.up;
    let d = &geom.down;
    let nky = nky_of(g.k);

    // gate: had -> gemv -> had_out into gu[0..n)
    exl3::had_in(x, &at(g.suh_off, g.k * 2), xh, g.k, stream)?;
    exl3::gemv_m1(&at(g.trel_off, g.trel_b), xh, t1, g.k, g.n, g.rate, nky, stream)?;
    exl3::had_out(t1, &at(g.svh_off, g.n * 2), gu, g.n, nky, g.n, stream)?;
    // up: had -> gemv -> had_out into gu[n..2n)
    exl3::had_in(x, &at(u.suh_off, u.k * 2), xh, u.k, stream)?;
    exl3::gemv_m1(&at(u.trel_off, u.trel_b), xh, t1, u.k, u.n, u.rate, nky, stream)?;
    exl3::had_out(t1, &at(u.svh_off, u.n * 2), &gu.range(g.n * 4, g.n * 4), u.n, nky, u.n, stream)?;
    // swiglu over the adjacent halves
    exl3::swiglu_pair(act, gu, 1, g.n, stream)?;
    // down
    exl3::had_in(act, &at(d.suh_off, d.k * 2), xd, d.k, stream)?;
    exl3::gemv_m1(&at(d.trel_off, d.trel_b), xd, t2, d.k, d.n, d.rate, nky, stream)?;
    exl3::had_out(t2, &at(d.svh_off, d.n * 2), dn_s, d.n, nky, d.n, stream)?;
    Ok(())
}

/// ids D2H through the pinned ring (one small sync).
fn d2h_i32(
    ids: &DeviceSlice,
    n: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<Vec<i32>> {
    let block = ring.alloc(n * 4)?;
    // `ids` is a live device buffer of n i32; the sync below bounds the
    // copy's lifetime before the ring is rewound.
    sys::memcpy_async(
        block.ptr().cast(),
        ids.as_const_ptr().cast(),
        n * 4,
        sys::MEMCPY_D2H,
        stream.raw(),
    )?;
    stream.synchronize()?;
    let v = block.as_slice()[..n * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect();
    ring.reset();
    Ok(v)
}

/// Copy one expert's nine pieces from the checkpoint mmaps into a pinned
/// slot-sized block (pure host bandwidth; the piece layout is the slot's).
pub(crate) fn fill_block(
    md: &ModelDir,
    sources: &ExpertSources,
    geom: &ExpertGeom,
    layer: u32,
    expert: u32,
    host: &mut [u8],
) -> Result<()> {
    let pieces = sources.get(layer, expert);
    if let Some(image) = sources.preloaded(layer, expert).filter(|image| image.len() == host.len()) {
        host.copy_from_slice(image);
        return Ok(());
    }
    let offs = [
        geom.gate.trel_off,
        geom.up.trel_off,
        geom.down.trel_off,
        geom.gate.suh_off,
        geom.gate.svh_off,
        geom.up.suh_off,
        geom.up.svh_off,
        geom.down.suh_off,
        geom.down.svh_off,
    ];
    for (i, e) in pieces.iter().enumerate() {
        let src = md.data(e)?;
        let off = offs[i];
        let end = off + src.len();
        if end > host.len() {
            return Err(Error::Format(format!(
                "expert {layer}/{expert} piece {i} overflows its slot"
            )));
        }
        host[off..end].copy_from_slice(src);
    }
    Ok(())
}

/// A raw destination pointer into a pinned ring block.
///
/// Send because the block's memory is owned by the caller's ring, which
/// only recycles after the H2D copies enqueued below complete — and the
/// writing threads join before those are enqueued.
struct SlotDst(*mut u8);

impl SlotDst {
    /// The block's bytes, valid until the staging scope joins.
    ///
    /// # Safety
    /// `len` must be the block's byte length and no other thread may alias
    /// the block while the slice is live.
    unsafe fn bytes_of(self, len: usize) -> &'static mut [u8] {
        // SAFETY: see the type's doc comment; the caller upholds `len` and
        // exclusivity.
        unsafe { std::slice::from_raw_parts_mut(self.0, len) }
    }
}

// SAFETY: see the type's doc comment; the pointer is never dereferenced
// outside the writing threads' joined scope and the enqueued copies.
unsafe impl Send for SlotDst {}

/// Stage `fills` in parallel: allocate one pinned slot block per miss, copy
/// the nine mmap pieces into the blocks on a small thread pool (the copies
/// are disjoint and dominate warm-cache fill latency), then enqueue the H2D
/// copies in fill order.
#[expect(
    clippy::too_many_arguments,
    reason = "one batch's staging needs the full (weight, source, bank, geometry) bundle"
)]
#[expect(clippy::too_many_lines, reason = "Keep the DMA ordering and descriptor publication in a single auditable sequence")]
pub(crate) fn stage_fills(
    w: &Weights,
    sources: &ExpertSources,
    bank: &DeviceSlice,
    slot_bytes: usize,
    geom: &ExpertGeom,
    layer: u32,
    fills: &[(u32, u32, u32)],
    ring: &mut PinnedRing,
    h2d: &CudaStream,
    dp: Option<&Dp>,
) -> Result<()> {
    if fills.is_empty() {
        return Ok(());
    }
    // With the device pager's pinned pool resident, a miss is one DMA from
    // the pool (pinned, slot-laid-out) into its bank slot: no staging
    // threads, no page-cache dependence.
    if let Some(d) = dp {
        for &(_, fe, slot) in fills {
            let src = d.pool_region(layer, fe)?;
            // SAFETY: the bank is a live device buffer with room for every
            // slot; the pool region outlives the copy (engine-owned).
            unsafe {
                sys::memcpy_async(
                    bank.as_ptr().add(slot as usize * slot_bytes).cast(),
                    src.as_const_ptr().cast(),
                    slot_bytes,
                    sys::MEMCPY_H2D,
                    h2d.raw(),
                )?;
            }
        }
        return Ok(());
    }
    let mut blocks: Vec<PinnedBlock> = Vec::with_capacity(fills.len());
    for _ in fills {
        blocks.push(ring.alloc(slot_bytes)?);
    }
    // the copies are disjoint and host-bandwidth-bound; a layer visit has
    // only a handful of misses, so stay single-threaded below a batch whose
    // memcpy time beats the thread-spawn tax
    let threads = if fills.len() >= if sources.preload_enabled { 2 } else { 8 } {
        std::thread::available_parallelism()
            .map_or(2, std::num::NonZero::get)
            .min(4).min(fills.len())
    } else {
        1
    };
    let md = &w.dir;
    if let Some(cache) = &sources.smart {
        let mut cache = cache.lock().expect("smart cache poisoned");
        cache.sample(crate::smart_mem::Sample::Throttled);
        for (&(_, expert, _), block) in fills.iter().zip(&mut blocks) {
            let key = (layer, expert);
            let host = block.as_mut_slice();
            profile::count("ram_lookups", 1);
            if cache.copy_hit(key, host) {
                profile::count("ram_hits", 1);
            } else {
                host.fill(0);
                fill_block(md, sources, geom, layer, expert, host)?;
                cache.admit(key, host);
                for piece in sources.get(layer, expert) {
                    md.advise_dontneed_range(piece);
                }
            }
        }
        for (&(_, _, slot), block) in fills.iter().zip(&blocks) {
            let dst = bank.range(slot as usize * slot_bytes, slot_bytes);
            sys::memcpy_async(dst.as_ptr().cast(), block.ptr().cast(), slot_bytes,
                sys::MEMCPY_H2D, h2d.raw())?;
        }
        return Ok(());
    }
    let mut pool = sources.hot.as_ref().map(|p| p.lock().expect("expert cache poisoned"));
    let hits = pool.as_mut().map(|pool| {
        fills.iter().zip(&mut blocks).map(|(&(_, expert, _), block)| {
            pool.copy_hit((layer, expert), block.as_mut_slice())
        }).collect::<Vec<_>>()
    });
    if threads == 1 {
        for (i, (block, &(_, expert, _))) in blocks.iter_mut().zip(fills).enumerate() {
            if hits.as_ref().is_some_and(|h| h[i]) { continue; }
            let host = block.as_mut_slice();
            if hits.is_some() { host.fill(0); }
            fill_block(md, sources, geom, layer, expert, host)?;
        }
    } else {
        let per = fills.len().div_ceil(threads);
        std::thread::scope(|scope| -> Result<()> {
            let mut workers = Vec::with_capacity(threads);
            for (batch, (chunk, chunk_fills)) in blocks.chunks_mut(per).zip(fills.chunks(per)).enumerate() {
                let jobs: Vec<_> = chunk
                    .iter_mut()
                    .zip(chunk_fills)
                    .enumerate()
                    .filter(|(i, _)| !hits.as_ref().is_some_and(|h| h[batch * per + i]))
                    .map(|(_, (block, &(_, expert, _)))| (SlotDst(block.ptr()), block.len(), expert))
                    .collect();
                if jobs.is_empty() { continue; }
                let cache_enabled = hits.is_some();
                workers.push(scope.spawn(move || -> Result<()> {
                    for (dst, len, expert) in jobs {
                        // SAFETY: each job owns a disjoint pinned block.
                        // The ring is not reused until the scope joins and DMA retires.
                        let host = unsafe { dst.bytes_of(len) };
                        if cache_enabled { host.fill(0); }
                        fill_block(md, sources, geom, layer, expert, host)?;
                    }
                    Ok(())
                }));
            }
            for worker in workers {
                worker.join().expect("expert staging worker panicked")?;
            }
            Ok(())
        })?;
    }
    if let (Some(pool), Some(hits)) = (pool.as_mut(), hits) {
        let n_hits = hits.iter().filter(|&&hit| hit).count();
        profile::count("ram_hits", n_hits as u64);
        profile::count("ram_lookups", fills.len() as u64);
        for ((&(_, expert, _), block), hit) in fills.iter().zip(&mut blocks).zip(hits) {
            if !hit { pool.admit((layer, expert), block.as_mut_slice()); }
        }
    }
    drop(pool);
    if sources.preload_enabled {
        profile::count("ram_lookups", fills.len() as u64);
        profile::count("ram_hits", fills.iter().filter(|&&(_, e, _)| sources.preloaded(layer, e).is_some()).count() as u64);
    }
    for (&(_, _, slot), block) in fills.iter().zip(&blocks) {
        debug_assert_eq!(slot_bytes, block.len());
        // SAFETY: the bank is a live device buffer with room for every
        // slot; the pinned block outlives the copy until the next ring
        // recycle (the caller's event/sync discipline bounds it).
        unsafe {
            sys::memcpy_async(
                bank.as_ptr().add(slot as usize * slot_bytes).cast(),
                block.ptr().cast(),
                slot_bytes,
                sys::MEMCPY_H2D,
                h2d.raw(),
            )?;
        }
    }
    Ok(())
}

/// Stage one expert's nine pieces into pinned memory in slot layout and
/// enqueue one async H2D into its bank slot.
#[expect(
    clippy::too_many_arguments,
    reason = "the slot addressing and the staging ring are all caller context"
)]
/// Stage one expert's nine pieces into pinned memory in slot layout and
/// async-H2D it into its bank slot. Also the loader's priming path (the
/// MTP bank's full-residency staging).
pub(crate) fn stage_expert_pub(
    w: &Weights,
    sources: &ExpertSources,
    bank: &DeviceSlice,
    slot_bytes: usize,
    geom: &ExpertGeom,
    layer: u32,
    expert: u32,
    slot: u32,
    ring: &mut PinnedRing,
    h2d: &CudaStream,
) -> Result<()> {
    stage_expert(w, sources, bank, slot_bytes, geom, layer, expert, slot, ring, h2d)
}

#[expect(
    clippy::too_many_arguments,
    reason = "one slot's staging needs the full (weight, source, bank, geometry) bundle"
)]
fn stage_expert(
    w: &Weights,
    sources: &ExpertSources,
    bank: &DeviceSlice,
    slot_bytes: usize,
    geom: &ExpertGeom,
    layer: u32,
    expert: u32,
    slot: u32,
    ring: &mut PinnedRing,
    h2d: &CudaStream,
) -> Result<()> {
    let mut block = ring.alloc(slot_bytes)?;
    fill_block(&w.dir, sources, geom, layer, expert, block.as_mut_slice())?;
    // SAFETY: the bank is a live device buffer with room for every slot; the
    // pinned block outlives the copy until the next ring recycle.
    unsafe {
        sys::memcpy_async(
            bank.as_ptr().add(slot as usize * slot_bytes).cast(),
            block.ptr().cast(),
            slot_bytes,
            sys::MEMCPY_H2D,
            h2d.raw(),
        )?;
    }
    Ok(())
}

/// The routed half of one `MoE` layer on the device pager: the route kernel
/// dedupes the draws into items, resolves a bank slot per item (LFU over
/// the layer's region) and marks pending slots; the fill kernel copies each
/// miss's pinned pool blob into its slot in-stream; the fused launches then
/// run straight off the device-built descriptor planes. No host sync, no
/// host staging: the host only enqueues.
///
/// # Errors
/// [`Error::Cuda`] on a launch failure.
#[expect(
    clippy::too_many_arguments,
    reason = "the engine context (pager, bank, geometry, scratch) is one coherent bundle"
)]
pub fn experts_forward_dp(
    dp: &Dp,
    bank: &DeviceSlice,
    layer: u32,
    geom: &ExpertGeom,
    ids: &DeviceSlice,
    x: &DeviceSlice,
    dn: &DeviceSlice,
    rows: usize,
    n_use: usize,
    scratch: &Scratch,
    compute: &CudaStream,
) -> Result<()> {
    let d = rows * n_use;
    let islot = scratch.all("moe_islot");
    let ipairs = scratch.all("moe_ipairs");
    let inp = scratch.all("moe_inp");
    let iexp = scratch.all("moe_iexp");
    let imiss = scratch.all("moe_imiss");
    let seg = scratch.all("moe_seg");
    let per_layer = dp.per_layer();
    let slot_base = layer as usize * per_layer;
    let key_base = layer as usize * dp.n_expert();
    k::dp_route(
        ids,
        &dp.tag_region(layer),
        &dp.cnt(),
        &dp.pctl(),
        &islot,
        &ipairs,
        &inp,
        &iexp,
        &imiss,
        &seg,
        d,
        n_use,
        per_layer,
        slot_base,
        key_base,
        compute,
    )?;
    k::dp_fill(
        &dp.blob_tab(),
        &iexp,
        &imiss,
        &inp,
        &islot,
        &dp.tags(),
        &dp.pctl(),
        bank,
        dp.slot_bytes(),
        key_base,
        Dp::parts(),
        d,
        compute,
    )?;
    profile::mark("moe_fill", compute)?;
    let gu = scratch.all("moe_gu");
    let xh = scratch.all("moe_xh");
    let act = scratch.all("moe_act");
    let (g, u, dwn) = (&geom.gate, &geom.up, &geom.down);
    let gu_offs = [
        g.trel_off, g.suh_off, g.svh_off, u.trel_off, u.suh_off, u.svh_off,
    ];
    let d_offs = [dwn.trel_off, dwn.suh_off, dwn.svh_off];
    // one launch per np class (the device scatter's segments); the grid
    // covers the draw upper bound and the kernel's segment count gates the
    // overshoot blocks. M=1 draws 8 distinct experts, so the np>1 classes
    // are always empty there.
    let np_max = if rows == 1 { 1 } else { 4 };
    for np in 1..=np_max {
        k::moe_gate_up(
            bank,
            dp.slot_bytes(),
            &islot,
            &ipairs,
            &inp,
            &seg,
            np,
            x,
            &gu,
            &xh,
            d,
            rows,
            n_use,
            g.k,
            g.n,
            g.rate,
            gu_offs,
            compute,
        )?;
    }
    exl3::swiglu_pair(&act, &gu, d, g.n, compute)?;
    profile::mark("moe_gu", compute)?;
    for np in 1..=np_max {
        k::moe_down(
            bank,
            dp.slot_bytes(),
            &islot,
            &ipairs,
            &inp,
            &seg,
            np,
            &act,
            dn,
            d,
            rows,
            n_use,
            dwn.k,
            dwn.n,
            dwn.rate,
            d_offs,
            compute,
        )?;
    }
    Ok(())
}

impl ExpertSources {
    pub(super) fn residency(&self) -> (usize, usize) {
        let count = self.smart.as_ref().map_or(0, |s| s.lock().expect("smart cache poisoned").resident());
        (count.saturating_add(self.preloaded.len()).min(self.pieces.len()), self.pieces.len())
    }
}
