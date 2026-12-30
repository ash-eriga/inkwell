use super::{Pager, DeviceSlice, PinnedRing, CudaStream, Result, d2h_i32, profile, Error, ExpertSources, Weights, ExpertGeom, CudaEvent, Scratch, run_fused, k, expert_chain, stage_fills};

/// The host-resolved router draws one `experts_forward` runs against.
#[derive(Debug)]
pub struct Route {
    /// the deduped expert ids in draw order
    pub ids: Vec<u32>,
    /// the pager slot per draw
    pub slots: Vec<u32>,
    /// `(layer, expert, slot)` misses to stage
    pub fills: Vec<(u32, u32, u32)>,
    /// bank slots with an in-flight `h2d` transfer (e.g. from speculative prefetch)
    pub(crate) inflight_slots: Vec<u32>,
    pub(crate) staged: bool,
    pub(crate) scan: bool,
}

impl Route {
    pub(super) fn fill_mask(&self) -> Vec<bool> {
        // Slot indices fit a stack bitset for the usual bank sizes; unusual
        // oversized banks fall back to a linear membership scan.
        const WORDS: usize = 128;
        let mut pending = [0u64; WORDS];
        let mut overflow = false;
        for slot in self.fills.iter().map(|&(_, _, slot)| slot)
            .chain(self.inflight_slots.iter().copied())
        {
            let index = slot as usize;
            if let Some(word) = pending.get_mut(index / 64) {
                *word |= 1u64 << (index % 64);
            } else {
                overflow = true;
            }
        }
        let contains = |slot: u32| {
            let index = slot as usize;
            if overflow {
                self.fills.iter().any(|&(_, _, s)| s == slot)
                    || self.inflight_slots.contains(&slot)
            } else {
                pending.get(index / 64).is_some_and(|&word| word & (1u64 << (index % 64)) != 0)
            }
        };
        self.slots.iter().map(|&slot| contains(slot)).collect()
    }

    /// Whether any drawn slot has a weight transfer in flight (demand fill
    /// or speculative prefetch).
    pub(super) fn has_pending_transfers(&self) -> bool {
        !self.fills.is_empty() || !self.inflight_slots.is_empty()
    }

    /// Whether any drawn slot has a weight transfer in flight (demand fill
    /// or speculative prefetch).
    pub(super) fn has_pending_transfers(&self) -> bool {
        !self.fills.is_empty() || !self.inflight_slots.is_empty()
    }
}

#[test]
fn fill_waves_cover_original_pairs_and_hits_do_not_alias_writes() {
    let route = Route { ids: vec![7, 8, 7, 9, 8], slots: vec![3, 5, 3, 4, 5],
        fills: vec![(0, 8, 5)], inflight_slots: Vec::new(), staged: true, scan: false };
    let mask = route.fill_mask();
    let (hits, misses): (Vec<_>, Vec<_>) = (0..route.slots.len()).partition(|&i| !mask[i]);
    assert_eq!(hits, [0, 2, 3]);
    assert_eq!(misses, [1, 4]);
    assert!(hits.iter().all(|&i| route.fills.iter().all(|&(_, _, dst)| dst != route.slots[i])));
}

/// D2H-read router expert IDs without touching the pager (used by cross-tile
/// pooling so all tiles' draws resolve in one pager pass per layer).
///
/// # Errors
/// [`Error::Invalid`] for a negative expert id.
pub fn read_route_ids(
    ids_dev: &DeviceSlice,
    rows: usize,
    n_use: usize,
    ring: &mut PinnedRing,
    compute: &CudaStream,
) -> Result<Vec<u32>> {
    let ids_h = d2h_i32(ids_dev, rows * n_use, ring, compute)?;
    profile::mark("moe_ids_d2h", compute)?;
    let mut ids_u32 = Vec::with_capacity(ids_h.len());
    for v in ids_h {
        ids_u32.push(u32::try_from(v).map_err(|_| Error::Invalid("expert id < 0".to_owned()))?);
    }
    Ok(ids_u32)
}

/// Resolve host expert IDs against the pager and drain any demand fills.
pub fn resolve_route(
    pager: &mut Pager,
    layer: u32,
    ids_u32: Vec<u32>,
    inflight_slots: Vec<u32>,
    scan: bool,
    compute: &CudaStream,
) -> Result<Route> {
    let mut slots = Vec::with_capacity(ids_u32.len());
    pager.resolve_into(layer, &ids_u32, &mut slots);
    let mut fills: Vec<(u32, u32, u32)> = Vec::new();
    pager.drain_fills(&mut fills);
    pager.clear_evictions();
    profile::count("moe_fills", fills.len() as u64);
    profile::mark("moe_pager", compute)?;
    Ok(Route {
        ids: ids_u32,
        slots,
        fills,
        inflight_slots,
        staged: false,
        scan,
    })
}

#[test]
fn pending_transfers_cover_fills_and_inflight_prefetch_slots() {
    let mut route = Route {
        ids: vec![7, 8, 9],
        slots: vec![3, 5, 4],
        fills: Vec::new(),
        inflight_slots: Vec::new(),
        staged: false,
        scan: false,
    };
    assert!(!route.has_pending_transfers());
    route.fills.push((0, 8, 5));
    assert!(route.has_pending_transfers());
    route.fills.clear();
    route.inflight_slots.push(5);
    assert!(route.has_pending_transfers());
    assert_eq!(route.fill_mask(), [false, true, false]);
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
    let ids_u32 = read_route_ids(ids_dev, rows, n_use, ring, compute)?;
    resolve_route(pager, layer, ids_u32, Vec::new(), false, compute)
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
    evs: &[CudaEvent],
    scratch: &Scratch,
) -> Result<()> {
    let slots = &route.slots;
    let fills = &route.fills;
    let slot_bytes = geom.total;
    let fused = fused_supported(geom)
        && !*NO_FUSED.get_or_init(|| inkwell_core::runtime_config::startup_var("INKWELL_Q4_NOFUSED").is_ok());
    if fused {
        run_fused(
            w, sources, bank, layer, geom, route, x, dn, rows, n_use, ring, h2d, compute, ev, evs,
            scratch,
        )?;
        profile::mark("moe_chain", compute)?;
        return Ok(());
    }
    // Fallback for rates the fused kernels don't ship: hits decode right
    // away (their kernels queue behind this layer's glue and run while the
    // host stages the misses below); miss items wait for the fill sync.
    let item_is_fill = route.fill_mask();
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
    if !route.staged {
        stage_fills(w, sources, bank, slot_bytes, geom, layer, fills, ring, h2d, route.scan, None)?;
    }
    // The bank writes land on the h2d stream; the event the compute stream
    // waits on orders them (and any still-in-flight prefetched slots) before
    // the miss decodes below read the bank, and bounds the staged pinned
    // blocks before the ring rewinds. The host moves on immediately: the
    // copy tail overlaps the hit chains still running on the compute stream.
    if route.has_pending_transfers() {
        ev.record(h2d)?;
        compute.wait_event(ev)?;
        ring.mark_fenced();
    }
    profile::mark("moe_fill", compute)?;
    // 4. the miss items, off the filled slots.
    run_chain(true, slots, dn, x, scratch, compute)?;
    profile::mark("moe_chain", compute)?;
    Ok(())
}

/// Debug kill-switch: `INKWELL_Q4_NOFUSED=1` forces the per-expert chain.
pub(in crate::qwen4) static NO_FUSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// The fused kernels ship the trunk tiers' rates and need the chain shapes
/// the fused smem staging holds: gate/up `n <= 512` (one output row), down
/// `k <= 512` (one activation row) and every width a 128 multiple (the
/// butterfly block).
pub(in crate::qwen4) fn fused_supported(geom: &ExpertGeom) -> bool {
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
