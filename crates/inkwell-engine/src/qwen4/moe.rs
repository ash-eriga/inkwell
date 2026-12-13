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
    /// `(layer * n_expert + expert)` -> the nine piece entries in slot order
    pieces: Vec<[TensorEntry; PIECES]>,
    /// experts per layer
    n_expert: usize,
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
        && !*NO_FUSED.get_or_init(|| std::env::var("INKWELL_Q4_NOFUSED").is_ok());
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
    let mut items: Vec<(u32, u32, Vec<i32>)> = Vec::new();
    for (i, e) in ids_u32.iter().enumerate() {
        let r = i / n_use;
        let s = i % n_use;
        #[expect(clippy::cast_possible_truncation, reason = "pair ids fit i32")]
        #[expect(clippy::cast_possible_wrap, reason = "pair ids fit i32")]
        let pair = (r * n_use + s) as i32;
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
    Ok(())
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
    let threads = if fills.len() >= 8 {
        std::thread::available_parallelism()
            .map_or(2, std::num::NonZero::get)
            .min(4)
    } else {
        1
    };
    let per = fills.len().div_ceil(threads);
    let md = &w.dir;
    let first_err: std::sync::Mutex<Option<Error>> = std::sync::Mutex::new(None);
    std::thread::scope(|s| {
        let mut at = 0usize;
        for chunk in blocks.chunks_mut(per) {
            let n = chunk.len();
            let chunk_fills = &fills[at..at + n];
            at += n;
            for (block, &(_, fe, _)) in chunk.iter_mut().zip(chunk_fills) {
                // SAFETY: `block`'s memory is ring-owned (see `SlotDst`);
                // the thread dereferences only it and the mmap slices.
                let dst = SlotDst(block.ptr());
                let len = block.len();
                let err = &first_err;
                s.spawn(move || {
                    // SAFETY: dst is a live, exclusively-owned pinned block
                    // of `len` bytes until the scope joins.
                    let host = unsafe { dst.bytes_of(len) };
                    if let Err(e) = fill_block(md, sources, geom, layer, fe, host) {
                        *err.lock().expect("staging error mutex") = Some(e);
                    }
                });
            }
        }
    });
    if let Some(e) = first_err.into_inner().expect("staging error mutex") {
        return Err(e);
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
