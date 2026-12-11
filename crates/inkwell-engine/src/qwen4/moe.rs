//! Routed-expert dispatch: the host LFU pager over per-layer VRAM banks,
//! demand fills through pinned staging, and the per-expert EXL3 decode chain
//! (`had_in -> gemv -> had_out -> swiglu -> had_in -> gemv -> had_out`).
//!
//! The pager (inkwell-pager) is the single source of truth for slot
//! ownership; the fused `inkwell_exl3_moe_experts` kernel later replaces the
//! per-expert chain at this one call site (`experts_forward`), with the
//! descriptor table built host-side from the same slot math.

use inkwell_core::{Error, Result};
use inkwell_cuda::arena::{DeviceSlice, PinnedRing};
use inkwell_cuda::exl3;
use inkwell_cuda::qwen4 as k;
use inkwell_cuda::stream::CudaStream;
use inkwell_cuda::sys;
use inkwell_pager::Pager;
use inkwell_st::{ModelDir, TensorEntry};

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

/// The routed half of one `MoE` layer for `rows` tokens.
///
/// `ids`/`wts` are the router's device outputs (`rows * n_use`); the pager
/// resolves slots host-side, misses are staged and copied into the bank, and
/// the decode chain runs off the bank's device addresses into `dn`
/// (`rows * n_use * n_embd`, unweighted; the caller combines).
///
/// # Errors
/// [`Error::Invalid`] for a negative expert id, [`Error::Format`] when a
/// staged piece overflows its slot, [`Error::Cuda`] on a copy failure.
#[expect(
    clippy::too_many_arguments,
    reason = "the engine context (weights, pager, bank, sources) is one coherent bundle"
)]
pub fn experts_forward(
    pager: &mut Pager,
    sources: &ExpertSources,
    w: &Weights,
    bank: &DeviceSlice,
    layer: u32,
    geom: &ExpertGeom,
    ids_dev: &DeviceSlice,
    _wts_dev: &DeviceSlice,
    x: &DeviceSlice,
    dn: &DeviceSlice,
    rows: usize,
    n_use: usize,
    ring: &mut PinnedRing,
    h2d: &CudaStream,
    compute: &CudaStream,
    scratch: &Scratch,
) -> Result<()> {
    // 1. ids to host (one tiny sync; goes away with the fused kernel path).
    let ids_h = d2h_i32(ids_dev, rows * n_use, ring, compute)?;
    // 2. resolve slots, collect fills.
    let mut ids_u32 = Vec::with_capacity(ids_h.len());
    for v in ids_h {
        ids_u32.push(u32::try_from(v).map_err(|_| Error::Invalid("expert id < 0".to_owned()))?);
    }
    let mut slots = Vec::with_capacity(ids_u32.len());
    pager.resolve_into(layer, &ids_u32, &mut slots);
    if slots.contains(&inkwell_pager::NONE) {
        eprintln!("DBG none-slot: layer {layer} ids {ids_u32:?} slots {slots:?} n_slots {}", pager.n_slots());
    }
    let mut fills: Vec<(u32, u32, u32)> = Vec::new();
    pager.drain_fills(&mut fills);
    // 3. stage + copy the misses (pinned -> bank, async on the h2d stream).
    let slot_bytes = geom.total;
    for (fl, fe, slot) in fills {
        debug_assert_eq!(fl, layer, "fill from another layer");
        stage_expert(w, sources, bank, slot_bytes, geom, fl, fe, slot, ring, h2d)?;
    }
    // The bank writes land on the h2d stream while the decodes below read
    // the bank on the compute stream: sync orders them, and bounds the
    // staged pinned blocks before the ring rewinds.
    h2d.synchronize()?;
    ring.reset();
    // 4. per row, per expert: the decode chain straight off the bank.
    for r in 0..rows {
        let xr = x.range(r * k::N_EMBD * 4, k::N_EMBD * 4);
        let xh = scratch.all("xh").range(r * 4096 * 4, 4096 * 4);
        let xd = scratch.all("xd").range(r * 512 * 4, 512 * 4);
        let gu = scratch.all("r_gu").range(r * 1024 * 4, 1024 * 4);
        let act = scratch.all("r_act").range(r * 512 * 4, 512 * 4);
        let t1 = scratch.all("t1").range(r * 1024 * 4, 1024 * 4);
        let t2 = scratch.all("t2").range(r * 4096 * 4, 4096 * 4);
        let dn_r = dn.range(
            r * n_use * k::N_EMBD * 4,
            n_use * k::N_EMBD * 4,
        );
        for s in 0..n_use {
            let slot = slots[r * n_use + s] as usize;
            let base = slot * slot_bytes;
            assert!(
                base + slot_bytes <= bank.len(),
                "slot {slot} (base {base}) past bank {} (slot_bytes {slot_bytes}, layer {layer})",
                bank.len()
            );
            let dn_s = dn_r.range(s * k::N_EMBD * 4, k::N_EMBD * 4);
            expert_chain(
                bank,
                base,
                geom,
                &xr,
                &xh,
                &xd,
                &gu,
                &act,
                &t1,
                &t2,
                &dn_s,
                compute,
            )?;
        }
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
    let pieces = sources.get(layer, expert);
    let mut block = ring.alloc(slot_bytes)?;
    let host = block.as_mut_slice();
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
        let src = w.dir.data(e)?;
        let off = offs[i];
        let end = off + src.len();
        if end > slot_bytes {
            eprintln!(
                "DBG overflow: layer {layer} expert {expert} piece {i} off {off} len {} slot {slot_bytes} geom k {} n {} rate {:?} trel_b {} suh {} svh {}",
                src.len(),
                geom.gate.k,
                geom.gate.n,
                geom.gate.rate,
                geom.gate.trel_b,
                geom.gate.suh_off,
                geom.gate.svh_off
            );
            return Err(Error::Format(format!(
                "expert {layer}/{expert} piece {i} overflows its slot"
            )));
        }
        host[off..end].copy_from_slice(src);
    }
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
