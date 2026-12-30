//! Persistent device state: the per-layer `DeltaNet` states and conv rings,
//! the fp16 full-attention arenas, the QSA pool-key stores, the expert banks
//! and the MTP drafter's KV ring — everything that survives between tokens.
//!
//! Sizing is bump-order: weights first, then states, then KV, then the `MoE`
//! banks take what is left. The per-step scratch planes live in their own
//! arena ([`Scratch`]) so a step can recycle it wholesale.

use inkwell_core::Result;
use inkwell_cuda::arena::DeviceSlice;
use inkwell_cuda::qwen4 as k;

/// Q8 pooled-key row bytes: 4 indexer heads x 34-byte `Q8_0` blocks.
pub const QSA_ROW: usize = 4 * 34;
/// Pooled keys hold this many cells.
pub const QSA_POOL: usize = 4;
/// Cells a decode attends over once the layer is past the dense boundary.
pub const QSA_DENSE_CELLS: usize = 2048;
/// Pools a sparse decode selects (2048 cells).
pub const QSA_TOP_POOLS: usize = 512;
/// MTP drafter ring slots.
pub const MTP_KV_POS: usize = 8192;
/// MTP drafter cell bytes: the ring is fp16 (`2 * n_kvh * dh` halfs).
pub const MTP_CELL: usize = 2 * 2 * 256 * 2;
/// `DeltaNet` inner width: `n_vh * d_state` (the v stream and the z gate).
pub const SSM_D_INNER: usize = k::SSM_N_V_HEAD * k::SSM_D_STATE;

/// One recurrent layer's `DeltaNet` state planes.
#[derive(Debug)]
pub struct RecState {
    /// `[32][128][128]` f32
    pub state: DeviceSlice,
    /// `(k-1) * 8192` f32 ring
    pub conv: DeviceSlice,
    /// `2 * 4 * DELTANET_PENDING` f32 (double-buffered verify updates; the
    /// active bank holds this group's staged updates while the other bank
    /// keeps the accepted prefix waiting to fuse into the next step).
    pub pending: DeviceSlice,
    /// Active bank index (`0` or `1`) for `pending`.
    pub pending_bank: usize,
    /// Accepted updates in the previous bank waiting to be folded.
    pub pending_slots: usize,
    /// conv-ring snapshots: `snaps[j]` is the ring before verify row `j + 1`,
    /// which is the ring a rollback to `j` accepted rows restores
    pub snaps: Vec<DeviceSlice>,
}

impl RecState {
    pub(super) fn pending_cur(&self) -> DeviceSlice {
        let half = self.pending.len() / 2;
        self.pending.range(self.pending_bank * half, half)
    }

    pub(super) fn pending_prev(&self) -> DeviceSlice {
        let half = self.pending.len() / 2;
        self.pending.range((1 - self.pending_bank) * half, half)
    }
}

/// One full-attention layer's sparse-tier state.
#[derive(Debug)]
pub struct AttnState {
    /// fp16 arena, `cap * 2 * n_kvh * dh` halfs (flat, one cell per position)
    pub kv: DeviceSlice,
    pub(super) kv_ram: Option<super::kv_ram::Layer>,
    /// Q8 pooled-key store, `max_pools * QSA_ROW` bytes
    pub qsa: DeviceSlice,
    /// live cell count (the position appended next)
    pub cells: usize,
    /// pool accumulator over the pool being filled (128 `idx_key` values)
    pub acc: Vec<f32>,
    /// GPU storage for the partial pool during batched prefill / dense decode.
    pub acc_dev: DeviceSlice,
    /// Per-row snapshots of `acc_dev` for exact dense-decode rollback.
    pub acc_snaps: Vec<DeviceSlice>,
    /// Whether the GPU copy is authoritative for a nonempty partial pool.
    pub acc_on_device: bool,
    /// cells in the accumulator
    pub acc_n: usize,
    /// flushed pools
    pub pools: usize,
}

/// One scratch plane, row-sliced on demand.
#[derive(Debug)]
struct Plane {
    rows: usize,
    row_elems: usize,
    elem_bytes: usize,
    s: DeviceSlice,
}

impl Plane {
    fn row(&self, r: usize) -> DeviceSlice {
        self.s
            .range(r * self.row_elems * self.elem_bytes, self.row_elems * self.elem_bytes)
    }
}

/// The per-step scratch: one slab per logical plane, row-sliced on demand.
#[derive(Debug)]
pub struct Scratch {
    planes: Vec<(&'static str, Plane)>,
}

/// `(plane, row elements, element bytes)` triples for the decode scratch.
///
/// Every plane is row-major with the row pitch equal to its per-row element
/// count, so `row(r)` is one contiguous row and the batched kernels' pitched
/// views line up with the single-row launches.
#[must_use]
pub fn plane_specs(rows: usize) -> Vec<(&'static str, usize, usize)> {
    let f = 4usize;
    let vocab = 248_320usize;
    vec![
        // residual stream and the hyper-connection mixers
        ("res", rows * k::HC_MULT * k::N_EMBD, f),
        ("xn", rows * k::HC_MULT * k::N_EMBD, f),
        ("li_rank", rows * k::HC_RANK, f),
        ("li_inj", rows * k::HC_MULT, f),
        ("gate", rows * k::HC_MULT * k::N_EMBD, f),
        ("mixed", rows * k::N_EMBD, f),
        // per-half projection output (the layer half's own contribution)
        ("y", rows * k::HC_MULT * k::N_EMBD, f),
        // DeltaNet half
        ("qkv", rows * k::SSM_CONV_CHANNELS, f),
        ("z", rows * SSM_D_INNER, f),
        ("ba", rows * 2 * k::SSM_N_V_HEAD, f),
        ("bg", rows * 2 * k::SSM_N_V_HEAD, f),
        ("conv_out", rows * k::SSM_CONV_CHANNELS, f),
        ("dn_norm", rows * SSM_D_INNER, f),
        ("dn_out", rows * SSM_D_INNER, f),
        // full-attention half
        ("qfull", rows * k::N_HEAD * 2 * k::HEAD_DIM, f),
        ("kk", rows * k::N_HEAD_KV * k::HEAD_DIM, f),
        ("vv", rows * k::N_HEAD_KV * k::HEAD_DIM, f),
        ("q", rows * k::N_HEAD * k::HEAD_DIM, f),
        ("gsig", rows * k::N_HEAD * k::HEAD_DIM, f),
        ("attn_out", rows * k::N_HEAD * k::HEAD_DIM, f),
        ("sel_ids", rows * MTP_KV_POS, 4),
        ("attn_counts", rows, 4),
        ("attn_batch", if rows > 1 { rows.min(8) * attn_scratch_bytes(QSA_DENSE_CELLS) / 4 } else { 1 }, 4),
        ("idx", rows * 640, f),
        ("idx_q", rows * k::IDX_N_HEAD * k::IDX_DIM, f),
        // FFN half
        ("router", rows * k::N_EXPERT, f),
        ("moe_ids", rows * k::N_EXPERT_USE, 4),
        ("moe_w", rows * k::N_EXPERT_USE, f),
        ("sh_gu", rows * 2 * 512, f),
        ("sh_act", rows * 512, f),
        ("sh_y", rows * k::N_EMBD, f),
        ("moe_dn", rows * k::N_EXPERT_USE * k::N_EMBD, f),
        // fused MoE: per-pair gu halves, silu'd activations, the items'
        // hadamard stages (two projections x up to 4 rows), and the item
        // descriptors (slot, pairs, row count) uploaded per pass
        ("moe_gu", rows * k::N_EXPERT_USE * 2 * k::N_EMBD, f),
        ("moe_act", rows * k::N_EXPERT_USE * 512, f),
        ("moe_xh", rows * k::N_EXPERT_USE * 2 * 4 * 2048, f),
        ("moe_islot", rows * k::N_EXPERT_USE, 4),
        ("moe_ipairs", rows * k::N_EXPERT_USE * super::moe::NP_MAX, 4),
        ("moe_inp", rows * k::N_EXPERT_USE, 4),
        ("moe_host_desc", (rows * k::N_EXPERT_USE * (2 + super::moe::NP_MAX) + 2 * super::moe::NP_MAX) * (1 + super::moe::MAX_FILL_CHUNKS), 4),
        // per-np-class [base, count] pairs the fused launches read (NP_MAX pairs)
        ("moe_seg", super::moe::NP_MAX * 2, 4),
        // routed-expert chain scratch (distinct from the shared expert's)
        ("r_gu", rows * 2 * 512, f),
        ("r_act", rows * 512, f),
        ("xd", rows * 512, f),
        // shared EXL3 scratch: hadamard outputs and gemv tile buffers
        ("xh", rows * if inkwell_cuda::exl3::pf_dp4a_enabled() { 5376 } else { 4096 }, f),
        ("t_wide", rows * 2 * k::SSM_CONV_CHANNELS, f),
        ("t_z", rows * 2 * SSM_D_INNER, f),
        ("t2", rows * 2 * k::N_EMBD, f),
        ("t1", if rows <= super::MAX_ROWS { rows * 8 * 512 } else { (rows * 2).max(super::MAX_ROWS * 8) * 512 }, f),
        ("t_idx", if rows <= super::MAX_ROWS { rows * 8 * 640 } else { (rows * 2).max(super::MAX_ROWS * 8) * 640 }, f),
        ("t_head", rows * 2 * vocab, f),
        // head
        ("head_li", rows * k::HC_RANK, f),
        ("head_gate", rows * k::HC_MULT * k::N_EMBD, f),
        ("hidden", rows * k::N_EMBD, f),
        ("logits", rows * vocab, f),
        ("argmax", rows, 4),
        ("argmax_val", rows, 4),
        // Engram (PLE)
        ("ple_emb", rows * k::N_EMBD, f),
        ("ple_key", rows * k::HC_MULT * k::N_EMBD, f),
        ("ple_val", rows * k::N_EMBD, f),
        ("ple_gate", rows * k::HC_MULT * k::N_EMBD, f),
        ("ple_qnorm", rows * k::HC_MULT * k::N_EMBD, f),
        ("ple_normed", rows * k::HC_MULT * k::N_EMBD, f),
        ("ple_conv", rows * k::HC_MULT * k::N_EMBD, f),
        // the MTP drafter's own planes (single-row use, between passes)
        ("m_victims", super::MAX_DRAFTS * MTP_CELL, 1),
        ("m_res_in", rows * k::HC_MULT * k::N_EMBD, f),
        ("m_res_a", rows * k::HC_MULT * k::N_EMBD, f),
        ("m_xn", rows * k::HC_MULT * k::N_EMBD, f),
        ("m_gate", rows * k::HC_MULT * k::N_EMBD, f),
        ("m_mixed", rows * k::N_EMBD, f),
        ("m_cat", rows * 2 * k::N_EMBD, f),
        ("m_emb", rows * k::N_EMBD, f),
        ("m_mvec", rows * k::N_EMBD, f),
    ]
}

impl Scratch {
    fn tiled_specs(rows: usize) -> impl Iterator<Item = (&'static str, usize, usize)> {
        plane_specs(rows).into_iter().filter(|(name, _, _)| {
            !name.starts_with("m_")
                && !matches!(*name, "t_head" | "head_li" | "head_gate" | "hidden"
                    | "logits" | "argmax" | "argmax_val")
        }).chain((inkwell_cuda::exl3::pf_dp4a_mode() == 2 || super::glue::hc_f16_dp4a_enabled())
            .then_some(("w_q8", 16 * 1024 * 1024, 1)))
    }

    pub(super) fn w_q8(&self) -> Option<&DeviceSlice> {
        self.planes.iter().find(|(name, _)| *name == "w_q8").map(|(_, plane)| &plane.s)
    }

    pub(super) fn tiled_bytes(rows: usize) -> usize {
        Self::tiled_specs(rows).fold(0usize, |used, (_, elems, eb)| {
            used.next_multiple_of(inkwell_cuda::arena::ARENA_ALIGN) + elems * eb
        })
    }

    pub(super) fn new_tiled_in(
        slice: &DeviceSlice,
        rows: usize,
        compact: bool,
        omit_moe_dn: bool,
    ) -> Result<(Self, usize)> {
        let mut offset = 0usize;
        let specs = Self::tiled_specs(rows)
            .filter(|(name, _, _)| !(omit_moe_dn && *name == "moe_dn"))
            .map(|(name, elems, eb)| {
                // The small-NP gate/up keeps its transform in shared memory, and
                // prefill (rows > MAX_ROWS) never splits K (nky = 1); keeping half
                // of the split-K planes still covers <= MAX_ROWS tails while
                // freeing 15.125 MiB so 4K fits in one 40-layer pass (17 chunks).
                let elems = if compact && name == "moe_xh" {
                    rows * 9216
                } else if rows >= 10 && matches!(name, "t_wide" | "t_z" | "t2") {
                    elems / 2
                } else if rows >= 10 && name == "t1" {
                    (elems / 2).max(super::MAX_ROWS * 8 * 512)
                } else if rows >= 10 && name == "t_idx" {
                    (elems / 2).max(super::MAX_ROWS * 8 * 640)
                } else {
                    elems
                };
                (name, elems, eb)
            });
        let scratch = Self::from_specs(rows, specs, |bytes| {
            let start = offset.next_multiple_of(inkwell_cuda::arena::ARENA_ALIGN);
            offset = start + bytes;
            Ok(slice.range(start, bytes))
        })?;
        Ok((scratch, offset))
    }

    pub(super) fn set_res(&mut self, res: DeviceSlice) {
        let (_, plane) = self.planes.iter_mut().find(|(name, _)| *name == "res").expect("residual plane");
        debug_assert_eq!(plane.s.len(), res.len());
        plane.s = res;
    }

    pub(super) fn has_head(&self) -> bool {
        self.planes.iter().any(|(name, _)| *name == "logits")
    }
    /// Allocate every decode plane for `rows` rows.
    ///
    /// # Errors
    /// [`Error::Invalid`] when the arena is full.
    pub fn new(arena: &mut inkwell_cuda::arena::VramArena, rows: usize) -> Result<Self> {
        Self::from_specs(rows, plane_specs(rows), |bytes| arena.alloc(bytes))
    }

    fn from_specs(
        rows: usize,
        specs: impl IntoIterator<Item = (&'static str, usize, usize)>,
        mut alloc: impl FnMut(usize) -> Result<DeviceSlice>,
    ) -> Result<Self> {
        let mut planes = Vec::new();
        for (name, elems, eb) in specs {
            let s = alloc(elems * eb)?;
            planes.push((
                name,
                Plane {
                    rows,
                    row_elems: elems / rows.max(1),
                    elem_bytes: eb,
                    s,
                },
            ));
        }
        Ok(Self { planes })
    }

    fn find(&self, name: &str) -> &Plane {
        self.planes
            .iter()
            .find(|(n, _)| *n == name)
            .map_or_else(|| panic!("scratch plane {name} missing"), |(_, p)| p)
    }

    /// The plane's full slice (all rows).
    ///
    /// # Panics
    /// Unknown plane name (a programming error).
    #[must_use]
    pub fn all(&self, name: &str) -> DeviceSlice {
        self.find(name).s
    }

    /// One row's slice of a plane.
    ///
    /// # Panics
    /// Unknown plane name, or `r` past the plane's row count.
    #[must_use]
    pub fn row(&self, name: &str, r: usize) -> DeviceSlice {
        let p = self.find(name);
        assert!(r < p.rows, "row {r} past plane {name} rows {}", p.rows);
        p.row(r)
    }

    /// Plane width per row, in elements.
    ///
    /// # Panics
    /// Unknown plane name.
    #[must_use]
    pub fn width(&self, name: &str) -> usize {
        self.find(name).row_elems
    }
}

/// `nky` k-slice split for a GEMV: the occupancy rule the parity suite's
/// engine lane uses (`tk >= 128` splits in two).
#[must_use]
pub fn nky_of(k: usize) -> usize {
    if k / 16 >= 128 { 2 } else { 1 }
}

/// Maximum `nky` split-K factor permitted by the decode scratch planes in
/// [`plane_specs`]: `t1` (`n = 512`) and `t_idx` (`n = 640`) hold 8 slices;
/// `t2`, `t_z`, `t_wide`, and `t_head` hold 2 slices.
#[must_use]
pub const fn nky_scratch_cap(n: usize) -> usize {
    if n <= 1024 { 8 } else { 2 }
}

/// Shape- and SM-count-aware `nky` k-slice split for Qwen4 decode projections:
/// - when `sm_count <= 10` (e.g. GTX 1060), preserves the exact baseline split;
/// - very wide outputs (`n >= 16384`: `lm_head`, `mtp_head`) stay at `nky = 1`
///   to avoid 2x `xh` reads and keep the fused output Hadamard;
/// - when `sm_count > 10`, scales `nky` by powers of two toward `>= 4 * sm_count`
///   CTAs (`ceil(n / 128)` CTAs per k-slice), capped by `k / 16` and [`nky_scratch_cap`].
#[must_use]
pub fn nky_for_shape(k: usize, n: usize, sm_count: usize) -> usize {
    if n >= 16384 {
        return 1;
    }
    let base = if k >= 2048 && n <= 1024 {
        8
    } else if k == 512 && n == 2048 {
        2
    } else {
        nky_of(k)
    };
    if sm_count <= 10 {
        return base;
    }
    let tk = (k / 16).max(1);
    let cap = nky_scratch_cap(n).min(tk);
    let ctas_per_slice = (n / 16).div_ceil(8).max(1);
    let target = sm_count.saturating_mul(4);
    let mut nky = base.min(cap).max(1);
    while nky < cap && nky.saturating_mul(ctas_per_slice) < target {
        let next = nky.saturating_mul(2);
        if next > cap {
            break;
        }
        nky = next;
    }
    nky
}

/// Attention split scratch bytes for `n_ids` cells.
#[must_use]
pub fn attn_scratch_bytes(n_ids: usize) -> usize {
    let splits = 32.min(n_ids.div_ceil(32).max(1));
    k::N_HEAD * splits * (256 + 2) * 4
}

/// Per-layer QSA bookkeeping across a verify group.
#[derive(Debug, Clone, Copy)]
pub struct QsaMark {
    /// live KV cells (the fp16 store's append position)
    pub cells: usize,
    /// accumulated pool key sum (128 values)
    pub acc: [f32; 128],
    /// cells in the accumulator
    pub acc_n: usize,
    /// flushed pools
    pub pools: usize,
}

impl AttnState {
    /// Snapshot the layer's store state (for a verify rollback).
    #[must_use]
    pub fn mark(&self) -> QsaMark {
        let mut acc = [0.0f32; 128];
        for (a, v) in acc.iter_mut().zip(&self.acc) {
            *a = *v;
        }
        QsaMark {
            cells: self.cells,
            acc,
            acc_n: self.acc_n,
            pools: self.pools,
        }
    }

    /// Restore a snapshot exactly.
    pub fn restore(&mut self, m: QsaMark) {
        if let Some(kv) = &mut self.kv_ram {
            kv.truncate(m.cells);
        }
        self.cells = m.cells;
        self.acc.copy_from_slice(&m.acc);
        self.acc_n = m.acc_n;
        self.pools = m.pools;
    }
}

/// The verify batch's per-row store snapshots, taken inside the layer loop
/// after each row's full-attention half.
#[derive(Debug, Default)]
pub struct RowMarks {
    /// one mark list per row; entry `i` is the `i`-th full-attention layer
    pub rows: Vec<Vec<QsaMark>>,
}

impl RowMarks {
    /// Empty marks for `rows` rows.
    #[must_use]
    pub fn new(rows: usize) -> Self {
        Self {
            rows: vec![Vec::new(); rows],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{nky_for_shape, nky_scratch_cap};

    #[test]
    fn nky_preserves_pascal_baseline_and_respects_scratch_caps() {
        let shapes = [
            (2048, 248_320, 1),
            (2048, 32_768, 1),
            (2048, 8192, 2),
            (2048, 4096, 2),
            (4096, 2048, 2),
            (2048, 2048, 2),
            (512, 2048, 2),
            (2048, 640, 8),
            (2048, 512, 8),
        ];
        for (k, n, expected_10) in shapes {
            assert_eq!(nky_for_shape(k, n, 10), expected_10, "k={k} n={n} sm=10");
            for sm in [28, 68, 128] {
                let got = nky_for_shape(k, n, sm);
                assert!((1..=nky_scratch_cap(n)).contains(&got), "k={k} n={n} sm={sm} got={got}");
                assert!(got <= (k / 16).max(1), "k={k} n={n} sm={sm} got={got}");
            }
        }
        assert_eq!(nky_for_shape(1024, 512, 10), 1);
        assert_eq!(nky_for_shape(1024, 512, 28), 8);
        assert_eq!(nky_for_shape(1024, 2048, 10), 1);
        assert_eq!(nky_for_shape(1024, 2048, 68), 2);
        assert_eq!(nky_for_shape(32, 512, 128), 2);
        assert_eq!(nky_for_shape(16, 512, 128), 1);
    }
}
