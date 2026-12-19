//! KV cache layout and allocation (DESIGN §6).
//!
//! Per model family:
//!
//! - Inkling-2-Mini: sliding-window rings plus full-attention arenas, one
//!   arena per layer visit, optionally shared across loop passes.
//! - Qwen4-35B-A3B: full-attention arenas on every `full_attn_interval`-th
//!   block with a QSA block index; the other blocks are gated-delta-net
//!   recurrent and carry a fixed-width state arena instead of KV.
//!
//! Arenas are preallocated FP16 by default (`KvFormat`), sized at plan time.
//! Speculative decoding drafts pages ahead of verification and rolls back on
//! rejection, so page allocation is O(1) with an O(1) rollback mark.

use inkwell_core::{InklingConfig, Qwen4Config};

use inkwell_core::KvFormat;

/// Bytes a format needs for `n` elements, saturating.
///
/// `Q8_0` stores 32 values in 32 bytes plus one f16 scale (34 bytes per
/// block); the others are a flat element size.
#[must_use]
pub fn format_bytes(format: KvFormat, n: usize) -> usize {
    match format {
        KvFormat::F16 => n.saturating_mul(2),
        KvFormat::E4M3 => n,
        KvFormat::Q8_0 => n.div_ceil(32).saturating_mul(34),
    }
}

/// Kind of arena a layer visit writes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaKind {
    /// Sliding-window ring of `window` slots (position mod window).
    Sliding {
        /// ring capacity in tokens
        window: usize,
    },
    /// Position-indexed full-attention cache of `capacity` tokens.
    Full {
        /// allocated capacity in tokens
        capacity: usize,
    },
    /// Gated-delta-net recurrent state of `len` elements (no positions).
    State {
        /// state width in elements
        len: usize,
    },
}

impl ArenaKind {
    /// Token capacity of the arena (element width for state arenas).
    #[must_use]
    pub const fn capacity(self) -> usize {
        match self {
            Self::Sliding { window } => window,
            Self::Full { capacity } => capacity,
            Self::State { len } => len,
        }
    }
}

/// One physical KV arena, possibly shared by several loop passes.
#[derive(Debug)]
pub struct Arena {
    /// arena id == index into `KvPlan::arenas`
    pub id: usize,
    /// layout
    pub kind: ArenaKind,
    /// storage format
    pub format: KvFormat,
    /// number of kv heads behind this arena's token stride
    pub n_kv: u32,
    /// head dim behind this arena's token stride
    pub head_dim: u32,
    /// total arena bytes (saturated)
    pub bytes: usize,
}

impl Arena {
    /// Bytes one token occupies in this arena (K and V rows together).
    ///
    /// State arenas carry one fixed vector, not per-token rows; their token
    /// stride is the whole arena.
    #[must_use]
    pub fn bytes_per_token(&self) -> usize {
        if let ArenaKind::State { len } = self.kind {
            return len;
        }
        let elems = (self.n_kv as usize).saturating_mul(self.head_dim as usize);
        format_bytes(self.format, elems).saturating_mul(2)
    }

    /// Ring/capacity slot for an absolute position.
    ///
    /// Sliding arenas wrap modulo the window; full arenas clamp to the last
    /// allocated position so a position past the context budget cannot index
    /// out of bounds. State arenas have no positions and always return 0.
    #[must_use]
    pub fn slot_for(&self, pos: usize) -> usize {
        match self.kind {
            ArenaKind::Sliding { window } if window > 0 => pos % window,
            ArenaKind::Full { capacity } if capacity > 0 => pos.min(capacity - 1),
            _ => 0,
        }
    }

    /// Slot for `pos`, or `None` when the arena has no room for it.
    ///
    /// [`Self::slot_for`] clamps — right for a cache that must stay in
    /// bounds, but it silently reuses the last slot. A caller that must not
    /// overwrite a live position uses this to detect the overrun instead.
    #[must_use]
    pub fn slot_for_checked(&self, pos: usize) -> Option<usize> {
        match self.kind {
            ArenaKind::Sliding { window } => Some(if window == 0 { 0 } else { pos % window }),
            ArenaKind::Full { capacity } => (pos < capacity).then_some(pos),
            ArenaKind::State { .. } => Some(0),
        }
    }
}

/// Whether loop passes share a KV arena per layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Share {
    /// one arena per (layer, pass) — upstream behaviour
    #[default]
    PerPass,
    /// one arena per loop layer, all passes share
    LoopShared,
}

/// Complete KV layout for a model + context budget.
#[derive(Debug)]
pub struct KvPlan {
    /// physical arenas (deduplicated when passes share)
    pub arenas: Vec<Arena>,
    /// `(visit index, layer, pass, arena)` in execution order
    pub visits: Vec<(usize, u32, u32, usize)>,
    /// sliding window from the config (0 for Qwen4)
    pub swa_window: usize,
    /// page granularity of the full arenas
    pub page_cells: u32,
}

impl KvPlan {
    /// Inkling-2-Mini layout: every `attn_res_block_size`-th layer is full
    /// attention, the rest slide; `share` collapses loop passes onto one
    /// arena per layer.
    #[must_use]
    pub fn from_inkling(cfg: &InklingConfig, max_ctx: usize, format: KvFormat, share: Share) -> Self {
        let swa_window = cfg.swa as usize;
        let n_kv = cfg.n_head_kv;
        let head_dim = cfg.head_dim;
        let mut arenas: Vec<Arena> = Vec::new();
        // One `usize` per layer id when passes share; `usize::MAX` = unseen.
        let mut shared: Vec<usize> = vec![usize::MAX; cfg.n_layer as usize];
        let mut visits = Vec::with_capacity(cfg.n_visits() as usize);
        for (layer, pass) in cfg.visits() {
            let kind = if cfg.is_full_attn(layer) {
                ArenaKind::Full { capacity: max_ctx }
            } else {
                ArenaKind::Sliding { window: swa_window }
            };
            let arena = match (share, shared.get(layer as usize).copied()) {
                (Share::LoopShared, Some(id)) if id != usize::MAX => id,
                _ => {
                    let id = arenas.len();
                    arenas.push(Self::arena(id, kind, format, n_kv, head_dim));
                    if let Some(cell) = shared.get_mut(layer as usize) {
                        *cell = id;
                    }
                    id
                }
            };
            visits.push((visits.len(), layer, pass, arena));
        }
        Self {
            arenas,
            visits,
            swa_window,
            page_cells: 0,
        }
    }

    /// Qwen4 layout: every `full_attn_interval`-th block is full attention
    /// with a QSA index; the rest carry one recurrent state each.
    #[must_use]
    pub fn from_qwen4(cfg: &Qwen4Config, max_ctx: usize, format: KvFormat) -> Self {
        let n_kv = cfg.n_head_kv;
        let head_dim = cfg.head_dim;
        #[expect(clippy::cast_possible_truncation, reason = "state width fits any address space")]
        let state_len = cfg.ssm_state_len() as usize;
        let mut arenas = Vec::new();
        let mut visits = Vec::new();
        for layer in 0..cfg.n_layer {
            let kind = if cfg.is_recurrent(layer) {
                ArenaKind::State { len: state_len }
            } else {
                ArenaKind::Full { capacity: max_ctx }
            };
            let id = arenas.len();
            arenas.push(Self::arena(id, kind, format, n_kv, head_dim));
            visits.push((visits.len(), layer, 0, id));
        }
        Self {
            arenas,
            visits,
            swa_window: 0,
            page_cells: 0,
        }
    }

    fn arena(
        id: usize,
        kind: ArenaKind,
        format: KvFormat,
        n_kv: u32,
        head_dim: u32,
    ) -> Arena {
        // K and V are separate streams, each with its own Q8_0 scale blocks.
        let elems_per_token = (n_kv as usize).saturating_mul(head_dim as usize);
        let bytes = match kind {
            ArenaKind::State { len } => format_bytes(format, len),
            _ => format_bytes(format, kind.capacity().saturating_mul(elems_per_token))
                .saturating_mul(2),
        };
        Arena {
            id,
            kind,
            format,
            n_kv,
            head_dim,
            bytes,
        }
    }

    /// Total KV+state bytes across all arenas (saturated).
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.arenas.iter().fold(0usize, |a, ar| a.saturating_add(ar.bytes))
    }

    /// Cells a sliding-window layer retains: the window rounded up to whole
    /// pages.
    #[must_use]
    pub fn swa_cells(&self, window: u32, page_cells: u32) -> u32 {
        if page_cells == 0 {
            return window;
        }
        window.div_ceil(page_cells) * page_cells
    }
}

/// O(1) page allocator with an O(1) rollback mark (the MTP-3 draft path).
///
/// Pages come from a bump pointer plus a LIFO free list; a mark snapshots
/// `(bump, free-list length)` and rollback restores both in constant time.
/// Draft pages allocated past the mark are pushed back by the rollback
/// without walking them.
#[derive(Debug, Clone)]
pub struct PageAlloc {
    total_pages: u32,
    bump: u32,
    free: Vec<u32>,
}

/// A rollback point in a [`PageAlloc`].
#[derive(Debug, Clone, Copy)]
pub struct PageMark {
    bump: u32,
    free_len: usize,
}

impl PageAlloc {
    /// An allocator over `total_pages` pages, all free.
    #[must_use]
    pub fn new(total_pages: u32) -> Self {
        Self {
            total_pages,
            bump: 0,
            free: Vec::new(),
        }
    }

    /// Take the next free page, or `None` when the pool is exhausted.
    pub fn alloc(&mut self) -> Option<u32> {
        if let Some(page) = self.free.pop() {
            return Some(page);
        }
        if self.bump < self.total_pages {
            let page = self.bump;
            self.bump += 1;
            return Some(page);
        }
        None
    }

    /// Return a page to the pool.
    ///
    /// # Panics
    /// Debug builds panic on a page outside the pool; double frees are the
    /// caller's contract (one free per successful alloc).
    pub fn free_page(&mut self, page: u32) {
        debug_assert!(page < self.total_pages, "page {page} outside the pool");
        self.free.push(page);
    }

    /// Snapshot the allocator state in O(1).
    #[must_use]
    pub fn mark(&self) -> PageMark {
        PageMark {
            bump: self.bump,
            free_len: self.free.len(),
        }
    }

    /// Undo every alloc since `mark` in O(1): the bump pointer goes back and
    /// the free list loses the pages freed after the mark.
    pub fn rollback(&mut self, mark: PageMark) {
        self.bump = mark.bump;
        self.free.truncate(mark.free_len);
    }

    /// Pages currently handed out.
    ///
    /// # Panics
    /// Never; the free list never exceeds the pool.
    #[must_use]
    pub fn live(&self) -> u32 {
        self.bump
            - u32::try_from(self.free.len())
                .expect("free list never exceeds the pool")
    }
}

/// QSA top-k block index for the Qwen4 sparse tier.
///
/// Full-attention KV is stored in blocks of `block_size` tokens; the indexer
/// scores live blocks per query and attention reads only the top `k`. The
/// index tracks which blocks exist and their latest scores; selection is a
/// sort over at most `capacity / block_size` entries.
#[derive(Debug, Default)]
pub struct QsaIndex {
    /// tokens per block
    block_size: u32,
    /// live block count per layer
    layer_blocks: Vec<u32>,
    /// latest indexer score per (layer, block), flat
    scores: Vec<f32>,
}

impl QsaIndex {
    /// An index with room for `max_blocks` blocks per layer.
    #[must_use]
    pub fn new(block_size: u32, max_blocks: u32, n_layers: u32) -> Self {
        Self {
            block_size,
            layer_blocks: vec![0; n_layers as usize],
            scores: vec![f32::NEG_INFINITY; (max_blocks * n_layers) as usize],
        }
    }

    /// Tokens per block.
    #[must_use]
    pub const fn block_size(&self) -> u32 {
        self.block_size
    }

    /// Record that `layer` has appended a token at `pos`, opening its block
    /// when it is the first token of a new one. Returns the block id.
    ///
    /// # Panics
    /// Panics when `layer` is out of range.
    #[must_use]
    #[expect(clippy::cast_possible_truncation, reason = "pos < capacity < u32::MAX")]
    pub fn append(&mut self, layer: usize, pos: usize) -> u32 {
        let live = &mut self.layer_blocks[layer];
        let block = (pos / self.block_size as usize) as u32;
        if block >= *live {
            *live = block + 1;
        }
        block
    }

    /// Live block count of `layer`.
    #[must_use]
    pub fn live_blocks(&self, layer: usize) -> u32 {
        self.layer_blocks[layer]
    }

    /// Store the indexer score of one block.
    ///
    /// # Panics
    /// Panics when the block is not live on `layer`.
    pub fn set_score(&mut self, layer: usize, block: u32, score: f32) {
        assert!(block < self.layer_blocks[layer], "block {block} not live");
        let stride = self.layer_blocks.len();
        self.scores[block as usize * stride + layer] = score;
    }

    /// The `k` best live blocks of `layer`, best first.
    #[must_use]
    pub fn top_k(&self, layer: usize, k: usize) -> Vec<(u32, f32)> {
        let stride = self.layer_blocks.len();
        let live = self.layer_blocks[layer] as usize;
        let mut scored: Vec<(u32, f32)> = (0..live)
            .map(|b| {
                #[expect(clippy::cast_possible_truncation, reason = "block ids are u32")]
                (b as u32, self.scores[b * stride + layer])
            })
            .collect();
        scored.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(k);
        scored
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_bytes_per_format() {
        assert_eq!(format_bytes(KvFormat::F16, 1000), 2000);
        assert_eq!(format_bytes(KvFormat::E4M3, 1000), 1000);
        assert_eq!(format_bytes(KvFormat::Q8_0, 31), 34);
        assert_eq!(format_bytes(KvFormat::Q8_0, 32), 34);
        assert_eq!(format_bytes(KvFormat::Q8_0, 33), 68);
    }

    #[test]
    fn slot_for_wraps_sliding_and_clamps_full() {
        let slide = |w| Arena {
            id: 0,
            kind: ArenaKind::Sliding { window: w },
            format: KvFormat::F16,
            n_kv: 2,
            head_dim: 128,
            bytes: 0,
        };
        assert_eq!(slide(16).slot_for(0), 0);
        assert_eq!(slide(16).slot_for(17), 1);
        assert_eq!(slide(0).slot_for(9), 0, "empty window never wraps");
        let full = Arena {
            id: 1,
            kind: ArenaKind::Full { capacity: 8 },
            format: KvFormat::F16,
            n_kv: 2,
            head_dim: 128,
            bytes: 0,
        };
        assert_eq!(full.slot_for(7), 7);
        assert_eq!(full.slot_for(8), 7, "clamp, never out of bounds");
        assert!(full.slot_for_checked(8).is_none());
        assert_eq!(full.slot_for_checked(7), Some(7));
        let state = Arena {
            id: 2,
            kind: ArenaKind::State { len: 4096 },
            format: KvFormat::F16,
            n_kv: 1,
            head_dim: 1,
            bytes: 8192,
        };
        assert_eq!(state.slot_for(123), 0);
        assert_eq!(state.slot_for_checked(999), Some(0));
    }

    #[test]
    fn inkling_plan_visits_arenas_and_bytes() {
        let cfg = InklingConfig::inkling2_mini();
        let plan = KvPlan::from_inkling(&cfg, 4096, KvFormat::F16, Share::PerPass);
        assert_eq!(plan.visits.len(), 48);
        // Visit order matches the config schedule exactly.
        for (v, (layer, pass)) in plan.visits.iter().zip(cfg.visits()) {
            assert_eq!((v.1, v.2), (layer, pass));
            assert!(v.3 < plan.arenas.len());
        }
        // Per-pass: every visit pair gets its own arena.
        assert_eq!(plan.arenas.len(), 48);
        // Layers 5/11/17/23 are full attention, the rest slide.
        for (v, (layer, _)) in plan.visits.iter().zip(cfg.visits()) {
            let kind = plan.arenas[v.3].kind;
            if cfg.is_full_attn(layer) {
                assert_eq!(kind, ArenaKind::Full { capacity: 4096 });
            } else {
                assert_eq!(kind, ArenaKind::Sliding { window: cfg.swa as usize });
            }
        }
        // Token stride: K and V rows over all kv heads, F16.
        let stride = 2 * cfg.n_head_kv as usize * cfg.head_dim as usize * 2;
        let slide = &plan.arenas[0];
        assert_eq!(slide.bytes_per_token(), stride);
        assert_eq!(slide.bytes, stride * cfg.swa as usize);
        let full = plan
            .arenas
            .iter()
            .find(|a| matches!(a.kind, ArenaKind::Full { .. }))
            .expect("full arena exists");
        assert_eq!(full.bytes, stride * 4096);
        assert_eq!(plan.total_bytes(), plan.arenas.iter().map(|a| a.bytes).sum::<usize>());
    }

    #[test]
    fn loop_shared_collapses_passes() {
        let cfg = InklingConfig::inkling2_mini();
        let plan = KvPlan::from_inkling(&cfg, 512, KvFormat::F16, Share::LoopShared);
        // 24 physical layers, one arena each.
        assert_eq!(plan.arenas.len(), cfg.n_layer as usize);
        // Every visit of a loop layer points at the same arena.
        let mut per_layer = std::collections::HashMap::new();
        for (_, layer, _, arena) in &plan.visits {
            let prev = per_layer.insert(layer, *arena);
            if let Some(prev) = prev {
                assert_eq!(prev, *arena, "layer {layer} shares one arena");
            }
        }
    }

    #[test]
    fn qwen4_plan_states_and_full_tiers() {
        let cfg = Qwen4Config::qwen4_35b_a3b();
        let plan = KvPlan::from_qwen4(&cfg, 32_768, KvFormat::F16);
        assert_eq!(plan.arenas.len(), cfg.n_layer as usize);
        for (i, arena) in plan.arenas.iter().enumerate() {
            #[expect(clippy::cast_possible_truncation, reason = "test indices are small")]
            let il = i as u32;
            if cfg.is_recurrent(il) {
                #[expect(clippy::cast_possible_truncation, reason = "test sizes are small")]
                let state_len = cfg.ssm_state_len() as usize;
                assert!(matches!(arena.kind, ArenaKind::State { len } if len == state_len));
                #[expect(clippy::cast_possible_truncation, reason = "test sizes are small")]
                let state_bytes = cfg.ssm_state_len() as usize * 2;
                assert_eq!(arena.bytes, state_bytes);
            } else {
                assert_eq!(arena.kind, ArenaKind::Full { capacity: 32_768 });
                assert_eq!(arena.bytes_per_token(), 2 * 2 * 256 * 2);
            }
        }
        assert!(plan.total_bytes() > 0);
    }

    #[test]
    fn extreme_context_saturates_instead_of_wrapping() {
        let cfg = InklingConfig::inkling2_mini();
        let plan = KvPlan::from_inkling(&cfg, usize::MAX, KvFormat::F16, Share::PerPass);
        assert!(plan.total_bytes() > 0, "saturated, not wrapped");
        let full = plan
            .arenas
            .iter()
            .find(|a| matches!(a.kind, ArenaKind::Full { .. }))
            .expect("full arena");
        assert_eq!(full.bytes, usize::MAX);
    }

    #[test]
    fn swa_cells_round_up_to_pages() {
        let cfg = InklingConfig::inkling2_mini();
        let plan = KvPlan::from_inkling(&cfg, 64, KvFormat::F16, Share::PerPass);
        assert_eq!(plan.swa_cells(1024, 256), 1024);
        assert_eq!(plan.swa_cells(1025, 256), 1280);
        assert_eq!(plan.swa_cells(100, 0), 100, "no paging: exact window");
    }

    #[test]
    fn page_alloc_lifo_and_rollback() {
        let mut pages = PageAlloc::new(4);
        assert_eq!(pages.alloc(), Some(0));
        assert_eq!(pages.alloc(), Some(1));
        assert_eq!(pages.live(), 2);
        pages.free_page(0);
        assert_eq!(pages.alloc(), Some(0), "LIFO reuse");
        // Mark, allocate the draft, roll the draft back.
        let mark = pages.mark();
        assert_eq!(pages.alloc(), Some(2));
        assert_eq!(pages.alloc(), Some(3));
        assert_eq!(pages.live(), 4);
        assert!(pages.alloc().is_none(), "pool exhausted");
        pages.rollback(mark);
        assert_eq!(pages.live(), 2);
        assert_eq!(pages.alloc(), Some(2), "rolled-back pages come back");
        assert_eq!(pages.alloc(), Some(3));
        assert!(pages.alloc().is_none());
        // A free after the mark is undone by the rollback: the page returns
        // to its pre-draft owner and the free list shrinks back.
        let mark2 = pages.mark();
        pages.free_page(1);
        assert_eq!(pages.live(), 3);
        pages.rollback(mark2);
        assert_eq!(pages.live(), 4);
        assert!(pages.alloc().is_none(), "page 1 is live again, not free");
    }

    #[test]
    fn qsa_index_blocks_scores_and_top_k() {
        let mut idx = QsaIndex::new(64, 8, 2);
        assert_eq!(idx.block_size(), 64);
        // 200 tokens on layer 0 -> blocks 0..=3 live.
        for pos in 0..200 {
            let b = idx.append(0, pos);
            #[expect(clippy::cast_possible_truncation, reason = "test positions are small")]
            let want = pos as u32 / 64;
            assert_eq!(b, want);
        }
        assert_eq!(idx.live_blocks(0), 4);
        assert_eq!(idx.live_blocks(1), 0);
        for (b, s) in [(0u32, 0.5), (1, 2.0), (2, -1.0), (3, 1.0)] {
            idx.set_score(0, b, s);
        }
        assert_eq!(idx.top_k(0, 2), vec![(1, 2.0), (3, 1.0)]);
        assert_eq!(idx.top_k(0, 99).len(), 4, "k clamps to live blocks");
        assert_eq!(idx.top_k(1, 4), vec![]);
    }

    #[test]
    #[should_panic(expected = "not live")]
    fn qsa_index_rejects_scores_for_dead_blocks() {
        let mut idx = QsaIndex::new(64, 8, 1);
        idx.set_score(0, 3, 1.0);
    }
}
