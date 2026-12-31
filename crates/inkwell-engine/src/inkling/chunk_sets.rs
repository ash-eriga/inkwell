//! Second copy of the per-chunk state that survives from one visit to the
//! next. With two sets a two-chunk macro-block keeps everything in VRAM.

use inkwell_core::Result;
use inkwell_cuda::DeviceSlice;

use super::chunk::{ChunkScratch, BANK_SLOTS, EMB};

/// Buffers holding one chunk's state between visits.
#[derive(Clone, Copy)]
pub(super) struct ChunkSet {
    pub(super) cur: DeviceSlice,
    pub(super) prelude: DeviceSlice,
    pub(super) bank: DeviceSlice,
    pub(super) bank_outs: DeviceSlice,
    pub(super) fcur_n: DeviceSlice,
    pub(super) tau: DeviceSlice,
    pub(super) snap: Option<DeviceSlice>,
}

impl ChunkSet {
    /// Build a set for `c` tokens from an f32 allocator.
    pub(super) fn alloc_with(
        mut alloc: impl FnMut(usize) -> Result<DeviceSlice>,
        c: usize,
        hidden_loopcd: bool,
    ) -> Result<Self> {
        let emb = c * EMB;
        Ok(Self {
            cur: alloc(emb)?,
            prelude: alloc(emb)?,
            bank: alloc(BANK_SLOTS * emb)?,
            bank_outs: alloc(2 * emb)?,
            fcur_n: alloc(emb)?,
            tau: alloc(c)?,
            snap: if hidden_loopcd { Some(alloc(emb)?) } else { None },
        })
    }

    /// Every allocation of the set.
    pub(super) fn slices(&self) -> impl Iterator<Item = DeviceSlice> {
        [self.cur, self.prelude, self.bank, self.bank_outs, self.fcur_n, self.tau]
            .into_iter()
            .chain(self.snap)
    }
}

impl ChunkScratch {
    fn live_set(&self) -> ChunkSet {
        ChunkSet {
            cur: self.cur,
            prelude: self.prelude,
            bank: self.bank,
            bank_outs: self.bank_outs,
            fcur_n: self.fcur_n,
            tau: self.tau,
            snap: self.loopcd_snap,
        }
    }

    /// State set `ix` (0 or 1), whichever one is selected.
    pub(super) fn set(&self, ix: usize) -> ChunkSet {
        if ix == self.active_set { self.live_set() } else { self.alt }
    }

    /// Make set `ix` (0 or 1) the one the visit kernels read and write.
    pub(super) fn select_set(&mut self, ix: usize) {
        debug_assert!(ix < 2);
        if ix == self.active_set {
            return;
        }
        let next = self.alt;
        self.alt = self.live_set();
        self.cur = next.cur;
        self.prelude = next.prelude;
        self.bank = next.bank;
        self.bank_outs = next.bank_outs;
        self.fcur_n = next.fcur_n;
        self.tau = next.tau;
        self.loopcd_snap = next.snap;
        self.active_set = ix;
    }
}
