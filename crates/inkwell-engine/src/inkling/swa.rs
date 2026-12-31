//! Sliding-window KV row helpers for the bounded SWA ring arenas.

use inkwell_core::Result;

use super::InklingEngine;

impl InklingEngine {
    /// Sliding-window arena row of the current position.
    pub(super) fn swa_row(&self) -> usize {
        self.pos as usize - self.swa_base
    }

    /// Row of the first appended sliding-window row. The arenas are sized by
    /// [`inkwell_core::inkling_swa_cap`], and the kernels wrap writes modulo
    /// their capacity, so no host compaction is needed before an append.
    pub(super) fn reserve_swa_rows(&mut self, _n_append: usize) -> Result<usize> {
        Ok(self.swa_row())
    }
}
