//! Sliding-window KV row helpers for the bounded SWA ring arenas.

use inkwell_core::Result;

use super::InklingEngine;

/// Physical ring row for a logical token position.
pub(super) fn swa_ring_row(pos: usize, cap: usize) -> usize {
    if cap == 0 { pos } else { pos % cap }
}

impl InklingEngine {
    /// Logical row of the current position. Kernels reduce it modulo the
    /// bounded ring capacity when they read or append KV rows.
    pub(super) fn swa_row(&self) -> usize {
        self.pos as usize
    }

    /// Logical row of the first appended sliding-window row. The arenas are
    /// sized by [`inkwell_core::inkling_swa_cap`], and the kernels wrap writes
    /// and reads modulo their capacity, so no host compaction is needed.
    pub(super) fn reserve_swa_rows(&mut self, _n_append: usize) -> Result<usize> {
        Ok(self.swa_row())
    }
}

#[cfg(test)]
mod tests {
    use super::swa_ring_row;

    #[test]
    fn ring_row_wraps_logical_positions_modulo_capacity() {
        assert_eq!(swa_ring_row(0, 1280), 0);
        assert_eq!(swa_ring_row(1279, 1280), 1279);
        assert_eq!(swa_ring_row(1280, 1280), 0);
        assert_eq!(swa_ring_row(8192, 1280), 512);
        assert_eq!(swa_ring_row(8192, 0), 8192);
    }
}
