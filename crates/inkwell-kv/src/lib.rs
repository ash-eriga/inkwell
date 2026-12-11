//! KV cache: preallocated paged arenas and the SWA ring, FP16 exact by
//! default with `E4M3`/`Q8_0` behind validated flags (DESIGN §6). One batched
//! append per visit-group replaces V0.1's 48 per-token ggml dispatches.

use inkwell_core::KvFormat;

/// One layer's KV arena: paged, format-typed, sized at load.
#[derive(Debug)]
pub struct KvLayer {
    /// storage format
    pub format: KvFormat,
    /// page count
    pub pages: u32,
    /// cells per page
    pub page_cells: u32,
}

/// The whole cache: one arena per layer visit.
#[derive(Debug, Default)]
pub struct KvCache {
    /// one arena per layer visit, in schedule order
    pub layers: Vec<KvLayer>,
}

impl KvCache {
    /// Cells a sliding-window layer retains.
    #[must_use]
    pub fn swa_cells(&self, window: u32, page_cells: u32) -> u32 {
        window.div_ceil(page_cells) * page_cells
    }
}
