use inkwell_core::Result;
use inkwell_cuda::graph::Graph;
use inkwell_cuda::stream::CudaStream;

use super::profile;

/// Per-layer static segments captured as CUDA graphs (`INKWELL_Q4_GRAPHS=1`).
///
/// A segment's kernels are pointer-stable across passes (scratch planes,
/// weights and per-layer state live at fixed addresses), so a capture taken
/// on a segment's first use replays for every later pass of the same row
/// count: one graph launch replaces ~10-20 host-side kernel launches per
/// segment. Everything input-dependent — positions, router draws, the pager
/// fills, the attention indexer's host round trips — stays outside the
/// segments, between them, in stream order.
#[derive(Debug, Default)]
pub struct GraphCache {
    /// graphs on?
    on: bool,
    /// `(layer, segment, rows)` -> captured segment
    map: std::collections::HashMap<(u32, u8, usize), Graph>,
    /// `(layer, segment, rows)` -> seen count before capture (avoids capturing
    /// one-shot `rows` widths such as a final `rows=1` tail token)
    seen: std::collections::HashMap<(u32, u8, usize), u8>,
}

impl GraphCache {
    /// Arm from the environment (off under the profiler: a stream sync
    /// inside a capture is illegal, and the marks sync).
    #[must_use]
    pub fn from_env() -> Self {
        let on = inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.qwen4().graphs) && !profile::on();
        Self { on, map: std::collections::HashMap::new(), seen: std::collections::HashMap::new() }
    }

    /// Graphs active?
    #[must_use]
    pub fn on(&self) -> bool { self.on }
}

/// Run one static segment: replay its graph when one exists, capture +
/// launch on second use for trunk segments (first use for drafter segments),
/// or run bare when graphs are off or during prefill.
#[expect(clippy::fn_params_excessive_bools, reason = "`active` is the prefill-vs-decode arm, one call site per segment")]
pub(in crate::qwen4) fn run_seg(
    cache: &mut GraphCache, key: (u32, u8, usize), stream: &CudaStream,
    active: bool, seg: impl FnOnce() -> Result<()>,
) -> Result<()> {
    if !cache.on || !active {
        return seg();
    }
    if let Some(g) = cache.map.get(&key) {
        return g.launch(stream);
    }
    if key.0 != u32::MAX {
        let count = cache.seen.entry(key).or_insert(0);
        if *count == 0 {
            *count = 1;
            return seg();
        }
    }
    let g = Graph::capture(stream, seg)?;
    g.launch(stream)?;
    cache.map.insert(key, g);
    Ok(())
}
