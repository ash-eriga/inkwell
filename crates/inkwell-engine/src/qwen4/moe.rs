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

use super::profile;
use super::state::{nky_of, Scratch};
use super::weights::{ExpertGeom, Weights};

mod host;
pub use host::{ExpertSources};
pub(super) use host::{host_reserve, mem_available};
mod preload;
pub(super) use preload::drops_page_cache;
mod cold;
mod dispatch;
pub use dispatch::{Route, read_route_ids, resolve_route, route_ids, experts_forward};
pub(in crate::qwen4) use dispatch::{NO_FUSED, fused_supported};
pub(super) const NP_MAX: usize = 5;
/// Completion events a layer's fill stream can split into for overlap.
pub const MAX_FILL_CHUNKS: usize = 4;
mod fused;
mod wave;
use fused::run_fused;
mod panel;
pub(crate) use panel::{fill_block};
use panel::{d2h_i32, expert_chain, grouped_cap_for, grouped_batches, run_panel_chunked};
mod pooled;
pub(in crate::qwen4) use pooled::dispatch_pooled;
mod fills;
pub(crate) use fills::{ChunkSink, stage_fills, stage_fills_streaming, stage_expert_pub};
#[cfg(test)]
mod tests;
