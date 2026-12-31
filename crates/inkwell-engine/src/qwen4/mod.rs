//! The Qwen4-35B-A3B EXL3 engine: load, prefill, decode, and M=2..4 `MTP-3`
//! speculative verify with prefix-closed rollback.
//!
//! Layout: [`weights`] loads the checkpoint onto the device; [`state`] holds
//! everything that survives between tokens; [`step`] is the layer-stack
//! pass; [`moe`] dispatches routed experts through the pager banks; [`ple`]
//! runs the Engram layer; [`prefill`] is the chunked exact pass; [`mtp`] is
//! the drafter and the verify group; [`glue`] holds the fused-glue call
//! sites.

mod dfly2;
pub mod glue;
pub mod moe;
pub mod mtp;
pub mod ple;
pub mod prefill;
pub mod profile;
pub mod state;
mod kv_ram;
pub mod step;
pub mod weights;

#[cfg(test)]
mod tests;
use inkwell_core::{Error, Result};
use inkwell_cuda::arena::{mib, DeviceSlice, PinnedRing, VramArena};
use inkwell_cuda::qwen4 as k;
use inkwell_cuda::stream::CudaEvent;
use inkwell_cuda::{GpuContext, StreamPool};
use inkwell_pager::Pager;
use inkwell_sampler::{Penalties, Rng, Sampler, SamplerScratch};

use crate::ModelConfig;

pub use moe::ExpertSources;
pub use state::{MTP_CELL, MTP_KV_POS, QSA_ROW, Scratch};
pub use weights::Weights;
use weights::nlen;

/// Headroom left after the engine's peak planned allocations.
const VRAM_RESERVE_MB: usize = 1024;


fn vram_ceiling(total: usize, cap_mb: Option<usize>, reserve_mb: Option<usize>) -> usize {
    cap_mb.map_or_else(
        || total.saturating_sub(mib(1).saturating_mul(reserve_mb.unwrap_or(VRAM_RESERVE_MB))),
        |mb| mib(1).saturating_mul(mb).min(total),
    )
}

fn perm_budget(free: usize, total: usize, ceiling: usize, fixed_scratch: usize) -> usize {
    ceiling
        .saturating_sub(total.saturating_sub(free))
        .min(free)
        .saturating_sub(fixed_scratch)
}

#[test]
fn perm_budget_counts_existing_usage_and_fixed_scratch_once() {
    let total = mib(6057);
    let ceiling = vram_ceiling(total, None, None);
    assert_eq!(ceiling, mib(5033));
    for (used, expected) in [(0, 4643), (800, 3843), (1200, 3443)] {
        let budget = perm_budget(total - mib(used), total, ceiling, mib(390));
        assert_eq!(budget, mib(expected));
        assert_eq!(mib(used + 390) + budget, ceiling);
    }
    assert_eq!(vram_ceiling(total, None, Some(512)), mib(5545));
    assert_eq!(vram_ceiling(total, Some(4800), Some(512)), mib(4800));
    assert_eq!(vram_ceiling(total, Some(9000), Some(512)), total);
    assert_eq!(perm_budget(total - mib(800), total, mib(800), mib(390)), 0);
}

/// Per-step scratch arena budget. The planes need ~20 MB at `MAX_ROWS=4`;
/// the arena reserves its cap eagerly, so the cap itself is VRAM.
const SCRATCH_CAP: usize = 40 * 1024 * 1024;

/// Maximum number of speculative proposals.
pub const MAX_DRAFTS: usize = 4;
/// Verify includes the anchor before the draft proposals.
pub const MAX_VERIFY_ROWS: usize = MAX_DRAFTS + 1;
/// Maximum number of rows held by decode scratch.
pub const MAX_ROWS: usize = MAX_VERIFY_ROWS;

/// The loaded Qwen4 engine.
pub struct Engine {
    mtp_embed_cache: Vec<Option<(u32, Box<[u8; 4096]>)>>,
    /// checkpoint weights (owns the directory mmap)
    pub w: Weights,
    /// device + the three streams
    pub gpu: GpuContext,
    /// persistent arena: weights, states, KV, banks
    pub perm: VramArena,
    /// per-step scratch arena (recycled between passes)
    pub scratch_a: VramArena,
    /// scratch planes
    pub scratch: Scratch,
    /// pinned staging ring
    pub ring: PinnedRing,
    /// pinned staging for the MTP draft chain: slot-based H2D uploads and
    /// spin-read token readbacks that never drain the compute stream
    /// mid-chain. Reset once per verify group, after its verdict sync.
    pub chain_ring: PinnedRing,
    logit_scratch: Vec<f32>,
    /// device state slices
    pub plan: Plan,
    /// routed-expert pager (trunk)
    pub pager: Pager,
    /// trunk experts' cached tensor entries
    pub sources: ExpertSources,
    /// MTP drafter's pager
    pub mtp_pager: Pager,
    /// MTP node experts' cached tensor entries
    pub mtp_sources: ExpertSources,
    /// session state
    pub sess: Sess,
    /// completed prefix checkpoints of the live session
    prefix: Option<ladder::PrefixLadder>,
    /// most checkpoints `prefix` may hold (`INKWELL_Q4_PREFIX_SLOTS`)
    prefix_slots: usize,
    /// host copy of a long session displaced by an unrelated request
    stash: Option<stash::SessionStash>,
    /// shortest checkpoint worth stashing; `None` disables the stash
    stash_min_tokens: Option<usize>,
    /// the token sampler
    pub sampler: Sampler,
    /// repetition and presence penalties applied before sampling
    pub penalties: Penalties,
    /// the sampler's random source
    pub rng: Rng,
    /// the sampler's scratch buffers
    pub samp_scratch: SamplerScratch,
    /// speculative drafts per group (1..=3)
    pub drafts: usize,
    /// live draft-depth policy; `None` when `INKWELL_MTP_DRAFTS` fixes the depth
    pub(crate) mtp_adaptive: Option<mtp::Adaptive>,
    min_draft_prob: f64,
    block_verify: bool,
    reclaim_mtp: bool,
    prefill_rows: usize,
    /// force every draft to be rejected (the exactness gate)
    pub force_reject: bool,
    /// the h2d-completion event the `MoE` miss copies are ordered by
    pub h2d_ev: CudaEvent,
    /// per-chunk fill completion events for overlapped `MoE` decode
    pub h2d_evs: Vec<CudaEvent>,
    /// optional DFly2-QSA INT4 block drafter (replaces the native MTP node)
    pub(crate) dfly2: Option<dfly2::Dfly2>,
    /// host-pager fills accumulated during the current verify group
    pub(crate) group_fills: std::sync::atomic::AtomicU64,
}

impl Drop for Engine {
    fn drop(&mut self) {
        // Drain every stream before VramArena frees VRAM and before the
        // CudaStreams destroy their handles: queued kernels and copies may
        // still reference both the arena and the streams.
        let _ = self.gpu.streams.compute.synchronize();
        let _ = self.gpu.streams.h2d.synchronize();
        let _ = self.gpu.streams.aux.synchronize();
        if let Some(work) = &self.plan.kv_ram_work {
            // The writeback copy stream reads from the persistent arena.
            let _ = work.synchronize();
        }
    }
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The arenas, ring and streams own raw handles: report the shape only.
        f.debug_struct("Engine")
            .field("n_layer", &self.w.config.n_layer)
            .field("weight_bytes", &self.w.weight_bytes)
            .field("drafts", &self.drafts)
            .field("force_reject", &self.force_reject)
            .finish_non_exhaustive()
    }
}

/// Device state slices, all permanent.
#[derive(Debug)]
pub struct Plan {
    kv_ram_work: Option<kv_ram::Work>,
    kv_ram_rows: usize,
    ctx_cap: usize,
    /// recurrent layers' `DeltaNet` state / conv ring / pending / snapshots
    pub rec: Vec<Option<state::RecState>>,
    /// full-attention layers' KV + QSA store
    pub attn: Vec<Option<state::AttnState>>,
    /// trunk expert bank
    pub bank: DeviceSlice,
    shared_bank: Option<DeviceSlice>,
    /// byte stride of one trunk expert's bank slot
    pub slot_bytes: usize,
    /// MTP expert bank
    pub mtp_bank: DeviceSlice,
    /// byte stride of one MTP expert's bank slot
    pub mtp_slot_bytes: usize,
    /// MTP drafter KV ring (`MTP_KV_POS` cells of `MTP_CELL` bytes)
    pub mtp_kv: DeviceSlice,
    /// attention split scratch
    pub attn_scr: DeviceSlice,
    /// `RoPE` inverse frequencies (`n_rot / 2` f64)
    pub freq: DeviceSlice,
    /// the flat KV's block table (one page at 0)
    pub bt: DeviceSlice,
    /// identity cell list (`cap` i32) for dense attends
    pub ids_identity: DeviceSlice,
    /// QSA score plane (`max_pools` f32)
    pub qsa_scores: DeviceSlice,
    /// QSA top-pool ids
    pub qsa_top: DeviceSlice,
    /// a 1.0 f32 (the drafter's entry combine's pass-through weight)
    pub one: DeviceSlice,
    /// the drafter's ring block table (identity: page id = slot)
    pub mtp_bt: DeviceSlice,
    /// PLE device state
    pub ple: Option<ple::PleDev>,
    /// per-row Engram history snapshots (the MTP rollback points)
    pub ple_snaps: Vec<DeviceSlice>,
    /// the drafter's compacted head prefix (`None` scores the whole head)
    pub draft_head: Option<weights::Exl3W>,
    /// the per-layer static segments' CUDA graph cache
    pub graphs: step::GraphCache,
    /// completion event for prefill H2D/compute ordering
    pub(crate) pred_ev: CudaEvent,
    /// target QSA selection rows captured for the DFly2 tap (one per QSA layer)
    pub dfly_sel: [DeviceSlice; 5],
    /// absolute committed row whose QSA selection the next prefill pass captures
    pub dfly_capture_abs: Option<usize>,
    /// capture every sparse row of the next pass (true for verify batches)
    pub dfly_capture_all: bool,
    /// bitmask of QSA layers whose sparse selection was captured
    pub dfly_sel_mask: std::cell::Cell<u32>,
    /// immutable per-row compact NVFP4 tap buffer for wave/eviction mode
    pub(crate) dfly_compact: dfly2::CompactTap,
}

/// Session state.
#[derive(Debug, Default)]
pub struct Sess {
    /// committed tokens
    pub tokens: Vec<u32>,
    prefilled_until: usize,
    /// the last committed residual (host copy, for tooling)
    pub last_res: Vec<f32>,
    /// the drafter's ring: oldest retained slot, retained entries, and the
    /// absolute position of the oldest entry
    pub mtp_head: usize,
    /// retained drafter ring entries
    pub mtp_len: usize,
    /// absolute position of the oldest retained entry
    pub mtp_base: usize,
}

mod ladder;
mod open;
mod prefix;
mod session;
mod stash;

/// Greedy argmax (first index on ties), matching the sampler's greedy arm.
#[must_use]
pub fn argmax(x: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, v) in x.iter().enumerate() {
        if *v > x[best] {
            best = i;
        }
    }
    best
}

mod plan;
pub use plan::{check_geometry, Streams, ctx_capacity, bf16_to_f32};
use plan::{check_context, build_plan};
