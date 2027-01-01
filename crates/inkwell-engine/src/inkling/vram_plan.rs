//! Pure load-time VRAM estimates for the KV-format decision.
//!
//! `select_kv_format` runs before the remaining fixed allocations, so without
//! these it commits to lossless FP16 KV on a card that then has little VRAM
//! left for the expert pool. Every number mirrors the matching allocator.

use std::path::Path;

use inkwell_core::{InklingConfig, Result};
use inkwell_cuda::inkling::spec::SPEC_MAX_B;
use inkwell_st::ModelDir;

use super::chunk::ChunkScratch;
use super::dflash::DFlashDrafter;
use super::mtp::{InkSpecConfig, MtpDrafter, SpecMode};
use super::residency::max_slot_stride;
use super::scratch::Scratch;
use super::spec::SpecState;
use super::weights::GLUE_TAIL;
use crate::loopcd::Mode as LoopCdMode;

/// Expert-pool VRAM kept beside the configured reserve before Auto prefers
/// lossless FP16 KV. Below this the pool evicts hot experts during decode and
/// stalls on host fills; K8V4's smaller arenas buy more resident experts.
pub(super) const MIN_EXPERT_POOL_HEADROOM: usize = 2_560 << 20;

/// Fixed device bytes allocated after the KV arenas: glue, scratch, LoopCD,
/// prefix checkpoint state, spec/MTP reservation, and chunked-prefill scratch.
pub(super) fn post_kv_bytes(
    cfg: &InklingConfig,
    dir: &Path,
    md: &ModelDir,
    max_ctx: usize,
    prefill_chunk: usize,
    contrast: crate::loopcd::Config,
    spec_cubin_active: bool,
) -> Result<usize> {
    let n_visits = cfg.n_visits() as usize;
    let has_loopcd = contrast.mode != LoopCdMode::Off;
    let hidden_loopcd = contrast.mode == LoopCdMode::Hidden;
    let has_ref_logits = has_loopcd && !hidden_loopcd;
    let scratch = Scratch::size_estimate(max_ctx.max(cfg.swa as usize));
    let glue = (GLUE_TAIL + 3 * 2304 + 48 * 2304) * 4;
    let loopcd = if has_loopcd {
        33 * 2304 * 4 + 201_088 * 4 + 4
            + if contrast.protect && !hidden_loopcd { 25_012 } else { 0 }
    } else {
        0
    };
    let prefix = n_visits * (6 * 1024 + 3 * 2304 + 3 * 2304) * 4;
    let spec = spec_bytes(dir, max_ctx, n_visits, has_loopcd, has_ref_logits, spec_cubin_active);
    let chunk = if prefill_chunk > 0 {
        ChunkScratch::required_bytes(prefill_chunk, hidden_loopcd, max_slot_stride(md)?)
    } else {
        0
    };
    Ok(scratch + glue + loopcd + prefix + spec + chunk)
}

fn spec_bytes(
    dir: &Path,
    max_ctx: usize,
    n_visits: usize,
    has_loopcd: bool,
    has_ref_logits: bool,
    cubin_active: bool,
) -> usize {
    let cfg = InkSpecConfig::from_env_for_dir(dir);
    if cfg.mode == SpecMode::Off || cfg.mode == SpecMode::Ngram || (cfg.auto && !cubin_active) {
        return 0;
    }
    let state = SpecState::size_estimate(cfg.max_k + 1, max_ctx, n_visits, has_loopcd, has_ref_logits);
    let drafter = match cfg.mode {
        SpecMode::Mtp | SpecMode::Hybrid => {
            MtpDrafter::vram_estimate(max_ctx, SPEC_MAX_B, cfg.mtp_nb)
        }
        SpecMode::DFlash2 => DFlashDrafter::vram_estimate(max_ctx, SPEC_MAX_B, cfg.mtp_nb),
        SpecMode::Off | SpecMode::Ngram => 0,
    };
    state.saturating_add(drafter)
}

#[cfg(test)]
mod tests {
    use super::super::mtp::{HD as MTP_HD, MtpDrafter, NKV as MTP_NKV, N_LAYERS as MTP_LAYERS};
    use super::*;

    #[test]
    fn fixed_buffer_estimates_match_allocators() {
        assert_eq!((GLUE_TAIL + 3 * 2304 + 48 * 2304) * 4, 459 * 2304 * 4);
        assert_eq!(48 * (6 * 1024 + 3 * 2304 + 3 * 2304) * 4, 3_833_856);
        let mut mtp = 4 * 2304 * 4;
        for layer in 0..MTP_LAYERS {
            let cap = if layer == 1 { 28_672usize.min(2048).max(1024) } else { 1024 };
            mtp += 2 * cap * MTP_NKV * MTP_HD * 2;
        }
        assert_eq!(MtpDrafter::context_size_estimate(28_672), mtp);
        assert_eq!(MtpDrafter::context_size_estimate(28_672), 16 * 1024 * 1024 + 36_864);
        assert!(DFlashDrafter::context_size_estimate(4096) > 40 << 20);
        assert!(MtpDrafter::vram_estimate(28_672, 4, 4) > 150 << 20);
        assert!(Scratch::size_estimate(28_672) > 6 << 20);
        assert!(Scratch::size_estimate(28_672) < 16 << 20);
    }
}
