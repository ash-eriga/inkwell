//! The MTP drafter (the checkpoint's `mtp.*` node) and the verify group.
//!
//! The drafter runs one full node per proposal: the entry projection off the
//! trunk's four-stream residual, the node's attention half over its own fp16
//! ring, its `MoE` half, and the head — whose argmax is the proposal. A chain
//! of `k` proposals feeds each link the previous node's own output residual.
//!
//! The verify group runs `k + 1` rows (the anchor token plus the drafts)
//! through one layer-major pass, accepts the longest prefix of drafts the
//! trunk's own argmax reproduces, and gives back every store row `a + 1..`
//! touched: KV/QSA marks, the conv rings' per-row snapshots, the Engram
//! history, and the `DeltaNet` pending slots (folded in ascending order for
//! the accepted prefix, which leaves exactly the state `a` committed steps
//! write).

use inkwell_core::{Error, Result};
use inkwell_cuda::arena::{DeviceSlice, PinnedBlock};
use inkwell_cuda::qwen4 as k;
use inkwell_cuda::stream::CudaStream;
use inkwell_cuda::sys;

use std::time::{Duration, Instant};

use super::profile;
use super::state::{MTP_KV_POS, RowMarks};
use super::step;
use super::Engine;

/// Rows of the shared head the drafter scores (`INKWELL_DRAFT_VOCAB`, `0`
/// for the whole head). A proposal the verifier rejects costs nothing but
/// time, so a shorter prefix can only lower acceptance, never change a
/// token.
#[must_use]
pub fn draft_vocab(engine: &Engine) -> usize {
    draft_vocab_rows(engine.w.config.vocab as usize)
}

/// [`draft_vocab`] without an engine handle (the loader needs it first).
#[must_use]
pub(crate) fn draft_vocab_rows(vocab: usize) -> usize {
    let v = inkwell_core::runtime_config::startup_var("INKWELL_DRAFT_VOCAB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(32_768);
    if v == 0 {
        vocab
    } else {
        v.min(vocab)
    }
}

fn victim_count(len: usize, drafts: usize) -> usize {
    (len + drafts).saturating_sub(MTP_KV_POS)
}

#[test]
fn wrap_backup_covers_all_accepted_prefixes() {
    assert_eq!(ALPHA[super::MAX_DRAFTS - 1], "alpha_4");
    assert_eq!(super::MAX_ROWS, 5);
    for len in 8190..=8192 {
        let head = MTP_KV_POS - 2;
        let original: Vec<_> = (0..MTP_KV_POS).collect();
        let mut speculative = original.clone();
        for j in 0..super::MAX_DRAFTS {
            speculative[(head + len + j) % MTP_KV_POS] = usize::MAX;
        }
        for j in 0..victim_count(len, super::MAX_DRAFTS) {
            let slot = (head + j) % MTP_KV_POS;
            speculative[slot] = original[slot];
        }
        for accepted in 0..=super::MAX_DRAFTS {
            let live = len + accepted + 1;
            let evicted = live.saturating_sub(MTP_KV_POS);
            let mut replay = speculative.clone();
            for j in 0..=accepted {
                replay[(head + len + j) % MTP_KV_POS] = 10000 + j;
            }
            for j in evicted..live {
                let slot = (head + j) % MTP_KV_POS;
                assert_eq!(replay[slot], if j < len { original[slot] } else { 10000 + j - len });
            }
        }
    }
}

/// One verify group's outcome.
#[derive(Debug)]
pub struct GroupOut {
    /// the tokens the group committed (the anchor first)
    pub emitted: Vec<u32>,
    /// the trunk's own next token (the next group's anchor)
    pub next: u32,
}

/// Per-position acceptance counter names for the profile dump.
const ALPHA: [&str; super::MAX_DRAFTS] = ["alpha_1", "alpha_2", "alpha_3", "alpha_4"];

// ---------------------------------------------------------------------------
// The drafter's node, on row 0 of the engine's scratch.
// ---------------------------------------------------------------------------

mod input;
pub(crate) use input::{set_res_in, upload_emb};
use input::{upload_emb_async, run_d0, attn_prep_append, attend};
mod finish;
use finish::{HeadOut, run_d1, DraftToken, issue_token_readback};
mod adaptive;
pub(crate) use adaptive::Adaptive;
mod draft;
pub use draft::{draft_chain, push_cell, rollback, reset, fold};
use draft::{CellInput, draft_next, draft_node, undo, defer_fold, push_cell_impl};
mod sample_verify;
mod verify;
pub use verify::{group, group_sampled};
pub(crate) use sample_verify::{can_gpu_topk, penalty_history, Sampling};
pub(crate) use verify::{group_bounded, group_impl};
