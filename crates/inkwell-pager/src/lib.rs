//! Expert pager: the single expert pool for the `MoE` tier (V0.1 kept a
//! duplicate of this in the runner; V0.2 owns exactly one).
//!
//! A frequency-class LRU over expert slots, ported from the
//! `llama-moe-cache` design: the GPU (or a host tier) holds `n_slots`
//! expert-sized banks; `slot_map[layer * n_expert + expert]` gives the
//! bank or `NONE`. Hits are counted in usage classes
//! `class = floor(log2(uses))`, and evictions always take the LRU of
//! the lowest populated class — frequently reused experts survive.
//! The online hit counters replace V0.1's per-quant fitted table.
//!
//! Two fill paths, like upstream:
//! - demand fills: experts selected for the current token, batched so
//!   consecutive experts land in consecutive slots (one H2D upload);
//! - speculative prefetch: during the MTP draft stage the link is idle,
//!   so the pager fills the *predicted* experts of upcoming layers
//!   into free/cold slots, bounded by a byte budget.

/// Slot value meaning "not cached".
pub const NONE: u32 = u32::MAX;

mod layout;
mod pager;

pub use layout::ExpertLayout;
pub use pager::Pager;
