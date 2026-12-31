//! Native CUDA 0-bit-diff parity suite for Inkling speculative `B = 2..=4` kernels.

#![allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_ptr_alignment,
    clippy::too_many_lines,
    clippy::items_after_statements,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::unreadable_literal,
    reason = "synthetic GPU parity test harness mirrors kernel ABI and shapes"
)]

mod common;

#[allow(dead_code)]
#[path = "../src/refops.rs"]
mod refops;

#[path = "spec_parity/attn_loopcd.rs"]
mod attn_loopcd;
#[path = "spec_parity/attn_swa_ring.rs"]
mod attn_swa_ring;
#[path = "spec_parity/exl3_moe.rs"]
mod exl3_moe;
#[path = "spec_parity/glue.rs"]
mod glue;
#[path = "spec_parity/helpers.rs"]
mod helpers;
