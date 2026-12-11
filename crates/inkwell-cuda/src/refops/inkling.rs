//! f64 refops for the ported Inkling kernels: GQA3 exact decode/prefill
//! attention, KV append/ring, E4M3 quant path, and the loop glue. Same
//! rounding contract as the parent module.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::must_use_candidate,
    clippy::missing_panics_doc,
    clippy::too_many_arguments,
    clippy::needless_range_loop
)]
