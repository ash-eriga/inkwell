//! f64 refops for the ported Qwen4 kernels: hyper-connections, `DeltaNet`
//! step/multi/rollback, gated RMS norm, QSA top-k, exact GQA decode/prefill
//! attention, PLE finish, and the MoE route/combine. Same rounding contract
//! as the parent module.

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
