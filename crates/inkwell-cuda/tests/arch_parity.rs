//! P2/P3 architecture parity suite: every ported Inkling and Qwen4 kernel
//! against its f64 reference implementation (DESIGN §6). The gate is
//! cosine >= 0.99999, SQNR >= 60 dB and entry-wise finiteness agreement on
//! real geometry, non-multiple tail shapes, and extreme inputs; the Qwen4
//! `DeltaNet` tests add exactness gates for the batched multi-row step and the
//! `pending` rollback against committed serial steps.

mod common;

#[path = "arch_parity/inkling.rs"]
mod inkling;
#[path = "arch_parity/inkling_prefill_v8.rs"]
mod inkling_prefill_v8;
#[path = "arch_parity/qwen4.rs"]
mod qwen4;

#[allow(dead_code)]
#[path = "../src/refops.rs"]
mod refops;
