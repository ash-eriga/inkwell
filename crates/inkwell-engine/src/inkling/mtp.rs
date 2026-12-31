//! Zero-VRAM-tax DSpark MTP drafter for Inkling-2-Mini (`mtp.safetensors`).
//!
//! Key VRAM optimizations for GTX 1060 6 GB (`sm_61`):
//! - Keeps `markov_head.markov_w1.weight` (BF16 `[201024, 256]`, `98.16 MiB`) in
//!   **host mmap**; each Markov step uploads only 1 row (1 KiB after widening).
//! - Shares **one** EXL3 scratch slab across all 29 EXL3 weights (saves ~85 MiB).
//! - Stores MTP context KV in **FP16** ring buffers (`1024` rows for `l=0,2`,
//!   `max_ctx.min(2048)` for `l=1` -> `12-16 MiB`).
//! - Projects `u2` through the target engine's **already-resident `unembed`**
//!   (`0 MiB` extra VRAM).
//!
//! Exact reference math: `opt/kbench/drafter/acceptance_proxy.cu`.

mod config;
mod forward;
mod load;
mod safetensors;
mod sample;

pub(super) use config::{InkSpecConfig, SpecMode};
pub(super) use load::MtpDrafter;

pub(super) const H: usize = 2304;
pub(super) const NH: usize = 24;
pub(super) const NKV: usize = 8;
pub(super) const HD: usize = 128;
pub(super) const FF: usize = 9216;
pub(super) const RANK: usize = 256;
pub(super) const RNN_IN: usize = 2 * RANK + 2 * H; // 5120
pub(super) const VOCAB: usize = 200_058;
pub(super) const LOGITS_PAD: usize = 201_088;
pub(super) const EPS: f32 = 1e-6;
pub(super) const THETA: f32 = 1e6;
pub(super) const WINDOW: usize = 1024;
pub(super) const N_LAYERS: usize = 3;
