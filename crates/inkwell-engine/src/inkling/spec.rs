//! Bit-exact ragged `B = 2..=4` speculative target verifier for Inkling-2-Mini.
//!
//! When speculative decoding is disabled, `InklingEngine::spec` is `None` (0
//! extra VRAM allocated) and the `B = 1` whole-token graph path runs untouched.
//! When enabled, `reserve` allocates it before the expert pool is sized.
//! Supports both `HostBacking::Pinned` (on-GPU `MoeRaggedPager` + whole-round
//! CUDA graph) and `HostBacking::Paged` (`SmartMemory` desktop mode).

#[cfg(test)]
mod bisect;
mod driver;
mod head;
mod paged;
mod paged_gu;
mod paged_stage;
mod reserve;
mod state;
#[cfg(test)]
mod tests;
mod verify;

pub(super) use paged_stage::{
    finish_down_group, stage_down_group, stage_gu_group, DownJob, H2dJob, MAX_U,
};
pub(super) use reserve::{reserve_spec, SpecReserve, SpecShape};
pub(super) use state::SpecState;

pub(super) const EMB: usize = 2304;
pub(super) const VOCAB: usize = 200_058;
pub(super) const LOGITS_PAD: usize = 201_088;
