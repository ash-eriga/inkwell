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
//!
//! [`Drafter`] is the engine-facing handle over this drafter and the
//! alternative `DFlash` 2 block drafter ([`super::dflash`]).

use std::path::Path;

use inkwell_core::Result;
use inkwell_cuda::{CudaStream, DeviceSlice, PinnedRing};
use inkwell_sampler::{Penalties, Rng, SampleDist, Sampler, SamplerScratch};

use super::dflash::DFlashDrafter;
use super::weights::{Exl3W, Up};

mod config;
mod forward;
mod load;
mod safetensors;
mod sample;

pub(super) use config::{InkSpecConfig, SpecMode};
pub(super) use forward::exl3_rows;
pub(super) use load::MtpDrafter;
pub(super) use safetensors::StFile;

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

/// The loaded model drafter. Both variants consume the same four target taps
/// and are verified by the same ragged target pass.
#[allow(clippy::large_enum_variant, reason = "the engine always holds it boxed")]
pub(in crate::inkling) enum Drafter {
    Mtp(MtpDrafter),
    DFlash2(DFlashDrafter),
}

impl Drafter {
    /// Load the drafter `mode` needs; `None` for modes without a model.
    ///
    /// # Errors
    /// Missing or malformed drafter checkpoint, or CUDA OOM.
    pub(in crate::inkling) fn load(
        mode: SpecMode,
        dir: &Path,
        max_ctx: usize,
        max_b: usize,
        max_nb: usize,
        up: &mut Up,
    ) -> Result<Option<Box<Self>>> {
        Ok(match mode {
            SpecMode::Off | SpecMode::Ngram => None,
            SpecMode::Mtp | SpecMode::Hybrid => {
                Some(Box::new(Self::Mtp(MtpDrafter::load(dir, max_ctx, max_b, max_nb, up)?)))
            }
            SpecMode::DFlash2 => {
                Some(Box::new(Self::DFlash2(DFlashDrafter::load(dir, max_ctx, max_b, max_nb, up)?)))
            }
        })
    }

    /// Target feature tap slab, `[4][max_b][H]` f32.
    pub(in crate::inkling) fn tap_buf(&self) -> DeviceSlice {
        match self {
            Self::Mtp(d) => d.tap_buf,
            Self::DFlash2(d) => d.tap_buf,
        }
    }

    /// Rows per tap in [`Self::tap_buf`].
    pub(in crate::inkling) fn max_b(&self) -> usize {
        match self {
            Self::Mtp(d) => d.max_b,
            Self::DFlash2(d) => d.max_b,
        }
    }

    /// Committed target rows in the drafter's context.
    pub(in crate::inkling) fn ctx_pos(&self) -> usize {
        match self {
            Self::Mtp(d) => d.ctx_pos,
            Self::DFlash2(d) => d.ctx_pos,
        }
    }

    pub(in crate::inkling) fn vram_bytes(&self) -> usize {
        match self {
            Self::Mtp(d) => d.vram_bytes,
            Self::DFlash2(d) => d.vram_bytes,
        }
    }

    pub(in crate::inkling) fn reset(&mut self) {
        match self {
            Self::Mtp(d) => d.reset(),
            Self::DFlash2(d) => d.reset(),
        }
    }

    /// Host snapshot size of the persistent drafter context (`ctx_pos` is
    /// restored explicitly to the checkpoint boundary).
    pub(in crate::inkling) fn save_context(
        &self,
        stream: &CudaStream,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        match self {
            Self::Mtp(d) => d.save_context(stream, out),
            Self::DFlash2(d) => d.save_context(stream, out),
        }
    }

    pub(in crate::inkling) fn restore_context(
        &mut self,
        stream: &CudaStream,
        data: &[u8],
        pos: usize,
    ) -> Result<()> {
        match self {
            Self::Mtp(d) => d.restore_context(stream, data, pos),
            Self::DFlash2(d) => d.restore_context(stream, data, pos),
        }
    }

    /// Append `n_rows` committed tap rows (decode steps and prefill chunks).
    pub(in crate::inkling) fn ctx_append(
        &mut self,
        feats: &DeviceSlice,
        feat_stride: usize,
        n_rows: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        match self {
            Self::Mtp(d) => d.ctx_append(feats, feat_stride, n_rows, stream),
            Self::DFlash2(d) => d.ctx_append(feats, feat_stride, n_rows, stream),
        }
    }

    /// Greedy drafts. `nb_override` sets the block size denoised by the
    /// drafter (default `8` for `DFlash2`, `k + 1` for `Mtp`).
    #[allow(clippy::too_many_arguments, reason = "borrows target embeddings and unembed without copying")]
    pub(in crate::inkling) fn propose(
        &self,
        anchor: u32,
        max_k: usize,
        nb_override: usize,
        conf_ths: [f32; 3],
        target_embed: &[u8],
        target_embed_off: usize,
        target_tok_norm: &[f32],
        target_unembed: &Exl3W,
        softcap: f32,
        up: &mut Up,
        stream: &CudaStream,
    ) -> Result<Vec<u32>> {
        match self {
            Self::Mtp(d) => d.propose(
                anchor, max_k, nb_override, conf_ths, target_embed, target_embed_off,
                target_tok_norm, target_unembed, softcap, up, stream,
            ),
            Self::DFlash2(d) => d.propose(
                anchor, max_k, nb_override, conf_ths, target_embed, target_embed_off,
                target_tok_norm, target_unembed, softcap, up, stream,
            ),
        }
    }

    /// Sampled drafts with their exact proposal distributions.
    #[allow(clippy::too_many_arguments, reason = "borrows target weights, sampler, and pinned rings without copying")]
    pub(in crate::inkling) fn propose_sampled(
        &self,
        anchor: u32,
        max_k: usize,
        nb_override: usize,
        conf_ths: [f32; 3],
        target_embed: &[u8],
        target_embed_off: usize,
        target_tok_norm: &[f32],
        target_unembed: &Exl3W,
        softcap: f32,
        sampler: &Sampler,
        penalties: &Penalties,
        recent: &[u32],
        rng: &mut Rng,
        scratch: &mut SamplerScratch,
        up: &mut Up,
        down: &mut PinnedRing,
        stream: &CudaStream,
    ) -> Result<(Vec<u32>, Vec<SampleDist>)> {
        match self {
            Self::Mtp(d) => d.propose_sampled(
                anchor, max_k, nb_override, conf_ths, target_embed, target_embed_off,
                target_tok_norm, target_unembed, softcap, sampler, penalties, recent,
                rng, scratch, up, down, stream,
            ),
            Self::DFlash2(d) => d.propose_sampled(
                anchor, max_k, nb_override, conf_ths, target_embed, target_embed_off,
                target_tok_norm, target_unembed, softcap, sampler, penalties, recent,
                rng, scratch, up, stream,
            ),
        }
    }
}
