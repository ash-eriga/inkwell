//! Weight loading and static geometry for the Qwen4-35B-A3B EXL3 checkpoint.
//!
//! The loader walks the checkpoint's tensor map once (the `inkwell-st`
//! classification already grouped it), uploads every device-resident weight
//! through the pinned ring, dequantizes the small F16/BF16 vectors to F32 on
//! the host, and derives the routed-expert slot geometry the `MoE` pager
//! banks are sized from. Routed experts are *not* resident: the loader only
//! records their byte geometry; the pager fills VRAM slots on demand.

use std::path::Path;

use inkwell_core::runtime_config::RuntimeConfig;
use inkwell_core::{Error, Exl3K, Qwen4Config, Result};
use inkwell_cuda::arena::{DeviceSlice, PinnedRing, VramArena};
use inkwell_cuda::exl3::Rate;
use inkwell_cuda::stream::CudaStream;
use inkwell_cuda::sys;
use inkwell_st::{Exl3Tensor, ModelDir, StDType, TensorEntry};

use super::moe;
use crate::lora::LoraAttach;

/// `model.language_model.layers.{L}.{rest}`
fn lname(l: u32, rest: &str) -> String {
    format!("model.language_model.layers.{l}.{rest}")
}

mod layout;
pub use layout::{Exl3W, F16W, F32W, LayerW, PleW, GlobalW, MtpW, ProjGeom, ExpertGeom, align256, draft_head, rate_of};

/// Everything the engine keeps from the checkpoint: device weights, the
/// opened directory (embedding + ngram reads stay zero-copy on its mmaps),
/// and the expert geometry.
#[derive(Debug)]
pub struct Weights {
    /// opened checkpoint directory
    pub dir: ModelDir,
    /// resolved config (vocab filled from the checkpoint)
    pub config: Qwen4Config,
    /// per-trunk-layer weights
    pub layers: Vec<LayerW>,
    /// global weights
    pub global: GlobalW,
    /// the MTP node
    pub mtp: MtpW,
    /// per-trunk-layer expert geometry
    pub expert_geom: Vec<ExpertGeom>,
    /// MTP expert geometry (uniform across its 256 experts)
    pub mtp_expert_geom: ExpertGeom,
    /// device bytes the resident weights occupy (the VRAM plan's floor)
    pub weight_bytes: usize,
}

/// Narrow to `i32` for kernel ABIs after a range check at the call site.
#[must_use]
pub fn n32(v: usize) -> i32 {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "callers validate shapes well below i32::MAX before calling"
    )]
    {
        v as i32
    }
}

/// Narrow a stored byte or element count to `usize`.
#[must_use]
pub fn nlen(v: u64) -> usize {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a mapped checkpoint tensor cannot exceed the process address space"
    )]
    {
        v as usize
    }
}

/// Narrow to `u32` for ring-position style ABIs.
#[must_use]
pub fn u32n(v: usize) -> u32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "callers validate positions well below u32::MAX before calling"
    )]
    {
        v as u32
    }
}

/// Exact `f16` bits -> `f32`.
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (u32::from(bits) >> 10) & 0x1f;
    let man = u32::from(bits) & 0x3ff;
    match exp {
        0 if man != 0 => {
            // Subnormal: value = man * 2^-24, normalized as
            // 1.frac * 2^(bl-1-24) with `bl` the bit length of `man`.
            let bl = 32 - man.leading_zeros(); // 1..=10
            let bl = bl.cast_signed();
            let frac = man - (1 << (bl - 1));
            let m = frac << (24 - bl);
            let biased = 102 + bl; // 127 - 24 + bl - 1
            #[expect(clippy::cast_sign_loss, reason = "biased is 103..=112")]
            let biased = biased as u32;
            f32::from_bits(sign | (biased << 23) | m)
        }
        0 => f32::from_bits(sign), // zero
        0x1f => f32::from_bits(sign | 0x7f80_0000 | (man << 13)),
        e => {
            let e = e.cast_signed();
            #[expect(clippy::cast_sign_loss, reason = "result exponent is >= 112 > 0")]
            let biased = (e + 112) as u32;
            f32::from_bits(sign | (biased << 23) | (man << 13))
        }
    }
}

#[test]
fn binary16_conversion_matches_all_finite_values() {
    for bits in 0..=u16::MAX {
        let exponent = i32::from((bits >> 10) & 31);
        let fraction = bits & 1023;
        if exponent == 31 { continue; }
        let magnitude = if exponent == 0 {
            f32::from(fraction) * 2f32.powi(-24)
        } else {
            f32::from(1024 + fraction) * 2f32.powi(exponent - 25)
        };
        let expected = if bits & 0x8000 == 0 { magnitude } else { -magnitude };
        assert_eq!(f16_to_f32(bits).to_bits(), expected.to_bits(), "{bits:#06x}");
    }
}

impl Weights {
    /// Open `dir`, resolve the config, and upload every resident weight along
    /// with the configured `LoRA` adapter's pairs.
    ///
    /// # Errors
    /// [`Error::Format`] when the checkpoint does not match the Qwen4
    /// layout; [`Error::Cuda`] on transfer failure; any adapter load error,
    /// including one that matches no weight.
    pub fn load(
        dir: &Path,
        ring: &mut PinnedRing,
        arena: &mut VramArena,
        h2d: &CudaStream,
    ) -> Result<Self> {
        let lora = LoraAttach::from_policy(RuntimeConfig::global()?.lora())?;
        let md = ModelDir::open(dir)?;
        // The Engram table is read ~500 B/token at random offsets; random
        // advice stops readahead from caching unused neighbourhoods of a
        // 10 GB sparse table.
        if let Some(ng) = md.ngram.as_ref() {
            for &t in &ng.shards {
                // ng.shards holds tensor-table ids of the shard headers,
                // not shard-file indices.
                let shard = md.tensors()[t as usize].shard as usize;
                md.advise_shard(shard, memmap2::Advice::Random)?;
            }
        }
        let mut config = Qwen4Config::qwen4_35b_a3b();
        let svh = md
            .tensor("lm_head.svh")
            .ok_or_else(|| Error::Format("lm_head.svh missing".to_owned()))?;
        config.vocab = svh.shape[0];
        config.validate()?;

        let mut up = Uploader {
            md: &md,
            ring,
            arena,
            h2d,
            pending: 0,
            lora,
        };
        let n_layer = config.n_layer;
        let layers = (0..n_layer)
            .map(|l| up.load_layer(l, config.is_recurrent(l)))
            .collect::<Result<Vec<_>>>()?;
        let global = up.load_global()?;
        let mtp = up.load_mtp()?;
        let expert_geom = (0..n_layer)
            .map(|l| up.expert_geom(l, false))
            .collect::<Result<Vec<_>>>()?;
        let mtp_expert_geom = up.expert_geom(0, true)?;
        up.finish()?;
        up.lora.finish("qwen4")?;
        // Host pages of device-resident weights are dead weight against the
        // process's memory cap: after load only the routed-expert tier, the
        // MTP expert tier (pager fills) and the embedding table (per-token
        // gathers) are re-read from the mmaps; drop the rest so the expert
        // tier keeps the page cache. With RAM to spare for the whole expert
        // tier, keep them instead: the next start then skips the disk.
        let expert_bytes = expert_geom.iter().map(ExpertGeom::total_slot).sum::<usize>()
            .saturating_mul(config.n_expert as usize);
        if moe::drops_page_cache(expert_bytes)? {
            let uploaded = md.tensors().iter().filter(|t| {
                !t.name.contains(".mlp.experts.") && !t.name.contains("embed_tokens")
            });
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            md.advise_dontneed_tensors(uploaded);
            #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
            for t in uploaded {
                md.drop_tensor_pages(t)?;
            }
        }
        // (A WILLNEED prefault of the expert tier was tried here and
        // reverted: under the 9 GiB cgroup cap the kernel evicts the pages
        // again before they are read, so the 6 GB pass is pure wasted IO.)
        let weight_bytes = arena.used();
        Ok(Self {
            dir: md,
            config,
            layers,
            global,
            mtp,
            expert_geom,
            mtp_expert_geom,
            weight_bytes,
        })
    }

    /// Per-layer expert byte geometry for the pager.
    #[must_use]
    pub fn pager_layout(&self) -> inkwell_pager::ExpertLayout {
        inkwell_pager::ExpertLayout {
            bytes_per_expert: self.expert_geom.iter().map(ExpertGeom::total_slot).collect(),
            n_expert: self.config.n_expert as usize,
            n_expert_used: self.config.n_expert_used as usize,
        }
    }
}

impl ExpertGeom {
    /// Total slot bytes.
    #[must_use]
    pub fn total_slot(&self) -> usize {
        self.total
    }
}

mod uploader;
use uploader::Uploader;
