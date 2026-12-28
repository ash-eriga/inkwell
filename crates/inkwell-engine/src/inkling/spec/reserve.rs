//! Load-time VRAM reservation for speculative decoding.

use std::path::Path;

use inkwell_core::Result;
use inkwell_cuda::inkling::spec::SPEC_MAX_B;

use super::super::mtp::{InkSpecConfig, MtpDrafter, SpecMode};
use super::super::weights::Up;
use super::SpecState;

/// Engine shape the verifier workspace is sized from.
#[derive(Clone, Copy)]
pub(in crate::inkling) struct SpecShape {
    pub(in crate::inkling) max_ctx: usize,
    pub(in crate::inkling) n_visits: usize,
    pub(in crate::inkling) has_loopcd: bool,
    pub(in crate::inkling) has_ref_logits: bool,
}

/// Drafter and verifier workspace held before the expert pool is sized.
pub(in crate::inkling) struct SpecReserve {
    pub(in crate::inkling) cfg: InkSpecConfig,
    pub(in crate::inkling) mtp: Option<Box<MtpDrafter>>,
    pub(in crate::inkling) spec: Option<Box<SpecState>>,
    pub(in crate::inkling) bytes: usize,
}

impl SpecReserve {
    fn off(cfg: InkSpecConfig) -> Self {
        Self { cfg: InkSpecConfig { mode: SpecMode::Off, ..cfg }, mtp: None, spec: None, bytes: 0 }
    }
}

/// Allocate everything the configured mode needs, so the expert pool that
/// claims the remaining VRAM is sized around it. A mode the user did not ask
/// for turns itself off, and returns its VRAM, when it cannot run here.
///
/// # Errors
/// An explicitly requested mode that fails to load or allocate.
pub(in crate::inkling) fn reserve_spec(
    dir: &Path,
    shape: SpecShape,
    cubin_active: bool,
    up: &mut Up,
) -> Result<SpecReserve> {
    let cfg = InkSpecConfig::from_env_for_dir(dir);
    // Range-restricted ragged launches exist only in the NVCC cubin, so
    // without it a defaulted mode would fail on its first verify.
    if cfg.mode == SpecMode::Off || (cfg.auto && !cubin_active) {
        return Ok(SpecReserve::off(cfg));
    }
    let mark = up.mark();
    match allocate(dir, shape, cfg, up) {
        Err(e) if cfg.auto => {
            up.rollback(mark);
            eprintln!("inkling: speculative decoding disabled: {e}");
            Ok(SpecReserve::off(cfg))
        }
        reserved => reserved,
    }
}

fn allocate(dir: &Path, shape: SpecShape, cfg: InkSpecConfig, up: &mut Up) -> Result<SpecReserve> {
    let mtp = if matches!(cfg.mode, SpecMode::Mtp | SpecMode::Hybrid) {
        Some(Box::new(MtpDrafter::load(dir, shape.max_ctx, SPEC_MAX_B, cfg.mtp_nb, up)?))
    } else {
        None
    };
    let spec = Box::new(SpecState::alloc(
        cfg.max_k + 1,
        shape.max_ctx,
        shape.n_visits,
        shape.has_loopcd,
        shape.has_ref_logits,
    )?);
    let bytes = spec.bytes + mtp.as_ref().map_or(0, |m| m.vram_bytes);
    Ok(SpecReserve { cfg, mtp, spec: Some(spec), bytes })
}
