//! The direct driver: per-block-kind step functions, prefill, M=4 spec
//! verify, `MoE` dispatch and expert tiering, CUDA-graph capture. No graph
//! builder, no callbacks - the engine launches kernels directly (DESIGN §2).
//! P0 ships the dependency spine and session surface; the step path lands in
//! P1-P3.

pub mod inkling;

use inkwell_core::{InklingConfig, ModelKind, Qwen4Config, Result};

/// Which checkpoint the engine was built for, with its typed config.
#[derive(Debug)]
pub enum ModelConfig {
    /// Inkling-2-Mini EXL3
    Inkling(InklingConfig),
    /// Qwen4-35B-A3B EXL3
    Qwen4(Qwen4Config),
}

impl ModelConfig {
    /// The model family.
    #[must_use]
    pub fn kind(&self) -> ModelKind {
        match self {
            ModelConfig::Inkling(_) => ModelKind::Inkling2Mini,
            ModelConfig::Qwen4(_) => ModelKind::Qwen4_35BA3B,
        }
    }
}

/// One generation session: KV cache, pager, sampler state.
#[derive(Debug, Default)]
pub struct Session {
    /// tokens appended so far
    pub tokens: Vec<u32>,
}

/// The engine over a loaded model.
#[derive(Debug)]
pub struct Engine {
    /// typed model config
    pub config: ModelConfig,
    /// per-request state
    pub session: Session,
}

impl Engine {
    /// Build an engine for a model config. P0 placeholder: weights arrive
    /// with the loader phase.
    ///
    /// # Errors
    /// [`inkwell_core::Error::Config`] when the config fails validation;
    /// [`inkwell_core::Error::Unsupported`] until the P1/P2 phases land.
    pub fn new(config: &ModelConfig) -> Result<Self> {
        match config {
            ModelConfig::Inkling(c) => c.validate()?,
            ModelConfig::Qwen4(c) => c.validate()?,
        }
        Err(inkwell_core::Error::Unsupported(
            "engine step path lands with the P1/P2 phases".to_owned(),
        ))
    }
}
