//! The direct driver: per-block-kind step functions, prefill, M=4 spec
//! verify, `MoE` dispatch and expert tiering, CUDA-graph capture. No graph
//! builder, no callbacks - the engine launches kernels directly (DESIGN §2).
//! P0 shipped the dependency spine and session surface; P3 lands the Qwen4
//! engine.

pub mod inkling;
pub mod qwen4;

use inkwell_core::{Error, InklingConfig, ModelKind, Qwen4Config, Result};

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
pub enum Engine {
    /// The Qwen4-35B-A3B engine (EXL3 checkpoints).
    Qwen4(qwen4::Engine),
}

impl Engine {
    /// Build an engine for a model config: the Qwen4 family loads its
    /// checkpoint (`INKWELL_MODEL` names the directory); the Inkling family
    /// waits for its own phase.
    ///
    /// # Errors
    /// [`Error::Config`] when the config fails validation;
    /// [`Error::Unsupported`] for the families without an engine yet.
    pub fn new(config: &ModelConfig) -> Result<Self> {
        match config {
            ModelConfig::Inkling(c) => {
                c.validate()?;
                Err(Error::Unsupported(
                    "the inkling engine lands with its own phase".to_owned(),
                ))
            }
            ModelConfig::Qwen4(c) => {
                c.validate()?;
                Ok(Self::Qwen4(qwen4::Engine::new(config)?))
            }
        }
    }
}
