//! The backend seam: the one trait the CLI, the REPL and the HTTP server drive,
//! plus a GPU-free [`MockBackend`] so every test in this crate runs without a
//! model.
//!
//! [`EngineError`] exists as a typed enum for one reason: the V0.1 server picked
//! an HTTP status by matching substrings of a formatted error message, so a
//! wording change silently turned a client `400` into a `500`. Callers now read
//! [`EngineError::http_status`] and [`EngineError::error_code`], and no error
//! text can move a status again.

mod types;
mod mock;
#[cfg(feature = "cuda")]
mod engine;
#[cfg(test)]
mod tests;
#[cfg(any(feature = "cuda", test))]
#[cfg(any(feature = "cuda", test))]
fn completion_budget(ctx: usize, prompt: usize, requested: usize) -> usize {
    requested.min(ctx.saturating_sub(prompt))
}
#[cfg(any(feature = "cuda", test))]
mod boundary;

use std::sync::atomic::AtomicBool;
use inkwell_core::ModelKind;
pub use types::{EngineError, GenParams, GenChunk, GenStats};
#[cfg(test)]
pub use mock::MockBackend;
#[cfg(feature = "cuda")]
pub use engine::{EngineBackend};

/// The seam every model backend implements.
///
/// `eos_id` and `token_id` feed the token-id stream parser the GPU path uses.
///
/// `generate`'s `sink` returning `false` means the consumer is gone (client
/// disconnected, Ctrl+D): generation winds down and returns a normal, truncated
/// [`GenStats`] instead of an error, so a dropped reader is not reported as a
/// crash.
#[allow(dead_code)]
pub trait Backend: Send {
    /// Identifier reported as the `OpenAI` `model` field.
    fn model_id(&self) -> &str;

    /// Context window the backend was loaded with.
    fn max_ctx(&self) -> usize;

    /// Checkpoint family, which picks the chat template and stream parser.
    fn model_kind(&self) -> ModelKind;
    fn sampling_defaults(&self) -> GenParams { GenParams::default() }
    #[cfg(feature = "cuda")]
    fn runtime_summary(&self) -> Option<inkwell_engine::RuntimeSummary> { None }

    /// Encode `text`; `special` allows special tokens (template structure only,
    /// never user text).
    ///
    /// # Errors
    ///
    /// Implementation-specific encode failures.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "`special` is the template-versus-plain-text switch"
    )]
    fn encode(&self, text: &str, special: bool) -> Result<Vec<u32>, EngineError>;

    /// End-of-sequence token id.
    fn eos_id(&self) -> u32;

    /// Look up a special token's id, when the vocabulary defines it.
    fn token_id(&self, tok: &str) -> Option<u32>;

    /// Generate from an encoded prompt, streaming chunks into `sink`.
    ///
    /// # Errors
    ///
    /// [`EngineError::EmptyPrompt`], [`EngineError::PromptTooLong`] or a decode
    /// failure.
    fn generate(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        cancel: &AtomicBool,
        sink: &mut dyn FnMut(GenChunk) -> bool,
    ) -> Result<GenStats, EngineError>;

    /// `(device bytes, host-pinned bytes)` the loaded model holds, or `None`
    /// for a backend without a real engine.
    fn memory_bytes(&self) -> Option<(usize, usize)> {
        None
    }
}
