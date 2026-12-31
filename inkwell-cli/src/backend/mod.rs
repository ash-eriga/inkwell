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
fn completion_budget(ctx: usize, prompt: usize, requested: usize) -> usize {
    requested.min(ctx.saturating_sub(prompt))
}
#[cfg(any(feature = "cuda", test))]
mod boundary;
#[cfg(any(feature = "cuda", test))]
mod framing;

#[cfg(any(feature = "cuda", all(feature = "server", test)))]
pub(crate) fn chat_event_chunk(event: crate::chat_template::StreamEvent) -> Option<GenChunk> {
    use crate::chat_template::{StreamChannel, StreamEvent};
    match event {
        StreamEvent::Text(StreamChannel::Content | StreamChannel::ToolJson, text) => {
            Some(GenChunk::Content(text))
        }
        StreamEvent::Text(StreamChannel::Reasoning, text) => Some(GenChunk::Reasoning(text)),
        StreamEvent::Text(StreamChannel::Header, _) | StreamEvent::Done => None,
        StreamEvent::ToolCall(call) => Some(GenChunk::ToolCall(call)),
        StreamEvent::ToolProgress(progress) => Some(GenChunk::ToolProgress(progress)),
    }
}

use std::sync::atomic::AtomicBool;
use inkwell_core::ModelKind;
pub use types::{
    model_kind_name, BackendProvenance, EngineError, GenChunk, GenParams,
    GenStats, ModelSamplingConfig, SamplingConfigProvenance,
    SamplingConfigState,
};
#[cfg(test)]
pub use types::DeclaredSampling;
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
/// crash. [`GenStats::cancelled`] records that it happened.
#[allow(dead_code)]
pub trait Backend: Send {
    /// Permit reuse only on a server bound to a local listener.
    #[cfg(feature = "server")]
    fn enable_local_prefix_reuse(&mut self) {}

    /// Prefill a local Qwen4 checkpoint without sampling or decoding.
    #[cfg(feature = "server")]
    fn warm_prefix(&mut self, _prompt: &[u32], _cancel: &AtomicBool) -> Result<WarmStats, EngineError> {
        Err(EngineError::Unsupported("this backend does not support prefix warming".into()))
    }

    /// Identifier reported as the `OpenAI` `model` field.
    fn model_id(&self) -> &str;

    /// Context window the backend was loaded with.
    fn max_ctx(&self) -> usize;

    /// Checkpoint family, which picks the chat template and stream parser.
    fn model_kind(&self) -> ModelKind;

    /// Sampling defaults and their checkpoint provenance.
    fn sampling_config(&self) -> ModelSamplingConfig {
        ModelSamplingConfig::built_in()
    }

    /// Effective sampling defaults for omitted request fields.
    fn sampling_defaults(&self) -> GenParams {
        self.sampling_config().params
    }

    /// Backend identity, model path, sampling provenance, and runtime state.
    fn provenance(&self) -> BackendProvenance {
        BackendProvenance {
            backend: "custom",
            model_id: self.model_id().to_owned(),
            model_kind: model_kind_name(self.model_kind()),
            model_path: None,
            max_ctx: self.max_ctx(),
            sampling_config: self.sampling_config().provenance,
            runtime: None,
        }
    }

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

    /// [`Self::encode`] as a handle other threads can call while this backend
    /// is busy generating or warming a prefix. Both must return the same ids.
    #[cfg(feature = "server")]
    fn shared_encoder(&self) -> SharedEncoder;

    /// End-of-sequence token id.
    fn eos_id(&self) -> u32;

    /// Look up a special token's id, when the vocabulary defines it.
    fn token_id(&self, tok: &str) -> Option<u32>;

    /// Generate from an encoded prompt, streaming chunks into `sink`.
    ///
    /// The first chunk is always [`GenChunk::Prefilled`], sent as soon as
    /// prefill completes.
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

    /// Tokens in the reusable prefix checkpoint, or zero when there is none.
    fn prefix_checkpoint_len(&self) -> usize {
        0
    }
}

#[cfg(feature = "server")]
type EncodeFn = dyn Fn(&str, bool) -> Result<Vec<u32>, EngineError> + Send + Sync;

/// A backend's text encoder, detached from the backend itself: it reads only
/// immutable vocabulary, so using it never waits for the inference worker.
#[cfg(feature = "server")]
pub(crate) struct SharedEncoder(Box<EncodeFn>);

#[cfg(feature = "server")]
impl SharedEncoder {
    /// Wrap `encode`, whose flag allows special tokens as in [`Backend::encode`].
    pub(crate) fn new(
        encode: impl Fn(&str, bool) -> Result<Vec<u32>, EngineError> + Send + Sync + 'static,
    ) -> Self {
        Self(Box::new(encode))
    }

    /// Encode rendered prompt parts on the calling thread.
    pub(crate) fn encode_parts(
        &self,
        parts: &[crate::chat_template::PromptPart],
    ) -> Result<Vec<u32>, EngineError> {
        crate::chat_template::encode_parts(&*self.0, parts)
    }
}

#[cfg(feature = "server")]
impl std::fmt::Debug for SharedEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedEncoder").finish_non_exhaustive()
    }
}

#[cfg(feature = "server")]
#[derive(Debug, serde::Serialize)]
#[expect(clippy::struct_field_names, reason = "these names define the prefix-warm response")]
pub(crate) struct WarmStats {
    pub(crate) prompt_tokens: usize,
    pub(crate) cached_prompt_tokens: usize,
    pub(crate) checkpoint_tokens: usize,
}
