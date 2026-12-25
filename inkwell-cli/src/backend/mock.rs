use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use inkwell_core::ModelKind;
use super::Backend;
use super::types::{BackendProvenance, EngineError, GenParams, GenChunk, GenStats, model_kind_name};

/// Constraint settings captured by [`MockBackend::generate`] in server tests.
#[cfg(all(test, feature = "server"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedConstraint {
    /// Constraint specification supplied on [`GenParams`].
    pub constraint: Option<super::ConstraintSpec>,
    /// Reasoning-preamble flag supplied on [`GenParams`].
    pub in_thinking: bool,
}

/// GPU-free backend with a deterministic toy tokenizer and a canned reply.
///
/// Encoding maps each byte to an id, offset by `1 << 20` with special tokens on
/// and `1 << 21` with them off, so a test can tell a template run from a content
/// run by looking at the ids alone.
#[derive(Debug, Clone)]
pub struct MockBackend {
    pub(super) reply: Vec<GenChunk>,
    pub(super) ctx: usize,
    kind: ModelKind,
    #[cfg(all(unix, test, feature = "server"))]
    pub(crate) before_reply: Option<fn(&AtomicBool)>,
    #[cfg(all(test, feature = "server"))]
    pub(crate) on_warm: Option<std::sync::Arc<std::sync::mpsc::Sender<()>>>,
    #[cfg(all(test, feature = "server"))]
    warm_checkpoint: Vec<u32>,
    #[cfg(all(test, feature = "server"))]
    pub(crate) local_prefix_reuse: bool,
    #[cfg(all(test, feature = "server"))]
    pub(crate) last_constraint: std::sync::Arc<std::sync::Mutex<Option<RecordedConstraint>>>,
}

impl Default for MockBackend {
    fn default() -> Self {
        Self::new()
    }
}

#[allow(dead_code)]
impl MockBackend {
    /// Mock backend with the default canned reply.
    #[must_use]
    pub fn new() -> Self {
        Self {
            reply: Vec::new(),
            ctx: 4096,
            kind: ModelKind::Inkling2Mini,
            #[cfg(all(unix, test, feature = "server"))]
            before_reply: None,
            #[cfg(all(test, feature = "server"))]
            on_warm: None,
            #[cfg(all(test, feature = "server"))]
            warm_checkpoint: Vec::new(),
            #[cfg(all(test, feature = "server"))]
            local_prefix_reuse: false,
            #[cfg(all(test, feature = "server"))]
            last_constraint: std::sync::Arc::new(std::sync::Mutex::new(None)),
        }
    }

    /// Mock backend that streams `reply` instead of the canned text: this is how
    /// the server tests drive a tool-call or reasoning stream.
    #[must_use]
    pub fn with_reply(reply: Vec<GenChunk>) -> Self {
        Self { reply, ..Self::new() }
    }

    #[cfg(all(test, feature = "server"))]
    pub fn with_model_kind(mut self, kind: ModelKind) -> Self {
        self.kind = kind;
        self
    }

    #[cfg(all(unix, test, feature = "server"))]
    pub(crate) fn with_context(mut self, ctx: usize) -> Self {
        self.ctx = ctx;
        self
    }
}

impl Backend for MockBackend {
    #[cfg(all(test, feature = "server"))]
    fn enable_local_prefix_reuse(&mut self) {
        self.local_prefix_reuse = true;
    }

    #[cfg(all(test, feature = "server"))]
    fn warm_prefix(&mut self, prompt: &[u32], cancel: &AtomicBool) -> Result<super::WarmStats, EngineError> {
        if let Some(start) = &self.on_warm {
            start.send(()).map_err(|_| EngineError::Internal("test warmup observer dropped"))?;
            let deadline = Instant::now() + std::time::Duration::from_secs(3);
            while !cancel.load(Ordering::Relaxed) && Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            if cancel.load(Ordering::Relaxed) {
                return Err(EngineError::Cancelled);
            }
        }
        let cached_prompt_tokens = self.cached_prompt_tokens(prompt);
        let checkpoint_tokens = prompt.len() / 256 * 256;
        self.warm_checkpoint = prompt[..checkpoint_tokens].to_vec();
        Ok(super::WarmStats {
            prompt_tokens: prompt.len(),
            cached_prompt_tokens,
            checkpoint_tokens,
        })
    }

    fn model_id(&self) -> &'static str {
        "inkling-2-mini-mock"
    }

    fn max_ctx(&self) -> usize {
        self.ctx
    }

    fn model_kind(&self) -> ModelKind {
        self.kind
    }

    fn provenance(&self) -> BackendProvenance {
        BackendProvenance {
            backend: "mock",
            model_id: self.model_id().to_owned(),
            model_kind: model_kind_name(self.model_kind()),
            model_path: None,
            max_ctx: self.ctx,
            sampling_config: self.sampling_config().provenance,
            runtime: None,
        }
    }

    fn encode(&self, text: &str, special: bool) -> Result<Vec<u32>, EngineError> {
        let base: u32 = if special { 1 << 20 } else { 1 << 21 };
        Ok(text.bytes().map(|b| u32::from(b) + base).collect())
    }

    fn eos_id(&self) -> u32 {
        0
    }

    fn token_id(&self, tok: &str) -> Option<u32> {
        match (self.kind, tok) {
            (_, "<|endoftext|>") => Some(1),
            (ModelKind::Inkling2Mini, "<|message_model|>") => Some(3),
            (ModelKind::Inkling2Mini, "<|content_text|>") => Some(4),
            (ModelKind::Inkling2Mini, "<|content_thinking|>") => Some(5),
            (ModelKind::Inkling2Mini, "<|content_invoke_tool_json|>") => Some(6),
            (ModelKind::Inkling2Mini, "<|end_message|>") => Some(7),
            (ModelKind::Qwen4_35BA3B, "<think>") => Some(8),
            (ModelKind::Qwen4_35BA3B, "</think>") => Some(9),
            (ModelKind::Qwen4_35BA3B, "<tool_call>") => Some(10),
            (ModelKind::Qwen4_35BA3B, "</tool_call>") => Some(11),
            _ => None,
        }
    }

    fn generate(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        cancel: &AtomicBool,
        sink: &mut dyn FnMut(GenChunk) -> bool,
    ) -> Result<GenStats, EngineError> {
        if prompt.is_empty() {
            return Err(EngineError::EmptyPrompt);
        }
        if prompt.len() > self.ctx {
            return Err(EngineError::PromptTooLong {
                len: prompt.len(),
                max_ctx: self.ctx,
            });
        }
        #[cfg(all(test, feature = "server"))]
        {
            *self.last_constraint.lock().expect("mock constraint lock") = Some(RecordedConstraint {
                constraint: params.constraint.clone(),
                in_thinking: params.in_thinking,
            });
        }
        let prefill_start = Instant::now();
        #[cfg(all(unix, test, feature = "server"))]
        if let Some(before_reply) = self.before_reply {
            before_reply(cancel);
        }
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
        let pieces = if self.reply.is_empty() {
            vec![
                GenChunk::Content("Mock reply: ".to_owned()),
                GenChunk::Content(format!("{} prompt tokens", prompt.len())),
                GenChunk::Content(".".to_owned()),
            ]
        } else {
            self.reply.clone()
        };
        let decode_start = Instant::now();
        let mut completion_tokens = 0usize;
        let mut finish_reason = "stop";
        for piece in pieces {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            if completion_tokens >= params.max_tokens {
                finish_reason = "length";
                break;
            }
            if let GenChunk::Content(text) = &piece {
                if let Some(stop) = stop_prefix(text, &params.stop) {
                    if stop > 0 {
                        let _ = sink(GenChunk::Content(text[..stop].to_owned()));
                        completion_tokens += 1;
                    }
                    break;
                }
            }
            if !sink(piece) {
                break;
            }
            completion_tokens += 1;
        }
        Ok(GenStats {
            prompt_tokens: prompt.len(),
            prefilled_tokens: prompt.len() - self.cached_prompt_tokens(prompt),
            completion_tokens,
            prefill_ms,
            decode_ms: decode_start.elapsed().as_secs_f64() * 1000.0,
            finish_reason,
        })
    }
}

impl MockBackend {
    #[cfg_attr(not(all(test, feature = "server")), allow(clippy::unused_self, unused_variables))]
    fn cached_prompt_tokens(&self, prompt: &[u32]) -> usize {
        #[cfg(all(test, feature = "server"))]
        if prompt.len() > self.warm_checkpoint.len() && prompt.starts_with(&self.warm_checkpoint) {
            return self.warm_checkpoint.len();
        }
        0
    }
}

/// Byte offset where the first stop sequence starts in `text`.
pub(super) fn stop_prefix(text: &str, stop: &[String]) -> Option<usize> {
    stop.iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min()
}
