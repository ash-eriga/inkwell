use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use inkwell_core::ModelKind;
use super::Backend;
use super::types::{BackendProvenance, EngineError, GenParams, GenChunk, GenStats, model_kind_name};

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
    /// Pause before each chunk, so a test can act while a reply is streaming.
    #[cfg(all(test, feature = "server"))]
    pub(crate) chunk_delay: std::time::Duration,
    #[cfg(all(test, feature = "server"))]
    pub(crate) on_warm: Option<std::sync::Arc<std::sync::mpsc::Sender<()>>>,
    /// Ends a warm-up held open by `on_warm` normally, as if prefill finished.
    #[cfg(all(test, feature = "server"))]
    pub(crate) warm_release: Option<std::sync::Arc<AtomicBool>>,
    #[cfg(all(test, feature = "server"))]
    warm_checkpoint: Vec<u32>,
    #[cfg(all(test, feature = "server"))]
    pub(crate) local_prefix_reuse: bool,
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
            chunk_delay: std::time::Duration::ZERO,
            #[cfg(all(test, feature = "server"))]
            on_warm: None,
            #[cfg(all(test, feature = "server"))]
            warm_release: None,
            #[cfg(all(test, feature = "server"))]
            warm_checkpoint: Vec::new(),
            #[cfg(all(test, feature = "server"))]
            local_prefix_reuse: false,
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
            let released =
                || self.warm_release.as_ref().is_some_and(|flag| flag.load(Ordering::Relaxed));
            while !cancel.load(Ordering::Relaxed) && !released() && Instant::now() < deadline {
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

    #[cfg(all(test, feature = "server"))]
    fn prefix_checkpoint_len(&self) -> usize {
        self.warm_checkpoint.len()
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

    #[cfg(feature = "server")]
    fn shared_encoder(&self) -> super::SharedEncoder {
        // The toy encoding depends on no backend state, so any mock matches.
        let mock = Self::new();
        super::SharedEncoder::new(move |text, special| mock.encode(text, special))
    }

    fn eos_id(&self) -> u32 {
        0
    }

    fn token_id(&self, tok: &str) -> Option<u32> {
        match tok {
            "<|endoftext|>" => Some(1),
            "<|message_model|>" => Some(3),
            "<|content_text|>" => Some(4),
            "<|content_thinking|>" => Some(5),
            "<|content_invoke_tool_json|>" => Some(6),
            "<|end_message|>" => Some(7),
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
        let prefill_start = Instant::now();
        #[cfg(all(unix, test, feature = "server"))]
        if let Some(before_reply) = self.before_reply {
            before_reply(cancel);
        }
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
        let cached_tokens = self.cached_prompt_tokens(prompt);
        let connected = sink(GenChunk::Prefilled {
            prompt_tokens: prompt.len(),
            cached_tokens,
        });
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
        let mut stop_sequence = None;
        let mut cancelled = false;
        for piece in pieces {
            #[cfg(all(test, feature = "server"))]
            std::thread::sleep(self.chunk_delay);
            if !connected || cancel.load(Ordering::Relaxed) {
                cancelled = true;
                break;
            }
            if completion_tokens >= params.max_tokens {
                finish_reason = "length";
                break;
            }
            if let GenChunk::Content(text) = &piece {
                if let Some((stop, sequence)) = stop_prefix(text, &params.stop) {
                    stop_sequence = Some(sequence.to_owned());
                    if stop > 0 {
                        cancelled = !sink(GenChunk::Content(text[..stop].to_owned()));
                        completion_tokens += 1;
                    }
                    break;
                }
            }
            if !sink(piece) {
                cancelled = true;
                break;
            }
            completion_tokens += 1;
        }
        Ok(GenStats {
            prompt_tokens: prompt.len(),
            prefilled_tokens: prompt.len() - cached_tokens,
            completion_tokens,
            prefill_ms,
            decode_ms: decode_start.elapsed().as_secs_f64() * 1000.0,
            finish_reason,
            stop_sequence,
            cancelled,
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

/// Byte offset where the first stop sequence starts in `text`, and which one.
pub(super) fn stop_prefix<'a>(text: &str, stop: &'a [String]) -> Option<(usize, &'a str)> {
    stop.iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()).map(|pos| (pos, s.as_str())))
        .min_by_key(|(pos, _)| *pos)
}
