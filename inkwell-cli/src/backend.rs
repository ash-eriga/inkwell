//! The backend seam: the one trait the CLI, the REPL and the HTTP server drive,
//! plus a GPU-free [`MockBackend`] so every test in this crate runs without a
//! model.
//!
//! [`EngineError`] exists as a typed enum for one reason: the V0.1 server picked
//! an HTTP status by matching substrings of a formatted error message, so a
//! wording change silently turned a client `400` into a `500`. Callers now read
//! [`EngineError::http_status`] and [`EngineError::error_code`], and no error
//! text can move a status again.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use inkwell_core::ModelKind;

use crate::chat_template::ToolCall;
// `chat_template::` paths appear only in the `cuda`-gated engine backend.
#[cfg(feature = "cuda")]
use crate::chat_template::{self};

/// Everything a backend can fail on, with the HTTP status it must surface as.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineError {
    /// The prompt encoded to no tokens.
    EmptyPrompt,
    /// The prompt does not fit the context window.
    PromptTooLong {
        /// Tokens the prompt encoded to.
        len: usize,
        /// Context window the backend was loaded with.
        max_ctx: usize,
    },
    /// The decode loop failed after prefill.
    Decode(String),
    /// A static internal fault (shutdown, aborted worker).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    Internal(&'static str),
    /// A request this build or this model cannot serve.
    Unsupported(String),
}

impl EngineError {
    /// HTTP status the OpenAI-compatible server answers with.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    #[must_use]
    pub const fn http_status(&self) -> u16 {
        match self {
            Self::EmptyPrompt | Self::PromptTooLong { .. } => 400,
            Self::Decode(_) | Self::Internal(_) | Self::Unsupported(_) => 500,
        }
    }

    /// Machine-readable `error.code` for the response body.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    #[must_use]
    pub const fn error_code(&self) -> &'static str {
        match self {
            Self::EmptyPrompt => "invalid_request",
            Self::PromptTooLong { .. } => "context_length_exceeded",
            Self::Decode(_) | Self::Internal(_) => "internal_error",
            Self::Unsupported(_) => "unsupported",
        }
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyPrompt => f.write_str("prompt must not be empty"),
            Self::PromptTooLong { len, max_ctx } => write!(
                f,
                "prompt has {len} tokens but the context window holds {max_ctx}"
            ),
            Self::Decode(message) => write!(f, "decode failed: {message}"),
            Self::Internal(message) => f.write_str(message),
            Self::Unsupported(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for EngineError {}

/// Sampling knobs for one generation.
///
/// Every knob is carried to the engine even though the mock backend ignores
/// most of them, so a request's parameters never silently disappear on the way
/// to the GPU path.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct GenParams {
    /// Tokens to generate at most.
    pub max_tokens: usize,
    /// Sampling temperature; `0.0` is greedy.
    pub temperature: f32,
    /// Nucleus sampling cutoff.
    pub top_p: f32,
    /// Top-k cutoff (`0` disables it).
    pub top_k: usize,
    /// Minimum token probability relative to the best token.
    pub min_p: f32,
    /// Repetition penalty over the prompt plus generated tokens.
    pub repeat_penalty: f32,
    /// `OpenAI` presence penalty.
    pub presence_penalty: f32,
    /// `OpenAI` frequency penalty.
    pub frequency_penalty: f32,
    /// Fixed RNG seed, or `None` for a time-seeded run.
    pub seed: Option<u64>,
    /// Sequences that end the reply when they appear in the text.
    pub stop: Vec<String>,
    /// Parse the chat template's thinking/tool framing out of the output.
    pub chat_mode: bool,
    pub sampling_overrides: u8,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            max_tokens: 2048,
            temperature: 0.7,
            top_p: 0.95,
            top_k: 40,
            min_p: 0.05,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: None,
            stop: Vec::new(),
            chat_mode: true,
            sampling_overrides: 0,
        }
    }
}

impl GenParams {
    pub fn with_model_defaults(&self, defaults: &Self) -> Self {
        let mut p = self.clone();
        if p.sampling_overrides & 1 == 0 { p.temperature = defaults.temperature; }
        if p.sampling_overrides & 2 == 0 { p.top_p = defaults.top_p; }
        if p.sampling_overrides & 4 == 0 { p.top_k = defaults.top_k; }
        if p.sampling_overrides & 8 == 0 { p.min_p = defaults.min_p; }
        p
    }

    #[cfg(any(feature = "cuda", test))]
    fn from_generation_json(bytes: &[u8]) -> Self {
        #[derive(serde::Deserialize)]
        struct Config { temperature: Option<f32>, top_p: Option<f32>, top_k: Option<usize>, min_p: Option<f32> }
        let mut p = Self::default();
        if let Ok(c) = serde_json::from_slice::<Config>(bytes) {
            p.temperature = c.temperature.unwrap_or(p.temperature);
            p.top_p = c.top_p.unwrap_or(p.top_p);
            p.top_k = c.top_k.unwrap_or(p.top_k);
            p.min_p = c.min_p.unwrap_or(p.min_p);
        }
        p
    }
}

/// One streamed piece of a reply.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenChunk {
    /// Visible assistant text.
    Content(String),
    /// Assistant reasoning trace.
    Reasoning(String),
    /// A parsed tool invocation.
    ToolCall(ToolCall),
}

/// What one generation cost, in the units the CLI and the API report.
#[derive(Debug, Clone, Copy)]
pub struct GenStats {
    /// Tokens the prompt encoded to.
    pub prompt_tokens: usize,
    /// Tokens the prefill pass ingested (equals `prompt_tokens` without a cache).
    pub prefilled_tokens: usize,
    /// Tokens generated.
    pub completion_tokens: usize,
    /// Wall-clock milliseconds of prefill.
    pub prefill_ms: f64,
    /// Wall-clock milliseconds of decode.
    pub decode_ms: f64,
    /// `"stop"`, `"length"`, or `"tool_calls"`.
    pub finish_reason: &'static str,
}

impl GenStats {
    /// Prefill throughput in tokens per second (`0.0` when it was not timed).
    #[must_use]
    pub fn prefill_tps(&self) -> f64 {
        tps(self.prefilled_tokens, self.prefill_ms)
    }

    /// Decode throughput in tokens per second (`0.0` when it was not timed).
    #[must_use]
    pub fn decode_tps(&self) -> f64 {
        tps(self.completion_tokens, self.decode_ms)
    }
}

/// Tokens per second, guarding the division against an untimed (zero) duration.
fn tps(tokens: usize, ms: f64) -> f64 {
    if ms <= 0.0 {
        return 0.0;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "token counts stay far below 2^53"
    )]
    let n = tokens as f64;
    n * 1000.0 / ms
}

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

/// GPU-free backend with a deterministic toy tokenizer and a canned reply.
///
/// Encoding maps each byte to an id, offset by `1 << 20` with special tokens on
/// and `1 << 21` with them off, so a test can tell a template run from a content
/// run by looking at the ids alone.
#[derive(Debug, Clone)]
pub struct MockBackend {
    reply: Vec<GenChunk>,
    ctx: usize,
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
        }
    }

    /// Mock backend that streams `reply` instead of the canned text: this is how
    /// the server tests drive a tool-call or reasoning stream.
    #[must_use]
    pub fn with_reply(reply: Vec<GenChunk>) -> Self {
        Self { reply, ctx: 4096 }
    }
}

impl Backend for MockBackend {
    fn model_id(&self) -> &'static str {
        "inkling-2-mini-mock"
    }

    fn max_ctx(&self) -> usize {
        self.ctx
    }

    fn model_kind(&self) -> ModelKind {
        ModelKind::Inkling2Mini
    }

    fn encode(&self, text: &str, special: bool) -> Result<Vec<u32>, EngineError> {
        let base: u32 = if special { 1 << 20 } else { 1 << 21 };
        Ok(text.bytes().map(|b| u32::from(b) + base).collect())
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
            prefilled_tokens: prompt.len(),
            completion_tokens,
            prefill_ms,
            decode_ms: decode_start.elapsed().as_secs_f64() * 1000.0,
            finish_reason,
        })
    }
}

/// Byte offset where the first stop sequence starts in `text`.
fn stop_prefix(text: &str, stop: &[String]) -> Option<usize> {
    stop.iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min()
}

/// Map an engine failure onto the error the CLI and server surface. A family
/// or checkpoint this build refuses stays `Unsupported`; everything else is a
/// decode-time fault.
#[cfg(feature = "cuda")]
fn engine_error(error: &inkwell_core::Error) -> EngineError {
    match error {
        inkwell_core::Error::Unsupported(message) => EngineError::Unsupported(message.clone()),
        other => EngineError::Decode(other.to_string()),
    }
}

/// How many recent tokens the repetition/frequency/presence window covers
/// (the llama.cpp default window; the penalties default to off anyway).
#[cfg(feature = "cuda")]
const PENALTY_WINDOW: usize = 64;

/// Adapter over the real engine, available in `cuda` builds only: it drives
/// either family through the engine facade's `prefill` / `step` logits, owns
/// the sampling chain, and streams detokenized text through the chat-frame
/// parser. Every request resets the session and prefills its full prompt, so
/// the backend is stateless between calls.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct EngineBackend {
    engine: inkwell_engine::Engine,
    sampling: GenParams,
    model_id: String,
    kind: ModelKind,
    ctx: usize,
}

#[cfg(feature = "cuda")]
impl EngineBackend {
    /// Load a checkpoint directory as an engine-backed backend.
    ///
    /// # Errors
    ///
    /// [`EngineError::Unsupported`] when the directory is not a checkpoint this
    /// build knows, or when the engine rejects the configuration.
    pub fn load(model_path: &std::path::Path, max_ctx: usize) -> Result<Self, EngineError> {
        use inkwell_core::{InklingConfig, Qwen4Config};
        use inkwell_engine::ModelConfig;

        let (kind, label) = crate::models::detect_model(model_path)?;
        let config = match kind {
            ModelKind::Inkling2Mini => ModelConfig::Inkling(InklingConfig::inkling2_mini()),
            ModelKind::Qwen4_35BA3B => ModelConfig::Qwen4(Qwen4Config::qwen4_35b_a3b()),
        };
        // The Qwen4 plan sizes its KV from this env at load; `--ctx` is the
        // documented context window, so it names the same number.
        if kind == ModelKind::Qwen4_35BA3B {
            std::env::set_var("INKWELL_QWEN4_CTX", max_ctx.to_string());
        }
        let engine =
            inkwell_engine::Engine::open(&config, model_path, max_ctx).map_err(|ref e| {
                match e {
                    inkwell_core::Error::Unsupported(message) => {
                        EngineError::Unsupported(message.clone())
                    }
                    other => EngineError::Unsupported(format!("engine load failed: {other}")),
                }
            })?;
        Ok(Self {
            engine,
            sampling: std::fs::read(model_path.join("generation_config.json"))
                .map_or_else(|_| GenParams::default(), |b| GenParams::from_generation_json(&b)),
            model_id: label,
            kind,
            ctx: max_ctx,
        })
    }
}

/// Sample one token from `logits` with one request's knobs.
#[cfg(feature = "cuda")]
fn sample_token(
    mut logits: Vec<f32>,
    recent: &[u32],
    sampler: &inkwell_sampler::Sampler,
    penalties: &inkwell_sampler::Penalties,
    rng: &mut inkwell_sampler::Rng,
    scratch: &mut inkwell_sampler::SamplerScratch,
) -> u32 {
    inkwell_sampler::apply_penalties(&mut logits, recent, penalties);
    sampler.sample_into(&logits, rng, scratch)
}

/// Route one piece of generated text through the chat-frame parser (or
/// straight to content when `parser` is off), reporting `false` when the
/// consumer is gone.
#[cfg(feature = "cuda")]
fn route_text(
    text: &str,
    parser: Option<&mut chat_template::ChatStreamParser>,
    sink: &mut dyn FnMut(GenChunk) -> bool,
) -> bool {
    if text.is_empty() {
        return true;
    }
    match parser {
        Some(parser) => {
            for event in parser.push_text(text) {
                if !route_event(event, sink) {
                    return false;
                }
            }
            true
        }
        None => sink(GenChunk::Content(text.to_owned())),
    }
}

/// Route one parser event to its chunk; `false` when the consumer is gone.
#[cfg(feature = "cuda")]
fn route_event(
    event: chat_template::StreamEvent,
    sink: &mut dyn FnMut(GenChunk) -> bool,
) -> bool {
    use chat_template::{StreamChannel, StreamEvent};
    match event {
        // A tool payload that failed to parse falls back to visible content.
        StreamEvent::Text(StreamChannel::Content | StreamChannel::ToolJson, text) => {
            sink(GenChunk::Content(text))
        }
        StreamEvent::Text(StreamChannel::Reasoning, text) => sink(GenChunk::Reasoning(text)),
        // Tool-frame header text (the tool name) stays out of the reply.
        StreamEvent::Text(StreamChannel::Header, _) | StreamEvent::Done => true,
        StreamEvent::ToolCall(call) => sink(GenChunk::ToolCall(call)),
    }
}

/// Earliest byte offset where any stop sequence starts in `text`.
#[cfg(any(feature = "cuda", test))]
fn find_stop(text: &str, stop: &[String]) -> Option<usize> {
    stop.iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min()
}

/// Byte offset it is safe to stream up to: every stop sequence that could
/// still complete must stay buffered behind it.
#[cfg(any(feature = "cuda", test))]
fn safe_flush_len(text: &str, holdback: usize) -> usize {
    let mut end = text.len().saturating_sub(holdback);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    end
}

#[cfg(any(feature = "cuda", test))]
fn stream_boundary(text: &mut String, stop: &[String], holdback: usize) -> (usize, bool) {
    if let Some(end) = find_stop(text, stop) {
        text.truncate(end);
        (end, true)
    } else {
        (safe_flush_len(text, holdback), false)
    }
}

#[cfg(test)]
#[test]
fn stream_stop_and_final_flush() {
    for (marker, pieces, expected) in [
        ("STOP", &["helloSTOPsuffix"][..], "hello"),
        ("STOP", &["helloST", "OPsuffix"][..], "hello"),
        ("STOP", &["hello", "ST"][..], "helloST"),
        ("終🛑", &["é🙂終", "🛑suffix"][..], "é🙂"),
    ] {
        let mut text = String::new();
        let mut streamed = 0;
        let mut actual = String::new();
        for piece in pieces {
            text.push_str(piece);
            let (safe, stopped) =
                stream_boundary(&mut text, &[marker.to_owned()], marker.len() - 1);
            actual.push_str(&text[streamed..safe]);
            streamed = safe;
            if stopped {
                break;
            }
        }
        actual.push_str(&text[streamed..]);
        assert_eq!(actual.as_bytes(), expected.as_bytes(), "pieces: {pieces:?}");
    }
}

/// Drain `bytes` up to the last UTF-8 boundary into a fresh `String`, keeping
/// any partial character buffered for the next token.
#[cfg(feature = "cuda")]
fn utf8_take(bytes: &mut Vec<u8>) -> String {
    let valid = str::from_utf8(bytes).map_or_else(|e| e.valid_up_to(), str::len);
    let piece = String::from_utf8_lossy(&bytes[..valid]).into_owned();
    bytes.drain(..valid);
    piece
}

/// A time-derived seed for unseeded requests.
#[cfg(feature = "cuda")]
#[expect(clippy::cast_possible_truncation, reason = "a 64-bit seed keeps the low nanos")]
fn seed_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0x9e37_79b9_7f4a_7c15, |d| d.as_nanos() as u64)
}

#[cfg(feature = "cuda")]
impl Backend for EngineBackend {
    fn sampling_defaults(&self) -> GenParams { self.sampling.clone() }
    fn runtime_summary(&self) -> Option<inkwell_engine::RuntimeSummary> { Some(self.engine.runtime_summary()) }
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn max_ctx(&self) -> usize {
        self.ctx
    }

    fn model_kind(&self) -> ModelKind {
        self.kind
    }

    fn encode(&self, text: &str, special: bool) -> Result<Vec<u32>, EngineError> {
        Ok(self.engine.tokenize(text, special))
    }

    fn eos_id(&self) -> u32 {
        self.engine.eos_id()
    }

    fn token_id(&self, tok: &str) -> Option<u32> {
        self.engine.token_id(tok)
    }

    fn memory_bytes(&self) -> Option<(usize, usize)> {
        Some(self.engine.memory_bytes())
    }

    #[expect(clippy::too_many_lines, reason = "one prefill-then-stream decode loop")]
    fn generate(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        cancel: &AtomicBool,
        sink: &mut dyn FnMut(GenChunk) -> bool,
    ) -> Result<GenStats, EngineError> {
        use inkwell_sampler::{Penalties, Rng, Sampler, SamplerScratch};
        let params = params.with_model_defaults(&self.sampling);

        if prompt.is_empty() {
            return Err(EngineError::EmptyPrompt);
        }
        if prompt.len() > self.ctx {
            return Err(EngineError::PromptTooLong {
                len: prompt.len(),
                max_ctx: self.ctx,
            });
        }
        let max_completion = completion_budget(self.ctx, prompt.len(), params.max_tokens);
        let sampler = Sampler {
            top_k: params.top_k,
            top_p: params.top_p,
            min_p: params.min_p,
            temperature: params.temperature,
        };
        let penalties = Penalties {
            repeat: params.repeat_penalty,
            frequency: params.frequency_penalty,
            presence: params.presence_penalty,
            last_n: PENALTY_WINDOW,
        };
        let mut rng = Rng::new(params.seed.unwrap_or_else(seed_now));
        let mut scratch = SamplerScratch::new(sampler.top_k.max(64));

        self.engine.reset();
        let prefill_start = Instant::now();
        let logits = self.engine.prefill(prompt).map_err(|ref e| engine_error(e))?;
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
        if max_completion == 0 {
            return Ok(GenStats {
                prompt_tokens: prompt.len(),
                prefilled_tokens: prompt.len(),
                completion_tokens: 0,
                prefill_ms,
                decode_ms: 0.0,
                finish_reason: "length",
            });
        }
        let decode_start = Instant::now();

        self.engine.profile_start();
        let eos = self.engine.eos_id();
        let holdback = params
            .stop
            .iter()
            .map(String::len)
            .max()
            .unwrap_or(0)
            .saturating_sub(1);
        let mut parser = params
            .chat_mode
            .then(|| chat_template::ChatStreamParser::new(self.kind));
        let mut recent: Vec<u32> = prompt.to_vec();
        let mut bytes: Vec<u8> = Vec::new();
        let mut text = String::new();
        let mut streamed = 0usize;
        let mut completion_tokens = 0usize;
        let mut finish_reason = "stop";
        let mut next = sample_token(logits, &recent, &sampler, &penalties, &mut rng, &mut scratch);
        let mut disconnected = false;
        #[expect(clippy::float_cmp, reason = "Only the exact identity penalty permits the greedy fast path")]
        let greedy = params.temperature <= 0.0 && penalties.repeat == 1.0
            && penalties.frequency == 0.0 && penalties.presence == 0.0;
        let mut pending = Vec::new().into_iter();
        loop {
            if next == eos {
                break;
            }
            if completion_tokens >= max_completion {
                finish_reason = "length";
                break;
            }
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            recent.push(next);
            completion_tokens += 1;
            if self.engine.detokenize_into(next, &mut bytes).is_err() {
                return Err(EngineError::Internal(
                    "generated token id is outside the vocabulary",
                ));
            }
            let piece = utf8_take(&mut bytes);
            if !piece.is_empty() {
                text.push_str(&piece);
                let (safe, stopped) = stream_boundary(&mut text, &params.stop, holdback);
                if stopped {
                    if !route_text(&text[streamed..safe], parser.as_mut(), sink) {
                        disconnected = true;
                    }
                    streamed = safe;
                    break;
                }
                if safe > streamed
                    && !route_text(&text[streamed..safe], parser.as_mut(), sink)
                {
                    disconnected = true;
                }
                streamed = streamed.max(safe);
            }
            if disconnected {
                break;
            }
            if completion_tokens == max_completion {
                finish_reason = "length";
                break;
            }
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            next = if let Some(id) = pending.next() {
                id
            } else if greedy {
                pending = self.engine.step_speculative_greedy(next, max_completion - completion_tokens)
                    .map_err(|ref e| engine_error(e))?.into_iter();
                pending.next().ok_or(EngineError::Internal("missing greedy successor"))?
            } else {
                pending = self.engine.step_speculative_sampled(next, max_completion - completion_tokens,
                    &sampler, &penalties, &mut rng, &mut scratch, &recent)
                    .map_err(|ref e| engine_error(e))?.into_iter();
                pending.next().ok_or(EngineError::Internal("missing sampled successor"))?
            };
        }
        self.engine.profile_finish(completion_tokens as u64);
        if !disconnected {
            let rest = &text[streamed.min(text.len())..];
            let _ = route_text(rest, parser.as_mut(), sink);
            if let Some(parser) = parser.take() {
                for event in parser.finish() {
                    if !route_event(event, sink) {
                        break;
                    }
                }
            }
        }
        Ok(GenStats {
            prompt_tokens: prompt.len(),
            prefilled_tokens: prompt.len(),
            completion_tokens,
            prefill_ms,
            decode_ms: decode_start.elapsed().as_secs_f64() * 1000.0,
            finish_reason,
        })
    }
}

#[cfg(any(feature = "cuda", test))]
fn completion_budget(ctx: usize, prompt: usize, requested: usize) -> usize {
    requested.min(ctx.saturating_sub(prompt))
}

#[cfg(test)]
#[test]
fn completion_budget_respects_context() {
    assert_eq!(completion_budget(8, 3, 2), 2);
    assert_eq!(completion_budget(8, 7, usize::MAX), 1);
    assert_eq!(completion_budget(8, 8, 1), 0);
    assert_eq!(completion_budget(8, 3, 0), 0);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect(backend: &mut MockBackend, params: &GenParams) -> (String, GenStats) {
        let cancel = AtomicBool::new(false);
        let mut text = String::new();
        let stats = backend
            .generate(&[1, 2, 3], params, &cancel, &mut |chunk| {
                if let GenChunk::Content(s) = chunk {
                    text.push_str(&s);
                }
                true
            })
            .expect("mock generate");
        (text, stats)
    }

    #[test]
    fn mock_encoding_is_deterministic_and_flags_special_runs() {
        let backend = MockBackend::new();
        let plain = backend.encode("ab", false).expect("encode");
        assert_eq!(plain, vec![u32::from(b'a') + (1 << 21), u32::from(b'b') + (1 << 21)]);
        assert_eq!(plain, backend.encode("ab", false).expect("encode"));
        let special = backend.encode("ab", true).expect("encode");
        assert_eq!(
            special,
            vec![u32::from(b'a') + (1 << 20), u32::from(b'b') + (1 << 20)]
        );
        assert_ne!(plain, special, "the special flag must change the ids");
        assert_eq!(backend.encode("", true).expect("encode"), Vec::<u32>::new());
        assert_eq!(backend.eos_id(), 0);
        assert_eq!(backend.token_id("<|message_model|>"), Some(3));
        assert_eq!(backend.token_id("not-a-special-token"), None);
        assert_eq!(backend.model_kind(), ModelKind::Inkling2Mini);
    }

    #[test]
    fn mock_generate_streams_the_canned_reply() {
        let mut backend = MockBackend::new();
        let (text, stats) = collect(&mut backend, &GenParams::default());
        assert_eq!(text, "Mock reply: 3 prompt tokens.");
        assert_eq!(stats.prompt_tokens, 3);
        assert_eq!(stats.completion_tokens, 3);
        assert_eq!(stats.finish_reason, "stop");
        assert!(stats.decode_ms >= 0.0);
    }

    #[test]
    fn mock_generate_honors_max_tokens_cancel_and_stop() {
        let mut backend = MockBackend::new();
        let params = GenParams {
            max_tokens: 1,
            ..GenParams::default()
        };
        let (text, stats) = collect(&mut backend, &params);
        assert_eq!(text, "Mock reply: ");
        assert_eq!(stats.finish_reason, "length");

        let params = GenParams {
            stop: vec!["prompt".to_owned()],
            ..GenParams::default()
        };
        let (text, stats) = collect(&mut backend, &params);
        assert_eq!(text, "Mock reply: 3 ");
        assert_eq!(stats.finish_reason, "stop");

        let cancel = AtomicBool::new(true);
        let stats = backend
            .generate(&[1, 2, 3], &GenParams::default(), &cancel, &mut |_| true)
            .expect("cancelled generate is a normal reply");
        assert_eq!(stats.completion_tokens, 0);
        assert_eq!(stats.finish_reason, "stop");

        // A consumer that walks away ends the stream without an error.
        let cancel = AtomicBool::new(false);
        let stats = backend
            .generate(&[1, 2, 3], &GenParams::default(), &cancel, &mut |_| false)
            .expect("abandoned sink is a normal reply");
        assert_eq!(stats.completion_tokens, 0);
    }

    #[test]
    fn mock_generate_rejects_an_empty_or_oversized_prompt() {
        let mut backend = MockBackend::new();
        let cancel = AtomicBool::new(false);
        let err = backend
            .generate(&[], &GenParams::default(), &cancel, &mut |_| true)
            .expect_err("empty prompt");
        assert_eq!(err, EngineError::EmptyPrompt);
        assert_eq!(err.http_status(), 400);
        assert_eq!(err.error_code(), "invalid_request");

        let long = vec![0u32; backend.max_ctx() + 1];
        let err = backend
            .generate(&long, &GenParams::default(), &cancel, &mut |_| true)
            .expect_err("oversized prompt");
        assert!(matches!(err, EngineError::PromptTooLong { .. }));
        assert_eq!(err.http_status(), 400);
        assert_eq!(err.error_code(), "context_length_exceeded");
    }

    #[test]
    fn engine_error_codes_match_their_status_class() {
        assert_eq!(EngineError::Decode("x".to_owned()).http_status(), 500);
        assert_eq!(EngineError::Decode("x".to_owned()).error_code(), "internal_error");
        assert_eq!(EngineError::Internal("x").http_status(), 500);
        assert_eq!(EngineError::Internal("x").error_code(), "internal_error");
        assert_eq!(EngineError::Unsupported("x".to_owned()).http_status(), 500);
        assert_eq!(EngineError::Unsupported("x".to_owned()).error_code(), "unsupported");
        assert_eq!(
            EngineError::PromptTooLong { len: 9, max_ctx: 4 }.to_string(),
            "prompt has 9 tokens but the context window holds 4"
        );
    }
}

#[test]
fn generation_json_defaults_respect_explicit_zero() {
    let defaults = GenParams::from_generation_json(br#"{"temperature":1.0,"top_k":20,"top_p":0.95}"#);
    let p = GenParams { temperature: 0.0, sampling_overrides: 1, ..GenParams::default() };
    let p = p.with_model_defaults(&defaults);
    assert_eq!(p.temperature.to_bits(), 0.0f32.to_bits());
    assert_eq!(p.top_k, 20);
    assert_eq!(p.min_p.to_bits(), 0.05f32.to_bits());
}
