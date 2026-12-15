use std::fmt;
use crate::chat_template::ToolCall;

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
    pub(super) fn from_generation_json(bytes: &[u8]) -> Self {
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
pub(super) fn tps(tokens: usize, ms: f64) -> f64 {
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
