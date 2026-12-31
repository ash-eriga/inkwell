use std::fmt;
use std::path::Path;
use inkwell_core::ModelKind;
use serde::Serialize;
use crate::chat_template::{ToolCall, ToolParamTypes, ToolProgress};

/// Where a checkpoint's sampling defaults came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SamplingConfigState {
    /// `generation_config.json` was read and decoded.
    Loaded,
    /// No `generation_config.json` exists next to the checkpoint.
    Missing,
    /// The file exists but could not be read or decoded.
    Invalid,
    /// A backend without a checkpoint sampling file (the mock or a raw test).
    NotApplicable,
}

/// Provenance of the checkpoint sampling configuration attached to a backend.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SamplingConfigProvenance {
    /// Whether the checkpoint file was loaded, missing, invalid, or absent.
    pub state: SamplingConfigState,
    /// Path to the checkpoint's `generation_config.json`, when relevant.
    pub path: Option<String>,
    /// Read or decode failure when the state is not `Loaded`.
    pub error: Option<String>,
    /// The file's `do_sample` field, when it declared one.
    pub do_sample: Option<bool>,
    /// Sampling keys the file explicitly declared.
    pub declared_fields: Vec<&'static str>,
}

/// Sampling knobs explicitly present in `generation_config.json`.
#[derive(Debug, Clone, Default)]
pub struct DeclaredSampling {
    /// Whether the checkpoint says sampling is enabled.
    pub do_sample: Option<bool>,
    /// Declared temperature.
    pub temperature: Option<f32>,
    /// Declared top-k cutoff.
    pub top_k: Option<usize>,
    /// Declared top-p cutoff.
    pub top_p: Option<f32>,
    /// Declared min-p cutoff.
    pub min_p: Option<f32>,
}

impl DeclaredSampling {
    /// Production defaults: start from [`GenParams::default`] and apply the
    /// declared fields.
    #[must_use]
    #[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
    pub fn to_params(&self) -> GenParams {
        let mut params = GenParams::default();
        if let Some(temperature) = self.temperature {
            params.temperature = temperature;
        }
        if let Some(top_k) = self.top_k {
            params.top_k = top_k;
        }
        if let Some(top_p) = self.top_p {
            params.top_p = top_p;
        }
        if let Some(min_p) = self.min_p {
            params.min_p = min_p;
        }
        params
    }

    #[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
    fn names(&self) -> Vec<&'static str> {
        let mut names = Vec::new();
        if self.do_sample.is_some() {
            names.push("do_sample");
        }
        if self.temperature.is_some() {
            names.push("temperature");
        }
        if self.top_k.is_some() {
            names.push("top_k");
        }
        if self.top_p.is_some() {
            names.push("top_p");
        }
        if self.min_p.is_some() {
            names.push("min_p");
        }
        names
    }
}

#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
fn parse_generation_config(bytes: &[u8]) -> Result<DeclaredSampling, String> {
    #[derive(serde::Deserialize)]
    struct Config {
        #[serde(default)]
        do_sample: Option<bool>,
        #[serde(default)]
        temperature: Option<f32>,
        #[serde(default)]
        top_k: Option<usize>,
        #[serde(default)]
        top_p: Option<f32>,
        #[serde(default)]
        min_p: Option<f32>,
    }
    let config: Config = serde_json::from_slice(bytes)
        .map_err(|error| format!("cannot decode generation_config.json: {error}"))?;
    Ok(DeclaredSampling {
        do_sample: config.do_sample,
        temperature: config.temperature,
        top_k: config.top_k,
        top_p: config.top_p,
        min_p: config.min_p,
    })
}

/// Model sampling defaults with the provenance of how they were obtained.
#[derive(Debug, Clone)]
pub struct ModelSamplingConfig {
    /// Effective production defaults used for omitted request fields.
    pub params: GenParams,
    /// How the checkpoint file was read and interpreted.
    pub provenance: SamplingConfigProvenance,
    /// Explicitly declared fields, when a valid file was loaded.
    pub declared: Option<DeclaredSampling>,
}

impl ModelSamplingConfig {
    /// Defaults for a backend with no checkpoint sampling file.
    #[must_use]
    pub fn built_in() -> Self {
        Self {
            params: GenParams::default(),
            provenance: SamplingConfigProvenance {
                state: SamplingConfigState::NotApplicable,
                path: None,
                error: None,
                do_sample: None,
                declared_fields: Vec::new(),
            },
            declared: None,
        }
    }

    /// Read a checkpoint's `generation_config.json`, recording any fallback.
    ///
    /// Production keeps the built-in defaults on failure; callers that need
    /// strict evaluation inspect [`Self::provenance`] instead of guessing.
    #[must_use]
    #[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
    pub fn from_checkpoint(model_path: &Path) -> Self {
        let path = model_path.join("generation_config.json");
        let path_string = path.display().to_string();
        match std::fs::read(&path) {
            Ok(bytes) => match parse_generation_config(&bytes) {
                Ok(declared) => Self {
                    params: declared.to_params(),
                    provenance: SamplingConfigProvenance {
                        state: SamplingConfigState::Loaded,
                        path: Some(path_string),
                        error: None,
                        do_sample: declared.do_sample,
                        declared_fields: declared.names(),
                    },
                    declared: Some(declared),
                },
                Err(error) => Self::fallback(
                    SamplingConfigState::Invalid,
                    Some(path_string),
                    Some(error),
                ),
            },
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Self::fallback(
                SamplingConfigState::Missing,
                Some(path_string),
                Some(error.to_string()),
            ),
            Err(error) => Self::fallback(
                SamplingConfigState::Invalid,
                Some(path_string),
                Some(error.to_string()),
            ),
        }
    }

    #[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
    fn fallback(
        state: SamplingConfigState,
        path: Option<String>,
        error: Option<String>,
    ) -> Self {
        Self {
            params: GenParams::default(),
            provenance: SamplingConfigProvenance {
                state,
                path,
                error,
                do_sample: None,
                declared_fields: Vec::new(),
            },
            declared: None,
        }
    }
}

/// Stable backend kind name used in provenance reports.
#[must_use]
pub const fn model_kind_name(kind: ModelKind) -> &'static str {
    match kind {
        ModelKind::Inkling2Mini => "inkling2_mini",
        ModelKind::Qwen4_35BA3B => "qwen4_35b_a3b",
    }
}

/// Runtime residency settings reported by the loaded engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub struct RuntimeProvenance {
    /// Active draft limit.
    pub mtp_drafts: usize,
    /// Whether graph dispatch is enabled.
    pub graphs_enabled: bool,
    /// Active KV storage.
    pub kv_mode: String,
    /// Number of resident experts.
    pub experts_resident: usize,
    /// Number of checkpoint experts.
    pub experts_total: usize,
    /// Configured host RAM tier.
    pub host_ram_mode: String,
}

/// Which backend implementation and model produced a prepared request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct BackendProvenance {
    /// Backend implementation (`engine`, `mock`, or `custom`).
    pub backend: &'static str,
    /// Model identifier reported by the backend.
    pub model_id: String,
    /// Stable model family name.
    pub model_kind: &'static str,
    /// Checkpoint path, when the backend loaded one.
    pub model_path: Option<String>,
    /// Context window the backend was loaded with.
    pub max_ctx: usize,
    /// Provenance of the checkpoint sampling configuration.
    pub sampling_config: SamplingConfigProvenance,
    /// Runtime residency settings, when available.
    pub runtime: Option<RuntimeProvenance>,
}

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
    /// Prefill stopped before generation began.
    Cancelled,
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
            Self::Cancelled => 503,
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
            Self::Cancelled => "service_unavailable",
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
            Self::Cancelled => f.write_str("prefill cancelled"),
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
    /// Tool parameters declared as strings, so the Qwen parser keeps them
    /// verbatim instead of coercing JSON-looking text to typed values.
    pub tool_param_types: ToolParamTypes,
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
            tool_param_types: ToolParamTypes::default(),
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

    #[cfg(test)]
    pub(super) fn from_generation_json(bytes: &[u8]) -> Self {
        parse_generation_config(bytes)
            .map_or_else(|_| Self::default(), |declared| declared.to_params())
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
    /// Progress on a tool invocation before its closing fence.
    ToolProgress(ToolProgress),
    /// Prefill finished; always sent once, before any other piece.
    Prefilled {
        /// Tokens the prompt encoded to.
        prompt_tokens: usize,
        /// Prompt tokens served from a cached prefix.
        cached_tokens: usize,
    },
}

/// What one generation cost, in the units the CLI and the API report.
#[derive(Debug, Clone)]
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
    /// The requested stop sequence that ended the reply, if one did.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub stop_sequence: Option<String>,
    /// Whether the consumer ended the reply early; `finish_reason` stays `"stop"`.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub cancelled: bool,
}

impl GenStats {
    pub(crate) fn emit_eval_stats(&self) {
        eprintln!("inkwell-eval-stats: {}", serde_json::json!({
            "schema": 1,
            "prompt_tokens": self.prompt_tokens,
            "prefilled_tokens": self.prefilled_tokens,
            "cached_prompt_tokens": self.prompt_tokens - self.prefilled_tokens,
            "completion_tokens": self.completion_tokens,
            "prefill_ms": self.prefill_ms,
            "decode_ms": self.decode_ms,
            "finish_reason": self.finish_reason,
        }));
    }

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
