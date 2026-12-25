//! Shared request preparation for `run`, `chat`, and `serve`: one template render,
//! one sampling resolution, one stop policy, and provenance for both.

use std::fmt;
use serde::Serialize;
use inkwell_core::ModelKind;
use crate::backend::{
    prompt_opens_in_thinking, resolve_special_tokens, Backend, BackendProvenance, EngineError,
    GenParams, ModelSamplingConfig, SamplingConfigProvenance, SamplingConfigState,
};
use crate::chat_template::{render_parts, ChatMessage, PromptPart, PromptPartKind, ToolSpec};

mod strict;
#[cfg(feature = "server")]
pub use strict::validate_strict_context;

/// Which production surface prepared a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub enum RequestSurface {
    /// `inkwell run`.
    Run,
    /// The interactive `inkwell chat` REPL.
    Chat,
    /// `/v1/chat/completions`.
    ServeChat,
    /// `/v1/completions`.
    ServeCompletion,
}

/// Why request preparation failed.
#[derive(Debug)]
pub enum PrepareError {
    /// Template rendering failed.
    Engine(EngineError),
    /// The checkpoint sampling configuration is unusable for strict evaluation.
    ModelConfig(String),
    /// The request's sampling or stop options are unusable for strict evaluation.
    Request(String),
}

impl fmt::Display for PrepareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Engine(error) => write!(f, "{error}"),
            Self::ModelConfig(message) | Self::Request(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for PrepareError {}

impl From<PrepareError> for EngineError {
    fn from(error: PrepareError) -> Self {
        match error {
            PrepareError::Engine(error) => error,
            PrepareError::ModelConfig(message) | PrepareError::Request(message) => {
                Self::Unsupported(message)
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum EvalMode { Normal, Strict }

impl From<bool> for EvalMode {
    fn from(strict: bool) -> Self {
        if strict { Self::Strict } else { Self::Normal }
    }
}

/// Static backend and sampling state needed to prepare requests off the worker.
#[derive(Debug, Clone)]
pub struct PrepareContext {
    /// Backend identity and provenance.
    pub backend: BackendProvenance,
    /// Checkpoint sampling defaults and how they were loaded.
    pub model_sampling: ModelSamplingConfig,
    /// Model family for template rendering.
    pub kind: ModelKind,
    /// Special-token metadata for upfront constraint validation.
    #[cfg_attr(
        not(feature = "server"),
        expect(dead_code, reason = "only the HTTP server validates constraints upfront")
    )]
    pub special_tokens: inkwell_sampler::fsm::SpecialTokens,
    /// Strict evaluation mode.
    pub strict_eval: bool,
}

impl PrepareContext {
    /// Capture the preparation context from a loaded backend.
    #[must_use]
    pub fn from_backend(backend: &dyn Backend, mode: EvalMode) -> Self {
        let model_sampling = backend.sampling_config();
        let mut provenance = backend.provenance();
        provenance.sampling_config = model_sampling.provenance.clone();
        let special_tokens = resolve_special_tokens(
            backend.model_kind(),
            backend.eos_id(),
            |tok| backend.token_id(tok),
            std::iter::empty(),
        );
        Self {
            backend: provenance,
            model_sampling,
            kind: backend.model_kind(),
            special_tokens,
            strict_eval: mode == EvalMode::Strict,
        }
    }

    fn profile(&self) -> String {
        format!(
            "backend={} model={} kind={} config={}",
            self.backend.backend,
            self.backend.model_id,
            self.backend.model_kind,
            self.model_sampling
                .provenance
                .path
                .as_deref()
                .unwrap_or("none"),
        )
    }
}

/// Where one resolved sampling field came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SamplingFieldSource {
    /// Explicit CLI flag or HTTP request field.
    Explicit,
    /// Declared by the checkpoint's `generation_config.json`.
    CheckpointConfig,
    /// Built-in [`GenParams::default`] (production fallback or omitted key).
    EngineDefault,
}

impl SamplingFieldSource {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Explicit => "explicit",
            Self::CheckpointConfig => "checkpoint_config",
            Self::EngineDefault => "engine_default",
        }
    }
}

/// Provenance for one sampling field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SamplingFieldProvenance {
    /// Field name.
    pub field: &'static str,
    /// Resolved value formatted for reports.
    pub value: String,
    /// Where the resolved value came from.
    pub source: SamplingFieldSource,
    /// File path or fallback description when applicable.
    pub origin: Option<String>,
}

/// Provenance of the resolved sampling fields for one request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SamplingProvenance {
    /// Resolved fields in stable order.
    pub fields: Vec<SamplingFieldProvenance>,
}

/// Maximum tokens and stop sequences shared with the engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct StopPolicy {
    /// Completion token limit.
    pub max_tokens: usize,
    /// Stop sequences.
    pub stop: Vec<String>,
}

/// Provenance metadata attached to a prepared request.
#[derive(Debug, Clone, Serialize)]
pub struct RequestProvenance {
    /// Report schema version.
    pub schema: u8,
    /// Production surface that prepared the request.
    pub surface: RequestSurface,
    /// Whether strict evaluation mode was active.
    pub strict_eval: bool,
    /// Reasoning effort, for templated chat requests.
    pub effort: Option<f32>,
    /// Backend identity and checkpoint provenance.
    pub backend: BackendProvenance,
    /// Resolved sampling field provenance.
    pub sampling: SamplingProvenance,
}

/// One request ready for encoding and generation on any production surface.
#[derive(Debug, Clone)]
pub struct PreparedRequest {
    /// Prompt parts rendered by the real chat template, or one content part for raw text.
    pub parts: Vec<PromptPart>,
    /// Fully resolved generation parameters.
    pub params: GenParams,
    /// Stop policy derived from the resolved parameters.
    pub stop_policy: StopPolicy,
    /// Backend, sampling, and surface provenance.
    pub provenance: RequestProvenance,
}

impl PreparedRequest {
    /// Render a chat request and resolve its sampling parameters.
    ///
    /// # Errors
    /// Template validation failures or strict-evaluation sampling/config errors.
    pub fn prepare_chat(
        context: &PrepareContext,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        effort: f32,
        requested: &GenParams,
        surface: RequestSurface,
    ) -> Result<Self, PrepareError> {
        let parts = render_parts(messages, tools, effort, context.kind)
            .map_err(PrepareError::Engine)?;
        let resolution = resolve_sampling(context, requested)?;
        Ok(Self::finish(parts, resolution, surface, Some(effort), context))
    }

    /// Prepare a raw completion prompt without chat templating.
    ///
    /// # Errors
    /// Strict-evaluation sampling/config errors.
    #[cfg_attr(not(any(feature = "server", test)), allow(dead_code))]
    pub fn prepare_raw(
        context: &PrepareContext,
        prompt: String,
        requested: &GenParams,
        surface: RequestSurface,
    ) -> Result<Self, PrepareError> {
        let parts = vec![PromptPart {
            kind: PromptPartKind::Content,
            text: prompt,
        }];
        let resolution = resolve_sampling(context, requested)?;
        Ok(Self::finish(parts, resolution, surface, None, context))
    }

    fn finish(
        parts: Vec<PromptPart>,
        resolution: SamplingResolution,
        surface: RequestSurface,
        effort: Option<f32>,
        context: &PrepareContext,
    ) -> Self {
        let mut params = resolution.params;
        params.chat_mode = effort.is_some();
        params.in_thinking = prompt_opens_in_thinking(&parts);
        let stop_policy = StopPolicy {
            max_tokens: params.max_tokens,
            stop: params.stop.clone(),
        };
        let provenance = RequestProvenance {
            schema: 1,
            surface,
            strict_eval: context.strict_eval,
            effort,
            backend: context.backend.clone(),
            sampling: resolution.provenance,
        };
        Self {
            parts,
            params,
            stop_policy,
            provenance,
        }
    }

    /// Machine-readable report for strict evaluation consumers.
    #[must_use]
    pub fn eval_report(&self) -> serde_json::Value {
        serde_json::json!({
            "schema": self.provenance.schema,
            "surface": self.provenance.surface,
            "strict_eval": self.provenance.strict_eval,
            "effort": self.provenance.effort,
            "backend": &self.provenance.backend,
            "sampling": {
                "resolved": {
                    "temperature": self.params.temperature,
                    "top_p": self.params.top_p,
                    "top_k": self.params.top_k,
                    "min_p": self.params.min_p,
                    "repeat_penalty": self.params.repeat_penalty,
                    "presence_penalty": self.params.presence_penalty,
                    "frequency_penalty": self.params.frequency_penalty,
                    "max_tokens": self.params.max_tokens,
                    "seed": self.params.seed,
                    "stop": &self.params.stop,
                    "chat_mode": self.params.chat_mode,
                },
                "provenance": &self.provenance.sampling,
            },
            "stop_policy": &self.stop_policy,
            "prompt": {
                "parts": self.parts.len(),
                "text_bytes": self.parts.iter().map(|part| part.text.len()).sum::<usize>(),
            },
        })
    }

    /// Print the provenance report line to stderr in strict evaluation mode.
    pub fn emit_eval_provenance_if_strict(&self) {
        if !self.provenance.strict_eval {
            return;
        }
        eprintln!("inkwell-eval-provenance: {}", self.eval_report());
    }
}

struct SamplingResolution {
    params: GenParams,
    provenance: SamplingProvenance,
}

fn field_provenance(
    field: &'static str,
    value: String,
    source: SamplingFieldSource,
    config: &SamplingConfigProvenance,
) -> SamplingFieldProvenance {
    let origin = match source {
        SamplingFieldSource::Explicit => None,
        SamplingFieldSource::CheckpointConfig => config.path.clone(),
        SamplingFieldSource::EngineDefault => Some("GenParams::default".to_owned()),
    };
    SamplingFieldProvenance { field, value, source, origin }
}

fn format_f32(value: f32) -> String {
    format!("{value:?}")
}

fn resolve_sampling(
    context: &PrepareContext,
    requested: &GenParams,
) -> Result<SamplingResolution, PrepareError> {
    if context.strict_eval {
        strict::validate_strict_context(context)?;
    }
    let defaults = &context.model_sampling.params;
    let declared = context.model_sampling.declared.as_ref();
    let config = &context.model_sampling.provenance;
    let mut params = requested.clone();

    let explicit_temperature = requested.sampling_overrides & 1 != 0;
    if !explicit_temperature {
        params.temperature = defaults.temperature;
    }
    let explicit_top_p = requested.sampling_overrides & 2 != 0;
    if !explicit_top_p {
        params.top_p = defaults.top_p;
    }
    let explicit_top_k = requested.sampling_overrides & 4 != 0;
    if !explicit_top_k {
        params.top_k = defaults.top_k;
    }
    let explicit_min_p = requested.sampling_overrides & 8 != 0;
    if !explicit_min_p {
        params.min_p = defaults.min_p;
    }
    params.sampling_overrides = 0x0F;

    let source = |explicit, declared| match (explicit, declared && config.state == SamplingConfigState::Loaded) {
        (true, _) => SamplingFieldSource::Explicit,
        (false, true) => SamplingFieldSource::CheckpointConfig,
        (false, false) => SamplingFieldSource::EngineDefault,
    };
    let fields = vec![
        field_provenance("temperature", format_f32(params.temperature), source(explicit_temperature, declared.is_some_and(|d| d.temperature.is_some())), config),
        field_provenance("top_p", format_f32(params.top_p), source(explicit_top_p, declared.is_some_and(|d| d.top_p.is_some())), config),
        field_provenance("top_k", params.top_k.to_string(), source(explicit_top_k, declared.is_some_and(|d| d.top_k.is_some())), config),
        field_provenance("min_p", format_f32(params.min_p), source(explicit_min_p, declared.is_some_and(|d| d.min_p.is_some())), config),
    ];
    if context.strict_eval {
        strict::validate_strict_resolved(context, &params, &fields)?;
    }
    Ok(SamplingResolution {
        params,
        provenance: SamplingProvenance { fields },
    })
}

/// Emit a startup provenance line for `serve --strict-eval`.
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub fn emit_context_provenance(surface: &'static str, context: &PrepareContext) {
    eprintln!(
        "inkwell-eval-provenance: {}",
        serde_json::json!({
            "schema": 1,
            "surface": surface,
            "strict_eval": context.strict_eval,
            "backend": &context.backend,
            "sampling_config": &context.model_sampling.provenance,
        })
    );
}
