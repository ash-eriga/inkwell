use serde::{Deserialize, Serialize};
use serde_json::Value;
use crate::backend::{GenParams, GenStats};
use crate::chat_template::ToolParamTypes;
use super::validation::parse_stop;

/// Largest accepted top-k cut; the sampler preallocates per candidate.
pub(super) const MAX_TOP_K: usize = 1_048_576;

#[derive(Debug, Deserialize)]
pub(super) struct ApiToolCallFunction {
    pub(super) name: String,
    #[serde(default)]
    pub(super) arguments: Value,
}

#[derive(Debug, Deserialize)]
pub(super) struct ApiToolCall {
    #[serde(default)]
    pub(super) id: String,
    pub(super) function: ApiToolCallFunction,
}

#[derive(Debug, Deserialize)]
pub(super) struct ApiMessage {
    pub(super) role: String,
    #[serde(default)]
    pub(super) content: Value,
    #[serde(default)]
    pub(super) reasoning_content: Option<String>,
    #[serde(default)]
    pub(super) name: Option<String>,
    #[serde(default)]
    pub(super) tool_call_id: Option<String>,
    #[serde(default)]
    pub(super) tool_calls: Option<Vec<ApiToolCall>>,
}

#[derive(Debug, Deserialize)]
pub(super) struct StreamOptions {
    #[serde(default)]
    pub(super) include_usage: bool,
}

/// Which framing the prompt uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PromptKind {
    Chat,
    Raw,
}

/// Sampling knobs shared by both completion endpoints: one definition keeps the
/// two request types from drifting apart.
#[derive(Debug, Default, Deserialize)]
pub(super) struct SamplingParams {
    #[serde(default)]
    pub(super) temperature: Option<f32>,
    #[serde(default)]
    pub(super) top_p: Option<f32>,
    #[serde(default)]
    pub(super) top_k: Option<usize>,
    #[serde(default)]
    pub(super) min_p: Option<f32>,
    #[serde(default)]
    pub(super) repeat_penalty: Option<f32>,
    #[serde(default)]
    pub(super) presence_penalty: Option<f32>,
    #[serde(default)]
    pub(super) frequency_penalty: Option<f32>,
    #[serde(default)]
    pub(super) max_tokens: Option<usize>,
    #[serde(default)]
    pub(super) stop: Option<Value>,
    #[serde(default)]
    pub(super) seed: Option<u64>,
    #[serde(default)]
    pub(super) n: Option<usize>,
}

impl SamplingParams {
    /// Reject options this server would otherwise silently ignore: a silent
    /// ignore looks like a working feature that produces wrong output.
    pub(super) fn validate(&self) -> Result<(), String> {
        if let Some(n) = self.n {
            if n != 1 {
                return Err(format!(
                    "n={n} is not supported: this server returns exactly one choice per request"
                ));
            }
        }
        if let Some(t) = self.temperature {
            if !t.is_finite() || !(0.0..=2.0).contains(&t) {
                return Err(format!(
                    "temperature must be a finite number in [0.0, 2.0], got {t}"
                ));
            }
        }
        if let Some(p) = self.top_p {
            if !p.is_finite() || p <= 0.0 || p > 1.0 {
                return Err(format!("top_p must be a finite number in (0.0, 1.0], got {p}"));
            }
        }
        if let Some(p) = self.min_p {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(format!("min_p must be a finite number in [0.0, 1.0], got {p}"));
            }
        }
        if let Some(k) = self.top_k {
            if k > MAX_TOP_K {
                return Err(format!("top_k must be at most {MAX_TOP_K}, got {k}"));
            }
        }
        for (name, value) in [
            ("repeat_penalty", self.repeat_penalty),
            ("presence_penalty", self.presence_penalty),
            ("frequency_penalty", self.frequency_penalty),
        ] {
            if let Some(v) = value {
                if !v.is_finite() {
                    return Err(format!("{name} must be a finite number, got {v}"));
                }
            }
        }
        if self.max_tokens == Some(0) {
            return Err("max_tokens must be at least 1".to_owned());
        }
        Ok(())
    }

    /// Build engine parameters from an already validated request.
    pub(super) fn to_gen(&self, kind: PromptKind, max_tokens: usize) -> Result<GenParams, String> {
        Ok(GenParams {
            max_tokens,
            temperature: self.temperature.unwrap_or(0.7),
            top_p: self.top_p.unwrap_or(0.95),
            top_k: self.top_k.unwrap_or(40),
            min_p: self.min_p.unwrap_or(0.05),
            repeat_penalty: self.repeat_penalty.unwrap_or(1.0),
            presence_penalty: self.presence_penalty.unwrap_or(0.0),
            frequency_penalty: self.frequency_penalty.unwrap_or(0.0),
            seed: self.seed,
            stop: parse_stop(self.stop.as_ref())?,
            chat_mode: kind == PromptKind::Chat,
            sampling_overrides: u8::from(self.temperature.is_some())
                | (u8::from(self.top_p.is_some()) << 1)
                | (u8::from(self.top_k.is_some()) << 2)
                | (u8::from(self.min_p.is_some()) << 3),
            tool_param_types: ToolParamTypes::default(),
        })
    }
}

#[derive(Debug, Deserialize)]
pub(super) struct ChatRequest {
    #[serde(default)]
    pub(super) model: Option<String>,
    pub(super) messages: Vec<ApiMessage>,
    #[serde(default)]
    pub(super) tools: Option<Value>,
    #[serde(default)]
    pub(super) tool_choice: Option<Value>,
    #[serde(default)]
    pub(super) max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub(super) stream: bool,
    #[serde(default)]
    pub(super) stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub(super) reasoning_effort: Option<Value>,
    #[serde(default)]
    pub(super) chat_template_kwargs: Option<Value>,
    #[serde(flatten)]
    pub(super) sampling: SamplingParams,
}

#[derive(Debug, Deserialize)]
pub(super) struct CompletionRequest {
    #[serde(default)]
    pub(super) model: Option<String>,
    pub(super) prompt: Value,
    #[serde(default)]
    pub(super) stream: bool,
    #[serde(flatten)]
    pub(super) sampling: SamplingParams,
}

#[derive(Debug, Deserialize)]
pub(super) struct TokenizeRequest {
    #[serde(default)]
    pub(super) text: Option<String>,
    #[serde(default)]
    pub(super) prompt: Option<String>,
    #[serde(default)]
    pub(super) add_special_tokens: bool,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub(super) struct UsageObj {
    pub(super) prompt_tokens: usize,
    pub(super) prompt_tokens_details: PromptTokensDetails,
    pub(super) completion_tokens: usize,
    pub(super) total_tokens: usize,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub(super) struct PromptTokensDetails {
    pub(super) cached_tokens: usize,
}

/// Usage counts reported to the client; `total` includes the prompt.
pub(super) fn usage_obj(stats: &GenStats) -> UsageObj {
    UsageObj {
        prompt_tokens: stats.prompt_tokens,
        prompt_tokens_details: PromptTokensDetails {
            cached_tokens: stats.prompt_tokens - stats.prefilled_tokens,
        },
        completion_tokens: stats.completion_tokens,
        total_tokens: stats.prompt_tokens + stats.completion_tokens,
    }
}
