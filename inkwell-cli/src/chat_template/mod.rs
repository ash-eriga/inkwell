//! Chat templates for both checkpoint families, the incremental prompt cache,
//! and the stream parsers that turn generated output back into channels.
//!
//! Rendering is tokenizer-agnostic: it produces [`PromptPart`]s, each either
//! template structure (encoded with special tokens enabled) or content (encoded
//! as plain text). Keeping the two apart is what stops a user's message from
//! injecting a control token and closing a turn early.

mod render;
mod qwen_render;
mod tools;
mod cache;
mod stream;
mod qwen_stream;
mod qwen_tool_stream;
#[cfg(test)]
mod tests;
#[allow(unused_imports)]
pub use render::{render_parts, inkling_role_token};
#[cfg(feature = "server")]
pub(crate) use render::remove_assistant_seed;
#[allow(unused_imports)]
pub use cache::{TextEncoder, encode_parts, ChatPromptCache};
#[allow(unused_imports)]
pub use stream::{StreamChannel, StreamEvent, InklingTextParser, ToolProgress};
pub use tools::ToolParamTypes;
#[allow(unused_imports)]
pub use qwen_stream::{QwenStreamParser, ChatStreamParser};
#[cfg(any(feature = "cuda", test))]
pub(crate) use qwen_stream::QwenControl;
#[cfg(any(feature = "cuda", test))]
pub(crate) use stream::{InklingControl, INKLING_CONTROLS};
use serde_json::Value;
use crate::backend::EngineError;

/// One OpenAI-compatible function tool definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolSpec {
    /// Tool type, normally `"function"`.
    pub tool_type: String,
    /// Function name the model must call.
    pub name: String,
    /// Human-readable description shown to the model.
    pub description: String,
    /// JSON Schema object describing the function parameters.
    pub parameters: Value,
}

/// One tool invocation, emitted by the model or replayed for an assistant turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    /// Caller-assigned id (`"call_0"`); empty when the model produced none.
    pub id: String,
    /// Invoked function name.
    pub name: String,
    /// JSON-encoded arguments object.
    pub arguments: String,
}

/// One chat turn.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChatMessage {
    /// `"system"`, `"developer"`, `"user"`, `"assistant"`, or `"tool"`.
    pub role: String,
    /// Message text.
    pub content: String,
    /// Prior assistant reasoning trace, replayed inside the thinking block.
    pub reasoning_content: Option<String>,
    /// Message name; on `"tool"` turns it names the called function.
    pub name: Option<String>,
    /// On a `"tool"` turn, the id of the assistant call it answers.
    pub tool_call_id: Option<String>,
    /// Tool calls the assistant requested.
    pub tool_calls: Vec<ToolCall>,
}

/// Parse `reasoning_effort`: `"none"`, `"minimal"`, `"low"`, `"medium"`,
/// `"high"`, `"xhigh"`, `"max"`, or a float in `[0.0, 0.99]`.
///
/// # Errors
///
/// [`EngineError::Unsupported`] when the value is not a known level or a number
/// in range.
pub fn parse_effort(raw: Option<&str>) -> Result<f32, EngineError> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(0.0);
    };
    let value = match s.to_ascii_lowercase().as_str() {
        "none" | "off" => 0.0,
        "minimal" => 0.1,
        "low" => 0.2,
        "medium" => 0.7,
        "high" => 0.9,
        "xhigh" | "max" => 0.99,
        other => other
            .parse::<f32>()
            .map_err(|_| EngineError::Unsupported(format!("unknown reasoning_effort: {s}")))?,
    };
    if !(0.0..=0.99).contains(&value) {
        return Err(EngineError::Unsupported(format!(
            "reasoning_effort must be in [0.0, 0.99], got {value}"
        )));
    }
    Ok(value)
}

/// What a [`PromptPart`] is: template structure or user/model text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptPartKind {
    /// Structure: encoded with special tokens enabled.
    Template,
    /// User or model text: encoded as plain text, so it can never inject a token.
    Content,
}

/// One contiguous run of prompt text with a single encoding mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptPart {
    /// Encoding mode for this run.
    pub kind: PromptPartKind,
    /// The text itself.
    pub text: String,
}
