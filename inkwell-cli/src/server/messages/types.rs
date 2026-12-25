//! Messages API shapes: request parsing and translation onto chat turns.

use serde::Deserialize;
use serde_json::{json, Value};

use crate::backend::GenStats;
use crate::chat_template::{ChatMessage, ToolCall, ToolSpec};
use crate::server::validation::json_type_name;

/// Fields that change the reply. `metadata`, `cache_control` and other fields
/// without a local effect are accepted and ignored.
#[derive(Debug, Deserialize)]
pub(super) struct MessagesRequest {
    pub(super) model: Option<String>,
    pub(super) messages: Vec<InputMessage>,
    /// Required by `/v1/messages`, absent from `count_tokens` requests.
    pub(super) max_tokens: Option<usize>,
    pub(super) system: Option<Value>,
    pub(super) tools: Option<Value>,
    pub(super) tool_choice: Option<Value>,
    pub(super) thinking: Option<Value>,
    #[serde(default)]
    pub(super) stream: bool,
    pub(super) temperature: Option<f32>,
    pub(super) top_p: Option<f32>,
    pub(super) top_k: Option<usize>,
    pub(super) stop_sequences: Option<Value>,
}

/// One conversation turn; `content` is a string or an array of blocks.
#[derive(Debug, Deserialize)]
pub(super) struct InputMessage {
    role: String,
    content: Value,
}

/// Map `thinking` onto the reasoning effort scale.
pub(super) fn thinking_effort(thinking: Option<&Value>, default_effort: f32) -> Result<f32, String> {
    let Some(thinking) = thinking.filter(|value| !value.is_null()) else {
        return Ok(default_effort);
    };
    match type_of(thinking) {
        "disabled" => Ok(0.0),
        "adaptive" => Ok(0.7),
        "enabled" => thinking
            .get("budget_tokens")
            .and_then(Value::as_u64)
            .map(budget_effort)
            .ok_or_else(|| "thinking.budget_tokens must be a non-negative integer".to_owned()),
        other => Err(format!(
            "unsupported thinking.type '{other}'; supported values are 'enabled', 'adaptive' and 'disabled'"
        )),
    }
}

/// Bands around the budgets Claude Code has used per level: 4,000, 10,000 and
/// 31,999 tokens.
const fn budget_effort(budget: u64) -> f32 {
    match budget {
        0..=4_096 => 0.2,
        4_097..=12_288 => 0.7,
        12_289..=24_576 => 0.9,
        _ => 0.99,
    }
}

/// Parse `tools` and `tool_choice`.
pub(super) fn parse_tools(
    tools: Option<&Value>,
    tool_choice: Option<&Value>,
) -> Result<Vec<ToolSpec>, String> {
    if let Some(choice) = tool_choice.filter(|value| !value.is_null()) {
        match type_of(choice) {
            "auto" => {}
            "none" => return Ok(Vec::new()),
            other => {
                return Err(format!(
                    "unsupported tool_choice type '{other}'; supported values are 'auto' and 'none'"
                ))
            }
        }
    }
    let defs = match tools {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(defs)) => defs,
        Some(other) => {
            return Err(format!("tools must be an array, got {}", json_type_name(other)))
        }
    };
    defs.iter()
        .enumerate()
        .map(|(index, tool)| tool_spec(&format!("tools[{index}]"), tool))
        .collect()
}

fn tool_spec(at: &str, tool: &Value) -> Result<ToolSpec, String> {
    // Client tools have no type or `custom`; everything else runs on
    // Anthropic's servers (web search, code execution, ...).
    if let Some(kind) = tool.get("type").and_then(Value::as_str).filter(|kind| *kind != "custom") {
        return Err(format!(
            "{at}: unsupported tool type '{kind}' (only client tools with an input_schema are supported)"
        ));
    }
    let name = str_field(tool, "name", at)?.trim();
    if name.is_empty() {
        return Err(format!("{at}.name must not be empty"));
    }
    let schema = tool
        .get("input_schema")
        .filter(|schema| schema.is_object())
        .ok_or_else(|| format!("{at}.input_schema must be an object"))?;
    Ok(ToolSpec {
        tool_type: "function".to_owned(),
        name: name.to_owned(),
        description: tool
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        parameters: schema.clone(),
    })
}

/// Translate `system` and `messages` into chat turns.
pub(super) fn chat_messages(
    system: Option<&Value>,
    messages: &[InputMessage],
) -> Result<Vec<ChatMessage>, String> {
    if messages.is_empty() {
        return Err("messages must not be empty".to_owned());
    }
    let mut out = Vec::with_capacity(messages.len() + 1);
    let system = text_blocks(system.unwrap_or(&Value::Null), "system")?;
    if !system.is_empty() {
        out.push(turn("system", system));
    }
    for (index, message) in messages.iter().enumerate() {
        let at = format!("messages[{index}].content");
        match message.role.as_str() {
            "user" => push_user(&mut out, &at, &message.content)?,
            "assistant" => out.push(assistant_turn(&at, &message.content)?),
            other => {
                return Err(format!(
                    "messages[{index}].role must be 'user' or 'assistant', got '{other}'"
                ))
            }
        }
    }
    Ok(out)
}

fn turn(role: &str, content: String) -> ChatMessage {
    ChatMessage {
        role: role.to_owned(),
        content,
        ..ChatMessage::default()
    }
}

/// Split a user turn: every tool result becomes a `tool` turn, followed by one
/// `user` turn with the remaining text.
fn push_user(out: &mut Vec<ChatMessage>, at: &str, content: &Value) -> Result<(), String> {
    let Value::Array(blocks) = content else {
        if !content.is_string() {
            return Err(content_type_error(at, content));
        }
        out.push(turn("user", text_blocks(content, at)?));
        return Ok(());
    };
    if blocks.is_empty() {
        return Err(format!("{at} must not be empty"));
    }
    let mut texts = Vec::new();
    for block in blocks {
        if type_of(block) == "tool_result" {
            out.push(tool_result(at, block)?);
        } else {
            texts.push(text_block(block, at)?);
        }
    }
    if !texts.is_empty() {
        out.push(turn("user", texts.join("\n")));
    }
    Ok(())
}

fn tool_result(at: &str, block: &Value) -> Result<ChatMessage, String> {
    let mut content = text_blocks(block.get("content").unwrap_or(&Value::Null), at)?;
    // The template has no error flag, so the model is told in the text.
    if block.get("is_error").and_then(Value::as_bool) == Some(true) {
        content.insert_str(0, "[tool error] ");
    }
    Ok(ChatMessage {
        tool_call_id: Some(str_field(block, "tool_use_id", at)?.to_owned()),
        ..turn("tool", content)
    })
}

fn assistant_turn(at: &str, content: &Value) -> Result<ChatMessage, String> {
    let mut message = turn("assistant", String::new());
    let blocks = match content {
        Value::String(text) => {
            message.content.clone_from(text);
            return Ok(message);
        }
        Value::Array(blocks) => blocks,
        other => return Err(content_type_error(at, other)),
    };
    let mut reasoning = String::new();
    for block in blocks {
        match type_of(block) {
            "text" => message.content.push_str(str_field(block, "text", at)?),
            "thinking" => reasoning.push_str(str_field(block, "thinking", at)?),
            // Encrypted for Anthropic's own models; nothing here can read it.
            "redacted_thinking" => {}
            "tool_use" => message.tool_calls.push(ToolCall {
                id: str_field(block, "id", at)?.to_owned(),
                name: str_field(block, "name", at)?.to_owned(),
                arguments: match block.get("input") {
                    None | Some(Value::Null) => "{}".to_owned(),
                    Some(input @ Value::Object(_)) => input.to_string(),
                    Some(other) => {
                        return Err(format!(
                            "{at}: tool_use input must be an object, got {}",
                            json_type_name(other)
                        ))
                    }
                },
            }),
            other => return Err(block_type_error(at, other)),
        }
    }
    message.reasoning_content = (!reasoning.is_empty()).then_some(reasoning);
    Ok(message)
}

/// Flatten a string or an array of text blocks; `null` is an absent body.
fn text_blocks(value: &Value, at: &str) -> Result<String, String> {
    match value {
        Value::Null => Ok(String::new()),
        Value::String(text) => Ok(text.clone()),
        Value::Array(blocks) => {
            let texts: Result<Vec<&str>, String> =
                blocks.iter().map(|block| text_block(block, at)).collect();
            Ok(texts?.join("\n"))
        }
        other => Err(content_type_error(at, other)),
    }
}

fn text_block<'a>(block: &'a Value, at: &str) -> Result<&'a str, String> {
    match type_of(block) {
        "text" => str_field(block, "text", at),
        other => Err(block_type_error(at, other)),
    }
}

/// The `type` tag of a block or option object, empty when it has none.
fn type_of(value: &Value) -> &str {
    value.get("type").and_then(Value::as_str).unwrap_or_default()
}

fn str_field<'a>(value: &'a Value, field: &str, at: &str) -> Result<&'a str, String> {
    value
        .get(field)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{at}: {field} must be a string"))
}

fn content_type_error(at: &str, value: &Value) -> String {
    format!("{at} must be a string or an array of blocks, got {}", json_type_name(value))
}

fn block_type_error(at: &str, kind: &str) -> String {
    format!("{at}: content blocks of type '{kind}' are not supported")
}

/// Client-facing id of the reply's `index`-th tool call.
pub(super) fn tool_use_id(message_id: &str, index: usize, call_id: &str) -> String {
    if call_id.is_empty() {
        format!("toolu_{message_id}_{index}")
    } else {
        call_id.to_owned()
    }
}

/// Usage as of the end of prefill. Anthropic's `input_tokens` leaves out what
/// the cache served.
pub(super) fn input_usage(prompt_tokens: usize, cached_tokens: usize) -> Value {
    json!({
        "input_tokens": prompt_tokens - cached_tokens,
        "cache_read_input_tokens": cached_tokens,
        "cache_creation_input_tokens": 0,
        "output_tokens": 0,
    })
}

/// Why the reply ended, in Anthropic's vocabulary.
pub(super) fn stop_reason(stats: &GenStats, tool_calls: usize) -> &'static str {
    if stats.finish_reason == "length" {
        "max_tokens"
    } else if tool_calls > 0 {
        "tool_use"
    } else if stats.stop_sequence.is_some() {
        "stop_sequence"
    } else {
        "end_turn"
    }
}

/// The matched sequence, reported only when it is the stop reason.
pub(super) fn stop_sequence<'a>(stats: &'a GenStats, reason: &str) -> Option<&'a str> {
    stats.stop_sequence.as_deref().filter(|_| reason == "stop_sequence")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn translate(system: &Value, messages: Value) -> Result<Vec<ChatMessage>, String> {
        let messages: Vec<InputMessage> = serde_json::from_value(messages).unwrap();
        chat_messages(Some(system), &messages)
    }

    #[test]
    fn mixed_blocks_translate_to_ordered_chat_turns() {
        let system = json!([
            {"type": "text", "text": "one", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "two"},
        ]);
        let messages = translate(&system, json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "plan", "signature": ""},
                {"type": "redacted_thinking", "data": "opaque"},
                {"type": "text", "text": "reading"},
                {"type": "tool_use", "id": "t1", "name": "read", "input": {"path": "a"}},
                {"type": "tool_use", "id": "t2", "name": "read", "input": {}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "A"},
                {"type": "tool_result", "tool_use_id": "t2", "is_error": true,
                 "content": [{"type": "text", "text": "missing"}]},
                {"type": "text", "text": "go on"},
            ]},
        ])).unwrap();
        let turns: Vec<(&str, &str)> = messages
            .iter()
            .map(|m| (m.role.as_str(), m.content.as_str()))
            .collect();
        assert_eq!(turns, [
            ("system", "one\ntwo"),
            ("user", "hi"),
            ("assistant", "reading"),
            ("tool", "A"),
            ("tool", "[tool error] missing"),
            ("user", "go on"),
        ]);
        assert_eq!(messages[2].reasoning_content.as_deref(), Some("plan"));
        assert_eq!(messages[2].tool_calls[0].arguments, r#"{"path":"a"}"#);
        assert_eq!(messages[4].tool_call_id.as_deref(), Some("t2"));
    }

    #[test]
    fn unsupported_content_is_rejected() {
        for (messages, expected) in [
            (json!([]), "must not be empty"),
            (json!([{"role": "system", "content": "x"}]), "role must be"),
            (json!([{"role": "user", "content": [{"type": "image"}]}]), "'image'"),
            (json!([{"role": "user", "content": 7}]), "a number"),
            (json!([{"role": "user", "content": [{"type": "tool_result"}]}]), "tool_use_id"),
        ] {
            let error = translate(&Value::Null, messages).unwrap_err();
            assert!(error.contains(expected), "{error}");
        }
    }

    #[test]
    fn thinking_maps_onto_effort_levels() {
        for (thinking, expected) in [
            (json!({"type": "disabled"}), 0.0_f32),
            (json!({"type": "adaptive"}), 0.7),
            (json!({"type": "enabled", "budget_tokens": 4_000}), 0.2),
            (json!({"type": "enabled", "budget_tokens": 10_000}), 0.7),
            (json!({"type": "enabled", "budget_tokens": 16_000}), 0.9),
            (json!({"type": "enabled", "budget_tokens": 31_999}), 0.99),
            (Value::Null, 0.5),
        ] {
            let effort = thinking_effort(Some(&thinking), 0.5).unwrap();
            assert_eq!(effort.to_bits(), expected.to_bits(), "{thinking}");
        }
        assert!(thinking_effort(Some(&json!({"type": "enabled"})), 0.0).is_err());
        assert!(thinking_effort(Some(&json!({"type": "turbo"})), 0.0).is_err());
    }
}
