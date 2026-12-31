//! Responses API shapes: request parsing, input translation, output items.

use serde::Deserialize;
use serde_json::{json, Value};

use crate::backend::GenStats;
use crate::chat_template::ChatMessage;
use crate::server::sse::ReplyContext;
use crate::server::types::{ApiToolCall, ApiToolCallFunction};
use crate::server::validation::{json_type_name, parse_api_tool_calls};

/// Fields that change the reply. `store`, `metadata`, `parallel_tool_calls` and
/// other fields without a local effect are accepted and ignored.
#[derive(Debug, Deserialize)]
pub(super) struct ResponsesRequest {
    pub(super) model: Option<String>,
    #[serde(default)]
    pub(super) input: Value,
    pub(super) instructions: Option<String>,
    pub(super) tools: Option<Value>,
    pub(super) tool_choice: Option<Value>,
    pub(super) reasoning: Option<ReasoningOptions>,
    pub(super) max_output_tokens: Option<usize>,
    #[serde(default)]
    pub(super) stream: bool,
    pub(super) temperature: Option<f32>,
    pub(super) top_p: Option<f32>,
    pub(super) previous_response_id: Option<Value>,
}

/// `reasoning` options. `summary` is ignored: the full trace is always sent.
#[derive(Debug, Deserialize)]
pub(super) struct ReasoningOptions {
    pub(super) effort: Option<Value>,
}

/// Reject a `tool_choice` that needs constrained decoding.
pub(super) fn check_tool_choice(choice: Option<&Value>) -> Result<(), String> {
    match choice {
        None | Some(Value::Null) => Ok(()),
        Some(Value::String(s)) if s == "auto" || s == "none" => Ok(()),
        Some(other) => Err(format!(
            "unsupported tool_choice: {other}; supported values are \"auto\" or \"none\""
        )),
    }
}

/// Translate `instructions` and `input` into chat turns.
pub(super) fn chat_messages(
    instructions: Option<&str>,
    input: &Value,
) -> Result<Vec<ChatMessage>, String> {
    let mut out = Vec::new();
    if let Some(text) = instructions.filter(|text| !text.is_empty()) {
        out.push(turn("system", text.to_owned()));
    }
    match input {
        Value::String(text) if !text.is_empty() => out.push(turn("user", text.clone())),
        Value::Array(items) if !items.is_empty() => {
            for (index, item) in items.iter().enumerate() {
                push_item(&mut out, item).map_err(|error| format!("input[{index}]: {error}"))?;
            }
        }
        Value::String(_) | Value::Array(_) => return Err("input must not be empty".to_owned()),
        other => {
            return Err(format!(
                "input must be a string or an array of items, got {}",
                json_type_name(other)
            ))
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

/// Append one input item. The API splits an assistant turn into reasoning,
/// message and call items; the template wants them back in one turn.
fn push_item(out: &mut Vec<ChatMessage>, item: &Value) -> Result<(), String> {
    let kind = match item.get("type") {
        Some(kind) => kind.as_str().ok_or("type must be a string")?,
        None => "message",
    };
    match kind {
        "message" => {
            let role = str_field(item, "role")?;
            let text = part_text(item.get("content").unwrap_or(&Value::Null))?;
            if role == "assistant" {
                assistant_turn(out, |last| last.content.is_empty() && last.tool_calls.is_empty())
                    .content = text;
            } else {
                out.push(turn(role, text));
            }
        }
        "reasoning" => {
            let text = reasoning_text(item)?;
            if !text.is_empty() {
                out.push(ChatMessage {
                    reasoning_content: Some(text),
                    ..turn("assistant", String::new())
                });
            }
        }
        "function_call" => {
            let calls = parse_api_tool_calls(Some(&[ApiToolCall {
                id: str_field(item, "call_id")?.to_owned(),
                function: ApiToolCallFunction {
                    name: str_field(item, "name")?.to_owned(),
                    arguments: item.get("arguments").cloned().unwrap_or_default(),
                },
            }]))?;
            assistant_turn(out, |_| true).tool_calls.extend(calls);
        }
        "function_call_output" => out.push(ChatMessage {
            tool_call_id: Some(str_field(item, "call_id")?.to_owned()),
            ..turn("tool", part_text(item.get("output").unwrap_or(&Value::Null))?)
        }),
        other => return Err(format!("unsupported input item type '{other}'")),
    }
    Ok(())
}

/// The trailing assistant turn when `extends` allows it, else a new one.
fn assistant_turn(
    out: &mut Vec<ChatMessage>,
    extends: impl FnOnce(&ChatMessage) -> bool,
) -> &mut ChatMessage {
    let extend = out.last().is_some_and(|last| last.role == "assistant" && extends(last));
    if !extend {
        out.push(turn("assistant", String::new()));
    }
    out.last_mut().expect("an assistant turn was just ensured")
}

fn str_field<'a>(item: &'a Value, field: &str) -> Result<&'a str, String> {
    item.get(field)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{field} must be a string"))
}

/// Flatten a string or an array of text parts.
fn part_text(value: &Value) -> Result<String, String> {
    let parts = match value {
        Value::Null => return Ok(String::new()),
        Value::String(text) => return Ok(text.clone()),
        Value::Array(parts) => parts,
        other => {
            return Err(format!(
                "content must be a string or an array of text parts, got {}",
                json_type_name(other)
            ))
        }
    };
    let mut out = String::new();
    for part in parts {
        match str_field(part, "type")? {
            "input_text" | "output_text" | "text" | "summary_text" | "reasoning_text" => {
                out.push_str(str_field(part, "text")?);
            }
            "refusal" => out.push_str(str_field(part, "refusal")?),
            other => return Err(format!("content parts of type '{other}' are not supported")),
        }
    }
    Ok(out)
}

/// Replayed reasoning: the raw trace when the client kept it, else the summary.
fn reasoning_text(item: &Value) -> Result<String, String> {
    let content = part_text(item.get("content").unwrap_or(&Value::Null))?;
    if content.is_empty() {
        part_text(item.get("summary").unwrap_or(&Value::Null))
    } else {
        Ok(content)
    }
}

/// What one output item carries besides its text.
#[derive(Debug)]
pub(super) enum ItemKind {
    Reasoning,
    Message,
    FunctionCall { call_id: String, name: String },
}

/// One item of a response's `output`.
#[derive(Debug)]
pub(super) struct OutputItem {
    pub(super) kind: ItemKind,
    /// Reasoning trace, visible text, or JSON arguments, depending on `kind`.
    pub(super) text: String,
}

/// Event names and field keys one item kind streams with.
#[derive(Debug, Clone, Copy)]
pub(super) struct Wire {
    /// Event prefix and index field of the item's single part, if it has parts.
    pub(super) part: Option<(&'static str, &'static str)>,
    /// Prefix of the `.delta` and `.done` text events.
    pub(super) text: &'static str,
    /// Field carrying the full text in the `.done` event.
    pub(super) text_key: &'static str,
}

impl OutputItem {
    /// An empty function call, named after its position when the model gave it no id.
    pub(super) fn function_call(
        response_id: &str,
        index: usize,
        call_id: String,
        name: String,
    ) -> Self {
        let call_id = if call_id.is_empty() {
            format!("call_{response_id}_{index}")
        } else {
            call_id
        };
        Self {
            kind: ItemKind::FunctionCall { call_id, name },
            text: String::new(),
        }
    }

    pub(super) const fn is_function_call(&self) -> bool {
        matches!(self.kind, ItemKind::FunctionCall { .. })
    }

    pub(super) const fn wire(&self) -> Wire {
        match self.kind {
            ItemKind::Reasoning => Wire {
                part: Some(("response.reasoning_summary_part", "summary_index")),
                text: "response.reasoning_summary_text",
                text_key: "text",
            },
            ItemKind::Message => Wire {
                part: Some(("response.content_part", "content_index")),
                text: "response.output_text",
                text_key: "text",
            },
            ItemKind::FunctionCall { .. } => Wire {
                part: None,
                text: "response.function_call_arguments",
                text_key: "arguments",
            },
        }
    }

    pub(super) fn id(&self, response_id: &str, index: usize) -> String {
        let prefix = match self.kind {
            ItemKind::Reasoning => "rs",
            ItemKind::Message => "msg",
            ItemKind::FunctionCall { .. } => "fc",
        };
        format!("{prefix}_{response_id}_{index}")
    }

    /// The item's single text part.
    pub(super) fn part(&self) -> Value {
        if matches!(self.kind, ItemKind::Reasoning) {
            json!({ "type": "summary_text", "text": self.text })
        } else {
            json!({ "type": "output_text", "text": self.text, "annotations": [] })
        }
    }

    /// The item as `output` carries it; parts are absent until text arrives.
    pub(super) fn to_json(&self, response_id: &str, index: usize, status: &str) -> Value {
        let id = self.id(response_id, index);
        let parts = || if self.text.is_empty() { Vec::new() } else { vec![self.part()] };
        match &self.kind {
            ItemKind::Reasoning => json!({
                "id": id,
                "type": "reasoning",
                "status": status,
                "summary": parts(),
            }),
            ItemKind::Message => json!({
                "id": id,
                "type": "message",
                "status": status,
                "role": "assistant",
                "content": parts(),
            }),
            ItemKind::FunctionCall { call_id, name } => json!({
                "id": id,
                "type": "function_call",
                "status": status,
                "call_id": call_id,
                "name": name,
                "arguments": self.text,
            }),
        }
    }
}

/// Whether the reply ran into its token limit.
pub(super) fn is_truncated(stats: &GenStats) -> bool {
    stats.finish_reason == "length"
}

/// A `response` object without usage, as the opening and failure events carry it.
pub(super) fn response_object(context: &ReplyContext<'_>, status: &str, output: Vec<Value>) -> Value {
    json!({
        "id": context.id,
        "object": "response",
        "created_at": context.created,
        "status": status,
        "model": context.model,
        "output": Value::Array(output),
        "previous_response_id": null,
        "store": false,
        "error": null,
        "incomplete_details": null,
        "usage": null,
    })
}

/// The terminal `response` object of a reply that was not aborted.
///
/// `reasoning_tokens` counts streamed reasoning pieces, which is close to but
/// not exactly the token count, so it is capped by the exact total.
pub(super) fn finished_response(
    context: &ReplyContext<'_>,
    stats: &GenStats,
    output: Vec<Value>,
    reasoning_tokens: usize,
) -> Value {
    let truncated = is_truncated(stats);
    let output_text: String = output
        .iter()
        .filter(|item| item["type"] == "message")
        .filter_map(|item| item["content"][0]["text"].as_str())
        .collect();
    let outcome = if truncated { "incomplete" } else { "completed" };
    let mut response = response_object(context, outcome, output);
    if truncated {
        response["incomplete_details"] = json!({ "reason": "max_output_tokens" });
    }
    response["output_text"] = Value::String(output_text);
    response["usage"] = json!({
        "input_tokens": stats.prompt_tokens,
        "input_tokens_details": {
            "cached_tokens": stats.prompt_tokens - stats.prefilled_tokens,
        },
        "output_tokens": stats.completion_tokens,
        "output_tokens_details": {
            "reasoning_tokens": reasoning_tokens.min(stats.completion_tokens),
        },
        "total_tokens": stats.prompt_tokens + stats.completion_tokens,
    });
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_items_fold_back_into_assistant_turns() {
        let input = json!([
            {"role": "user", "content": [{"type": "input_text", "text": "read a and b"}]},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "plan"}]},
            {"type": "message", "role": "assistant",
             "content": [{"type": "output_text", "text": "reading"}]},
            {"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{\"path\":\"a\"}"},
            {"type": "function_call", "call_id": "c2", "name": "read", "arguments": "{\"path\":\"b\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": "A"},
            {"type": "function_call_output", "call_id": "c2",
             "output": [{"type": "input_text", "text": "B"}]},
            {"type": "message", "role": "assistant", "content": "done"},
        ]);
        let messages = chat_messages(Some("be terse"), &input).unwrap();
        let roles: Vec<&str> = messages.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["system", "user", "assistant", "tool", "tool", "assistant"]);
        let assistant = &messages[2];
        assert_eq!(assistant.reasoning_content.as_deref(), Some("plan"));
        assert_eq!(assistant.content, "reading");
        assert_eq!(assistant.tool_calls.len(), 2);
        assert_eq!(assistant.tool_calls[1].id, "c2");
        assert_eq!(messages[4].tool_call_id.as_deref(), Some("c2"));
        assert_eq!(messages[4].content, "B");
        assert_eq!(messages[5].content, "done");
    }

    #[test]
    fn unsupported_input_is_named_by_index() {
        for (input, expected) in [
            (json!([]), "must not be empty"),
            (json!(7), "a number"),
            (json!([{"type": "web_search_call"}]), "input[0]: unsupported input item type"),
            (json!([{"role": "user", "content": [{"type": "input_image"}]}]), "input_image"),
            (json!([{"type": "function_call", "call_id": "c", "name": "f", "arguments": "[1]"}]),
             "JSON object"),
        ] {
            let error = chat_messages(None, &input).unwrap_err();
            assert!(error.contains(expected), "{error}");
        }
    }
}
