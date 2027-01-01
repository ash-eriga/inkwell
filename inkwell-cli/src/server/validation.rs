use serde_json::{json, Map, Value};
use crate::chat_template::{parse_effort, ToolCall, ToolSpec};
use super::MAX_STOP_SEQUENCES;
use super::admission::ServerInfo;
use super::types::ApiToolCall;

/// JSON type name for a validation message.
pub(super) fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// Resolve a request's reasoning effort, falling back to the server default.
pub(super) fn parse_effort_value(raw: Option<&Value>, default_effort: f32) -> Result<f32, String> {
    match raw {
        None | Some(Value::Null) => Ok(default_effort),
        Some(Value::String(s)) => parse_effort(Some(s)).map_err(|e| e.to_string()),
        Some(Value::Number(n)) => {
            let value = n
                .as_f64()
                .ok_or_else(|| format!("reasoning_effort is out of range: {n}"))?;
            if !(0.0..=0.99).contains(&value) {
                return Err(format!(
                    "reasoning_effort must be in [0.0, 0.99], got {value}"
                ));
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "the value is range-checked to [0.0, 0.99] first"
            )]
            let effort = value as f32;
            Ok(effort)
        }
        Some(other) => Err(format!(
            "reasoning_effort must be a string or number, got {}",
            json_type_name(other)
        )),
    }
}

/// Default thinking effort when `chat_template_kwargs.enable_thinking` is
/// `true` and the server default is `0.0`. Matches `"medium"` in
/// `chat_template::parse_effort` and Anthropic `"adaptive"`.
const DEFAULT_THINKING_EFFORT: f32 = 0.7;

/// Extract and validate `chat_template_kwargs.enable_thinking`.
fn parse_enable_thinking(chat_template_kwargs: Option<&Value>) -> Result<Option<bool>, String> {
    let map = match chat_template_kwargs {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Object(map)) => map,
        Some(other) => {
            return Err(format!(
                "chat_template_kwargs must be an object, got {}",
                json_type_name(other)
            ))
        }
    };
    match map.get("enable_thinking") {
        None => Ok(None),
        Some(Value::Bool(enabled)) => Ok(Some(*enabled)),
        Some(other) => Err(format!(
            "chat_template_kwargs.enable_thinking must be a boolean, got {}",
            json_type_name(other)
        )),
    }
}

/// Resolve chat reasoning effort from top-level `reasoning_effort` and
/// `chat_template_kwargs.enable_thinking`.
///
/// Explicit top-level `reasoning_effort` always takes precedence; when absent
/// or `null`, `enable_thinking: false` maps to `0.0` and `enable_thinking: true`
/// preserves a positive `default_effort` or falls back to
/// [`DEFAULT_THINKING_EFFORT`].
pub(super) fn resolve_chat_effort(
    reasoning_effort: Option<&Value>,
    chat_template_kwargs: Option<&Value>,
    default_effort: f32,
) -> Result<f32, String> {
    let enable_thinking = parse_enable_thinking(chat_template_kwargs)?;
    if let Some(raw) = reasoning_effort.filter(|value| !value.is_null()) {
        return parse_effort_value(Some(raw), default_effort);
    }
    match enable_thinking {
        Some(false) => Ok(0.0),
        Some(true) => Ok(if default_effort > 0.0 {
            default_effort
        } else {
            DEFAULT_THINKING_EFFORT
        }),
        None => Ok(default_effort),
    }
}

/// Validate `stop` (a string or up to [`MAX_STOP_SEQUENCES`] strings).
///
/// A non-string entry used to be dropped silently, so the answer ran past a stop
/// sequence the client thought it had set. An empty entry is rejected too: it is
/// a prefix of every reply.
pub(super) fn parse_stop(raw: Option<&Value>) -> Result<Vec<String>, String> {
    let Some(raw) = raw else { return Ok(Vec::new()) };
    match raw {
        Value::Null => Ok(Vec::new()),
        Value::String(s) if s.is_empty() => Err("stop must not be an empty string".to_owned()),
        Value::String(s) => Ok(vec![s.clone()]),
        Value::Array(items) => {
            if items.len() > MAX_STOP_SEQUENCES {
                return Err(format!(
                    "stop accepts at most {MAX_STOP_SEQUENCES} sequences, got {}",
                    items.len()
                ));
            }
            items
                .iter()
                .enumerate()
                .map(|(index, entry)| match entry {
                    Value::String(s) if s.is_empty() => {
                        Err(format!("stop[{index}] must not be an empty string"))
                    }
                    Value::String(s) => Ok(s.clone()),
                    other => Err(format!(
                        "stop[{index}] must be a string, got {}",
                        json_type_name(other)
                    )),
                })
                .collect()
        }
        other => Err(format!(
            "stop must be a string or an array of strings, got {}",
            json_type_name(other)
        )),
    }
}

/// Flatten a chat message `content` value into plain text.
///
/// `null` is an absent body, a string is the text itself, and an array is a list
/// of text parts. Everything else is rejected instead of becoming empty text.
pub(super) fn extract_content_text(value: &Value) -> Result<String, String> {
    match value {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                if let Some(text) = part.as_str() {
                    out.push_str(text);
                    continue;
                }
                let kind = part.get("type").and_then(Value::as_str).unwrap_or("text");
                if kind != "text" {
                    return Err(format!(
                        "non-text content parts (e.g. {kind}) are not supported"
                    ));
                }
                let Some(text) = part.get("text").and_then(Value::as_str) else {
                    return Err("text content parts must carry a string 'text' field".to_owned());
                };
                out.push_str(text);
            }
            Ok(out)
        }
        other => Err(format!(
            "message content must be a string, null, or an array of text parts, got {}",
            json_type_name(other)
        )),
    }
}

/// Reject an unknown `model` field instead of silently serving another model,
/// unless `--accept-any-model` opted into exactly that.
pub(super) fn validate_model(requested: Option<&str>, info: &ServerInfo) -> Result<(), String> {
    let available = &info.model_id;
    match requested {
        Some(model) if model != available && !info.accept_any_model => {
            Err(format!("model '{model}' not found; this server serves '{available}'"))
        }
        _ => Ok(()),
    }
}

/// Accepted `tool_choice` values, quoted in validation messages.
const TOOL_CHOICE_FORMS: &str = r#""auto" or "none""#;

/// Read the function name out of an object-form `tool_choice`.
///
/// Unknown fields are rejected rather than ignored, so a constraint this server
/// does not implement is never dropped silently.
fn parse_named_tool_choice(choice: &Map<String, Value>) -> Result<&str, String> {
    match choice.get("type") {
        Some(Value::String(kind)) if kind == "function" => {}
        Some(other) => {
            return Err(format!(
                "unsupported tool_choice.type: {other}; supported tool_choice values are {TOOL_CHOICE_FORMS}"
            ))
        }
        None => {
            return Err(format!(
                "tool_choice.type is required; supported tool_choice values are {TOOL_CHOICE_FORMS}"
            ))
        }
    }
    if let Some(key) = choice.keys().find(|key| !matches!(key.as_str(), "type" | "function")) {
        return Err(format!("tool_choice has an unknown field '{key}'"));
    }
    let function = choice
        .get("function")
        .and_then(Value::as_object)
        .ok_or_else(|| "tool_choice.function must be an object".to_owned())?;
    if let Some(key) = function.keys().find(|key| key.as_str() != "name") {
        return Err(format!("tool_choice.function has an unknown field '{key}'"));
    }
    function
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| "tool_choice.function.name must be a non-empty string".to_owned())
}

/// Resolve `tools` and `tool_choice` into the tools offered to the model.
///
/// An object-form `tool_choice` forces a named call, which generation cannot
/// enforce: narrowing the offered list still lets plain text succeed. Reject
/// it rather than silently behave like `"auto"`.
pub(super) fn parse_chat_tools(
    tools: Option<&Value>,
    tool_choice: Option<&Value>,
) -> Result<Vec<ToolSpec>, String> {
    let named = match tool_choice {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if s == "none" => return Ok(Vec::new()),
        Some(Value::String(s)) if s == "auto" => None,
        // Forced tool calls are not enforced anywhere, so accepting
        // `"required"` would silently downgrade to `"auto"`.
        Some(Value::String(s)) if s == "required" => {
            return Err(
                "tool_choice \"required\" is not supported: forced tool calls are not enforced; use \"auto\" and inspect tool_calls in the reply"
                    .to_owned(),
            )
        }
        Some(Value::Object(choice)) => Some(parse_named_tool_choice(choice)?),
        Some(other) => {
            return Err(format!(
                "unsupported tool_choice: {other}; supported values are {TOOL_CHOICE_FORMS}"
            ))
        }
    };
    let specs = parse_tool_specs(tools)?;
    let Some(name) = named else { return Ok(specs) };
    if specs.is_empty() {
        return Err(format!(
            "tool_choice names function '{name}', but tools is missing or empty"
        ));
    }
    if !specs.iter().any(|spec| spec.name == name) {
        return Err(format!("tool_choice names function '{name}', which is not defined in tools"));
    }
    Err(format!(
        "tool_choice names function '{name}', but forced tool_choice is not supported; use \"auto\" or \"none\""
    ))
}

/// Parse `OpenAI` `tools` definitions for `/v1/chat/completions`.
fn parse_tool_specs(tools: Option<&Value>) -> Result<Vec<ToolSpec>, String> {
    let defs = match tools {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(defs)) => defs,
        Some(other) => {
            return Err(format!(
                "tools must be an array, got {}",
                json_type_name(other)
            ))
        }
    };
    let mut out = Vec::with_capacity(defs.len());
    for (index, item) in defs.iter().enumerate() {
        let Some(object) = item.as_object() else {
            return Err(format!("tools[{index}] must be an object"));
        };
        let tool_type = object
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("function")
            .to_owned();
        if tool_type != "function" {
            return Err(format!(
                "tools[{index}]: unsupported tool type '{tool_type}' (only 'function' is supported)"
            ));
        }
        let function = object.get("function").and_then(Value::as_object).unwrap_or(object);
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("tools[{index}].function.name must be a non-empty string"))?
            .to_owned();
        out.push(ToolSpec {
            tool_type,
            name,
            description: function
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            parameters: function.get("parameters").cloned().unwrap_or_else(|| json!({})),
        });
    }
    Ok(out)
}

/// Turn the API's tool calls into template tool calls.
pub(super) fn parse_api_tool_calls(raw: Option<&[ApiToolCall]>) -> Result<Vec<ToolCall>, String> {
    let Some(calls) = raw else { return Ok(Vec::new()) };
    let mut out = Vec::with_capacity(calls.len());
    for (index, call) in calls.iter().enumerate() {
        let name = call.function.name.trim();
        if name.is_empty() {
            return Err(format!(
                "tool_calls[{index}].function.name must be a non-empty string"
            ));
        }
        let arguments = match &call.function.arguments {
            Value::Null => "{}".to_owned(),
            Value::String(s) if s.trim().is_empty() => "{}".to_owned(),
            Value::String(s) => {
                let parsed: Value = serde_json::from_str(s).map_err(|e| {
                    format!("tool_calls[{index}].function.arguments is not valid JSON: {e}")
                })?;
                if !parsed.is_object() {
                    return Err(format!(
                        "tool_calls[{index}].function.arguments must decode to a JSON object"
                    ));
                }
                s.clone()
            }
            Value::Object(_) => call.function.arguments.to_string(),
            other => {
                return Err(format!(
                    "tool_calls[{index}].function.arguments must be a JSON string or object, got {}",
                    json_type_name(other)
                ))
            }
        };
        out.push(ToolCall {
            id: call.id.clone(),
            name: name.to_owned(),
            arguments,
        });
    }
    Ok(out)
}

/// Render one tool call the way the `OpenAI` API expects it.
pub(super) fn format_tool_call_json(id: &str, index: usize, call: &ToolCall) -> Value {
    let call_id = if call.id.is_empty() {
        format!("call_{id}_{index}")
    } else {
        call.id.clone()
    };
    json!({
        "index": index,
        "id": call_id,
        "type": "function",
        "function": {
            "name": call.name,
            "arguments": call.arguments,
        },
    })
}
