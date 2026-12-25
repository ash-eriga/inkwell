use serde_json::{json, Value};
use crate::backend::ConstraintSpec;
use crate::chat_template::{parse_effort, ToolCall, ToolSpec};
use super::MAX_STOP_SEQUENCES;
use super::types::ApiToolCall;

/// Parsed `OpenAI` `tool_choice` directive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ParsedToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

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

/// Validate `stop` (a string or up to four strings).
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

/// Reject an unknown `model` field instead of silently serving another model.
pub(super) fn validate_model(requested: Option<&str>, available: &str) -> Result<(), String> {
    match requested {
        Some(model) if model != available => {
            Err(format!("model '{model}' not found; this server serves '{available}'"))
        }
        _ => Ok(()),
    }
}

/// Parse `OpenAI` `tool_choice` for `/v1/chat/completions`.
pub(super) fn parse_tool_choice(raw: Option<&Value>) -> Result<ParsedToolChoice, String> {
    match raw {
        None | Some(Value::Null) => Ok(ParsedToolChoice::Auto),
        Some(Value::String(s)) => match s.as_str() {
            "auto" => Ok(ParsedToolChoice::Auto),
            "none" => Ok(ParsedToolChoice::None),
            "required" => Ok(ParsedToolChoice::Required),
            _ => Err(format!(
                "unsupported tool_choice: \"{s}\"; supported values are \"auto\", \"none\", \"required\", or {{\"type\":\"function\",\"function\":{{\"name\":\"...\"}}}}"
            )),
        },
        Some(Value::Object(map)) => {
            let choice_type = map.get("type").and_then(Value::as_str).ok_or_else(|| {
                "tool_choice object must carry a string 'type' field set to \"function\"".to_owned()
            })?;
            if choice_type != "function" {
                return Err(format!(
                    "unsupported tool_choice type '{choice_type}' (only 'function' is supported)"
                ));
            }
            let function = map.get("function").and_then(Value::as_object).ok_or_else(|| {
                "tool_choice.function must be an object".to_owned()
            })?;
            let name = function
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| {
                    "tool_choice.function.name must be a non-empty string".to_owned()
                })?;
            Ok(ParsedToolChoice::Named(name.to_owned()))
        }
        Some(other) => Err(format!(
            "unsupported tool_choice: {other}; supported values are \"auto\", \"none\", \"required\", or {{\"type\":\"function\",\"function\":{{\"name\":\"...\"}}}}"
        )),
    }
}

/// Parse `OpenAI` `response_format` for `/v1/chat/completions`.
///
/// Both `strict: true` and `strict: false` compile and enforce the validated
/// JSON Schema via `inkwell-sampler`; unsupported or invalid schema keywords
/// are rejected upfront instead of being ignored.
pub(super) fn parse_response_format(raw: Option<&Value>) -> Result<Option<ConstraintSpec>, String> {
    let Some(raw) = raw else { return Ok(None) };
    if raw.is_null() {
        return Ok(None);
    }
    let Some(map) = raw.as_object() else {
        return Err(format!(
            "response_format must be an object, got {}",
            json_type_name(raw)
        ));
    };
    let kind = map.get("type").and_then(Value::as_str).ok_or_else(|| {
        "response_format.type must be a string (\"text\", \"json_object\", or \"json_schema\")"
            .to_owned()
    })?;
    match kind {
        "text" => Ok(None),
        "json_object" => Ok(Some(ConstraintSpec::JsonObject)),
        "json_schema" => {
            let spec = map.get("json_schema").and_then(Value::as_object).ok_or_else(|| {
                "response_format.json_schema must be an object".to_owned()
            })?;
            let name = match spec.get("name") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
                Some(Value::String(_)) => {
                    return Err("response_format.json_schema.name must not be empty".to_owned());
                }
                Some(other) => {
                    return Err(format!(
                        "response_format.json_schema.name must be a string, got {}",
                        json_type_name(other)
                    ));
                }
            };
            let strict = match spec.get("strict") {
                None | Some(Value::Null) => false,
                Some(Value::Bool(flag)) => *flag,
                Some(other) => {
                    return Err(format!(
                        "response_format.json_schema.strict must be a boolean, got {}",
                        json_type_name(other)
                    ));
                }
            };
            let schema = spec.get("schema").ok_or_else(|| {
                "response_format.json_schema.schema is required".to_owned()
            })?;
            if !schema.is_object() && !schema.is_boolean() {
                return Err(format!(
                    "response_format.json_schema.schema must be an object or boolean, got {}",
                    json_type_name(schema)
                ));
            }
            Ok(Some(ConstraintSpec::JsonSchema {
                name,
                schema: schema.clone(),
                strict,
            }))
        }
        other => Err(format!(
            "unsupported response_format type '{other}'; supported values are \"text\", \"json_object\", or \"json_schema\""
        )),
    }
}

/// Reject `stop` sequences alongside a structured-output or forced tool-call
/// constraint.
///
/// Stop matching runs on decoded text before the reply is finalized, so a stop
/// sequence can slice a JSON or tool-call payload while still reporting
/// `finish_reason: "stop"`. Rejecting the combination before queueing keeps
/// constrained replies well-formed for both streaming and collected responses.
pub(super) fn validate_constrained_stop(
    stop: &[String],
    constraint: Option<&ConstraintSpec>,
) -> Result<(), String> {
    if constraint.is_some() && !stop.is_empty() {
        return Err(
            "stop sequences cannot be combined with response_format or forced tool_choice"
                .to_owned(),
        );
    }
    Ok(())
}

/// Resolve mutual exclusivity and build the request's [`ConstraintSpec`].
///
/// Forced `tool_choice` (`"required"` or named function) and structured
/// `response_format` (`"json_object"` or `"json_schema"`) are mutually
/// exclusive and rejected with `400 invalid_request`.
pub(super) fn resolve_request_constraint(
    tools: &[ToolSpec],
    tool_choice: &ParsedToolChoice,
    response_format: Option<ConstraintSpec>,
) -> Result<Option<ConstraintSpec>, String> {
    let forced_tool = match tool_choice {
        ParsedToolChoice::Auto | ParsedToolChoice::None => None,
        ParsedToolChoice::Required => Some(None),
        ParsedToolChoice::Named(name) => Some(Some(name.clone())),
    };
    if let Some(forced_name) = forced_tool {
        if response_format.is_some() {
            return Err(
                "response_format cannot be combined with forced tool_choice".to_owned(),
            );
        }
        if tools.is_empty() {
            return Err(
                "forced tool_choice requires at least one declared tool".to_owned(),
            );
        }
        if let Some(ref name) = forced_name {
            if !tools.iter().any(|tool| tool.name == *name) {
                return Err(format!("tool_choice names unknown tool '{name}'"));
            }
        }
        return Ok(Some(ConstraintSpec::ToolCall {
            tools: tools.to_vec(),
            forced_name,
        }));
    }
    Ok(response_format)
}

/// Parse `OpenAI` `tools` definitions for `/v1/chat/completions`.
///
/// `tool_choice` is the already-parsed directive; `"none"` suppresses the
/// declared tools.
pub(super) fn parse_chat_tools(
    tools: Option<&Value>,
    tool_choice: &ParsedToolChoice,
) -> Result<Vec<ToolSpec>, String> {
    if matches!(tool_choice, ParsedToolChoice::None) {
        return Ok(Vec::new());
    }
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
