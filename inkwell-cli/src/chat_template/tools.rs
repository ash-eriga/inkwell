use std::collections::HashMap;
use serde_json::{Map, Value};
use crate::backend::EngineError;
use super::{ToolSpec, ToolCall, ChatMessage};

pub(super) fn validate_tools(tools: &[ToolSpec]) -> Result<(), EngineError> {
    for (index, tool) in tools.iter().enumerate() {
        if tool.name.trim().is_empty() {
            return Err(EngineError::Unsupported(format!(
                "tools[{index}].function.name must be a non-empty string"
            )));
        }
    }
    Ok(())
}

/// Inkling's tool block: a flat array of `{description, name, parameters, type}`.
pub(super) fn inkling_tool_json(tools: &[ToolSpec]) -> String {
    let specs: Vec<Value> = tools
        .iter()
        .map(|tool| {
            let mut obj = Map::new();
            obj.insert("description".to_owned(), Value::String(tool.description.clone()));
            obj.insert("name".to_owned(), Value::String(tool.name.clone()));
            obj.insert("parameters".to_owned(), tool.parameters.clone());
            obj.insert(
                "type".to_owned(),
                Value::String(if tool.tool_type.is_empty() {
                    "function".to_owned()
                } else {
                    tool.tool_type.clone()
                }),
            );
            Value::Object(obj)
        })
        .collect();
    Value::Array(specs).to_string()
}

/// Qwen's tool block: `OpenAI`'s wrapped `{type, function}` specs.
pub(super) fn qwen_tool_json(tools: &[ToolSpec]) -> String {
    let specs: Vec<Value> = tools
        .iter()
        .map(|tool| {
            let mut function = Map::new();
            function.insert("name".to_owned(), Value::String(tool.name.clone()));
            function.insert(
                "description".to_owned(),
                Value::String(tool.description.clone()),
            );
            function.insert("parameters".to_owned(), tool.parameters.clone());
            let mut obj = Map::new();
            obj.insert("function".to_owned(), Value::Object(function));
            obj.insert(
                "type".to_owned(),
                Value::String(if tool.tool_type.is_empty() {
                    "function".to_owned()
                } else {
                    tool.tool_type.clone()
                }),
            );
            Value::Object(obj)
        })
        .collect();
    Value::Array(specs).to_string()
}

/// Validate one tool call from `messages[index]` and parse its JSON arguments.
pub(super) fn validate_tool_call(
    index: usize,
    tc: &ToolCall,
    header_name: Option<&str>,
) -> Result<Value, EngineError> {
    if tc.name.is_empty() {
        return Err(EngineError::Unsupported(format!(
            "messages[{index}]: tool call function name must not be empty"
        )));
    }
    if let Some(name) = header_name {
        if name != tc.name {
            return Err(EngineError::Unsupported(format!(
                "messages[{index}]: assistant name {name} does not match its tool call {}",
                tc.name
            )));
        }
    }
    if tc.arguments.trim().is_empty() {
        return Ok(Value::Object(Map::new()));
    }
    let parsed: Value = serde_json::from_str(&tc.arguments).map_err(|e| {
        EngineError::Unsupported(format!(
            "messages[{index}]: tool call '{}' arguments must be valid JSON: {e}",
            tc.name
        ))
    })?;
    if !parsed.is_object() {
        return Err(EngineError::Unsupported(format!(
            "messages[{index}]: tool call '{}' arguments must be a JSON object",
            tc.name
        )));
    }
    Ok(parsed)
}

/// Inkling's tool payload: `{"name":…,"args":…}` with canonical argument keys.
pub(super) fn inkling_tool_payload(
    index: usize,
    tc: &ToolCall,
    header_name: Option<&str>,
) -> Result<String, EngineError> {
    let args = validate_tool_call(index, tc, header_name)?;
    let name_json = serde_json::to_string(&tc.name).map_err(|e| {
        EngineError::Unsupported(format!("failed to serialize the tool name: {e}"))
    })?;
    Ok(format!(r#"{{"name":{name_json},"args":{args}}}"#))
}

/// Qwen's tool payload: `{"name":…,"arguments":…}` with sorted keys.
pub(super) fn qwen_tool_payload(
    index: usize,
    tc: &ToolCall,
    header_name: Option<&str>,
) -> Result<String, EngineError> {
    let args = validate_tool_call(index, tc, header_name)?;
    let mut obj = Map::new();
    obj.insert("name".to_owned(), Value::String(tc.name.clone()));
    obj.insert("arguments".to_owned(), args);
    Ok(Value::Object(obj).to_string())
}

/// `tool_call_id -> function name` for the assistant turns visited so far.
///
/// Built in one forward pass, so a `tool` message resolves its name in O(1)
/// instead of rescanning the conversation for every tool result.
#[derive(Debug, Default)]
pub(super) struct ToolCallNames<'a> {
    pub(super) by_id: HashMap<&'a str, &'a str>,
}

impl<'a> ToolCallNames<'a> {
    /// Record `msg`'s tool calls when it is an assistant turn. Later turns
    /// overwrite earlier ones: the latest preceding call with an id wins.
    pub(super) fn record(&mut self, msg: &'a ChatMessage) {
        if msg.role != "assistant" {
            return;
        }
        for tc in &msg.tool_calls {
            if !tc.id.is_empty() && !tc.name.is_empty() {
                self.by_id.insert(tc.id.as_str(), tc.name.as_str());
            }
        }
    }

    /// Header name shown for `msg`'s turn.
    pub(super) fn header_name(&self, msg: &'a ChatMessage) -> Option<&'a str> {
        match msg.role.as_str() {
            "tool" => msg
                .name
                .as_deref()
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    msg.tool_call_id
                        .as_deref()
                        .filter(|s| !s.is_empty())
                        .and_then(|id| self.by_id.get(id).copied())
                }),
            "assistant" => msg.name.as_deref().filter(|s| !s.is_empty()),
            _ => None,
        }
    }
}
