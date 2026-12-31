use std::collections::{HashMap, HashSet};
use std::fmt;
use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};
use crate::backend::EngineError;
use super::{ToolSpec, ToolCall, ChatMessage};

/// Parameters whose tool schema declares them as plain JSON strings, keyed by
/// function name and parameter name.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolParamTypes {
    string_params: HashMap<String, HashSet<String>>,
}

impl ToolParamTypes {
    /// Extract declared string parameters from the request's tool schemas.
    #[must_use]
    pub fn from_tools(tools: &[ToolSpec]) -> Self {
        let mut string_params = HashMap::new();
        for tool in tools {
            let Some(properties) = tool.parameters.get("properties").and_then(Value::as_object) else {
                continue;
            };
            let names: HashSet<String> = properties
                .iter()
                .filter(|(_, schema)| schema_declares_string(schema))
                .map(|(name, _)| name.clone())
                .collect();
            if !names.is_empty() {
                string_params.insert(tool.name.clone(), names);
            }
        }
        Self { string_params }
    }

    /// Whether `param` of `tool` was declared as a JSON string.
    #[must_use]
    pub fn is_string(&self, tool: &str, param: &str) -> bool {
        self.string_params
            .get(tool)
            .is_some_and(|params| params.contains(param))
    }
}

fn schema_declares_string(schema: &Value) -> bool {
    match schema.get("type") {
        Some(Value::String(kind)) => kind == "string",
        Some(Value::Array(kinds)) => {
            let mut has_string = false;
            let only_string_or_null = kinds.iter().all(|kind| match kind.as_str() {
                Some("string") => {
                    has_string = true;
                    true
                }
                Some("null") => true,
                _ => false,
            });
            has_string && only_string_or_null
        }
        _ => false,
    }
}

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

/// JSON value that preserves object key insertion order, matching Python's
/// `json.loads` / `dict` order used by the checkpoint encoder.
pub(super) enum OrderedJson {
    Null,
    Bool(bool),
    Number(serde_json::Number),
    String(String),
    Array(Vec<Self>),
    Object(Vec<(String, Self)>),
}

impl<'de> Deserialize<'de> for OrderedJson {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct OrderedJsonVisitor;

        impl<'de> Visitor<'de> for OrderedJsonVisitor {
            type Value = OrderedJson;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON value")
            }

            fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E> {
                Ok(OrderedJson::Bool(value))
            }

            fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E> {
                Ok(OrderedJson::Number(value.into()))
            }

            fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E> {
                Ok(OrderedJson::Number(value.into()))
            }

            fn visit_f64<E: serde::de::Error>(self, value: f64) -> Result<Self::Value, E> {
                let number = serde_json::Number::from_f64(value)
                    .ok_or_else(|| E::custom("non-finite JSON number"))?;
                Ok(OrderedJson::Number(number))
            }

            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E> {
                Ok(OrderedJson::String(value.to_owned()))
            }

            fn visit_string<E>(self, value: String) -> Result<Self::Value, E> {
                Ok(OrderedJson::String(value))
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(OrderedJson::Null)
            }

            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(OrderedJson::Null)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut values = Vec::new();
                while let Some(value) = seq.next_element()? {
                    values.push(value);
                }
                Ok(OrderedJson::Array(values))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut pairs: Vec<(String, OrderedJson)> = Vec::new();
                while let Some((key, value)) = map.next_entry::<String, OrderedJson>()? {
                    if let Some(existing) =
                        pairs.iter_mut().find(|(entry, _)| entry.as_str() == key.as_str())
                    {
                        existing.1 = value;
                    } else {
                        pairs.push((key, value));
                    }
                }
                Ok(OrderedJson::Object(pairs))
            }
        }

        deserializer.deserialize_any(OrderedJsonVisitor)
    }
}

/// Serialize a string exactly like Python's `json.dumps(..., ensure_ascii=False)`.
fn json_string(value: &str) -> String {
    serde_json::to_string(value).expect("serializing a string to JSON cannot fail")
}

fn push_json_string(out: &mut String, value: &str) {
    out.push_str(&json_string(value));
}

/// Serialize a JSON value with Python's default `json.dumps` separators
/// (`", "` and `": "`) and `ensure_ascii=False`.
fn push_py_json_value(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(number) => out.push_str(&number.to_string()),
        Value::String(text) => push_json_string(out, text),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                push_py_json_value(item, out);
            }
            out.push(']');
        }
        Value::Object(object) => {
            out.push('{');
            for (index, (key, item)) in object.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                push_json_string(out, key);
                out.push_str(": ");
                push_py_json_value(item, out);
            }
            out.push('}');
        }
    }
}

fn push_py_ordered_json(value: &OrderedJson, out: &mut String) {
    match value {
        OrderedJson::Null => out.push_str("null"),
        OrderedJson::Bool(true) => out.push_str("true"),
        OrderedJson::Bool(false) => out.push_str("false"),
        OrderedJson::Number(number) => out.push_str(&number.to_string()),
        OrderedJson::String(text) => push_json_string(out, text),
        OrderedJson::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                push_py_ordered_json(item, out);
            }
            out.push(']');
        }
        OrderedJson::Object(object) => {
            out.push('{');
            for (index, (key, item)) in object.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                push_json_string(out, key);
                out.push_str(": ");
                push_py_ordered_json(item, out);
            }
            out.push('}');
        }
    }
}

/// Qwen's tool declaration: one `OpenAI` `{type, function}` object, formatted
/// like the checkpoint encoder's `json.dumps(..., ensure_ascii=False)`.
pub(super) fn qwen_tool_schema(tool: &ToolSpec) -> String {
    let tool_type = if tool.tool_type.is_empty() {
        "function"
    } else {
        tool.tool_type.as_str()
    };
    let mut out = String::from("{\"type\": ");
    push_json_string(&mut out, tool_type);
    out.push_str(", \"function\": {\"name\": ");
    push_json_string(&mut out, &tool.name);
    out.push_str(", \"description\": ");
    push_json_string(&mut out, &tool.description);
    out.push_str(", \"parameters\": ");
    push_py_json_value(&tool.parameters, &mut out);
    out.push_str("}}");
    out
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

/// Qwen's tool-call arguments as ordered `(key, rendered value)` pairs.
///
/// Values follow `_as_text` from the checkpoint encoder: strings stay raw,
/// every other JSON value is rendered like Python's `json.dumps`.
pub(super) fn qwen_tool_arguments(
    index: usize,
    tc: &ToolCall,
    header_name: Option<&str>,
) -> Result<Vec<(String, String)>, EngineError> {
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
    let trimmed = tc.arguments.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let parsed: OrderedJson = serde_json::from_str(trimmed).map_err(|e| {
        EngineError::Unsupported(format!(
            "messages[{index}]: tool call '{}' arguments must be valid JSON: {e}",
            tc.name
        ))
    })?;
    let OrderedJson::Object(pairs) = parsed else {
        return Err(EngineError::Unsupported(format!(
            "messages[{index}]: tool call '{}' arguments must be a JSON object",
            tc.name
        )));
    };
    Ok(pairs
        .into_iter()
        .map(|(key, value)| {
            let text = match value {
                OrderedJson::String(string) => string,
                other => {
                    let mut rendered = String::new();
                    push_py_ordered_json(&other, &mut rendered);
                    rendered
                }
            };
            (key, text)
        })
        .collect())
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
