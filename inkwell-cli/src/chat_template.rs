//! Inkling-2 chat template rendering and structured output stream parsing.

use serde_json::{Map, Value};
use std::collections::HashMap;

use inkwell_tokenizer::Tokenizer;

/// One OpenAI-compatible function tool definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolSpec {
    /// Tool type (typically `"function"`).
    pub tool_type: String,
    /// Function name.
    pub name: String,
    /// Human-readable description shown to the model.
    pub description: String,
    /// JSON Schema object describing the function parameters.
    pub parameters: Value,
}

/// One tool invocation emitted by or replayed for an assistant turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    /// Caller-assigned tool call id (e.g. `"call_0"`).
    pub id: String,
    /// Invoked function name.
    pub name: String,
    /// JSON-encoded arguments object (e.g. `{"city":"Paris"}`).
    pub arguments: String,
}

/// One chat turn in an OpenAI-compatible conversation.
#[derive(Debug, Clone, Default)]
pub struct ChatMessage {
    /// `"system"`, `"developer"`, `"user"`, `"assistant"`, or `"tool"`.
    pub role: String,
    /// Message text content.
    pub content: String,
    /// Optional prior assistant reasoning trace.
    pub reasoning_content: Option<String>,
    /// Optional message name (e.g. tool name on `role: "tool"`).
    pub name: Option<String>,
    /// Optional `tool_call_id` on `role: "tool"` messages.
    pub tool_call_id: Option<String>,
    /// Optional tool calls on `role: "assistant"` messages.
    pub tool_calls: Vec<ToolCall>,
}

impl ChatMessage {
    /// Template token that opens a turn for `role`, or `None` when the role is
    /// not part of the Inkling template. One definition shared by the renderer
    /// and the HTTP server's up-front role validation.
    #[must_use]
    pub fn role_token(role: &str) -> Option<&'static str> {
        match role {
            "system" | "developer" => Some("<|message_system|>"),
            "user" => Some("<|message_user|>"),
            "assistant" => Some("<|message_model|>"),
            "tool" => Some("<|message_tool|>"),
            _ => None,
        }
    }
}

/// Parse `reasoning_effort` (`"none"`, `"minimal"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`, `"max"`, or float in `[0.0, 0.99]`).
pub fn parse_effort(raw: Option<&str>) -> Result<f32, String> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(0.0);
    };
    let val = match s.to_ascii_lowercase().as_str() {
        "none" | "off" => 0.0,
        "minimal" => 0.1,
        "low" => 0.2,
        "medium" => 0.7,
        "high" => 0.9,
        "xhigh" | "max" => 0.99,
        other => other
            .parse::<f32>()
            .map_err(|_| format!("unknown reasoning_effort: {s}"))?,
    };
    if !(0.0..=0.99).contains(&val) {
        return Err(format!("reasoning_effort must be in [0.0, 0.99], got {val}"));
    }
    Ok(val)
}

fn format_effort(effort: f32) -> String {
    if effort == 0.0 {
        "0".to_owned()
    } else {
        let s = format!("{effort:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

/// Assistant opener the template appends after the last message so the model
/// starts writing. Constant, so an incremental encoder can strip it, encode the
/// conversation body once, and put it back.
const ASSISTANT_SEED: &str = "<|message_model|><|content_text|>";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PromptPartKind {
    /// Template structure: encoded with special tokens enabled.
    Template,
    /// User- or model-supplied text: encoded as plain text.
    Content,
}

/// One contiguous run of prompt text with a single encoding mode.
#[derive(Debug)]
pub(crate) struct PromptPart {
    pub(crate) kind: PromptPartKind,
    pub(crate) text: String,
}

fn push_part(parts: &mut Vec<PromptPart>, kind: PromptPartKind, text: &str) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = parts.last_mut().filter(|p| p.kind == kind) {
        last.text.push_str(text);
    } else {
        parts.push(PromptPart {
            kind,
            text: text.to_owned(),
        });
    }
}

/// Reject a tool declaration the template cannot name.
///
/// Called by [`render_chat_parts`] up front and by [`serialize_tool_declarations`]
/// while rendering, so a declaration rejected before the first SSE byte is exactly
/// a declaration the renderer would also reject.
fn validate_tool_declarations(tools: &[ToolSpec]) -> Result<(), String> {
    for (index, tool) in tools.iter().enumerate() {
        if tool.name.trim().is_empty() {
            return Err(format!(
                "tools[{index}].function.name must be a non-empty string"
            ));
        }
    }
    Ok(())
}

fn serialize_tool_declarations(tools: &[ToolSpec]) -> Result<String, String> {
    validate_tool_declarations(tools)?;
    let specs: Vec<Value> = tools
        .iter()
        .map(|t| {
            let mut obj = Map::new();
            obj.insert(
                "description".to_owned(),
                Value::String(t.description.clone()),
            );
            obj.insert("name".to_owned(), Value::String(t.name.clone()));
            obj.insert("parameters".to_owned(), t.parameters.clone());
            obj.insert(
                "type".to_owned(),
                Value::String(if t.tool_type.is_empty() {
                    "function".to_owned()
                } else {
                    t.tool_type.clone()
                }),
            );
            Value::Object(obj)
        })
        .collect();
    serde_json::to_string(&specs)
        .map_err(|e| format!("failed to serialize tool declarations: {e}"))
}

/// Validate one tool call against the assistant header name it was emitted with
/// and parse its JSON object arguments.
///
/// Shared by `chat_prompt_parts` (which then renders the payload) and the
/// up-front validation in [`render_chat_parts`], so a malformed tool call is
/// rejected before the server commits to an SSE response.
fn validate_tool_call(tc: &ToolCall, header_name: Option<&str>) -> Result<Value, String> {
    if tc.name.is_empty() {
        return Err("tool call function name must not be empty".to_owned());
    }
    if let Some(name) = header_name {
        if name != tc.name {
            return Err(format!(
                "assistant name {name} does not match its tool call {}",
                tc.name
            ));
        }
    }
    if tc.arguments.trim().is_empty() {
        Ok(Value::Object(Map::new()))
    } else {
        let parsed: Value = serde_json::from_str(&tc.arguments).map_err(|e| {
            format!(
                "tool call '{}' arguments must be valid JSON: {e}",
                tc.name
            )
        })?;
        if !parsed.is_object() {
            return Err(format!(
                "tool call '{}' arguments must be a JSON object",
                tc.name
            ));
        }
        Ok(parsed)
    }
}

/// Validate one tool call and render its `<|content_invoke_tool_json|>` payload.
///
/// `serde_json` is built without `preserve_order`, so its object map is a
/// `BTreeMap` and `to_string` already emits keys in sorted order: the output is
/// canonical without a second sorting pass.
fn tool_call_payload(tc: &ToolCall, header_name: Option<&str>) -> Result<String, String> {
    let args_val = validate_tool_call(tc, header_name)?;
    let name_json = serde_json::to_string(&tc.name)
        .map_err(|e| format!("failed to serialize tool name: {e}"))?;
    let args_json = serde_json::to_string(&args_val)
        .map_err(|e| format!("failed to serialize tool call arguments: {e}"))?;
    Ok(format!(r#"{{"name":{name_json},"args":{args_json}}}"#))
}

/// `tool_call_id -> function name` for the assistant turns visited so far.
///
/// Built in one forward pass: a `role: "tool"` message resolves to the *most
/// recently seen* assistant turn that used its `tool_call_id`, in O(1) instead
/// of rescanning the whole conversation for every tool result.
#[derive(Debug, Default)]
struct ToolCallNames<'a> {
    by_id: HashMap<&'a str, &'a str>,
}

impl<'a> ToolCallNames<'a> {
    /// Record `msg`'s tool calls when it is an assistant turn.
    fn record(&mut self, msg: &'a ChatMessage) {
        if msg.role != "assistant" {
            return;
        }
        for tc in &msg.tool_calls {
            if !tc.id.is_empty() && !tc.name.is_empty() {
                // Later turns overwrite earlier ones: the latest preceding
                // assistant call wins when an id is reused across turns.
                self.by_id.insert(tc.id.as_str(), tc.name.as_str());
            }
        }
    }

    /// Header name shown inside `msg`'s `<|message_*|>` block.
    fn header_name(&self, msg: &'a ChatMessage) -> Option<&'a str> {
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

/// Template token that opens `msg`'s turn, or the indexed `400` message when the
/// role is not part of the template.
fn message_role_token(index: usize, msg: &ChatMessage) -> Result<&'static str, String> {
    ChatMessage::role_token(&msg.role)
        .ok_or_else(|| format!("messages[{index}]: unsupported message role: {}", msg.role))
}

/// Render a conversation into prompt parts, validating it on the way.
///
/// This is the single place a chat request is validated: it returns the first
/// problem found (an out-of-range `effort`, a tool declaration the template
/// cannot name, an unsupported message role with its index, an empty tool-call
/// function name, an assistant `name` that disagrees with its tool call, or
/// tool-call arguments that are not a JSON object). The HTTP server calls it
/// before the first SSE byte, then hands the parts to the inference worker,
/// which only encodes them, so a request is parsed and validated once instead
/// of three times.
///
/// # Errors
///
/// Returns the first validation problem, as a message fit for `error.message`.
pub(crate) fn render_chat_parts(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: f32,
) -> Result<Vec<PromptPart>, String> {
    if !(0.0..=0.99).contains(&effort) {
        return Err(format!(
            "reasoning_effort must be in [0.0, 0.99], got {effort}"
        ));
    }
    if !tools.is_empty() {
        validate_tool_declarations(tools)?;
    }
    chat_prompt_parts(messages, tools, effort)
}

fn push_message_header(
    parts: &mut Vec<PromptPart>,
    role_tok: &str,
    header_name: Option<&str>,
    content_tok: &str,
) {
    push_part(parts, PromptPartKind::Template, role_tok);
    if let Some(name) = header_name {
        push_part(parts, PromptPartKind::Content, name);
    }
    push_part(parts, PromptPartKind::Template, content_tok);
}

fn chat_prompt_parts(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: f32,
) -> Result<Vec<PromptPart>, String> {
    let mut parts = Vec::new();
    let mut effort_emitted = false;
    let effort_block = format!(
        "<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>",
        format_effort(effort)
    );

    if !tools.is_empty() {
        let decl_json = serialize_tool_declarations(tools)?;
        push_part(&mut parts, PromptPartKind::Template, "<|message_system|>");
        push_part(&mut parts, PromptPartKind::Content, "tool_declare");
        push_part(&mut parts, PromptPartKind::Template, "<|content_xml|>");
        push_part(&mut parts, PromptPartKind::Content, &decl_json);
        push_part(&mut parts, PromptPartKind::Template, "<|end_message|>");
    }

    let mut names = ToolCallNames::default();
    for (index, msg) in messages.iter().enumerate() {
        let role_tok = message_role_token(index, msg)?;
        if !effort_emitted && msg.role != "system" && msg.role != "developer" {
            push_part(&mut parts, PromptPartKind::Template, &effort_block);
            effort_emitted = true;
        }
        let header_name = names.header_name(msg);
        if msg.role == "assistant" {
            if let Some(rc) = &msg.reasoning_content {
                if !rc.is_empty() {
                    push_message_header(
                        &mut parts,
                        role_tok,
                        header_name,
                        "<|content_thinking|>",
                    );
                    push_part(&mut parts, PromptPartKind::Content, rc);
                    push_part(&mut parts, PromptPartKind::Template, "<|end_message|>");
                }
            }
        }
        if !msg.content.is_empty() || msg.role != "assistant" {
            push_message_header(&mut parts, role_tok, header_name, "<|content_text|>");
            push_part(&mut parts, PromptPartKind::Content, &msg.content);
            push_part(&mut parts, PromptPartKind::Template, "<|end_message|>");
        }
        if msg.role == "assistant" && !msg.tool_calls.is_empty() {
            for tc in &msg.tool_calls {
                let payload = tool_call_payload(tc, header_name)?;
                push_part(&mut parts, PromptPartKind::Template, "<|message_model|>");
                push_part(&mut parts, PromptPartKind::Content, &tc.name);
                push_part(
                    &mut parts,
                    PromptPartKind::Template,
                    "<|content_invoke_tool_json|>",
                );
                push_part(&mut parts, PromptPartKind::Content, &payload);
                push_part(&mut parts, PromptPartKind::Template, "<|end_message|>");
            }
        }
        // Only close the assistant turn when something was actually emitted for
        // it; an empty assistant message must not leave a stray end-sampling token.
        let assistant_emitted = !msg.content.is_empty()
            || msg
                .reasoning_content
                .as_deref()
                .is_some_and(|rc| !rc.is_empty())
            || !msg.tool_calls.is_empty();
        if msg.role == "assistant" && assistant_emitted {
            push_part(
                &mut parts,
                PromptPartKind::Template,
                "<|content_model_end_sampling|>",
            );
        }
        names.record(msg);
    }

    if !effort_emitted {
        push_part(&mut parts, PromptPartKind::Template, &effort_block);
    }

    if effort == 0.0 && tools.is_empty() {
        push_part(&mut parts, PromptPartKind::Template, ASSISTANT_SEED);
    }

    Ok(parts)
}

/// Encode chat messages as an Inkling-2 prompt. Template structure can use
/// special tokens, but user-supplied message content is always encoded as text.
pub fn encode_chat_prompt(
    tokenizer: &Tokenizer,
    messages: &[ChatMessage],
    effort: f32,
) -> Result<Vec<u32>, String> {
    encode_chat_prompt_with_tools(tokenizer, messages, &[], effort)
}

/// Encode chat messages and optional tool declarations as an Inkling-2 prompt.
pub fn encode_chat_prompt_with_tools(
    tokenizer: &Tokenizer,
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: f32,
) -> Result<Vec<u32>, String> {
    Ok(encode_prompt_parts(
        tokenizer,
        &render_chat_parts(messages, tools, effort)?,
    ))
}

/// Encode already rendered prompt parts into token ids.
///
/// Template runs are encoded with special tokens enabled, content runs as plain
/// text, so user text can never inject a special token.
pub(crate) fn encode_prompt_parts(tokenizer: &Tokenizer, parts: &[PromptPart]) -> Vec<u32> {
    let mut out = Vec::new();
    encode_parts_range(tokenizer, parts, 0, usize::MAX, &mut out);
    out
}

/// Append the token ids of the rendered text in `[skip, end)` to `out`.
///
/// Both offsets are byte offsets into the concatenation of the parts' text, so a
/// caller that already holds the ids for a prefix of the prompt only pays for
/// the tail. Slices are taken per part, which keeps the template/content
/// encoding modes intact.
fn encode_parts_range(
    tokenizer: &Tokenizer,
    parts: &[PromptPart],
    skip: usize,
    end: usize,
    out: &mut Vec<u32>,
) {
    let mut pos = 0usize;
    for part in parts {
        let part_start = pos;
        pos += part.text.len();
        if pos <= skip {
            continue;
        }
        if part_start >= end {
            break;
        }
        let from = skip.saturating_sub(part_start);
        let to = (end - part_start).min(part.text.len());
        let Some(text) = part.text.get(from..to) else {
            debug_assert!(false, "prompt cache offset split a UTF-8 character");
            continue;
        };
        match part.kind {
            PromptPartKind::Template => out.extend(tokenizer.encode_with_special(text)),
            PromptPartKind::Content => out.extend(tokenizer.encode(text)),
        }
    }
}

/// Incrementally tokenized chat prompt for the multi-turn repl.
///
/// A conversation only ever grows, and the template renders it front to back, so
/// the ids of the turns already sent stay valid: each turn tokenizes just the
/// new tail instead of the whole history. Without this the repl was O(turns²) in
/// tokens for a long session, since every turn re-encoded every earlier turn.
///
/// The cached prefix is only reused while the render still starts with it:
/// [`Self::invalidate`] must be called when the history is rewritten rather than
/// appended to (`/clear`, `/system`, a dropped failed turn), and the effort is
/// part of the cache identity because it moves text into the prompt.
#[derive(Debug, Default)]
pub(crate) struct ChatPromptCache {
    /// Ids of the rendered conversation body (everything but the final seed).
    ids: Vec<u32>,
    /// Bytes of rendered prompt text those ids cover.
    text_len: usize,
    /// Messages the cached render was built from.
    turns: usize,
    /// Reasoning effort the cached render was built with.
    effort: f32,
}

impl ChatPromptCache {
    /// Forget the cached prefix: the next call re-encodes the whole history.
    pub(crate) fn invalidate(&mut self) {
        self.ids.clear();
        self.text_len = 0;
        self.turns = 0;
        self.effort = 0.0;
    }

    /// Token ids for `messages`, tokenizing only the turns added since the last
    /// call.
    ///
    /// # Errors
    ///
    /// Returns the same validation error [`render_chat_parts`] would.
    pub(crate) fn encode(
        &mut self,
        tokenizer: &Tokenizer,
        messages: &[ChatMessage],
        effort: f32,
    ) -> Result<Vec<u32>, String> {
        let parts = render_chat_parts(messages, &[], effort)?;
        let full_len: usize = parts.iter().map(|p| p.text.len()).sum();
        // The seed is the last text the template emits, so the body ends exactly
        // `ASSISTANT_SEED.len()` bytes before it. Caching the body (not the seed)
        // keeps the cached prefix a prefix of every later turn's render.
        let body_len = full_len - seed_len(effort);
        // Exact bit comparison on purpose: the effort is a value that came from
        // `parse_effort`, and any change to it changes the rendered text.
        if self.effort.to_bits() != effort.to_bits()
            || self.text_len > body_len
            || self.turns >= messages.len()
        {
            self.invalidate();
            self.effort = effort;
        }

        let mut ids = std::mem::take(&mut self.ids);
        encode_parts_range(tokenizer, &parts, self.text_len, body_len, &mut ids);
        let mut request = ids.clone();
        encode_parts_range(tokenizer, &parts, body_len, full_len, &mut request);

        self.ids = ids;
        self.text_len = body_len;
        self.turns = messages.len();
        self.effort = effort;
        Ok(request)
    }
}

/// Bytes the trailing assistant seed occupies for `effort` (zero when the
/// template does not append one).
fn seed_len(effort: f32) -> usize {
    if effort == 0.0 {
        ASSISTANT_SEED.len()
    } else {
        0
    }
}

/// Output channel for structured Inkling-2 generation tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamChannel {
    /// Header text between `<|message_model|>` and `<|content_*|>` (e.g. tool name).
    Header,
    /// Assistant reasoning trace (`<|content_thinking|>`).
    Reasoning,
    /// Assistant visible text (`<|content_text|>`).
    Content,
    /// Assistant JSON tool invocation payload (`<|content_invoke_tool_json|>`).
    ToolJson,
    /// Assistant text tool invocation payload (`<|content_invoke_tool_text|>`).
    ToolText,
}

/// Action produced when feeding one generated token id to [`InklingStreamParser`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenAction {
    /// Emit this token's decoded bytes on the given channel.
    Emit(StreamChannel),
    /// `<|end_message|>` closed the active channel block.
    EndMessage(StreamChannel),
    /// Control token consumed internally (do not display).
    Skip,
    /// End of assistant turn (`<|content_model_end_sampling|>` or `<|endoftext|>`).
    Stop,
}

/// Special token ids the stream parser needs. Resolved once when the engine is
/// loaded so a generation request never pays repeated `token_id()` lookups.
#[expect(
    clippy::struct_field_names,
    reason = "every field is a special token id"
)]
#[derive(Debug, Clone, Copy)]
pub struct InklingSpecialIds {
    /// End-of-sequence token id.
    pub eos_id: u32,
    /// `<|endoftext|>` id (when the vocabulary defines it).
    pub eot_id: Option<u32>,
    /// `<|message_model|>` id (when the vocabulary defines it).
    pub msg_model_id: Option<u32>,
    /// `<|content_text|>` id (when the vocabulary defines it).
    pub content_text_id: Option<u32>,
    /// `<|content_thinking|>` id (when the vocabulary defines it).
    pub content_thinking_id: Option<u32>,
    /// `<|content_invoke_tool_json|>` id (when the vocabulary defines it).
    pub content_invoke_tool_json_id: Option<u32>,
    /// `<|content_invoke_tool_text|>` id (when the vocabulary defines it).
    pub content_invoke_tool_text_id: Option<u32>,
    /// `<|end_message|>` id (when the vocabulary defines it).
    pub end_message_id: Option<u32>,
}

impl InklingSpecialIds {
    /// Resolve every parser special id from `tok`.
    #[must_use]
    pub fn new(tok: &Tokenizer) -> Self {
        Self {
            eos_id: tok.eos_id(),
            eot_id: tok.token_id("<|endoftext|>"),
            msg_model_id: tok.token_id("<|message_model|>"),
            content_text_id: tok.token_id("<|content_text|>"),
            content_thinking_id: tok.token_id("<|content_thinking|>"),
            content_invoke_tool_json_id: tok.token_id("<|content_invoke_tool_json|>"),
            content_invoke_tool_text_id: tok.token_id("<|content_invoke_tool_text|>"),
            end_message_id: tok.token_id("<|end_message|>"),
        }
    }
}

/// Stateful token-level parser for Inkling-2's `<|message_model|>` / `<|content_*|>` framing.
#[derive(Debug)]
pub struct InklingStreamParser {
    /// Special token ids, copied in once so `feed` never does a lookup.
    ids: InklingSpecialIds,
    channel: StreamChannel,
}

impl InklingStreamParser {
    /// Construct a parser from already-resolved special token ids (no tokenizer
    /// lookups on the request path).
    #[must_use]
    pub fn from_ids(ids: InklingSpecialIds) -> Self {
        Self {
            ids,
            channel: StreamChannel::Content,
        }
    }

    /// Classify one generated token id.
    pub fn feed(&mut self, id: u32) -> TokenAction {
        let ids = self.ids;
        if id == ids.eos_id || ids.eot_id == Some(id) {
            return TokenAction::Stop;
        }
        if ids.msg_model_id == Some(id) {
            self.channel = StreamChannel::Header;
            return TokenAction::Skip;
        }
        if ids.end_message_id == Some(id) {
            return TokenAction::EndMessage(self.channel);
        }
        if ids.content_thinking_id == Some(id) {
            self.channel = StreamChannel::Reasoning;
            return TokenAction::Skip;
        }
        if ids.content_text_id == Some(id) {
            self.channel = StreamChannel::Content;
            return TokenAction::Skip;
        }
        if ids.content_invoke_tool_json_id == Some(id) {
            self.channel = StreamChannel::ToolJson;
            return TokenAction::Skip;
        }
        if ids.content_invoke_tool_text_id == Some(id) {
            self.channel = StreamChannel::ToolText;
            return TokenAction::Skip;
        }
        TokenAction::Emit(self.channel)
    }
}

/// Parse one completed `<|content_invoke_tool_json|>` or `<|content_invoke_tool_text|>` block
/// into a [`ToolCall`]. Returns `None` when the payload cannot be parsed as a valid tool call.
#[must_use]
pub fn parse_tool_invocation(
    channel: StreamChannel,
    header_name: &str,
    raw_payload: &str,
) -> Option<ToolCall> {
    let header_name = header_name.trim();
    let trimmed = raw_payload.trim();
    if channel == StreamChannel::ToolJson {
        let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(trimmed) else {
            return None;
        };
        let has_wrapper_name = obj
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(header_name);
        if name.is_empty() {
            return None;
        }
        let arguments = match obj.get("args").or_else(|| obj.get("arguments")) {
            Some(Value::String(s)) => s.clone(),
            Some(v) => serde_json::to_string(v).unwrap_or_else(|_| "{}".to_owned()),
            None if !has_wrapper_name && !header_name.is_empty() => trimmed.to_owned(),
            None => "{}".to_owned(),
        };
        return Some(ToolCall {
            id: String::new(),
            name: name.to_owned(),
            arguments,
        });
    }
    if header_name.is_empty() {
        return None;
    }
    let arguments = if let Ok(Value::Object(_)) = serde_json::from_str::<Value>(trimmed) {
        trimmed.to_owned()
    } else {
        serde_json::json!({ "input": raw_payload }).to_string()
    };
    Some(ToolCall {
        id: String::new(),
        name: header_name.to_owned(),
        arguments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use inkwell_gguf::GgufFile;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static FIXTURE_SEQ: AtomicUsize = AtomicUsize::new(0);

    /// Reference string renderer: the legacy render-then-`encode_with_special`
    /// path the structured encoder must keep matching token for token. Only the
    /// equivalence tests use it, so it lives with them.
    fn render_chat_prompt_with_tools(
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        effort: f32,
    ) -> Result<String, String> {
        Ok(chat_prompt_parts(messages, tools, effort)?
            .iter()
            .map(|p| p.text.as_str())
            .collect())
    }

    /// [`render_chat_prompt_with_tools`] without tool declarations.
    fn render_chat_prompt(messages: &[ChatMessage], effort: f32) -> Result<String, String> {
        render_chat_prompt_with_tools(messages, &[], effort)
    }

    fn byte_token_texts() -> Vec<String> {
        let mut out = Vec::new();
        let mut n = 0u32;
        for b in 0u32..256 {
            let printable = matches!(b, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff);
            let c = if printable {
                char::from_u32(b).expect("bmp char")
            } else {
                let c = char::from_u32(0x100 + n).expect("bmp char");
                n += 1;
                c
            };
            out.push(c.to_string());
        }
        out
    }

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn push_str_arr(out: &mut Vec<u8>, key: &str, values: &[String]) {
        push_str(out, key);
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for v in values {
            push_str(out, v);
        }
    }

    fn push_u32_meta(out: &mut Vec<u8>, key: &str, value: u32) {
        push_str(out, key);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn test_tokenizer() -> Tokenizer {
        let mut tokens = byte_token_texts();
        tokens.extend(
            [
                "<|message_system|>",
                "<|message_user|>",
                "<|message_model|>",
                "<|message_tool|>",
                "<|content_text|>",
                "<|content_thinking|>",
                "<|end_message|>",
                "<|content_model_end_sampling|>",
                "<|endoftext|>",
                "<|im_end|>",
            ]
            .map(str::to_owned),
        );
        tokens.extend(
            ["he", "hel", "hell", "hello", "Ġw", "Ġwo", "Ġwor", "Ġworl", "Ġworld"]
                .map(str::to_owned),
        );
        let merges = [
            "h e", "he l", "hel l", "hell o", "Ġ w", "Ġw o", "Ġwo r", "Ġwor l",
            "Ġworl d",
        ]
        .map(str::to_owned);
        let eos = u32::try_from(
            tokens
                .iter()
                .position(|s| s == "<|content_model_end_sampling|>")
                .expect("special token"),
        )
        .expect("vocab < 4G");

        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&3u64.to_le_bytes());
        push_str_arr(&mut bytes, "tokenizer.ggml.tokens", &tokens);
        push_str_arr(&mut bytes, "tokenizer.ggml.merges", &merges);
        push_u32_meta(&mut bytes, "tokenizer.ggml.eos_token_id", eos);
        while !bytes.len().is_multiple_of(32) {
            bytes.push(0);
        }

        let seq = FIXTURE_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "inkwell-chat-template-test-{}-{seq}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, bytes).expect("write tokenizer fixture");
        let tokenizer = {
            let gguf = GgufFile::open(&path).expect("open tokenizer fixture");
            Tokenizer::from_gguf(&gguf).expect("fixture tokenizer")
        };
        let _ = std::fs::remove_file(path);
        tokenizer
    }

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_owned(),
            content: content.to_owned(),
            ..ChatMessage::default()
        }
    }

    fn assistant_with_calls(name: Option<&str>, tool_calls: Vec<ToolCall>) -> ChatMessage {
        ChatMessage {
            role: "assistant".to_owned(),
            name: name.map(str::to_owned),
            tool_calls,
            ..ChatMessage::default()
        }
    }

    fn call(id: &str, name: &str, arguments: &str) -> ToolCall {
        ToolCall {
            id: id.to_owned(),
            name: name.to_owned(),
            arguments: arguments.to_owned(),
        }
    }

    fn tool_result(call_id: &str) -> ChatMessage {
        ChatMessage {
            role: "tool".to_owned(),
            content: "{}".to_owned(),
            tool_call_id: Some(call_id.to_owned()),
            ..ChatMessage::default()
        }
    }

    #[test]
    fn structured_encoding_matches_legacy_ids_for_ordinary_conversations() {
        let tok = test_tokenizer();
        let mut multi_turn = vec![
            msg("system", "You are a concise Rust tutor."),
            msg("user", "Hello! Can you explain ownership in two sentences?"),
            ChatMessage {
                role: "assistant".to_owned(),
                content: "Ownership gives every value one owner and frees it when that owner leaves scope. Borrowing lets code use values without taking ownership.".to_owned(),
                reasoning_content: Some("Keep the answer short, accurate, and focused on ownership plus borrowing.".to_owned()),
                ..ChatMessage::default()
            },
            msg("user", "Thanks. Does hello world work there?"),
        ];
        multi_turn[3].content.push_str("  café");

        let cases = vec![
            (
                0.0,
                vec![
                    msg("system", "Answer factually and briefly."),
                    msg("user", "Why is the sky blue? Use one sentence."),
                ],
            ),
            (0.2, multi_turn),
            (
                0.99,
                vec![
                    msg("user", "Compare `String` and `&str` in Rust, please."),
                    msg("assistant", "`String` owns heap text; `&str` borrows text."),
                ],
            ),
        ];

        for (effort, messages) in cases {
            let rendered = render_chat_prompt(&messages, effort).expect("render prompt");
            let legacy = tok.encode_with_special(&rendered);
            let structured = encode_chat_prompt(&tok, &messages, effort).expect("encode prompt");
            assert_eq!(legacy, structured, "token ids differ at effort {effort}");
        }
    }

    #[test]
    fn special_token_text_in_message_content_is_encoded_as_plain_text() {
        let tok = test_tokenizer();
        let messages = vec![
            msg("system", "Treat <|im_end|> as text, never markup."),
            msg("user", "Please print <|im_end|> exactly."),
            ChatMessage {
                role: "assistant".to_owned(),
                content: "Here is <|im_end|> as plain text.".to_owned(),
                reasoning_content: Some("The literal <|im_end|> must not control framing.".to_owned()),
                ..ChatMessage::default()
            },
            msg("user", "Continue normally."),
        ];
        let special = tok.token_id("<|im_end|>").expect("injected token in vocab");
        let plain = tok.encode("<|im_end|>");
        assert!(plain.len() > 1);

        let rendered = render_chat_prompt(&messages, 0.2).expect("render prompt");
        let legacy = tok.encode_with_special(&rendered);
        assert_eq!(
            legacy.iter().filter(|&&id| id == special).count(),
            4,
            "test fixture should expose the old injection behavior"
        );

        let ids = encode_chat_prompt(&tok, &messages, 0.2).expect("encode prompt");
        assert!(!ids.contains(&special));
        let plain_occurrences = ids
            .windows(plain.len())
            .filter(|w| *w == plain.as_slice())
            .count();
        assert_eq!(plain_occurrences, 4);
    }

    #[test]
    fn assistant_message_without_content_emits_no_end_sampling_marker() {
        // Tool-calls-only assistant turns arrive with empty content and no
        // reasoning; they must not leave a stray end-of-sampling token behind.
        let messages = vec![
            msg("user", "What is 2 + 2?"),
            msg("assistant", ""),
            msg("user", "Answer with the digit only."),
        ];
        let rendered = render_chat_prompt(&messages, 0.2).expect("render prompt");
        assert!(
            !rendered.contains("<|content_model_end_sampling|>"),
            "empty assistant message must not emit an end-sampling marker: {rendered:?}"
        );
        // The empty turn contributes nothing at all.
        let without = vec![
            msg("user", "What is 2 + 2?"),
            msg("user", "Answer with the digit only."),
        ];
        assert_eq!(
            rendered,
            render_chat_prompt(&without, 0.2).expect("render prompt")
        );
        assert!(!rendered.contains("<|message_model|>"));

        // A normal assistant turn still closes with the marker.
        let with_content = vec![
            msg("user", "What is 2 + 2?"),
            msg("assistant", "4"),
            msg("user", "And 3 + 3?"),
        ];
        let rendered = render_chat_prompt(&with_content, 0.2).expect("render prompt");
        assert_eq!(rendered.matches("<|content_model_end_sampling|>").count(), 1);
    }

    /// Real-tokenizer equivalence: set `INKWELL_TOK_GGUF` to an Inkling GGUF.
    /// Ordinary prompts must encode to the same ids as the legacy
    /// render-then-`encode_with_special` path.
    #[test]
    fn tool_declarations_and_multiturn_tool_calls_match_official_template() {
        let tools = vec![ToolSpec {
            tool_type: "function".to_owned(),
            name: "get_weather".to_owned(),
            description: "Current weather for a city".to_owned(),
            parameters: serde_json::json!({
                "type": "object",
                "required": ["city"],
                "properties": {
                    "city": {"type": "string"}
                }
            }),
        }];
        let messages = vec![
            msg("user", "What's the weather in Paris?"),
            ChatMessage {
                role: "assistant".to_owned(),
                content: String::new(),
                reasoning_content: Some("Need weather tool.".to_owned()),
                tool_calls: vec![ToolCall {
                    id: "call_1".to_owned(),
                    name: "get_weather".to_owned(),
                    arguments: r#"{"z":2,"city":"Paris"}"#.to_owned(),
                }],
                ..ChatMessage::default()
            },
            ChatMessage {
                role: "tool".to_owned(),
                content: r#"{"temp_c":17,"code":"abcd1234"}"#.to_owned(),
                tool_call_id: Some("call_1".to_owned()),
                ..ChatMessage::default()
            },
        ];

        let rendered =
            render_chat_prompt_with_tools(&messages, &tools, 0.7).expect("render with tools");
        assert!(
            rendered.starts_with(
                r#"<|message_system|>tool_declare<|content_xml|>[{"description":"Current weather for a city","name":"get_weather","parameters":{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"},"type":"function"}]<|end_message|>"#
            ),
            "unexpected tool declaration prefix: {rendered}"
        );
        assert!(
            rendered.contains(
                r#"<|message_model|><|content_thinking|>Need weather tool.<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris","z":2}}<|end_message|><|content_model_end_sampling|>"#
            ),
            "unexpected assistant tool_call turn: {rendered}"
        );
        assert!(
            rendered.contains(
                r#"<|message_tool|>get_weather<|content_text|>{"temp_c":17,"code":"abcd1234"}<|end_message|>"#
            ),
            "unexpected tool result turn: {rendered}"
        );
        // When tools are present, even effort=0.0 must not force <|content_text|>.
        let rendered_zero =
            render_chat_prompt_with_tools(&messages[..1], &tools, 0.0).expect("render effort 0");
        assert!(
            !rendered_zero.ends_with("<|message_model|><|content_text|>"),
            "tools prompt must not force content_text at effort 0: {rendered_zero}"
        );
    }

    #[test]
    fn stream_parser_separates_header_reasoning_and_tool_json() {
        let mut tokens = byte_token_texts();
        tokens.extend(
            [
                "<|message_system|>",
                "<|message_user|>",
                "<|message_model|>",
                "<|message_tool|>",
                "<|content_text|>",
                "<|content_thinking|>",
                "<|content_invoke_tool_json|>",
                "<|end_message|>",
                "<|content_model_end_sampling|>",
                "<|endoftext|>",
            ]
            .map(str::to_owned),
        );
        let eos = u32::try_from(
            tokens
                .iter()
                .position(|s| s == "<|content_model_end_sampling|>")
                .expect("eos"),
        )
        .expect("u32");
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&3u64.to_le_bytes());
        push_str_arr(&mut bytes, "tokenizer.ggml.tokens", &tokens);
        push_str_arr(&mut bytes, "tokenizer.ggml.merges", &[]);
        push_u32_meta(&mut bytes, "tokenizer.ggml.eos_token_id", eos);
        while !bytes.len().is_multiple_of(32) {
            bytes.push(0);
        }
        let seq = FIXTURE_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "inkwell-tool-parser-test-{}-{seq}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, bytes).expect("write fixture");
        let tok = {
            let gguf = GgufFile::open(&path).expect("open");
            Tokenizer::from_gguf(&gguf).expect("tok")
        };
        let _ = std::fs::remove_file(path);

        let stream_text = concat!(
            "<|message_model|><|content_thinking|>check weather<|end_message|>",
            "<|message_model|>get_weather<|content_invoke_tool_json|>",
            r#"{"name":"get_weather","args":{"city":"Paris"}}"#,
            "<|end_message|><|content_model_end_sampling|>"
        );
        let ids = tok.encode_with_special(stream_text);
        let mut parser = InklingStreamParser::from_ids(InklingSpecialIds::new(&tok));
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut header = String::new();
        let mut tool_buf = String::new();
        let mut calls = Vec::new();
        let mut stopped = false;

        for id in ids {
            match parser.feed(id) {
                TokenAction::Stop => {
                    stopped = true;
                    break;
                }
                TokenAction::Skip => {}
                TokenAction::EndMessage(ch) => {
                    if matches!(ch, StreamChannel::ToolJson | StreamChannel::ToolText) {
                        if let Some(tc) = parse_tool_invocation(ch, &header, &tool_buf) {
                            calls.push(tc);
                        }
                        tool_buf.clear();
                    }
                    header.clear();
                }
                TokenAction::Emit(ch) => {
                    let s = String::from_utf8(tok.decode_bytes(id).expect("bytes")).expect("utf8");
                    match ch {
                        StreamChannel::Header => header.push_str(&s),
                        StreamChannel::Reasoning => reasoning.push_str(&s),
                        StreamChannel::Content => content.push_str(&s),
                        StreamChannel::ToolJson | StreamChannel::ToolText => tool_buf.push_str(&s),
                    }
                }
            }
        }
        assert!(stopped);
        assert_eq!(reasoning, "check weather");
        assert!(content.is_empty(), "tool header leaked into content: {content:?}");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, r#"{"city":"Paris"}"#);
    }

    #[test]
    fn parse_tool_invocation_preserves_unwrapped_args_and_rejects_truncated_json() {
        // Unwrapped args object when header names the tool must not be dropped to "{}".
        let tc = parse_tool_invocation(
            StreamChannel::ToolJson,
            "get_weather",
            r#"{"city":"Paris","units":"metric"}"#,
        )
        .expect("valid unwrapped tool call");
        assert_eq!(tc.name, "get_weather");
        assert_eq!(tc.arguments, r#"{"city":"Paris","units":"metric"}"#);

        // Truncated/botched JSON in ToolJson must return None instead of inventing {"input":...}.
        assert!(parse_tool_invocation(
            StreamChannel::ToolJson,
            "get_weather",
            r#"{"name":"get_weather","args":{"city":"Par"#,
        )
        .is_none());
    }

    #[test]
    fn real_tokenizer_structured_matches_legacy() {
        let Some(path) = std::env::var_os("INKWELL_TOK_GGUF") else {
            return;
        };
        let gguf = GgufFile::open(&path).expect("open INKWELL_TOK_GGUF");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer");
        let m = |role: &str, content: &str, rc: Option<&str>| ChatMessage {
            role: role.to_owned(),
            content: content.to_owned(),
            reasoning_content: rc.map(str::to_owned),
            ..ChatMessage::default()
        };
        let convs: Vec<Vec<ChatMessage>> = vec![
            vec![m("user", "Hello!", None)],
            vec![
                m("system", "You are a helpful assistant. Answer in Portuguese.", None),
                m("user", "Explique trellis quantization em 3 tópicos.", None),
            ],
            vec![
                m("user", "def f(x):\n    return x**2  # ok?\n\n```rust\nfn main() {}\n```", None),
                m("assistant", "Sure — here is the fix:\n\tindent\n", Some("The user wants code. Let me think…")),
                m("user", "  leading spaces, trailing  ", None),
                m("tool", "{\"result\": [1, 2, 3], \"emoji\": \"🚀\"}", None),
                m("user", "日本語のテキストと数字 12345 678", None),
            ],
            vec![m("developer", "Be terse.", None), m("user", "?!...\r\n", None)],
        ];
        for conv in &convs {
            for effort in [0.0f32, 0.2, 0.5, 0.99] {
                let legacy = tok.encode_with_special(&render_chat_prompt(conv, effort).expect("render"));
                let structured = encode_chat_prompt(&tok, conv, effort).expect("encode");
                assert_eq!(legacy, structured, "effort {effort} conv {conv:?}");
            }
        }
    }

    #[test]
    fn reused_tool_call_id_resolves_to_the_latest_preceding_assistant_turn() {
        // The second assistant turn reuses `call_1`; its tool result must name
        // `get_time`, not the `get_weather` call from the earlier turn.
        let messages = vec![
            msg("user", "Weather in Paris?"),
            assistant_with_calls(
                Some("get_weather"),
                vec![call("call_1", "get_weather", r#"{"city":"Paris"}"#)],
            ),
            tool_result("call_1"),
            msg("user", "And the time?"),
            assistant_with_calls(
                Some("get_time"),
                vec![call("call_1", "get_time", r#"{"zone":"UTC"}"#)],
            ),
            tool_result("call_1"),
        ];
        let rendered = render_chat_prompt(&messages, 0.0).expect("render prompt");
        let headers: Vec<&str> = rendered
            .split("<|message_tool|>")
            .skip(1)
            .filter_map(|rest| rest.split("<|content_text|>").next())
            .collect();
        assert_eq!(
            headers,
            vec!["get_weather", "get_time"],
            "each tool result must name the closest preceding assistant call: {rendered}"
        );
    }

    #[test]
    fn render_chat_parts_catches_bad_turns_before_encoding() {
        let tools = vec![ToolSpec {
            tool_type: "function".to_owned(),
            name: "get_weather".to_owned(),
            description: String::new(),
            parameters: Value::Object(Map::new()),
        }];
        let ok = vec![
            msg("user", "Weather?"),
            assistant_with_calls(
                Some("get_weather"),
                vec![call("call_1", "get_weather", r#"{"city":"Paris"}"#)],
            ),
            tool_result("call_1"),
        ];
        assert!(
            render_chat_parts(&ok, &tools, 0.7).is_ok(),
            "a well-formed tool conversation must render"
        );

        let mismatched = vec![assistant_with_calls(
            Some("other"),
            vec![call("call_1", "get_weather", "{}")],
        )];
        let expected = "assistant name other does not match its tool call get_weather";
        assert_eq!(
            render_chat_parts(&mismatched, &[], 0.0).expect_err("name mismatch"),
            expected
        );
        assert_eq!(
            render_chat_prompt(&mismatched, 0.0).expect_err("renderer agrees"),
            expected
        );

        let bad_json = vec![assistant_with_calls(
            None,
            vec![call("call_1", "get_weather", "not json")],
        )];
        let err = render_chat_parts(&bad_json, &[], 0.0).expect_err("invalid JSON payload");
        assert!(
            err.contains("must be valid JSON"),
            "unexpected error: {err}"
        );

        let non_object = vec![assistant_with_calls(
            None,
            vec![call("call_1", "get_weather", "[1,2]")],
        )];
        assert_eq!(
            render_chat_parts(&non_object, &[], 0.0).expect_err("array payload"),
            "tool call 'get_weather' arguments must be a JSON object"
        );

        let empty_name = vec![assistant_with_calls(None, vec![call("call_1", "", "{}")])];
        assert_eq!(
            render_chat_parts(&empty_name, &[], 0.0).expect_err("empty tool name"),
            "tool call function name must not be empty"
        );

        let bad_role = vec![msg("user", "hi"), msg("robot", "hi")];
        assert_eq!(
            render_chat_parts(&bad_role, &[], 0.0).expect_err("unknown role"),
            "messages[1]: unsupported message role: robot"
        );

        assert!(
            render_chat_parts(&ok, &tools, 1.5).is_err(),
            "reasoning_effort outside [0.0, 0.99] must be rejected"
        );
    }

    /// Release microbenchmark for the prompt-encoding hot path.
    ///
    /// Run with `cargo test --release -p inkwell-cli bench_chat_template -- --ignored --nocapture`.
    #[test]
    #[ignore = "release microbenchmark; run with --release --ignored --nocapture"]
    fn bench_chat_template_encode_tools() {
        let tok = test_tokenizer();
        let tools = vec![ToolSpec {
            tool_type: "function".to_owned(),
            name: "get_weather".to_owned(),
            description: "Current weather for a city".to_owned(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
            }),
        }];
        let messages = vec![
            msg("system", "You are a terse weather assistant."),
            msg("user", "What's the weather in Paris?"),
            assistant_with_calls(
                Some("get_weather"),
                vec![call("call_1", "get_weather", r#"{"city":"Paris"}"#)],
            ),
            tool_result("call_1"),
            msg("user", "And in Lyon?"),
            assistant_with_calls(
                Some("get_weather"),
                vec![call("call_2", "get_weather", r#"{"city":"Lyon"}"#)],
            ),
            tool_result("call_2"),
            msg("user", "Summarize both in one sentence."),
        ];
        let rounds = 500u32;
        let start = std::time::Instant::now();
        let mut tokens = 0u32;
        for _ in 0..rounds {
            let ids = encode_chat_prompt_with_tools(&tok, &messages, &tools, 0.7).expect("encode");
            tokens += u32::try_from(ids.len()).expect("prompt fits in u32");
        }
        let elapsed = start.elapsed().as_secs_f64();
        eprintln!(
            "chat template encode: {:.0} conversations/s, {:.0} tokens/s",
            f64::from(rounds) / elapsed,
            f64::from(tokens) / elapsed
        );
        assert!(tokens > 0, "benchmark must encode at least one token");
    }

    /// The repl encodes the growing conversation through [`ChatPromptCache`];
    /// its ids must stay identical to a from-scratch encode of the whole history,
    /// or a long session would quietly drift away from the template.
    #[test]
    fn incremental_prompt_cache_matches_a_full_encode_turn_for_turn() {
        for effort in [0.0f32, 0.7] {
            let tok = test_tokenizer();
            let mut cache = ChatPromptCache::default();
            let mut messages = vec![msg("system", "be terse")];
            let mut previous = Vec::new();
            for turn in 0..6 {
                messages.push(msg("user", &format!("question {turn} about the world")));
                let incremental = cache
                    .encode(&tok, &messages, effort)
                    .expect("incremental encode");
                let full =
                    encode_chat_prompt(&tok, &messages, effort).expect("full encode");
                assert_eq!(
                    incremental, full,
                    "effort={effort} turn={turn}: incremental ids must equal a full encode"
                );
                assert!(
                    incremental.starts_with(&previous),
                    "effort={effort} turn={turn}: the previous prompt must be a token prefix"
                );
                previous = incremental;
                // The model's answer becomes the next assistant turn.
                messages.push(msg("assistant", &format!("answer {turn}: hello world")));
            }
        }
    }

    /// A rewritten history, a changed effort, or a repeated call must invalidate
    /// the cached prefix instead of reusing ids that no longer match the prompt.
    #[test]
    fn incremental_prompt_cache_invalidates_on_rewrite_and_effort_change() {
        let tok = test_tokenizer();
        let mut cache = ChatPromptCache::default();

        let first = vec![msg("user", "hello world")];
        let ids = cache.encode(&tok, &first, 0.0).expect("first turn");
        assert_eq!(ids, encode_chat_prompt(&tok, &first, 0.0).expect("full"));

        // Same history again: the cached prefix covers it, so start over.
        assert_eq!(
            cache.encode(&tok, &first, 0.0).expect("repeated turn"),
            ids
        );

        // A changed effort moves the effort block, so ids cannot be reused.
        let ids = cache.encode(&tok, &first, 0.7).expect("effort change");
        assert_eq!(ids, encode_chat_prompt(&tok, &first, 0.7).expect("full"));

        // A rewritten (shorter) history must not be served from the cache.
        let rewritten = vec![msg("user", "a much longer replacement message")];
        assert_eq!(
            cache.encode(&tok, &rewritten, 0.7).expect("rewritten"),
            encode_chat_prompt(&tok, &rewritten, 0.7).expect("full")
        );
        // `/clear` on the repl keeps only the system prompt.
        cache.invalidate();
        let cleared = vec![msg("system", "be terse")];
        assert_eq!(
            cache.encode(&tok, &cleared, 0.7).expect("cleared"),
            encode_chat_prompt(&tok, &cleared, 0.7).expect("full")
        );
    }

    /// Release microbenchmark for the repl path: a 40-turn conversation encoded
    /// incrementally versus re-encoding the whole history every turn.
    ///
    /// Run with `cargo test --release -p inkwell-cli bench_chat_cache -- --ignored --nocapture`.
    #[test]
    #[ignore = "release microbenchmark; run with --release --ignored --nocapture"]
    fn bench_chat_prompt_cache_vs_full() {
        let tok = test_tokenizer();
        let turns = 40u32;
        let mut messages = vec![msg("system", "You are a terse weather assistant.")];
        // One prefix per turn, so both paths encode exactly the same prompts.
        let mut prefixes: Vec<Vec<ChatMessage>> = Vec::new();
        for turn in 0..turns {
            messages.push(msg("user", &format!("question {turn} about the world")));
            prefixes.push(messages.clone());
            messages.push(msg("assistant", &format!("answer {turn}: hello world")));
        }

        let start = std::time::Instant::now();
        let mut incremental_ids = 0u32;
        let mut cache = ChatPromptCache::default();
        let mut last_incremental = Vec::new();
        for prefix in &prefixes {
            let ids = cache.encode(&tok, prefix, 0.7).expect("incremental");
            incremental_ids += u32::try_from(ids.len()).expect("prompt fits in u32");
            last_incremental = ids;
        }
        let incremental = start.elapsed();

        let start = std::time::Instant::now();
        let mut full_ids = 0u32;
        let mut last_full = Vec::new();
        for prefix in &prefixes {
            let ids = encode_chat_prompt(&tok, prefix, 0.7).expect("full");
            full_ids += u32::try_from(ids.len()).expect("prompt fits in u32");
            last_full = ids;
        }
        let full = start.elapsed();
        eprintln!(
            "chat repl prompt encode over {turns} turns: incremental ({incremental_ids} tokens) {incremental:?} vs full re-encode ({full_ids} tokens) {full:?}, {:.1}x faster",
            full.as_secs_f64() / incremental.as_secs_f64()
        );
        assert_eq!(incremental_ids, full_ids, "both paths encode the same prompts");
        assert_eq!(last_incremental, last_full);
    }
}
