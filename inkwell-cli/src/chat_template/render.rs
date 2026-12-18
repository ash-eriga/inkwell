use inkwell_core::ModelKind;
use crate::backend::EngineError;
use super::{ToolSpec, ChatMessage, PromptPartKind, PromptPart};
use super::tools::{validate_tools, inkling_tool_json, inkling_tool_payload, ToolCallNames};
use super::qwen_render::{qwen_parts, QWEN_SEED_OFF, QWEN_SEED_THINK};

/// Render `effort` the way the template spells it: `0`, `0.2`, `0.99`.
pub(super) fn format_effort(effort: f32) -> String {
    if effort == 0.0 {
        return "0".to_owned();
    }
    effort.to_string()
}

/// Append `text` to `parts`, merging into the previous run when the mode matches.
pub(super) fn push_part(parts: &mut Vec<PromptPart>, kind: PromptPartKind, text: &str) {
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

// Inkling-2-Mini framing. These strings are the checkpoint's own special
// tokens; they are copied verbatim, never invented.
pub(super) const MSG_SYSTEM: &str = "<|message_system|>";
pub(super) const MSG_USER: &str = "<|message_user|>";
pub(super) const MSG_MODEL: &str = "<|message_model|>";
pub(super) const MSG_TOOL: &str = "<|message_tool|>";
pub(super) const CONTENT_TEXT: &str = "<|content_text|>";
pub(super) const CONTENT_THINKING: &str = "<|content_thinking|>";
pub(super) const CONTENT_XML: &str = "<|content_xml|>";
pub(super) const CONTENT_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub(super) const END_MESSAGE: &str = "<|end_message|>";
pub(super) const MODEL_END_SAMPLING: &str = "<|content_model_end_sampling|>";
const INKLING_SEED_TEXT: &str = "<|message_model|><|content_text|>";

// Qwen4 ChatML framing shared with the stream parser.
pub(super) const THINK_OPEN: &str = "\u{3c}think\u{3e}";
pub(super) const THINK_CLOSE: &str = "\u{3c}/think\u{3e}";

/// Bytes the trailing assistant seed occupies in `parts`.
pub(super) fn seed_len(parts: &[PromptPart]) -> usize {
    if parts_end_with(parts, QWEN_SEED_OFF) {
        QWEN_SEED_OFF.len()
    } else if parts_end_with(parts, QWEN_SEED_THINK) {
        QWEN_SEED_THINK.len()
    } else if parts_end_with(parts, INKLING_SEED_TEXT) {
        INKLING_SEED_TEXT.len()
    } else {
        0
    }
}

fn parts_end_with(parts: &[PromptPart], suffix: &str) -> bool {
    let mut remaining = suffix.as_bytes();
    for part in parts.iter().rev() {
        let bytes = part.text.as_bytes();
        let take = remaining.len().min(bytes.len());
        let (suffix_head, suffix_tail) = remaining.split_at(remaining.len() - take);
        let (_, bytes_tail) = bytes.split_at(bytes.len() - take);
        if bytes_tail != suffix_tail {
            return false;
        }
        remaining = suffix_head;
        if remaining.is_empty() {
            return true;
        }
    }
    remaining.is_empty()
}

#[cfg(feature = "server")]
pub(crate) fn remove_assistant_seed(parts: &mut Vec<PromptPart>) {
    let mut remaining = seed_len(parts);
    while remaining > 0 {
        let part = parts.last_mut().expect("seed is in prompt parts");
        if remaining < part.text.len() {
            part.text.truncate(part.text.len() - remaining);
            break;
        }
        remaining -= part.text.len();
        parts.pop();
    }
}

/// Reject a tool declaration the template cannot name.
/// Render a conversation into prompt parts for `kind`, validating it on the way.
///
/// This is the single place a chat request is validated: an out-of-range
/// `effort`, a nameless tool declaration, an unsupported role (named by index),
/// an empty tool-call name, an assistant `name` that disagrees with its tool
/// call, or tool arguments that are not a JSON object. A caller that renders
/// before answering can therefore turn every such fault into a `400` instead of
/// a broken reply.
///
/// # Errors
///
/// [`EngineError::Unsupported`] carrying the first validation problem.
pub fn render_parts(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: f32,
    kind: ModelKind,
) -> Result<Vec<PromptPart>, EngineError> {
    if !(0.0..=0.99).contains(&effort) {
        return Err(EngineError::Unsupported(format!(
            "reasoning_effort must be in [0.0, 0.99], got {effort}"
        )));
    }
    validate_tools(tools)?;
    match kind {
        ModelKind::Inkling2Mini => inkling_parts(messages, tools, effort),
        ModelKind::Qwen4_35BA3B => qwen_parts(messages, tools, effort),
    }
}

/// Inkling-2-Mini role token, or `None` for a role the template has no token for.
///
/// Shared by the renderer and the server's up-front role validation.
#[must_use]
pub fn inkling_role_token(role: &str) -> Option<&'static str> {
    match role {
        "system" | "developer" => Some(MSG_SYSTEM),
        "user" => Some(MSG_USER),
        "assistant" => Some(MSG_MODEL),
        "tool" => Some(MSG_TOOL),
        _ => None,
    }
}

/// Push a `<|message_*|>[name]<|content_*|>` header.
pub(super) fn push_header(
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

/// Render the Inkling-2-Mini prompt.
/// Prompt cache declarations are rendered from this one function.
pub(super) fn inkling_parts(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: f32,
) -> Result<Vec<PromptPart>, EngineError> {
    let mut parts = Vec::new();
    let mut effort_emitted = false;
    let effort_block = format!(
        "{MSG_SYSTEM}{CONTENT_TEXT}Thinking effort level: {}{END_MESSAGE}",
        format_effort(effort)
    );

    if !tools.is_empty() {
        push_part(&mut parts, PromptPartKind::Template, MSG_SYSTEM);
        push_part(&mut parts, PromptPartKind::Content, "tool_declare");
        push_part(&mut parts, PromptPartKind::Template, CONTENT_XML);
        push_part(&mut parts, PromptPartKind::Content, &inkling_tool_json(tools));
        push_part(&mut parts, PromptPartKind::Template, END_MESSAGE);
    }

    let mut names = ToolCallNames::default();
    for (index, msg) in messages.iter().enumerate() {
        let role_tok = inkling_role_token(&msg.role).ok_or_else(|| {
            EngineError::Unsupported(format!(
                "messages[{index}]: unsupported message role: {}",
                msg.role
            ))
        })?;
        if !effort_emitted && msg.role != "system" && msg.role != "developer" {
            push_part(&mut parts, PromptPartKind::Template, &effort_block);
            effort_emitted = true;
        }
        let header_name = names.header_name(msg);
        let reasoning = msg
            .reasoning_content
            .as_deref()
            .filter(|rc| !rc.is_empty());
        if msg.role == "assistant" {
            if let Some(reasoning) = reasoning {
                push_header(&mut parts, role_tok, header_name, CONTENT_THINKING);
                push_part(&mut parts, PromptPartKind::Content, reasoning);
                push_part(&mut parts, PromptPartKind::Template, END_MESSAGE);
            }
        }
        if !msg.content.is_empty()
            || msg.role != "assistant"
            || (reasoning.is_none() && msg.tool_calls.is_empty())
        {
            push_header(&mut parts, role_tok, header_name, CONTENT_TEXT);
            push_part(&mut parts, PromptPartKind::Content, &msg.content);
            push_part(&mut parts, PromptPartKind::Template, END_MESSAGE);
        }
        if msg.role == "assistant" && !msg.tool_calls.is_empty() {
            for tc in &msg.tool_calls {
                push_part(&mut parts, PromptPartKind::Template, MSG_MODEL);
                push_part(&mut parts, PromptPartKind::Content, &tc.name);
                push_part(&mut parts, PromptPartKind::Template, CONTENT_TOOL_JSON);
                push_part(
                    &mut parts,
                    PromptPartKind::Content,
                    &inkling_tool_payload(index, tc, header_name)?,
                );
                push_part(&mut parts, PromptPartKind::Template, END_MESSAGE);
            }
        }
        if msg.role == "assistant" {
            push_part(&mut parts, PromptPartKind::Template, MODEL_END_SAMPLING);
        }
        names.record(msg);
    }

    if !effort_emitted {
        push_part(&mut parts, PromptPartKind::Template, &effort_block);
    }
    if effort == 0.0 && tools.is_empty() {
        push_part(&mut parts, PromptPartKind::Template, INKLING_SEED_TEXT);
    }
    Ok(parts)
}

/// Qwen4 role name, or the indexed `400` message for a role `ChatML` cannot carry.
pub(super) fn qwen_role(index: usize, role: &str) -> Result<&'static str, EngineError> {
    match role {
        "system" | "developer" => Ok("system"),
        "user" => Ok("user"),
        "assistant" => Ok("assistant"),
        "tool" => Ok("tool"),
        _ => Err(EngineError::Unsupported(format!(
            "messages[{index}]: unsupported message role: {role}"
        ))),
    }
}
