use inkwell_core::ModelKind;
use crate::backend::EngineError;
use super::{ToolSpec, ChatMessage, PromptPartKind, PromptPart};
use super::tools::{validate_tools, inkling_tool_json, qwen_tool_json, inkling_tool_payload, qwen_tool_payload, ToolCallNames};

/// Render `effort` the way the template spells it: `0`, `0.2`, `0.99`.
pub(super) fn format_effort(effort: f32) -> String {
    if effort == 0.0 {
        return "0".to_owned();
    }
    let s = format!("{effort:.2}");
    s.trim_end_matches('0').trim_end_matches('.').to_owned()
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

/// Assistant opener the template appends so the model starts writing. Constant,
/// so the incremental encoder can strip it, encode the body once, and put it back.
pub(super) const ASSISTANT_SEED: &str = "<|message_model|><|content_text|>";

// Qwen4 ChatML framing.
pub(super) const IM_START: &str = "<|im_start|>";
pub(super) const IM_END: &str = "<|im_end|>";
pub(super) const THINK_OPEN: &str = "\u{3c}think\u{3e}";
pub(super) const THINK_CLOSE: &str = "\u{3c}/think\u{3e}";
pub(super) const TOOL_OPEN: &str = "\n<tool_call>\n";
pub(super) const TOOL_CLOSE: &str = "\n</tool_call>\n";

/// Qwen assistant opener with thinking soft-disabled (effort `0.0`).
pub(super) const QWEN_SEED: &str = "<|im_start|>assistant\n\u{3c}think\u{3e}\n\n\u{3c}/think\u{3e}\n\n";

/// Instruction block that teaches Qwen4 the tool-call framing.
pub(super) const QWEN_TOOL_PREAMBLE: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
/// Text after the tool signatures in [`QWEN_TOOL_PREAMBLE`].
pub(super) const QWEN_TOOL_EPILOGUE: &str = "\n</tools>\n\nFor each function call, return a JSON object with function name and arguments within <tool_call ></tool_call > XML tags:\n<tool_call >\n{\"name\": <name>, \"arguments\": <args>}\n</tool_call >\n\n";

/// Bytes the trailing assistant seed occupies for `effort` and `kind` (zero when
/// the template appends none).
pub(super) fn seed_len(kind: ModelKind, effort: f32) -> usize {
    if effort != 0.0 {
        return 0;
    }
    match kind {
        ModelKind::Inkling2Mini => ASSISTANT_SEED.len(),
        ModelKind::Qwen4_35BA3B => QWEN_SEED.len(),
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
        if !msg.content.is_empty() || msg.role != "assistant" {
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
        // An assistant turn that emitted nothing must not leave a stray
        // end-sampling token behind.
        if msg.role == "assistant"
            && (!msg.content.is_empty() || reasoning.is_some() || !msg.tool_calls.is_empty())
        {
            push_part(&mut parts, PromptPartKind::Template, MODEL_END_SAMPLING);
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

/// Qwen4 role name, or the indexed `400` message for a role `ChatML` cannot carry.
pub(super) fn qwen_role(index: usize, role: &str) -> Result<&'static str, EngineError> {
    match role {
        "system" | "developer" => Ok("system"),
        "user" | "tool" => Ok("user"),
        "assistant" => Ok("assistant"),
        _ => Err(EngineError::Unsupported(format!(
            "messages[{index}]: unsupported message role: {role}"
        ))),
    }
}

/// Render the Qwen4-35B-A3B `ChatML` prompt.
pub(super) fn qwen_parts(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: f32,
) -> Result<Vec<PromptPart>, EngineError> {
    let mut parts = Vec::new();
    let tools_json = (!tools.is_empty()).then(|| qwen_tool_json(tools));
    let has_system = messages
        .iter()
        .any(|m| m.role == "system" || m.role == "developer");
    let mut tools_emitted = false;

    if let (Some(json), false) = (tools_json.as_deref(), has_system) {
        push_part(&mut parts, PromptPartKind::Template, IM_START);
        push_part(&mut parts, PromptPartKind::Template, "system\n");
        push_tools_block(&mut parts, json);
        push_part(&mut parts, PromptPartKind::Template, IM_END);
        push_part(&mut parts, PromptPartKind::Template, "\n");
        tools_emitted = true;
    }

    let mut names = ToolCallNames::default();
    for (index, msg) in messages.iter().enumerate() {
        let role = qwen_role(index, &msg.role)?;
        let header_name = names.header_name(msg);
        if role == "system" {
            push_part(&mut parts, PromptPartKind::Template, IM_START);
            push_part(&mut parts, PromptPartKind::Template, "system\n");
            if let (Some(json), false) = (tools_json.as_deref(), tools_emitted) {
                push_tools_block(&mut parts, json);
                tools_emitted = true;
            }
            push_part(&mut parts, PromptPartKind::Content, &msg.content);
            push_part(&mut parts, PromptPartKind::Template, IM_END);
            push_part(&mut parts, PromptPartKind::Template, "\n");
        } else if msg.role == "tool" {
            push_part(&mut parts, PromptPartKind::Template, IM_START);
            push_part(&mut parts, PromptPartKind::Template, "user\n");
            push_part(
                &mut parts,
                PromptPartKind::Content,
                header_name.unwrap_or("tool"),
            );
            push_part(
                &mut parts,
                PromptPartKind::Template,
                "\n<tool_response>\n",
            );
            push_part(&mut parts, PromptPartKind::Content, &msg.content);
            push_part(
                &mut parts,
                PromptPartKind::Template,
                "\n</tool_response>",
            );
            push_part(&mut parts, PromptPartKind::Template, IM_END);
            push_part(&mut parts, PromptPartKind::Template, "\n");
        } else if msg.role == "assistant" {
            let reasoning = msg
                .reasoning_content
                .as_deref()
                .filter(|rc| !rc.is_empty());
            if msg.content.is_empty()
                && reasoning.is_none()
                && msg.tool_calls.is_empty()
            {
                names.record(msg);
                continue;
            }
            push_part(&mut parts, PromptPartKind::Template, IM_START);
            push_part(&mut parts, PromptPartKind::Template, "assistant\n");
            if let Some(reasoning) = reasoning {
                push_part(&mut parts, PromptPartKind::Template, THINK_OPEN);
                push_part(&mut parts, PromptPartKind::Template, "\n");
                push_part(&mut parts, PromptPartKind::Content, reasoning);
                push_part(&mut parts, PromptPartKind::Template, "\n");
                push_part(&mut parts, PromptPartKind::Template, THINK_CLOSE);
                push_part(&mut parts, PromptPartKind::Template, "\n\n");
            }
            push_part(&mut parts, PromptPartKind::Content, &msg.content);
            for tc in &msg.tool_calls {
                push_part(&mut parts, PromptPartKind::Template, TOOL_OPEN);
                push_part(
                    &mut parts,
                    PromptPartKind::Content,
                    &qwen_tool_payload(index, tc, header_name)?,
                );
                push_part(&mut parts, PromptPartKind::Template, TOOL_CLOSE);
            }
            push_part(&mut parts, PromptPartKind::Template, IM_END);
            push_part(&mut parts, PromptPartKind::Template, "\n");
        } else {
            push_part(&mut parts, PromptPartKind::Template, IM_START);
            push_part(&mut parts, PromptPartKind::Template, "user\n");
            push_part(&mut parts, PromptPartKind::Content, &msg.content);
            push_part(&mut parts, PromptPartKind::Template, IM_END);
            push_part(&mut parts, PromptPartKind::Template, "\n");
        }
        names.record(msg);
    }

    if effort == 0.0 {
        push_part(&mut parts, PromptPartKind::Template, QWEN_SEED);
    }
    Ok(parts)
}

/// Push the `<tools>` instruction block, with the JSON specs as content.
pub(super) fn push_tools_block(parts: &mut Vec<PromptPart>, tools_json: &str) {
    push_part(parts, PromptPartKind::Template, QWEN_TOOL_PREAMBLE);
    push_part(parts, PromptPartKind::Content, tools_json);
    push_part(parts, PromptPartKind::Template, QWEN_TOOL_EPILOGUE);
}
