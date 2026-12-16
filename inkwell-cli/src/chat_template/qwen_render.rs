//! Qwen4 chat-prompt rendering, matching the checkpoint's authoritative
//! `encoding_qwen4.py`: segments keep template scaffolding separate from plain
//! data so user content cannot inject control tokens.

use std::collections::HashMap;
use crate::backend::EngineError;
use super::{ChatMessage, PromptPart, PromptPartKind, ToolSpec};
use super::render::{push_part, qwen_role, THINK_CLOSE, THINK_OPEN};
use super::tools::{qwen_tool_arguments, qwen_tool_schema};

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";

const TOOLS_PREAMBLE: &str = "# Tools\n\n\
You may call one or more functions to assist with the user query.\n\n\
You are provided with function signatures within <tools></tools> XML tags:\n\
<tools>\n";
const TOOLS_EPILOGUE: &str = "</tools>\n\n\
If you choose to call a function, use exactly this format:\n";
const TOOL_EXAMPLE_BODY: &str = "<function={function-name}>\n\
<parameter={parameter-name}>\n\
{parameter-value}\n\
</parameter>\n\
</function>\n";

/// Assistant opener for a reasoning turn (think block left open).
pub(super) const QWEN_SEED_THINK: &str =
    concat!("<|im_start|>assistant\n", "\u{3c}think\u{3e}");
/// Assistant opener with thinking off (empty think block closed tightly).
pub(super) const QWEN_SEED_OFF: &str =
    concat!("<|im_start|>assistant\n", "\u{3c}think\u{3e}", "\u{3c}/think\u{3e}");

/// Qwen4 reasoning efforts accepted by the checkpoint encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Effort {
    Off,
    Low,
    High,
    Xhigh,
}

impl Effort {
    /// Map the CLI/API scalar effort onto the checkpoint's four levels.
    ///
    /// The accepted API range stays `0.0..=0.99`:
    /// `0` is `off`; `(0, low]` (`<= 0.2`) is `low`; `(low, high]`
    /// (`<= 0.9`) is `high`; anything above `high` (including `max`/`0.99`)
    /// is `xhigh`.
    fn from_api(effort: f32) -> Self {
        if effort <= 0.0 {
            Self::Off
        } else if effort <= 0.2 {
            Self::Low
        } else if effort <= 0.9 {
            Self::High
        } else {
            Self::Xhigh
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::Xhigh => "xhigh",
        }
    }

    fn instruction(self) -> String {
        format!("Reasoning effort is set to {}.", self.label())
    }
}

/// Map opaque call ids to rendered positions, skipping id-less calls and
/// keeping the first occurrence of duplicate ids.
fn tool_call_id_index(tool_calls: &[super::ToolCall]) -> HashMap<&str, usize> {
    let mut index = HashMap::new();
    for (position, tool_call) in tool_calls.iter().enumerate() {
        if tool_call.id.is_empty() {
            continue;
        }
        index
            .entry(tool_call.id.as_str())
            .or_insert(position + 1);
    }
    index
}

/// Reorder each run of consecutive `tool` messages to match the preceding
/// assistant's `tool_calls` order. A run that cannot be fully matched (missing
/// or unknown ids) is left in its original order.
fn reorder_tool_results(messages: &[ChatMessage]) -> Vec<(usize, &ChatMessage)> {
    let mut out = Vec::with_capacity(messages.len());
    let mut id_index: HashMap<&str, usize> = HashMap::new();
    let mut i = 0;
    let n = messages.len();
    while i < n {
        let entry = (i, &messages[i]);
        if messages[i].role == "assistant" {
            id_index = tool_call_id_index(&messages[i].tool_calls);
            out.push(entry);
            i += 1;
            continue;
        }
        if messages[i].role != "tool" {
            out.push(entry);
            i += 1;
            continue;
        }
        let mut run = Vec::new();
        let mut offset = 0usize;
        let mut unresolved = false;
        while i < n && messages[i].role == "tool" {
            let matched = messages[i]
                .tool_call_id
                .as_deref()
                .and_then(|id| id_index.get(id).copied());
            if matched.is_none() {
                unresolved = true;
            }
            run.push((matched, offset, i, &messages[i]));
            offset += 1;
            i += 1;
        }
        if unresolved {
            out.extend(run.into_iter().map(|(_, _, index, message)| (index, message)));
        } else {
            run.sort_by_key(|(position, offset, _, _)| (*position, *offset));
            out.extend(run.into_iter().map(|(_, _, index, message)| (index, message)));
        }
    }
    out
}

/// Render the Qwen4-35B-A3B `ChatML` prompt.
pub(super) fn qwen_parts(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: f32,
) -> Result<Vec<PromptPart>, EngineError> {
    for (index, message) in messages.iter().enumerate() {
        qwen_role(index, &message.role)?;
    }

    let effort = Effort::from_api(effort);
    let tool_lines: Vec<String> = tools.iter().map(qwen_tool_schema).collect();
    let mut parts = Vec::new();

    // The reasoning-effort instruction is always the first system turn, and
    // the tools block always attaches to that same first system turn.
    push_part(&mut parts, PromptPartKind::Template, IM_START);
    push_part(&mut parts, PromptPartKind::Template, "system\n");
    push_part(
        &mut parts,
        PromptPartKind::Content,
        &effort.instruction(),
    );
    if !tool_lines.is_empty() {
        push_part(&mut parts, PromptPartKind::Template, "\n\n");
        push_tools_block(&mut parts, &tool_lines);
    }
    push_part(&mut parts, PromptPartKind::Template, IM_END);
    push_part(&mut parts, PromptPartKind::Template, "\n");

    for (index, message) in reorder_tool_results(messages) {
        let role = qwen_role(index, &message.role)?;
        match role {
            "system" => render_system(&mut parts, message),
            "tool" => render_tool(&mut parts, message),
            "assistant" => render_assistant(&mut parts, index, message)?,
            _ => render_user(&mut parts, message),
        }
    }

    push_part(&mut parts, PromptPartKind::Template, QWEN_SEED_THINK);
    if effort == Effort::Off {
        push_part(&mut parts, PromptPartKind::Template, THINK_CLOSE);
    }
    Ok(parts)
}

fn render_system(parts: &mut Vec<PromptPart>, message: &ChatMessage) {
    push_part(parts, PromptPartKind::Template, IM_START);
    push_part(parts, PromptPartKind::Template, "system\n");
    push_part(parts, PromptPartKind::Content, &message.content);
    push_part(parts, PromptPartKind::Template, IM_END);
    push_part(parts, PromptPartKind::Template, "\n");
}

fn render_user(parts: &mut Vec<PromptPart>, message: &ChatMessage) {
    push_part(parts, PromptPartKind::Template, IM_START);
    push_part(parts, PromptPartKind::Template, "user\n");
    push_part(parts, PromptPartKind::Content, &message.content);
    push_part(parts, PromptPartKind::Template, IM_END);
    push_part(parts, PromptPartKind::Template, "\n");
}

fn render_tool(parts: &mut Vec<PromptPart>, message: &ChatMessage) {
    push_part(parts, PromptPartKind::Template, IM_START);
    push_part(parts, PromptPartKind::Template, "tool\n");
    push_part(parts, PromptPartKind::Content, &message.content);
    push_part(parts, PromptPartKind::Template, "\n");
    push_part(parts, PromptPartKind::Template, IM_END);
    push_part(parts, PromptPartKind::Template, "\n");
}

fn render_assistant(
    parts: &mut Vec<PromptPart>,
    index: usize,
    message: &ChatMessage,
) -> Result<(), EngineError> {
    push_part(parts, PromptPartKind::Template, IM_START);
    push_part(parts, PromptPartKind::Template, "assistant\n");

    let reasoning = message.reasoning_content.as_deref().unwrap_or("").trim();
    push_part(parts, PromptPartKind::Template, THINK_OPEN);
    push_part(parts, PromptPartKind::Content, reasoning);
    push_part(parts, PromptPartKind::Template, THINK_CLOSE);

    let content = message.content.trim();
    push_part(parts, PromptPartKind::Content, content);

    let header_name = message.name.as_deref().filter(|name| !name.is_empty());
    for tool_call in &message.tool_calls {
        let arguments = qwen_tool_arguments(index, tool_call, header_name)?;
        push_part(parts, PromptPartKind::Template, TOOL_CALL_OPEN);
        push_part(parts, PromptPartKind::Template, "\n");
        let mut body = String::from("<function=");
        body.push_str(&tool_call.name);
        body.push_str(">\n");
        for (key, value) in arguments {
            body.push_str("<parameter=");
            body.push_str(&key);
            body.push_str(">\n");
            body.push_str(&value);
            body.push_str("\n</parameter>\n");
        }
        body.push_str("</function>\n");
        push_part(parts, PromptPartKind::Content, &body);
        push_part(parts, PromptPartKind::Template, TOOL_CALL_CLOSE);
    }

    push_part(parts, PromptPartKind::Template, IM_END);
    push_part(parts, PromptPartKind::Template, "\n");
    Ok(())
}

fn push_tools_block(parts: &mut Vec<PromptPart>, tool_lines: &[String]) {
    push_part(parts, PromptPartKind::Template, TOOLS_PREAMBLE);
    for line in tool_lines {
        push_part(parts, PromptPartKind::Content, line);
        push_part(parts, PromptPartKind::Template, "\n");
    }
    push_part(parts, PromptPartKind::Template, TOOLS_EPILOGUE);
    push_part(parts, PromptPartKind::Template, TOOL_CALL_OPEN);
    push_part(parts, PromptPartKind::Template, "\n");
    push_part(parts, PromptPartKind::Content, TOOL_EXAMPLE_BODY);
    push_part(parts, PromptPartKind::Template, TOOL_CALL_CLOSE);
}
