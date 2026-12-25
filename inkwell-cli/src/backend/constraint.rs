//! Structured decoding constraints shared by the HTTP server, CLI, and backends.

use std::sync::Arc;

use inkwell_core::ModelKind;
use inkwell_sampler::fsm::{
    FsmError, JsonObjectConstraint, JsonSchemaConstraint, ReasoningPreamble, SpecialTokens,
    ToolChoiceConstraint, ToolChoiceMode, ToolDialect, ToolSpec as FsmToolSpec, VocabTable,
};
use inkwell_sampler::TokenConstraint;
use serde_json::Value;

use crate::chat_template::{PromptPart, PromptPartKind, ToolSpec};

/// Validated structured-output or forced tool-call constraint for one generation.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(
    not(any(feature = "server", test)),
    expect(dead_code, reason = "constraints are constructed by the HTTP server")
)]
pub enum ConstraintSpec {
    /// Enforce a valid RFC 8259 JSON object (`{ ... }`).
    JsonObject,
    /// Enforce a value matching the validated JSON Schema.
    JsonSchema {
        /// Optional schema name supplied by the client.
        name: Option<String>,
        /// JSON Schema document compiled by `inkwell-sampler`.
        schema: Value,
        /// Client-requested `strict` flag from `response_format.json_schema`.
        strict: bool,
    },
    /// Force one valid tool invocation in the active checkpoint's wire dialect.
    ToolCall {
        /// Declared tools available for invocation.
        tools: Vec<ToolSpec>,
        /// Required tool name (`None` allows any declared tool).
        forced_name: Option<String>,
    },
}

/// Whether the rendered prompt ends inside an open template `<think>` block.
#[must_use]
pub fn prompt_opens_in_thinking(parts: &[PromptPart]) -> bool {
    parts
        .iter()
        .rev()
        .find(|part| !part.text.is_empty())
        .is_some_and(|part| part.kind == PromptPartKind::Template && part.text.ends_with("<think>"))
}

/// Map a model family's tokenizer ids into `inkwell-sampler` [`SpecialTokens`].
#[must_use]
pub fn resolve_special_tokens(
    kind: ModelKind,
    eos_id: u32,
    lookup: impl Fn(&str) -> Option<u32>,
    extra_control_ids: impl IntoIterator<Item = u32>,
) -> SpecialTokens {
    let mut special = SpecialTokens {
        eos: vec![eos_id],
        control_ids: extra_control_ids.into_iter().collect(),
        ..SpecialTokens::default()
    };
    if let Some(id) = lookup("<|endoftext|>") {
        if !special.eos.contains(&id) {
            special.eos.push(id);
        }
    }
    special.think_close = lookup("</think>");
    match kind {
        ModelKind::Qwen4_35BA3B => {
            special.tool_call_open = lookup("<tool_call>");
            special.tool_call_close = lookup("</tool_call>");
        }
        ModelKind::Inkling2Mini => {
            special.inkling_message_model = lookup("<|message_model|>");
            special.inkling_invoke_tool_json = lookup("<|content_invoke_tool_json|>");
            special.inkling_end_message = lookup("<|end_message|>");
        }
    }
    special
}

/// Build an FSM [`VocabTable`] from flat tokenizer decoded bytes and offsets.
///
/// # Errors
///
/// Returns [`FsmError::InvalidVocab`] if an offset exceeds `u32::MAX` or the
/// vocabulary table fails validation.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub fn build_vocab_table(
    decoded_bytes: &[u8],
    decoded_offsets: &[usize],
    special: SpecialTokens,
) -> Result<VocabTable, FsmError> {
    let offsets = decoded_offsets
        .iter()
        .map(|&offset| {
            u32::try_from(offset)
                .map_err(|_| FsmError::InvalidVocab("token byte offset exceeds u32::MAX".to_owned()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    VocabTable::from_flat(decoded_bytes.to_vec(), offsets, special)
}

/// Compile a [`ConstraintSpec`] into a boxed [`TokenConstraint`] over `vocab`.
///
/// # Errors
///
/// Returns [`FsmError`] when the schema or tool list is invalid/unsupported or
/// when a required special token is missing from `vocab`.
pub fn build_constraint(
    vocab: Arc<VocabTable>,
    kind: ModelKind,
    spec: &ConstraintSpec,
    preamble: ReasoningPreamble,
) -> Result<Box<dyn TokenConstraint>, FsmError> {
    match spec {
        ConstraintSpec::JsonObject => {
            let constraint = JsonObjectConstraint::new(vocab, preamble)?;
            Ok(Box::new(constraint))
        }
        ConstraintSpec::JsonSchema { schema, .. } => {
            let constraint = JsonSchemaConstraint::new(vocab, schema, preamble)?;
            Ok(Box::new(constraint))
        }
        ConstraintSpec::ToolCall { tools, forced_name } => {
            let dialect = match kind {
                ModelKind::Qwen4_35BA3B => ToolDialect::Qwen4,
                ModelKind::Inkling2Mini => ToolDialect::Inkling,
            };
            let fsm_tools: Vec<FsmToolSpec> = tools
                .iter()
                .map(|tool| FsmToolSpec {
                    name: tool.name.clone(),
                    parameters: tool.parameters.clone(),
                })
                .collect();
            let mode = match forced_name {
                Some(name) => ToolChoiceMode::Named(name.clone()),
                None => ToolChoiceMode::Required,
            };
            let constraint = ToolChoiceConstraint::new(vocab, dialect, &fsm_tools, &mode, preamble)?;
            Ok(Box::new(constraint))
        }
    }
}

/// Build a tiny synthetic vocabulary preserving only which special tokens are
/// defined, so HTTP validation runs the exact `inkwell-sampler` compilers
/// without accessing the full checkpoint vocabulary.
#[cfg_attr(not(any(feature = "server", test)), allow(dead_code))]
fn validation_vocab(special: &SpecialTokens) -> Result<Arc<VocabTable>, FsmError> {
    let mut mapped = SpecialTokens::default();
    let mut slices: Vec<&[u8]> = Vec::with_capacity(7);
    let mut push = |tok: &'static [u8]| -> u32 {
        let id = u32::try_from(slices.len()).expect("at most 7 synthetic tokens");
        slices.push(tok);
        id
    };
    mapped.eos.push(push(b"<|eos|>"));
    if special.think_close.is_some() {
        mapped.think_close = Some(push(b"</think>"));
    }
    if special.tool_call_open.is_some() {
        mapped.tool_call_open = Some(push(b"<tool_call>"));
    }
    if special.tool_call_close.is_some() {
        mapped.tool_call_close = Some(push(b"</tool_call>"));
    }
    if special.inkling_message_model.is_some() {
        mapped.inkling_message_model = Some(push(b"<|message_model|>"));
    }
    if special.inkling_invoke_tool_json.is_some() {
        mapped.inkling_invoke_tool_json = Some(push(b"<|content_invoke_tool_json|>"));
    }
    if special.inkling_end_message.is_some() {
        mapped.inkling_end_message = Some(push(b"<|end_message|>"));
    }
    VocabTable::from_slices(&slices, mapped).map(Arc::new)
}

/// Validate and pre-compile a [`ConstraintSpec`] before enqueueing a job.
///
/// # Errors
///
/// Returns [`FsmError`] on unsupported or invalid JSON Schema keywords, cyclic
/// or external `$ref`, invalid/empty/unknown tools, or missing special tokens.
#[cfg_attr(not(any(feature = "server", test)), allow(dead_code))]
pub fn validate_constraint(
    kind: ModelKind,
    spec: &ConstraintSpec,
    special: &SpecialTokens,
    preamble: ReasoningPreamble,
) -> Result<(), FsmError> {
    let vocab = validation_vocab(special)?;
    let _ = build_constraint(vocab, kind, spec, preamble)?;
    Ok(())
}
