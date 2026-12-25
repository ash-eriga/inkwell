//! Qwen4 and Inkling tool-call [`TokenConstraint`] (`ToolChoiceConstraint`).

use std::sync::{Arc, Mutex};

use serde_json::Value;

use super::json::ReasoningPreamble;
use super::schema::MultiStepper;
use super::schema_compile::{compile_inkling_payload, compile_tool_params, CompiledSchema};
use super::tool_qwen::{validate_qwen_param_names, QwenBodyStepper, QwenToolDef};
use super::vocab::{ByteStepper, FsmStateKey, MaskCache, StepStatus, VocabTable, MAX_CACHE_KEY_LEN};
use super::FsmError;
use crate::{TokenBitmask, TokenConstraint};

/// Tool declaration supplied to [`ToolChoiceConstraint`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolSpec {
    /// Function name the model must invoke.
    pub name: String,
    /// JSON Schema object describing the function parameters.
    pub parameters: Value,
}

/// Which tool the model is required to invoke first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoiceMode {
    /// The model may choose any one of the declared tools.
    Required,
    /// The model must invoke the tool with this exact name.
    Named(String),
}

/// Wire framing dialect used by the checkpoint family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolDialect {
    /// Qwen4 `ChatML` `<tool_call>\n<function=...>...</function>\n</tool_call>`.
    Qwen4,
    /// Inkling `<|message_model|><name><|content_invoke_tool_json|>{"name":"...","args":{...}}<|end_message|>`.
    Inkling,
}

#[derive(Debug, Clone)]
struct InklingToolDef {
    name: Vec<u8>,
    payload: Arc<CompiledSchema>,
}

#[derive(Debug, Clone)]
struct NameStepper {
    tools: Arc<[InklingToolDef]>,
    allowed: Arc<[usize]>,
    buf: Vec<u8>,
    undo: Vec<Vec<u8>>,
}

impl NameStepper {
    fn new(tools: Arc<[InklingToolDef]>, allowed: Arc<[usize]>) -> Self {
        Self { tools, allowed, buf: Vec::new(), undo: Vec::new() }
    }

    fn scratch_clone(&self) -> Self {
        Self { tools: Arc::clone(&self.tools), allowed: Arc::clone(&self.allowed), buf: self.buf.clone(), undo: Vec::new() }
    }

    fn exact_match(&self) -> Option<usize> {
        self.allowed.iter().copied().find(|&ti| self.tools[ti].name == self.buf)
    }

    fn encode_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&u32::try_from(self.buf.len()).unwrap_or(u32::MAX).to_le_bytes());
        out.extend_from_slice(&self.buf);
    }

    #[cfg(test)]
    fn retained_undo_entries(&self) -> usize {
        self.undo.len()
    }
}

impl ByteStepper for NameStepper {
    fn checkpoint(&self) -> usize {
        self.undo.len()
    }

    fn rollback(&mut self, checkpoint: usize) {
        if let Some(saved) = self.undo.get(checkpoint).cloned() {
            self.buf = saved;
            self.undo.truncate(checkpoint);
        }
    }

    fn step_byte(&mut self, byte: u8) -> StepStatus {
        let mut next = self.buf.clone();
        next.push(byte);
        let ok = self.allowed.iter().any(|&ti| self.tools[ti].name.starts_with(&next));
        if ok {
            let prev = std::mem::replace(&mut self.buf, next);
            self.undo.push(prev);
            StepStatus::Accepted
        } else {
            StepStatus::Rejected
        }
    }
}

#[derive(Debug, Clone)]
enum ToolPhase {
    InReasoning,
    QwenForceOpen,
    QwenBody(QwenBodyStepper),
    InklingForceModel,
    InklingHeaderName(NameStepper),
    InklingPayload { tool_idx: usize, stepper: MultiStepper },
    Unconstrained,
}

impl ToolPhase {
    fn live_snapshot(&self) -> Self {
        match self {
            Self::QwenBody(stepper) => Self::QwenBody(stepper.scratch_clone()),
            Self::InklingHeaderName(stepper) => Self::InklingHeaderName(stepper.scratch_clone()),
            Self::InklingPayload { tool_idx, stepper } => Self::InklingPayload {
                tool_idx: *tool_idx,
                stepper: stepper.scratch_clone(),
            },
            Self::InReasoning => Self::InReasoning,
            Self::QwenForceOpen => Self::QwenForceOpen,
            Self::InklingForceModel => Self::InklingForceModel,
            Self::Unconstrained => Self::Unconstrained,
        }
    }

    #[cfg(test)]
    fn retained_undo_entries(&self) -> usize {
        match self {
            Self::QwenBody(stepper) => stepper.retained_undo_entries(),
            Self::InklingHeaderName(stepper) => stepper.retained_undo_entries(),
            Self::InklingPayload { stepper, .. } => {
                stepper.retained_branch_undo_entries() + stepper.retained_json_history_entries()
            }
            _ => 0,
        }
    }

    #[cfg(test)]
    fn collect_key_node_ptrs(&self, out: &mut Vec<usize>) {
        match self {
            Self::QwenBody(stepper) => stepper.collect_key_node_ptrs(out),
            Self::InklingPayload { stepper, .. } => stepper.collect_key_node_ptrs(out),
            _ => {}
        }
    }
}

/// [`TokenConstraint`] forcing a single valid tool call in the configured
/// dialect, then transitioning to the unconstrained fast path.
#[derive(Debug)]
pub struct ToolChoiceConstraint {
    vocab: Arc<VocabTable>,
    dialect: ToolDialect,
    qwen_tools: Option<Arc<[QwenToolDef]>>,
    inkling_tools: Option<Arc<[InklingToolDef]>>,
    allowed: Arc<[usize]>,
    phase: ToolPhase,
    invalid: bool,
    undo: Vec<(ToolPhase, bool)>,
    cache: Mutex<MaskCache>,
}

impl ToolChoiceConstraint {
    /// Construct a tool-choice constraint for `dialect` and `choice`.
    ///
    /// # Errors
    ///
    /// Returns [`FsmError`] if `tools` is empty, a tool name is empty or
    /// contains `\n`/`\r`/`>`, `choice` names an unknown tool, a tool parameter
    /// schema is unsupported or invalid, or a required special token is missing
    /// from `vocab`.
    pub fn new(
        vocab: Arc<VocabTable>,
        dialect: ToolDialect,
        tools: &[ToolSpec],
        choice: &ToolChoiceMode,
        preamble: ReasoningPreamble,
    ) -> Result<Self, FsmError> {
        let allowed = validate_tools_and_choice(tools, choice)?;
        match dialect {
            ToolDialect::Qwen4 => Self::new_qwen(vocab, tools, allowed, preamble),
            ToolDialect::Inkling => Self::new_inkling(vocab, tools, allowed, preamble),
        }
    }

    fn new_qwen(
        vocab: Arc<VocabTable>,
        tools: &[ToolSpec],
        allowed: Arc<[usize]>,
        preamble: ReasoningPreamble,
    ) -> Result<Self, FsmError> {
        let special = vocab.special_tokens();
        if special.tool_call_open.is_none() {
            return Err(FsmError::MissingSpecialToken("tool_call_open"));
        }
        if special.tool_call_close.is_none() {
            return Err(FsmError::MissingSpecialToken("tool_call_close"));
        }
        if preamble == ReasoningPreamble::Active && special.think_close.is_none() {
            return Err(FsmError::MissingSpecialToken("think_close"));
        }
        let compiled = tools
            .iter()
            .map(|t| {
                let params = compile_tool_params(&t.parameters)?;
                validate_qwen_param_names(&params)?;
                Ok(QwenToolDef { name: t.name.as_bytes().to_vec(), params })
            })
            .collect::<Result<Vec<_>, FsmError>>()?;
        let phase = match preamble {
            ReasoningPreamble::Active => ToolPhase::InReasoning,
            ReasoningPreamble::Inactive => ToolPhase::QwenForceOpen,
        };
        Ok(Self {
            vocab, dialect: ToolDialect::Qwen4, qwen_tools: Some(Arc::from(compiled)),
            inkling_tools: None, allowed, phase, invalid: false,
            undo: Vec::new(), cache: Mutex::new(MaskCache::default()),
        })
    }

    fn new_inkling(
        vocab: Arc<VocabTable>,
        tools: &[ToolSpec],
        allowed: Arc<[usize]>,
        preamble: ReasoningPreamble,
    ) -> Result<Self, FsmError> {
        let special = vocab.special_tokens();
        if special.inkling_invoke_tool_json.is_none() {
            return Err(FsmError::MissingSpecialToken("inkling_invoke_tool_json"));
        }
        if special.inkling_end_message.is_none() {
            return Err(FsmError::MissingSpecialToken("inkling_end_message"));
        }
        let compiled = tools
            .iter()
            .map(|t| Ok(InklingToolDef {
                name: t.name.as_bytes().to_vec(),
                payload: Arc::new(compile_inkling_payload(&t.name, &t.parameters)?),
            }))
            .collect::<Result<Vec<_>, FsmError>>()?;
        let inkling_tools: Arc<[InklingToolDef]> = Arc::from(compiled);
        let phase = match preamble {
            ReasoningPreamble::Active => ToolPhase::InReasoning,
            ReasoningPreamble::Inactive => initial_inkling_phase(&vocab, &inkling_tools, &allowed),
        };
        Ok(Self {
            vocab, dialect: ToolDialect::Inkling, qwen_tools: None,
            inkling_tools: Some(inkling_tools), allowed, phase, invalid: false,
            undo: Vec::new(), cache: Mutex::new(MaskCache::default()),
        })
    }

    fn fill_cached_stepper<S: ByteStepper>(
        &self,
        key: Option<FsmStateKey>,
        stepper: &mut S,
        extra_token: Option<u32>,
        mask: &mut TokenBitmask,
    ) {
        if let Some(ref k) = key {
            if let Ok(cache) = self.cache.lock() {
                if let Some(cached) = cache.get(k) {
                    mask.copy_from(&cached);
                    return;
                }
            }
        }
        self.vocab.fill_mask_from_stepper(stepper, mask);
        if let Some(id) = extra_token {
            mask.set(id);
        }
        if let Some(k) = key {
            if let Ok(mut cache) = self.cache.lock() {
                cache.insert(k, Arc::new(mask.clone()));
            }
        }
    }

    fn reasoning_done_token(&self) -> Option<u32> {
        let special = self.vocab.special_tokens();
        match self.dialect {
            ToolDialect::Qwen4 => special.think_close,
            ToolDialect::Inkling => special.think_close.or(special.inkling_end_message),
        }
    }
}

fn validate_tools_and_choice(tools: &[ToolSpec], choice: &ToolChoiceMode) -> Result<Arc<[usize]>, FsmError> {
    if tools.is_empty() {
        return Err(FsmError::EmptyToolList);
    }
    for tool in tools {
        if tool.name.is_empty() || tool.name.contains(['\n', '\r', '>']) {
            return Err(FsmError::InvalidToolName(tool.name.clone()));
        }
    }
    let indices = match choice {
        ToolChoiceMode::Required => (0..tools.len()).collect(),
        ToolChoiceMode::Named(target) => {
            let idx = tools
                .iter()
                .position(|tool| tool.name == *target)
                .ok_or_else(|| FsmError::UnknownTool(target.clone()))?;
            vec![idx]
        }
    };
    Ok(Arc::from(indices))
}

fn initial_inkling_phase(
    vocab: &VocabTable,
    tools: &Arc<[InklingToolDef]>,
    allowed: &Arc<[usize]>,
) -> ToolPhase {
    if vocab.special_tokens().inkling_message_model.is_some() {
        ToolPhase::InklingForceModel
    } else {
        ToolPhase::InklingHeaderName(NameStepper::new(Arc::clone(tools), Arc::clone(allowed)))
    }
}

fn feed_regular_bytes<S: ByteStepper>(vocab: &VocabTable, stepper: &mut S, token: u32) -> bool {
    if vocab.special_tokens().is_control(token) {
        return false;
    }
    let Some(bytes) = vocab.token_bytes(token) else { return false };
    bytes.iter().all(|&byte| stepper.step_byte(byte) == StepStatus::Accepted)
}

impl TokenConstraint for ToolChoiceConstraint {
    fn checkpoint(&self) -> usize {
        self.undo.len()
    }

    fn rollback(&mut self, checkpoint: usize) {
        if let Some((phase, invalid)) = self.undo.get(checkpoint).cloned() {
            self.phase = phase;
            self.invalid = invalid;
            self.undo.truncate(checkpoint);
        }
    }

    fn fill_mask(&self, mask: &mut TokenBitmask) -> bool {
        if self.invalid {
            return true;
        }
        let special = self.vocab.special_tokens();
        match &self.phase {
            ToolPhase::InReasoning => {
                self.vocab.fill_reasoning_mask(mask);
                if let Some(id) = self.reasoning_done_token() { mask.set(id); }
                true
            }
            ToolPhase::QwenForceOpen => {
                if let Some(id) = special.tool_call_open { mask.set(id); }
                true
            }
            ToolPhase::QwenBody(stepper) => {
                if stepper.is_awaiting_close() {
                    if let Some(id) = special.tool_call_close { mask.set(id); }
                    return true;
                }
                let mut key_bytes = vec![b'Q'];
                stepper.encode_state(&mut key_bytes);
                let key = (key_bytes.len() <= MAX_CACHE_KEY_LEN).then(|| FsmStateKey::from_bytes(key_bytes));
                let mut scratch = stepper.scratch_clone();
                self.fill_cached_stepper(key, &mut scratch, None, mask);
                true
            }
            ToolPhase::InklingForceModel => {
                if let Some(id) = special.inkling_message_model { mask.set(id); }
                true
            }
            ToolPhase::InklingHeaderName(stepper) => {
                let mut key_bytes = vec![b'N'];
                stepper.encode_state(&mut key_bytes);
                let extra = stepper.exact_match().and(special.inkling_invoke_tool_json);
                let key = (key_bytes.len() <= MAX_CACHE_KEY_LEN).then(|| FsmStateKey::from_bytes(key_bytes));
                let mut scratch = stepper.scratch_clone();
                self.fill_cached_stepper(key, &mut scratch, extra, mask);
                true
            }
            ToolPhase::InklingPayload { tool_idx, stepper } => {
                if stepper.is_accepting() {
                    if let Some(id) = special.inkling_end_message { mask.set(id); }
                    return true;
                }
                let mut key_bytes = vec![b'P'];
                key_bytes.extend_from_slice(&u32::try_from(*tool_idx).unwrap_or(u32::MAX).to_le_bytes());
                stepper.encode_state(&mut key_bytes);
                let key = (key_bytes.len() <= MAX_CACHE_KEY_LEN).then(|| FsmStateKey::from_bytes(key_bytes));
                let mut scratch = stepper.scratch_clone();
                self.fill_cached_stepper(key, &mut scratch, None, mask);
                true
            }
            ToolPhase::Unconstrained => false,
        }
    }

    fn advance(&mut self, token: u32) {
        self.undo.push((self.phase.live_snapshot(), self.invalid));
        let special = self.vocab.special_tokens();
        let done_tok = self.reasoning_done_token();
        match &mut self.phase {
            ToolPhase::InReasoning => {
                if done_tok == Some(token) {
                    self.phase = match self.dialect {
                        ToolDialect::Qwen4 => ToolPhase::QwenForceOpen,
                        ToolDialect::Inkling => {
                            let Some(tools) = &self.inkling_tools else {
                                self.invalid = true;
                                return;
                            };
                            initial_inkling_phase(&self.vocab, tools, &self.allowed)
                        }
                    };
                }
            }
            ToolPhase::QwenForceOpen => {
                if let (true, Some(tools)) = (special.tool_call_open == Some(token), &self.qwen_tools) {
                    self.phase = ToolPhase::QwenBody(QwenBodyStepper::new(Arc::clone(tools), Arc::clone(&self.allowed)));
                } else {
                    self.invalid = true;
                }
            }
            ToolPhase::QwenBody(stepper) => {
                if stepper.is_awaiting_close() {
                    if special.tool_call_close == Some(token) { self.phase = ToolPhase::Unconstrained; } else { self.invalid = true; }
                } else if !feed_regular_bytes(&self.vocab, stepper, token) {
                    self.invalid = true;
                }
            }
            ToolPhase::InklingForceModel => {
                if let (true, Some(tools)) = (special.inkling_message_model == Some(token), &self.inkling_tools) {
                    self.phase = ToolPhase::InklingHeaderName(NameStepper::new(Arc::clone(tools), Arc::clone(&self.allowed)));
                } else {
                    self.invalid = true;
                }
            }
            ToolPhase::InklingHeaderName(stepper) => {
                if special.inkling_invoke_tool_json == Some(token) {
                    if let (Some(tool_idx), Some(tools)) = (stepper.exact_match(), &self.inkling_tools) {
                        self.phase = ToolPhase::InklingPayload {
                            tool_idx,
                            stepper: MultiStepper::new(Arc::clone(&tools[tool_idx].payload)),
                        };
                    } else {
                        self.invalid = true;
                    }
                } else if !feed_regular_bytes(&self.vocab, stepper, token) {
                    self.invalid = true;
                }
            }
            ToolPhase::InklingPayload { stepper, .. } => {
                if stepper.is_accepting() {
                    if special.inkling_end_message == Some(token) { self.phase = ToolPhase::Unconstrained; } else { self.invalid = true; }
                } else if !feed_regular_bytes(&self.vocab, stepper, token) {
                    self.invalid = true;
                }
            }
            ToolPhase::Unconstrained => {}
        }
    }

    fn is_complete(&self) -> bool {
        matches!(self.phase, ToolPhase::Unconstrained)
    }
}

#[cfg(test)]
impl ToolChoiceConstraint {
    pub(crate) fn retained_undo_entries(&self) -> usize {
        self.phase.retained_undo_entries()
            + self.undo.iter().map(|(phase, _)| phase.retained_undo_entries()).sum::<usize>()
    }

    pub(crate) fn retained_key_bytes(&self) -> usize {
        let mut ptrs = Vec::new();
        self.phase.collect_key_node_ptrs(&mut ptrs);
        for (phase, _) in &self.undo {
            phase.collect_key_node_ptrs(&mut ptrs);
        }
        ptrs.sort_unstable();
        ptrs.dedup();
        ptrs.len() * super::schema_key::KeyBuf::node_bytes()
    }
}
