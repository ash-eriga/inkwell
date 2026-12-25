//! Qwen4 XML tool-call byte-level stepper (`<function=...>\n<parameter=...>`).

use std::sync::Arc;

use super::schema::MultiStepper;
use super::schema_compile::{AdditionalProps, CompiledSchema, SchemaNode, ToolParamSchema};
use super::schema_key::KeyBuf;
use super::schema_state::PropBits;
use super::FsmError;
use super::vocab::{ByteStepper, StepStatus, MAX_CACHE_KEY_LEN};

const FUNC_PREFIX: &[u8] = b"\n<function=";
const PARAM_TAIL: &[u8] = b"parameter=";
const FUNC_CLOSE_TAIL: &[u8] = b"/function>\n";
const PARAM_CLOSE_AFTER_NL: &[u8] = b"</parameter>\n";

/// Compiled tool entry shared by Qwen4 tool-choice constraints.
#[derive(Debug, Clone)]
pub(crate) struct QwenToolDef {
    pub(crate) name: Vec<u8>,
    pub(crate) params: ToolParamSchema,
}

#[derive(Debug, Clone)]
struct SeenParams {
    props: PropBits,
    extras: Vec<Vec<u8>>,
}

impl SeenParams {
    fn new(len: usize) -> Self {
        Self { props: PropBits::new(len), extras: Vec::new() }
    }

    fn get(&self, idx: usize) -> bool {
        self.props.get(idx)
    }

    fn set(&mut self, idx: usize) {
        self.props.set(idx);
    }

    fn has_extra(&self, key: &[u8]) -> bool {
        self.extras.iter().any(|extra| extra.as_slice() == key)
    }

    fn add_extra(&mut self, key: &[u8]) {
        self.extras.push(key.to_vec());
    }

    fn encode(&self, out: &mut Vec<u8>) {
        self.props.encode(out);
        push_u32(out, self.extras.len());
        for extra in &self.extras {
            push_bytes(out, extra);
        }
    }
}

#[derive(Debug, Clone)]
enum ParamValKind {
    Raw,
    Json(Box<MultiStepper>),
}

#[derive(Debug, Clone)]
enum QwenState {
    HeaderPrefix(usize),
    HeaderName(Vec<u8>),
    HeaderAfterGt(usize),
    SeekParam { tool_idx: usize, seen: SeenParams },
    TagAfterLt { tool_idx: usize, seen: SeenParams },
    ParamOpen { tool_idx: usize, seen: SeenParams, idx: usize },
    FuncClose { tool_idx: usize, seen: SeenParams, idx: usize },
    ParamKey { tool_idx: usize, seen: SeenParams, key: KeyBuf },
    ParamKeyAfterGt { tool_idx: usize, seen: SeenParams, mode: ParamValKind },
    ParamRaw { tool_idx: usize, seen: SeenParams },
    ParamRawMaybeClose { tool_idx: usize, seen: SeenParams, idx: usize },
    ParamJson { tool_idx: usize, seen: SeenParams, stepper: Box<MultiStepper> },
    ParamClose { tool_idx: usize, seen: SeenParams, idx: usize },
    AwaitToolClose,
}

/// Byte-level stepper for the content between Qwen4 `<tool_call>` and `</tool_call>`.
#[derive(Debug, Clone)]
pub(crate) struct QwenBodyStepper {
    tools: Arc<[QwenToolDef]>,
    allowed: Arc<[usize]>,
    state: QwenState,
    undo: Vec<QwenState>,
}

impl QwenBodyStepper {
    pub(crate) fn new(tools: Arc<[QwenToolDef]>, allowed: Arc<[usize]>) -> Self {
        Self {
            tools,
            allowed,
            state: QwenState::HeaderPrefix(0),
            undo: Vec::new(),
        }
    }

    pub(crate) fn scratch_clone(&self) -> Self {
        let state = match &self.state {
            QwenState::ParamJson { tool_idx, seen, stepper } => QwenState::ParamJson {
                tool_idx: *tool_idx,
                seen: seen.clone(),
                stepper: Box::new(stepper.scratch_clone()),
            },
            other => other.clone(),
        };
        Self {
            tools: Arc::clone(&self.tools),
            allowed: Arc::clone(&self.allowed),
            state,
            undo: Vec::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn retained_undo_entries(&self) -> usize {
        self.undo.len()
    }

    #[cfg(test)]
    pub(crate) fn collect_key_node_ptrs(&self, out: &mut Vec<usize>) {
        let collect = |state: &QwenState, out: &mut Vec<usize>| {
            if let QwenState::ParamKey { key, .. } = state {
                key.collect_node_ptrs(out);
            }
        };
        collect(&self.state, out);
        for state in &self.undo {
            collect(state, out);
        }
    }

    pub(crate) fn is_awaiting_close(&self) -> bool {
        matches!(self.state, QwenState::AwaitToolClose)
    }

    pub(crate) fn encode_state(&self, out: &mut Vec<u8>) {
        match &self.state {
            QwenState::HeaderPrefix(i) => { out.push(0); push_u32(out, *i); }
            QwenState::HeaderName(buf) => { out.push(1); push_bytes(out, buf); }
            QwenState::HeaderAfterGt(t) => { out.push(2); push_u32(out, *t); }
            QwenState::SeekParam { tool_idx, seen } => { out.push(3); push_tool_seen(out, *tool_idx, seen); }
            QwenState::TagAfterLt { tool_idx, seen } => { out.push(4); push_tool_seen(out, *tool_idx, seen); }
            QwenState::ParamOpen { tool_idx, seen, idx } => {
                out.push(5); push_tool_seen(out, *tool_idx, seen); push_u32(out, *idx);
            }
            QwenState::FuncClose { tool_idx, seen, idx } => {
                out.push(6); push_tool_seen(out, *tool_idx, seen); push_u32(out, *idx);
            }
            QwenState::ParamKey { tool_idx, seen, key } => {
                out.push(7); push_tool_seen(out, *tool_idx, seen);
                let key_len = key.len();
                push_u32(out, key_len);
                if key_len > MAX_CACHE_KEY_LEN {
                    if out.len() <= MAX_CACHE_KEY_LEN {
                        out.resize(MAX_CACHE_KEY_LEN + 1, 0);
                    }
                } else {
                    key.encode_bytes(out);
                }
            }
            QwenState::ParamKeyAfterGt { tool_idx, seen, mode } => {
                out.push(8); push_tool_seen(out, *tool_idx, seen);
                match mode {
                    ParamValKind::Raw => out.push(0),
                    ParamValKind::Json(st) => { out.push(1); st.encode_state(out); }
                }
            }
            QwenState::ParamRaw { tool_idx, seen } => { out.push(9); push_tool_seen(out, *tool_idx, seen); }
            QwenState::ParamRawMaybeClose { tool_idx, seen, idx } => {
                out.push(10); push_tool_seen(out, *tool_idx, seen); push_u32(out, *idx);
            }
            QwenState::ParamJson { tool_idx, seen, stepper } => {
                out.push(11); push_tool_seen(out, *tool_idx, seen); stepper.encode_state(out);
            }
            QwenState::ParamClose { tool_idx, seen, idx } => {
                out.push(12); push_tool_seen(out, *tool_idx, seen); push_u32(out, *idx);
            }
            QwenState::AwaitToolClose => out.push(13),
        }
    }

    fn can_open_param(&self, tool_idx: usize, seen: &SeenParams) -> bool {
        let p = &self.tools[tool_idx].params;
        p.additional != AdditionalProps::Deny || (0..p.properties.len()).any(|i| !seen.get(i))
    }

    fn can_close_func(&self, tool_idx: usize, seen: &SeenParams) -> bool {
        self.tools[tool_idx].params.required.iter().all(|&i| seen.get(i))
    }

    fn param_val_kind(&self, tool_idx: usize, prop_idx: Option<usize>) -> ParamValKind {
        let params = &self.tools[tool_idx].params;
        let sid = match prop_idx {
            Some(i) => Some(params.properties[i].schema),
            None => match params.additional {
                AdditionalProps::Schema(s) => Some(s),
                AdditionalProps::Any | AdditionalProps::Deny => None,
            },
        };
        let Some(sid) = sid else { return ParamValKind::Raw; };
        if is_raw_string_schema(&params.compiled, sid) {
            ParamValKind::Raw
        } else {
            let sub = Arc::new(CompiledSchema {
                nodes: Arc::clone(&params.compiled.nodes),
                root: sid,
                any_id: params.compiled.any_id,
            });
            ParamValKind::Json(Box::new(MultiStepper::new(sub)))
        }
    }

    fn transition(&self, byte: u8) -> Option<QwenState> {
        match &self.state {
            QwenState::HeaderPrefix(idx) => {
                if FUNC_PREFIX.get(*idx) != Some(&byte) {
                    return None;
                }
                if idx + 1 == FUNC_PREFIX.len() {
                    Some(QwenState::HeaderName(Vec::new()))
                } else {
                    Some(QwenState::HeaderPrefix(idx + 1))
                }
            }
            QwenState::HeaderName(buf) => self.transition_header_name(buf, byte),
            QwenState::HeaderAfterGt(tool_idx) => (byte == b'\n').then(|| QwenState::SeekParam {
                tool_idx: *tool_idx,
                seen: SeenParams::new(self.tools[*tool_idx].params.properties.len()),
            }),
            QwenState::SeekParam { tool_idx, seen } => (byte == b'<').then(|| QwenState::TagAfterLt {
                tool_idx: *tool_idx,
                seen: seen.clone(),
            }),
            QwenState::TagAfterLt { tool_idx, seen } => self.transition_tag(*tool_idx, seen, byte),
            QwenState::ParamOpen { tool_idx, seen, idx } => {
                step_literal(PARAM_TAIL, *idx, byte).map(|next| match next {
                    LitStep::Done => QwenState::ParamKey { tool_idx: *tool_idx, seen: seen.clone(), key: KeyBuf::default() },
                    LitStep::Continue(i) => QwenState::ParamOpen { tool_idx: *tool_idx, seen: seen.clone(), idx: i },
                })
            }
            QwenState::FuncClose { tool_idx, seen, idx } => {
                step_literal(FUNC_CLOSE_TAIL, *idx, byte).map(|next| match next {
                    LitStep::Done => QwenState::AwaitToolClose,
                    LitStep::Continue(i) => QwenState::FuncClose { tool_idx: *tool_idx, seen: seen.clone(), idx: i },
                })
            }
            QwenState::ParamKey { tool_idx, seen, key } => self.transition_param_key(*tool_idx, seen, key, byte),
            QwenState::ParamKeyAfterGt { tool_idx, seen, mode } => (byte == b'\n').then(|| match mode {
                ParamValKind::Raw => QwenState::ParamRaw { tool_idx: *tool_idx, seen: seen.clone() },
                ParamValKind::Json(st) => QwenState::ParamJson {
                    tool_idx: *tool_idx,
                    seen: seen.clone(),
                    stepper: st.clone(),
                },
            }),
            QwenState::ParamRaw { tool_idx, seen } => Some(if byte == b'\n' {
                QwenState::ParamRawMaybeClose { tool_idx: *tool_idx, seen: seen.clone(), idx: 0 }
            } else {
                QwenState::ParamRaw { tool_idx: *tool_idx, seen: seen.clone() }
            }),
            QwenState::ParamRawMaybeClose { tool_idx, seen, idx } => {
                Some(step_raw_maybe_close(*tool_idx, seen, *idx, byte))
            }
            QwenState::ParamJson { tool_idx, seen, stepper } => {
                step_param_json(*tool_idx, seen, stepper, byte)
            }
            QwenState::ParamClose { tool_idx, seen, idx } => {
                step_literal(PARAM_CLOSE_AFTER_NL, *idx, byte).map(|next| match next {
                    LitStep::Done => QwenState::SeekParam { tool_idx: *tool_idx, seen: seen.clone() },
                    LitStep::Continue(i) => QwenState::ParamClose { tool_idx: *tool_idx, seen: seen.clone(), idx: i },
                })
            }
            QwenState::AwaitToolClose => None,
        }
    }

    fn transition_header_name(&self, buf: &[u8], byte: u8) -> Option<QwenState> {
        if byte == b'>' {
            let tool_idx = self.allowed.iter().copied().find(|&ti| self.tools[ti].name == buf)?;
            return Some(QwenState::HeaderAfterGt(tool_idx));
        }
        let mut next = buf.to_vec();
        next.push(byte);
        self.allowed
            .iter()
            .any(|&ti| self.tools[ti].name.starts_with(&next))
            .then_some(QwenState::HeaderName(next))
    }

    fn transition_tag(&self, tool_idx: usize, seen: &SeenParams, byte: u8) -> Option<QwenState> {
        if byte == b'p' && self.can_open_param(tool_idx, seen) {
            Some(QwenState::ParamOpen { tool_idx, seen: seen.clone(), idx: 1 })
        } else if byte == b'/' && self.can_close_func(tool_idx, seen) {
            Some(QwenState::FuncClose { tool_idx, seen: seen.clone(), idx: 1 })
        } else {
            None
        }
    }

    fn transition_param_key(&self, tool_idx: usize, seen: &SeenParams, key: &KeyBuf, byte: u8) -> Option<QwenState> {
        let params = &self.tools[tool_idx].params;
        if byte == b'>' {
            let key_bytes = key.to_vec();
            if key_bytes.is_empty() {
                return None;
            }
            let matched = params.properties.iter().position(|p| p.name.as_bytes() == key_bytes.as_slice());
            let mut next_seen = seen.clone();
            match matched {
                Some(i) if seen.get(i) => return None,
                Some(i) => next_seen.set(i),
                None if params.additional == AdditionalProps::Deny => return None,
                None if seen.has_extra(&key_bytes) => return None,
                None => next_seen.add_extra(&key_bytes),
            }
            let mode = self.param_val_kind(tool_idx, matched);
            return Some(QwenState::ParamKeyAfterGt { tool_idx, seen: next_seen, mode });
        }
        if matches!(byte, b'\n' | b'\r') {
            return None;
        }
        let mut next_key = key.clone();
        next_key.push(byte);
        let ok = params.additional != AdditionalProps::Deny
            || params.properties.iter().enumerate().any(|(i, p)| {
                !seen.get(i) && next_key.strip_prefix(p.name.as_bytes()).is_some()
            });
        ok.then_some(QwenState::ParamKey { tool_idx, seen: seen.clone(), key: next_key })
    }
}

impl ByteStepper for QwenBodyStepper {
    fn checkpoint(&self) -> usize {
        self.undo.len()
    }

    fn rollback(&mut self, checkpoint: usize) {
        if let Some(saved) = self.undo.get(checkpoint).cloned() {
            self.state = saved;
            self.undo.truncate(checkpoint);
        }
    }

    fn step_byte(&mut self, byte: u8) -> StepStatus {
        let Some(next) = self.transition(byte) else {
            return StepStatus::Rejected;
        };
        let prev = std::mem::replace(&mut self.state, next);
        self.undo.push(prev);
        StepStatus::Accepted
    }
}

enum LitStep { Continue(usize), Done }

fn step_literal(expected: &[u8], idx: usize, byte: u8) -> Option<LitStep> {
    if expected.get(idx) != Some(&byte) {
        return None;
    }
    Some(if idx + 1 < expected.len() { LitStep::Continue(idx + 1) } else { LitStep::Done })
}

fn step_raw_maybe_close(tool_idx: usize, seen: &SeenParams, idx: usize, byte: u8) -> QwenState {
    if PARAM_CLOSE_AFTER_NL.get(idx) == Some(&byte) {
        if idx + 1 == PARAM_CLOSE_AFTER_NL.len() {
            QwenState::SeekParam { tool_idx, seen: seen.clone() }
        } else {
            QwenState::ParamRawMaybeClose { tool_idx, seen: seen.clone(), idx: idx + 1 }
        }
    } else if byte == b'\n' {
        QwenState::ParamRawMaybeClose { tool_idx, seen: seen.clone(), idx: 0 }
    } else {
        QwenState::ParamRaw { tool_idx, seen: seen.clone() }
    }
}

fn step_param_json(tool_idx: usize, seen: &SeenParams, stepper: &MultiStepper, byte: u8) -> Option<QwenState> {
    if byte == b'\n' && stepper.is_accepting() {
        return Some(QwenState::ParamClose { tool_idx, seen: seen.clone(), idx: 0 });
    }
    let mut next = stepper.scratch_clone();
    if next.step_byte(byte) != StepStatus::Accepted {
        return None;
    }
    if byte == b'\n' && next.is_accepting() {
        Some(QwenState::ParamClose { tool_idx, seen: seen.clone(), idx: 0 })
    } else {
        Some(QwenState::ParamJson { tool_idx, seen: seen.clone(), stepper: Box::new(next) })
    }
}

/// Qwen4 XML parameter keys cannot contain empty text, CR/LF, or `>`.
pub(crate) fn validate_qwen_param_names(params: &ToolParamSchema) -> Result<(), FsmError> {
    for prop in &params.properties {
        if prop.name.is_empty() || prop.name.contains(['\n', '\r', '>']) {
            return Err(FsmError::InvalidSchema(format!(
                "Qwen4 cannot represent tool parameter name {:?}",
                prop.name
            )));
        }
    }
    Ok(())
}

fn is_raw_string_schema(compiled: &CompiledSchema, sid: usize) -> bool {
    matches!(compiled.nodes[sid], SchemaNode::String | SchemaNode::Any)
}

fn push_u32(out: &mut Vec<u8>, value: usize) {
    out.extend_from_slice(&u32::try_from(value).unwrap_or(u32::MAX).to_le_bytes());
}

fn push_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    push_u32(out, bytes.len());
    out.extend_from_slice(bytes);
}

fn push_tool_seen(out: &mut Vec<u8>, tool_idx: usize, seen: &SeenParams) {
    push_u32(out, tool_idx);
    seen.encode(out);
}
