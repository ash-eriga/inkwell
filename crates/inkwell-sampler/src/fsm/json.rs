//! Byte-level RFC 8259 JSON stepper and [`JsonObjectConstraint`].

use std::sync::{Arc, Mutex};

use super::vocab::{ByteStepper, FsmStateKey, MaskCache, StepStatus, VocabTable};
use super::FsmError;
use crate::{TokenBitmask, TokenConstraint};

/// Whether the prompt ended inside an open `<think>` reasoning block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReasoningPreamble {
    /// No open reasoning block; grammar constraints apply immediately.
    #[default]
    Inactive,
    /// Inside an open reasoning block; allow all non-EOS tokens until the
    /// closing control token (`think_close`) is emitted.
    Active,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StrTarget { Key, Value }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LiteralKind { True, False, Null }

impl LiteralKind {
    fn bytes(self) -> &'static [u8] {
        match self { Self::True => b"true", Self::False => b"false", Self::Null => b"null" }
    }
    fn tag(self) -> u8 {
        match self { Self::True => 1, Self::False => 2, Self::Null => 3 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Container { Object, Array }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonMode {
    ExpectObjectStart, ExpectValue,
    ObjStart, ObjKey, ObjColon, ObjAfterValue,
    ArrStart, ArrAfterValue,
    StrNormal(StrTarget), StrEscape(StrTarget), StrUnicode { target: StrTarget, rem: u8 },
    NumAfterMinus, NumZero, NumInt, NumFracStart, NumFrac, NumExpStart, NumExpSign, NumExp,
    Literal { kind: LiteralKind, idx: u8 },
    Done,
}

#[derive(Debug, Clone, Copy)]
enum StackOp { None, Pushed, Popped(Container) }

#[derive(Debug, Clone, Copy)]
struct JsonUndo { prev_mode: JsonMode, stack_op: StackOp }

/// Return whether `byte` is RFC 8259 JSON whitespace.
#[must_use]
pub(crate) fn is_json_ws(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\r' | b'\n')
}

/// Return whether `byte` is a valid single-character JSON escape after `\`.
#[must_use]
pub(crate) fn is_simple_escape(byte: u8) -> bool {
    matches!(byte, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't')
}

/// Deterministic pushdown byte-level RFC 8259 JSON stepper with O(1) undo.
#[derive(Debug, Clone)]
pub(crate) struct JsonStepper {
    mode: JsonMode,
    stack: Vec<Container>,
    history: Vec<JsonUndo>,
}

impl PartialEq for JsonStepper {
    fn eq(&self, other: &Self) -> bool {
        self.mode == other.mode && self.stack == other.stack
    }
}

impl Eq for JsonStepper {}

impl JsonStepper {
    /// Stepper requiring a root JSON object `{ ... }`.
    pub(crate) fn new_object() -> Self {
        Self { mode: JsonMode::ExpectObjectStart, stack: Vec::new(), history: Vec::new() }
    }

    /// Stepper accepting any root RFC 8259 JSON value.
    pub(crate) fn new_value() -> Self {
        Self { mode: JsonMode::ExpectValue, stack: Vec::new(), history: Vec::new() }
    }

    /// Clone only the live state (without undo history) for mask computation.
    pub(crate) fn scratch_clone(&self) -> Self {
        Self { mode: self.mode, stack: self.stack.clone(), history: Vec::new() }
    }

    /// Whether the root JSON value has fully closed.
    pub(crate) fn is_done(&self) -> bool {
        self.mode == JsonMode::Done
    }

    /// Whether the root value is a complete number awaiting a delimiter or EOF.
    pub(crate) fn can_finish_number(&self) -> bool {
        self.stack.is_empty()
            && matches!(self.mode, JsonMode::NumZero | JsonMode::NumInt | JsonMode::NumFrac | JsonMode::NumExp)
    }

    /// Encode the exact live state into `out` for cache lookup.
    pub(crate) fn encode_state(&self, out: &mut Vec<u8>) {
        match self.mode {
            JsonMode::ExpectObjectStart => out.push(0),
            JsonMode::ExpectValue => out.push(1),
            JsonMode::ObjStart => out.push(2),
            JsonMode::ObjKey => out.push(3),
            JsonMode::ObjColon => out.push(4),
            JsonMode::ObjAfterValue => out.push(5),
            JsonMode::ArrStart => out.push(6),
            JsonMode::ArrAfterValue => out.push(7),
            JsonMode::StrNormal(t) => out.extend_from_slice(&[8, u8::from(t == StrTarget::Key)]),
            JsonMode::StrEscape(t) => out.extend_from_slice(&[9, u8::from(t == StrTarget::Key)]),
            JsonMode::StrUnicode { target, rem } => {
                out.extend_from_slice(&[10, u8::from(target == StrTarget::Key), rem]);
            }
            JsonMode::NumAfterMinus => out.push(11),
            JsonMode::NumZero => out.push(12),
            JsonMode::NumInt => out.push(13),
            JsonMode::NumFracStart => out.push(14),
            JsonMode::NumFrac => out.push(15),
            JsonMode::NumExpStart => out.push(16),
            JsonMode::NumExpSign => out.push(17),
            JsonMode::NumExp => out.push(18),
            JsonMode::Literal { kind, idx } => out.extend_from_slice(&[19, kind.tag(), idx]),
            JsonMode::Done => out.push(20),
        }
        out.extend_from_slice(&u32::try_from(self.stack.len()).unwrap_or(u32::MAX).to_le_bytes());
        for &entry in &self.stack {
            out.push(u8::from(entry == Container::Object));
        }
    }

    fn finish_value_mode(&self) -> JsonMode {
        match self.stack.last() {
            Some(Container::Object) => JsonMode::ObjAfterValue,
            Some(Container::Array) => JsonMode::ArrAfterValue,
            None => JsonMode::Done,
        }
    }

    fn apply_non_number(&mut self, mode: JsonMode, byte: u8) -> Option<(JsonMode, StackOp)> {
        match mode {
            JsonMode::ExpectObjectStart | JsonMode::ObjStart | JsonMode::ObjKey
            | JsonMode::ObjColon | JsonMode::ObjAfterValue if is_json_ws(byte) => {
                Some((mode, StackOp::None))
            }
            JsonMode::ExpectObjectStart if byte == b'{' => {
                self.stack.push(Container::Object);
                Some((JsonMode::ObjStart, StackOp::Pushed))
            }
            JsonMode::ExpectValue => self.start_value(byte, JsonMode::ExpectValue),
            JsonMode::ObjStart | JsonMode::ObjKey if byte == b'"' => {
                Some((JsonMode::StrNormal(StrTarget::Key), StackOp::None))
            }
            JsonMode::ObjStart | JsonMode::ObjAfterValue if byte == b'}' => {
                let popped = self.stack.pop()?;
                Some((self.finish_value_mode(), StackOp::Popped(popped)))
            }
            JsonMode::ObjColon if byte == b':' => Some((JsonMode::ExpectValue, StackOp::None)),
            JsonMode::ObjAfterValue if byte == b',' => Some((JsonMode::ObjKey, StackOp::None)),
            JsonMode::ArrStart | JsonMode::ArrAfterValue if byte == b']' => {
                let popped = self.stack.pop()?;
                Some((self.finish_value_mode(), StackOp::Popped(popped)))
            }
            JsonMode::ArrStart => self.start_value(byte, JsonMode::ArrStart),
            JsonMode::ArrAfterValue if is_json_ws(byte) => Some((mode, StackOp::None)),
            JsonMode::ArrAfterValue if byte == b',' => Some((JsonMode::ExpectValue, StackOp::None)),
            JsonMode::StrNormal(t) => Some((self.step_str_normal(t, byte)?, StackOp::None)),
            JsonMode::StrEscape(t) if is_simple_escape(byte) => Some((JsonMode::StrNormal(t), StackOp::None)),
            JsonMode::StrEscape(t) if byte == b'u' => Some((JsonMode::StrUnicode { target: t, rem: 4 }, StackOp::None)),
            JsonMode::StrUnicode { target, rem } if byte.is_ascii_hexdigit() => {
                let next = if rem <= 1 { JsonMode::StrNormal(target) } else { JsonMode::StrUnicode { target, rem: rem - 1 } };
                Some((next, StackOp::None))
            }
            JsonMode::Literal { kind, idx } => {
                let bytes = kind.bytes();
                let pos = usize::from(idx);
                if bytes.get(pos) != Some(&byte) {
                    return None;
                }
                let next = if pos + 1 == bytes.len() { self.finish_value_mode() } else { JsonMode::Literal { kind, idx: idx + 1 } };
                Some((next, StackOp::None))
            }
            JsonMode::Done if is_json_ws(byte) => Some((JsonMode::Done, StackOp::None)),
            _ => None,
        }
    }

    fn start_value(&mut self, byte: u8, ws_mode: JsonMode) -> Option<(JsonMode, StackOp)> {
        if is_json_ws(byte) {
            return Some((ws_mode, StackOp::None));
        }
        match byte {
            b'{' => { self.stack.push(Container::Object); Some((JsonMode::ObjStart, StackOp::Pushed)) }
            b'[' => { self.stack.push(Container::Array); Some((JsonMode::ArrStart, StackOp::Pushed)) }
            b'"' => Some((JsonMode::StrNormal(StrTarget::Value), StackOp::None)),
            b'-' => Some((JsonMode::NumAfterMinus, StackOp::None)),
            b'0' => Some((JsonMode::NumZero, StackOp::None)),
            b'1'..=b'9' => Some((JsonMode::NumInt, StackOp::None)),
            b't' => Some((JsonMode::Literal { kind: LiteralKind::True, idx: 1 }, StackOp::None)),
            b'f' => Some((JsonMode::Literal { kind: LiteralKind::False, idx: 1 }, StackOp::None)),
            b'n' => Some((JsonMode::Literal { kind: LiteralKind::Null, idx: 1 }, StackOp::None)),
            _ => None,
        }
    }

    fn step_str_normal(&self, target: StrTarget, byte: u8) -> Option<JsonMode> {
        if byte == b'"' {
            Some(match target { StrTarget::Key => JsonMode::ObjColon, StrTarget::Value => self.finish_value_mode() })
        } else if byte == b'\\' {
            Some(JsonMode::StrEscape(target))
        } else if byte < 0x20 {
            None
        } else {
            Some(JsonMode::StrNormal(target))
        }
    }
}

impl ByteStepper for JsonStepper {
    fn checkpoint(&self) -> usize {
        self.history.len()
    }

    fn rollback(&mut self, checkpoint: usize) {
        while self.history.len() > checkpoint {
            if let Some(undo) = self.history.pop() {
                self.mode = undo.prev_mode;
                match undo.stack_op {
                    StackOp::None => {}
                    StackOp::Pushed => { self.stack.pop(); }
                    StackOp::Popped(c) => { self.stack.push(c); }
                }
            }
        }
    }

    fn step_byte(&mut self, byte: u8) -> StepStatus {
        let prev_mode = self.mode;
        let result = match prev_mode {
            JsonMode::NumAfterMinus => match byte {
                b'0' => Some((JsonMode::NumZero, StackOp::None)),
                b'1'..=b'9' => Some((JsonMode::NumInt, StackOp::None)),
                _ => None,
            },
            JsonMode::NumZero => match byte {
                b'.' => Some((JsonMode::NumFracStart, StackOp::None)),
                b'e' | b'E' => Some((JsonMode::NumExpStart, StackOp::None)),
                b'0'..=b'9' => None,
                _ => self.apply_non_number(self.finish_value_mode(), byte),
            },
            JsonMode::NumInt => match byte {
                b'0'..=b'9' => Some((JsonMode::NumInt, StackOp::None)),
                b'.' => Some((JsonMode::NumFracStart, StackOp::None)),
                b'e' | b'E' => Some((JsonMode::NumExpStart, StackOp::None)),
                _ => self.apply_non_number(self.finish_value_mode(), byte),
            },
            JsonMode::NumFracStart => byte.is_ascii_digit().then_some((JsonMode::NumFrac, StackOp::None)),
            JsonMode::NumFrac => match byte {
                b'0'..=b'9' => Some((JsonMode::NumFrac, StackOp::None)),
                b'e' | b'E' => Some((JsonMode::NumExpStart, StackOp::None)),
                _ => self.apply_non_number(self.finish_value_mode(), byte),
            },
            JsonMode::NumExpStart => match byte {
                b'+' | b'-' => Some((JsonMode::NumExpSign, StackOp::None)),
                b'0'..=b'9' => Some((JsonMode::NumExp, StackOp::None)),
                _ => None,
            },
            JsonMode::NumExpSign | JsonMode::NumExp if byte.is_ascii_digit() => {
                Some((JsonMode::NumExp, StackOp::None))
            }
            JsonMode::NumExp => self.apply_non_number(self.finish_value_mode(), byte),
            other => self.apply_non_number(other, byte),
        };
        if let Some((next_mode, stack_op)) = result {
            self.history.push(JsonUndo { prev_mode, stack_op });
            self.mode = next_mode;
            StepStatus::Accepted
        } else {
            StepStatus::Rejected
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonPhase { InReasoning, JsonBody, AfterEos }

#[derive(Debug, Clone, Copy)]
struct ConstraintUndo { phase: JsonPhase, stepper_cp: usize, invalid: bool }

/// [`TokenConstraint`] enforcing a valid RFC 8259 JSON object (`{ ... }`), with
/// optional `<think>...</think>` reasoning preamble support.
#[derive(Debug)]
pub struct JsonObjectConstraint {
    vocab: Arc<VocabTable>,
    phase: JsonPhase,
    stepper: JsonStepper,
    invalid: bool,
    undo: Vec<ConstraintUndo>,
    cache: Mutex<MaskCache>,
}

impl JsonObjectConstraint {
    /// Construct a JSON object constraint over `vocab`.
    ///
    /// # Errors
    ///
    /// Returns [`FsmError::MissingSpecialToken`] if `preamble` is
    /// [`ReasoningPreamble::Active`] and `vocab.special_tokens().think_close`
    /// is `None`.
    pub fn new(vocab: Arc<VocabTable>, preamble: ReasoningPreamble) -> Result<Self, FsmError> {
        let phase = match preamble {
            ReasoningPreamble::Inactive => JsonPhase::JsonBody,
            ReasoningPreamble::Active => {
                if vocab.special_tokens().think_close.is_none() {
                    return Err(FsmError::MissingSpecialToken("think_close"));
                }
                JsonPhase::InReasoning
            }
        };
        Ok(Self {
            vocab, phase, stepper: JsonStepper::new_object(),
            invalid: false, undo: Vec::new(), cache: Mutex::new(MaskCache::default()),
        })
    }

    fn state_key(&self) -> FsmStateKey {
        let mut bytes = vec![b'O', u8::from(self.stepper.is_done())];
        self.stepper.encode_state(&mut bytes);
        FsmStateKey::from_bytes(bytes)
    }
}

impl TokenConstraint for JsonObjectConstraint {
    fn checkpoint(&self) -> usize {
        self.undo.len()
    }

    fn rollback(&mut self, checkpoint: usize) {
        if let Some(&saved) = self.undo.get(checkpoint) {
            self.phase = saved.phase;
            self.stepper.rollback(saved.stepper_cp);
            self.invalid = saved.invalid;
            self.undo.truncate(checkpoint);
        }
    }

    fn fill_mask(&self, mask: &mut TokenBitmask) -> bool {
        match self.phase {
            JsonPhase::InReasoning => { self.vocab.fill_reasoning_mask(mask); true }
            JsonPhase::AfterEos => false,
            JsonPhase::JsonBody => {
                if self.invalid {
                    return true;
                }
                let key = self.state_key();
                if let Ok(cache) = self.cache.lock() {
                    if let Some(cached) = cache.get(&key) {
                        mask.copy_from(&cached);
                        return true;
                    }
                }
                let mut scratch = self.stepper.scratch_clone();
                self.vocab.fill_mask_from_stepper(&mut scratch, mask);
                if self.stepper.is_done() {
                    self.vocab.allow_eos(mask);
                }
                if let Ok(mut cache) = self.cache.lock() {
                    cache.insert(key, Arc::new(mask.clone()));
                }
                true
            }
        }
    }

    fn advance(&mut self, token: u32) {
        self.undo.push(ConstraintUndo {
            phase: self.phase, stepper_cp: self.stepper.checkpoint(), invalid: self.invalid,
        });
        let special = self.vocab.special_tokens();
        match self.phase {
            JsonPhase::InReasoning => {
                if special.think_close == Some(token) {
                    self.phase = JsonPhase::JsonBody;
                }
            }
            JsonPhase::AfterEos => {}
            JsonPhase::JsonBody => {
                if special.is_eos(token) {
                    self.phase = JsonPhase::AfterEos;
                    return;
                }
                if special.is_control(token) {
                    self.invalid = true;
                    return;
                }
                let Some(bytes) = self.vocab.token_bytes(token) else {
                    self.invalid = true;
                    return;
                };
                for &byte in bytes {
                    if self.stepper.step_byte(byte) == StepStatus::Rejected {
                        self.invalid = true;
                        break;
                    }
                }
            }
        }
    }

    fn is_complete(&self) -> bool {
        self.phase == JsonPhase::AfterEos
            || (self.phase == JsonPhase::JsonBody && !self.invalid && self.stepper.is_done())
    }
}
