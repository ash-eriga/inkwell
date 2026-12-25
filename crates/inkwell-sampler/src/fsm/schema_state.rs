//! Single-branch byte-level state machine for compiled JSON Schemas.

use super::json::{is_json_ws, is_simple_escape, JsonStepper, Utf8State};
use super::schema_compile::{AdditionalProps, CompiledSchema, SchemaId, SchemaNode, SchemaProp};
use super::vocab::{ByteStepper, StepStatus};

/// Compact bitset tracking which declared object properties have been seen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PropBits(Vec<u64>);

impl PropBits {
    pub(crate) fn new(len: usize) -> Self {
        Self(vec![0; len.div_ceil(64)])
    }

    pub(crate) fn get(&self, idx: usize) -> bool {
        self.0
            .get(idx / 64)
            .is_some_and(|w| w & (1_u64 << (idx % 64)) != 0)
    }

    pub(crate) fn set(&mut self, idx: usize) {
        if let Some(word) = self.0.get_mut(idx / 64) {
            *word |= 1_u64 << (idx % 64);
        }
    }

    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        let len = u32::try_from(self.0.len()).unwrap_or(u32::MAX);
        out.extend_from_slice(&len.to_le_bytes());
        for word in &self.0 {
            out.extend_from_slice(&word.to_le_bytes());
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NumKind { Integer, Number }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NumState { Start, AfterMinus, Zero, Int, FracStart, Frac, ExpStart, ExpSign, Exp }

impl NumState {
    fn can_finish(self) -> bool {
        matches!(self, Self::Zero | Self::Int | Self::Frac | Self::Exp)
    }

    fn tag(self) -> u8 {
        match self {
            Self::Start => 0, Self::AfterMinus => 1, Self::Zero => 2,
            Self::Int => 3, Self::FracStart => 4, Self::Frac => 5,
            Self::ExpStart => 6, Self::ExpSign => 7, Self::Exp => 8,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StrState { Normal(Utf8State), Escape, Unicode(u8) }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ObjStage {
    Start, NeedKey, InKey(Utf8State), InKeyEscape, InKeyUnicode(u8),
    ExpectColon(SchemaId), ExpectValue(SchemaId), AfterValue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArrStage { Start, ExpectElem, AfterElem }

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Frame {
    Pending(SchemaId),
    Any(JsonStepper),
    Literal { bytes: &'static [u8], idx: usize },
    BoolStart,
    Str(StrState),
    Num { kind: NumKind, state: NumState },
    Enum { schema: SchemaId, buf: Vec<u8> },
    Array { schema: SchemaId, count: usize, stage: ArrStage },
    Object { schema: SchemaId, seen: PropBits, key_buf: Vec<u8>, stage: ObjStage },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StepOutcome { Accepted, Rejected, NeedExpand }

/// One deterministic execution branch of a compiled JSON Schema.
#[derive(Debug, Clone)]
pub(crate) struct SchemaBranch {
    pub(crate) frames: Vec<Frame>,
    pub(crate) done: bool,
    pub(crate) undo: Vec<(Vec<Frame>, bool)>,
}

impl PartialEq for SchemaBranch {
    fn eq(&self, other: &Self) -> bool {
        self.done == other.done && self.frames == other.frames
    }
}

impl Eq for SchemaBranch {}

fn push_u32(out: &mut Vec<u8>, value: usize) {
    out.extend_from_slice(&u32::try_from(value).unwrap_or(u32::MAX).to_le_bytes());
}

impl SchemaBranch {
    pub(crate) fn new(root: SchemaId) -> Self {
        Self { frames: vec![Frame::Pending(root)], done: false, undo: Vec::new() }
    }

    pub(crate) fn scratch_clone(&self) -> Self {
        let frames = self.frames.iter().map(|f| match f {
            Frame::Any(js) => Frame::Any(js.scratch_clone()),
            other => other.clone(),
        }).collect();
        Self { frames, done: self.done, undo: Vec::new() }
    }

    pub(crate) fn is_accepting(&self, schema: &CompiledSchema) -> bool {
        if self.done {
            return true;
        }
        match self.frames.as_slice() {
            [Frame::Num { state, .. }] => state.can_finish(),
            [Frame::Any(js)] => js.is_done() || js.can_finish_number(),
            [Frame::Enum { schema: sid, buf }] => matches!(
                &schema.nodes[*sid],
                SchemaNode::Enum(vs) if vs.iter().any(|v| v.as_slice() == buf.as_slice())
            ),
            _ => false,
        }
    }

    pub(crate) fn needs_union_expand(&self, schema: &CompiledSchema) -> Option<Vec<SchemaId>> {
        if let Some(Frame::Pending(id)) = self.frames.last() {
            if let SchemaNode::Union(alts) = &schema.nodes[*id] {
                return Some(alts.clone());
            }
        }
        None
    }

    pub(crate) fn step_byte(&mut self, schema: &CompiledSchema, byte: u8) -> StepOutcome {
        if self.done {
            return if is_json_ws(byte) { StepOutcome::Accepted } else { StepOutcome::Rejected };
        }
        if self.needs_union_expand(schema).is_some() {
            return StepOutcome::NeedExpand;
        }
        let saved = (self.frames.clone(), self.done);
        let outcome = self.step_inner(schema, byte);
        match outcome {
            StepOutcome::Accepted => {
                self.undo.push(saved);
                StepOutcome::Accepted
            }
            StepOutcome::NeedExpand => StepOutcome::NeedExpand,
            StepOutcome::Rejected => {
                self.frames = saved.0;
                self.done = saved.1;
                StepOutcome::Rejected
            }
        }
    }

    fn step_inner(&mut self, schema: &CompiledSchema, byte: u8) -> StepOutcome {
        let Some(mut frame) = self.frames.pop() else {
            return if is_json_ws(byte) {
                self.done = true;
                StepOutcome::Accepted
            } else {
                StepOutcome::Rejected
            };
        };

        match frame {
            Frame::Pending(id) => self.step_pending(schema, id, byte),
            Frame::Any(ref mut js) => {
                if js.step_byte(byte) == StepStatus::Accepted {
                    if js.is_done() { self.finish_parent_value(); } else { self.frames.push(frame); }
                    StepOutcome::Accepted
                } else if js.can_finish_number() {
                    self.finish_parent_value();
                    self.step_inner(schema, byte)
                } else {
                    StepOutcome::Rejected
                }
            }
            Frame::Literal { bytes, idx } => {
                if bytes.get(idx) != Some(&byte) {
                    return StepOutcome::Rejected;
                }
                if idx + 1 == bytes.len() {
                    self.finish_parent_value();
                } else {
                    self.frames.push(Frame::Literal { bytes, idx: idx + 1 });
                }
                StepOutcome::Accepted
            }
            Frame::BoolStart => match byte {
                b't' => { self.frames.push(Frame::Literal { bytes: b"true", idx: 1 }); StepOutcome::Accepted }
                b'f' => { self.frames.push(Frame::Literal { bytes: b"false", idx: 1 }); StepOutcome::Accepted }
                _ => StepOutcome::Rejected,
            },
            Frame::Str(st) => self.step_str(st, byte),
            Frame::Num { kind, state } => self.step_num(schema, kind, state, byte),
            Frame::Enum { schema: sid, mut buf } => {
                let SchemaNode::Enum(variants) = &schema.nodes[sid] else { return StepOutcome::Rejected; };
                let was_exact = variants.iter().any(|v| v.as_slice() == buf.as_slice());
                buf.push(byte);
                let exact = variants.iter().any(|v| v.as_slice() == buf.as_slice());
                let longer = variants.iter().any(|v| v.len() > buf.len() && v.starts_with(&buf));
                if exact && !longer {
                    self.finish_parent_value();
                    StepOutcome::Accepted
                } else if exact || longer {
                    self.frames.push(Frame::Enum { schema: sid, buf });
                    StepOutcome::Accepted
                } else if was_exact {
                    self.finish_parent_value();
                    self.step_inner(schema, byte)
                } else {
                    StepOutcome::Rejected
                }
            }
            Frame::Array { schema: sid, count, stage } => self.step_array(schema, sid, count, stage, byte),
            Frame::Object { schema: sid, seen, key_buf, stage } => {
                self.step_object(schema, sid, seen, key_buf, stage, byte)
            }
        }
    }

    fn step_pending(&mut self, schema: &CompiledSchema, id: SchemaId, byte: u8) -> StepOutcome {
        if is_json_ws(byte) {
            self.frames.push(Frame::Pending(id));
            return StepOutcome::Accepted;
        }
        match &schema.nodes[id] {
            SchemaNode::Any => { self.frames.push(Frame::Any(JsonStepper::new_value())); self.step_inner(schema, byte) }
            SchemaNode::Null => { self.frames.push(Frame::Literal { bytes: b"null", idx: 0 }); self.step_inner(schema, byte) }
            SchemaNode::Bool => { self.frames.push(Frame::BoolStart); self.step_inner(schema, byte) }
            SchemaNode::Integer => { self.frames.push(Frame::Num { kind: NumKind::Integer, state: NumState::Start }); self.step_inner(schema, byte) }
            SchemaNode::Number => { self.frames.push(Frame::Num { kind: NumKind::Number, state: NumState::Start }); self.step_inner(schema, byte) }
            SchemaNode::String if byte == b'"' => { self.frames.push(Frame::Str(StrState::Normal(Utf8State::GROUND))); StepOutcome::Accepted }
            SchemaNode::Enum(_) => { self.frames.push(Frame::Enum { schema: id, buf: Vec::new() }); self.step_inner(schema, byte) }
            SchemaNode::Array { .. } if byte == b'[' => {
                self.frames.push(Frame::Array { schema: id, count: 0, stage: ArrStage::Start });
                StepOutcome::Accepted
            }
            SchemaNode::Object { properties, .. } if byte == b'{' => {
                self.frames.push(Frame::Object {
                    schema: id, seen: PropBits::new(properties.len()),
                    key_buf: Vec::new(), stage: ObjStage::Start,
                });
                StepOutcome::Accepted
            }
            SchemaNode::Union(_) => { self.frames.push(Frame::Pending(id)); StepOutcome::NeedExpand }
            _ => StepOutcome::Rejected,
        }
    }

    fn finish_parent_value(&mut self) {
        if let Some(parent) = self.frames.last_mut() {
            match parent {
                Frame::Object { stage, .. } => *stage = ObjStage::AfterValue,
                Frame::Array { stage, .. } => *stage = ArrStage::AfterElem,
                _ => {}
            }
        } else {
            self.done = true;
        }
    }

    fn step_str(&mut self, st: StrState, byte: u8) -> StepOutcome {
        let next = match st {
            StrState::Normal(utf8) if utf8.is_ground() && byte == b'"' => {
                self.finish_parent_value();
                return StepOutcome::Accepted;
            }
            StrState::Normal(utf8) if utf8.is_ground() && byte == b'\\' => StrState::Escape,
            StrState::Normal(utf8) if byte >= 0x20 => {
                let Some(next) = utf8.step(byte) else { return StepOutcome::Rejected; };
                StrState::Normal(next)
            }
            StrState::Escape if is_simple_escape(byte) => StrState::Normal(Utf8State::GROUND),
            StrState::Escape if byte == b'u' => StrState::Unicode(4),
            StrState::Unicode(rem) if byte.is_ascii_hexdigit() => {
                if rem <= 1 { StrState::Normal(Utf8State::GROUND) } else { StrState::Unicode(rem - 1) }
            }
            _ => return StepOutcome::Rejected,
        };
        self.frames.push(Frame::Str(next));
        StepOutcome::Accepted
    }

    fn step_num(&mut self, schema: &CompiledSchema, kind: NumKind, state: NumState, byte: u8) -> StepOutcome {
        let frac = kind == NumKind::Number;
        let next = match state {
            NumState::Start => match byte { b'-' => Some(NumState::AfterMinus), b'0' => Some(NumState::Zero), b'1'..=b'9' => Some(NumState::Int), _ => None },
            NumState::AfterMinus => match byte { b'0' => Some(NumState::Zero), b'1'..=b'9' => Some(NumState::Int), _ => None },
            NumState::Zero => match byte {
                b'.' if frac => Some(NumState::FracStart),
                b'e' | b'E' if frac => Some(NumState::ExpStart),
                b'0'..=b'9' => None,
                _ => { self.finish_parent_value(); return self.step_inner(schema, byte); }
            },
            NumState::Int => match byte {
                b'0'..=b'9' => Some(NumState::Int),
                b'.' if frac => Some(NumState::FracStart),
                b'e' | b'E' if frac => Some(NumState::ExpStart),
                _ => { self.finish_parent_value(); return self.step_inner(schema, byte); }
            },
            NumState::FracStart => byte.is_ascii_digit().then_some(NumState::Frac),
            NumState::Frac => match byte {
                b'0'..=b'9' => Some(NumState::Frac),
                b'e' | b'E' => Some(NumState::ExpStart),
                _ => { self.finish_parent_value(); return self.step_inner(schema, byte); }
            },
            NumState::ExpStart => match byte { b'+' | b'-' => Some(NumState::ExpSign), b'0'..=b'9' => Some(NumState::Exp), _ => None },
            NumState::ExpSign => byte.is_ascii_digit().then_some(NumState::Exp),
            NumState::Exp if byte.is_ascii_digit() => Some(NumState::Exp),
            NumState::Exp => { self.finish_parent_value(); return self.step_inner(schema, byte); }
        };
        if let Some(st) = next {
            self.frames.push(Frame::Num { kind, state: st });
            StepOutcome::Accepted
        } else {
            StepOutcome::Rejected
        }
    }

    fn step_array(&mut self, schema: &CompiledSchema, sid: SchemaId, count: usize, stage: ArrStage, byte: u8) -> StepOutcome {
        let SchemaNode::Array { items, min_items, max_items } = schema.nodes[sid] else {
            return StepOutcome::Rejected;
        };
        if is_json_ws(byte) {
            self.frames.push(Frame::Array { schema: sid, count, stage });
            return StepOutcome::Accepted;
        }
        match stage {
            ArrStage::Start | ArrStage::AfterElem if byte == b']' && count >= min_items => {
                self.finish_parent_value();
                StepOutcome::Accepted
            }
            ArrStage::Start | ArrStage::ExpectElem if max_items.is_none_or(|m| count < m) => {
                self.frames.push(Frame::Array { schema: sid, count: count + 1, stage: ArrStage::AfterElem });
                self.frames.push(Frame::Pending(items));
                self.step_inner(schema, byte)
            }
            ArrStage::AfterElem if byte == b',' && max_items.is_none_or(|m| count < m) => {
                self.frames.push(Frame::Array { schema: sid, count, stage: ArrStage::ExpectElem });
                StepOutcome::Accepted
            }
            _ => StepOutcome::Rejected,
        }
    }

    fn step_object(
        &mut self,
        schema: &CompiledSchema,
        sid: SchemaId,
        mut seen: PropBits,
        mut key_buf: Vec<u8>,
        stage: ObjStage,
        byte: u8,
    ) -> StepOutcome {
        let SchemaNode::Object { properties, required, additional } = &schema.nodes[sid] else {
            return StepOutcome::Rejected;
        };
        let can_open = *additional != AdditionalProps::Deny || (0..properties.len()).any(|i| !seen.get(i));
        let all_req = required.iter().all(|&i| seen.get(i));
        match stage {
            ObjStage::Start | ObjStage::AfterValue | ObjStage::NeedKey | ObjStage::ExpectColon(_)
                if is_json_ws(byte) =>
            {
                self.frames.push(Frame::Object { schema: sid, seen, key_buf, stage });
                StepOutcome::Accepted
            }
            ObjStage::Start | ObjStage::AfterValue if byte == b'}' && all_req => {
                self.finish_parent_value();
                StepOutcome::Accepted
            }
            ObjStage::Start | ObjStage::NeedKey if byte == b'"' && can_open => {
                key_buf.clear();
                self.frames.push(Frame::Object { schema: sid, seen, key_buf, stage: ObjStage::InKey(Utf8State::GROUND) });
                StepOutcome::Accepted
            }
            ObjStage::AfterValue if byte == b',' && can_open => {
                self.frames.push(Frame::Object { schema: sid, seen, key_buf, stage: ObjStage::NeedKey });
                StepOutcome::Accepted
            }
            ObjStage::InKey(utf8) if utf8.is_ground() && byte == b'"' => {
                let matched = properties.iter().position(|p| p.encoded_key.as_slice() == key_buf.as_slice());
                let next_schema = match matched {
                    Some(idx) if seen.get(idx) => return StepOutcome::Rejected,
                    Some(idx) => { seen.set(idx); properties[idx].schema }
                    None => match *additional {
                        AdditionalProps::Deny => return StepOutcome::Rejected,
                        AdditionalProps::Any => schema.any_id,
                        AdditionalProps::Schema(sub) => sub,
                    },
                };
                key_buf.clear();
                self.frames.push(Frame::Object { schema: sid, seen, key_buf, stage: ObjStage::ExpectColon(next_schema) });
                StepOutcome::Accepted
            }
            ObjStage::InKey(utf8) if utf8.is_ground() && byte == b'\\' => self.push_key_byte(properties, sid, seen, key_buf, byte, *additional, ObjStage::InKeyEscape),
            ObjStage::InKey(utf8) if byte >= 0x20 => {
                let Some(next) = utf8.step(byte) else { return StepOutcome::Rejected; };
                self.push_key_byte(properties, sid, seen, key_buf, byte, *additional, ObjStage::InKey(next))
            }
            ObjStage::InKeyEscape if is_simple_escape(byte) => self.push_key_byte(properties, sid, seen, key_buf, byte, *additional, ObjStage::InKey(Utf8State::GROUND)),
            ObjStage::InKeyEscape if byte == b'u' => self.push_key_byte(properties, sid, seen, key_buf, byte, *additional, ObjStage::InKeyUnicode(4)),
            ObjStage::InKeyUnicode(rem) if byte.is_ascii_hexdigit() => {
                let next = if rem <= 1 {
                    ObjStage::InKey(Utf8State::GROUND)
                } else {
                    ObjStage::InKeyUnicode(rem - 1)
                };
                self.push_key_byte(properties, sid, seen, key_buf, byte, *additional, next)
            }
            ObjStage::ExpectColon(vs) if byte == b':' => {
                self.frames.push(Frame::Object { schema: sid, seen, key_buf, stage: ObjStage::ExpectValue(vs) });
                self.frames.push(Frame::Pending(vs));
                StepOutcome::Accepted
            }
            ObjStage::ExpectValue(vs) => {
                self.frames.push(Frame::Object { schema: sid, seen, key_buf, stage });
                self.frames.push(Frame::Pending(vs));
                self.step_inner(schema, byte)
            }
            _ => StepOutcome::Rejected,
        }
    }

    #[expect(clippy::too_many_arguments, reason = "internal state transition avoids temporary bundle")]
    fn push_key_byte(
        &mut self,
        properties: &[SchemaProp],
        sid: SchemaId,
        seen: PropBits,
        mut key_buf: Vec<u8>,
        byte: u8,
        additional: AdditionalProps,
        next_stage: ObjStage,
    ) -> StepOutcome {
        key_buf.push(byte);
        let ok = additional != AdditionalProps::Deny
            || properties.iter().enumerate().any(|(i, p)| !seen.get(i) && p.encoded_key.starts_with(&key_buf));
        if !ok {
            return StepOutcome::Rejected;
        }
        self.frames.push(Frame::Object { schema: sid, seen, key_buf, stage: next_stage });
        StepOutcome::Accepted
    }

    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        out.push(u8::from(self.done));
        push_u32(out, self.frames.len());
        for frame in &self.frames {
            match frame {
                Frame::Pending(id) => { out.push(0); push_u32(out, *id); }
                Frame::Any(js) => { out.push(1); js.encode_state(out); }
                Frame::Literal { bytes, idx } => { out.push(2); out.push(bytes[0]); push_u32(out, *idx); }
                Frame::BoolStart => out.push(3),
                Frame::Str(st) => {
                    out.push(4);
                    match st {
                        StrState::Normal(utf8) => { out.push(0); out.push(utf8.to_byte()); }
                        StrState::Escape => out.push(1),
                        StrState::Unicode(r) => { out.push(2); out.push(*r); }
                    }
                }
                Frame::Num { kind, state } => { out.extend_from_slice(&[5, u8::from(*kind == NumKind::Number), state.tag()]); }
                Frame::Enum { schema, buf } => { out.push(6); push_u32(out, *schema); push_u32(out, buf.len()); out.extend_from_slice(buf); }
                Frame::Array { schema, count, stage } => {
                    out.push(7); push_u32(out, *schema); push_u32(out, *count);
                    out.push(match stage { ArrStage::Start => 0, ArrStage::ExpectElem => 1, ArrStage::AfterElem => 2 });
                }
                Frame::Object { schema, seen, key_buf, stage } => {
                    out.push(8); push_u32(out, *schema); seen.encode(out);
                    push_u32(out, key_buf.len()); out.extend_from_slice(key_buf);
                    match stage {
                        ObjStage::Start => out.push(0),
                        ObjStage::NeedKey => out.push(1),
                        ObjStage::InKey(utf8) => { out.push(2); out.push(utf8.to_byte()); }
                        ObjStage::InKeyEscape => out.push(3),
                        ObjStage::InKeyUnicode(r) => { out.push(4); out.push(*r); }
                        ObjStage::ExpectColon(id) => { out.push(5); push_u32(out, *id); }
                        ObjStage::ExpectValue(id) => { out.push(6); push_u32(out, *id); }
                        ObjStage::AfterValue => out.push(7),
                    }
                }
            }
        }
    }
}
