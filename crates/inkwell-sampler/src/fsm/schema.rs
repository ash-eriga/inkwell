//! Branching JSON Schema stepper and [`JsonSchemaConstraint`].

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use serde_json::Value;

use super::json::ReasoningPreamble;
use super::schema_compile::{compile_schema, CompiledSchema};
use super::schema_state::{Frame, SchemaBranch, StepOutcome};
use super::vocab::{ByteStepper, FsmStateKey, MaskCache, StepStatus, VocabTable, MAX_CACHE_KEY_LEN};
use super::FsmError;
use crate::{TokenBitmask, TokenConstraint};

#[derive(Debug, Clone)]
enum MultiUndo {
    Single(usize),
    Snapshot(Vec<SchemaBranch>),
}

/// Branching byte-level stepper supporting `anyOf` / `oneOf` unions.
#[derive(Debug, Clone)]
pub(crate) struct MultiStepper {
    schema: Arc<CompiledSchema>,
    branches: Vec<SchemaBranch>,
    undo: Vec<MultiUndo>,
}

impl MultiStepper {
    pub(crate) fn new(schema: Arc<CompiledSchema>) -> Self {
        let mut stepper = Self {
            branches: vec![SchemaBranch::new(schema.root)],
            schema,
            undo: Vec::new(),
        };
        stepper.expand_unions();
        stepper
    }

    pub(crate) fn scratch_clone(&self) -> Self {
        Self {
            schema: Arc::clone(&self.schema),
            branches: self.branches.iter().map(SchemaBranch::scratch_clone).collect(),
            undo: Vec::new(),
        }
    }

    pub(crate) fn is_accepting(&self) -> bool {
        self.branches.iter().any(|b| b.is_accepting(&self.schema))
    }

    #[cfg(test)]
    pub(crate) fn retained_json_history_entries(&self) -> usize {
        let live = self.branches.iter().map(SchemaBranch::retained_json_history_entries).sum::<usize>();
        let snapshots = self.undo.iter().map(|undo| match undo {
            MultiUndo::Single(_) => 0,
            MultiUndo::Snapshot(prev) => {
                prev.iter().map(SchemaBranch::retained_json_history_entries).sum::<usize>()
            }
        }).sum::<usize>();
        live + snapshots
    }

    #[cfg(test)]
    pub(crate) fn retained_branch_undo_entries(&self) -> usize {
        let live = self.branches.iter().map(SchemaBranch::retained_undo_entries).sum::<usize>();
        let snapshots = self.undo.iter().map(|undo| match undo {
            MultiUndo::Single(_) => 0,
            MultiUndo::Snapshot(prev) => prev.iter().map(SchemaBranch::retained_undo_entries).sum::<usize>(),
        }).sum::<usize>();
        live + snapshots
    }

    #[cfg(test)]
    pub(crate) fn collect_key_node_ptrs(&self, ptrs: &mut Vec<usize>) {
        for branch in &self.branches {
            branch.collect_key_node_ptrs(ptrs);
        }
        for undo in &self.undo {
            if let MultiUndo::Snapshot(prev) = undo {
                for branch in prev {
                    branch.collect_key_node_ptrs(ptrs);
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn retained_key_bytes(&self) -> usize {
        let mut ptrs = Vec::new();
        self.collect_key_node_ptrs(&mut ptrs);
        ptrs.sort_unstable();
        ptrs.dedup();
        ptrs.len() * super::schema_key::KeyBuf::node_bytes()
    }

    fn live_snapshot(&self) -> Vec<SchemaBranch> {
        self.branches.iter().map(SchemaBranch::scratch_clone).collect()
    }

    pub(crate) fn encode_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&u32::try_from(self.branches.len()).unwrap_or(u32::MAX).to_le_bytes());
        for branch in &self.branches {
            branch.encode(out);
            if out.len() > MAX_CACHE_KEY_LEN {
                return;
            }
        }
    }

    fn expand_unions(&mut self) {
        let mut changed = true;
        while changed {
            changed = false;
            let mut next = Vec::with_capacity(self.branches.len());
            for branch in self.branches.drain(..) {
                if let Some(alts) = branch.needs_union_expand(&self.schema) {
                    changed = true;
                    for alt in alts {
                        let mut child = branch.scratch_clone();
                        child.frames.pop();
                        child.frames.push(Frame::Pending(alt));
                        if !next.contains(&child) {
                            next.push(child);
                        }
                    }
                } else if !next.contains(&branch) {
                    next.push(branch);
                }
            }
            self.branches = next;
        }
    }

    fn step_branch_list(&self, mut work: VecDeque<SchemaBranch>, byte: u8) -> Vec<SchemaBranch> {
        let mut survivors = Vec::new();
        while let Some(mut branch) = work.pop_front() {
            match branch.step_byte_live(&self.schema, byte) {
                StepOutcome::Accepted => {
                    if !survivors.contains(&branch) {
                        survivors.push(branch);
                    }
                }
                StepOutcome::Rejected => {}
                StepOutcome::NeedExpand => {
                    if let Some(alts) = branch.needs_union_expand(&self.schema) {
                        for alt in alts {
                            let mut child = branch.scratch_clone();
                            child.frames.pop();
                            child.frames.push(Frame::Pending(alt));
                            work.push_back(child);
                        }
                    }
                }
            }
        }
        survivors
    }
}

impl ByteStepper for MultiStepper {
    fn checkpoint(&self) -> usize {
        self.undo.len()
    }

    fn rollback(&mut self, checkpoint: usize) {
        while self.undo.len() > checkpoint {
            match self.undo.pop() {
                Some(MultiUndo::Single(b_cp)) => {
                    if let Some(branch) = self.branches.first_mut() {
                        while branch.undo.len() > b_cp {
                            if let Some((frames, done)) = branch.undo.pop() {
                                branch.frames = frames;
                                branch.done = done;
                            }
                        }
                    }
                }
                Some(MultiUndo::Snapshot(prev)) => self.branches = prev,
                None => break,
            }
        }
    }

    fn step_byte(&mut self, byte: u8) -> StepStatus {
        if self.branches.len() == 1 {
            let b_cp = self.branches[0].undo.len();
            let before_frames = self.branches[0].live_frames();
            let before_done = self.branches[0].done;
            match self.branches[0].step_byte(&self.schema, byte) {
                StepOutcome::Accepted => {
                    if self.branches[0].needs_union_expand(&self.schema).is_some() {
                        let mut snap = self.branches[0].clone();
                        snap.undo.truncate(b_cp);
                        snap.frames = before_frames;
                        snap.done = before_done;
                        self.undo.push(MultiUndo::Snapshot(vec![snap]));
                        self.expand_unions();
                    } else {
                        self.undo.push(MultiUndo::Single(b_cp));
                    }
                    return StepStatus::Accepted;
                }
                StepOutcome::Rejected => return StepStatus::Rejected,
                StepOutcome::NeedExpand => {
                    let mut snap = self.branches[0].clone();
                    snap.undo.truncate(b_cp);
                    snap.frames = before_frames;
                    snap.done = before_done;
                    let work = self.branches.drain(..).collect();
                    let survivors = self.step_branch_list(work, byte);
                    return if survivors.is_empty() {
                        self.branches = vec![snap];
                        StepStatus::Rejected
                    } else {
                        self.branches = survivors;
                        self.expand_unions();
                        self.undo.push(MultiUndo::Snapshot(vec![snap]));
                        StepStatus::Accepted
                    };
                }
            }
        }

        let snapshot = self.live_snapshot();
        self.expand_unions();
        let work = self.branches.drain(..).collect();
        let survivors = self.step_branch_list(work, byte);
        if survivors.is_empty() {
            self.branches = snapshot;
            StepStatus::Rejected
        } else {
            self.branches = survivors;
            self.expand_unions();
            self.undo.push(MultiUndo::Snapshot(snapshot));
            StepStatus::Accepted
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SchemaPhase { InReasoning, Body, AfterEos }

#[derive(Debug, Clone, Copy)]
struct SchemaUndo { phase: SchemaPhase, stepper_cp: usize, invalid: bool }

/// [`TokenConstraint`] enforcing a supported JSON Schema subset, with optional
/// `<think>...</think>` reasoning preamble support.
#[derive(Debug)]
pub struct JsonSchemaConstraint {
    vocab: Arc<VocabTable>,
    phase: SchemaPhase,
    stepper: MultiStepper,
    invalid: bool,
    undo: Vec<SchemaUndo>,
    cache: Mutex<MaskCache>,
}

impl JsonSchemaConstraint {
    /// Compile `schema` and construct a constraint over `vocab`.
    ///
    /// # Errors
    ///
    /// Returns [`FsmError`] if `schema` uses an unsupported keyword, contains a
    /// cyclic or external `$ref`, is malformed, or if `preamble` is
    /// [`ReasoningPreamble::Active`] without `think_close` in `vocab`.
    pub fn new(
        vocab: Arc<VocabTable>,
        schema: &Value,
        preamble: ReasoningPreamble,
    ) -> Result<Self, FsmError> {
        let compiled = Arc::new(compile_schema(schema)?);
        let phase = match preamble {
            ReasoningPreamble::Inactive => SchemaPhase::Body,
            ReasoningPreamble::Active => {
                if vocab.special_tokens().think_close.is_none() {
                    return Err(FsmError::MissingSpecialToken("think_close"));
                }
                SchemaPhase::InReasoning
            }
        };
        Ok(Self {
            vocab, phase, stepper: MultiStepper::new(compiled),
            invalid: false, undo: Vec::new(), cache: Mutex::new(MaskCache::default()),
        })
    }

    fn state_key(&self) -> Option<FsmStateKey> {
        let mut bytes = vec![b'S', u8::from(self.stepper.is_accepting())];
        self.stepper.encode_state(&mut bytes);
        (bytes.len() <= MAX_CACHE_KEY_LEN).then(|| FsmStateKey::from_bytes(bytes))
    }

    #[cfg(test)]
    pub(crate) fn retained_json_history_entries(&self) -> usize {
        self.stepper.retained_json_history_entries()
    }

    #[cfg(test)]
    pub(crate) fn retained_branch_undo_entries(&self) -> usize {
        self.stepper.retained_branch_undo_entries()
    }

    #[cfg(test)]
    pub(crate) fn retained_key_bytes(&self) -> usize {
        self.stepper.retained_key_bytes()
    }
}

impl TokenConstraint for JsonSchemaConstraint {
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
            SchemaPhase::InReasoning => { self.vocab.fill_reasoning_mask(mask); true }
            SchemaPhase::AfterEos => false,
            SchemaPhase::Body => {
                if self.invalid {
                    return true;
                }
                let key = self.state_key();
                if let Some(ref k) = key {
                    if let Ok(cache) = self.cache.lock() {
                        if let Some(cached) = cache.get(k) {
                            mask.copy_from(&cached);
                            return true;
                        }
                    }
                }
                let mut scratch = self.stepper.scratch_clone();
                self.vocab.fill_mask_from_stepper(&mut scratch, mask);
                if self.stepper.is_accepting() {
                    self.vocab.allow_eos(mask);
                }
                if let Some(k) = key {
                    if let Ok(mut cache) = self.cache.lock() {
                        cache.insert(k, Arc::new(mask.clone()));
                    }
                }
                true
            }
        }
    }

    fn advance(&mut self, token: u32) {
        self.undo.push(SchemaUndo {
            phase: self.phase, stepper_cp: self.stepper.checkpoint(), invalid: self.invalid,
        });
        let special = self.vocab.special_tokens();
        match self.phase {
            SchemaPhase::InReasoning => {
                if special.think_close == Some(token) {
                    self.phase = SchemaPhase::Body;
                }
            }
            SchemaPhase::AfterEos => {}
            SchemaPhase::Body => {
                if special.is_eos(token) {
                    self.phase = SchemaPhase::AfterEos;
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
        self.phase == SchemaPhase::AfterEos
            || (self.phase == SchemaPhase::Body && !self.invalid && self.stepper.is_accepting())
    }
}
