//! Flat vocabulary table, compact byte trie, and bounded state mask cache.

use std::collections::VecDeque;
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};

use super::FsmError;
use crate::TokenBitmask;

/// Maximum number of cached state bitmasks per constraint.
pub(crate) const MASK_CACHE_CAPACITY: usize = 512;

/// Maximum encoded state key length accepted by mask caches.
pub(crate) const MAX_CACHE_KEY_LEN: usize = 4096;

/// Outcome of feeding one byte into a [`ByteStepper`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StepStatus {
    /// The byte is valid from the current state and the stepper advanced.
    Accepted,
    /// The byte is invalid; the stepper state was left unchanged.
    Rejected,
}

/// Byte-level automaton supporting fast checkpoint/rollback for trie DFS.
pub(crate) trait ByteStepper {
    /// Record the current stepper state for a subsequent [`Self::rollback`].
    fn checkpoint(&self) -> usize;

    /// Restore the stepper state to an earlier [`Self::checkpoint`].
    fn rollback(&mut self, checkpoint: usize);

    /// Try to consume one byte. On [`StepStatus::Rejected`] the state must
    /// remain unchanged.
    fn step_byte(&mut self, byte: u8) -> StepStatus;
}

/// Special and control token identifiers for a vocabulary.
#[derive(Debug, Clone, Default)]
pub struct SpecialTokens {
    /// End-of-sequence token IDs allowed once a constraint completes.
    pub eos: Vec<u32>,
    /// Closing `</think>` control token ID, when present.
    pub think_close: Option<u32>,
    /// Qwen4 `<tool_call>` opening control token ID, when present.
    pub tool_call_open: Option<u32>,
    /// Qwen4 `</tool_call>` closing control token ID, when present.
    pub tool_call_close: Option<u32>,
    /// Inkling `<|message_model|>` control token ID, when present.
    pub inkling_message_model: Option<u32>,
    /// Inkling `<|content_invoke_tool_json|>` control token ID, when present.
    pub inkling_invoke_tool_json: Option<u32>,
    /// Inkling `<|end_message|>` control token ID, when present.
    pub inkling_end_message: Option<u32>,
    /// Additional control token IDs excluded from the regular byte trie.
    pub control_ids: FxHashSet<u32>,
}

impl SpecialTokens {
    /// Return whether `id` is an EOS token.
    #[must_use]
    pub fn is_eos(&self, id: u32) -> bool {
        self.eos.contains(&id)
    }

    /// Return whether `id` is a control or special token excluded from regular
    /// byte-level trie matching.
    #[must_use]
    pub fn is_control(&self, id: u32) -> bool {
        self.control_ids.contains(&id)
            || self.eos.contains(&id)
            || self.think_close == Some(id)
            || self.tool_call_open == Some(id)
            || self.tool_call_close == Some(id)
            || self.inkling_message_model == Some(id)
            || self.inkling_invoke_tool_json == Some(id)
            || self.inkling_end_message == Some(id)
    }

    fn named_ids(&self) -> impl Iterator<Item = (&'static str, u32)> + '_ {
        [
            ("think_close", self.think_close),
            ("tool_call_open", self.tool_call_open),
            ("tool_call_close", self.tool_call_close),
            ("inkling_message_model", self.inkling_message_model),
            ("inkling_invoke_tool_json", self.inkling_invoke_tool_json),
            ("inkling_end_message", self.inkling_end_message),
        ]
        .into_iter()
        .filter_map(|(name, id)| id.map(|value| (name, value)))
    }
}

#[derive(Debug, Clone, Copy)]
struct TrieNode {
    edge_start: u32,
    edge_len: u16,
    tok_start: u32,
    tok_len: u32,
}

#[derive(Debug, Clone, Copy)]
struct DfsFrame {
    node: usize,
    next_edge: usize,
    checkpoint: usize,
}

fn to_usize(value: u32) -> usize {
    usize::try_from(value).expect("32-bit trie index fits usize")
}

fn to_u32(value: usize, label: &str) -> Result<u32, FsmError> {
    u32::try_from(value).map_err(|_| FsmError::InvalidVocab(format!("{label} exceeds u32::MAX")))
}

/// Decoded byte table and compact byte-prefix trie over a vocabulary.
///
/// Mirrors the flat `(bytes, offsets)` layout used by `inkwell-tokenizer` so
/// callers can construct it without per-token string allocations.
#[derive(Debug, Clone)]
pub struct VocabTable {
    vocab_size: usize,
    bytes: Vec<u8>,
    offsets: Vec<u32>,
    special: SpecialTokens,
    nodes: Vec<TrieNode>,
    edges: Vec<(u8, u32)>,
    node_tokens: Vec<u32>,
}

impl VocabTable {
    /// Build a vocabulary table from flat decoded bytes and `vocab_size + 1`
    /// byte offsets.
    ///
    /// # Errors
    ///
    /// Returns [`FsmError::InvalidVocab`] if `offsets` is empty, does not start
    /// at `0`, is not monotonically non-decreasing, points past `bytes`,
    /// overflows `u32`, or if any named special/EOS token ID is out of range.
    pub fn from_flat(
        bytes: Vec<u8>,
        offsets: Vec<u32>,
        special: SpecialTokens,
    ) -> Result<Self, FsmError> {
        let Some(&first) = offsets.first() else {
            return Err(FsmError::InvalidVocab("offsets must not be empty".to_owned()));
        };
        if first != 0 {
            return Err(FsmError::InvalidVocab("offsets[0] must be 0".to_owned()));
        }
        if offsets.windows(2).any(|pair| pair[0] > pair[1]) {
            return Err(FsmError::InvalidVocab(
                "offsets must be monotonically non-decreasing".to_owned(),
            ));
        }
        let end = offsets
            .last()
            .copied()
            .map(to_usize)
            .unwrap_or_default();
        if end > bytes.len() {
            return Err(FsmError::InvalidVocab(format!(
                "last offset {end} exceeds byte buffer length {}",
                bytes.len()
            )));
        }
        let vocab_size = offsets.len() - 1;
        let _ = to_u32(vocab_size, "vocab_size")?;
        for &eos in &special.eos {
            if usize::try_from(eos).unwrap_or(usize::MAX) >= vocab_size {
                return Err(FsmError::InvalidVocab(format!(
                    "eos token id {eos} is out of range for vocab_size {vocab_size}"
                )));
            }
        }
        for (name, id) in special.named_ids() {
            if usize::try_from(id).unwrap_or(usize::MAX) >= vocab_size {
                return Err(FsmError::InvalidVocab(format!(
                    "special token `{name}` id {id} is out of range for vocab_size {vocab_size}"
                )));
            }
        }
        let (nodes, edges, node_tokens) = build_trie(&bytes, &offsets, &special)?;
        Ok(Self {
            vocab_size,
            bytes,
            offsets,
            special,
            nodes,
            edges,
            node_tokens,
        })
    }

    /// Build a vocabulary table from per-token byte slices (convenient for tests).
    ///
    /// # Errors
    ///
    /// Returns [`FsmError::InvalidVocab`] if total bytes or token count exceeds
    /// `u32::MAX`, or if any named special/EOS token ID is out of range.
    pub fn from_slices(slices: &[&[u8]], special: SpecialTokens) -> Result<Self, FsmError> {
        let total: usize = slices.iter().map(|slice| slice.len()).sum();
        let _ = to_u32(total, "total token bytes")?;
        let mut bytes = Vec::with_capacity(total);
        let mut offsets = Vec::with_capacity(slices.len() + 1);
        offsets.push(0);
        for slice in slices {
            bytes.extend_from_slice(slice);
            offsets.push(to_u32(bytes.len(), "byte offset")?);
        }
        Self::from_flat(bytes, offsets, special)
    }

    /// Total number of tokens in this vocabulary.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Flat decoded byte buffer.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Offset table of length `vocab_size + 1`.
    #[must_use]
    pub fn offsets(&self) -> &[u32] {
        &self.offsets
    }

    /// Special and control token metadata.
    #[must_use]
    pub fn special_tokens(&self) -> &SpecialTokens {
        &self.special
    }

    /// Decoded bytes for token `id`, or `None` if `id` is out of range.
    #[must_use]
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        let idx = usize::try_from(id).ok()?;
        let start = to_usize(*self.offsets.get(idx)?);
        let end = to_usize(*self.offsets.get(idx + 1)?);
        self.bytes.get(start..end)
    }

    /// Set every non-control token bit in `mask` whose decoded byte sequence is
    /// accepted by `stepper`, pruning subtrees at the first rejected byte.
    pub(crate) fn fill_mask_from_stepper<S: ByteStepper>(
        &self,
        stepper: &mut S,
        mask: &mut TokenBitmask,
    ) {
        if self.nodes.is_empty() || self.nodes[0].edge_len == 0 {
            return;
        }
        let mut stack = vec![DfsFrame {
            node: 0,
            next_edge: 0,
            checkpoint: stepper.checkpoint(),
        }];
        while let Some(frame) = stack.last_mut() {
            let node = self.nodes[frame.node];
            let edge_idx = frame.next_edge;
            if edge_idx >= usize::from(node.edge_len) {
                let cp = frame.checkpoint;
                stack.pop();
                stepper.rollback(cp);
                continue;
            }
            frame.next_edge = edge_idx + 1;
            let (byte, child_u32) = self.edges[to_usize(node.edge_start) + edge_idx];
            let cp = stepper.checkpoint();
            if stepper.step_byte(byte) == StepStatus::Accepted {
                let child = to_usize(child_u32);
                let child_node = self.nodes[child];
                let tok_start = to_usize(child_node.tok_start);
                let tok_end = tok_start + to_usize(child_node.tok_len);
                for &tok in &self.node_tokens[tok_start..tok_end] {
                    mask.set(tok);
                }
                if child_node.edge_len > 0 {
                    stack.push(DfsFrame {
                        node: child,
                        next_edge: 0,
                        checkpoint: cp,
                    });
                } else {
                    stepper.rollback(cp);
                }
            }
        }
    }

    /// Set all EOS token bits in `mask`.
    pub(crate) fn allow_eos(&self, mask: &mut TokenBitmask) {
        for &id in &self.special.eos {
            mask.set(id);
        }
    }

    /// Allow every non-EOS token (and `think_close` when configured).
    pub(crate) fn fill_reasoning_mask(&self, mask: &mut TokenBitmask) {
        mask.allow_all();
        for &id in &self.special.eos {
            mask.unset(id);
        }
        if let Some(id) = self.special.think_close {
            mask.set(id);
        }
    }
}

type TrieParts = (Vec<TrieNode>, Vec<(u8, u32)>, Vec<u32>);

fn build_trie(
    bytes: &[u8],
    offsets: &[u32],
    special: &SpecialTokens,
) -> Result<TrieParts, FsmError> {
    let mut transitions: FxHashMap<(u32, u8), u32> = FxHashMap::default();
    let mut raw_edges: Vec<Vec<(u8, u32)>> = vec![Vec::new()];
    let mut raw_tokens: Vec<Vec<u32>> = vec![Vec::new()];
    let vocab_size = offsets.len() - 1;

    for idx in 0..vocab_size {
        let id = to_u32(idx, "token id")?;
        if special.is_control(id) {
            continue;
        }
        let slice = &bytes[to_usize(offsets[idx])..to_usize(offsets[idx + 1])];
        if slice.is_empty() {
            continue;
        }
        let mut node = 0_u32;
        for &byte in slice {
            let next = if let Some(&existing) = transitions.get(&(node, byte)) {
                existing
            } else {
                let fresh = to_u32(raw_edges.len(), "trie node count")?;
                raw_edges.push(Vec::new());
                raw_tokens.push(Vec::new());
                transitions.insert((node, byte), fresh);
                raw_edges[to_usize(node)].push((byte, fresh));
                fresh
            };
            node = next;
        }
        raw_tokens[to_usize(node)].push(id);
    }

    let mut nodes = Vec::with_capacity(raw_edges.len());
    let mut edges = Vec::new();
    let mut node_tokens = Vec::new();
    for (mut node_edges, toks) in raw_edges.into_iter().zip(raw_tokens) {
        node_edges.sort_unstable_by_key(|&(byte, _)| byte);
        let edge_start = to_u32(edges.len(), "trie edge offset")?;
        let edge_len = u16::try_from(node_edges.len())
            .map_err(|_| FsmError::InvalidVocab("trie node exceeds 256 byte edges".to_owned()))?;
        edges.extend(node_edges);
        let tok_start = to_u32(node_tokens.len(), "trie token offset")?;
        let tok_len = to_u32(toks.len(), "trie token count")?;
        node_tokens.extend(toks);
        nodes.push(TrieNode {
            edge_start,
            edge_len,
            tok_start,
            tok_len,
        });
    }
    Ok((nodes, edges, node_tokens))
}

/// Exact serialized state key used by [`MaskCache`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FsmStateKey(pub(crate) Box<[u8]>);

impl FsmStateKey {
    /// Construct a key from raw serialized state bytes.
    #[must_use]
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self(bytes.into_boxed_slice())
    }
}

/// Bounded FIFO memoization cache mapping exact FSM state keys to computed
/// [`TokenBitmask`]s.
#[derive(Debug)]
pub struct MaskCache {
    capacity: usize,
    entries: FxHashMap<FsmStateKey, Arc<TokenBitmask>>,
    order: VecDeque<FsmStateKey>,
}

impl Default for MaskCache {
    fn default() -> Self {
        Self::new(MASK_CACHE_CAPACITY)
    }
}

impl MaskCache {
    /// Create a cache that stores at most `capacity` entries.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: FxHashMap::default(),
            order: VecDeque::new(),
        }
    }

    /// Number of currently cached masks.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the cache has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Look up a cached bitmask for `key`.
    #[must_use]
    pub fn get(&self, key: &FsmStateKey) -> Option<Arc<TokenBitmask>> {
        self.entries.get(key).map(Arc::clone)
    }

    /// Insert or replace the mask cached for `key`, evicting the oldest entry
    /// when full.
    pub fn insert(&mut self, key: FsmStateKey, mask: Arc<TokenBitmask>) {
        if self.capacity == 0 {
            return;
        }
        if let Some(existing) = self.entries.get_mut(&key) {
            *existing = mask;
            return;
        }
        if self.entries.len() >= self.capacity {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            }
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, mask);
    }
}
