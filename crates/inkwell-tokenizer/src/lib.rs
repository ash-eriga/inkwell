//! Byte-level BPE tokenizer for Inkwell V0.2: HF `tokenizer.json` (Qwen4)
//! and GGUF-derived tables (Inkling) over a flat `FxHashMap` merge index and
//! the hand-written pre-tokenizers of [`pretok`] (no regex engine).

mod pretok;
mod unicode;
mod encode;
mod load;

use rustc_hash::FxHashMap;
use inkwell_core::Error;
pub use pretok::PreTok;

#[derive(Debug, Default)]
struct Vocab {
    tokens: Vec<Box<str>>,
    ids: FxHashMap<Box<str>, u32>,
}

impl Vocab {
    fn build(tokens: impl IntoIterator<Item = Box<str>>) -> Result<Self, Error> {
        let mut vocab = Self::default();
        for tok in tokens {
            let id = u32::try_from(vocab.tokens.len())
                .map_err(|_| Error::Invalid("vocabulary exceeds u32 ids".to_owned()))?;
            vocab.ids.insert(tok.clone(), id);
            vocab.tokens.push(tok);
        }
        Ok(vocab)
    }

    fn find(&self, s: &str) -> Option<u32> {
        self.ids.get(s).copied()
    }

/// Token id of `a` followed by `b` (build-time only, so the `format!`  allocation is fine).
    fn find_concat(&self, a: &str, b: &str) -> Option<u32> {
        self.find(&format!("{a}{b}"))
    }
}

/// The byte-level BPE tokenizer for one model family.
#[derive(Debug)]
pub struct Tokenizer {
    vocab: Vocab,
    /// `(left << 32 | right) -> (rank << 32 | merged)` per adjacent pair.
    merges: FxHashMap<u64, u64>,
    byte_token: [u32; 256],
    direct_ids: Vec<bool>,
    /// Flat decoded bytes per token (`decoded_idx[id] .. [id+1]`), so a
    /// decode is one bounds check and one memcpy per token.
    decoded_bytes: Vec<u8>,
    /// Offset table into `decoded_bytes`, `n_tokens + 1` entries.
    decoded_idx: Vec<usize>,
    pretok: PreTok,
    /// special tokens, longest first
    specials: Vec<u32>,
    /// first byte -> indices into `specials` that start with it
    special_first: FxHashMap<u8, Vec<u32>>,
    eos: Option<u32>,
}

fn control_mask(ids: impl Iterator<Item = u32>, limit: usize) -> Vec<u32> {
    let mut bits = vec![0; limit.div_ceil(32)];
    for id in ids.map(|id| id as usize).filter(|&id| id < limit) {
        bits[id / 32] |= 1 << (id % 32);
    }
    bits
}

impl Tokenizer {
    /// Pack special and EOS IDs below the valid logit vocabulary limit.
    #[must_use]
    pub fn control_token_mask(&self, limit: usize) -> Vec<u32> {
        control_mask(self.specials.iter().copied().chain(self.eos), limit)
    }
    /// Vocabulary size (ids are `0..vocab_size`).
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.tokens.len()
    }

    /// End-of-sequence id, when one was configured and is in vocabulary.
    #[must_use]
    pub fn eos_id(&self) -> Option<u32> {
        self.eos
    }

    /// Token string by id.
    #[must_use]
    pub fn token_str(&self, id: u32) -> Option<&str> {
        self.vocab.tokens.get(id as usize).map(Box::as_ref)
    }

    /// Id of an exact token string (including special tokens).
    #[must_use]
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.vocab.find(token)
    }

    /// Flat decoded byte buffer for all vocabulary tokens.
    #[must_use]
    pub fn decoded_bytes(&self) -> &[u8] {
        &self.decoded_bytes
    }

    /// Byte offsets into [`Self::decoded_bytes`], of length `vocab_size() + 1`.
    #[must_use]
    pub fn decoded_offsets(&self) -> &[usize] {
        &self.decoded_idx
    }

    /// Token ids marked as special or added tokens.
    #[must_use]
    pub fn special_token_ids(&self) -> &[u32] {
        &self.specials
    }
}

#[cfg(test)]
mod tests;
