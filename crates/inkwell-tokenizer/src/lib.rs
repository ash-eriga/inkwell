//! Tokenizer: BPE over flat `FxHashMap<u64, u32>` merges with a hand-rolled
//! pre-tokenizer whose two models' rule sets are fixed constants (the
//! `fancy-regex` engine of V0.1 is gone; DESIGN §1.1). P0 ships the public
//! surface; the scanner lands with the Inkling E2E phase.

use inkwell_core::Error;

/// Batch-encode request: a prompt split into pre-tokenized pieces.
#[derive(Debug, Clone)]
pub struct Batch {
    /// raw prompt pieces, already cut by the pre-tokenizer
    pub pieces: Vec<String>,
}

/// The tokenizer for one model family.
#[derive(Debug)]
pub struct Tokenizer {
    vocab_size: u32,
}

impl Tokenizer {
    /// Vocab size including padding.
    #[must_use]
    pub fn vocab_size(&self) -> u32 {
        self.vocab_size
    }

    /// P0 placeholder: vocabulary arrives with the loader phase.
    ///
    /// # Errors
    /// [`Error::Unsupported`] until the P2 loader lands.
    pub fn encode(&self, _text: &str) -> Result<Vec<u32>, Error> {
        Err(Error::Unsupported(
            "tokenizer lands with the P2 loader phase".to_owned(),
        ))
    }
}
