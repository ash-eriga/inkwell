//! Byte-level BPE tokenizer for Inkwell V0.2: HF `tokenizer.json` (Qwen4)
//! and GGUF-derived tables (Inkling) over a flat `FxHashMap` merge index and
//! the hand-written pre-tokenizers of [`pretok`] (no regex engine).

mod pretok;
mod unicode;

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

pub use pretok::PreTok;
use rustc_hash::FxHashMap;

use inkwell_core::Error;

/// GPT-2 byte-to-unicode alphabet, plus the reverse table decoding uses.
#[expect(clippy::cast_possible_truncation, reason = "b is 0..256, inside u16")]
fn byte_maps() -> ([char; 256], [u16; 512]) {
    let mut b2c = ['\0'; 256];
    let mut c2b = [u16::MAX; 512];
    let mut n: u32 = 0;
    for b in 0u32..256 {
        let c = if matches!(b, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff) {
            char::from_u32(b).expect("printable byte is a char")
        } else {
            let c = char::from_u32(0x100 + n).expect("mapped char is a char");
            n += 1;
            c
        };
        b2c[b as usize] = c;
        c2b[c as usize] = b as u16;
    }
    (b2c, c2b)
}

/// Vocab as `tokens[id]` plus a reverse map; duplicate strings keep the  highest id, matching llama.cpp (the inkling2 GGUF vocabulary has dups).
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

/// `tokenizer.json` pre-tokenizer pattern -> the fixed rule set.
fn pretok_of(pattern: &str) -> Result<PreTok, Error> {
    if pattern.contains("(?i:'s") {
        Ok(PreTok::Qwen)
    } else if pattern.contains("([^a-z]))") {
        Ok(PreTok::Gpt4o)
    } else {
        Err(Error::Unsupported(format!(
            "unsupported pre-tokenizer pattern: {pattern}"
        )))
    }
}

#[derive(serde::Deserialize)]
struct TokJson {
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
    #[serde(default)]
    pre_tokenizer: Option<serde_json::Value>,
    model: BpeModel,
}

#[derive(serde::Deserialize)]
struct AddedToken {
    id: u32,
    content: String,
}

#[derive(serde::Deserialize)]
struct BpeModel {
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<MergeRow>,
}

/// One merge row: `"first second"` (HF text form) or `["first", "second"]`.
#[derive(serde::Deserialize)]
#[serde(untagged)]
enum MergeRow {
    Joined(String),
    Pair([String; 2]),
}

impl MergeRow {
    fn parts(&self) -> Option<(&str, &str)> {
        match self {
            MergeRow::Joined(s) => {
                let at = s.as_bytes()[1..].iter().position(|&b| b == b' ')? + 1;
                Some((&s[..at], &s[at + 1..]))
            }
            MergeRow::Pair(p) => Some((&p[0], &p[1])),
        }
    }
}

fn control_mask(ids: impl Iterator<Item = u32>, limit: usize) -> Vec<u32> {
    let mut bits = vec![0; limit.div_ceil(32)];
    for id in ids.map(|id| id as usize).filter(|&id| id < limit) {
        bits[id / 32] |= 1 << (id % 32);
    }
    bits
}

#[test]
fn control_mask_word_and_vocab_boundaries() {
    assert_eq!(control_mask([0, 31, 32, 33, u32::MAX].into_iter(), 33), [0x8000_0001, 1]);
    assert!(control_mask([0].into_iter(), 0).is_empty());
}

impl Tokenizer {
    /// Pack special and EOS IDs below the valid logit vocabulary limit.
    #[must_use]
    pub fn control_token_mask(&self, limit: usize) -> Vec<u32> {
        control_mask(self.specials.iter().copied().chain(self.eos), limit)
    }

    /// Build from a `HuggingFace` `tokenizer.json` file (byte-level BPE).
    ///
    /// # Errors
    /// I/O errors; [`Error::Format`] for a malformed file; [`Error::Unsupported`]
    /// for a pre-tokenizer pattern V0.2 does not ship.
    pub fn from_hf_json(path: &std::path::Path, eos: Option<&str>) -> Result<Self, Error> {
        let bytes = std::fs::read(path)?;
        let json: TokJson = serde_json::from_slice(&bytes)
            .map_err(|e| Error::Format(format!("tokenizer.json: {e}")))?;
        let pattern = json
            .pre_tokenizer
            .as_ref()
            .and_then(extract_pattern)
            .unwrap_or_default();
        // Slots fill by id; added tokens may sit past the base vocab ids
        // (Qwen4's 33 do), and a gap is an error, not padding.
        let n = json
            .model
            .vocab
            .values()
            .copied()
            .chain(json.added_tokens.iter().map(|t| t.id))
            .max()
            .map_or(0, |m| m + 1);
        let mut slots: Vec<Option<Box<str>>> = vec![None; n as usize];
        for (tok, &id) in &json.model.vocab {
            slots[id as usize] = Some(tok.clone().into_boxed_str());
        }
        for tok in &json.added_tokens {
            slots[tok.id as usize]
                .get_or_insert_with(|| tok.content.clone().into_boxed_str());
        }
        let tokens: Vec<Box<str>> = slots
            .into_iter()
            .map(|s| s.ok_or_else(|| Error::Format("tokenizer.json vocabulary has a gap".to_owned())))
            .collect::<Result<_, _>>()?;
        let specials: Vec<&str> = json.added_tokens.iter().map(|t| t.content.as_str()).collect();
        Self::build(tokens, json.model.merges.iter(), pretok_of(&pattern)?, eos, None, &specials)
    }

    /// Build from GGUF-derived tables (`tokenizer.ggml.tokens` / `.merges`).
///  # Errors
    /// [`Error::Invalid`] when the tables are internally inconsistent.
    pub fn from_tables(
        tokens: &[&str],
        merges: &[&str],
        pretok: PreTok,
        eos: Option<u32>,
    ) -> Result<Self, Error> {
        let rows: Vec<MergeRow> = merges.iter().map(|m| MergeRow::Joined((*m).to_owned())).collect();
        // GGUF marks specials by convention: the `<|...|>` control form.
        let specials: Vec<&str> = tokens
            .iter()
            .filter(|t| t.starts_with("<|") && t.ends_with("|>"))
            .copied()
            .collect();
        Self::build(tokens.iter().map(|t| (*t).into()), rows.iter(), pretok, None, eos, &specials)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "ids and ranks are bounded by the u32 vocab the checks above enforce"
    )]
    fn build<'a>(
        tokens: impl IntoIterator<Item = Box<str>>,
        merges: impl IntoIterator<Item = &'a MergeRow>,
        pretok: PreTok,
        eos_str: Option<&str>,
        eos_id: Option<u32>,
        specials: &[&str],
    ) -> Result<Self, Error> {
        let vocab = Vocab::build(tokens)?;
        let mut byte_token = [u32::MAX; 256];
        let (byte_to_char, char_to_byte) = byte_maps();
        // The reverse byte map now folds into a per-token decoded-bytes
        // table: ASCII tokens are their own bytes under the byte map.
        let mut decoded = Vec::with_capacity(2 << 20);
        let mut decoded_idx: Vec<usize> = Vec::with_capacity(vocab.tokens.len() + 1);
        for tok in &vocab.tokens {
            decoded_idx.push(decoded.len());
            if tok.is_ascii() {
                decoded.extend_from_slice(tok.as_bytes());
            } else {
                decoded.extend(tok.chars().filter_map(|c| {
                    u8::try_from(char_to_byte.get(c as usize).copied().unwrap_or(u16::MAX)).ok()
                }));
            }
        }
        decoded_idx.push(decoded.len());
        let mut one = [0u8; 4];
        for (b, slot) in byte_token.iter_mut().enumerate() {
            let s = byte_to_char[b].encode_utf8(&mut one);
            *slot = vocab
                .find(s)
                .ok_or_else(|| Error::Format(format!("vocabulary is missing byte token for 0x{b:02x}")))?;
        }
        // A repeated pair keeps its first (lowest) rank, as BPE expects.
        let mut merges_map = FxHashMap::default();
        merges_map.reserve(merges_map.capacity().max(1 << 18));
        for (rank, row) in merges.into_iter().enumerate() {
            let Some((a, b)) = row.parts() else {
                return Err(Error::Format(format!("malformed merge row {rank}")));
            };
            let (Some(left), Some(right)) = (vocab.find(a), vocab.find(b)) else {
                return Err(Error::Format(format!("merge row {rank} has an unknown half")));
            };
            let Some(merged_id) = vocab.find_concat(a, b) else {
                return Err(Error::Format(format!("merge row {rank} result is not a token")));
            };
            let key = (u64::from(left) << 32) | u64::from(right);
            let val = (u64::from(rank as u32) << 32) | u64::from(merged_id);
            merges_map.entry(key).or_insert(val);
        }
        let mut special_ids: Vec<u32> = specials
            .iter()
            .filter_map(|s| vocab.find(s))
            .collect();
        special_ids.sort_by_key(|&id| std::cmp::Reverse(vocab.tokens[id as usize].len()));
        special_ids.dedup();
        let mut special_first: FxHashMap<u8, Vec<u32>> = FxHashMap::default();
        for &id in &special_ids {
            special_first
                .entry(vocab.tokens[id as usize].as_bytes()[0])
                .or_default()
                .push(id);
        }
        Ok(Self {
            eos: eos_id.or_else(|| eos_str.and_then(|s| vocab.find(s))),
            vocab,
            merges: merges_map,
            byte_token,
            decoded_bytes: decoded,
            decoded_idx,
            pretok,
            specials: special_ids,
            special_first,
        })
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

    /// Encode text to token ids, recognizing special tokens verbatim.
    #[must_use]
    pub fn encode_with_special(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 4 + 8);
        self.encode_special_into(text, &mut out);
        out
    }

    /// Batch-encode plain texts (no special-token scan).
    #[must_use]
    pub fn encode_batch(&self, texts: &[&str]) -> Vec<u32> {
        let mut out = Vec::with_capacity(texts.iter().map(|t| t.len()).sum::<usize>() / 4 + 8);
        for text in texts {
            self.encode_into(text, &mut out);
        }
        out
    }

    /// Encode text to token ids (no special-token scan, no BOS).
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_batch(std::slice::from_ref(&text))
    }

/// Encode plain text, appending to `out`. `split_end` reproduces the  reference regex: matches always advance and never leave a gap.
    pub fn encode_into(&self, text: &str, out: &mut Vec<u32>) {
        out.reserve(text.len() / 4 + 8);
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        while let Some(end) = pretok::split_end(self.pretok, text, pos) {
            self.bpe_word_into(&bytes[pos..end], out);
            pos = end;
        }
    }

/// Encode text with the special-token scan, appending to `out`. The scan  consults only candidates sharing the current first byte.
    pub fn encode_special_into(&self, text: &str, out: &mut Vec<u32>) {
        if self.specials.is_empty() {
            self.encode_into(text, out);
            return;
        }
        let mut rest = text;
        'scan: while !rest.is_empty() {
            for (at, &b) in rest.as_bytes().iter().enumerate() {
                let Some(cands) = self.special_first.get(&b) else { continue };
                for &id in cands {
                    if rest[at..].starts_with(self.vocab.tokens[id as usize].as_ref()) {
                        if at > 0 {
                            self.encode_into(&rest[..at], out);
                        }
                        out.push(id);
                        rest = &rest[at + self.vocab.tokens[id as usize].len()..];
                        continue 'scan;
                    }
                }
            }
            self.encode_into(rest, out);
            return;
        }
    }

    /// BPE-merge one pre-token's bytes directly into `out`.
    fn bpe_word_into(&self, bytes: &[u8], out: &mut Vec<u32>) {
        const STACK: usize = 64;
        if bytes.len() == 1 {
            out.push(self.byte_token[usize::from(bytes[0])]);
            return;
        }
        if bytes.len() <= STACK {
            let mut buf = [0u32; STACK];
            for (dst, &b) in buf.iter_mut().zip(bytes) {
                *dst = self.byte_token[usize::from(b)];
            }
            self.bpe_symbols(&mut buf[..bytes.len()], out);
        } else {
            let mut buf: Vec<u32> = bytes
                .iter()
                .map(|&b| self.byte_token[usize::from(b)])
                .collect();
            self.bpe_symbols(&mut buf, out);
        }
    }

/// Merge a symbol buffer in place and append the final token ids: a  rescan loop for short words, a linked list + heap for long runs.
    #[expect(clippy::cast_possible_truncation, reason = "token ids are u32 by construction")]
    fn bpe_symbols(&self, syms: &mut [u32], out: &mut Vec<u32>) {
        const SCAN_LIMIT: usize = 16;
        if syms.len() > SCAN_LIMIT {
            self.bpe_symbols_heap(syms, out);
            return;
        }
        let mut len = syms.len();
        while len > 1 {
            let mut best: Option<(usize, u32, u32)> = None;
            for i in 0..len - 1 {
                if let Some(&val) =
                    self.merges.get(&(u64::from(syms[i]) << 32 | u64::from(syms[i + 1])))
                {
                    if best.is_none_or(|(_, br, _)| (val >> 32) < u64::from(br)) {
                        let (rank, merged) = ((val >> 32) as u32, val as u32);
                        best = Some((i, rank, merged));
                    }
                }
            }
            let Some((i, _, merged)) = best else { break };
            syms[i] = merged;
            syms.copy_within(i + 2..len, i + 1);
            len -= 1;
        }
        out.extend_from_slice(&syms[..len]);
    }

/// `O(n log n)` merge for long symbol runs. Heap order reproduces the  reference exactly: smallest rank wins, ties break by the leftmost
    /// pair. Entries are validated on pop instead of deleted eagerly.
    #[expect(clippy::cast_possible_truncation, reason = "token ids are u32 by construction")]
    fn bpe_symbols_heap(&self, syms: &[u32], out: &mut Vec<u32>) {
        const END: usize = usize::MAX;
        let n = syms.len();
        // (token, prev, next) per symbol.
        let mut nodes: Vec<(u32, usize, usize)> = Vec::with_capacity(n);
        for (i, &tok) in syms.iter().enumerate() {
            nodes.push((tok, i.wrapping_sub(1), if i + 1 < n { i + 1 } else { END }));
        }
        let mut heap = BinaryHeap::with_capacity(2 * n);
        for i in 0..n - 1 {
            if let Some(val) = self
                .merges
                .get(&(u64::from(syms[i]) << 32 | u64::from(syms[i + 1])))
            {
                heap.push(Reverse(((val >> 32) as u32, i)));
            }
        }
        while let Some(Reverse((rank, l))) = heap.pop() {
            let (_, _, r) = nodes[l];
            if r == END {
                continue;
            }
            // Stale-entry check: the pair must still exist at this rank.
            let Some(&val) = self
                .merges
                .get(&(u64::from(nodes[l].0) << 32 | u64::from(nodes[r].0)))
            else {
                continue;
            };
            if (val >> 32) != u64::from(rank) {
                continue;
            }
            let merged = val as u32;
            let rn = nodes[r].2;
            nodes[l].0 = merged;
            nodes[l].2 = rn;
            if rn != END {
                nodes[rn].1 = l;
            }
            let p = nodes[l].1;
            if p != END {
                if let Some(v) = self
                    .merges
                    .get(&(u64::from(nodes[p].0) << 32 | u64::from(nodes[l].0)))
                {
                    heap.push(Reverse(((v >> 32) as u32, p)));
                }
            }
            if rn != END {
                if let Some(v) = self
                    .merges
                    .get(&(u64::from(nodes[l].0) << 32 | u64::from(nodes[rn].0)))
                {
                    heap.push(Reverse(((v >> 32) as u32, l)));
                }
            }
        }
        let mut i = 0usize;
        while i != END {
            out.push(nodes[i].0);
            i = nodes[i].2;
        }
    }

    /// Decode token ids back to text (lossy on invalid UTF-8).
    ///
    /// # Errors
    /// [`Error::Invalid`] when an id is out of range.
    pub fn decode(&self, ids: &[u32]) -> Result<String, Error> {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            self.decode_bytes_into(id, &mut bytes)?;
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Append one token's decoded bytes to `out`, reusing its capacity.
    ///
    /// # Errors
    /// [`Error::Invalid`] when `id` is out of range.
    pub fn decode_bytes_into(&self, id: u32, out: &mut Vec<u8>) -> Result<(), Error> {
        let i = usize::try_from(id)
            .ok()
            .filter(|&i| i + 1 < self.decoded_idx.len())
            .ok_or_else(|| Error::Invalid(format!("token id {id} out of range")))?;
        let bytes = &self.decoded_bytes[self.decoded_idx[i]..self.decoded_idx[i + 1]];
        out.extend_from_slice(bytes);
        Ok(())
    }
}

/// The regex pattern of the `Split` pre-tokenizer, when one is configured  (top level, or inside a `Sequence`).
fn extract_pattern(v: &serde_json::Value) -> Option<String> {
    match v.get("type")?.as_str()? {
        "Split" => v.get("pattern")?.get("Regex")?.as_str().map(str::to_owned),
        "Sequence" => v
            .get("pretokenizers")?
            .as_array()?
            .iter()
            .find_map(extract_pattern),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pretok::PreTok;

    // ------------------------------------------------------------------
    // Reference splitter: a naive, independent matcher for the two fixed
    // rule sets. It re-derives every match position by explicit backtracking
    // over the pattern's alternatives, so a transcription bug in the
    // production scanner cannot hide behind the same code shape.
    // ------------------------------------------------------------------

    fn is_word(c: char) -> bool {
        unicode::char_class(c) & unicode::CLASS_WORD != 0
    }
    fn is_digit(c: char) -> bool {
        unicode::char_class(c) & unicode::CLASS_NUMBER != 0
    }
    fn is_space(c: char) -> bool {
        unicode::char_class(c) & unicode::CLASS_SPACE != 0
    }

    fn contraction(chars: &[char], at: usize) -> Option<usize> {
        let rest = &chars[at..];
        let eq = |s: &str| rest.iter().take(s.len()).collect::<String>().eq_ignore_ascii_case(s);
        for (pat, len) in [("'s", 2), ("'t", 2), ("'re", 3), ("'ve", 3), ("'m", 2), ("'ll", 3), ("'d", 2)] {
            if rest.first() == Some(&'\'') && eq(pat) {
                return Some(at + len);
            }
        }
        None
    }

    /// Maximal word run at `at` for one structural variant: `A*B+` or
    /// `A+B*` (GPT-4o), or the plain Qwen run.
    #[expect(clippy::fn_params_excessive_bools, reason = "test-only reference mirrors the two regex alternatives")]
    fn word_end(chars: &[char], at: usize, gpt4o: bool, star_plus: bool) -> Option<usize> {
        if !gpt4o {
            let mut i = at;
            while i < chars.len() && is_word(chars[i]) {
                i += 1;
            }
            return (i > at).then_some(i);
        }
        let is_a = |c: char| is_word(c) && !c.is_ascii_lowercase();
        let is_b = |c: char| is_word(c) && !c.is_ascii_uppercase();
        if star_plus {
            // `A+B*`: the whole A+ head, then the B* tail.
            let mut i = at;
            while i < chars.len() && is_a(chars[i]) {
                i += 1;
            }
            if i > at {
                let mut j = i;
                while j < chars.len() && is_b(chars[j]) {
                    j += 1;
                }
                return Some(j);
            }
            None
        } else {
            // `A*B+`: the A* give-back points, longest first.
            let mut i = at;
            while i < chars.len() && is_a(chars[i]) {
                i += 1;
            }
            if i < chars.len() && is_b(chars[i]) {
                let mut j = i;
                while j < chars.len() && is_b(chars[j]) {
                    j += 1;
                }
                return Some(j);
            }
            let mut split = i;
            while split > at {
                split -= 1;
                if is_b(chars[split]) {
                    let mut j = split;
                    while j < chars.len() && is_b(chars[j]) {
                        j += 1;
                    }
                    return Some(j);
                }
            }
            None
        }
    }

    /// One alternative match at `at`, tried in the pattern's own order.
    fn alt_end(pretok: PreTok, chars: &[char], at: usize) -> Option<usize> {
        let gpt4o = pretok == PreTok::Gpt4o;
        if !gpt4o {
            if let Some(end) = contraction(chars, at) {
                return Some(end);
            }
        }
        // Word alternatives: alternative 1 (`A*B+`) with the prefix consumed
        // then empty, then alternative 2 (`A+B*`) the same way — the regex's
        // own backtracking order.
        let c0 = chars[at];
        let prefixed = unicode::char_class(c0) & (unicode::CLASS_LETTER | unicode::CLASS_NUMBER) == 0
            && c0 != '\r'
            && c0 != '\n';
        let word_at = |start: usize, star_plus: bool| -> Option<usize> {
            word_end(chars, start, gpt4o, star_plus).map(|end| {
                if gpt4o {
                    contraction(chars, end).unwrap_or(end)
                } else {
                    end
                }
            })
        };
        // The prefix is a greedy `?`: the engine tries it consumed, then
        // empty, per alternative.
        for star_plus in [false, true] {
            for start in if prefixed { [Some(at + 1), Some(at)] } else { [Some(at), None] } {
                let Some(start) = start else { continue };
                if let Some(end) = word_at(start, star_plus) {
                    return Some(end);
                }
            }
        }
        if gpt4o {
            let mut i = at;
            let mut digits = 0;
            while i < chars.len() && is_digit(chars[i]) && digits < 3 {
                i += 1;
                digits += 1;
            }
            if digits > 0 {
                return Some(i);
            }
        } else if is_digit(c0) {
            return Some(at + 1);
        }
        // Symbol run ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n/]*`.
        let is_symbol = |c: char| {
            if gpt4o {
                !is_space(c) && unicode::char_class(c) & unicode::CLASS_LETTER == 0 && !is_digit(c)
            } else {
                !is_space(c) && !is_word(c) && !is_digit(c)
            }
        };
        for (start, had_space) in [(at + usize::from(c0 == ' '), c0 == ' '), (at, false)] {
            let mut i = start;
            while i < chars.len() && is_symbol(chars[i]) {
                i += 1;
            }
            if i > start {
                while i < chars.len() && matches!(chars[i], '\r' | '\n' | '/' if gpt4o || chars[i] != '/')
                {
                    i += 1;
                }
                return Some(i);
            }
            let _ = had_space;
        }
        // Whitespace alternatives.
        if !is_space(c0) {
            return None;
        }
        let mut i = at;
        let mut last_break = None;
        while i < chars.len() && is_space(chars[i]) {
            if matches!(chars[i], '\r' | '\n') {
                last_break = Some(i);
            }
            i += 1;
        }
        if let Some(j) = last_break {
            return Some(j + 1);
        }
        if i == chars.len() {
            return Some(i);
        }
        if i > at + 1 {
            return Some(i - 1);
        }
        Some(at + 1)
    }

    /// Reference pre-token spans over the whole string.
    fn ref_spans(pretok: PreTok, s: &str) -> Vec<(usize, usize)> {
        let chars: Vec<char> = s.chars().collect();
        // Byte offsets per char position for span reporting.
        let mut offsets = Vec::with_capacity(chars.len() + 1);
        let mut off = 0usize;
        for c in &chars {
            offsets.push(off);
            off += c.len_utf8();
        }
        offsets.push(off);
        let mut spans = Vec::new();
        let mut at = 0usize;
        while at < chars.len() {
            let Some(end) = alt_end(pretok, &chars, at) else {
                let ctx: String = chars[at..(at + 8).min(chars.len())].iter().collect();
                panic!("reference splitter stalled at char {at} (rest {ctx:?}) of {s:?}");
            };
            spans.push((offsets[at], offsets[end]));
            at = end;
        }
        spans
    }

    /// Production pre-token spans over the whole string.
    fn scan_spans(pretok: PreTok, s: &str) -> Vec<(usize, usize)> {
        let mut spans = Vec::new();
        let mut pos = 0usize;
        while let Some(end) = pretok::split_end(pretok, s, pos) {
            spans.push((pos, end));
            pos = end;
        }
        spans
    }

    fn assert_splits_match(pretok: PreTok, text: &str) {
        let (r, s) = (ref_spans(pretok, text), scan_spans(pretok, text));
        assert_eq!(r, s, "splitter mismatch for {text:?} ({pretok:?})");
    }

    fn splitter_corpus() -> Vec<String> {
        [
            "Hello, world!",
            "it's the '90s and we're CAN'T reVert 'LL",
            "don't  can't won't 'tis",
            "1234 12 1 12345",
            "0x1F 3.14 1,000,000",
            "  leading spaces",
            "trailing spaces   ",
            "tabs\t\tand\tnewlines\n\n\nmixed \n\r\n ",
            "a\n\nb",
            "\r\n",
            "\n\n \n \n\nx",
            "function_call(arg1, arg2)",
            "x = y + z * w",
            "<html><body>hi</body></html>",
            "user@example.com",
            "http://example.com/path?q=1&r=2",
            "C:\\Users\\name\\file.txt",
            "café naïve résumé",
            "日本語のテキスト、日本語テキスト",
            "Привет мир",
            "Ελληνικά",
            "العربية",
            "עברית",
            "हिन्दी",
            "ตัวอักษรไทย",
            "한국어 텍스트",
            "混exed中English文 text",
            "emoji 👍🏽 test 🇺🇸",
            "combining marks: é áͅ ि",
            "각 hangul jamo",
            "ʼn̄固a",
            "''s '''s 's's",
            "a'b'c",
            "''",
            "'",
            "'s",
            "s'",
            " 's",
            "' s",
            "word's",
            "no\ntrailing",
            "  \n",
            "\u{a0}nbsp\u{a0}",
            "ﬀ ligature ﬁ",
            "½ ¾ numbers Ⅻ",
            "٠١٢ arabic digits",
            "foo_bar baz-qux",
            "ALLCAPS lowercase MiXeD",
            "aB Ab aA bB AA bb",
            "ẞß",
            "İı",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect()
    }

    #[test]
    fn splitter_matches_reference_on_corpus() {
        for text in splitter_corpus() {
            for pretok in [PreTok::Gpt4o, PreTok::Qwen] {
                assert_splits_match(pretok, &text);
            }
        }
    }

    #[test]
    fn splitter_matches_reference_on_every_short_input() {
        let alphabet: Vec<char> = "abA B's\n\r1é́".chars().collect();
        // All strings of length <= 3 over the alphabet (~1400): every
        // alternative boundary shows up in this space.
        let mut buf: Vec<char> = Vec::new();
        for &a in &alphabet {
            assert_splits_match_pair(&mut buf, a, &alphabet);
        }
    }

    fn assert_splits_match_pair(buf: &mut Vec<char>, a: char, alphabet: &[char]) {
        buf.push(a);
        let s: String = buf.iter().collect();
        assert_splits_match_both(&s);
        if buf.len() < 3 {
            for &b in alphabet {
                assert_splits_match_pair(buf, b, alphabet);
            }
        }
        buf.pop();
    }

    fn assert_splits_match_both(s: &str) {
        for pretok in [PreTok::Gpt4o, PreTok::Qwen] {
            assert_splits_match(pretok, s);
        }
    }

    #[test]
    fn splitter_matches_reference_on_random_text() {
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let alphabet: Vec<char> = "abcxyzABC 1-' àé\n\r\t.,!中日".chars().collect();
        for _ in 0..2000 {
            let len = (next() % 40) as usize;
            let s: String = (0..len)
                .map(|_| alphabet[usize::try_from(next()).unwrap_or(0) % alphabet.len()])
                .collect();
            assert_splits_match_both(&s);
        }
    }

    // ------------------------------------------------------------------
    // End-to-end encoding against a naive BPE reference.
    // ------------------------------------------------------------------

    /// Build a small synthetic tokenizer and its (naive) reference tables:
    /// all 256 byte tokens (id == byte value), then `ab`, `abc`, `de`,
    /// `abcde` (ids 256..), then one special. Merge `rank` produces token
    /// `256 + rank`.
    fn synthetic() -> (Tokenizer, Vec<(u32, u32)>) {
        let (bm, _) = byte_maps();
        let mut tokens: Vec<String> = bm.iter().map(ToString::to_string).collect();
        tokens.extend(["ab".to_owned(), "abc".to_owned(), "de".to_owned(), "abcde".to_owned(), "<|test|>".to_owned()]);
        let merges: Vec<(u32, u32)> = vec![(97, 98), (256, 99), (100, 101), (257, 258)];
        let merge_strings: Vec<String> = vec![
            "a b".to_owned(),
            "ab c".to_owned(),
            "d e".to_owned(),
            "abc de".to_owned(),
        ];
        let token_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
        let merge_refs: Vec<&str> = merge_strings.iter().map(String::as_str).collect();
        let tk = Tokenizer::from_tables(&token_refs, &merge_refs, PreTok::Gpt4o, None)
            .expect("synthetic tokenizer");
        (tk, merges)
    }

    /// Naive BPE reference: repeatedly apply the lowest-rank merge. Merge
    /// `rank` produces token `256 + rank`.
    fn ref_bpe(merges: &[(u32, u32)], mut syms: Vec<u32>) -> Vec<u32> {
        loop {
            let mut best: Option<(u32, usize)> = None;
            for (i, w) in syms.windows(2).enumerate() {
                if let Some(rank) = merges
                    .iter()
                    .position(|&(l, r)| l == w[0] && r == w[1])
                {
                    let rank = u32::try_from(rank).expect("few merges");
                    if best.is_none_or(|(br, _)| rank < br) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((rank, i)) = best else { break };
            syms[i] = 256 + rank;
            syms.remove(i + 1);
        }
        syms
    }

    #[test]
    fn synthetic_encode_matches_reference_bpe() {
        const SPECIAL: &str = "<|test|>";
        let (tk, merges) = synthetic();
        for text in ["abcde", "abc abc", "de de", "dabc", "e", "abcdeabcde", " <|test|>"] {
            // Plain segments (between specials) encode via the reference BPE;
            // each special passes through verbatim (id 260).
            let mut expect = Vec::new();
            let mut rest = text;
            while let Some(at) = rest.find(SPECIAL) {
                for (a, b) in scan_spans(PreTok::Gpt4o, &rest[..at]) {
                    let piece = &rest[..at][a..b];
                    expect.extend(ref_bpe(&merges, piece.bytes().map(u32::from).collect()));
                }
                expect.push(260);
                rest = &rest[at + SPECIAL.len()..];
            }
            for (a, b) in scan_spans(PreTok::Gpt4o, rest) {
                let piece = &rest[a..b];
                expect.extend(ref_bpe(&merges, piece.bytes().map(u32::from).collect()));
            }
            let got = tk.encode_with_special(text);
            assert_eq!(got, expect, "encode mismatch for {text:?}");
        }
    }

    #[test]
    fn byte_map_round_trips_all_bytes() {
        let (b2c, c2b) = byte_maps();
        for (b, &c) in b2c.iter().enumerate() {
            assert_eq!(usize::from(c2b[c as usize]), b);
        }
        // 188 printable bytes keep their own code points; 68 map to U+0100+.
        assert_eq!(c2b.iter().filter(|&&x| x == u16::MAX).count(), 256);
    }

    #[test]
    fn decode_round_trips_through_the_byte_map() {
        let (tk, _) = synthetic();
        let text = "abcde abcabc dede";
        let ids = tk.encode(text);
        assert_eq!(tk.decode(&ids).expect("decode"), text);
    }

    #[test]
    fn specials_are_matched_verbatim_and_longest_first() {
        let (bm, _) = byte_maps();
        let mut tokens: Vec<String> = bm.iter().map(ToString::to_string).collect();
        tokens.extend(["<|a|>".to_owned(), "<|ab|>".to_owned(), "<|ab|><|a|>".to_owned()]);
        let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
        let tk = Tokenizer::from_tables(&refs, &[], PreTok::Gpt4o, None).expect("tk");
        // The longest special starting at a position wins, as in HF.
        let out = tk.encode_with_special("x<|ab|><|a|>y");
        assert_eq!(
            out,
            vec![
                tk.token_id("x").expect("x"),
                tk.token_id("<|ab|><|a|>").expect("longest match"),
                tk.token_id("y").expect("y"),
            ]
        );
        // A special embedded in other text still matches verbatim.
        let out = tk.encode_with_special("<|a|>!");
        assert_eq!(
            out,
            vec![tk.token_id("<|a|>").expect("a"), u32::from(b'!')]
        );
    }

    #[test]
    fn real_qwen4_tokenizer_loads_and_encodes() {
        let path = std::path::Path::new(
            "/home/ash/models/qwen4-35b-a3b-exl3-v2-12gb/tokenizer.json",
        );
        if !path.exists() {
            eprintln!("qwen4 tokenizer.json not present; skipping");
            return;
        }
        let tk = Tokenizer::from_hf_json(path, Some("<|im_end|>")).expect("loads");
        assert_eq!(tk.vocab_size(), 248_077);
        assert_eq!(tk.eos_id(), tk.token_id("<|im_end|>"));
        // Specials pass through verbatim.
        let ids = tk.encode_with_special("<|im_start|>user\nHello, world! 你好、世界<|im_end|>");
        assert!(ids.contains(&tk.token_id("<|im_start|>").expect("im_start")));
        assert_eq!(ids.last().copied(), tk.eos_id());
        // Plain text does not contain special ids.
        let plain = tk.encode("Hello, world! This is a plain sentence.");
        assert!(!plain.contains(&tk.token_id("<|im_start|>").expect("im_start")));
        // Round trip.
        let text = "The quick brown fox jumps over the lazy dog. 1234 it's";
        assert_eq!(tk.decode(&tk.encode(text)).expect("decode"), text);
        // CJK runs (one long pre-token) exercise the heap merge path.
        let cjk = "机器学习是人工智能的一个分支";
        let ids = tk.encode(cjk);
        assert_ne!(ids, [] as [u32; 0]);
        assert_eq!(tk.decode(&ids).expect("decode"), cjk);
        // Code text.
        let code = "fn main() { let x = vec![1, 2, 3]; println!(\"{}\", x.len()); }";
        assert_eq!(tk.decode(&tk.encode(code)).expect("decode"), code);
    }
}
