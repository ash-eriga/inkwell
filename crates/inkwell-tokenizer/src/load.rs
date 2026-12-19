use std::collections::HashMap;

use inkwell_core::Error;
use rustc_hash::FxHashMap;

use super::{PreTok, Tokenizer, Vocab};

/// GPT-2 byte-to-unicode alphabet, plus the reverse table decoding uses.
#[expect(clippy::cast_possible_truncation, reason = "b is 0..256, inside u16")]
pub(super) fn byte_maps() -> ([char; 256], [u16; 512]) {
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
    ignore_merges: bool,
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
                let at = s.as_bytes().get(1..)?.iter().position(|&b| b == b' ')? + 1;
                Some((&s[..at], &s[at + 1..]))
            }
            MergeRow::Pair(p) => Some((&p[0], &p[1])),
        }
    }
}

impl Tokenizer {
    /// Build from a `HuggingFace` `tokenizer.json` file (byte-level BPE).
    ///
    /// # Errors
    /// I/O errors; [`Error::Format`] for a malformed file; [`Error::Unsupported`]
    /// for a pre-tokenizer pattern V0.2 does not ship.
    pub fn from_hf_json(path: &std::path::Path, eos: Option<&str>) -> Result<Self, Error> {
        let bytes = std::fs::read(path)?;
        Self::from_hf_bytes(&bytes, eos)
    }

    fn from_hf_bytes(bytes: &[u8], eos: Option<&str>) -> Result<Self, Error> {
        let json: TokJson = serde_json::from_slice(bytes)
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
            .map_or(0, |m| m as usize + 1);
        if n > json.model.vocab.len() + json.added_tokens.len() {
            return Err(Error::Format("tokenizer.json vocabulary has a gap".into()));
        }
        let mut slots: Vec<Option<Box<str>>> = vec![None; n];
        for (tok, &id) in &json.model.vocab {
            if tok.is_empty() || slots[id as usize].replace(tok.clone().into_boxed_str()).is_some() {
                return Err(Error::Format(format!("invalid vocabulary entry at id {id}")));
            }
        }
        for tok in &json.added_tokens {
            let slot = &mut slots[tok.id as usize];
            if tok.content.is_empty() || slot.as_deref().is_some_and(|s| s != tok.content) {
                return Err(Error::Format(format!("invalid added token at id {}", tok.id)));
            }
            slot.get_or_insert_with(|| tok.content.clone().into_boxed_str());
        }
        let tokens: Vec<Box<str>> = slots
            .into_iter()
            .map(|s| s.ok_or_else(|| Error::Format("tokenizer.json vocabulary has a gap".to_owned())))
            .collect::<Result<_, _>>()?;
        let specials: Vec<&str> = json.added_tokens.iter().map(|t| t.content.as_str()).collect();
        let mut tokenizer = Self::build(tokens, json.model.merges.iter(), pretok_of(&pattern)?, eos, None, &specials)?;
        for id in tokenizer.byte_token {
            let token = &tokenizer.vocab.tokens[id as usize];
            if json.model.vocab.get(token.as_ref()) != Some(&id) {
                return Err(Error::Format(format!("byte token {token} missing from model.vocab")));
            }
        }
        if json.model.ignore_merges {
            // Added-only control tokens must never match plain text.
            tokenizer.direct_ids = vec![false; n];
            for &id in json.model.vocab.values() {
                tokenizer.direct_ids[id as usize] = true;
            }
        }
        Ok(tokenizer)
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
            direct_ids: Vec::new(),
            decoded_bytes: decoded,
            decoded_idx,
            pretok,
            specials: special_ids,
            special_first,
        })
    }
}

#[test]
fn ignore_merges_matches_only_byte_mapped_model_tokens() {
    let vocab: HashMap<_, _> = byte_maps().0.iter().map(char::to_string)
        .chain(["Ġhello".into()]).enumerate().map(|(i, s)| (s, i)).collect();
    let mut json = serde_json::json!({
        "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "(?i:'s|'t)"}},
        "model": {"vocab": vocab, "ignore_merges": true},
        "added_tokens": [{"id": 257, "content": "secret"}]
    });
    let load = |value: &serde_json::Value| Tokenizer::from_hf_bytes(value.to_string().as_bytes(), None);
    let tk = load(&json).expect("valid byte vocabulary");
    assert_eq!(tk.encode(" hello"), [256]);
    assert_eq!(tk.encode("secret"), b"secret".map(u32::from));
    assert_eq!(tk.encode_with_special("secret"), [257]);
    json["model"]["ignore_merges"] = false.into();
    assert_eq!(load(&json).expect("ordinary BPE").encode(" hello"), b" hello".map(u32::from));
    json["added_tokens"][0]["id"] = u32::MAX.into();
    assert!(load(&json).is_err());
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
