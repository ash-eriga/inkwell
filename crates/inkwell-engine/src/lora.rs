//! Host-side loader for unmerged `LoRA` adapters.
//!
//! An adapter is read once at startup into lossless f32 pairs keyed by module
//! name; the model loaders then claim the pairs that match their weights. The
//! delta `y += scale * B * (A * x)` runs beside the EXL3 projection, so the
//! adapter never goes through the quantizer. Anything the delta cannot
//! represent (`DoRA`, per-module ranks, extra tensors) is rejected rather than
//! ignored.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use inkwell_core::{Error, Result};
use inkwell_cuda::DeviceSlice;
use inkwell_st::StDType;
use serde_json::{Map, Value};

use crate::inkling::bf16_to_f32;
use crate::qwen4::weights::f16_to_f32;

mod attach;
pub(crate) use attach::LoraAttach;
#[cfg(test)]
mod tests;

const PEFT_CONFIG: &str = "adapter_config.json";
const PEFT_WEIGHTS: &str = "adapter_model.safetensors";
const INKLING_META: &str = "meta.json";
const INKLING_WEIGHTS: &str = "thinkingless_lora.safetensors";

/// Wrapper prefixes that differ between exporters and checkpoints.
const PREFIXES: [&str; 4] = ["base_model.model.", "model.", "language_model.", "llm."];
/// Unmatched keys an error names before eliding the rest.
const MAX_NAMED_KEYS: usize = 5;

/// One compacted adapter pair in host memory.
#[derive(Debug, Clone)]
pub struct LoraPairHost {
    /// input width
    pub k: usize,
    /// output width
    pub n: usize,
    /// effective rank after zero-rank compaction
    pub rank: usize,
    /// final delta scale (adapter scale times user scale)
    pub scale: f32,
    /// down projection, row-major `[rank, k]`
    pub a: Vec<f32>,
    /// up projection, row-major `[n, rank]`
    pub b: Vec<f32>,
}

/// One adapter pair resident on the device as f32.
#[derive(Debug, Clone, Copy)]
pub struct LoraW {
    /// down projection, row-major `[rank, k]`
    pub a: DeviceSlice,
    /// up projection, row-major `[n, rank]`
    pub b: DeviceSlice,
    /// input width
    pub k: usize,
    /// output width
    pub n: usize,
    /// effective rank
    pub rank: usize,
    /// final delta scale
    pub scale: f32,
}

/// A loaded adapter whose pairs are claimed one by one by a model loader.
#[derive(Debug)]
pub struct LoraAdapter {
    pairs: HashMap<String, LoraPairHost>,
    total_raw_pairs: usize,
    pruned_zero_pairs: usize,
    source_scale: f32,
    user_scale: f32,
}

impl LoraAdapter {
    /// Load an adapter from a PEFT directory (`adapter_config.json` and
    /// `adapter_model.safetensors`), an Inkling directory (`meta.json` and a
    /// `*.safetensors` file), or a `.safetensors` file whose optional sibling
    /// config supplies the scale.
    ///
    /// # Errors
    /// [`Error::Invalid`] for a non-finite scale, [`Error::Io`] when a file
    /// cannot be read, and [`Error::Format`] for an unrecognized layout, a
    /// malformed file, or adapter features the delta cannot represent.
    pub fn load(path: &Path, user_scale: f32) -> Result<Self> {
        if !user_scale.is_finite() {
            return Err(Error::Invalid(format!("LoRA scale {user_scale} must be finite")));
        }
        let (weights, source_scale, declared_rank) = resolve_source(path)?;
        let scale = source_scale * user_scale;
        if !scale.is_finite() {
            return Err(Error::Invalid(format!(
                "LoRA scale {source_scale} * {user_scale} must be finite"
            )));
        }
        let raw = parse_pairs(&read(&weights)?).map_err(|what| bad_file(&weights, &what))?;
        let total_raw_pairs = raw.len();
        let mut pairs = HashMap::with_capacity(total_raw_pairs);
        for (key, pair) in raw {
            let (Some(a), Some(b)) = (pair.a, pair.b) else {
                return Err(bad_file(&weights, &format!("{key} lacks its lora_A or lora_B half")));
            };
            if a.rows != b.cols {
                return Err(bad_file(
                    &weights,
                    &format!("{key} has rank {} in lora_A but {} in lora_B", a.rows, b.cols),
                ));
            }
            if let Some(r) = declared_rank {
                if a.rows != r {
                    return Err(bad_file(
                        &weights,
                        &format!("{key} has rank {} in the tensors but the config declares r={r}", a.rows),
                    ));
                }
            }
            if let Some(pair) = compact(&a, &b, scale) {
                pairs.insert(key, pair);
            }
        }
        let pruned_zero_pairs = total_raw_pairs - pairs.len();
        Ok(Self { pairs, total_raw_pairs, pruned_zero_pairs, source_scale, user_scale })
    }

    /// Claim the pair for a checkpoint module, or `None` when the adapter does
    /// not touch it. The key may carry the checkpoint's wrapper prefixes. A
    /// pair whose shape is rejected stays in the adapter.
    ///
    /// # Errors
    /// [`Error::Format`] when the pair's widths differ from the module's.
    pub fn take_matching(
        &mut self,
        canonical_key: &str,
        expected_k: usize,
        expected_n: usize,
    ) -> Result<Option<LoraPairHost>> {
        let key = strip_prefixes(canonical_key);
        let Some(pair) = self.pairs.get(key) else {
            return Ok(None);
        };
        if (pair.k, pair.n) != (expected_k, expected_n) {
            return Err(Error::Format(format!(
                "LoRA pair {key} maps {} -> {}, but the model weight maps {expected_k} -> {expected_n}",
                pair.k, pair.n
            )));
        }
        Ok(self.pairs.remove(key))
    }

    /// Nonzero pairs that have not been claimed yet.
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.pairs.len()
    }

    /// Pairs stored in the adapter file, including all-zero ones.
    #[must_use]
    pub fn total_raw_pairs(&self) -> usize {
        self.total_raw_pairs
    }

    /// Pairs dropped at load because their delta is exactly zero.
    #[must_use]
    pub fn pruned_zero_pairs(&self) -> usize {
        self.pruned_zero_pairs
    }

    /// Scale from the adapter's own config.
    #[must_use]
    pub fn source_scale(&self) -> f32 {
        self.source_scale
    }

    /// Scale the user asked for on top of [`source_scale`](Self::source_scale).
    #[must_use]
    pub fn user_scale(&self) -> f32 {
        self.user_scale
    }

    /// Normalized names of the unclaimed pairs, sorted.
    #[must_use]
    pub fn remaining_keys(&self) -> Vec<&str> {
        let mut keys: Vec<&str> = self.pairs.keys().map(String::as_str).collect();
        keys.sort_unstable();
        keys
    }

    /// Reject an adapter that matched nothing, which would otherwise run the
    /// base model silently. An adapter whose pairs were all zero has nothing
    /// to match and passes.
    ///
    /// # Errors
    /// [`Error::Invalid`] naming some unmatched keys when `matched` is zero
    /// although the adapter had nonzero pairs.
    pub fn ensure_matched(&self, matched: usize, model_name: &str) -> Result<()> {
        let loaded = self.total_raw_pairs - self.pruned_zero_pairs;
        if matched > 0 || loaded == 0 {
            return Ok(());
        }
        let keys = self.remaining_keys();
        let named = keys[..keys.len().min(MAX_NAMED_KEYS)].join(", ");
        Err(Error::Invalid(format!(
            "none of the {loaded} LoRA pairs match {model_name}; unmatched keys include: {named}"
        )))
    }
}

fn bad_file(path: &Path, what: &str) -> Error {
    Error::Format(format!("LoRA adapter {}: {what}", path.display()))
}

/// Read a whole file, naming it in the I/O error.
fn read(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).map_err(|e| {
        Error::Io(std::io::Error::new(e.kind(), format!("LoRA adapter {}: {e}", path.display())))
    })
}

/// Locate the weights file of `path`, the scale its config declares, and the
/// PEFT rank when the config states one.
fn resolve_source(path: &Path) -> Result<(PathBuf, f32, Option<usize>)> {
    if path.is_dir() {
        let (config, weights) = (path.join(PEFT_CONFIG), path.join(PEFT_WEIGHTS));
        if config.is_file() && weights.is_file() {
            let (scale, rank) = peft_scale(&config)?;
            return Ok((weights, scale, Some(rank)));
        }
        let meta = path.join(INKLING_META);
        if meta.is_file() {
            return Ok((inkling_weights(path)?, meta_scale(&meta)?, None));
        }
        return Err(bad_file(
            path,
            "expected adapter_config.json with adapter_model.safetensors, or meta.json with a .safetensors file",
        ));
    }
    if path.extension().is_none_or(|ext| ext != "safetensors") {
        return Err(bad_file(path, "expected an adapter directory or a .safetensors file"));
    }
    let (config, meta) = (path.with_file_name(PEFT_CONFIG), path.with_file_name(INKLING_META));
    let (scale, rank) = if config.is_file() {
        let (scale, rank) = peft_scale(&config)?;
        (scale, Some(rank))
    } else if meta.is_file() {
        (meta_scale(&meta)?, None)
    } else {
        (1.0, None)
    };
    Ok((path.to_owned(), scale, rank))
}

/// The weights of an Inkling adapter directory. Control vectors ship in the
/// same directory and are not `LoRA` pairs.
fn inkling_weights(dir: &Path) -> Result<PathBuf> {
    let preferred = dir.join(INKLING_WEIGHTS);
    if preferred.is_file() {
        return Ok(preferred);
    }
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        let control = path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().to_ascii_lowercase().contains("control"));
        if !control && path.extension().is_some_and(|ext| ext == "safetensors") {
            found.push(path);
        }
    }
    if found.len() > 1 {
        return Err(bad_file(dir, "several .safetensors files; pass the adapter file itself"));
    }
    found.pop().ok_or_else(|| bad_file(dir, "no adapter .safetensors file"))
}

fn read_json(path: &Path) -> Result<Map<String, Value>> {
    serde_json::from_slice(&read(path)?).map_err(|e| bad_file(path, &e.to_string()))
}

/// An optional finite number; JSON `null` counts as absent.
fn number(config: &Map<String, Value>, key: &str, path: &Path) -> Result<Option<f32>> {
    match config.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => serde_json::from_value::<f32>(value.clone())
            .ok()
            .filter(|v| v.is_finite())
            .map(Some)
            .ok_or_else(|| bad_file(path, &format!("{key} must be a finite number"))),
    }
}

/// An optional switch, off by default; JSON `null` counts as absent.
fn switch(config: &Map<String, Value>, key: &str, path: &Path) -> Result<bool> {
    match config.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(on)) => Ok(*on),
        Some(_) => Err(bad_file(path, &format!("{key} must be a boolean"))),
    }
}

fn meta_scale(path: &Path) -> Result<f32> {
    Ok(number(&read_json(path)?, "scale", path)?.unwrap_or(1.0))
}

fn peft_scale(path: &Path) -> Result<(f32, usize)> {
    let config = read_json(path)?;
    if switch(&config, "use_dora", path)? {
        return Err(bad_file(path, "DoRA adapters are not supported"));
    }
    for key in ["rank_pattern", "alpha_pattern"] {
        if config.get(key).and_then(Value::as_object).is_some_and(|map| !map.is_empty()) {
            return Err(bad_file(path, &format!("per-module {key} is not supported")));
        }
    }
    let rank = config
        .get("r")
        .and_then(Value::as_u64)
        .and_then(|r| u16::try_from(r).ok())
        .filter(|&r| r > 0)
        .ok_or_else(|| bad_file(path, "r must be an integer from 1 to 65535"))?;
    let rank = usize::from(rank);
    let rank_f32 = rank as f32;
    let alpha = number(&config, "lora_alpha", path)?
        .ok_or_else(|| bad_file(path, "missing lora_alpha"))?;
    let scale =
        if switch(&config, "use_rslora", path)? { alpha / rank_f32.sqrt() } else { alpha / rank_f32 };
    Ok((scale, rank))
}

/// Which side of a pair a tensor holds.
#[derive(Clone, Copy)]
enum Half {
    A,
    B,
}

/// A decoded row-major matrix with nonzero extents.
struct Matrix {
    rows: usize,
    cols: usize,
    values: Vec<f32>,
}

#[derive(Default)]
struct RawPair {
    a: Option<Matrix>,
    b: Option<Matrix>,
}

fn strip_prefixes(mut key: &str) -> &str {
    while let Some(rest) = PREFIXES.iter().find_map(|&prefix| key.strip_prefix(prefix)) {
        key = rest;
    }
    key
}

/// Split a tensor name into its normalized module and half.
fn split_name(name: &str) -> Option<(&str, Half)> {
    let (module, half) = [
        (".lora_A.weight", Half::A),
        (".lora_A.default.weight", Half::A),
        (".lora_B.weight", Half::B),
        (".lora_B.default.weight", Half::B),
    ]
    .into_iter()
    .find_map(|(suffix, half)| Some((name.strip_suffix(suffix)?, half)))?;
    Some((strip_prefixes(module), half))
}

/// Decode every tensor of a safetensors file, grouped by module.
fn parse_pairs(file: &[u8]) -> std::result::Result<BTreeMap<String, RawPair>, String> {
    let (len, rest) = file.split_first_chunk::<8>().ok_or("file is too small")?;
    let (header, data) = usize::try_from(u64::from_le_bytes(*len))
        .ok()
        .and_then(|len| rest.split_at_checked(len))
        .ok_or("header runs past the end of the file")?;
    let header: Map<String, Value> =
        serde_json::from_slice(header).map_err(|e| format!("header: {e}"))?;
    let mut pairs = BTreeMap::<String, RawPair>::new();
    for (name, entry) in header.iter().filter(|(name, _)| *name != "__metadata__") {
        let (module, half) =
            split_name(name).ok_or_else(|| format!("unsupported tensor {name}"))?;
        let matrix = decode(entry, data).map_err(|what| format!("tensor {name} {what}"))?;
        let pair = pairs.entry(module.to_owned()).or_default();
        let slot = match half {
            Half::A => &mut pair.a,
            Half::B => &mut pair.b,
        };
        if slot.replace(matrix).is_some() {
            return Err(format!("tensor {name} duplicates another tensor of {module}"));
        }
    }
    if pairs.is_empty() {
        return Err("no LoRA tensors".to_owned());
    }
    Ok(pairs)
}

/// A two-element integer array field of a tensor header entry.
fn integer_pair(entry: &Value, key: &str) -> Option<[usize; 2]> {
    let [first, second] = entry.get(key)?.as_array()?.as_slice() else {
        return None;
    };
    Some([usize::try_from(first.as_u64()?).ok()?, usize::try_from(second.as_u64()?).ok()?])
}

/// Decode one header entry's bytes to f32 without loss.
fn decode(entry: &Value, data: &[u8]) -> std::result::Result<Matrix, &'static str> {
    let dtype = entry
        .get("dtype")
        .and_then(Value::as_str)
        .and_then(|keyword| StDType::from_keyword(keyword.as_bytes()));
    let width = match dtype {
        Some(StDType::F32) => 4,
        Some(StDType::F16 | StDType::Bf16) => 2,
        _ => return Err("must be F32, BF16 or F16"),
    };
    let [rows, cols] = integer_pair(entry, "shape")
        .filter(|shape| !shape.contains(&0))
        .ok_or("must have two nonzero dimensions")?;
    let [start, end] = integer_pair(entry, "data_offsets").ok_or("has malformed data_offsets")?;
    let raw = data.get(start..end).ok_or("has an out-of-file range")?;
    if rows.checked_mul(cols).and_then(|len| len.checked_mul(width)) != Some(raw.len()) {
        return Err("has a byte range that does not fit its shape");
    }
    let values = match dtype {
        Some(StDType::F32) => {
            raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
        }
        Some(StDType::Bf16) => bf16_to_f32(raw),
        _ => raw.as_chunks::<2>().0.iter().map(|c| f16_to_f32(u16::from_le_bytes(*c))).collect(),
    };
    Ok(Matrix { rows, cols, values })
}

/// Drop every rank whose `A` row or `B` column is entirely zero, since it adds
/// nothing to the delta. Returns `None` when no rank survives.
fn compact(a: &Matrix, b: &Matrix, scale: f32) -> Option<LoraPairHost> {
    let mut b_live = vec![false; b.cols];
    for row in b.values.chunks_exact(b.cols) {
        for (live, value) in b_live.iter_mut().zip(row) {
            *live |= *value != 0.0;
        }
    }
    let a_rows: Vec<&[f32]> = a.values.chunks_exact(a.cols).collect();
    let keep: Vec<usize> = (0..a.rows)
        .filter(|&p| b_live[p] && a_rows[p].iter().any(|value| *value != 0.0))
        .collect();
    if keep.is_empty() {
        return None;
    }
    Some(LoraPairHost {
        k: a.cols,
        n: b.rows,
        rank: keep.len(),
        scale,
        a: keep.iter().flat_map(|&p| a_rows[p]).copied().collect(),
        b: b.values
            .chunks_exact(b.cols)
            .flat_map(|row| keep.iter().map(move |&p| row[p]))
            .collect(),
    })
}
