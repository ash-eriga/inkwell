//! Pure-Rust `.safetensors` header validator for family-isolated `LoRA` adapters.
//!
//! Reads only the JSON header (never loads tensor weights) and checks every
//! `(module, k, n)` pair against the exact projection table of `Qwen4-35B-A3B`
//! or `Inkling-2-Mini`.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::Read as _;
use std::path::{Path, PathBuf};

use inkwell_core::ModelKind;
use serde_json::Value;

use super::family_label;

/// Hard cap on `.safetensors` JSON header size (32 MiB).
const MAX_HEADER_BYTES: u64 = 32 * 1024 * 1024;

/// Summary returned after validating an adapter against a model family.
#[derive(Debug, Clone)]
pub(crate) struct AdapterSummary {
    pub(crate) weights_path: PathBuf,
    pub(crate) weights_file: String,
    pub(crate) config_path: Option<PathBuf>,
    pub(crate) pair_count: usize,
    pub(crate) max_rank: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoraSide {
    A,
    B,
}

struct AdapterFiles {
    weights_path: PathBuf,
    weights_file: String,
    config_path: Option<PathBuf>,
}

fn is_safetensors(path: &Path) -> bool {
    path.extension()
        .and_then(OsStr::to_str)
        .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
}

fn resolve_adapter_files(path: &Path) -> Result<AdapterFiles, String> {
    if !path.exists() {
        return Err(format!("LoRA adapter path does not exist: {}", path.display()));
    }
    if path.is_file() {
        if !is_safetensors(path) {
            return Err(format!(
                "LoRA file must have a .safetensors extension: {}",
                path.display()
            ));
        }
        let weights_file = path
            .file_name()
            .and_then(OsStr::to_str)
            .ok_or_else(|| format!("invalid LoRA filename: {}", path.display()))?
            .to_owned();
        return Ok(AdapterFiles {
            weights_path: path.to_path_buf(),
            weights_file,
            config_path: None,
        });
    }
    if !path.is_dir() {
        return Err(format!(
            "LoRA path is neither a file nor a directory: {}",
            path.display()
        ));
    }

    let config_path = ["adapter_config.json", "meta.json"]
        .into_iter()
        .map(|name| path.join(name))
        .find(|candidate| candidate.is_file());

    for known in ["adapter_model.safetensors", "thinkingless_lora.safetensors"] {
        let candidate = path.join(known);
        if candidate.is_file() {
            return Ok(AdapterFiles {
                weights_path: candidate,
                weights_file: known.to_owned(),
                config_path,
            });
        }
    }

    let entries = fs::read_dir(path)
        .map_err(|e| format!("cannot read LoRA directory {}: {e}", path.display()))?;
    let mut safetensors: Vec<PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|p| p.is_file() && is_safetensors(p))
        .collect();
    safetensors.sort();
    match safetensors.len() {
        0 => Err(format!(
            "no .safetensors adapter file found in {}",
            path.display()
        )),
        1 => {
            let weights_path = safetensors.remove(0);
            let weights_file = weights_path
                .file_name()
                .and_then(OsStr::to_str)
                .ok_or_else(|| format!("invalid LoRA filename: {}", weights_path.display()))?
                .to_owned();
            Ok(AdapterFiles {
                weights_path,
                weights_file,
                config_path,
            })
        }
        n => Err(format!(
            "expected a single .safetensors adapter file in {}, found {n}",
            path.display()
        )),
    }
}

fn validate_config_file(config_path: &Path, expected: ModelKind) -> Result<(), String> {
    let bytes = fs::read(config_path)
        .map_err(|e| format!("cannot read {}: {e}", config_path.display()))?;
    let json: Value = serde_json::from_slice(&bytes)
        .map_err(|e| format!("corrupt JSON in {}: {e}", config_path.display()))?;
    if config_path.file_name().and_then(OsStr::to_str) == Some("adapter_config.json") {
        if let Some(base) = json
            .get("base_model_name_or_path")
            .and_then(Value::as_str)
        {
            let lower = base.to_ascii_lowercase();
            let names_inkling = lower.contains("inkling") && !lower.contains("qwen");
            let names_qwen = lower.contains("qwen") && !lower.contains("inkling");
            if expected == ModelKind::Qwen4_35BA3B && names_inkling {
                return Err(format!(
                    "adapter_config.json base_model_name_or_path '{base}' targets Inkling, not Qwen4"
                ));
            }
            if expected == ModelKind::Inkling2Mini && names_qwen {
                return Err(format!(
                    "adapter_config.json base_model_name_or_path '{base}' targets Qwen4, not Inkling"
                ));
            }
        }
    }
    Ok(())
}

fn read_safetensors_header(path: &Path) -> Result<(Value, u64), String> {
    let mut file =
        File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("cannot stat {}: {e}", path.display()))?
        .len();
    if file_len < 8 {
        return Err(format!(
            "corrupt safetensors file {}: shorter than 8-byte header length",
            path.display()
        ));
    }
    let mut len_bytes = [0u8; 8];
    file.read_exact(&mut len_bytes)
        .map_err(|e| format!("cannot read header length from {}: {e}", path.display()))?;
    let header_len = u64::from_le_bytes(len_bytes);
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(format!(
            "corrupt safetensors header length {header_len} in {}",
            path.display()
        ));
    }
    let Some(header_end) = header_len.checked_add(8) else {
        return Err("safetensors header length overflow".to_owned());
    };
    if header_end > file_len {
        return Err(format!(
            "truncated safetensors header in {}: claims {header_len} bytes, file is {file_len} bytes",
            path.display()
        ));
    }
    let len_usize = usize::try_from(header_len)
        .map_err(|_| "safetensors header exceeds platform addressable size".to_owned())?;
    let mut buf = vec![0u8; len_usize];
    file.read_exact(&mut buf)
        .map_err(|e| format!("cannot read safetensors header from {}: {e}", path.display()))?;
    let header: Value = serde_json::from_slice(&buf)
        .map_err(|e| format!("corrupt safetensors JSON header in {}: {e}", path.display()))?;
    Ok((header, file_len - header_end))
}

fn split_lora_tensor_name(name: &str) -> Option<(&str, LoraSide)> {
    const A_SUFFIXES: [&str; 5] = [
        ".lora_A.default.weight",
        ".lora_A.weight",
        ".lora_A",
        ".lora_a.weight",
        ".lora_a",
    ];
    const B_SUFFIXES: [&str; 5] = [
        ".lora_B.default.weight",
        ".lora_B.weight",
        ".lora_B",
        ".lora_b.weight",
        ".lora_b",
    ];
    for suffix in A_SUFFIXES {
        if let Some(prefix) = name.strip_suffix(suffix) {
            return Some((prefix, LoraSide::A));
        }
    }
    for suffix in B_SUFFIXES {
        if let Some(prefix) = name.strip_suffix(suffix) {
            return Some((prefix, LoraSide::B));
        }
    }
    None
}

fn normalize_module_name(mut name: &str) -> &str {
    const PREFIXES: [&str; 4] = ["base_model.model.", "model.", "language_model.", "llm."];
    loop {
        let mut stripped = false;
        for prefix in PREFIXES {
            if let Some(rest) = name.strip_prefix(prefix) {
                name = rest;
                stripped = true;
                break;
            }
        }
        if !stripped {
            return name;
        }
    }
}

fn parse_tensor_entry(name: &str, entry: &Value, data_len: u64) -> Result<[usize; 2], String> {
    let Some(obj) = entry.as_object() else {
        return Err(format!("corrupt tensor metadata for '{name}'"));
    };
    let dtype = obj
        .get("dtype")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing dtype for tensor '{name}'"))?;
    if !matches!(dtype, "F32" | "BF16" | "F16") {
        return Err(format!(
            "unsupported dtype '{dtype}' for tensor '{name}' (expected F32, BF16, or F16)"
        ));
    }
    let shape = obj
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing shape for tensor '{name}'"))?;
    if shape.len() != 2 {
        return Err(format!(
            "tensor '{name}' must be 2D, got {} dimensions",
            shape.len()
        ));
    }
    let d0 = shape[0]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or_else(|| format!("invalid first dimension for tensor '{name}'"))?;
    let d1 = shape[1]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or_else(|| format!("invalid second dimension for tensor '{name}'"))?;
    let offsets = obj
        .get("data_offsets")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing data_offsets for tensor '{name}'"))?;
    if offsets.len() != 2 {
        return Err(format!("corrupt data_offsets for tensor '{name}'"));
    }
    let Some(start) = offsets[0].as_u64() else {
        return Err(format!("corrupt start offset for tensor '{name}'"));
    };
    let Some(end) = offsets[1].as_u64() else {
        return Err(format!("corrupt end offset for tensor '{name}'"));
    };
    if start > end || end > data_len {
        return Err(format!(
            "out-of-bounds data_offsets [{start}, {end}] for tensor '{name}' (data length {data_len})"
        ));
    }
    Ok([d0, d1])
}

fn expected_qwen4_dims(module: &str) -> Option<(usize, usize)> {
    if module == "lm_head" {
        return Some((2048, 248_320));
    }
    let rest = module.strip_prefix("layers.")?;
    let (layer_str, sub) = rest.split_once('.')?;
    let layer: usize = layer_str.parse().ok()?;
    if layer >= 40 {
        return None;
    }
    match sub {
        "mlp.shared_expert.gate_proj" | "mlp.shared_expert.up_proj" => Some((2048, 512)),
        "mlp.shared_expert.down_proj" => Some((512, 2048)),
        "linear_attn.in_proj_qkv" if layer % 4 != 3 => Some((2048, 8192)),
        "linear_attn.in_proj_z" if layer % 4 != 3 => Some((2048, 4096)),
        "linear_attn.out_proj" if layer % 4 != 3 => Some((4096, 2048)),
        "self_attn.q_proj" if layer % 4 == 3 => Some((2048, 8192)),
        "self_attn.k_proj" | "self_attn.v_proj" if layer % 4 == 3 => Some((2048, 512)),
        "self_attn.o_proj" if layer % 4 == 3 => Some((4096, 2048)),
        "self_attn.indexer.index_qk_proj" if layer % 4 == 3 => Some((2048, 640)),
        _ => None,
    }
}

fn expected_inkling_dims(module: &str) -> Option<(usize, usize)> {
    if module == "unembed" {
        return Some((2304, 201_088));
    }
    let rest = module.strip_prefix("layers.")?;
    let (layer_str, sub) = rest.split_once('.')?;
    let layer: usize = layer_str.parse().ok()?;
    if layer >= 24 {
        return None;
    }
    match sub {
        "attn.wq_du" | "attn.gate_attn" => Some((2304, 3072)),
        "attn.wk_dv" | "attn.wv_dv" => Some((2304, 1024)),
        "attn.wr_du" => Some((2304, 384)),
        "attn.wo_ud" => Some((3072, 2304)),
        _ => None,
    }
}

fn expected_dims(kind: ModelKind, module: &str) -> Option<(usize, usize)> {
    match kind {
        ModelKind::Qwen4_35BA3B => expected_qwen4_dims(module),
        ModelKind::Inkling2Mini => expected_inkling_dims(module),
    }
}

#[derive(Debug, Default)]
struct LoraPairShapes {
    a: Option<[usize; 2]>,
    b: Option<[usize; 2]>,
}

fn validate_for_kind_raw(path: &Path, expected: ModelKind) -> Result<AdapterSummary, String> {
    let files = resolve_adapter_files(path)?;
    if let Some(config_path) = &files.config_path {
        validate_config_file(config_path, expected)?;
    }
    let (header, data_len) = read_safetensors_header(&files.weights_path)?;
    let Some(map) = header.as_object() else {
        return Err("safetensors header must be a JSON object".to_owned());
    };

    let mut pairs: BTreeMap<String, LoraPairShapes> = BTreeMap::new();
    for (name, entry) in map {
        if name == "__metadata__" {
            continue;
        }
        if name.contains("lora_magnitude_vector") {
            return Err(format!(
                "DoRA adapters are not supported (found '{name}')"
            ));
        }
        let shape = parse_tensor_entry(name, entry, data_len)?;
        let Some((raw_module, side)) = split_lora_tensor_name(name) else {
            return Err(format!("unexpected non-LoRA tensor '{name}'"));
        };
        let module = normalize_module_name(raw_module).to_owned();
        let slot = pairs.entry(module.clone()).or_default();
        let target = match side {
            LoraSide::A => &mut slot.a,
            LoraSide::B => &mut slot.b,
        };
        if target.is_some() {
            return Err(format!("duplicate LoRA tensor for module '{module}'"));
        }
        *target = Some(shape);
    }

    if pairs.is_empty() {
        return Err("LoRA adapter contains zero LoRA tensor pairs".to_owned());
    }

    let mut max_rank = 0usize;
    for (module, pair) in &pairs {
        let Some([r_a, k]) = pair.a else {
            return Err(format!("unpaired LoRA tensor for '{module}': missing lora_A"));
        };
        let Some([n, r_b]) = pair.b else {
            return Err(format!("unpaired LoRA tensor for '{module}': missing lora_B"));
        };
        if r_a != r_b {
            return Err(format!(
                "rank mismatch for '{module}': lora_A has rank {r_a}, lora_B has rank {r_b}"
            ));
        }
        let Some((exp_k, exp_n)) = expected_dims(expected, module) else {
            return Err(format!(
                "unsupported module '{module}' for {}",
                family_label(expected)
            ));
        };
        if (k, n) != (exp_k, exp_n) {
            return Err(format!(
                "shape mismatch for '{module}' on {}: got (k={k}, n={n}), expected (k={exp_k}, n={exp_n})",
                family_label(expected)
            ));
        }
        max_rank = max_rank.max(r_a);
    }

    Ok(AdapterSummary {
        weights_path: files.weights_path,
        weights_file: files.weights_file,
        config_path: files.config_path,
        pair_count: pairs.len(),
        max_rank,
    })
}

/// Detect which single model family an adapter belongs to, if unambiguous.
pub(crate) fn detect_adapter_family(path: &Path) -> Option<ModelKind> {
    let qwen = validate_for_kind_raw(path, ModelKind::Qwen4_35BA3B).is_ok();
    let inkling = validate_for_kind_raw(path, ModelKind::Inkling2Mini).is_ok();
    match (qwen, inkling) {
        (true, false) => Some(ModelKind::Qwen4_35BA3B),
        (false, true) => Some(ModelKind::Inkling2Mini),
        _ => None,
    }
}

/// Validate that the adapter at `path` matches `expected`'s architecture and shapes.
pub(crate) fn validate_adapter_for_family(
    path: &Path,
    expected: ModelKind,
) -> Result<AdapterSummary, String> {
    match validate_for_kind_raw(path, expected) {
        Ok(summary) => Ok(summary),
        Err(reason) => {
            if let Some(other) = detect_adapter_family(path).filter(|&k| k != expected) {
                Err(format!(
                    "LoRA adapter belongs to {}, cannot be installed or used with {} ({reason})",
                    family_label(other),
                    family_label(expected),
                ))
            } else {
                Err(reason)
            }
        }
    }
}
