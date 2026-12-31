//! Family-isolated `LoRA` adapter library under `<models_dir>/loras/{qwen4,inkling}/`.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use inkwell_core::ModelKind;
use serde::{Deserialize, Serialize};

use crate::backend::EngineError;

pub(crate) mod install;
pub(crate) mod ui;
pub(crate) mod validate;

#[cfg(test)]
mod tests;

pub(crate) use ui::{cmd_loras, manage_lora_library};
pub(crate) use validate::validate_adapter_for_family;
#[cfg(test)]
pub(crate) use validate::detect_adapter_family;

/// Filename of the per-adapter library manifest inside each installed directory.
pub(crate) const MANIFEST_FILE: &str = "inkwell-lora.json";

/// Current on-disk schema version for [`LoraManifest`].
pub(crate) const MANIFEST_VERSION: u32 = 1;

/// Canonical directory/config key for a model family.
pub(crate) const fn family_slug(kind: ModelKind) -> &'static str {
    match kind {
        ModelKind::Qwen4_35BA3B => "qwen4",
        ModelKind::Inkling2Mini => "inkling",
    }
}

/// Human-readable label for a model family.
pub(crate) const fn family_label(kind: ModelKind) -> &'static str {
    match kind {
        ModelKind::Qwen4_35BA3B => "Qwen4-35B-A3B",
        ModelKind::Inkling2Mini => "Inkling-2-Mini",
    }
}

/// The opposite model family, used for explicit cross-family diagnostics.
pub(crate) const fn other_family(kind: ModelKind) -> ModelKind {
    match kind {
        ModelKind::Qwen4_35BA3B => ModelKind::Inkling2Mini,
        ModelKind::Inkling2Mini => ModelKind::Qwen4_35BA3B,
    }
}

/// Parse a CLI or config family selector (`qwen4` or `inkling`).
pub(crate) fn parse_family(s: &str) -> Option<ModelKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "qwen4" | "qwen4-35b-a3b" | "qwen4_35b_a3b" => Some(ModelKind::Qwen4_35BA3B),
        "inkling" | "inkling-2-mini" | "inkling2mini" | "inkling_2_mini" => {
            Some(ModelKind::Inkling2Mini)
        }
        _ => None,
    }
}

/// Root directory containing all family-isolated `LoRA` libraries.
pub(crate) fn loras_root(models_dir: &Path) -> PathBuf {
    models_dir.join("loras")
}

/// Directory containing installed `LoRA`s for one model family.
pub(crate) fn family_dir(models_dir: &Path, kind: ModelKind) -> PathBuf {
    loras_root(models_dir).join(family_slug(kind))
}

/// Metadata stored in `inkwell-lora.json` inside each installed adapter directory.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub(crate) struct LoraManifest {
    pub(crate) version: u32,
    pub(crate) model_kind: String,
    pub(crate) slug: String,
    pub(crate) label: String,
    pub(crate) source: String,
    pub(crate) weights_file: String,
    pub(crate) weights_sha256: String,
    pub(crate) default_scale: f32,
    pub(crate) pair_count: usize,
    pub(crate) max_rank: usize,
}

/// One validated `LoRA` entry installed in a family directory.
#[derive(Debug, Clone)]
pub(crate) struct InstalledLora {
    pub(crate) path: PathBuf,
    pub(crate) kind: ModelKind,
    pub(crate) manifest: LoraManifest,
}

/// Validate a library adapter slug (strict lowercase ASCII identifier, no path traversal).
pub(crate) fn validate_slug(slug: &str) -> Result<(), String> {
    if slug.is_empty() {
        return Err("LoRA slug must not be empty".to_owned());
    }
    if slug == "none" {
        return Err("LoRA slug 'none' is reserved".to_owned());
    }
    if slug.starts_with('.') || slug.starts_with('-') {
        return Err(format!(
            "LoRA slug '{slug}' must not start with '.' or '-'"
        ));
    }
    if slug.contains('/') || slug.contains('\\') {
        return Err(format!(
            "LoRA slug '{slug}' must not contain path separators"
        ));
    }
    if !slug
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
    {
        return Err(format!(
            "LoRA slug '{slug}' may only contain lowercase ASCII letters, digits, '-' and '_'"
        ));
    }
    Ok(())
}

fn read_verified_manifest(dir: &Path, kind: ModelKind, expected_slug: &str) -> Result<LoraManifest, String> {
    let bytes = fs::read(dir.join(MANIFEST_FILE))
        .map_err(|e| format!("cannot read {MANIFEST_FILE} in {}: {e}", dir.display()))?;
    let manifest: LoraManifest = serde_json::from_slice(&bytes)
        .map_err(|e| format!("corrupt {MANIFEST_FILE} in {}: {e}", dir.display()))?;
    if manifest.version != MANIFEST_VERSION {
        return Err(format!(
            "unsupported LoRA manifest version {} in {}",
            manifest.version,
            dir.display()
        ));
    }
    let expected_family = family_slug(kind);
    if manifest.model_kind != expected_family {
        return Err(format!(
            "LoRA '{expected_slug}' manifest declares model_kind '{}', not '{expected_family}'",
            manifest.model_kind
        ));
    }
    if manifest.slug != expected_slug || validate_slug(&manifest.slug).is_err() {
        return Err(format!(
            "LoRA manifest slug '{}' does not match directory '{expected_slug}'",
            manifest.slug
        ));
    }
    if manifest.weights_file.is_empty()
        || manifest.weights_file.contains('/')
        || manifest.weights_file.contains('\\')
        || manifest.weights_file.starts_with('.')
        || !dir.join(&manifest.weights_file).is_file()
    {
        return Err(format!(
            "LoRA '{expected_slug}' weights file '{}' is missing or invalid",
            manifest.weights_file
        ));
    }
    if manifest.weights_sha256.len() != 64
        || !manifest.weights_sha256.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(format!(
            "LoRA '{expected_slug}' manifest has an invalid weights_sha256"
        ));
    }
    if !manifest.default_scale.is_finite() {
        return Err(format!(
            "LoRA '{expected_slug}' manifest has a non-finite default_scale"
        ));
    }
    Ok(manifest)
}

/// Discover all valid installed `LoRA`s for `kind` ONLY.
pub(crate) fn discover_for_family(models_dir: &Path, kind: ModelKind) -> Vec<InstalledLora> {
    let root = family_dir(models_dir, kind);
    let Ok(entries) = fs::read_dir(&root) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(dir_name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if dir_name.starts_with(".partial-") || dir_name.starts_with('.') {
            continue;
        }
        let Ok(manifest) = read_verified_manifest(&path, kind, &dir_name) else {
            continue;
        };
        found.push(InstalledLora {
            path,
            kind,
            manifest,
        });
    }
    found.sort_by(|a, b| {
        a.manifest
            .label
            .cmp(&b.manifest.label)
            .then_with(|| a.manifest.slug.cmp(&b.manifest.slug))
    });
    found
}

fn is_plain_slug(spec: &str) -> bool {
    !spec.is_empty() && !spec.contains('/') && !spec.contains('\\') && !spec.starts_with('.')
}

/// Resolve a `LoRA` slug or filesystem path strictly for `kind` (fail-closed).
pub(crate) fn resolve_for_model(
    models_dir: &Path,
    kind: ModelKind,
    spec: &str,
) -> Result<(PathBuf, Option<f32>), EngineError> {
    let spec = spec.trim();
    if spec.is_empty() {
        return Err(EngineError::Unsupported(
            "LoRA specification must not be empty".to_owned(),
        ));
    }
    if is_plain_slug(spec) {
        validate_slug(spec).map_err(EngineError::Unsupported)?;
        let dir = family_dir(models_dir, kind).join(spec);
        if dir.is_dir() {
            let manifest =
                read_verified_manifest(&dir, kind, spec).map_err(EngineError::Unsupported)?;
            validate_adapter_for_family(&dir, kind).map_err(EngineError::Unsupported)?;
            return Ok((dir, Some(manifest.default_scale)));
        }
        let other = other_family(kind);
        let other_dir = family_dir(models_dir, other).join(spec);
        if other_dir.is_dir() {
            return Err(EngineError::Unsupported(format!(
                "LoRA '{spec}' belongs to {}, not {}",
                family_label(other),
                family_label(kind),
            )));
        }
        return Err(EngineError::Unsupported(format!(
            "LoRA '{spec}' is not installed for {} (run `inkwell loras list --for {}`)",
            family_label(kind),
            family_slug(kind),
        )));
    }
    let path = PathBuf::from(spec);
    validate_adapter_for_family(&path, kind).map_err(EngineError::Unsupported)?;
    Ok((path, None))
}

/// Delete an installed `LoRA` from `kind`'s library directory.
pub(crate) fn remove_for_family(models_dir: &Path, kind: ModelKind, slug: &str) -> io::Result<()> {
    validate_slug(slug).map_err(io::Error::other)?;
    let target = family_dir(models_dir, kind).join(slug);
    if !target.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "LoRA '{slug}' is not installed for {}",
                family_label(kind)
            ),
        ));
    }
    fs::remove_dir_all(&target)
}
