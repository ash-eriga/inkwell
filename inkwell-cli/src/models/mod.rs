//! Local model discovery: which EXL3 checkpoints sit in `models_dir`, and which
//! family each one is. Nothing here downloads anything (DESIGN §1.1).

use std::path::{Path, PathBuf};

use inkwell_core::ModelKind;

use crate::backend::EngineError;

mod download;
pub(crate) use crate::sha256::sha256_hex;
pub(crate) use download::{download, index_hash, Preset, PRESETS};

/// Directory searched for local checkpoints: `INKWELL_MODELS_DIR`, else
/// `~/models`.
#[must_use]
#[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
pub fn models_dir() -> PathBuf {
    std::env::var_os("INKWELL_MODELS_DIR").map_or_else(|| home_dir().join("models"), PathBuf::from)
}

/// The user's home directory, or `.` when `$HOME` is unset.
#[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
fn home_dir() -> PathBuf {
    std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from)
}

/// One checkpoint the CLI can load.
#[derive(Debug, Clone)]
pub struct ModelChoice {
    /// Checkpoint directory.
    pub path: PathBuf,
    /// Checkpoint family.
    pub kind: ModelKind,
    /// Human-readable name, including any Qwen4 budget variant.
    pub label: String,
    /// Total size of the checkpoint files, in GiB.
    pub size_gib: f32,
}

/// `true` when `name` mentions `needle` case-insensitively.
fn has_name(name: &str, needle: &str) -> bool {
    name.to_lowercase().contains(needle)
}

/// Directory name used for family detection, lowercased.
fn dir_name(path: &Path) -> String {
    path.file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or_default()
        .to_lowercase()
}

/// Total size of regular safetensors files, in GiB.
pub(crate) fn size_gib(dir: &Path) -> f32 {
    let total: u64 = std::fs::read_dir(dir).map_or(0, |entries| {
        entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|p| p.extension().is_some_and(|ext| ext == "safetensors"))
            .filter_map(|p| std::fs::symlink_metadata(p).ok())
            .filter(std::fs::Metadata::is_file)
            .map(|meta| meta.len())
            .sum()
    });
    #[expect(
        clippy::cast_precision_loss,
        reason = "checkpoint sizes are far below 2^53 bytes"
    )]
    let bytes = total as f64;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a two-decimal GiB figure fits an f32 comfortably"
    )]
    let gib = (bytes / 1024.0 / 1024.0 / 1024.0) as f32;
    gib
}

#[cfg(unix)]
#[test]
fn auxiliary_only_is_rejected_and_size_counts_only_regular_safetensors() {
    use std::fs;
    let dir = std::env::temp_dir().join(format!("inkwell-aux-mtp-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("config.json"), br#"{"model_type":"inkling"}"#).unwrap();
    fs::write(dir.join("mtp.safetensors"), [0; 1024]).unwrap();
    assert!(detect_model(&dir).unwrap_err().to_string().contains("no EXL3 checkpoint"));
    fs::write(dir.join("old.gguf"), [0; 2048]).unwrap();
    std::os::unix::fs::symlink("mtp.safetensors", dir.join("alias.safetensors")).unwrap();
    assert_eq!(size_gib(&dir).to_bits(), (1024.0_f32 / 1_073_741_824.0).to_bits());
    fs::remove_dir_all(dir).unwrap();
}

/// Qwen4 variant named by the directory: versioned GB budgets (`v2-12GB`,
/// `v3-16GB`), versioned bitrates (`v3-3.0bpw`), or the legacy unversioned GB
/// names, which belonged to the v2 release.
fn qwen4_variant(name: &str) -> Option<String> {
    let version = name.split(['-', '_']).find(|part| matches!(*part, "v2" | "v3"));
    for (marker, budget) in [("12gb", "12GB"), ("16gb", "16GB"), ("24gb", "24GB")] {
        if name.contains(marker) {
            return Some(format!("{}-{budget}", version.unwrap_or("v2")));
        }
    }
    let version = version?;
    let bpw = name.split(['-', '_']).find(|token| {
        token
            .strip_suffix("bpw")
            .is_some_and(|bits| bits.parse::<f32>().is_ok_and(f32::is_finite))
    })?;
    Some(format!("{version}-{bpw}"))
}

fn qwen4_label(name: &str) -> String {
    match qwen4_variant(name) {
        Some(variant) => format!("Qwen4-35B-A3B ({variant})"),
        None => "Qwen4-35B-A3B".to_owned(),
    }
}

/// Read `path` as a checkpoint directory and report its family and label.
///
/// # Errors
///
/// [`EngineError::Unsupported`] when the directory holds no EXL3 checkpoint, or
/// when its name names neither family.
pub fn detect_model(path: &Path) -> Result<(ModelKind, String), EngineError> {
    if !path.is_dir() {
        return Err(EngineError::Unsupported(format!(
            "{} is not a checkpoint directory; pass one of the model directories listed by `inkwell models`",
            path.display()
        )));
    }
    if !path.join("index.json").is_file() && !path.join("model.safetensors.index.json").is_file() {
        return Err(EngineError::Unsupported(format!(
            "{} holds no EXL3 checkpoint: expected model.safetensors.index.json or index.json",
            path.display()
        )));
    }
    let name = dir_name(path);
    let config = std::fs::read(path.join("config.json")).ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok());
    let family = config.as_ref().map_or_else(String::new, |v| {
        format!("{} {}", v["model_type"], v["architectures"]).to_lowercase()
    });
    if family.contains("inkling") || (!family.contains("qwen") && has_name(&name, "inkling")) {
        return Ok((ModelKind::Inkling2Mini, "Inkling-2-Mini".to_owned()));
    }
    if family.contains("qwen") || has_name(&name, "qwen") {
        return Ok((ModelKind::Qwen4_35BA3B, qwen4_label(&name)));
    }
    Err(EngineError::Unsupported(format!(
        "cannot tell which family {} belongs to: name the directory with 'inkling' or 'qwen4' (the label also reads a 'v2-12gb'/'v3-12gb' GB budget or 'v3-3.0bpw' bitrate variant)",
        path.display()
    )))
}

/// Every checkpoint under [`models_dir`], classified; unreadable entries are
/// skipped rather than failing the listing.
#[must_use]
pub fn discover_local() -> Vec<ModelChoice> {
    discover_at(&models_dir())
}

pub(crate) fn discover_at(dir: &Path) -> Vec<ModelChoice> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found: Vec<ModelChoice> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .filter(|path| !dir_name(path).contains(".partial.") && !dir_name(path).contains(".old."))
        .filter_map(|path| {
            let (kind, label) = detect_model(&path).ok()?;
            Some(ModelChoice {
                size_gib: size_gib(&path),
                path,
                kind,
                label,
            })
        })
        .collect();
    found.sort_by(|a, b| a.label.cmp(&b.label).then_with(|| a.path.cmp(&b.path)));
    found
}

/// Print the local catalog as an aligned table.
pub fn print_catalog() {
    let models = discover_local();
    if models.is_empty() {
        println!(
            "no local models in {} (set INKWELL_MODELS_DIR to point elsewhere)",
            models_dir().display()
        );
        return;
    }
    println!("{:<26} {:<16} {:>9}  PATH", "MODEL", "KIND", "SIZE");
    for model in &models {
        println!(
            "{:<26} {:<16} {:>6.1} GiB  {}",
            model.label,
            format!("{:?}", model.kind),
            model.size_gib,
            model.path.display()
        );
    }
}

/// Pick the model an explicit flag named, or the single local one.
///
/// # Errors
///
/// [`EngineError::Unsupported`] when the explicit path is not a checkpoint, or
/// when the local catalog holds no model or more than one (the table is printed
/// first so the user can pick).
pub fn select_or_detect(explicit: Option<String>) -> Result<ModelChoice, EngineError> {
    if let Some(path) = explicit {
        let path = PathBuf::from(path);
        let (kind, label) = detect_model(&path)?;
        return Ok(ModelChoice {
            size_gib: size_gib(&path),
            path,
            kind,
            label,
        });
    }
    let models = discover_local();
    match models.len() {
        1 => Ok(models.into_iter().next().unwrap_or_else(|| unreachable!("len is 1"))),
        0 => Err(EngineError::Unsupported(format!(
            "no local models in {}; pass --model <dir> or set INKWELL_MODELS_DIR",
            models_dir().display()
        ))),
        _ => {
            print_catalog();
            Err(EngineError::Unsupported(
                "several local models: pass --model <dir> to pick one".to_owned(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// A throwaway checkpoint directory named `name` with an `index.json`.
    fn checkpoint(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("inkwell-models-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("temp model dir");
        fs::write(dir.join("index.json"), b"{}").expect("write index.json");
        dir
    }

    #[test]
    fn detects_both_families_and_qwen_budgets_from_the_directory_name() {
        let inkling = checkpoint("inkling2-mini-exl3");
        let (kind, label) = detect_model(&inkling).expect("inkling");
        assert_eq!(kind, ModelKind::Inkling2Mini);
        assert_eq!(label, "Inkling-2-Mini");

        let qwen = checkpoint("qwen4-35b-a3b-exl3-v2-16GB");
        let (kind, label) = detect_model(&qwen).expect("qwen4");
        assert_eq!(kind, ModelKind::Qwen4_35BA3B);
        assert_eq!(label, "Qwen4-35B-A3B (v2-16GB)");

        let plain = checkpoint("qwen4-35b-a3b-exl3");
        assert_eq!(
            detect_model(&plain).expect("qwen4").1,
            "Qwen4-35B-A3B"
        );
    }

    #[test]
    fn labels_versioned_and_legacy_qwen_variants() {
        for (dir, expected) in [
            ("qwen4-35b-a3b-exl3-v2-12gb", "Qwen4-35B-A3B (v2-12GB)"),
            ("qwen4-35b-a3b-exl3-v3-12gb", "Qwen4-35B-A3B (v3-12GB)"),
            ("qwen4-35b-a3b-exl3-v3-16gb", "Qwen4-35B-A3B (v3-16GB)"),
            ("qwen4-35b-a3b-exl3-v3-3.0bpw", "Qwen4-35B-A3B (v3-3.0bpw)"),
            ("qwen4-35b-a3b-exl3-12gb", "Qwen4-35B-A3B (v2-12GB)"),
            ("qwen4-35b-a3b-exl3-16gb", "Qwen4-35B-A3B (v2-16GB)"),
            ("qwen4-35b-a3b-exl3-24gb", "Qwen4-35B-A3B (v2-24GB)"),
            ("qwen4-35b-a3b-exl3-v30", "Qwen4-35B-A3B"),
        ] {
            let dir = checkpoint(dir);
            let (kind, label) = detect_model(&dir).expect("qwen4 variant");
            assert_eq!(kind, ModelKind::Qwen4_35BA3B);
            assert_eq!(label, expected, "{dir:?}");
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn rejects_a_directory_without_a_checkpoint_or_a_known_family() {
        let empty = std::env::temp_dir().join(format!("inkwell-empty-{}", std::process::id()));
        let _ = fs::remove_dir_all(&empty);
        fs::create_dir_all(&empty).expect("temp dir");
        let err = detect_model(&empty).expect_err("no checkpoint files");
        assert!(err.to_string().contains("no EXL3 checkpoint"), "{err}");

        fs::write(empty.join("index.json"), b"x").expect("write weights");
        let err = detect_model(&empty).expect_err("unnamed family");
        assert!(err.to_string().contains("cannot tell which family"), "{err}");

        let missing = std::env::temp_dir().join("inkwell-does-not-exist-at-all");
        assert!(detect_model(&missing).is_err());
    }

    #[test]
    fn discover_and_select_follow_inkwell_models_dir() {
        let root = std::env::temp_dir().join(format!("inkwell-catalog-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("inkling2-mini")).expect("model dir");
        fs::write(root.join("inkling2-mini").join("w.safetensors"), vec![0u8; 4096])
            .expect("weights");
        fs::write(root.join("inkling2-mini/index.json"), b"{}").unwrap();
        std::env::set_var("INKWELL_MODELS_DIR", &root);

        let found = discover_local();
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].kind, ModelKind::Inkling2Mini);
        assert!(found[0].size_gib > 0.0);

        let chosen = select_or_detect(None).expect("single model is chosen");
        assert_eq!(chosen.path, root.join("inkling2-mini"));
        let explicit = select_or_detect(Some(chosen.path.display().to_string())).expect("explicit");
        assert_eq!(explicit.kind, ModelKind::Inkling2Mini);

        std::env::set_var("INKWELL_MODELS_DIR", root.join("absent"));
        assert_eq!(discover_local().len(), 0);
        let err = select_or_detect(None).expect_err("empty catalog");
        assert!(err.to_string().contains("no local models"), "{err}");

        std::env::remove_var("INKWELL_MODELS_DIR");
        let _ = fs::remove_dir_all(&root);
    }
}
