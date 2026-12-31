//! Curated presets and atomic staging installers for the family-isolated `LoRA` library.

use std::ffi::{OsStr, OsString};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use inkwell_core::ModelKind;

use crate::models::sha256_hex;

use super::validate::{validate_adapter_for_family, AdapterSummary};
use super::{
    family_dir, family_label, family_slug, validate_slug, InstalledLora, LoraManifest,
    MANIFEST_FILE, MANIFEST_VERSION,
};

/// Curated Hugging Face `LoRA` adapter preset with pinned SHA-256 checksums.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LoraPreset {
    pub(crate) slug: &'static str,
    pub(crate) label: &'static str,
    pub(crate) kind: ModelKind,
    pub(crate) repo: &'static str,
    pub(crate) disk_kib: u64,
    pub(crate) weights_file: &'static str,
    pub(crate) weights_sha256: &'static str,
    pub(crate) config_file: &'static str,
    pub(crate) config_sha256: &'static str,
    pub(crate) default_scale: f32,
}

/// Curated Thinkingless presets (listed for download, never pre-installed).
pub(crate) const LORA_PRESETS: [LoraPreset; 2] = [
    LoraPreset {
        slug: "thinkingless",
        label: "Thinkingless",
        kind: ModelKind::Qwen4_35BA3B,
        repo: "Ash-Eriga/Qwen4-35B-A3B-Thinkingless",
        disk_kib: 288,
        weights_file: "adapters/peft/adapter_model.safetensors",
        weights_sha256: "b3357795ac18f2a9fb78144e138973b653f51711795413c16c538a1c8e209a03",
        config_file: "adapters/peft/adapter_config.json",
        config_sha256: "7f042ee9007e979a89aaee2440c443471ab317caa4943bad4b4d8779548c9a36",
        default_scale: 1.0,
    },
    LoraPreset {
        slug: "thinkingless",
        label: "Thinkingless",
        kind: ModelKind::Inkling2Mini,
        repo: "Ash-Eriga/Inkling-2-Mini-Thinkingless",
        disk_kib: 9626,
        weights_file: "adapters/thinkingless_lora.safetensors",
        weights_sha256: "7b7dd521894d3d216e7e9872f69171c8cc94b22ea83af14d01cb5b183b0070d7",
        config_file: "adapters/meta.json",
        config_sha256: "bd17b8393f830dc0050d47ad11c4cc905b78249e024eff811bc5d06b3be50292",
        default_scale: 1.0,
    },
];

/// Curated presets that belong to `kind`.
pub(crate) fn presets_for_family(kind: ModelKind) -> Vec<&'static LoraPreset> {
    LORA_PRESETS.iter().filter(|p| p.kind == kind).collect()
}

/// Look up a curated preset for `kind` by slug or repo name.
pub(crate) fn find_preset(kind: ModelKind, spec: &str) -> Option<&'static LoraPreset> {
    let spec = spec.trim();
    LORA_PRESETS.iter().find(|preset| {
        preset.kind == kind
            && (preset.slug.eq_ignore_ascii_case(spec) || preset.repo.eq_ignore_ascii_case(spec))
    })
}

fn validate_hf_repo(repo: &str) -> io::Result<(&str, &str)> {
    let valid = |part: &str| {
        !part.is_empty()
            && !part.starts_with('.')
            && !part.starts_with('-')
            && part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    };
    repo.split_once('/')
        .filter(|(owner, name)| valid(owner) && valid(name))
        .ok_or_else(|| io::Error::other("expected a Hugging Face owner/repo"))
}

fn sanitize_slug(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_lowercase() || lower.is_ascii_digit() || lower == '_' {
            out.push(lower);
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    out.trim_matches(['-', '.']).to_owned()
}

fn derive_label(slug: &str) -> String {
    let mut words = Vec::new();
    for part in slug.split(['-', '_']).filter(|part| !part.is_empty()) {
        let mut chars = part.chars();
        if let Some(first) = chars.next() {
            let mut word = String::new();
            word.push(first.to_ascii_uppercase());
            word.push_str(chars.as_str());
            words.push(word);
        }
    }
    if words.is_empty() {
        slug.to_owned()
    } else {
        words.join(" ")
    }
}

fn create_staging_dir(fam_dir: &Path, slug: &str) -> io::Result<PathBuf> {
    static NEXT_STAGE: AtomicU64 = AtomicU64::new(0);
    let seq = NEXT_STAGE.fetch_add(1, Ordering::Relaxed);
    let stage = fam_dir.join(format!(".partial-{slug}-{}-{seq}", std::process::id()));
    fs::create_dir(&stage)?;
    Ok(stage)
}

/// Repo-relative adapter files to fetch for non-preset Hugging Face installs.
/// Standard PEFT checkpoints and Thinkingless adapters are covered without
/// pulling full merged-model shards from repos that also ship them.
const ADAPTER_INCLUDE_PATTERNS: [&str; 12] = [
    "adapter_config.json",
    "adapter_model*.safetensors",
    "adapter_model*.json",
    "**/adapter_config.json",
    "**/adapter_model*.safetensors",
    "**/adapter_model*.json",
    "meta.json",
    "**/meta.json",
    "*lora*.safetensors",
    "*lora*.json",
    "**/*lora*.safetensors",
    "**/*lora*.json",
];

fn hf_download_args(
    repo: &str,
    files: &[&str],
    includes: &[&str],
    local_dir: &Path,
) -> Vec<OsString> {
    let mut args: Vec<OsString> = vec!["download".into(), repo.into()];
    args.extend(files.iter().map(OsString::from));
    for pattern in includes {
        args.push("--include".into());
        args.push((*pattern).into());
    }
    args.push("--local-dir".into());
    args.push(local_dir.as_os_str().to_owned());
    args
}

fn preset_download_files(preset: &LoraPreset) -> [&'static str; 2] {
    [preset.weights_file, preset.config_file]
}

/// Exact argument vector for downloading the two curated preset files.
pub(crate) fn preset_hf_download_args(preset: &LoraPreset, local_dir: &Path) -> Vec<OsString> {
    hf_download_args(preset.repo, &preset_download_files(preset), &[], local_dir)
}

pub(crate) fn custom_hf_download_args(repo: &str, local_dir: &Path) -> Vec<OsString> {
    hf_download_args(repo, &[], &ADAPTER_INCLUDE_PATTERNS, local_dir)
}

fn run_hf_download(repo: &str, args: &[OsString]) -> io::Result<()> {
    let run = |cmd: &str| Command::new(cmd).args(args).status();
    let status = match run("hf") {
        Err(e) if e.kind() == io::ErrorKind::NotFound => run("huggingface-cli")?,
        value => value?,
    };
    if !status.success() {
        return Err(io::Error::other(format!(
            "Hugging Face download failed for {repo}"
        )));
    }
    Ok(())
}

fn local_basename(repo_path: &str) -> io::Result<&str> {
    Path::new(repo_path)
        .file_name()
        .and_then(OsStr::to_str)
        .filter(|name| !name.is_empty() && *name != "." && *name != "..")
        .ok_or_else(|| io::Error::other(format!("invalid preset file path: {repo_path}")))
}

fn move_downloaded_file(download_dir: &Path, stage: &Path, repo_path: &str) -> io::Result<()> {
    let name = local_basename(repo_path)?;
    let src = download_dir.join(repo_path);
    fs::rename(&src, stage.join(name)).map_err(|e| {
        io::Error::other(format!(
            "downloaded preset file missing ({}): {e}",
            src.display()
        ))
    })
}

fn download_preset_files(preset: &LoraPreset, stage: &Path) -> io::Result<()> {
    let download_dir = stage.join(".hf-download");
    fs::create_dir(&download_dir)?;
    let args = preset_hf_download_args(preset, &download_dir);
    run_hf_download(preset.repo, &args)?;
    for repo_path in preset_download_files(preset) {
        move_downloaded_file(&download_dir, stage, repo_path)?;
    }
    fs::remove_dir_all(&download_dir)
}

fn download_hf_adapter(repo: &str, stage: &Path) -> io::Result<()> {
    let args = custom_hf_download_args(repo, stage);
    run_hf_download(repo, &args)
}

fn verify_file_sha256(path: &Path, expected: &str, role: &str) -> io::Result<()> {
    let bytes = fs::read(path).map_err(|e| {
        io::Error::other(format!(
            "downloaded {role} missing ({}): {e}",
            path.display()
        ))
    })?;
    let actual = sha256_hex(&bytes);
    if actual != expected {
        return Err(io::Error::other(format!(
            "downloaded {role} checksum mismatch: expected {expected}, got {actual}"
        )));
    }
    Ok(())
}

fn write_manifest(stage: &Path, manifest: &LoraManifest) -> io::Result<()> {
    let mut encoded = serde_json::to_vec_pretty(manifest).map_err(io::Error::other)?;
    encoded.push(b'\n');
    fs::write(stage.join(MANIFEST_FILE), encoded)
}

fn build_manifest(
    kind: ModelKind,
    slug: String,
    label: String,
    source: String,
    weights_sha256: String,
    default_scale: f32,
    summary: &AdapterSummary,
) -> LoraManifest {
    LoraManifest {
        version: MANIFEST_VERSION,
        model_kind: family_slug(kind).to_owned(),
        slug,
        label,
        source,
        weights_file: summary.weights_file.clone(),
        weights_sha256,
        default_scale,
        pair_count: summary.pair_count,
        max_rank: summary.max_rank,
    }
}

/// Download, checksum-verify, validate, and atomically install a curated preset.
pub(crate) fn install_preset(models_dir: &Path, preset: &LoraPreset) -> io::Result<InstalledLora> {
    validate_slug(preset.slug).map_err(io::Error::other)?;
    validate_hf_repo(preset.repo)?;
    let fam_dir = family_dir(models_dir, preset.kind);
    let target = fam_dir.join(preset.slug);
    if target.exists() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!(
                "LoRA '{}' is already installed for {}",
                preset.slug,
                family_label(preset.kind)
            ),
        ));
    }
    fs::create_dir_all(&fam_dir)?;
    let stage = create_staging_dir(&fam_dir, preset.slug)?;
    let result = (|| {
        download_preset_files(preset, &stage)?;
        verify_file_sha256(
            &stage.join(local_basename(preset.weights_file)?),
            preset.weights_sha256,
            preset.weights_file,
        )?;
        verify_file_sha256(
            &stage.join(local_basename(preset.config_file)?),
            preset.config_sha256,
            preset.config_file,
        )?;
        let summary = validate_adapter_for_family(&stage, preset.kind).map_err(io::Error::other)?;
        let manifest = build_manifest(
            preset.kind,
            preset.slug.to_owned(),
            preset.label.to_owned(),
            format!("hf:{}", preset.repo),
            preset.weights_sha256.to_owned(),
            preset.default_scale,
            &summary,
        );
        write_manifest(&stage, &manifest)?;
        fs::rename(&stage, &target)?;
        Ok(InstalledLora {
            path: target,
            kind: preset.kind,
            manifest,
        })
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&stage);
    }
    result
}

/// Validate a local adapter directory or `.safetensors` file FIRST, then copy and install atomically.
pub(crate) fn install_from_local(
    models_dir: &Path,
    kind: ModelKind,
    src: &Path,
    slug: Option<&str>,
    label: Option<&str>,
) -> io::Result<InstalledLora> {
    // Fail-closed BEFORE creating any target/family directory or staging dir.
    let summary = validate_adapter_for_family(src, kind).map_err(io::Error::other)?;
    let slug = if let Some(explicit) = slug {
        validate_slug(explicit).map_err(io::Error::other)?;
        explicit.to_owned()
    } else {
        let raw = if src.is_file() {
            src.file_stem()
        } else {
            src.file_name()
        }
        .and_then(OsStr::to_str)
        .unwrap_or("adapter");
        let candidate = sanitize_slug(raw);
        validate_slug(&candidate).map_err(io::Error::other)?;
        candidate
    };
    let label = label.map_or_else(|| derive_label(&slug), str::to_owned);
    let fam_dir = family_dir(models_dir, kind);
    let target = fam_dir.join(&slug);
    if target.exists() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!(
                "LoRA '{slug}' is already installed for {}",
                family_label(kind)
            ),
        ));
    }
    fs::create_dir_all(&fam_dir)?;
    let stage = create_staging_dir(&fam_dir, &slug)?;
    let result = (|| {
        let staged_weights = stage.join(&summary.weights_file);
        fs::copy(&summary.weights_path, &staged_weights)?;
        if let Some(cfg_path) = &summary.config_path {
            if let Some(cfg_name) = cfg_path.file_name() {
                fs::copy(cfg_path, stage.join(cfg_name))?;
            }
        }
        let weights_sha256 = sha256_hex(&fs::read(&staged_weights)?);
        let manifest = build_manifest(
            kind,
            slug.clone(),
            label,
            format!("local:{}", src.display()),
            weights_sha256,
            1.0,
            &summary,
        );
        write_manifest(&stage, &manifest)?;
        fs::rename(&stage, &target)?;
        Ok(InstalledLora {
            path: target,
            kind,
            manifest,
        })
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&stage);
    }
    result
}

/// Download a custom Hugging Face repo into staging, validate against `kind`, and install atomically.
pub(crate) fn install_from_hf(
    models_dir: &Path,
    kind: ModelKind,
    repo: &str,
    slug: Option<&str>,
) -> io::Result<InstalledLora> {
    let (_, repo_name) = validate_hf_repo(repo)?;
    let slug = if let Some(explicit) = slug {
        validate_slug(explicit).map_err(io::Error::other)?;
        explicit.to_owned()
    } else {
        let candidate = sanitize_slug(repo_name);
        validate_slug(&candidate).map_err(io::Error::other)?;
        candidate
    };
    let label = derive_label(&slug);
    let fam_dir = family_dir(models_dir, kind);
    let target = fam_dir.join(&slug);
    if target.exists() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!(
                "LoRA '{slug}' is already installed for {}",
                family_label(kind)
            ),
        ));
    }
    fs::create_dir_all(&fam_dir)?;
    let stage = create_staging_dir(&fam_dir, &slug)?;
    let result = (|| {
        download_hf_adapter(repo, &stage)?;
        let summary = validate_adapter_for_family(&stage, kind).map_err(io::Error::other)?;
        let weights_sha256 = sha256_hex(&fs::read(&summary.weights_path)?);
        let manifest = build_manifest(
            kind,
            slug.clone(),
            label,
            format!("hf:{repo}"),
            weights_sha256,
            1.0,
            &summary,
        );
        write_manifest(&stage, &manifest)?;
        fs::rename(&stage, &target)?;
        Ok(InstalledLora {
            path: target,
            kind,
            manifest,
        })
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&stage);
    }
    result
}
