//! Local model discovery: which EXL3 checkpoints sit in `models_dir`, and which
//! family each one is. Nothing here downloads anything (DESIGN §1.1).

use std::path::{Path, PathBuf};

use inkwell_core::ModelKind;

use crate::backend::EngineError;

pub(crate) const PRESETS: [(&str, u64, &str); 3] = [
    ("vcruz305/Inkling-2-Mini-SAGE-REXL3-2.26bpw", 8500, "2d6289f043f8ba8e99cfcffad03ce3c866f812a2a683ba6cf13e7f31cf5984cc"),
    ("vcruz305/Inkling-2-Mini-SAGE-REXL3-2.92bpw", 10752, "e08f8a1bd22ec73339f434fcf863f730f1345c50da14542ba1de5b9f5f4334a6"),
    ("vcruz305/Inkling-2-Mini-SAGE-REXL3-4.23bpw", 14848, "ff7459c15c3bcfc80fc72a0f167693532cf7ba3e1084f5e9320d61e763806567"),
];

pub(crate) fn index_hash(dir: &Path) -> Option<String> {
    std::fs::read(dir.join("model.safetensors.index.json")).ok().map(|b| sha256_hex(&b))
}

pub(crate) fn disk_mib(path: &Path) -> Option<u64> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
        let mut stats = std::mem::MaybeUninit::<libc::statvfs>::uninit();
        // SAFETY: statvfs initializes the output on success.
        let stats = unsafe {
            if libc::statvfs(path.as_ptr(), stats.as_mut_ptr()) != 0 { return None; }
            stats.assume_init()
        };
        Some(stats.f_bavail.saturating_mul(stats.f_frsize) / 1_048_576)
    }
    #[cfg(not(unix))]
    { let _ = path; None }
}

pub(crate) fn download(dir: &Path, repo: &str, size: u64, hash: &str) -> std::io::Result<PathBuf> {
    use std::io::Error;
    let valid = |part: &str| !part.is_empty() && !part.starts_with('.') && !part.starts_with('-')
        && part.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b));
    let (owner, name) = repo.split_once('/').filter(|(o, n)| valid(o) && valid(n))
        .ok_or_else(|| Error::other("expected a Hugging Face owner/repo"))?;
    std::fs::create_dir_all(dir)?;
    sweep_stale_staging_dirs(dir);
    if disk_mib(dir).is_some_and(|free| free < size) {
        return Err(Error::other("not enough free model disk space"));
    }
    let slug = format!("{owner}--{name}");
    let target = dir.join(&slug);
    if target.exists() { return Err(Error::other("checkpoint destination already exists")); }
    let stage = dir.join(format!("{slug}.partial.{}", std::process::id()));
    std::fs::create_dir(&stage)?;
    let result = (|| {
        let run = |cmd| std::process::Command::new(cmd).args(["download", repo, "--local-dir"])
            .arg(&stage).status();
        let status = match run("hf") {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => run("huggingface-cli")?,
            value => value?,
        };
        if !status.success() { return Err(Error::other("Hugging Face download failed")); }
        if index_hash(&stage).as_deref() != Some(hash) {
            return Err(Error::other("downloaded index does not match curated checksum"));
        }
        detect_model(&stage).map_err(Error::other)?;
        std::fs::rename(&stage, &target)?;
        Ok(target)
    })();
    if result.is_err() { let _ = std::fs::remove_dir_all(stage); }
    result
}

fn sweep_stale_staging_dirs(dir: &Path) {
    #[cfg(target_os = "linux")]
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            if !entry.file_type().is_ok_and(|kind| kind.is_dir()) { continue; }
            let name = entry.file_name();
            let Some((slug, pid)) = name.to_str().and_then(|v| v.rsplit_once(".partial.").or_else(|| v.rsplit_once(".old."))) else { continue; };
            if !slug.contains("--") || pid.parse::<u32>().ok().is_none_or(|n| n == 0) { continue; }
            if std::fs::metadata(Path::new("/proc").join(pid)).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound) {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = dir;
}

#[test]
fn sha256_matches_fips_vector() {
    assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

#[expect(clippy::many_single_char_names, reason = "FIPS 180-4 working variables")]
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
        0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
        0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
        0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
        0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
        0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
        0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
        0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let rem = data.len() % 64;
    let pad_len = if rem < 56 { 56 - rem } else { 120 - rem };
    let mut buf = Vec::with_capacity(data.len() + pad_len + 8);
    buf.extend_from_slice(data);
    buf.push(0x80);
    buf.resize(data.len() + pad_len, 0);
    buf.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in buf.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(out, "{word:08x}");
    }
    out
}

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

/// Qwen4 budget variant named by the directory, when it names one.
fn qwen4_variant(name: &str) -> Option<&'static str> {
    for (marker, variant) in [("12gb", "v2-12GB"), ("16gb", "v2-16GB"), ("24gb", "v2-24GB")] {
        if name.contains(marker) {
            return Some(variant);
        }
    }
    None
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
        let label = match qwen4_variant(&name) {
            Some(variant) => format!("Qwen4-35B-A3B ({variant})"),
            None => "Qwen4-35B-A3B".to_owned(),
        };
        return Ok((ModelKind::Qwen4_35BA3B, label));
    }
    Err(EngineError::Unsupported(format!(
        "cannot tell which family {} belongs to: name the directory with 'inkling' or 'qwen4' (the label also reads a '12gb'/'16gb'/'24gb' Qwen4 budget variant)",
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
        assert!(discover_local().is_empty());
        let err = select_or_detect(None).expect_err("empty catalog");
        assert!(err.to_string().contains("no local models"), "{err}");

        std::env::remove_var("INKWELL_MODELS_DIR");
        let _ = fs::remove_dir_all(&root);
    }
}
