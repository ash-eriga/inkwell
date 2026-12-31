use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use crate::sha256::sha256_hex;
use inkwell_core::ModelKind;
use super::{detect_model, qwen4_label};

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Preset {
    pub(crate) repo: &'static str,
    pub(crate) disk_mib: u64,
    pub(crate) index_sha256: &'static str,
    pub(crate) kind: ModelKind,
}

impl Preset {
    pub(crate) const fn new(repo: &'static str, disk_mib: u64, index_sha256: &'static str, kind: ModelKind) -> Self {
        Self { repo, disk_mib, index_sha256, kind }
    }

    pub(crate) fn label(&self) -> String {
        let name = self.repo.split('/').next_back().unwrap_or(self.repo);
        match self.kind {
            ModelKind::Qwen4_35BA3B => qwen4_label(&name.to_ascii_lowercase()),
            ModelKind::Inkling2Mini => name.to_owned(),
        }
    }
}

pub(crate) const PRESETS: [Preset; 4] = [
    Preset::new("Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB", 22206, "6fec6becc439611f7d595296243c1391e456eb3ec2698e84b09e1a53bf219643", ModelKind::Qwen4_35BA3B),
    Preset::new("vcruz305/Inkling-2-Mini-SAGE-REXL3-2.26bpw", 8500, "2d6289f043f8ba8e99cfcffad03ce3c866f812a2a683ba6cf13e7f31cf5984cc", ModelKind::Inkling2Mini),
    Preset::new("vcruz305/Inkling-2-Mini-SAGE-REXL3-2.92bpw", 10752, "e08f8a1bd22ec73339f434fcf863f730f1345c50da14542ba1de5b9f5f4334a6", ModelKind::Inkling2Mini),
    Preset::new("vcruz305/Inkling-2-Mini-SAGE-REXL3-4.23bpw", 14848, "ff7459c15c3bcfc80fc72a0f167693532cf7ba3e1084f5e9320d61e763806567", ModelKind::Inkling2Mini),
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

pub(crate) fn download(dir: &Path, preset: &Preset) -> std::io::Result<PathBuf> {
    use std::io::Error;
    let repo = preset.repo;
    let valid = |part: &str| !part.is_empty() && !part.starts_with('.') && !part.starts_with('-')
        && part.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b));
    let (owner, name) = repo.split_once('/').filter(|(o, n)| valid(o) && valid(n))
        .ok_or_else(|| Error::other("expected a Hugging Face owner/repo"))?;
    std::fs::create_dir_all(dir)?;
    sweep_stale_staging_dirs(dir);
    if disk_mib(dir).is_some_and(|free| free < preset.disk_mib) {
        return Err(Error::other("not enough free model disk space"));
    }
    let slug = format!("{owner}--{name}");
    let target = dir.join(match preset.kind {
        ModelKind::Qwen4_35BA3B => name.to_ascii_lowercase(),
        ModelKind::Inkling2Mini => slug.clone(),
    });
    if target.exists() { return Err(Error::other("checkpoint destination already exists")); }
    let stage = dir.join(format!("{slug}.partial.{}", std::process::id()));
    std::fs::create_dir(&stage)?;
    let result = (|| {
        // `hf` stays PATH-resolved on purpose: users install it with pipx, uv, or
        // a per-project venv, so pinning /usr/bin would break those setups. The
        // downloaded data is verified below, not the CLI.
        let run = |cmd| std::process::Command::new(cmd).args(["download", repo, "--local-dir"])
            .arg(&stage).status();
        let status = match run("hf") {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => run("huggingface-cli")?,
            value => value?,
        };
        if !status.success() { return Err(Error::other("Hugging Face download failed")); }
        if index_hash(&stage).as_deref() != Some(preset.index_sha256) {
            return Err(Error::other("downloaded index does not match curated checksum"));
        }
        verify_shards(&stage)?;
        detect_model(&stage).map_err(Error::other)?;
        std::fs::rename(&stage, &target)?;
        Ok(target)
    })();
    if result.is_err() { let _ = std::fs::remove_dir_all(stage); }
    result
}

/// Grace period before a staging directory with no live owner can be removed.
const STAGING_GRACE_SECS: u64 = 60;

fn sweep_stale_staging_dirs(dir: &Path) {
    #[cfg(target_os = "linux")]
    sweep_stale_staging_dirs_in(dir, Path::new("/proc"));
    #[cfg(not(target_os = "linux"))]
    let _ = dir;
}

#[cfg(target_os = "linux")]
fn sweep_stale_staging_dirs_in(dir: &Path, proc_root: &Path) {
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            if !entry.file_type().is_ok_and(|kind| kind.is_dir()) { continue; }
            let name = entry.file_name();
            let Some((slug, pid)) = name.to_str().and_then(|v| v.rsplit_once(".partial.").or_else(|| v.rsplit_once(".old."))) else { continue; };
            let Some(pid) = pid.parse::<u32>().ok().filter(|&n| n != 0) else { continue; };
            if !slug.contains("--") { continue; }
            // A recycled PID looks alive even though the original inkwell process
            // is gone. Require both an elapsed grace period (so a just-spawned
            // download is never raced) and confirmed non-ownership: either the
            // PID is gone or its readable cmdline no longer names inkwell.
            if !staging_dir_expired(&entry) { continue; }
            if process_may_be_inkwell_in(proc_root, pid) { continue; }
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

#[cfg(target_os = "linux")]
fn staging_dir_expired(entry: &std::fs::DirEntry) -> bool {
    entry.metadata().and_then(|m| m.modified()).is_ok_and(|mtime| {
        std::time::SystemTime::now()
            .duration_since(mtime)
            .is_ok_and(|age| age >= std::time::Duration::from_secs(STAGING_GRACE_SECS))
    })
}

#[cfg(target_os = "linux")]
const INKWELL_CMDLINE: &[u8] = b"inkwell";

#[cfg(target_os = "linux")]
fn pid_confirmed_dead(pid: u32) -> bool {
    let Ok(pid) = i32::try_from(pid) else { return true; };
    if pid <= 0 { return true; }
    // SAFETY: signal 0 only checks whether the process exists and is accessible.
    if unsafe { libc::kill(pid, 0) } == 0 {
        return false;
    }
    std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
}

#[cfg(target_os = "linux")]
fn process_may_be_inkwell_in(proc_root: &Path, pid: u32) -> bool {
    match std::fs::read(proc_root.join(pid.to_string()).join("cmdline")) {
        Ok(cmdline) => cmdline
            .split(|&b| b == 0)
            .any(|arg| arg.windows(INKWELL_CMDLINE.len()).any(|window| window == INKWELL_CMDLINE)),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => !pid_confirmed_dead(pid),
        // Unreadable procfs entries (EACCES, EIO, etc.) do not prove the owner is gone.
        Err(_) => true,
    }
}

/// Verify every weight shard named by the curated index exists as a non-empty
/// regular file inside `stage`. Presets carry only the index digest, so shard
/// bytes are checked for presence and size rather than a per-shard checksum.
fn verify_shards(stage: &Path) -> std::io::Result<()> {
    use std::io::Error;
    let index = std::fs::read(stage.join("model.safetensors.index.json"))?;
    let parsed: serde_json::Value = serde_json::from_slice(&index)
        .map_err(|e| Error::other(format!("invalid model index JSON: {e}")))?;
    let weights = parsed
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| Error::other("model index is missing weight_map"))?;
    let mut shards = BTreeSet::new();
    for value in weights.values() {
        let Some(name) = value.as_str() else {
            return Err(Error::other("model index weight_map entry is not a shard name"));
        };
        if !shards.insert(name) { continue; }
        if name.is_empty()
            || name.starts_with('/')
            || name.contains('\\')
            || name.split('/').any(|part| part.is_empty() || part == "." || part == "..")
        {
            return Err(Error::other(format!("model index names an unsafe shard path: {name}")));
        }
        let path = stage.join(name);
        let meta = std::fs::symlink_metadata(&path)
            .map_err(|e| Error::other(format!("model shard {name} is missing: {e}")))?;
        if !meta.file_type().is_file() {
            return Err(Error::other(format!("model shard {name} is not a regular file")));
        }
        if meta.len() == 0 {
            return Err(Error::other(format!("model shard {name} is empty")));
        }
    }
    if shards.is_empty() {
        return Err(Error::other("model index has no weight shards"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::verify_shards;
    use std::fs;
    use std::path::PathBuf;

    fn fixture(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("inkwell-download-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create fixture");
        dir
    }

    #[test]
    fn shard_verification_requires_present_non_empty_regular_files() {
        let stage = fixture("shards");
        let index = serde_json::json!({
            "weight_map": {
                "layer.0.weight": "model-00001.safetensors",
                "layer.1.weight": "model-00001.safetensors",
                "layer.2.weight": "model-00002.safetensors"
            }
        });
        fs::write(stage.join("model.safetensors.index.json"), index.to_string()).expect("write index");
        assert!(verify_shards(&stage).is_err(), "missing shards must fail");
        fs::write(stage.join("model-00001.safetensors"), b"x").expect("write shard 1");
        assert!(verify_shards(&stage).is_err(), "missing shard 2 must fail");
        fs::write(stage.join("model-00002.safetensors"), b"").expect("write empty shard 2");
        assert!(verify_shards(&stage).is_err(), "empty shard must fail");
        fs::write(stage.join("model-00002.safetensors"), b"y").expect("write shard 2");
        assert!(verify_shards(&stage).is_ok());
        fs::remove_dir_all(&stage).expect("clean fixture");
    }

    #[test]
    fn shard_verification_rejects_traversal_and_non_regular_shards() {
        let stage = fixture("shards-unsafe");
        for bad in ["../escape.safetensors", "/etc/passwd", "sub/../x.safetensors"] {
            let index = serde_json::json!({ "weight_map": { "w": bad } });
            fs::write(stage.join("model.safetensors.index.json"), index.to_string()).expect("write index");
            assert!(verify_shards(&stage).is_err(), "unsafe shard {bad} must fail");
        }
        let target = stage.join("real.safetensors");
        fs::write(&target, b"not empty").expect("write target");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&target, stage.join("link.safetensors")).expect("symlink shard");
            let index = serde_json::json!({ "weight_map": { "w": "link.safetensors" } });
            fs::write(stage.join("model.safetensors.index.json"), index.to_string()).expect("write index");
            assert!(verify_shards(&stage).is_err(), "symlink shard must fail");
        }
        fs::create_dir(stage.join("dir.safetensors")).expect("create dir shard");
        let index = serde_json::json!({ "weight_map": { "w": "dir.safetensors" } });
        fs::write(stage.join("model.safetensors.index.json"), index.to_string()).expect("write index");
        assert!(verify_shards(&stage).is_err(), "directory shard must fail");
        let index = serde_json::json!({ "weight_map": { "w": "real.safetensors" } });
        fs::write(stage.join("model.safetensors.index.json"), index.to_string()).expect("write index");
        assert!(verify_shards(&stage).is_ok());
        fs::remove_dir_all(&stage).expect("clean fixture");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sweep_removes_only_expired_dirs_not_owned_by_inkwell() {
        use super::{sweep_stale_staging_dirs, STAGING_GRACE_SECS};
        use std::time::{Duration, SystemTime};

        let dir = fixture("sweep");
        let make = |name: &str| {
            let path = dir.join(name);
            fs::create_dir(&path).expect("create stage dir");
            path
        };
        let dead_expired = make("owner--dead.partial.999999");
        let fresh_dead = make("owner--fresh.partial.999999");
        let live_expired = make(&format!("owner--live.partial.{}", std::process::id()));
        let old = SystemTime::now() - Duration::from_secs(STAGING_GRACE_SECS * 4);
        for path in [&dead_expired, &live_expired] {
            let handle = fs::File::open(path).expect("open dir");
            handle.set_modified(old).expect("age dir");
        }
        let _ = fresh_dead;

        sweep_stale_staging_dirs(&dir);

        assert!(!dead_expired.exists(), "expired dead-pid staging dir must be removed");
        assert!(fresh_dead.exists(), "fresh dead-pid staging dir must survive the grace period");
        assert!(live_expired.exists(), "staging dir owned by live inkwell must survive");
        fs::remove_dir_all(&dir).expect("clean fixture");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sweep_treats_unreadable_procfs_as_live_and_cleans_confirmed_dead_pid() {
        use super::{sweep_stale_staging_dirs_in, STAGING_GRACE_SECS};
        use std::time::{Duration, SystemTime};

        let dir = fixture("sweep-procfs");
        let fake_proc = fixture("fake-proc");
        let my_pid = std::process::id();
        // Use a directory at cmdline so std::fs::read fails with EISDIR even under root.
        let unreadable_pid = 999_998u32;
        fs::create_dir_all(fake_proc.join(unreadable_pid.to_string()).join("cmdline")).expect("create unreadable cmdline");

        let dead_pid = 999_999u32;
        let old = SystemTime::now() - Duration::from_secs(STAGING_GRACE_SECS * 4);
        let make_expired = |name: &str| {
            let path = dir.join(name);
            fs::create_dir(&path).expect("create stage dir");
            fs::File::open(&path).expect("open dir").set_modified(old).expect("age dir");
            path
        };
        let missing_proc_live = make_expired(&format!("owner--nonproc.partial.{my_pid}"));
        let unreadable_entry = make_expired(&format!("owner--unreadable.partial.{unreadable_pid}"));
        let dead_expired = make_expired(&format!("owner--dead.partial.{dead_pid}"));

        sweep_stale_staging_dirs_in(&dir, &fake_proc);

        assert!(missing_proc_live.exists(), "live pid with ENOENT cmdline must survive");
        assert!(unreadable_entry.exists(), "unreadable procfs entry must be treated as live");
        assert!(!dead_expired.exists(), "confirmed dead pid with missing cmdline must be removed");

        let recycled_proc = fake_proc.join(my_pid.to_string());
        fs::create_dir_all(&recycled_proc).expect("create recycled proc dir");
        fs::write(recycled_proc.join("cmdline"), b"other-tool\0--arg\0").expect("write non-inkwell cmdline");
        sweep_stale_staging_dirs_in(&dir, &fake_proc);
        assert!(!missing_proc_live.exists(), "readable non-inkwell cmdline must allow removal");

        fs::remove_dir_all(&dir).expect("clean fixture");
        fs::remove_dir_all(&fake_proc).expect("clean fake proc");
    }
}
