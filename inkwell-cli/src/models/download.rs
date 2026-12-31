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
    download_with(dir, preset, lock_staging_dir)
}

fn download_with(
    dir: &Path,
    preset: &Preset,
    lock_dir: fn(&Path) -> std::io::Result<Option<std::fs::File>>,
) -> std::io::Result<PathBuf> {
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
        // Hold an exclusive advisory lock on the staging directory for the whole
        // download; the kernel releases it when this process exits, so a sweep can
        // recognize live ownership without trusting PID or command-line identity.
        // Keep this inside the closure so a lock failure takes the cleanup path.
        let _stage_lock = lock_dir(&stage)?;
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

/// Take the exclusive non-blocking lock that marks a staging directory as owned
/// by a live download. Returns `Ok(None)` only when the filesystem cannot lock
/// directories (sweeps fail closed there); resource exhaustion such as `ENOLCK`
/// propagates so the download fails and cleans up instead of running unlocked.
#[cfg(unix)]
fn lock_staging_dir(stage: &Path) -> std::io::Result<Option<std::fs::File>> {
    use std::os::fd::AsRawFd;
    let file = std::fs::File::open(stage)?;
    // SAFETY: `file` owns a valid open directory descriptor for the call.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
        return Ok(Some(file));
    }
    let err = std::io::Error::last_os_error();
    lock_error_outcome(err)
}

/// Only filesystems that cannot lock directories may proceed unlocked;
/// resource exhaustion such as `ENOLCK` stays fatal.
#[cfg(unix)]
fn lock_error_outcome(err: std::io::Error) -> std::io::Result<Option<std::fs::File>> {
    match err.raw_os_error() {
        Some(libc::EOPNOTSUPP | libc::ENOSYS) => Ok(None),
        _ => Err(err),
    }
}

#[cfg(not(unix))]
fn lock_staging_dir(stage: &Path) -> std::io::Result<Option<std::fs::File>> {
    let _ = stage;
    Ok(None)
}

/// Grace period before an unlocked staging directory can be removed.
const STAGING_GRACE_SECS: u64 = 60;

fn sweep_stale_staging_dirs(dir: &Path) {
    #[cfg(target_os = "linux")]
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            if !entry.file_type().is_ok_and(|kind| kind.is_dir()) { continue; }
            let name = entry.file_name();
            let Some((slug, pid)) = name.to_str().and_then(|v| v.rsplit_once(".partial.").or_else(|| v.rsplit_once(".old."))) else { continue; };
            if !slug.contains("--") || pid.parse::<u32>().ok().is_none_or(|n| n == 0) { continue; }
            // A long download can write inside subdirectories without touching
            // the staging directory's mtime, so age only makes a directory
            // eligible; holding the lock proves no live downloader owns it.
            if !staging_dir_expired(&entry) { continue; }
            // A held lock or any lock failure means ownership is live or unknown.
            let Ok(Some(_lock)) = lock_staging_dir(&entry.path()) else { continue; };
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = dir;
}

#[cfg(target_os = "linux")]
fn staging_dir_expired(entry: &std::fs::DirEntry) -> bool {
    entry.metadata().and_then(|m| m.modified()).is_ok_and(|mtime| {
        std::time::SystemTime::now()
            .duration_since(mtime)
            .is_ok_and(|age| age >= std::time::Duration::from_secs(STAGING_GRACE_SECS))
    })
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
    fn sweep_keeps_locked_and_fresh_staging_dirs_and_removes_expired_unlocked() {
        use super::{lock_staging_dir, sweep_stale_staging_dirs, STAGING_GRACE_SECS};
        use std::time::{Duration, SystemTime};

        let dir = fixture("sweep");
        let make = |name: &str| {
            let path = dir.join(name);
            fs::create_dir(&path).expect("create stage dir");
            path
        };
        let old = SystemTime::now() - Duration::from_secs(STAGING_GRACE_SECS * 4);
        let age = |path: &std::path::Path| {
            fs::File::open(path).expect("open dir").set_modified(old).expect("age dir");
        };

        // A live download holds the exclusive lock for its whole lifetime.
        let locked = make("owner--locked.partial.101");
        age(&locked);
        let lock = lock_staging_dir(&locked).expect("lock staging dir");
        let Some(lock) = lock else {
            // Filesystems without directory locks (EOPNOTSUPP) make the sweep
            // fail closed: the expired fixture must survive untouched.
            sweep_stale_staging_dirs(&dir);
            assert!(locked.exists(), "unsupported locking must retain the expired fixture");
            fs::remove_dir_all(&dir).expect("clean fixture");
            return;
        };
        // An unlocked directory is stale after the grace period, even when its
        // PID suffix names a live process whose command line mentions inkwell.
        let unlocked_live_pid = make(&format!("owner--livepid.partial.{}", std::process::id()));
        age(&unlocked_live_pid);
        let dead = make("owner--dead.partial.102");
        age(&dead);
        let fresh = make("owner--fresh.partial.102");

        sweep_stale_staging_dirs(&dir);

        assert!(locked.exists(), "locked active staging dir must survive regardless of age");
        assert!(!unlocked_live_pid.exists(), "unlocked expired staging dir must be removed");
        assert!(!dead.exists(), "expired unlocked staging dir must be removed");
        assert!(fresh.exists(), "fresh staging dir must survive the grace period");

        drop(lock);
        sweep_stale_staging_dirs(&dir);
        assert!(!locked.exists(), "expired staging dir must be removed after its owner exits");

        fs::remove_dir_all(&dir).expect("clean fixture");
    }

    #[cfg(unix)]
    #[test]
    fn enolck_lock_failure_stops_download_before_hf_and_cleans_stage() {
        use super::{download_with, Preset};
        use inkwell_core::ModelKind;
        use std::io::Error;

        let dir = fixture("enolck");
        let preset = Preset {
            repo: "owner/name",
            disk_mib: 0,
            index_sha256: "00",
            kind: ModelKind::Inkling2Mini,
        };
        let err = download_with(&dir, &preset, |_| {
            Err(Error::from_raw_os_error(libc::ENOLCK))
        })
        .expect_err("ENOLCK must stop the download instead of running hf unlocked");
        assert_eq!(err.raw_os_error(), Some(libc::ENOLCK), "unexpected error: {err}");
        let leftovers: Vec<_> = fs::read_dir(&dir)
            .expect("read model dir")
            .flatten()
            .map(|entry| entry.file_name())
            .collect();
        assert!(leftovers.is_empty(), "failed lock must remove the staging dir, left: {leftovers:?}");
        fs::remove_dir_all(&dir).expect("clean fixture");
    }

    #[cfg(unix)]
    #[test]
    fn lock_error_mapping_propagates_enolck_and_allows_unsupported_locking() {
        use super::lock_error_outcome;
        use std::io::Error;

        let enolck = lock_error_outcome(Error::from_raw_os_error(libc::ENOLCK))
            .expect_err("ENOLCK must propagate as a download error");
        assert_eq!(enolck.raw_os_error(), Some(libc::ENOLCK));
        for errno in [libc::EOPNOTSUPP, libc::ENOSYS] {
            let outcome = lock_error_outcome(Error::from_raw_os_error(errno))
                .unwrap_or_else(|e| panic!("errno {errno} must be treated as unsupported: {e}"));
            assert!(outcome.is_none(), "errno {errno} must return Ok(None)");
        }
    }
}
