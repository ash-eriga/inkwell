//! Self-updater for `inkwell` (`inkwell update [--check | --rollback | --version <tag>]`).
//!
//! Downloads prebuilt release bundles from GitHub Releases, verifies SHA-256 against
//! `SHA256SUMS`, inspects the archive manifest, extracts into
//! `~/.local/share/inkwell/versions/<tag>/`, and atomically swaps
//! `~/.local/share/inkwell/current`.
//!
//! `SHA256SUMS` is fetched from the same GitHub release as the archive. Hashing
//! it with the in-process SHA-256 only protects against download corruption or
//! truncation; it is not an out-of-band signature and does not authenticate the
//! release publisher.

mod verify;
mod install;
#[cfg(test)]
mod tests;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use verify::{
    validate_tag, validate_tar_manifest, tar_command, data_root, bin_wrapper_path, fetch_latest_tag,
    download_file, verify_sha256,
};
use install::{write_wrapper, rollback, activate, prune_old_versions};

const REPO: &str = "ash-eriga/inkwell";
const CURRENT_VERSION: &str = concat!("v", env!("CARGO_PKG_VERSION"));
const ASSET_SUFFIX: &str = "linux-x86_64-cuda12.tar.gz";

/// Removes a directory tree on drop unless disarmed, so every error path after
/// staging or temporary-install setup leaves no partial directories behind.
struct DirCleanup {
    path: PathBuf,
    armed: bool,
}

impl DirCleanup {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for DirCleanup {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

/// Staging directory for one update attempt. PID plus a process-local counter
/// keep concurrent attempts for the same tag from sharing a directory that one
/// attempt's cleanup guard could delete out from under the other.
fn staging_dir(root: &Path, tag: &str) -> PathBuf {
    static ATTEMPTS: AtomicU64 = AtomicU64::new(0);
    let attempt = ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    root.join("staging").join(format!("{tag}-{}-{attempt}", std::process::id()))
}

/// Entry point for `inkwell update [--check | --rollback | --refresh-wrapper | --version <tag>]`.
#[expect(clippy::too_many_lines, reason = "keeps the update transaction in one place")]
pub fn run_update(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let mut check_only = false;
    let mut do_rollback = false;
    let mut refresh_only = false;
    let mut target_tag: Option<String> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--check" => check_only = true,
            "--rollback" => do_rollback = true,
            "--refresh-wrapper" => refresh_only = true,
            "--version" => {
                let v = args
                    .next()
                    .ok_or_else(|| "missing value for --version".to_owned())?;
                target_tag = Some(if v.starts_with('v') {
                    v
                } else {
                    format!("v{v}")
                });
            }
            "-h" | "--help" => {
                println!(
                    "Usage: inkwell update [--check | --rollback | --refresh-wrapper | --version <tag>]\n\
                     \n\
                     Options:\n\
                       --check            Check for a newer release without installing\n\
                       --rollback         Switch back to the previously installed version\n\
                       --refresh-wrapper  Rewrite ~/.local/bin/inkwell for the active version\n\
                       --version <tag>    Install a specific release tag (e.g. v0.2.0)\n\
                     \n\
                     Supported releases: v0.2.0 and newer. Legacy bundles (v0.1.x and\n\
                     earlier) contain library symlinks and must be installed manually.\n\
                     \n\
                     Note: SHA256SUMS is downloaded from the same GitHub release as the\n\
                     archive. It detects download corruption, not a compromised release\n\
                     or account; only install releases you trust."
                );
                return Ok(());
            }
            other => return Err(format!("unknown option for update: {other}")),
        }
    }

    if usize::from(check_only)
        + usize::from(do_rollback)
        + usize::from(refresh_only)
        + usize::from(target_tag.is_some())
        > 1
    {
        return Err("choose only one update option".to_owned());
    }
    let root = data_root()?;
    if refresh_only {
        let wrapper = write_wrapper(&root)?;
        println!("Refreshed inkwell wrapper ({}).", wrapper.display());
        return Ok(());
    }
    if do_rollback {
        return rollback(&root);
    }

    let tag = match target_tag {
        Some(t) => t,
        None => fetch_latest_tag()?,
    };
    validate_tag(&tag)?;

    if check_only {
        if tag == CURRENT_VERSION {
            println!("inkwell {CURRENT_VERSION} is up to date.");
        } else {
            println!("Update available: {CURRENT_VERSION} -> {tag} (run 'inkwell update')");
        }
        return Ok(());
    }

    if tag == CURRENT_VERSION && root.join("versions").join(&tag).join("inkwell").is_file() {
        println!("inkwell {CURRENT_VERSION} is already up to date.");
        return Ok(());
    }

    let asset = format!("inkwell-{tag}-{ASSET_SUFFIX}");
    let base_url = format!("https://github.com/{REPO}/releases/download/{tag}");
    let staging = staging_dir(&root, &tag);
    let _ = fs::remove_dir_all(&staging);
    fs::create_dir_all(&staging).map_err(|e| format!("failed to create staging dir: {e}"))?;
    let _staging_guard = DirCleanup::new(staging.clone());

    let tarball = staging.join(&asset);
    let sums = staging.join("SHA256SUMS");

    println!("Downloading {asset}...");
    download_file(&format!("{base_url}/{asset}"), &tarball, true)?;
    download_file(&format!("{base_url}/SHA256SUMS"), &sums, false)?;

    println!("Verifying SHA-256...");
    verify_sha256(&tarball, &sums, &asset)?;

    println!("Inspecting release archive...");
    validate_tar_manifest(&tarball)?;

    let versions = root.join("versions");
    fs::create_dir_all(&versions)
        .map_err(|e| format!("failed to create {}: {e}", versions.display()))?;
    let dest = versions.join(&tag);
    let tmp_dest = versions.join(format!(".{tag}.tmp-{}", std::process::id()));
    let backup_dest = versions.join(format!(".{tag}.old-{}", std::process::id()));
    let mut tmp_guard = DirCleanup::new(tmp_dest.clone());
    let _ = fs::remove_dir_all(&tmp_dest);
    let _ = fs::remove_dir_all(&backup_dest);
    fs::create_dir_all(&tmp_dest)
        .map_err(|e| format!("failed to create {}: {e}", tmp_dest.display()))?;

    let status = tar_command()
        .args(["-xzf"])
        .arg(&tarball)
        .args(["-C"])
        .arg(&tmp_dest)
        .status()
        .map_err(|e| format!("failed to run tar: {e}"))?;
    if !status.success() {
        return Err("failed to extract release archive".to_owned());
    }
    if !fs::symlink_metadata(tmp_dest.join("inkwell")).is_ok_and(|m| m.is_file()) {
        return Err("invalid release archive: missing inkwell binary".to_owned());
    }

    // The verified bundle is complete before it appears at versions/<tag>.
    // Keep any prior install in a backup until the replacement rename succeeds.
    if dest.exists() {
        fs::rename(&dest, &backup_dest)
            .map_err(|e| format!("failed to move aside existing install: {e}"))?;
    }
    if let Err(e) = fs::rename(&tmp_dest, &dest) {
        if backup_dest.exists() {
            let _ = fs::rename(&backup_dest, &dest);
        }
        return Err(format!("failed to install verified release: {e}"));
    }
    tmp_guard.disarm();
    let _ = fs::remove_dir_all(&backup_dest);

    activate(&root, &Path::new("versions").join(&tag), &bin_wrapper_path()?)?;
    prune_old_versions(&root, &tag);

    println!("Updated inkwell to {tag} ({}).", dest.display());
    Ok(())
}
