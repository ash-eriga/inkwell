use super::REPO;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub(super) fn validate_tag(tag: &str) -> Result<(), String> {
    if !tag.is_empty()
        && tag != "."
        && tag != ".."
        && tag
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Ok(());
    }
    Err(format!("unsafe release tag: {tag}"))
}

pub(super) fn sh_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

#[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
pub(super) fn home_dir() -> Result<PathBuf, String> {
    std::env::var("HOME")
        .map(PathBuf::from)
        .map_err(|_| "HOME environment variable is not set".to_owned())
}

#[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
pub(super) fn data_root() -> Result<PathBuf, String> {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.trim().is_empty() {
            return Ok(PathBuf::from(xdg).join("inkwell"));
        }
    }
    Ok(home_dir()?.join(".local/share/inkwell"))
}

pub(super) fn bin_wrapper_path() -> Result<PathBuf, String> {
    Ok(home_dir()?.join(".local/bin/inkwell"))
}

pub(super) fn fetch_latest_tag() -> Result<String, String> {
    let url = format!("https://api.github.com/repos/{REPO}/releases/latest");
    let out = Command::new("curl")
        .args([
            "-fsSL",
            "--connect-timeout",
            "10",
            "--max-time",
            "30",
            "-H",
            "Accept: application/vnd.github+json",
            "-H",
            "User-Agent: inkwell-updater",
            &url,
        ])
        .output()
        .map_err(|e| format!("failed to run curl: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "failed to query latest release: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let val: serde_json::Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("invalid GitHub API response: {e}"))?;
    val.get("tag_name")
        .and_then(|v| v.as_str())
        .map(ToOwned::to_owned)
        .ok_or_else(|| "missing tag_name in GitHub release response".to_owned())
}

#[expect(clippy::fn_params_excessive_bools, reason = "single progress display switch")]
pub(super) fn download_file(url: &str, dst: &Path, show_progress: bool) -> Result<(), String> {
    let mut cmd = Command::new("curl");
    if show_progress {
        cmd.arg("-fL#");
    } else {
        cmd.arg("-fsSL");
    }
    let status = cmd
        .args(["--connect-timeout", "15", "--speed-limit", "1024", "--speed-time", "60", "-o"])
        .arg(dst)
        .arg(url)
        .status()
        .map_err(|e| format!("failed to run curl: {e}"))?;
    if !status.success() {
        return Err(format!("download failed: {url}"));
    }
    Ok(())
}

pub(super) fn verify_sha256(tarball: &Path, sums_path: &Path, asset_name: &str) -> Result<(), String> {
    let sums =
        fs::read_to_string(sums_path).map_err(|e| format!("failed to read SHA256SUMS: {e}"))?;
    let expected = sums
        .lines()
        .find_map(|line| {
            let mut parts = line.split_whitespace();
            let hash = parts.next()?;
            let name = parts.next()?.trim_start_matches('*');
            (name == asset_name).then(|| hash.to_ascii_lowercase())
        })
        .ok_or_else(|| format!("entry for {asset_name} not found in SHA256SUMS"))?;
    if expected.len() != 64 || !expected.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("invalid SHA-256 digest in SHA256SUMS".to_owned());
    }

    let out = Command::new("sha256sum")
        .arg("--")
        .arg(tarball)
        .output()
        .map_err(|e| format!("failed to run sha256sum: {e}"))?;
    if !out.status.success() {
        return Err("sha256sum failed".to_owned());
    }
    let actual = String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    if actual != expected {
        return Err(format!(
            "SHA-256 mismatch for {asset_name}: expected {expected}, got {actual}"
        ));
    }
    Ok(())
}
