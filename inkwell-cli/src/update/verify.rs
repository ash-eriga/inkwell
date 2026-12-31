use super::REPO;
use crate::sha256::sha256_file;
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

/// Prefer a standard system `curl`/`tar` over `PATH` resolution so a writable
/// `PATH` entry cannot substitute the updater's download or archive tools.
pub(super) fn tool_path(name: &str) -> PathBuf {
    for dir in ["/usr/bin", "/bin"] {
        let candidate = Path::new(dir).join(name);
        if is_executable_file(&candidate) {
            return candidate;
        }
    }
    PathBuf::from(name)
}

fn is_executable_file(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        path.metadata()
            .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        path.is_file()
    }
}

/// Directories searched for helpers tar spawns (such as `gzip`), independent
/// of the caller's `PATH`.
const TRUSTED_TOOL_PATH: &str = "/usr/bin:/bin";

/// Build every tar invocation with the system binary and a trusted child
/// `PATH` so a writable `PATH` entry cannot supply the decompressor either.
pub(super) fn tar_command() -> Command {
    let mut cmd = Command::new(tool_path("tar"));
    cmd.env("PATH", TRUSTED_TOOL_PATH);
    cmd
}

pub(super) fn fetch_latest_tag() -> Result<String, String> {
    let url = format!("https://api.github.com/repos/{REPO}/releases/latest");
    let out = Command::new(tool_path("curl"))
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
    let mut cmd = Command::new(tool_path("curl"));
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

/// Check the downloaded tarball against its `SHA256SUMS` entry using an
/// in-process hash.
///
/// `SHA256SUMS` comes from the same GitHub release as the tarball, so this
/// catches download corruption or truncation; it is not an out-of-band
/// signature and does not authenticate a compromised release.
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

    let actual = sha256_file(tarball)
        .map_err(|e| format!("failed to hash {}: {e}", tarball.display()))?;
    if actual != expected {
        return Err(format!(
            "SHA-256 mismatch for {asset_name}: expected {expected}, got {actual}"
        ));
    }
    Ok(())
}

/// Validate every entry of a release tarball before extracting it.
///
/// `scripts/package-release.sh` produces only `./`, `./inkwell`, `./lib/`, and
/// flat regular files under `./lib/` from v0.2.0 onward. Any other layout
/// entry, path traversal, absolute path, symlink, hardlink, or device/fifo
/// node is rejected; legacy bundles (v0.1.x and earlier) contain library
/// symlinks and get an actionable install-manually error. Names and entry
/// kinds are read from two `tar` listings of the same local file and must line
/// up one-to-one.
pub(super) fn validate_tar_manifest(tarball: &Path) -> Result<(), String> {
    let names_out = tar_command()
        .args(["-tzf"])
        .arg(tarball)
        .output()
        .map_err(|e| format!("failed to run tar: {e}"))?;
    if !names_out.status.success() {
        return Err("failed to list release archive".to_owned());
    }
    let names_raw = String::from_utf8(names_out.stdout)
        .map_err(|_| "release archive contains non-UTF-8 entry names".to_owned())?;
    let names: Vec<&str> = names_raw.lines().collect();
    if names.is_empty() {
        return Err("release archive is empty".to_owned());
    }

    let verbose_out = tar_command()
        .args(["-tvzf"])
        .arg(tarball)
        .output()
        .map_err(|e| format!("failed to run tar: {e}"))?;
    if !verbose_out.status.success() {
        return Err("failed to inspect release archive".to_owned());
    }
    let verbose = String::from_utf8_lossy(&verbose_out.stdout);
    let kinds: Vec<char> = verbose
        .lines()
        .map(|line| line.chars().next().unwrap_or('?'))
        .collect();
    if kinds.len() != names.len() {
        return Err("release archive listing is inconsistent".to_owned());
    }

    let mut has_binary = false;
    for (name, kind) in names.iter().zip(kinds) {
        let trimmed = name.trim_end_matches('/');
        let normalized = trimmed.strip_prefix("./").unwrap_or(trimmed);
        if normalized == "." {
            if kind != 'd' {
                return Err(format!("release archive root entry is not a directory: {name}"));
            }
            continue;
        }
        if kind == 'l' {
            return Err(format!(
                "release archive contains a symlink ({name}); the self-updater supports only v0.2.0 and newer release bundles. Legacy bundles (v0.1.x and earlier) ship library symlinks and must be installed manually."
            ));
        }
        if !matches!(kind, '-' | 'd') {
            return Err(format!(
                "release archive entry has unsupported type '{kind}': {name}"
            ));
        }
        if normalized.starts_with('/')
            || normalized.contains('\\')
            || normalized
                .split('/')
                .any(|part| part.is_empty() || part == "." || part == "..")
        {
            return Err(format!(
                "release archive entry is outside the bundle layout: {name}"
            ));
        }
        let mut parts = normalized.split('/');
        match (parts.next(), parts.next(), parts.next()) {
            (Some("inkwell"), None, _) => {
                if kind != '-' {
                    return Err(format!(
                        "release archive `inkwell` entry must be a regular file: {name}"
                    ));
                }
                has_binary = true;
            }
            (Some("lib"), None, _) => {
                if kind != 'd' {
                    return Err(format!(
                        "release archive `lib` entry must be a directory: {name}"
                    ));
                }
            }
            (Some("lib"), Some(_file), None) => {
                if kind != '-' {
                    return Err(format!(
                        "release archive lib entry must be a regular file: {name}"
                    ));
                }
            }
            _ => return Err(format!("unexpected entry in release archive: {name}")),
        }
    }
    if !has_binary {
        return Err("invalid release archive: missing inkwell binary".to_owned());
    }
    Ok(())
}
