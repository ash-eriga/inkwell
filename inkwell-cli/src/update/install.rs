use std::io::Write;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use super::verify::{validate_tag, sh_quote, bin_wrapper_path};

pub(super) fn atomic_swap_current(root: &Path, target_rel: &Path) -> Result<(), String> {
    let tmp_link = root.join(format!(".current.tmp-{}", std::process::id()));
    let current = root.join("current");
    #[cfg(unix)]
    std::os::unix::fs::symlink(target_rel, &tmp_link)
        .map_err(|e| format!("failed to create symlink: {e}"))?;
    if let Err(e) = fs::rename(&tmp_link, &current) {
        let _ = fs::remove_file(&tmp_link);
        return Err(format!("failed to swap current symlink: {e}"));
    }
    Ok(())
}

pub(super) fn wrapper_script(root: &Path) -> String {
    let root_s = sh_quote(&root.join("current").to_string_lossy());
    format!(
        "#!/usr/bin/env sh\n\
         set -eu\n\
         ROOT={root_s}\n\
         CUDA_LIB=\"\"\n\
         try_cuda_dir() {{\n\
           if [ -z \"$CUDA_LIB\" ] && [ -n \"$1\" ] && [ -f \"$1/libcudart.so.12\" ]; then\n\
             CUDA_LIB=\"$1\"\n\
           fi\n\
         }}\n\
         if [ -n \"${{INKWELL_CUDA_HOME:-}}\" ]; then\n\
           try_cuda_dir \"$INKWELL_CUDA_HOME/lib64\"\n\
           try_cuda_dir \"$INKWELL_CUDA_HOME/targets/x86_64-linux/lib\"\n\
           try_cuda_dir \"$INKWELL_CUDA_HOME\"\n\
         fi\n\
         if [ -n \"${{CUDA_HOME:-}}\" ]; then\n\
           try_cuda_dir \"$CUDA_HOME/lib64\"\n\
           try_cuda_dir \"$CUDA_HOME/targets/x86_64-linux/lib\"\n\
           try_cuda_dir \"$CUDA_HOME\"\n\
         fi\n\
         for d in \\\n\
           /usr/local/cuda/lib64 \\\n\
           /usr/local/cuda/targets/x86_64-linux/lib \\\n\
           /usr/local/cuda-12*/lib64 \\\n\
           /usr/local/cuda-12*/targets/x86_64-linux/lib \\\n\
           /opt/cuda/lib64 \\\n\
           /opt/cuda/targets/x86_64-linux/lib\n\
         do\n\
           try_cuda_dir \"$d\"\n\
         done\n\
         if [ -n \"${{HOME:-}}\" ]; then\n\
           try_cuda_dir \"$HOME/lfm-gtx1060-bench/cuda-12.6/lib64\"\n\
         fi\n\
         export LD_LIBRARY_PATH=\"$ROOT/lib${{CUDA_LIB:+:$CUDA_LIB}}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}\"\n\
         exec \"$ROOT/inkwell\" \"$@\"\n"
    )
}

pub(super) fn write_wrapper_to(root: &Path, wrapper: &Path) -> Result<(), String> {
    if let Some(parent) = wrapper.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let script = wrapper_script(root);
    let tmp = wrapper.with_extension(format!("tmp-{}", std::process::id()));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| format!("failed to create wrapper: {e}"))?;
    let result = (|| {
        file.write_all(script.as_bytes())
            .map_err(|e| format!("failed to write wrapper: {e}"))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(fs::Permissions::from_mode(0o755))
                .map_err(|e| format!("failed to chmod wrapper: {e}"))?;
        }
        fs::rename(&tmp, wrapper).map_err(|e| format!("failed to install wrapper: {e}"))
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

pub(super) fn write_wrapper(root: &Path) -> Result<PathBuf, String> {
    let wrapper = bin_wrapper_path()?;
    write_wrapper_to(root, &wrapper)?;
    Ok(wrapper)
}

/// Ask the newly activated binary to write its own wrapper so updates pick up
/// new launcher env defaults and CUDA search paths rather than stamping the
/// old binary's template. Falls back to the current binary's template when the
/// target release does not support `--refresh-wrapper` (e.g. rollback to v0.1.0).
#[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
pub(super) fn refresh_wrapper_to(root: &Path, wrapper: &Path) -> Result<(), String> {
    let current = root.join("current");
    let bin = current.join("inkwell");
    let lib = current.join("lib");
    let ld_path = match std::env::var_os("LD_LIBRARY_PATH") {
        Some(existing) if !existing.is_empty() => {
            let mut joined = lib.into_os_string();
            joined.push(":");
            joined.push(existing);
            joined
        }
        _ => lib.into_os_string(),
    };
    if let Ok(output) = Command::new(&bin)
        .args(["update", "--refresh-wrapper"])
        .env("LD_LIBRARY_PATH", ld_path)
        .output()
    {
        if output.status.success() {
            return Ok(());
        }
    }
    write_wrapper_to(root, wrapper)
}

pub(super) fn rollback(root: &Path) -> Result<(), String> {
    rollback_to(root, &bin_wrapper_path()?)
}

pub(super) fn rollback_to(root: &Path, wrapper: &Path) -> Result<(), String> {
    let versions_dir = root.join("versions");
    let current = root.join("current");
    let cur_name = fs::read_link(&current)
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()));

    let mut installed: Vec<(std::time::SystemTime, String)> = Vec::new();
    let entries = fs::read_dir(&versions_dir)
        .map_err(|_| "no installed versions found to roll back to".to_owned())?;
    for entry in entries.flatten() {
        let p = entry.path();
        if !entry.file_type().is_ok_and(|t| t.is_dir())
            || !fs::symlink_metadata(p.join("inkwell")).is_ok_and(|m| m.is_file())
        {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if validate_tag(&name).is_err() || name.starts_with('.') {
            continue;
        }
        if cur_name.as_deref() == Some(name.as_str()) {
            continue;
        }
        let mtime = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(std::time::UNIX_EPOCH);
        installed.push((mtime, name));
    }
    installed.sort_by_key(|a| std::cmp::Reverse(a.0));
    let Some((_, prev)) = installed.first() else {
        return Err("no previous version installed to roll back to".to_owned());
    };
    activate(root, &Path::new("versions").join(prev), wrapper)?;
    println!("Rolled back inkwell to {prev}.");
    Ok(())
}

pub(super) fn activate(root: &Path, target: &Path, wrapper: &Path) -> Result<(), String> {
    let current = root.join("current");
    let previous = match fs::read_link(&current) {
        Ok(path) => Some(path),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(format!("failed to read current symlink: {e}")),
    };
    atomic_swap_current(root, target)?;
    if let Err(error) = refresh_wrapper_to(root, wrapper) {
        let restored = match previous {
            Some(path) => atomic_swap_current(root, &path),
            None => fs::remove_file(current).map_err(|e| e.to_string()),
        };
        return Err(match restored {
            Ok(()) => error,
            Err(e) => format!("{error}; failed to restore current: {e}"),
        });
    }
    Ok(())
}

pub(super) fn prune_old_versions(root: &Path, keep_tag: &str) {
    let versions_dir = root.join("versions");
    let Ok(entries) = fs::read_dir(&versions_dir) else {
        return;
    };
    let mut list: Vec<(std::time::SystemTime, PathBuf, String)> = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let mtime = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(std::time::UNIX_EPOCH);
        list.push((mtime, p, name));
    }
    list.sort_by_key(|a| std::cmp::Reverse(a.0));
    // Keep current + 1 previous version for instant rollback.
    let mut kept = 0usize;
    for (_, path, name) in list {
        if name == keep_tag || kept < 2 {
            kept += 1;
            continue;
        }
        let _ = fs::remove_dir_all(path);
    }
}
