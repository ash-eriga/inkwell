use super::{Path, PathBuf, HashSet, fs, Command};

pub(super) const CLANG_FLAGS: &[&str] = &[
    "-O3",
    "-std=c++14",
    "-fPIC",
    "-fno-math-errno",
    "-ffp-contract=fast",
    // Keep NaN/Inf semantics exact: no finite-math-only, no --use_fast_math.
    "-Wno-unused-value",
];

/// Variables that add header or tool directories to clang and GCC drivers.
/// They can change an object without changing any argument.
pub(super) const SEARCH_ENV: &[&str] = &[
    "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "COMPILER_PATH", "GCC_EXEC_PREFIX",
    "CCC_OVERRIDE_OPTIONS",
];

/// Names and values of `names` as one cache-key component. An unset variable
/// differs from an empty one: an empty `CPATH` means the current directory.
pub(super) fn env_identity(names: &[&str], get: impl Fn(&str) -> Option<std::ffi::OsString>) -> String {
    names.iter().map(|name| format!("{name}={:?};", get(name))).collect()
}

pub(super) const DEFAULT_ARCH: &str = "sm_61";

/// Parse `INKWELL_CUDA_ARCH` (single or comma-separated `sm_XX` entries).
///
/// # Errors
///
/// Returns a message naming the offending entry when the list is malformed.
pub(super) fn parse_arches(raw: &str) -> Result<Vec<String>, String> {
    let mut arches = Vec::new();
    for entry in raw.split(',') {
        let arch = entry.trim();
        let Some(digits) = arch.strip_prefix("sm_") else {
            return Err(format!(
                "invalid INKWELL_CUDA_ARCH entry {arch:?}; expected sm_XX (for example sm_61 or sm_61,sm_75)"
            ));
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!(
                "invalid INKWELL_CUDA_ARCH entry {arch:?}; expected sm_XX (for example sm_61 or sm_61,sm_75)"
            ));
        }
        if !arches.iter().any(|seen| seen == arch) {
            arches.push(arch.to_owned());
        }
    }
    if arches.is_empty() {
        return Err("INKWELL_CUDA_ARCH is empty; expected sm_XX".to_owned());
    }
    Ok(arches)
}

pub(super) fn compiler_version(tool: &Path) -> Vec<u8> {
    let result = Command::new(tool).arg("--version").output().expect("query CUDA compiler version");
    assert!(result.status.success(), "cannot query {}", tool.display());
    [result.stdout, result.stderr].concat()
}

/// Parse `(major, minor)` from `nvcc --version` output (e.g. `release 12.6`).
pub(super) fn parse_nvcc_version(output: &str) -> Option<(u32, u32)> {
    let (_, rest) = output.split_once("release ")?;
    let token = rest
        .split(|c: char| !(c.is_ascii_digit() || c == '.'))
        .next()?;
    let mut parts = token.split('.');
    Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
}

const fn min_cuda_for_cc(cc: u32) -> (u32, u32) {
    match cc {
        100.. => (12, 8),
        89..=99 => (11, 8),
        86..=88 => (11, 1),
        80..=85 => (11, 0),
        75..=79 => (10, 0),
        _ => (0, 0),
    }
}

/// Validate that the detected CUDA toolkit supports every requested `sm_XX`.
///
/// # Errors
///
/// Returns an actionable message naming the offending arch and versions.
pub(super) fn validate_arches_for_cuda(
    arches: &[String],
    cuda_version: (u32, u32),
) -> Result<(), String> {
    for arch in arches {
        let cc: u32 = arch
            .strip_prefix("sm_")
            .and_then(|digits| digits.parse().ok())
            .ok_or_else(|| format!("invalid INKWELL_CUDA_ARCH entry {arch:?}; expected sm_XX"))?;
        let required = min_cuda_for_cc(cc);
        if cuda_version < required {
            return Err(format!(
                "INKWELL_CUDA_ARCH={arch} requires CUDA {}.{} or newer, but nvcc reports CUDA {}.{}; upgrade the CUDA toolkit (or set INKWELL_CUDA_HOME / NVCC) or remove {arch} from INKWELL_CUDA_ARCH",
                required.0, required.1, cuda_version.0, cuda_version.1
            ));
        }
    }
    Ok(())
}

/// All local headers a TU transitively includes, resolved against the shared
/// `kernels/include/` dir and the including file's own directory.
/// Angle-bracket system includes are ignored: they live in the toolkit.
pub(super) fn local_deps(src: &Path, includes: &[PathBuf], headers: &[PathBuf]) -> Vec<PathBuf> {
    fn scan(path: &Path, includes: &[PathBuf], seen: &mut HashSet<PathBuf>) -> Option<()> {
        let text = fs::read_to_string(path).ok()?.replace("\\\n", "");
        for line in text.lines() {
            let Some(rest) = line.trim_start().strip_prefix('#') else { continue };
            let rest = rest.trim_start();
            if rest.starts_with("include_next") || rest.starts_with("import") {
                return None;
            }
            let Some(rest) = rest.strip_prefix("include") else { continue };
            let rest = rest.trim_start();
            let (name, quoted) = if let Some(name) = rest.strip_prefix('"') {
                (name.split_once('"')?.0, true)
            } else {
                (rest.strip_prefix('<')?.split_once('>')?.0, false)
            };
            let candidates = path.parent().filter(|_| quoted).into_iter().chain(includes.iter().map(PathBuf::as_path));
            if let Some(dep) = candidates.map(|dir| dir.join(name)).find(|p| p.is_file()) {
                let dep = dep.canonicalize().ok()?;
                if seen.insert(dep.clone()) {
                    scan(&dep, includes, seen)?;
                }
            } else if quoted {
                return None;
            }
        }
        Some(())
    }
    let mut seen = HashSet::new();
    if scan(src, includes, &mut seen).is_none() {
        seen.extend(headers.iter().cloned());
    }
    let mut deps = seen.into_iter().collect::<Vec<_>>();
    deps.sort();
    deps
}

pub(super) fn collect_dirs(root: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![root.to_path_buf()];
    let mut current = 0;
    while current < dirs.len() {
        if let Ok(entries) = fs::read_dir(&dirs[current]) {
            dirs.extend(entries.map(|entry| entry.expect("list CUDA directories"))
                .filter(|entry| entry.file_type().expect("CUDA directory type").is_dir())
                .map(|entry| entry.path()));
        }
        current += 1;
    }
    dirs.sort();
    dirs
}

pub(super) fn collect_files(root: &Path, extensions: &[&str]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for entry in rd {
            let entry = entry.expect("list CUDA sources");
            let path = entry.path();
            if entry.file_type().expect("CUDA source type").is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|e| e.to_str()).is_some_and(|e| extensions.contains(&e)) {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

pub(super) struct Job {
    pub(super) src: PathBuf,
    pub(super) obj: PathBuf,
    pub(super) tmp: PathBuf,

}

pub(super) fn compile_one(job: &Job, cc: &Path, arches: &[String], cuda_home: &Path, include: &Path) -> bool {
    let arch_list = arches.join(",");
    eprintln!("[inkwell build] clang CUDA {arch_list} {}", job.src.display());
    let mut cmd = Command::new(cc);
    cmd.args(["-x", "cuda"])
        .arg(format!("--cuda-path={}", cuda_home.display()));
    for arch in arches {
        cmd.arg(format!("--cuda-gpu-arch={arch}"));
    }
    cmd.arg("--cuda-include-ptx=all")
        .args(CLANG_FLAGS.iter().copied())
        .arg("-I")
        .arg(include)
        .arg("-c")
        .arg(&job.src)
        .arg("-o")
        .arg(&job.tmp);
    let status = cmd.status();
    match status {
        Ok(s) if s.success() => {
            fs::rename(&job.tmp, &job.obj).expect("publish clang CUDA object");
            true
        }
        _ => {
            eprintln!(
                "[inkwell build] clang CUDA FAILED for {}",
                job.src.display()
            );
            let _ = fs::remove_file(&job.tmp);
            false
        }
    }
}
