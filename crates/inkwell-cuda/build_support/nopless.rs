//! Caches the generated `ch2nopless` cubin.

use super::{Command, OsStr, Path, PathBuf, env, fs};
use super::cache::{fingerprint, materialize};
use super::compile::collect_files;

/// Variables that redirect the generator to another assembler or interpreter.
pub(super) const ENV: &[&str] = &[
    "INKWELL_CUASM_ROOT", "CUASMROOT", "INKWELL_CUASM_PYTHON", "VENVPY", "PYTHONPATH",
];

/// The generator script and every helper it runs.
pub(super) fn scripts(ch2: &Path) -> Vec<PathBuf> {
    collect_files(ch2, &["py"])
}

fn git(root: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git").arg("-C").arg(root).args(args).output().ok()?;
    output.status.success().then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Installed packages, by the versioned names in the interpreter's site-packages.
fn packages(python: &Path) -> Vec<String> {
    let lib = python.parent().and_then(Path::parent).map(|root| root.join("lib"));
    let mut names = lib.and_then(|lib| fs::read_dir(lib).ok()).into_iter().flatten().flatten()
        .filter_map(|version| fs::read_dir(version.path().join("site-packages")).ok())
        .flatten().flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    names.sort();
    names
}

/// Identity of everything the generator reads. `None` when the assembler
/// checkout cannot be identified; the generator then always runs.
pub(super) fn key(ch2: &Path, obj: &Path, cuasm_root: &Path, python: &Path, sdk: u64) -> Option<u64> {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    sdk.hash(&mut h);
    fs::read(obj).ok()?.hash(&mut h);
    for script in scripts(ch2) {
        script.strip_prefix(ch2).ok()?.hash(&mut h);
        fs::read(&script).ok()?.hash(&mut h);
    }
    // The pinned checkout carries two required local patches.
    git(cuasm_root, &["rev-parse", "HEAD"])?.hash(&mut h);
    git(cuasm_root, &["diff", "HEAD"])?.hash(&mut h);
    ENV.iter().map(env::var_os).collect::<Vec<_>>().hash(&mut h);
    packages(python).hash(&mut h);
    fingerprint(&[python], &[], h.finish())
}

/// Produce `payload`, from the cache when an identical run already succeeded.
///
/// # Errors
///
/// Returns the generator's first output line. Failures are never cached.
pub(super) fn generate(cache: &Path, key: Option<u64>, python: &Path, ch2: &Path, obj: &Path, cuda_home: &OsStr, payload: &Path) -> Result<(), String> {
    let artifact = key.map(|key| cache.join(format!("{key:016x}")).join("ch2nopless.cubin"));
    if let Some(artifact) = artifact.as_deref().filter(|path| path.is_file()) {
        materialize(artifact, payload);
        return Ok(());
    }
    let real = payload.with_extension("real.cubin");
    let _ = fs::remove_file(&real);
    let result = Command::new(python)
        .arg(ch2.join("build_nopless.py"))
        .arg(obj)
        .arg(&real)
        .arg(payload.with_file_name("ch2nopless-work"))
        .arg(cuda_home)
        .output()
        .expect("ch2nopless generator");
    if !result.status.success() || !real.is_file() {
        let note = String::from_utf8_lossy(&result.stdout);
        return Err(note.lines().next().unwrap_or("failed").to_owned());
    }
    let Some(artifact) = artifact else {
        fs::rename(&real, payload).expect("publish ch2nopless payload");
        return Ok(());
    };
    fs::create_dir_all(artifact.parent().expect("artifact directory")).expect("create ch2nopless artifact directory");
    let tmp = artifact.with_extension("tmp");
    fs::copy(&real, &tmp).expect("stage ch2nopless artifact");
    fs::rename(tmp, &artifact).expect("publish ch2nopless artifact");
    materialize(&artifact, payload);
    Ok(())
}
