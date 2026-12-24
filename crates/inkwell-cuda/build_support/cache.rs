use super::{Command, Path, PathBuf, fs, SystemTime};

pub(super) fn mtime(p: &Path) -> Option<SystemTime> {
    fs::metadata(p).ok().and_then(|m| m.modified().ok())
}


pub(super) fn lock(path: &Path) -> fs::File {
    use std::os::fd::AsRawFd;
    // File::lock requires Rust 1.89; the draft's integer APIs only require 1.87.
    extern "C" {
        fn flock(fd: std::ffi::c_int, operation: std::ffi::c_int) -> std::ffi::c_int;
    }
    const LOCK_EX: std::ffi::c_int = 2;
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)
        .expect("open CUDA cache lock");
    // SAFETY: the descriptor belongs to an open file held until compilation ends.
    while unsafe { flock(file.as_raw_fd(), LOCK_EX) } != 0 {
        let error = std::io::Error::last_os_error();
        assert_eq!(error.kind(), std::io::ErrorKind::Interrupted, "lock CUDA cache: {error}");
    }
    file
}

pub(super) fn fingerprint(paths: &[&Path], flags: &[&str], seed: u64) -> Option<u64> {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    seed.hash(&mut h);
    flags.hash(&mut h);
    for path in paths {
        path.hash(&mut h);
        path.canonicalize().ok()?.hash(&mut h);
        fs::read(path).ok()?.hash(&mut h);
    }
    Some(h.finish())
}

/// Hash translation-unit inputs by content and by their path below `root`, so
/// that identical sources in two checkouts share one artifact. An input outside
/// `root` keeps its absolute path.
pub(super) fn source_fingerprint(root: &Path, paths: &[&Path], flags: &[&str], seed: u64) -> Option<u64> {
    use std::hash::{Hash, Hasher};
    let root = root.canonicalize().ok()?;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    seed.hash(&mut h);
    flags.hash(&mut h);
    for path in paths {
        let path = path.canonicalize().ok()?;
        path.strip_prefix(&root).unwrap_or(&path).hash(&mut h);
        fs::read(&path).ok()?.hash(&mut h);
    }
    Some(h.finish())
}

/// The first candidate directory this build can write to.
pub(super) fn writable_dir(candidates: &[PathBuf]) -> Option<PathBuf> {
    candidates.iter().find(|dir| {
        let probe = dir.join(format!(".probe-{}", std::process::id()));
        let ok = fs::create_dir_all(dir).is_ok() && fs::write(&probe, []).is_ok();
        let _ = fs::remove_file(&probe);
        ok
    }).cloned()
}

pub(super) fn sdk_fingerprint(root: &Path) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    for name in ["version.json", "include/cuda.h", "include/cuda_runtime.h", "bin/nvcc"] {
        let path = root.join(name);
        name.hash(&mut hash);
        if !path.is_file() {
            None::<Vec<u8>>.hash(&mut hash);
            continue;
        }
        println!("cargo:rerun-if-changed={}", path.display());
        let bytes = if name == "bin/nvcc" {
            let output = Command::new(&path).arg("--version").output().expect("query SDK nvcc version");
            assert!(output.status.success(), "SDK nvcc --version failed");
            (output.stdout, output.stderr).hash(&mut hash);
            continue;
        } else {
            fs::read(&path).unwrap_or_else(|error| panic!("read SDK identity {}: {error}", path.display()))
        };
        Some(bytes).hash(&mut hash);
    }
    hash.finish()
}

pub(super) fn cached(output: &Path, key: Option<u64>, build: impl FnOnce()) {
    let stamp = output.with_file_name(format!("{}.fingerprint", output.file_name().expect("output name").to_string_lossy()));
    let key = key.map(|key| key.to_string());
    if output.is_file() && key.is_some() && fs::read_to_string(&stamp).ok() == key {
        return;
    }
    match fs::remove_file(&stamp) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => panic!("remove stale CUDA fingerprint: {e}"),
    }
    build();
    if let Some(key) = key {
        fs::write(stamp, key).expect("record CUDA fingerprint");
    }
}

pub(super) fn materialize(src: &Path, dst: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    if fs::metadata(src).ok().zip(fs::metadata(dst).ok()).is_some_and(|(a, b)| a.dev() == b.dev() && a.ino() == b.ino()) {
        return false;
    }
    let tmp = dst.with_extension("materialize-tmp");
    if tmp.exists() {
        fs::remove_file(&tmp).expect("remove interrupted CUDA materialization");
    }
    if fs::hard_link(src, &tmp).is_err() {
        fs::copy(src, &tmp).expect("copy cached CUDA artifact");
    }
    fs::rename(tmp, dst).expect("publish CUDA artifact");
    true
}

pub(super) fn write_if_changed(path: &Path, contents: impl AsRef<[u8]>) -> std::io::Result<()> {
    let contents = contents.as_ref();
    if fs::read(path).as_deref().ok() == Some(contents) {
        return Ok(());
    }
    fs::write(path, contents)
}

pub(super) fn stale(output: &Path, inputs: &[&Path]) -> bool {
    mtime(output).is_none_or(|built| inputs.iter().any(|input| mtime(input).is_none_or(|t| t > built)))
}

pub(super) fn publish_archive(out_dir: &Path, archive: &Path, objects: &[PathBuf]) {
    let staged_objects = out_dir.join("cuda-objects");
    fs::create_dir_all(&staged_objects).expect("create outgoing CUDA object directory");
    let mut changed = false;
    for object in objects {
        let staged = staged_objects.join(object.file_name().expect("CUDA object name"));
        changed |= materialize(object, &staged);
    }
    let members = out_dir.join("archive-members-v2");
    let manifest = format!("{objects:?}");
    if changed || fs::read_to_string(&members).as_deref().ok() != Some(&manifest)
        || stale(archive, &objects.iter().map(PathBuf::as_path).collect::<Vec<_>>())
    {
        let tmp = archive.with_extension("tmp");
        let _ = fs::remove_file(&tmp);
        let status = Command::new("ar")
            .arg("crs")
            .arg(&tmp)
            .args(objects.iter().map(|obj| staged_objects.join(obj.file_name().expect("CUDA object name"))))
            .status()
            .expect("failed to spawn ar");
        assert!(status.success(), "ar failed for {}", archive.display());
        fs::rename(tmp, archive).expect("publish CUDA archive");
        fs::write(members, manifest).expect("record CUDA archive members");
    }
}
