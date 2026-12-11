//! Build script: compiles `kernels/**/*.cu` for `sm_61` with a persistent
//! per-TU object cache so incremental Rust edits never pay for a fatbin
//! rebuild again.
//!
//! Why clang and not nvcc: this host ships GCC 16, which CUDA 12.6's
//! `host_config.h` rejects outright ("gcc versions later than 13 are not
//! supported"), and its C++ headers do not even parse in nvcc's front end.
//! Clang compiles CUDA with the same libdevice and `--cuda-gpu-arch=sm_61`,
//! so the toolkit stays unchanged and the device code is identical. Set
//! `INKWELL_CUDA_CC` to override the compiler.
//!
//! Cache layout: `<target>/cuda-cache/<arch>/<stem>.o` +
//! `libinkwell_cuda.a`, plus a `<stem>.dep-hash` sidecar per object. The
//! directory is shared between the dev/test/release profiles on purpose:
//! clang output does not depend on the Cargo profile.
//!
//! Mechanics (ported from Prometheus, measured there):
//! - Stale TUs compile on a thread pool capped at `available_parallelism()`;
//!   each job writes `<obj>.tmp.<pid>` and atomically renames, so a killed
//!   build never leaves a truncated object that mtime logic would mistake
//!   for fresh.
//! - Per-TU header deps: local `#include "..."`s are followed transitively,
//!   and a TU is stale iff its source or any *included* header is newer than
//!   the object. Editing a shared header rebuilds its dependents only.
//! - A content hash (source + transitively included headers + flags + arch +
//!   compiler path) in the sidecar catches edits that preserve mtimes.

// A build script orchestrates a compiler, not shipped code: panics with a
// message are the sanctioned failure mode here, and the function shapes
// follow the compiler-invocation structure rather than lint-friendly
// decompositions.
#![allow(
    clippy::map_unwrap_or,
    clippy::manual_assert,
    clippy::too_many_lines,
    clippy::items_after_statements,
    clippy::redundant_closure_for_method_calls,
    clippy::multiple_crate_versions
)]

use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::SystemTime;

const DEFAULT_CUDA_HOME: &str = "/home/ash/lfm-gtx1060-bench/cuda-12.6";
const DEFAULT_CUDA_CC: &str = "/usr/bin/clang++";
const ARCH: &str = "sm_61";
const CLANG_FLAGS: &[&str] = &[
    "-O3",
    "-std=c++14",
    "-fPIC",
    "-fno-math-errno",
    "-ffp-contract=fast",
    // Keep NaN/Inf semantics exact: no finite-math-only, no --use_fast_math.
    "-Wno-unused-value",
];

fn mtime(p: &Path) -> Option<SystemTime> {
    fs::metadata(p).ok().and_then(|m| m.modified().ok())
}

/// FNV-1a 64 hashing over the TU's content inputs. Collision risk is
/// irrelevant here: the hash is a staleness tripwire on top of mtimes, not a
/// security boundary.
fn fnv(h: &mut std::collections::hash_map::DefaultHasher, bytes: &[u8]) {
    use std::hash::Hasher;
    h.write_usize(bytes.len());
    h.write(bytes);
}

fn tu_hash(cc: &Path, arch: &str, cuda_home: &Path, src: &Path, deps: &[PathBuf]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    cc.hash(&mut h);
    arch.hash(&mut h);
    cuda_home.hash(&mut h);
    for f in CLANG_FLAGS {
        f.hash(&mut h);
    }
    let mut inputs: Vec<&Path> = vec![src];
    inputs.extend(deps.iter().map(|d| d.as_path()));
    for p in inputs {
        p.hash(&mut h);
        match fs::read(p) {
            Ok(bytes) => fnv(&mut h, &bytes),
            Err(_) => fnv(&mut h, b"<missing>"),
        }
    }
    h.finish()
}

/// All local headers a TU transitively includes, resolved against the shared
/// `kernels/include/` dir and the including file's own directory.
/// Angle-bracket system includes are ignored: they live in the toolkit.
fn local_deps(src: &Path, include: &Path) -> Vec<PathBuf> {
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut out: Vec<PathBuf> = Vec::new();
    let mut literal: HashSet<String> = HashSet::new();
    fn scan(
        path: &Path,
        include: &Path,
        seen: &mut HashSet<PathBuf>,
        literal: &mut HashSet<String>,
        out: &mut Vec<PathBuf>,
    ) {
        let Ok(text) = fs::read_to_string(path) else { return };
        for line in text.lines() {
            let t = line.trim_start();
            let Some(rest) = t.strip_prefix("#include") else { continue };
            let rest = rest.trim_start();
            let Some(name) = rest.strip_prefix('"').and_then(|r| r.split('"').next()) else {
                continue;
            };
            if !literal.insert(name.to_string()) {
                continue;
            }
            let cand = [path.parent().map(|d| d.join(name)), Some(include.join(name))]
                .into_iter()
                .flatten()
                .find(|p| p.is_file());
            let Some(cand) = cand else { continue };
            if seen.insert(cand.clone()) {
                out.push(cand.clone());
                scan(&cand, include, seen, literal, out);
            }
        }
    }
    scan(src, include, &mut seen, &mut literal, &mut out);
    out
}

/// Every `.cu` under `kernels/`, one TU per file, sorted for a stable archive.
fn collect_sources(kernels: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![kernels.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|e| e == "cu") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

struct Job {
    src: PathBuf,
    obj: PathBuf,
    tmp: PathBuf,
    sidecar: PathBuf,
    hash: u64,
}

fn compile_one(job: &Job, cc: &Path, arch: &str, cuda_home: &Path, include: &Path) -> bool {
    eprintln!("[inkwell build] clang CUDA {arch} {}", job.src.display());
    let status = Command::new(cc)
        .args(["-x", "cuda"])
        .arg(format!("--cuda-path={}", cuda_home.display()))
        .arg(format!("--cuda-gpu-arch={arch}"))
        .args(CLANG_FLAGS.iter().copied())
        .arg("-I")
        .arg(include)
        .arg("-c")
        .arg(&job.src)
        .arg("-o")
        .arg(&job.tmp)
        .status();
    match status {
        Ok(s) if s.success() => {
            if fs::rename(&job.tmp, &job.obj).is_err() {
                let _ = fs::copy(&job.tmp, &job.obj);
                let _ = fs::remove_file(&job.tmp);
            }
            let _ = fs::write(&job.sidecar, job.hash.to_string());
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

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    // The cache lives in the workspace target dir so dev/test/release share it.
    let target_dir = env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest.join("../../target"));
    let cuda_home = env::var("CUDA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(DEFAULT_CUDA_HOME));
    let cc = env::var("INKWELL_CUDA_CC")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(DEFAULT_CUDA_CC));
    let cuda_lib = cuda_home.join("targets/x86_64-linux/lib");

    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=INKWELL_CUDA_CC");
    println!("cargo:rerun-if-env-changed=INKWELL_CUDA_ARCH");

    let arch = env::var("INKWELL_CUDA_ARCH").unwrap_or_else(|_| ARCH.to_string());

    if !cc.exists() {
        panic!(
            "CUDA host compiler not found at {}. Set INKWELL_CUDA_CC to clang++.",
            cc.display()
        );
    }
    if !cuda_lib.join("libcudart.so").exists() {
        panic!("libcudart.so not found under {}", cuda_lib.display());
    }

    let kernels = manifest.join("kernels");
    let include = kernels.join("include");
    let cache = target_dir.join("cuda-cache").join(&arch);
    fs::create_dir_all(&cache).expect("create CUDA cache dir");

    let sources = collect_sources(&kernels);
    assert!(
        !sources.is_empty(),
        "no .cu kernels found in {}",
        kernels.display()
    );
    // The per-file `rerun-if-changed` lines below only cover the sources this
    // run found, so a *new* `.cu` would not re-trigger this script. Watching
    // the directory tree closes the hole: its mtime moves whenever a kernel
    // is added or removed.
    println!("cargo:rerun-if-changed={}", kernels.display());
    if let Ok(rd) = fs::read_dir(&include) {
        let mut headers: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .is_some_and(|e| e == "cuh" || e == "h")
            })
            .collect();
        headers.sort();
        for h in &headers {
            println!("cargo:rerun-if-changed={}", h.display());
        }
    }

    let pid = std::process::id();
    let mut objects = Vec::new();
    let mut jobs: Vec<Job> = Vec::new();
    for src in &sources {
        println!("cargo:rerun-if-changed={}", src.display());
        let stem = src
            .file_stem()
            .expect("collected sources always have a stem")
            .to_string_lossy()
            .to_string();
        let obj = cache.join(format!("{stem}.o"));
        let sidecar = cache.join(format!("{stem}.dep-hash"));
        let deps = local_deps(src, &include);
        let hash = tu_hash(&cc, &arch, &cuda_home, src, &deps);
        let recorded = fs::read_to_string(&sidecar)
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok());
        let obj_mtime = mtime(&obj);
        let stale_by_time = match (obj_mtime, mtime(src)) {
            (Some(o), Some(s)) => {
                s > o
                    || deps
                        .iter()
                        .filter_map(|d| mtime(d))
                        .any(|d| d > o)
            }
            _ => true,
        };
        let stale = stale_by_time || recorded != Some(hash);
        if stale {
            jobs.push(Job {
                src: src.clone(),
                tmp: cache.join(format!("{stem}.o.tmp.{pid}")),
                obj: obj.clone(),
                sidecar,
                hash,
            });
        }
        objects.push(obj);
    }

    if !jobs.is_empty() {
        let jobs = Arc::new(jobs);
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(jobs.len())
            .max(1);
        let next = Arc::new(AtomicUsize::new(0));
        let failed = Arc::new(AtomicUsize::new(0));
        let cc = Arc::new(cc);
        let cuda_home = Arc::new(cuda_home);
        let include = Arc::new(include);
        std::thread::scope(|scope| {
            for _ in 0..workers {
                let jobs = &jobs;
                let next = &next;
                let failed = &failed;
                let cc = &cc;
                let cuda_home = &cuda_home;
                let include = &include;
                let arch = &arch;
                scope.spawn(move || loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    if i >= jobs.len() {
                        break;
                    }
                    if !compile_one(&jobs[i], cc, arch, cuda_home, include) {
                        failed.fetch_add(1, Ordering::SeqCst);
                    }
                });
            }
        });
        assert!(
            failed.load(Ordering::SeqCst) == 0,
            "clang CUDA failed for {} translation unit(s)",
            failed.load(Ordering::SeqCst)
        );
    }

    // Drop objects whose source TU is gone (deleted kernels), then rebuild
    // the archive whenever an object is newer than it or anything was pruned.
    let mut pruned = false;
    if let Ok(rd) = fs::read_dir(&cache) {
        for e in rd.flatten() {
            let path = e.path();
            if path.extension().is_some_and(|x| x == "o") {
                let stem = path
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string();
                if !sources
                    .iter()
                    .any(|s| s.file_stem().is_some_and(|f| f == stem.as_str()))
                {
                    let _ = fs::remove_file(&path);
                    let _ = fs::remove_file(cache.join(format!("{stem}.dep-hash")));
                    pruned = true;
                }
            }
        }
    }
    let archive = cache.join("libinkwell_cuda.a");
    let arch_stale = pruned
        || objects
            .iter()
            .any(|o| match (mtime(o), mtime(&archive)) {
                (Some(o), Some(a)) => o > a,
                _ => true,
            });
    if arch_stale {
        let _ = fs::remove_file(&archive);
        let mut ar = Command::new("ar");
        ar.arg("crs").arg(&archive);
        for o in &objects {
            ar.arg(o);
        }
        let status = ar.status().expect("failed to spawn ar");
        assert!(status.success(), "ar failed for {}", archive.display());
    }

    println!("cargo:rustc-link-search=native={}", cache.display());
    println!("cargo:rustc-link-lib=static=inkwell_cuda");
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    // cargo run / cargo test must work without LD_LIBRARY_PATH, including
    // from `target/`.
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cuda_lib.display());
    println!("cargo:rustc-link-arg=-Wl,--no-as-needed");
}
