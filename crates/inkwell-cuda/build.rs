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

fn lock(path: &Path) -> fs::File {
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

const NVCC_FLAGS: &[&str] = &[
    "-O3", "-std=c++17", "-gencode", "arch=compute_61,code=sm_61", "-ccbin",
];

const NVCC_ENV: &[&str] = &[
    "PATH", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "CPATH", "CPLUS_INCLUDE_PATH",
    "COMPILER_PATH", "GCC_EXEC_PREFIX",
];

fn fingerprint(paths: &[&Path], flags: &[&str], seed: u64) -> Option<u64> {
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

fn cached(output: &Path, key: Option<u64>, build: impl FnOnce()) {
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

fn dependencies(makefile: &[u8]) -> Option<Vec<PathBuf>> {
    let (_, inputs) = std::str::from_utf8(makefile).ok()?.split_once(':')?;
    // Paths with Make escaping other than line continuations are not cacheable.
    let inputs = inputs.replace("\\\n", " ");
    if inputs.contains(['\\', '$', '#', ':']) {
        return None;
    }
    Some(inputs.split_whitespace().map(PathBuf::from).collect())
}

fn nvcc_compile(nvcc: &Path, gxx: &Path, src: &Path, mode: &str, out: &Path, includes: &[PathBuf], tools: Option<u64>) {
    let command = || {
        let mut cmd = Command::new(nvcc);
        cmd.args(NVCC_FLAGS).arg(gxx);
        for include in includes {
            cmd.arg("-I").arg(include);
        }
        cmd
    };
    let key = tools.and_then(|tools| {
        let scan = command().arg("-M").arg(src).output().ok()?;
        if !scan.status.success() {
            return None;
        }
        let deps = dependencies(&scan.stdout)?;
        if deps.is_empty() {
            return None;
        }
        for dep in &deps {
            if !dep.starts_with(Q4_ROOT) {
                println!("cargo:rerun-if-changed={}", dep.display());
            }
        }
        let paths = std::iter::once(src).chain(deps.iter().map(PathBuf::as_path)).collect::<Vec<_>>();
        let seed = fingerprint(&paths, NVCC_FLAGS, tools)?;
        let flags = includes.iter().map(|p| p.to_str()).chain(std::iter::once(Some(mode))).collect::<Option<Vec<_>>>()?;
        fingerprint(&[], &flags, seed)
    });
    cached(out, key, || {
        let tmp = out.with_extension("tmp");
        let status = command().arg(mode).arg(src).arg("-o").arg(&tmp).status();
        assert!(status.is_ok_and(|s| s.success()), "nvcc failed for {}", src.display());
        fs::rename(tmp, out).expect("publish nvcc output");
    });
}

fn stale(output: &Path, inputs: &[&Path]) -> bool {
    mtime(output).is_none_or(|built| inputs.iter().any(|input| mtime(input).is_none_or(|t| t > built)))
}

fn embed(gxx: &Path, cache: &Path, name: &str, payload: &Path, tools: Option<u64>) -> PathBuf {
    let obj = cache.join(format!("{name}_embed.o"));
    let flags = ["-x", "assembler", "-c"];
    let key = tools.and_then(|seed| fingerprint(&[payload], &flags, seed));
    cached(&obj, key, || {
        let asm = cache.join(format!("{name}_embed.s"));
        let escaped = payload.display().to_string().replace('\\', "\\\\").replace('"', "\\\"");
        fs::write(
            &asm,
            format!(
                ".section .rodata\n.global ink_{name}_cubin_start\nink_{name}_cubin_start:\n.incbin \"{escaped}\"\n.global ink_{name}_cubin_end\nink_{name}_cubin_end:\n"
            ),
        )
        .expect("write cubin embed assembly");
        let tmp = obj.with_extension("tmp");
        let status = Command::new(gxx)
            .args(flags)
            .arg(asm)
            .arg("-o")
            .arg(&tmp)
            .status()
            .expect("assemble cubin embed");
        assert!(status.success(), "cubin embed assembly failed for {name}");
        fs::rename(tmp, &obj).expect("publish cubin embed");
    });
    obj
}

const Q4_ROOT: &str = "/home/ash/.cache/inkwell-q4c-build";

fn mirror(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).expect("create canonical Q4 CUDA include directory");
    for entry in fs::read_dir(src).expect("read Q4 CUDA includes") {
        let entry = entry.expect("read Q4 CUDA include entry");
        let target = dst.join(entry.file_name());
        if entry.file_type().expect("read Q4 CUDA include type").is_dir() {
            mirror(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).expect("stage Q4 CUDA include");
        }
    }
}

fn replace_mirror(src: &Path, dst: &Path) {
    match fs::remove_dir_all(dst) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => panic!("clear canonical Q4 mirror: {e}"),
    }
    mirror(src, dst);
}

fn q4_compile(nvcc: &Path, gxx: &Path, manifest: &Path, src: &Path, outputs: &[(&str, &Path)], tools: Option<u64>) {
    // nvcc's anonymous-namespace symbols include the source path. Keep the
    // canonical spelling used by the driver lookups, but serialize staging
    // and compilation even when the builds use different target directories.
    let root = Path::new(Q4_ROOT);
    if fs::create_dir_all(root.join("cubin")).is_err() {
        println!("cargo:warning=Q4 CUDA staging unavailable; module lookup may fall back to clang kernels");
        for &(mode, out) in outputs {
            nvcc_compile(nvcc, gxx, src, mode, out, &[manifest.join("kernels/include"), manifest.join("kernels")], tools);
        }
        return;
    }
    let _guard = lock(&root.join(".lock"));
    for dir in ["kernels/exl3", "kernels/include"] {
        replace_mirror(&manifest.join(dir), &root.join(dir));
    }
    let staged = root.join("cubin/exl3_q4_cubin.cu");
    fs::copy(src, &staged).expect("stage Q4 CUDA source");
    for &(mode, out) in outputs {
        nvcc_compile(nvcc, gxx, &staged, mode, out, &[root.join("kernels/include"), root.join("kernels")], tools);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn optional_artifact_invalidates_on_content_and_tool_path() {
        let root = env::temp_dir().join(format!("inkwell-nvcc-test-{}", std::process::id()));
        fs::create_dir(&root).expect("create fixture");
        let src = root.join("unit.cu");
        let outer = root.join("outer.h");
        let inner = root.join("inner.h");
        fs::write(&src, "#include \"outer.h\"").expect("source fixture");
        fs::write(&outer, "#include \"inner.h\"").expect("outer header fixture");
        fs::write(&inner, "123").expect("inner header fixture");
        let modified = mtime(&inner).expect("header mtime");
        let count = root.join("compiled");
        let script = format!(
            "#!/bin/sh\nwhile [ \"$#\" -gt 0 ]; do\ncase \"$1\" in\n-M) printf 'unit.o: %s %s %s\\n' '{}' '{}' '{}'; exit;;\n-o) shift; printf x >> '{}'; touch \"$1\"; exit;;\nesac\nshift\ndone\nexit 1\n",
            src.display(), outer.display(), inner.display(), count.display(),
        );
        let nvcc = root.join("nvcc");
        let gxx_a = root.join("gxx-a");
        let gxx_b = root.join("gxx-b");
        fs::write(&nvcc, script).expect("compiler fixture");
        fs::set_permissions(&nvcc, fs::Permissions::from_mode(0o700)).expect("make fixture executable");
        fs::write(&gxx_a, "identical host compiler").expect("host compiler fixture");
        fs::copy(&gxx_a, &gxx_b).expect("second host compiler fixture");
        let obj = root.join("unit.o");
        let run = |gxx: &Path, mode: &str| {
            nvcc_compile(&nvcc, gxx, &src, mode, &obj, &[], fingerprint(&[&nvcc, gxx], &[], 0));
            fs::metadata(&count).expect("compilation count").len()
        };
        assert_eq!(run(&gxx_a, "-c"), 1);
        assert_eq!(run(&gxx_a, "-c"), 1);
        fs::write(&inner, "456").expect("modify only the transitive header");
        fs::File::options().write(true).open(&inner).expect("open header").set_modified(modified).expect("restore mtime");
        assert_eq!(mtime(&inner), Some(modified));
        assert_eq!(run(&gxx_a, "-c"), 2);
        assert_eq!(run(&gxx_b, "-c"), 3);
        assert_eq!(run(&gxx_b, "-cubin"), 4);

        let mirror_src = root.join("headers");
        let mirror_dst = root.join("mirror");
        fs::create_dir(&mirror_src).expect("create header source");
        fs::write(mirror_src.join("removed.h"), "").expect("create obsolete header");
        replace_mirror(&mirror_src, &mirror_dst);
        assert!(mirror_dst.join("removed.h").is_file());
        fs::remove_file(mirror_src.join("removed.h")).expect("remove obsolete header");
        replace_mirror(&mirror_src, &mirror_dst);
        assert!(!mirror_dst.join("removed.h").exists());
        fs::remove_dir_all(root).expect("remove fixture");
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
    let _cache_guard = lock(&cache.join(".lock"));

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
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(jobs.len())
            .max(1);
        let next = AtomicUsize::new(0);
        let failed = AtomicUsize::new(0);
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

    let nvcc = cuda_home.join("bin/nvcc");
    let gxx = PathBuf::from(
        "/home/ash/.local/share/mise/installs/conda-gxx-linux-64/13.4.0/bin/x86_64-conda-linux-gnu-g++",
    );
    let cubin = manifest.join("cubin");
    let ch2 = manifest.join("ch2");
    println!("cargo:rerun-if-changed={}", cubin.display());
    println!("cargo:rerun-if-changed={}", ch2.display());
    let mut extra_objects = Vec::new();
    if nvcc.is_file() && gxx.is_file() {
        for tool in [&nvcc, &gxx] {
            println!("cargo:rerun-if-changed={}", tool.display());
        }
        for name in NVCC_ENV {
            println!("cargo:rerun-if-env-changed={name}");
        }
        let env = NVCC_ENV.iter().map(|name| format!("{:?}", env::var_os(name))).collect::<Vec<_>>();
        let env = env.iter().map(String::as_str).collect::<Vec<_>>();
        let tools = fingerprint(&[&nvcc, &gxx], &env, 0);
        // The previous cache compiled CH2 and aux with fast math. Keep those
        // binaries out of the new archive even when source mtimes are unchanged.
        let modules = cache.join("nvcc-strict");
        fs::create_dir_all(&modules).expect("create cubin cache");
        let moe_src = cubin.join("exl3_moe_cubin.cu");
        if moe_src.is_file() {
            let obj = modules.join("exl3_moe_cubin.o");
            nvcc_compile(&nvcc, &gxx, &moe_src, "-c", &obj, &[], tools);
            let cuasm = Path::new("/home/ash/.cache/inkwell-sass-reasm/CuAssembler/bin/cuasm.py");
            let python = Path::new("/home/ash/.cache/inkwell-sass-reasm/cuasm-venv/bin/python");
            let payload = modules.join("ch2nopless.payload");
            let real = modules.join("ch2nopless.real.cubin");
            let mut usable = false;
            if cuasm.is_file() && python.is_file() {
                let _ = fs::remove_file(&real);
                let result = Command::new(python)
                    .arg(ch2.join("build_nopless.py"))
                    .arg(&obj)
                    .arg(&real)
                    .arg(modules.join("ch2nopless-work"))
                    .arg(&cuda_home)
                    .output()
                    .expect("ch2nopless generator");
                usable = result.status.success() && real.is_file();
                if !usable {
                    let note = String::from_utf8_lossy(&result.stdout);
                    println!("cargo:warning=ch2nopless: {}", note.lines().next().unwrap_or("failed"));
                }
            } else {
                println!("cargo:warning=ch2nopless: CuAssembler unavailable; MoE gemv uses the clang-built kernel");
            }
            if usable {
                let bytes = fs::read(&real).expect("read generated ch2nopless payload");
                if fs::read(&payload).as_deref().ok() != Some(bytes.as_slice()) {
                    fs::rename(&real, &payload).expect("publish ch2nopless payload");
                }
            } else if !fs::metadata(&payload).is_ok_and(|m| m.len() == 0) {
                fs::write(&payload, []).expect("write empty ch2nopless payload");
            }
            extra_objects.push(obj);
            extra_objects.push(embed(&gxx, &modules, "ch2nopless", &payload, tools));
        }

        let aux_src = cubin.join("exl3_aux_cubin.cu");
        if aux_src.is_file() {
            let payload = modules.join("exl3_aux.cubin");
            let host = modules.join("exl3_aux_host.o");
            for (mode, out) in [("-cubin", &payload), ("-c", &host)] {
                nvcc_compile(&nvcc, &gxx, &aux_src, mode, out, &[], tools);
            }
            extra_objects.push(host);
            extra_objects.push(embed(&gxx, &modules, "ch2aux", &payload, tools));
        }

        let q4_src = cubin.join("exl3_q4_cubin.cu");
        if q4_src.is_file() {
            let payload = modules.join("exl3_q4.cubin");
            let host = modules.join("exl3_q4_cubin.o");
            let outputs = [("-cubin", payload.as_path()), ("-c", host.as_path())];
            q4_compile(&nvcc, &gxx, &manifest, &q4_src, &outputs, tools);
            extra_objects.push(host);
            extra_objects.push(embed(&gxx, &modules, "q4c", &payload, tools));
        }
    }

    objects.extend(extra_objects);
    let members = cache.join("archive-members-v2");
    let manifest = format!("{objects:?}");
    if pruned
        || fs::read_to_string(&members).as_deref().ok() != Some(&manifest)
        || stale(&archive, &objects.iter().map(PathBuf::as_path).collect::<Vec<_>>())
    {
        let tmp = archive.with_extension("tmp");
        let _ = fs::remove_file(&tmp);
        let status = Command::new("ar")
            .arg("crs")
            .arg(&tmp)
            .args(&objects)
            .status()
            .expect("failed to spawn ar");
        assert!(status.success(), "ar failed for {}", archive.display());
        fs::rename(tmp, &archive).expect("publish CUDA archive");
        fs::write(members, manifest).expect("record CUDA archive members");
    }

    println!("cargo:rustc-link-search=native={}", cache.display());
    println!("cargo:rustc-link-lib=static=inkwell_cuda");
    println!("cargo:lib_dir={}", cuda_lib.display());
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    // the CH2 nopless module (nvcc TU) loads its cubin through the driver API
    println!("cargo:rustc-link-lib=dylib=cuda");
    // cargo run / cargo test must work without LD_LIBRARY_PATH, including
    // from `target/`.
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cuda_lib.display());
    println!("cargo:rustc-link-arg=-Wl,--no-as-needed");
}
