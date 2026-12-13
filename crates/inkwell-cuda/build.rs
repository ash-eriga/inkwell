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
        let cuda_home = Arc::new(cuda_home.clone());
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

    // ---- CH2 nopless cubin (master 2127b21's patched-SASS MoE gemv) ----
    // The nvcc TU + CuAssembler patcher produce a cubin whose CH2 loops keep
    // only the high-half XMAD; the runtime module is bit-validated by a
    // selftest before use. Every step is fail-closed: a missing tool leaves
    // an empty payload and the engine falls back to the clang-built kernel.
    let cubin_src = manifest.join("cubin/exl3_moe_cubin.cu");
    println!("cargo:rerun-if-changed={}", cubin_src.display());
    println!("cargo:rerun-if-changed={}", manifest.join("ch2/build_nopless.py").display());
    let nvcc = cuda_home.join("bin/nvcc");
    let gxx = PathBuf::from(
        "/home/ash/.local/share/mise/installs/conda-gxx-linux-64/13.4.0/bin/x86_64-conda-linux-gnu-g++",
    );
    let cuasm_root = PathBuf::from("/home/ash/.cache/inkwell-sass-reasm/CuAssembler");
    let cuasm_py = PathBuf::from("/home/ash/.cache/inkwell-sass-reasm/cuasm-venv/bin/python");
    let cubin_obj = cache.join("exl3_moe_cubin.o");
    let real_cubin = cache.join("ch2nopless.real.cubin");
    let mut extra_objects: Vec<PathBuf> = Vec::new();
    if nvcc.is_file() && gxx.is_file() && cubin_src.is_file() {
        let obj_stale = match (mtime(&cubin_obj), mtime(&cubin_src)) {
            (Some(o), Some(s)) => s > o,
            _ => true,
        };
        if obj_stale {
            let status = Command::new(&nvcc)
                .args([
                    "-O3",
                    "-std=c++17",
                    "--use_fast_math",
                    "-gencode",
                    "arch=compute_61,code=sm_61",
                    "-ccbin",
                ])
                .arg(&gxx)
                .arg("-c")
                .arg(&cubin_src)
                .arg("-o")
                .arg(&cubin_obj)
                .status();
            assert!(
                status.is_ok_and(|s| s.success()),
                "nvcc failed for {}",
                cubin_src.display()
            );
        }
        extra_objects.push(cubin_obj.clone());
        let payload = cache.join("ch2nopless.payload");
        let mut have_cubin = false;
        if cuasm_root.join("bin/cuasm.py").is_file() && cuasm_py.is_file() {
            let work = cache.join("ch2nopless-work");
            let r = Command::new(&cuasm_py)
                .arg(manifest.join("ch2/build_nopless.py"))
                .arg(&cubin_obj)
                .arg(&real_cubin)
                .arg(&work)
                .arg(&cuda_home)
                .output()
                .expect("ch2nopless generator");
            have_cubin = r.status.success() && real_cubin.is_file();
            if !have_cubin {
                let _ = fs::remove_file(&real_cubin);
                let note = String::from_utf8_lossy(&r.stdout);
                println!("cargo:warning=ch2nopless: {}", note.lines().next().unwrap_or("failed"));
            }
        } else {
            println!("cargo:warning=ch2nopless: CuAssembler unavailable; MoE gemv uses the clang-built kernel");
        }
        // Fail-closed embed: a real cubin only when every structural check
        // passed; an empty payload disables the runtime module path.
        if have_cubin {
            fs::copy(&real_cubin, &payload).expect("copy ch2nopless payload");
        } else {
            fs::write(&payload, []).expect("write empty ch2nopless payload");
        }
        let asm = cache.join("ch2nopless_embed.s");
        let payload_escaped = payload.display().to_string().replace('\\', "\\\\").replace('"', "\\\"");
        fs::write(
            &asm,
            format!(
                ".section .rodata\n.global ink_ch2nopless_cubin_start\nink_ch2nopless_cubin_start:\n.incbin \"{payload_escaped}\"\n.global ink_ch2nopless_cubin_end\nink_ch2nopless_cubin_end:\n"
            ),
        )
        .expect("write ch2nopless assembly");
        let embed_obj = cache.join("ch2nopless_embed.o");
        let status = Command::new(&gxx)
            .args(["-x", "assembler", "-c"])
            .arg(&asm)
            .arg("-o")
            .arg(&embed_obj)
            .status()
            .expect("assemble ch2nopless embed");
        assert!(status.success(), "ch2nopless embed assembly failed");
        extra_objects.push(embed_obj);
    }

    // ---- Auxiliary nvcc module (decode mix + rmsnorm_mul3) ----
    // Unpatched nvcc cubin, loaded through the driver API; the nvcc codegen
    // of these kernels runs ~2x faster than the clang-built copies on sm_61.
    // Fail-closed: an empty payload disables the module and the launchers
    // fall back to the runtime-linked kernels.
    let aux_src = manifest.join("cubin/exl3_aux_cubin.cu");
    println!("cargo:rerun-if-changed={}", aux_src.display());
    let aux_obj = cache.join("exl3_aux_cubin.o");
    let aux_host = cache.join("exl3_aux_host.o");
    let mut aux_objects: Vec<PathBuf> = Vec::new();
    if nvcc.is_file() && gxx.is_file() && aux_src.is_file() {
        let obj_stale = match (mtime(&aux_obj), mtime(&aux_src)) {
            (Some(o), Some(s)) => s > o,
            _ => true,
        };
        if obj_stale {
            let status = Command::new(&nvcc)
                .args([
                    "-O3",
                    "-std=c++17",
                    "--use_fast_math",
                    "-gencode",
                    "arch=compute_61,code=sm_61",
                    "-ccbin",
                ])
                .arg(&gxx)
                .arg("-cubin")
                .arg(&aux_src)
                .arg("-o")
                .arg(&aux_obj)
                .status();
            assert!(status.is_ok_and(|s| s.success()), "nvcc failed for {}", aux_src.display());
            // host entry points live only in the -c object (-cubin strips them)
            let status = Command::new(&nvcc)
                .args([
                    "-O3",
                    "-std=c++17",
                    "--use_fast_math",
                    "-gencode",
                    "arch=compute_61,code=sm_61",
                    "-ccbin",
                ])
                .arg(&gxx)
                .arg("-c")
                .arg(&aux_src)
                .arg("-o")
                .arg(&aux_host)
                .status();
            assert!(status.is_ok_and(|s| s.success()), "nvcc host failed for {}", aux_src.display());
        }
        aux_objects.push(aux_host);
        let aux_payload = cache.join("ch2aux.payload");
        fs::copy(&aux_obj, &aux_payload).expect("copy ch2aux payload");
        let aux_asm = cache.join("ch2aux_embed.s");
        let aux_escaped = aux_payload.display().to_string().replace('\\', "\\\\").replace('"', "\\\"");
        fs::write(
            &aux_asm,
            format!(
                ".section .rodata\n.global ink_ch2aux_cubin_start\nink_ch2aux_cubin_start:\n.incbin \"{aux_escaped}\"\n.global ink_ch2aux_cubin_end\nink_ch2aux_cubin_end:\n"
            ),
        )
        .expect("write ch2aux assembly");
        let aux_embed = cache.join("ch2aux_embed.o");
        let status = Command::new(&gxx)
            .args(["-x", "assembler", "-c"])
            .arg(&aux_asm)
            .arg("-o")
            .arg(&aux_embed)
            .status()
            .expect("assemble ch2aux embed");
        assert!(status.success(), "ch2aux embed assembly failed");
        aux_objects.push(aux_embed);
    }

    // ---- Qwen4 hot-path nvcc module (decode GEMV, fused MoE, hc f16
    // GEMV, prefill GEMM) ----
    // Unpatched nvcc cubin through the driver API, same fail-closed pattern
    // as the aux module. Compiled WITHOUT --use_fast_math: the module copies
    // keep the exact f32/f64 contract (DESIGN §6). Includes the kernels/
    // headers so the module copies share one source with the clang TUs.
    let q4c_src = manifest.join("cubin/exl3_q4_cubin.cu");
    println!("cargo:rerun-if-changed={}", q4c_src.display());
    let q4c_obj = cache.join("exl3_q4_cubin.o");
    let q4c_cubin = cache.join("exl3_q4_cubin.real.cubin");
    // The module's anonymous-namespace kernels mangle their host source path
    // into the symbol name, and `exl3_q4_cubin.cu` looks its kernels up by
    // those literal names. Compiling from the checkout's own path therefore
    // breaks the lookup on every fresh worktree (the module fails closed and
    // the engine silently loses the fast kernels). Mirror the TU into a
    // fixed canonical path and always compile from there, so the mangled
    // names (captured at `/home/ash/.cache/inkwell-q4c-build`) never move.
    const Q4C_FIXED_ROOT: &str = "/home/ash/.cache/inkwell-q4c-build";
    let q4c_build_src = PathBuf::from(Q4C_FIXED_ROOT).join("cubin/exl3_q4_cubin.cu");
    let q4c_src_fixed = if q4c_src.is_file() {
        let mut ok = fs::create_dir_all(PathBuf::from(Q4C_FIXED_ROOT).join("cubin")).is_ok();
        for dir in ["kernels/exl3", "kernels/include"] {
            let src_dir = manifest.join(dir);
            let dst_dir = PathBuf::from(Q4C_FIXED_ROOT).join(dir);
            ok &= fs::create_dir_all(&dst_dir).is_ok();
            if let Ok(rd) = fs::read_dir(&src_dir) {
                for e in rd.flatten() {
                    ok &= fs::copy(e.path(), dst_dir.join(e.file_name())).is_ok();
                }
            }
        }
        ok &= fs::copy(&q4c_src, &q4c_build_src).is_ok();
        if ok { q4c_build_src } else { q4c_src.clone() }
    } else {
        q4c_src.clone()
    };
    let mut q4c_objects: Vec<PathBuf> = Vec::new();
    if nvcc.is_file() && gxx.is_file() && q4c_src_fixed.is_file() {
        // the kernels/ headers are part of the module's TU
        let mut q4c_dep_mtime = mtime(&q4c_src);
        for dir in ["kernels/exl3", "kernels/include"] {
            if let Ok(rd) = fs::read_dir(manifest.join(dir)) {
                for e in rd.flatten() {
                    if let Some(t) = mtime(&e.path()) {
                        q4c_dep_mtime = q4c_dep_mtime.max(Some(t));
                    }
                }
            }
        }
        let obj_stale = match (q4c_dep_mtime, mtime(&q4c_obj)) {
            (Some(d), Some(o)) => d > o,
            _ => true,
        };
        if obj_stale {
            let common: [&str; 5] = [
                "-O3",
                "-std=c++17",
                "-gencode",
                "arch=compute_61,code=sm_61",
                "-ccbin",
            ];
            for (flags, out) in [
                (vec!["-cubin"], q4c_cubin.clone()),
                (vec!["-c"], q4c_obj.clone()),
            ] {
                let status = Command::new(&nvcc)
                    .args(common.iter())
                    .arg(gxx.clone())
                    .args(&flags)
                    .arg("-I")
                    .arg(manifest.join("kernels/include"))
                    .arg("-I")
                    .arg(manifest.join("kernels"))
                    .arg(&q4c_src_fixed)
                    .arg("-o")
                    .arg(&out)
                    .status();
                assert!(
                    status.is_ok_and(|s| s.success()),
                    "nvcc failed for {} ({})",
                    q4c_src_fixed.display(),
                    out.display()
                );
            }
        }
        q4c_objects.push(q4c_obj.clone());
        let q4c_payload = cache.join("q4c.payload");
        fs::copy(&q4c_cubin, &q4c_payload).expect("copy q4c payload");
        let q4c_asm = cache.join("q4c_embed.s");
        let q4c_escaped = q4c_payload.display().to_string().replace('\\', "\\\\").replace('"', "\\\"");
        fs::write(
            &q4c_asm,
            format!(
                ".section .rodata\n.global ink_q4c_cubin_start\nink_q4c_cubin_start:\n.incbin \"{q4c_escaped}\"\n.global ink_q4c_cubin_end\nink_q4c_cubin_end:\n"
            ),
        )
        .expect("write q4c assembly");
        let q4c_embed = cache.join("q4c_embed.o");
        let status = Command::new(&gxx)
            .args(["-x", "assembler", "-c"])
            .arg(&q4c_asm)
            .arg("-o")
            .arg(&q4c_embed)
            .status()
            .expect("assemble q4c embed");
        assert!(status.success(), "q4c embed assembly failed");
        q4c_objects.push(q4c_embed);
    }

    let arch_stale = pruned
        || objects
            .iter()
            .chain(extra_objects.iter())
            .chain(aux_objects.iter())
            .chain(q4c_objects.iter())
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
        for o in extra_objects.iter().chain(aux_objects.iter()).chain(q4c_objects.iter()) {
            ar.arg(o);
        }
        let status = ar.status().expect("failed to spawn ar");
        assert!(status.success(), "ar failed for {}", archive.display());
    }

    println!("cargo:rustc-link-search=native={}", cache.display());
    println!("cargo:rustc-link-lib=static=inkwell_cuda");
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    // the CH2 nopless module (nvcc TU) loads its cubin through the driver API
    println!("cargo:rustc-link-lib=dylib=cuda");
    // cargo run / cargo test must work without LD_LIBRARY_PATH, including
    // from `target/`.
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cuda_lib.display());
    println!("cargo:rustc-link-arg=-Wl,--no-as-needed");
}
