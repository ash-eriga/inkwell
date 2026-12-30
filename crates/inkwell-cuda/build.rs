//! Builds CUDA kernels and caches compiled translation units.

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
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

const DEFAULT_CUDA_HOME: &str = "/home/ash/lfm-gtx1060-bench/cuda-12.6";
const DEFAULT_CUDA_CC: &str = "/usr/bin/clang++";


#[path = "build_support/cache.rs"]
mod cache;
use cache::{fingerprint, lock, publish_archive};
#[path = "build_support/compile.rs"]
mod compile;
use compile::{CLANG_FLAGS, DEFAULT_ARCH, Job, collect_dirs, collect_files, compile_one, compiler_version, local_deps, parse_arches};
#[path = "build_support/cubin.rs"]
mod cubin;
use cubin::{NVCC_ENV, embed, nvcc_compile, nvcc_compile_extra};

#[cfg(test)]
#[path = "build_support/tests.rs"]
mod tests;

fn resolve_host_cxx(compiler: &OsStr, search: Option<&OsStr>) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    let executable = |p: &Path| p.metadata().is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0);
    let compiler = Path::new(compiler);
    if compiler.is_absolute() || compiler.components().count() != 1 || compiler.starts_with(".") {
        return executable(compiler).then(|| compiler.to_path_buf());
    }
    env::split_paths(search?).map(|dir| dir.join(compiler)).find(|p| executable(p))
}

#[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    let profile = out_dir.ancestors().nth(3).expect("Cargo profile directory");
    let target_dir = profile.parent().expect("Cargo target directory");
    let cuda_home = env::var_os("INKWELL_CUDA_HOME").or_else(|| env::var_os("CUDA_HOME"))
        .map_or_else(|| PathBuf::from(DEFAULT_CUDA_HOME), PathBuf::from);
    let cc = env::var("INKWELL_CUDA_CC")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(DEFAULT_CUDA_CC));
    let cuda_lib = cuda_home.join("targets/x86_64-linux/lib");
    let nvcc = env::var_os("NVCC").map_or_else(|| cuda_home.join("bin/nvcc"), PathBuf::from);
    let host_cxx = env::var_os("INKWELL_NVCC_CXX").or_else(|| env::var_os("CXX")).unwrap_or_else(|| "g++".into());
    let gxx = resolve_host_cxx(&host_cxx, env::var_os("PATH").as_deref()).unwrap_or_else(|| {
        panic!("nvcc host C++ compiler {host_cxx:?} not found; set INKWELL_NVCC_CXX to a compiler supported by your CUDA toolkit")
    });

    for name in ["CUDA_HOME", "INKWELL_CUDA_HOME", "INKWELL_CUDA_CC", "INKWELL_CUDA_ARCH", "INKWELL_CUDA_CACHE_DIR", "NVCC", "INKWELL_NVCC_CXX", "CXX", "PATH"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    println!("cargo:rerun-if-changed={}", manifest.join("build.rs").display());
    for helper in ["cache", "compile", "cubin"] {
        println!("cargo:rerun-if-changed={}", manifest.join(format!("build_support/{helper}.rs")).display());
    }
    println!("cargo:rerun-if-changed={}", cc.display());

    let raw_arch = env::var("INKWELL_CUDA_ARCH").unwrap_or_else(|_| DEFAULT_ARCH.to_owned());
    let arches = parse_arches(&raw_arch).unwrap_or_else(|error| panic!("{error}"));

    if !cc.exists() {
        panic!(
            "CUDA host compiler not found at {}. Set INKWELL_CUDA_CC to clang++.",
            cc.display()
        );
    }
    if !cuda_lib.join("libcudart.so").exists() {
        panic!("libcudart.so not found under {}", cuda_lib.display());
    }
    assert!(nvcc.is_file(), "nvcc not found at {}; set NVCC to its path", nvcc.display());

    let kernels = manifest.join("kernels");
    let include = kernels.join("include");
    let cache_root = env::var_os("INKWELL_CUDA_CACHE_DIR").map_or_else(|| target_dir.join("inkwell-cuda-cache"), PathBuf::from);
    let cache = cache_root.join("artifacts-v1");
    fs::create_dir_all(&cache).expect("create CUDA cache dir");
    let _cache_guard = lock(&cache.join(".lock"));

    let cubin = manifest.join("cubin");
    // Cargo must also notice translation units added after the last scan.
    for dir in collect_dirs(&kernels).into_iter().chain(collect_dirs(&cubin)) {
        println!("cargo:rerun-if-changed={}", dir.display());
    }
    let sources = collect_files(&kernels, &["cu"]);
    assert!(!sources.is_empty(), "no .cu kernels found in {}", kernels.display());
    let headers = [kernels.as_path(), cubin.as_path()].into_iter()
        .flat_map(|dir| collect_files(dir, &["h", "cuh"]))
        .collect::<Vec<_>>();
    for path in sources.iter().chain(&headers).chain(&collect_files(&cubin, &["cu"])) {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    let cc_version = compiler_version(&cc);
    let cc_version = String::from_utf8_lossy(&cc_version);
    let arch_flags = arches.iter().map(|arch| format!("--cuda-gpu-arch={arch}")).collect::<Vec<_>>();
    let mut flags = vec!["-x", "cuda", "--cuda-include-ptx=all", "-I", "-c", "-o"];
    flags.extend(arch_flags.iter().map(String::as_str));
    flags.push(cc_version.as_ref());
    flags.extend(CLANG_FLAGS);
    let tool_key = fingerprint(&[&cc], &flags, cache::sdk_fingerprint(&cuda_home)).expect("hash CUDA compiler and SDK");
    let cuda_path = cuda_home.to_string_lossy();
    let include_path = include.to_string_lossy();
    let mut objects = Vec::new();
    let mut jobs = Vec::new();
    for src in &sources {
        let deps = local_deps(src, std::slice::from_ref(&include), &headers);
        let paths = std::iter::once(src.as_path()).chain(deps.iter().map(PathBuf::as_path)).collect::<Vec<_>>();
        let key = fingerprint(&paths, &[&cuda_path, &include_path], tool_key).expect("hash CUDA inputs");
        let stem = src.file_stem().expect("source stem").to_string_lossy();
        let artifact_dir = cache.join(format!("{key:016x}"));
        fs::create_dir_all(&artifact_dir).expect("create artifact directory");
        let obj = artifact_dir.join(format!("{stem}.o"));
        if !obj.is_file() {
            jobs.push(Job { src: src.clone(), tmp: obj.with_extension("tmp"), obj: obj.clone() });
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
                let arches = &arches;
                scope.spawn(move || loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    if i >= jobs.len() {
                        break;
                    }
                    if !compile_one(&jobs[i], cc, arches, cuda_home, include) {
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

    let archive = out_dir.join("libinkwell_cuda.a");
    let ch2 = manifest.join("ch2");
    for tool in [&nvcc, &gxx, &ch2.join("build_nopless.py"), &ch2.join("compact_sm61.py")] {
        if tool.is_file() {
            println!("cargo:rerun-if-changed={}", tool.display());
        }
    }
    for name in NVCC_ENV {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let mut extra_objects = Vec::new();
    {
        let env = NVCC_ENV.iter().map(|name| format!("{:?}", env::var_os(name))).collect::<Vec<_>>();
        let env = env.iter().map(String::as_str).collect::<Vec<_>>();
        let version = compiler_version(&nvcc);
        let version = String::from_utf8_lossy(&version);
        let mut env = env;
        env.push(&version);
        let tools = fingerprint(&[&nvcc, &gxx], &env, 0);
        // The previous cache compiled CH2 and aux with fast math. Keep those
        // binaries out of the new archive even when source mtimes are unchanged.
        let modules = out_dir.join("nvcc-strict");
        fs::create_dir_all(&modules).expect("create cubin cache");
        let moe_src = cubin.join("exl3_moe_cubin.cu");
        if moe_src.is_file() {
            let obj = modules.join("exl3_moe_cubin.o");
            nvcc_compile(&cache, &nvcc, &gxx, &moe_src, "-c", &obj, &[], tools, &arches);
            let cuasm = Path::new("/home/ash/.cache/inkwell-sass-reasm/CuAssembler/bin/cuasm.py");
            let python = Path::new("/home/ash/.cache/inkwell-sass-reasm/cuasm-venv/bin/python");
            let payload = modules.join("ch2nopless.payload");
            let real = modules.join("ch2nopless.real.cubin");
            let mut usable = false;
            let compact = ch2.join("compact_sm61.py");
            if !arches.iter().any(|arch| arch == "sm_61") {
                println!("cargo:warning=ch2nopless: target architectures omit sm_61; MoE gemv uses the clang-built kernel");
            } else if cuasm.is_file() && python.is_file() {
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
            } else if compact.is_file() {
                // Zero-dependency stdlib sm_61 XMAD patcher + in-place loop NOP compactor.
                let _ = fs::remove_file(&real);
                let result = Command::new("python3")
                    .arg(&compact)
                    .arg(&obj)
                    .arg(&real)
                    .arg(modules.join("ch2compact-work"))
                    .arg(&cuda_home)
                    .output()
                    .expect("ch2 compact_sm61 generator");
                usable = result.status.success() && real.is_file();
                let note = String::from_utf8_lossy(&result.stdout);
                if let Some(line) = note.lines().next() {
                    println!("cargo:warning={line}");
                }
                if !usable {
                    let err = String::from_utf8_lossy(&result.stderr);
                    if let Some(line) = err.lines().next() {
                        println!("cargo:warning=ch2-compact-sm61 stderr: {line}");
                    }
                }
            } else {
                println!("cargo:warning=ch2nopless: CuAssembler unavailable; using unpatched NVCC fatbin");
            }
            if usable {
                let bytes = fs::read(&real).expect("read generated ch2nopless payload");
                if fs::read(&payload).as_deref().ok() != Some(bytes.as_slice()) {
                    fs::rename(&real, &payload).expect("publish ch2nopless payload");
                }
            } else if arches.iter().any(|arch| arch == "sm_61") {
                // Unpatched NVCC fatbin fallback (exact 2-XMAD + LEA.HI ch2_mul16_hi):
                // gives moe_gemv_s, gemv_batchf, and gemv_sf_ch2 native NVCC sm_61
                // codegen (REG=40/48, nky=1) even when CuAssembler is unavailable.
                nvcc_compile_extra(&cache, &nvcc, &gxx, &moe_src, "-fatbin", &payload, &[], &["-DCH2_UNPATCHED_NVCC"], tools, &arches);
            } else if !fs::metadata(&payload).is_ok_and(|m| m.len() == 0) {
                fs::write(&payload, []).expect("write empty ch2nopless payload");
            }
            extra_objects.push(obj);
            extra_objects.push(embed(&gxx, &modules, "ch2nopless", &payload, tools));
        }

        let aux_src = cubin.join("exl3_aux_cubin.cu");
        if aux_src.is_file() {
            let payload = modules.join("exl3_aux.fatbin");
            let host = modules.join("exl3_aux_host.o");
            let includes = [manifest.join("kernels/include"), manifest.join("kernels")];
            for (mode, out) in [("-fatbin", &payload), ("-c", &host)] {
                nvcc_compile(&cache, &nvcc, &gxx, &aux_src, mode, out, &includes, tools, &arches);
            }
            extra_objects.push(host);
            extra_objects.push(embed(&gxx, &modules, "ch2aux", &payload, tools));
        }

        let spec_src = cubin.join("exl3_spec_cubin.cu");
        if spec_src.is_file() {
            let payload = modules.join("exl3_spec.fatbin");
            let host = modules.join("exl3_spec_host.o");
            let includes = [manifest.join("kernels/include"), manifest.join("kernels")];
            let spec_compact = ch2.join("compact_spec_sm61.py");
            if spec_compact.is_file() {
                println!("cargo:rerun-if-changed={}", spec_compact.display());
            }
            let use_spec_compact = arches.iter().any(|arch| arch == "sm_61") && spec_compact.is_file();
            if use_spec_compact {
                // Compile without `-DCH2_UNPATCHED_NVCC` so `compact_spec_sm61.py`
                // sees the patchable XMAD forms (2 insn/window after compaction).
                nvcc_compile(&cache, &nvcc, &gxx, &spec_src, "-c", &host, &includes, tools, &arches);
            } else {
                nvcc_compile_extra(&cache, &nvcc, &gxx, &spec_src, "-c", &host, &includes, &["-DCH2_UNPATCHED_NVCC"], tools, &arches);
            }
            let mut compacted = false;
            if use_spec_compact {
                let real = modules.join("exl3_spec.compact.cubin");
                let _ = fs::remove_file(&real);
                let result = Command::new("python3")
                    .arg(&spec_compact)
                    .arg(&host)
                    .arg(&real)
                    .arg(modules.join("spec-compact-work"))
                    .arg(&cuda_home)
                    .output()
                    .expect("spec compact_spec_sm61 generator");
                compacted = result.status.success() && real.is_file();
                let note = String::from_utf8_lossy(&result.stdout);
                if let Some(line) = note.lines().next() {
                    println!("cargo:warning={line}");
                }
                if compacted {
                    let bytes = fs::read(&real).expect("read compacted spec cubin");
                    if fs::read(&payload).as_deref().ok() != Some(bytes.as_slice()) {
                        fs::rename(&real, &payload).expect("publish compacted spec cubin");
                    }
                }
            }
            if !compacted {
                nvcc_compile_extra(&cache, &nvcc, &gxx, &spec_src, "-fatbin", &payload, &includes, &["-DCH2_UNPATCHED_NVCC"], tools, &arches);
            }
            extra_objects.push(host);
            extra_objects.push(embed(&gxx, &modules, "exl3spec", &payload, tools));
        }

        let q4_src = cubin.join("exl3_q4_cubin.cu");
        if q4_src.is_file() {
            let payload = modules.join("exl3_q4.fatbin");
            let host = modules.join("exl3_q4_cubin.o");
            let includes = [manifest.join("kernels/include"), manifest.join("kernels")];
            for (mode, out) in [("-fatbin", &payload), ("-c", &host)] {
                nvcc_compile(&cache, &nvcc, &gxx, &q4_src, mode, out, &includes, tools, &arches);
            }
            extra_objects.push(host);
            extra_objects.push(embed(&gxx, &modules, "q4c", &payload, tools));
        }

        let ink_v8_src = cubin.join("ink_attn_v8_cubin.cu");
        if ink_v8_src.is_file() {
            let payload = modules.join("ink_attn_v8.fatbin");
            let host = modules.join("ink_attn_v8_host.o");
            let includes = [manifest.join("kernels/include"), manifest.join("kernels")];
            for (mode, out) in [("-fatbin", &payload), ("-c", &host)] {
                nvcc_compile(&cache, &nvcc, &gxx, &ink_v8_src, mode, out, &includes, tools, &arches);
            }
            extra_objects.push(host);
            extra_objects.push(embed(&gxx, &modules, "inkattnv8", &payload, tools));
        }

        let spec_b2_src = cubin.join("ink_spec_attn_cubin.cu");
        if spec_b2_src.is_file() {
            let payload = modules.join("ink_spec_attn.fatbin");
            let host = modules.join("ink_spec_attn_host.o");
            let includes = [manifest.join("kernels/include"), manifest.join("kernels")];
            for (mode, out) in [("-fatbin", &payload), ("-c", &host)] {
                nvcc_compile(&cache, &nvcc, &gxx, &spec_b2_src, mode, out, &includes, tools, &arches);
            }
            extra_objects.push(host);
            extra_objects.push(embed(&gxx, &modules, "specattnb2", &payload, tools));
        }
    }

    objects.extend(extra_objects);
    publish_archive(&out_dir, &archive, &objects);

println!("cargo:rustc-link-search=native={}", out_dir.display());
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
