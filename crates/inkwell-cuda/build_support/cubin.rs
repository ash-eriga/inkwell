use super::{lock, fingerprint, local_deps, collect_files, Path, PathBuf, fs, Command};
use super::cache::{cached, materialize, write_if_changed};

pub(super) const NVCC_FLAGS: &[&str] = &[
    "-O3", "-std=c++17", "-gencode", "arch=compute_61,code=sm_61", "-ccbin",
];

pub(super) const NVCC_ENV: &[&str] = &[
    "PATH", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "CPATH", "CPLUS_INCLUDE_PATH",
    "COMPILER_PATH", "GCC_EXEC_PREFIX",
];

#[expect(clippy::too_many_arguments, reason = "Compiler invocation uses separate tool, input, output and cache paths")]
pub(super) fn nvcc_compile(cache: &Path, nvcc: &Path, gxx: &Path, src: &Path, mode: &str, out: &Path, includes: &[PathBuf], tools: Option<u64>) {
    let root = src.parent().and_then(Path::parent).expect("CUDA source root");
    let headers = ["kernels", "cubin"].iter().flat_map(|dir| collect_files(&root.join(dir), &["h", "cuh"])).collect::<Vec<_>>();
    let deps = local_deps(src, includes, &headers);
    let paths = std::iter::once(src).chain(deps.iter().map(PathBuf::as_path)).collect::<Vec<_>>();
    let mut flags = NVCC_FLAGS.to_vec();
    flags.extend([mode, "-o"]);
    let include_text = includes.iter().map(|path| path.to_string_lossy()).collect::<Vec<_>>();
    for include in &include_text {
        flags.extend(["-I", include]);
    }
    let key = fingerprint(&paths, &flags, tools.expect("hash nvcc compiler")).expect("hash nvcc inputs");
    let dir = cache.join(format!("{key:016x}"));
    fs::create_dir_all(&dir).expect("create nvcc artifact directory");
    let artifact = dir.join(out.file_name().expect("CUDA artifact name"));
    if !artifact.is_file() {
        let mut cmd = Command::new(nvcc);
        cmd.args(NVCC_FLAGS).arg(gxx);
        for include in includes {
            cmd.arg("-I").arg(include);
        }
        let tmp = artifact.with_extension("tmp");
        let status = cmd.arg(mode).arg(src).arg("-o").arg(&tmp).status();
        assert!(status.is_ok_and(|s| s.success()), "nvcc failed for {}", src.display());
        fs::rename(tmp, &artifact).expect("publish nvcc output");
    }
    materialize(&artifact, out);
}

pub(super) fn embed(gxx: &Path, cache: &Path, name: &str, payload: &Path, tools: Option<u64>) -> PathBuf {
    let obj = cache.join(format!("{name}_embed.o"));
    let flags = ["-x", "assembler", "-c"];
    let key = tools.and_then(|seed| fingerprint(&[payload], &flags, seed));
    cached(&obj, key, || {
        let asm = cache.join(format!("{name}_embed.s"));
        let escaped = payload.display().to_string().replace('\\', "\\\\").replace('"', "\\\"");
        write_if_changed(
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

pub(super) const Q4_ROOT: &str = "/home/ash/.cache/inkwell-q4c-build";

pub(super) fn mirror(src: &Path, dst: &Path) {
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

pub(super) fn replace_mirror(src: &Path, dst: &Path) {
    match fs::remove_dir_all(dst) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => panic!("clear canonical Q4 mirror: {e}"),
    }
    mirror(src, dst);
}

pub(super) fn q4_compile(cache: &Path, nvcc: &Path, gxx: &Path, manifest: &Path, src: &Path, outputs: &[(&str, &Path)], tools: Option<u64>) {
    // nvcc's anonymous-namespace symbols include the source path. Keep the
    // canonical spelling used by the driver lookups, but serialize staging
    // and compilation even when the builds use different target directories.
    let root = Path::new(Q4_ROOT);
    if fs::create_dir_all(root.join("cubin")).is_err() {
        println!("cargo:warning=Q4 CUDA staging unavailable; module lookup may fall back to clang kernels");
        for &(mode, out) in outputs {
            nvcc_compile(cache, nvcc, gxx, src, mode, out, &[manifest.join("kernels/include"), manifest.join("kernels")], tools);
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
        nvcc_compile(cache, nvcc, gxx, &staged, mode, out, &[root.join("kernels/include"), root.join("kernels")], tools);
    }
}
