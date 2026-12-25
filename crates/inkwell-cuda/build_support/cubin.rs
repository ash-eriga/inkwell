use super::{fingerprint, local_deps, collect_files, Path, PathBuf, fs, Command};
use super::cache::{cached, materialize, write_if_changed};

pub(super) const NVCC_FLAGS: &[&str] = &["-O3", "-std=c++17"];

pub(super) const NVCC_ENV: &[&str] = &[
    "PATH", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "CPATH", "CPLUS_INCLUDE_PATH",
    "COMPILER_PATH", "GCC_EXEC_PREFIX",
];

/// Build nvcc `-gencode` flags for each requested architecture: native SASS
/// (`code=sm_XX`) plus PTX (`code=compute_XX`) so newer GPUs can JIT.
pub(super) fn gencode_flags(arches: &[String]) -> Vec<String> {
    let mut flags = Vec::with_capacity(arches.len() * 4);
    for arch in arches {
        let cc = arch.strip_prefix("sm_").expect("parse_arches validates sm_XX");
        flags.push("-gencode".to_owned());
        flags.push(format!("arch=compute_{cc},code=sm_{cc}"));
        flags.push("-gencode".to_owned());
        flags.push(format!("arch=compute_{cc},code=compute_{cc}"));
    }
    flags
}

#[expect(clippy::too_many_arguments, reason = "Compiler invocation uses separate tool, input, output, cache and arch paths")]
pub(super) fn nvcc_compile(cache: &Path, nvcc: &Path, gxx: &Path, src: &Path, mode: &str, out: &Path, includes: &[PathBuf], tools: Option<u64>, arches: &[String]) {
    nvcc_compile_extra(cache, nvcc, gxx, src, mode, out, includes, &[], tools, arches);
}

#[expect(clippy::too_many_arguments, reason = "Compiler invocation uses separate tool, input, output, cache, flag and arch paths")]
pub(super) fn nvcc_compile_extra(cache: &Path, nvcc: &Path, gxx: &Path, src: &Path, mode: &str, out: &Path, includes: &[PathBuf], extra_flags: &[&str], tools: Option<u64>, arches: &[String]) {
    let root = src.parent().and_then(Path::parent).expect("CUDA source root");
    let headers = ["kernels", "cubin"].iter().flat_map(|dir| collect_files(&root.join(dir), &["h", "cuh"])).collect::<Vec<_>>();
    let deps = local_deps(src, includes, &headers);
    let paths = std::iter::once(src).chain(deps.iter().map(PathBuf::as_path)).collect::<Vec<_>>();
    let gencode = gencode_flags(arches);
    let mut flags = NVCC_FLAGS.to_vec();
    flags.extend(extra_flags.iter().copied());
    flags.extend(gencode.iter().map(String::as_str));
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
        cmd.args(NVCC_FLAGS).args(extra_flags).arg("-ccbin").arg(gxx).args(&gencode);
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
