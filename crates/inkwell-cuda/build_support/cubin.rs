use super::{fingerprint, local_deps, collect_files, Path, PathBuf, fs, Command};
use super::cache::{cached, materialize, write_if_changed};

pub(super) const NVCC_FLAGS: &[&str] = &["-O3", "-std=c++17"];

pub(super) const NVCC_ENV: &[&str] = &[
    "PATH", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "CPATH", "CPLUS_INCLUDE_PATH",
    "COMPILER_PATH", "GCC_EXEC_PREFIX",
];

/// Build nvcc `-gencode` flags: native SASS (`code=sm_XX`) for each requested
/// architecture plus a single PTX (`code=compute_XX`) for the highest numeric
/// compute capability so newer GPUs can JIT without bloating the fatbin.
pub(super) fn gencode_flags(arches: &[String]) -> Vec<String> {
    let mut flags = Vec::with_capacity(arches.len() * 2 + 2);
    let mut max_cc: Option<(u32, &str)> = None;
    for arch in arches {
        let cc = arch.strip_prefix("sm_").expect("parse_arches validates sm_XX");
        let num = cc.parse::<u32>().expect("parse_arches validates numeric sm_XX");
        if max_cc.is_none_or(|(best, _)| num > best) {
            max_cc = Some((num, cc));
        }
        flags.push("-gencode".to_owned());
        flags.push(format!("arch=compute_{cc},code=sm_{cc}"));
    }
    if let Some((_, cc)) = max_cc {
        flags.push("-gencode".to_owned());
        flags.push(format!("arch=compute_{cc},code=compute_{cc}"));
    }
    flags
}

#[expect(clippy::too_many_arguments, reason = "Compiler invocation uses separate tool, input, output, cache and arch paths")]
pub(super) fn nvcc_compile(cache: &Path, nvcc: &Path, gxx: &Path, src: &Path, mode: &str, out: &Path, includes: &[PathBuf], tools: Option<u64>, arches: &[String]) {
    let root = src.parent().and_then(Path::parent).expect("CUDA source root");
    let headers = ["kernels", "cubin"].iter().flat_map(|dir| collect_files(&root.join(dir), &["h", "cuh"])).collect::<Vec<_>>();
    let deps = local_deps(src, includes, &headers);
    let paths = std::iter::once(src).chain(deps.iter().map(PathBuf::as_path)).collect::<Vec<_>>();
    let gencode = gencode_flags(arches);
    let mut flags = NVCC_FLAGS.to_vec();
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
        cmd.args(NVCC_FLAGS).arg("-ccbin").arg(gxx).args(&gencode);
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
