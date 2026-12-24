use super::{fingerprint, key_path, source_fingerprint, local_deps, collect_files, Path, PathBuf, fs, Command};
use super::cache::{cached, materialize, write_if_changed};

pub(super) const NVCC_FLAGS: &[&str] = &["-O3", "-std=c++17"];

/// Variables that change nvcc output. `PATH` is not one: nvcc finds its own
/// tools next to itself, and [`host_compiler_identity`] covers the host ones.
pub(super) const NVCC_ENV: &[&str] = &[
    "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS",
];

/// The compiler and assembler that `gxx` really runs. A wrapper such as ccache
/// picks them from `PATH`, so its own path and contents do not identify them.
pub(super) fn host_compiler_identity(gxx: &Path) -> String {
    let ask = |arg: &str| {
        let output = Command::new(gxx).arg(arg).output().expect("query nvcc host compiler");
        String::from_utf8_lossy(&output.stdout).trim().to_owned()
    };
    let mut identity = ask("--version");
    for program in ["cc1plus", "as"] {
        let name = ask(&format!("-print-prog-name={program}"));
        // A bare name means that the driver searches PATH for it.
        let path = super::resolve_host_cxx(name.as_ref(), super::env::var_os("PATH").as_deref());
        let file = path.and_then(|path| path.canonicalize().ok());
        let stat = file.as_ref().and_then(|path| fs::metadata(path).ok()).map(|m| (m.len(), m.modified().ok()));
        identity.push_str(&format!("\n{program}={name} {file:?} {stat:?}"));
    }
    identity
}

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
    let root = src.parent().and_then(Path::parent).expect("CUDA source root");
    let headers = ["kernels", "cubin"].iter().flat_map(|dir| collect_files(&root.join(dir), &["h", "cuh"])).collect::<Vec<_>>();
    let deps = local_deps(src, includes, &headers);
    let paths = std::iter::once(src).chain(deps.iter().map(PathBuf::as_path)).collect::<Vec<_>>();
    let gencode = gencode_flags(arches);
    let mut flags = NVCC_FLAGS.to_vec();
    flags.extend(gencode.iter().map(String::as_str));
    flags.extend([mode, "-o"]);
    let include_keys = includes.iter().map(|path| key_path(root, path).expect("resolve CUDA include directory")).collect::<Vec<_>>();
    let include_text = include_keys.iter().map(|path| path.to_string_lossy()).collect::<Vec<_>>();
    for include in &include_text {
        flags.extend(["-I", include]);
    }
    let key = source_fingerprint(root, &paths, &flags, tools.expect("hash nvcc compiler")).expect("hash nvcc inputs");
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

/// One nvcc invocation: source under `cubin/`, output mode, output name and
/// whether it includes the shared kernel headers.
pub(super) type NvccJob = (&'static str, &'static str, &'static str, bool);

pub(super) const NVCC_JOBS: &[NvccJob] = &[
    ("exl3_q4_cubin.cu", "-fatbin", "exl3_q4.fatbin", true),
    ("exl3_q4_cubin.cu", "-c", "exl3_q4_cubin.o", true),
    ("exl3_moe_cubin.cu", "-c", "exl3_moe_cubin.o", false),
    ("exl3_aux_cubin.cu", "-fatbin", "exl3_aux.fatbin", false),
    ("exl3_aux_cubin.cu", "-c", "exl3_aux_host.o", false),
];

/// Call `run` once per item on at most `workers` threads. A panic in any call
/// fails the build after the running calls finish.
pub(super) fn parallel<T: Sync>(items: &[T], workers: usize, run: impl Fn(&T) + Sync) {
    let next = super::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers.clamp(1, items.len().max(1)) {
            scope.spawn(|| {
                while let Some(item) = items.get(next.fetch_add(1, super::Ordering::SeqCst)) {
                    run(item);
                }
            });
        }
    });
}

/// Cargo's `-j` limit, or one worker when Cargo does not pass it.
pub(super) fn build_jobs() -> usize {
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    super::env::var("NUM_JOBS").ok().and_then(|jobs| jobs.parse().ok()).unwrap_or(1).min(cores)
}
