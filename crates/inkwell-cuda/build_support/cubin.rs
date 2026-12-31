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
#[cfg(test)]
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
    super::env::var("NUM_JOBS").ok().and_then(|jobs| jobs.parse().ok()).unwrap_or(1).clamp(1, cores)
}

#[derive(Debug, PartialEq, Eq)]
enum JobserverAuth {
    Pipe(i32, i32),
    Fifo(PathBuf),
}

fn parse_jobserver_auth(makeflags: &str) -> Option<JobserverAuth> {
    let mut auth = None;
    let mut legacy = None;
    for token in makeflags.split_ascii_whitespace() {
        if let Some(value) = token.strip_prefix("--jobserver-auth=") {
            auth = Some(value);
        } else if let Some(value) = token.strip_prefix("--jobserver-fds=") {
            legacy = Some(value);
        }
    }
    let spec = auth.or(legacy)?;
    if let Some(path) = spec.strip_prefix("fifo:") {
        return (!path.is_empty()).then(|| JobserverAuth::Fifo(PathBuf::from(path)));
    }
    let (read, write) = spec.split_once(',')?;
    let (read_fd, write_fd) = (read.parse::<i32>().ok()?, write.parse::<i32>().ok()?);
    (read_fd >= 0 && write_fd >= 0).then_some(JobserverAuth::Pipe(read_fd, write_fd))
}

#[cfg(target_os = "linux")]
mod sys {
    pub(super) const F_GETFD: i32 = 1;
    pub(super) const F_GETFL: i32 = 3;
    pub(super) const F_SETFL: i32 = 4;
    pub(super) const O_NONBLOCK: i32 = 0o4000;
    pub(super) const POLLIN: i16 = 0x1;

    #[repr(C)]
    pub(super) struct PollFd {
        pub(super) fd: i32,
        pub(super) events: i16,
        pub(super) revents: i16,
    }

    extern "C" {
        pub(super) fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        pub(super) fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
        pub(super) fn read(fd: i32, buf: *mut std::ffi::c_void, count: usize) -> isize;
        pub(super) fn write(fd: i32, buf: *const std::ffi::c_void, count: usize) -> isize;
    }
}

enum JobserverKind {
    #[cfg(target_os = "linux")]
    Pipe { read_fd: i32, write_fd: i32 },
    #[cfg(target_os = "linux")]
    Fifo(fs::File),
}

/// Client for Cargo / GNU Make's POSIX jobserver protocol without extra crates.
/// The build script already owns one implicit slot; tokens acquired here only
/// authorize *additional* concurrent workers.
pub(super) struct Jobserver {
    kind: JobserverKind,
}

pub(super) struct JobserverToken<'a> {
    #[cfg(target_os = "linux")]
    write_fd: i32,
    #[cfg(target_os = "linux")]
    byte: u8,
    _owner: std::marker::PhantomData<&'a Jobserver>,
}

#[cfg(target_os = "linux")]
impl Drop for JobserverToken<'_> {
    fn drop(&mut self) {
        // SAFETY: `write_fd` stays open while the borrowed `Jobserver` lives.
        loop {
            let written = unsafe { sys::write(self.write_fd, (&self.byte as *const u8).cast(), 1) };
            if written == 1 {
                return;
            }
            if written == -1 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return;
        }
    }
}

impl Jobserver {
    pub(super) fn from_env() -> Option<Self> {
        let flags = super::env::var("CARGO_MAKEFLAGS")
            .or_else(|_| super::env::var("MAKEFLAGS"))
            .ok()?;
        Self::from_makeflags(&flags)
    }

    pub(super) fn from_makeflags(makeflags: &str) -> Option<Self> {
        let auth = parse_jobserver_auth(makeflags)?;
        #[cfg(target_os = "linux")]
        {
            match auth {
                JobserverAuth::Pipe(read_fd, write_fd) => {
                    // SAFETY: `F_GETFD` only probes whether the inherited descriptors are open.
                    let valid = unsafe {
                        sys::fcntl(read_fd, sys::F_GETFD) != -1 && sys::fcntl(write_fd, sys::F_GETFD) != -1
                    };
                    valid.then_some(Self { kind: JobserverKind::Pipe { read_fd, write_fd } })
                }
                JobserverAuth::Fifo(path) => {
                    use std::os::unix::fs::OpenOptionsExt;
                    let file = fs::OpenOptions::new()
                        .read(true)
                        .write(true)
                        .custom_flags(sys::O_NONBLOCK)
                        .open(path)
                        .ok()?;
                    Some(Self { kind: JobserverKind::Fifo(file) })
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = auth;
            None
        }
    }

    pub(super) fn try_acquire(&self) -> Option<JobserverToken<'_>> {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            let (read_fd, write_fd, is_pipe) = match &self.kind {
                JobserverKind::Pipe { read_fd, write_fd } => (*read_fd, *write_fd, true),
                JobserverKind::Fifo(file) => {
                    let fd = file.as_raw_fd();
                    (fd, fd, false)
                }
            };
            // Check readiness before touching O_NONBLOCK so an empty shared pipe
            // never has its open-file-description flags modified.
            let mut pfd = sys::PollFd { fd: read_fd, events: sys::POLLIN, revents: 0 };
            // SAFETY: `pfd` points to a valid single `PollFd` entry.
            let ready = loop {
                let rc = unsafe { sys::poll(&mut pfd, 1, 0) };
                if rc == -1 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                break rc;
            };
            if ready <= 0 || (pfd.revents & sys::POLLIN) == 0 {
                return None;
            }
            struct RestoreFlags {
                fd: i32,
                flags: i32,
            }
            impl Drop for RestoreFlags {
                fn drop(&mut self) {
                    // SAFETY: restoring previously retrieved file status flags on an open fd.
                    unsafe { sys::fcntl(self.fd, sys::F_SETFL, self.flags) };
                }
            }
            let _restore = if is_pipe {
                // SAFETY: `F_GETFL` reads flags on an open fd.
                let flags = unsafe { sys::fcntl(read_fd, sys::F_GETFL) };
                if flags == -1 {
                    return None;
                }
                if (flags & sys::O_NONBLOCK) == 0 {
                    // SAFETY: temporarily enabling O_NONBLOCK prevents blocking if a sibling races us.
                    if unsafe { sys::fcntl(read_fd, sys::F_SETFL, flags | sys::O_NONBLOCK) } == -1 {
                        return None;
                    }
                    Some(RestoreFlags { fd: read_fd, flags })
                } else {
                    None
                }
            } else {
                None
            };
            let mut byte = 0u8;
            loop {
                // SAFETY: `byte` is a valid 1-byte buffer and `read_fd` is open and non-blocking.
                let n = unsafe { sys::read(read_fd, (&mut byte as *mut u8).cast(), 1) };
                if n == 1 {
                    return Some(JobserverToken {
                        write_fd,
                        byte,
                        _owner: std::marker::PhantomData,
                    });
                }
                if n == -1 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return None;
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }
}

/// Run `items` using the build script's inherited slot plus up to
/// `max_workers - 1` tokens acquired from `jobserver`. Every acquired token is
/// returned when its worker finishes or unwinds.
pub(super) fn parallel_with_jobserver<T: Sync>(
    items: &[T],
    max_workers: usize,
    jobserver: Option<&Jobserver>,
    run: impl Fn(&T) + Sync,
) {
    if items.is_empty() {
        return;
    }
    let extra_limit = max_workers.clamp(1, items.len()).saturating_sub(1);
    let mut tokens = Vec::new();
    if let Some(client) = jobserver {
        for _ in 0..extra_limit {
            match client.try_acquire() {
                Some(token) => tokens.push(token),
                None => break,
            }
        }
    }
    if tokens.is_empty() {
        for item in items {
            run(item);
        }
        return;
    }
    let next = super::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for token in tokens {
            scope.spawn(|| {
                let _token = token;
                while let Some(item) = items.get(next.fetch_add(1, super::Ordering::SeqCst)) {
                    run(item);
                }
            });
        }
        // Main thread uses the build script's inherited jobserver slot.
        while let Some(item) = items.get(next.fetch_add(1, super::Ordering::SeqCst)) {
            run(item);
        }
    });
}
