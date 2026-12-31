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

/// One nvcc invocation: source under `cubin/`, output mode, output name and
/// whether it includes the shared kernel headers.
pub(super) type NvccJob = (&'static str, &'static str, &'static str, bool);

pub(super) const NVCC_JOBS: &[NvccJob] = &[
    ("exl3_q4_cubin.cu", "-fatbin", "exl3_q4.fatbin", true),
    ("exl3_q4_cubin.cu", "-c", "exl3_q4_cubin.o", true),
    ("exl3_moe_cubin.cu", "-c", "exl3_moe_cubin.o", false),
    ("exl3_aux_cubin.cu", "-fatbin", "exl3_aux.fatbin", true),
    ("exl3_aux_cubin.cu", "-c", "exl3_aux_host.o", true),
];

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
    pub(super) const F_DUPFD_CLOEXEC: i32 = 1030;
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
        pub(super) fn close(fd: i32) -> i32;
    }

    pub(super) fn dup_cloexec(fd: i32) -> Option<i32> {
        // SAFETY: `F_DUPFD_CLOEXEC` only duplicates an open descriptor with FD_CLOEXEC
        // on the new descriptor; it never mutates open-file-description flags (O_NONBLOCK).
        let dup = unsafe { fcntl(fd, F_DUPFD_CLOEXEC, 0) };
        (dup >= 0).then_some(dup)
    }

    pub(super) fn poll_readable(fd: i32) -> bool {
        let mut pfd = PollFd { fd, events: POLLIN, revents: 0 };
        loop {
            // SAFETY: `pfd` points to a valid single `PollFd` entry.
            let rc = unsafe { poll(&mut pfd, 1, 0) };
            if rc == -1 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return rc > 0 && (pfd.revents & POLLIN) != 0;
        }
    }

    pub(super) fn read_token(fd: i32) -> Option<u8> {
        let mut byte = 0u8;
        loop {
            // SAFETY: `byte` is a valid 1-byte buffer and `fd` is open.
            let n = unsafe { read(fd, (&mut byte as *mut u8).cast(), 1) };
            if n == 1 {
                return Some(byte);
            }
            if n == -1 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return None;
        }
    }

    pub(super) fn write_token(fd: i32, byte: u8) {
        loop {
            // SAFETY: `fd` stays open while the caller's token guard or `PipeShared` lives.
            let written = unsafe { write(fd, (&byte as *const u8).cast(), 1) };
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

#[cfg(target_os = "linux")]
struct PipeFds {
    read_fd: i32,
    write_fd: i32,
}

#[cfg(target_os = "linux")]
impl Drop for PipeFds {
    fn drop(&mut self) {
        // SAFETY: `PipeFds` owns these duplicated descriptors exclusively.
        unsafe {
            sys::close(self.read_fd);
            sys::close(self.write_fd);
        }
    }
}

#[cfg(target_os = "linux")]
#[derive(Default)]
struct PipeState {
    busy: bool,
    waiting: bool,
    dropped: bool,
    ready: Option<u8>,
}

#[cfg(target_os = "linux")]
struct PipeShared {
    fds: PipeFds,
    lock: std::sync::Mutex<PipeState>,
    cvar: std::sync::Condvar,
}

#[cfg(target_os = "linux")]
struct PipeClient(std::sync::Arc<PipeShared>);

#[cfg(target_os = "linux")]
impl PipeClient {
    fn new(read_fd: i32, write_fd: i32) -> Option<Self> {
        let dup_r = sys::dup_cloexec(read_fd)?;
        let Some(dup_w) = sys::dup_cloexec(write_fd) else {
            // SAFETY: `dup_r` was just created by `dup_cloexec` and has no other owner.
            unsafe { sys::close(dup_r) };
            return None;
        };
        Some(Self(std::sync::Arc::new(PipeShared {
            fds: PipeFds { read_fd: dup_r, write_fd: dup_w },
            lock: std::sync::Mutex::new(PipeState::default()),
            cvar: std::sync::Condvar::new(),
        })))
    }

    fn try_acquire(&self) -> Option<(i32, u8)> {
        {
            let mut state = self.0.lock.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(byte) = state.ready.take() {
                return Some((self.0.fds.write_fd, byte));
            }
            if state.busy || !sys::poll_readable(self.0.fds.read_fd) {
                return None;
            }
            state.busy = true;
            state.waiting = true;
        }
        let shared = std::sync::Arc::clone(&self.0);
        // Run the blocking 1-byte read on a helper thread so we never call
        // F_SETFL(O_NONBLOCK) on the inherited pipe's shared open file description.
        let spawned = std::thread::Builder::new().name("jobserver-read".to_owned()).spawn(move || {
            let token = sys::read_token(shared.fds.read_fd);
            let return_byte = {
                let mut state = shared.lock.lock().unwrap_or_else(|e| e.into_inner());
                let return_byte = match token {
                    Some(byte) if state.waiting && !state.dropped => {
                        state.waiting = false;
                        state.ready = Some(byte);
                        None
                    }
                    Some(byte) => Some(byte),
                    None => {
                        state.waiting = false;
                        None
                    }
                };
                if return_byte.is_none() {
                    state.busy = false;
                    shared.cvar.notify_all();
                }
                return_byte
            };
            if let Some(byte) = return_byte {
                sys::write_token(shared.fds.write_fd, byte);
                let mut state = shared.lock.lock().unwrap_or_else(|e| e.into_inner());
                state.busy = false;
                shared.cvar.notify_all();
            }
        });
        if spawned.is_err() {
            let mut state = self.0.lock.lock().unwrap_or_else(|e| e.into_inner());
            state.busy = false;
            state.waiting = false;
            return None;
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
        let mut state = self.0.lock.lock().unwrap_or_else(|e| e.into_inner());
        while state.busy {
            let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) else {
                break;
            };
            let (next, _) = self.0.cvar.wait_timeout(state, remaining).unwrap_or_else(|e| e.into_inner());
            state = next;
        }
        state.waiting = false;
        state.ready.take().map(|byte| (self.0.fds.write_fd, byte))
    }
}

#[cfg(target_os = "linux")]
impl Drop for PipeClient {
    fn drop(&mut self) {
        let mut state = self.0.lock.lock().unwrap_or_else(|e| e.into_inner());
        state.dropped = true;
        state.waiting = false;
        if let Some(byte) = state.ready.take() {
            drop(state);
            sys::write_token(self.0.fds.write_fd, byte);
        }
    }
}

enum JobserverKind {
    #[cfg(target_os = "linux")]
    Pipe(PipeClient),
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
        sys::write_token(self.write_fd, self.byte);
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
                    valid
                        .then(|| PipeClient::new(read_fd, write_fd))
                        .flatten()
                        .map(|pipe| Self { kind: JobserverKind::Pipe(pipe) })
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
            let (write_fd, byte) = match &self.kind {
                JobserverKind::Pipe(pipe) => pipe.try_acquire()?,
                JobserverKind::Fifo(file) => {
                    let fd = file.as_raw_fd();
                    (fd, sys::read_token(fd)?)
                }
            };
            Some(JobserverToken {
                write_fd,
                byte,
                _owner: std::marker::PhantomData,
            })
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
