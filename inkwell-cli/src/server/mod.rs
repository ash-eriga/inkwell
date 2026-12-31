//! OpenAI-compatible HTTP/1.1 + SSE inference server (`inkwell serve`), with
//! protocol adapters for Codex CLI (`/v1/responses`) and Claude Code
//! (`/v1/messages`).
//!
//! One inference worker thread owns the backend; connection threads only parse
//! requests, count tokens, and write responses. SSE bytes are therefore never
//! written while the generation lock is held.

mod admission;
mod http;
mod messages;
mod metrics;
mod responses;
mod sse;
mod routes;
mod types;
mod validation;
mod streaming;
mod warm;
#[cfg(test)]
mod tests;
#[cfg(all(unix, test))]
pub(crate) use tests::assert_pi_warm_token_prefix;
use std::io::ErrorKind;
use std::net::{IpAddr, SocketAddr, TcpListener};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use crate::backend::{Backend, EngineError};
use crate::chat_template::parse_effort;
use crate::prepared::{
    emit_context_provenance, validate_strict_context, PrepareContext,
};
use admission::{ServerInfo, InferJob, dispatch_job};
use http::write_error;
use metrics::ServerMetrics;
use routes::{ROUTES, handle_conn};
use streaming::unix_secs;

/// Set by the shutdown signal handler.
static STOP_SERVER: AtomicBool = AtomicBool::new(false);
/// Completion id sequence.
static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

/// Requests allowed to queue behind the single inference worker.
const MAX_PENDING_JOBS: usize = 64;
/// Concurrent connection cap; extra connections get a retryable 503.
const MAX_ACTIVE_CONNS: u64 = 256;
/// Header lines a request may carry before its blank terminator.
const MAX_HEADERS: usize = 128;
/// Largest body any endpoint accepts.
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
/// Largest body `/tokenize` accepts: bigger text only burns host CPU.
const MAX_TOKENIZE_BYTES: usize = 1024 * 1024;
/// How often a waiting reply checks whether its client is still there.
const PEER_POLL_INTERVAL: Duration = Duration::from_millis(50);
/// `max_tokens` a request gets when it names none.
const DEFAULT_MAX_TOKENS: usize = 2048;
/// Stop sequences one request may carry. `OpenAI` caps `stop` at four, but
/// Claude Code sends more.
const MAX_STOP_SEQUENCES: usize = 8;

/// Server launch configuration.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools, reason = "each bool is one independent CLI switch")]
pub struct ServeOpts {
    /// Checkpoint directory or label, echoed in the banner.
    pub model: String,
    /// Bind host (default `127.0.0.1`).
    pub host: String,
    /// Bind port (default `8080`); `0` lets the OS pick one.
    pub port: u16,
    /// Maximum context window.
    pub ctx: usize,
    /// Reasoning effort for requests that omit `reasoning_effort`.
    pub default_effort: String,
    /// Strict evaluation sampling/config mode.
    pub strict_eval: bool,
    /// Report the bound port on stdout for a parent launcher.
    pub announce_port: bool,
    /// Allow prefix reuse on a non-loopback bind (single-tenant containers).
    pub allow_prefix_reuse: bool,
    /// Serve requests naming any model with the loaded one.
    pub accept_any_model: bool,
    /// Model id reported and accepted instead of the backend's default label.
    pub served_model_name: Option<String>,
}

/// Effective prefix reuse state for the bound listener.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefixReuse {
    On,
    Off,
}

impl PrefixReuse {
    const fn label(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Off => "off",
        }
    }
}

/// Resolve whether prefix reuse is active for `bound` and `opts`, returning
/// any non-loopback notice or warning to emit on stderr.
fn resolve_prefix_reuse(bound: IpAddr, opts: &ServeOpts) -> (PrefixReuse, Option<String>) {
    if bound.is_loopback() {
        return (PrefixReuse::On, None);
    }
    if opts.allow_prefix_reuse {
        (
            PrefixReuse::On,
            Some(format!(
                "inkwell serve: prefix reuse explicitly enabled on non-loopback bind {bound}; intended for single-tenant container port-forwarding (e.g. 127.0.0.1:<port>:8080)"
            )),
        )
    } else {
        (
            PrefixReuse::Off,
            Some(format!(
                "inkwell serve: warning: prefix reuse is off on non-loopback bind {bound}; every turn will re-prefill the full prompt. Pass --allow-prefix-reuse for trusted single-tenant or container deployments"
            )),
        )
    }
}

/// Enable prefix reuse on loopback binds and wherever `--allow-prefix-reuse`
/// opts in, noting the non-loopback case on stderr. Returns the active mode.
fn apply_prefix_reuse(backend: &mut dyn Backend, bound: IpAddr, opts: &ServeOpts) -> PrefixReuse {
    let (mode, notice) = resolve_prefix_reuse(bound, opts);
    if mode == PrefixReuse::On {
        backend.enable_local_prefix_reuse();
    }
    if let Some(message) = notice {
        eprintln!("{message}");
    }
    mode
}

/// Format the startup banner printed to stderr once the listener is bound.
fn startup_banner(
    bound: SocketAddr,
    opts: &ServeOpts,
    served_model_id: &str,
    prefix_reuse: PrefixReuse,
) -> String {
    format!(
        "\ninkwell server listening on http://{bound}\n  model:        {}\n  max_ctx:      {}\n  served as:    {}\n  prefix_reuse: {}\n  endpoints:    {}\n",
        opts.model,
        opts.ctx,
        served_model_id,
        prefix_reuse.label(),
        ROUTES
            .iter()
            .map(|(path, method)| format!("{method} {path}"))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Serve until SIGHUP, SIGINT, or SIGTERM, with an already loaded backend.
///
/// # Errors
///
/// [`EngineError::Unsupported`] for an invalid default effort,
/// [`EngineError::Internal`] when the listener cannot bind.
pub fn run_server(opts: &ServeOpts, mut backend: Box<dyn Backend>) -> Result<(), EngineError> {
    let default_effort = parse_effort(Some(&opts.default_effort))?;
    let served_model_id = match &opts.served_model_name {
        Some(name) if name.trim().is_empty() => {
            return Err(EngineError::Unsupported("served model name must not be empty".into()));
        }
        Some(name) => name.clone(),
        None => backend.model_id().to_owned(),
    };
    let prepare = PrepareContext::from_backend(backend.as_ref(), opts.strict_eval.into());
    if opts.strict_eval {
        validate_strict_context(&prepare).map_err(|error| EngineError::Unsupported(error.to_string()))?;
        emit_context_provenance("serve-startup", &prepare);
    }
    let host = opts.host.strip_prefix('[')
        .and_then(|host| host.strip_suffix(']')).unwrap_or(&opts.host);
    let listener = TcpListener::bind((host, opts.port)).map_err(|e| {
        eprintln!("inkwell serve: failed to bind {}:{}: {e}", opts.host, opts.port);
        EngineError::Internal("server bind failed")
    })?;
    listener.set_nonblocking(true).map_err(|e| {
        eprintln!("inkwell serve: failed to configure the listener: {e}");
        EngineError::Internal("server listener setup failed")
    })?;
    let bound = listener
        .local_addr()
        .map_err(|_| EngineError::Internal("server listener has no local address"))?;
    let prefix_reuse = apply_prefix_reuse(backend.as_mut(), bound.ip(), opts);
    #[cfg(unix)]
    let _signals = SignalHandlers::install()?;
    eprintln!("{}", startup_banner(bound, opts, &served_model_id, prefix_reuse));

    let info = ServerInfo {
        model_id: served_model_id,
        accept_any_model: opts.accept_any_model,
        max_ctx: backend.max_ctx(),
        default_effort,
        prepare,
        created: unix_secs(),
        encoder: backend.shared_encoder(),
        jobs: None,
        active_conns: AtomicU64::new(0),
        prefix_reuse: prefix_reuse == PrefixReuse::On,
        priority: Mutex::default(),
        metrics: ServerMetrics::new(),
    };
    if opts.announce_port {
        use std::io::Write as _;
        let mut out = std::io::stdout().lock();
        writeln!(out, "inkwell-ready {}", bound.port())
            .and_then(|()| out.flush())
            .map_err(|_| EngineError::Internal("cannot announce the server port"))?;
    }
    let stop = Arc::new(AtomicBool::new(false));
    serve_with(listener, backend, info, &stop);
    eprintln!("\ninkwell server stopped.");
    Ok(())
}

#[cfg(unix)]
extern "C" fn handle_shutdown_signal(sig: libc::c_int) {
    if STOP_SERVER.swap(true, Ordering::Relaxed) {
        // SAFETY: _exit is async-signal-safe and does not run destructors.
        unsafe { libc::_exit(128 + sig) };
    }
}

#[cfg(unix)]
struct SignalHandlers(Vec<(libc::c_int, libc::sigaction)>);

#[cfg(unix)]
impl SignalHandlers {
    fn install() -> Result<Self, EngineError> {
        STOP_SERVER.store(false, Ordering::Relaxed);
        let mut handlers = Self(Vec::with_capacity(3));
        for sig in [libc::SIGHUP, libc::SIGINT, libc::SIGTERM] {
            // SAFETY: zero initializes the action; sigemptyset initializes its mask.
            let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
            action.sa_sigaction = handle_shutdown_signal as *const () as libc::sighandler_t;
            action.sa_flags = libc::SA_RESTART;
            let mut previous = std::mem::MaybeUninit::uninit();
            // SAFETY: both action and previous are valid for sigaction, which
            // initializes previous on success. The handler uses only signal-safe operations.
            unsafe {
                libc::sigemptyset(&raw mut action.sa_mask);
                if libc::sigaction(sig, &raw const action, previous.as_mut_ptr()) != 0 {
                    return Err(EngineError::Internal("server signal handler setup failed"));
                }
                handlers.0.push((sig, previous.assume_init()));
            }
        }
        Ok(handlers)
    }
}

#[cfg(unix)]
impl Drop for SignalHandlers {
    fn drop(&mut self) {
        for (sig, previous) in self.0.drain(..).rev() {
            // SAFETY: restore the previously installed action for this signal.
            unsafe { libc::sigaction(sig, &raw const previous, std::ptr::null_mut()) };
        }
        STOP_SERVER.store(false, Ordering::Relaxed);
    }
}

/// `true` when the server should stop: caller-requested or an OS signal.
fn stop_requested(stop: &AtomicBool) -> bool {
    stop.load(Ordering::Relaxed) || STOP_SERVER.load(Ordering::Relaxed)
}

/// Serve a bound listener until `stop` is set. Split out so tests can bind an
/// ephemeral port and stop the server deterministically.
fn try_admit_connection(active: &AtomicU64) -> bool {
    let mut count = active.load(Ordering::Relaxed);
    while count < MAX_ACTIVE_CONNS {
        match active.compare_exchange_weak(count, count + 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(observed) => count = observed,
        }
    }
    false
}

#[cfg(unix)]
fn resource_exhausted(error: &std::io::Error) -> bool {
    matches!(error.raw_os_error(), Some(code) if code == libc::EMFILE || code == libc::ENFILE)
}

#[cfg(not(unix))]
fn resource_exhausted(_error: &std::io::Error) -> bool {
    false
}

/// Accept errors that are transient: a peer that went away before accept, or
/// descriptor exhaustion that clears when connections close.
fn transient_accept_error(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        ErrorKind::ConnectionAborted | ErrorKind::ConnectionReset | ErrorKind::BrokenPipe
    ) || resource_exhausted(error)
}

fn reject_unspawned_connection(mut stream: std::net::TcpStream, info: &ServerInfo) {
    let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
    let _ = write_error(
        &mut stream,
        503,
        "service_unavailable",
        "cannot start a connection thread",
    );
    info.active_conns.fetch_sub(1, Ordering::Relaxed);
}

fn serve_with(
    listener: TcpListener,
    mut backend: Box<dyn Backend>,
    info: ServerInfo,
    stop: &Arc<AtomicBool>,
) {
    let (job_tx, job_rx) = mpsc::sync_channel::<InferJob>(MAX_PENDING_JOBS);
    let info = Arc::new(info.with_jobs(job_tx));
    info.metrics.refresh_engine(backend.as_ref());

    let accept_info = Arc::clone(&info);
    let accept_stop = Arc::clone(stop);
    let active_job = Arc::new(Mutex::new(None::<Arc<AtomicBool>>));
    let accept_job = Arc::clone(&active_job);
    let accept = std::thread::spawn(move || {
        while !stop_requested(&accept_stop) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    // Linux does not inherit O_NONBLOCK from the listener.
                    let _ = stream.set_nonblocking(false);
                    // A token is small and latency-critical: Nagle would hold it
                    // back waiting for data the client already gave up on.
                    let _ = stream.set_nodelay(true);
                    if !try_admit_connection(&accept_info.active_conns) {
                        metrics::add(&accept_info.metrics.queue_rejections_conn_cap, 1);
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
                        let _ = write_error(
                            &mut stream,
                            503,
                            "service_unavailable",
                            "too many active connections",
                        );
                        continue;
                    }
                    let handoff = Arc::new(Mutex::new(Some(stream)));
                    let worker = Arc::clone(&handoff);
                    let conn_info = Arc::clone(&accept_info);
                    let spawned = std::thread::Builder::new()
                        .name("inkwell-conn".to_owned())
                        .spawn(move || {
                            if let Some(stream) = worker.lock().expect("connection handoff lock").take() {
                                let _ = handle_conn(stream, &conn_info);
                            }
                            conn_info.active_conns.fetch_sub(1, Ordering::Relaxed);
                        });
                    if let Err(error) = spawned {
                        eprintln!("inkwell serve: failed to spawn a connection thread: {error}");
                        match handoff.lock().expect("connection handoff lock").take() {
                            Some(stream) => reject_unspawned_connection(stream, &accept_info),
                            None => {
                                accept_info.active_conns.fetch_sub(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
                Err(ref e) if e.kind() == ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(ref e) if e.kind() == ErrorKind::Interrupted => {}
                Err(ref e) if transient_accept_error(e) => {
                    eprintln!("inkwell serve: transient accept error: {e}; retrying");
                    std::thread::sleep(Duration::from_millis(50));
                }
                Err(e) => {
                    eprintln!("inkwell serve: accept failed: {e}");
                    break;
                }
            }
        }
        drop(listener);
        accept_stop.store(true, Ordering::Relaxed);
        if let Some(cancel) = accept_job.lock().expect("active job lock").as_ref() {
            cancel.store(true, Ordering::Relaxed);
        }
    });

    while !stop_requested(stop) {
        match job_rx.recv_timeout(Duration::from_millis(10)) {
            Ok(job) => {
                {
                    let mut active = active_job.lock().expect("active job lock");
                    if stop_requested(stop) { break; }
                    *active = Some(Arc::clone(&job.cancel));
                }
                dispatch_job(backend.as_mut(), &job, &info);
                *active_job.lock().expect("active job lock") = None;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    drop(info);
    let _ = accept.join();
}
