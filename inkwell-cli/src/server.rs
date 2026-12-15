//! OpenAI-compatible HTTP/1.1 + SSE inference server (`inkwell serve`).
//!
//! One inference worker thread owns the backend; connection threads only parse
//! requests and write responses. SSE bytes are therefore never written while the
//! generation lock is held.

use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender, SyncSender};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::backend::{Backend, EngineError, GenChunk, GenParams, GenStats};
use crate::chat_template::{
    encode_parts, parse_effort, render_parts, ChatMessage, PromptPart, ToolCall, ToolSpec,
};

/// Set by the SIGINT handler; every loop checks it.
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
/// Largest body `/tokenize` accepts: bigger text only monopolizes the worker.
const MAX_TOKENIZE_BYTES: usize = 1024 * 1024;
/// How often a non-streaming reply checks whether its client is still there.
const PEER_POLL_INTERVAL: Duration = Duration::from_millis(50);
/// `/tokenize`'s wait for the shared worker.
const TOKENIZE_TIMEOUT: Duration = Duration::from_secs(30);
/// `max_tokens` a request gets when it names none.
const DEFAULT_MAX_TOKENS: usize = 2048;
/// The API caps `stop` at four sequences.
const MAX_STOP_SEQUENCES: usize = 4;

/// Routes with their method, in documentation order.
const ROUTES: &[(&str, &str)] = &[
    ("/", "GET"),
    ("/health", "GET"),
    ("/v1/models", "GET"),
    ("/v1/chat/completions", "POST"),
    ("/v1/completions", "POST"),
    ("/tokenize", "POST"),
];

/// Server launch configuration.
#[derive(Debug, Clone)]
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
}

/// Serve until SIGINT, loading nothing: the caller passes a ready backend.
///
/// # Errors
///
/// [`EngineError::Unsupported`] for an invalid default effort,
/// [`EngineError::Internal`] when the listener cannot bind.
pub fn run_server(opts: &ServeOpts, backend: Box<dyn Backend>) -> Result<(), EngineError> {
    let default_effort = parse_effort(Some(&opts.default_effort))?;
    let addr = format!("{}:{}", opts.host, opts.port);
    let listener = TcpListener::bind(&addr).map_err(|e| {
        eprintln!("inkwell serve: failed to bind {addr}: {e}");
        EngineError::Internal("server bind failed")
    })?;
    listener.set_nonblocking(true).map_err(|e| {
        eprintln!("inkwell serve: failed to configure the listener: {e}");
        EngineError::Internal("server listener setup failed")
    })?;
    let bound = listener
        .local_addr()
        .map_err(|_| EngineError::Internal("server listener has no local address"))?;
    eprintln!(
        "\ninkwell server listening on http://{bound}\n  model:     {}\n  max_ctx:   {}\n  served as: {}\n  endpoints: {}\n",
        opts.model,
        opts.ctx,
        backend.model_id(),
        ROUTES
            .iter()
            .map(|(path, method)| format!("{method} {path}"))
            .collect::<Vec<_>>()
            .join(", ")
    );

    let info = ServerInfo {
        model_id: backend.model_id().to_owned(),
        max_ctx: backend.max_ctx(),
        kind: backend.model_kind(),
        default_effort,
        created: unix_secs(),
        jobs: None,
        active_conns: AtomicU64::new(0),
    };
    let stop = Arc::new(AtomicBool::new(false));
    #[cfg(unix)]
    let previous = install_sigint_handler();
    serve_with(listener, backend, info, &stop);
    #[cfg(unix)]
    restore_sigint_handler(previous);
    eprintln!("\ninkwell server stopped.");
    Ok(())
}

#[cfg(unix)]
extern "C" fn handle_sigint(_sig: libc::c_int) {
    STOP_SERVER.store(true, Ordering::SeqCst);
}

#[cfg(unix)]
fn install_sigint_handler() -> libc::sighandler_t {
    STOP_SERVER.store(false, Ordering::SeqCst);
    // SAFETY: the handler only stores into an atomic, which is async-signal-safe.
    unsafe { libc::signal(libc::SIGINT, handle_sigint as *const () as libc::sighandler_t) }
}

#[cfg(unix)]
fn restore_sigint_handler(previous: libc::sighandler_t) {
    // SAFETY: restoring the handler this process had before `install_sigint_handler`.
    unsafe {
        let _ = libc::signal(libc::SIGINT, previous);
    }
}

/// `true` when the server should stop: caller-requested or SIGINT.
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

fn serve_with(
    listener: TcpListener,
    mut backend: Box<dyn Backend>,
    info: ServerInfo,
    stop: &Arc<AtomicBool>,
) {
    let (job_tx, job_rx) = mpsc::sync_channel::<InferJob>(MAX_PENDING_JOBS);
    let info = Arc::new(info.with_jobs(job_tx));

    let accept_info = Arc::clone(&info);
    let accept_stop = Arc::clone(stop);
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
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
                        let _ = write_error(
                            &mut stream,
                            503,
                            "service_unavailable",
                            "too many active connections",
                        );
                        continue;
                    }
                    let conn_info = Arc::clone(&accept_info);
                    std::thread::spawn(move || {
                        let _ = handle_conn(stream, &conn_info);
                        conn_info.active_conns.fetch_sub(1, Ordering::Relaxed);
                    });
                }
                Err(ref e) if e.kind() == ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    while !stop_requested(stop) {
        match job_rx.recv_timeout(Duration::from_millis(10)) {
            Ok(job) => dispatch_job(backend.as_mut(), job),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    drop(info);
    let _ = accept.join();
}

/// State every connection reads.
#[derive(Debug)]
struct ServerInfo {
    model_id: String,
    max_ctx: usize,
    kind: inkwell_core::ModelKind,
    default_effort: f32,
    created: u64,
    jobs: Option<SyncSender<InferJob>>,
    active_conns: AtomicU64,
}

impl ServerInfo {
    /// The queue to the inference worker.
    fn jobs(&self) -> Result<&SyncSender<InferJob>, HttpError> {
        self.jobs
            .as_ref()
            .ok_or((503, "service_unavailable", "inference worker unavailable".to_owned()))
    }

    /// Same state with the job queue attached.
    fn with_jobs(self, jobs: SyncSender<InferJob>) -> Self {
        Self {
            jobs: Some(jobs),
            ..self
        }
    }
}

/// A queued job, already validated and rendered.
#[derive(Debug)]
enum PromptInput {
    /// Chat prompt rendered to template/content parts.
    Chat {
        /// Prompt parts.
        parts: Vec<PromptPart>,
        /// Sampling knobs.
        params: GenParams,
    },
    /// Raw completion prompt text.
    Raw {
        /// Prompt text.
        text: String,
        /// Sampling knobs.
        params: GenParams,
    },
    /// Text to tokenize, without generation.
    Tokenize {
        /// Text to encode.
        text: String,
        /// Whether special tokens in the text are matched.
        special: bool,
    },
}

/// One event the worker reports back to the connection that queued the job.
#[derive(Debug)]
enum JobEvent {
    /// A streamed piece of the reply.
    Chunk(GenChunk),
    /// Token ids answering a tokenize job.
    Tokens(Vec<u32>),
    /// The reply finished.
    Done(GenStats),
    /// Terminal failure, with the status and code it must surface as.
    Err {
        /// HTTP status for the client.
        status: u16,
        /// Machine-readable `error.code`.
        code: &'static str,
        /// Human-readable detail.
        message: String,
    },
}

/// One unit of work for the inference worker.
#[derive(Debug)]
struct InferJob {
    /// What to encode and generate.
    prompt: PromptInput,
    /// Flipped by the connection thread when the client is gone.
    cancel: Arc<AtomicBool>,
    /// Where events go.
    reply: Sender<JobEvent>,
}

/// Translate an engine failure into the event the waiting client sees.
fn job_error(error: &EngineError) -> JobEvent {
    JobEvent::Err {
        status: error.http_status(),
        code: error.error_code(),
        message: error.to_string(),
    }
}

/// Run one queued job: encode, then generate, reporting every step on the reply
/// channel. This is the only place the backend is touched, which is why the
/// cancellation check and the error mapping are identical for every route.
fn dispatch_job(backend: &mut dyn Backend, job: InferJob) {
    let InferJob {
        prompt,
        cancel,
        reply,
    } = job;
    let (ids, params) = match prompt {
        PromptInput::Chat { parts, params } => {
            match encode_parts(&|text, special| backend.encode(text, special), &parts) {
                Ok(ids) => (ids, params),
                Err(error) => {
                    let _ = reply.send(job_error(&error));
                    return;
                }
            }
        }
        PromptInput::Raw { text, params } => match backend.encode(&text, false) {
            Ok(ids) => (ids, params),
            Err(error) => {
                let _ = reply.send(job_error(&error));
                return;
            }
        },
        PromptInput::Tokenize { text, special } => {
            let answer = if cancel.load(Ordering::Relaxed) {
                Err(JobEvent::Err {
                    status: 503,
                    code: "service_unavailable",
                    message: "tokenize request was cancelled".to_owned(),
                })
            } else {
                backend
                    .encode(&text, special)
                    .map_or_else(|error| Err(job_error(&error)), |ids| Ok(JobEvent::Tokens(ids)))
            };
            let _ = reply.send(answer.unwrap_or_else(std::convert::identity));
            return;
        }
    };
    let result = backend.generate(&ids, &params, &cancel, &mut |chunk| {
        !STOP_SERVER.load(Ordering::Relaxed)
            && !cancel.load(Ordering::Relaxed)
            && reply.send(JobEvent::Chunk(chunk)).is_ok()
    });
    match result {
        Ok(stats) => {
            let _ = reply.send(JobEvent::Done(stats));
        }
        Err(error) => {
            let _ = reply.send(job_error(&error));
        }
    }
}

/// Seconds since the epoch, reported as `created`.
fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// A unique completion id.
fn next_id(prefix: &str) -> String {
    let n = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{}-{n}", unix_secs())
}

/// One parsed request.
#[derive(Debug)]
struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

/// A failure while reading a request, plus the status it must surface as.
///
/// Carrying the status keeps a slow client (`408`) from looking like a malformed
/// one (`400`) and keeps OS error strings out of the response body.
#[derive(Debug)]
struct ReadError {
    status: u16,
    message: String,
}

impl ReadError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            message: message.into(),
        }
    }

    fn timeout() -> Self {
        Self {
            status: 408,
            message: "request read timed out".to_owned(),
        }
    }

    /// Classify an I/O failure: a timeout is the client's pace, anything else is
    /// a malformed or truncated request.
    fn io(error: &std::io::Error) -> Self {
        if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) {
            Self::timeout()
        } else {
            Self::bad_request(error.to_string())
        }
    }

    /// Report a short read, unless it was a timeout.
    fn truncated(error: &std::io::Error, message: &str) -> Self {
        if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) {
            Self::timeout()
        } else {
            Self::bad_request(message)
        }
    }
}

/// Read one line, refusing to buffer more than `limit` bytes of it.
fn read_line_bounded<R: BufRead>(
    reader: &mut R,
    limit: usize,
    out: &mut String,
) -> Result<usize, ReadError> {
    out.clear();
    let read = reader
        .by_ref()
        .take(limit as u64 + 1)
        .read_line(out)
        .map_err(|e| ReadError::io(&e))?;
    if read > limit {
        return Err(ReadError::bad_request("line exceeds length limit"));
    }
    Ok(read)
}

/// Parse a chunk-size line, ignoring extensions.
fn parse_chunk_size(line: &str) -> Result<usize, ReadError> {
    let without_lf = line
        .strip_suffix('\n')
        .ok_or_else(|| ReadError::bad_request("truncated chunk-size line"))?;
    let line = without_lf.strip_suffix('\r').unwrap_or(without_lf);
    let size = line.split(';').next().unwrap_or("").trim();
    if size.is_empty() || !size.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(ReadError::bad_request("malformed chunk size"));
    }
    usize::from_str_radix(size, 16).map_err(|_| ReadError::bad_request("malformed chunk size"))
}

/// Skip a chunked body's trailers.
fn discard_chunk_trailers<R: BufRead>(reader: &mut R) -> Result<(), ReadError> {
    let mut trailers = 0usize;
    for _ in 0..MAX_HEADERS {
        let mut line = String::new();
        let read = read_line_bounded(reader, 8192, &mut line)?;
        if read == 0 || !line.ends_with('\n') {
            return Err(ReadError::bad_request("truncated chunk trailers"));
        }
        if line == "\r\n" || line == "\n" {
            return Ok(());
        }
        trailers += read;
        if trailers > 64 * 1024 {
            return Err(ReadError::bad_request("chunk trailers exceed 64 KiB"));
        }
    }
    Err(ReadError::bad_request("too many chunk trailers"))
}

/// Read a `Transfer-Encoding: chunked` body.
fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>, ReadError> {
    let mut body = Vec::new();
    loop {
        let mut line = String::new();
        if read_line_bounded(reader, 8192, &mut line)? == 0 {
            return Err(ReadError::bad_request("truncated chunk-size line"));
        }
        let size = parse_chunk_size(&line)?;
        if size == 0 {
            discard_chunk_trailers(reader)?;
            return Ok(body);
        }
        if size > MAX_BODY_BYTES - body.len() {
            return Err(ReadError::bad_request("request body exceeds 16 MiB"));
        }
        let start = body.len();
        body.resize(start + size, 0);
        reader
            .read_exact(&mut body[start..])
            .map_err(|e| ReadError::truncated(&e, "truncated chunk data"))?;
        let mut ending = [0u8; 2];
        reader
            .read_exact(&mut ending)
            .map_err(|e| ReadError::truncated(&e, "truncated chunk terminator"))?;
        if ending != *b"\r\n" {
            return Err(ReadError::bad_request("malformed chunk terminator"));
        }
    }
}

/// Body framing announced by a request's headers.
#[derive(Debug, Default)]
struct Framing {
    content_len: Option<usize>,
    chunked: bool,
    expects_continue: bool,
}

/// Read the header block up to its blank terminator line.
fn read_framing<R: BufRead>(reader: &mut R) -> Result<Framing, ReadError> {
    let mut framing = Framing::default();
    let mut header_bytes = 0usize;
    // `MAX_HEADERS` header lines plus the blank terminator, so a request that
    // sends exactly the cap is not rejected for one line too many.
    for _ in 0..=MAX_HEADERS {
        let mut line = String::new();
        let read = read_line_bounded(reader, 8192, &mut line)?;
        if read == 0 {
            return Err(ReadError::bad_request(
                "request headers ended without a blank line",
            ));
        }
        if line == "\r\n" || line == "\n" {
            if framing.chunked && framing.content_len.is_some() {
                return Err(ReadError::bad_request(
                    "content-length with chunked transfer-encoding",
                ));
            }
            return Ok(framing);
        }
        header_bytes += read;
        if header_bytes > 64 * 1024 {
            return Err(ReadError::bad_request("headers exceed 64 KiB"));
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(ReadError::bad_request(format!(
                "malformed header line (missing ':'): {}",
                line.trim()
            )));
        };
        let name = name.trim();
        let value = value.trim();
        if name.is_empty() {
            return Err(ReadError::bad_request(
                "malformed header line (empty field name)",
            ));
        }
        if name.eq_ignore_ascii_case("content-length") {
            if framing.content_len.is_some() {
                return Err(ReadError::bad_request("duplicate content-length header"));
            }
            framing.content_len = Some(
                value
                    .parse()
                    .map_err(|_| ReadError::bad_request("invalid content-length header"))?,
            );
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            if framing.chunked {
                return Err(ReadError::bad_request("duplicate transfer-encoding header"));
            }
            if !value.eq_ignore_ascii_case("chunked") {
                return Err(ReadError::bad_request("unsupported transfer-encoding"));
            }
            framing.chunked = true;
        } else if name.eq_ignore_ascii_case("expect") {
            framing.expects_continue = value.eq_ignore_ascii_case("100-continue");
        }
    }
    Err(ReadError::bad_request(
        "too many headers or missing header terminator",
    ))
}

/// Read the body `framing` announced.
fn read_body<R: BufRead>(reader: &mut R, framing: &Framing) -> Result<Vec<u8>, ReadError> {
    if framing.chunked {
        return read_chunked_body(reader);
    }
    let content_len = framing.content_len.unwrap_or(0);
    if content_len > MAX_BODY_BYTES {
        return Err(ReadError::bad_request("request body exceeds 16 MiB"));
    }
    // One exact-size allocation: growing a `Vec` copies every byte buffered so far.
    let mut body = Vec::with_capacity(content_len);
    if content_len > 0 {
        let got = reader
            .by_ref()
            .take(content_len as u64)
            .read_to_end(&mut body)
            .map_err(|e| ReadError::io(&e))?;
        if got != content_len {
            return Err(ReadError::bad_request("request body truncated"));
        }
    }
    Ok(body)
}

/// Read one request: request line, headers, then body.
fn read_request(stream: &mut TcpStream) -> Result<HttpRequest, ReadError> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| ReadError::io(&e))?);
    let mut request_line = String::new();
    if read_line_bounded(&mut reader, 8192, &mut request_line)? == 0 {
        return Err(ReadError::bad_request("empty request"));
    }
    let mut fields = request_line.split_whitespace();
    let method = fields.next().unwrap_or("").to_owned();
    let path = fields
        .next()
        .unwrap_or("/")
        .split('?')
        .next()
        .unwrap_or("/")
        .to_owned();
    let framing = read_framing(&mut reader)?;
    // RFC 9110: a client that sent `Expect: 100-continue` may wait for the
    // interim response before sending its body.
    let has_body = framing.chunked || framing.content_len.is_some_and(|len| len > 0);
    if framing.expects_continue && has_body {
        stream
            .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
            .map_err(|e| ReadError::io(&e))?;
    }
    let body = read_body(&mut reader, &framing)?;
    Ok(HttpRequest { method, path, body })
}

/// Headers every response carries so browser clients and `curl` agree.
const CORS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n";

/// Write a status line plus headers. `503` always advertises a retry delay.
fn write_head(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    extra: &str,
) -> Result<(), String> {
    let retry = if status == 503 {
        "Retry-After: 1\r\n"
    } else {
        ""
    };
    let head = format!("HTTP/1.1 {status} {reason}\r\n{extra}{retry}{CORS}Connection: close\r\n\r\n");
    stream
        .write_all(head.as_bytes())
        .map_err(|e| e.to_string())
}

/// Write one JSON response, plus route-specific headers.
fn write_json_with_headers(
    stream: &mut TcpStream,
    status: u16,
    val: &Value,
    headers: &str,
) -> Result<(), String> {
    let payload = serde_json::to_vec(val).map_err(|e| e.to_string())?;
    write_head(
        stream,
        status,
        reason_phrase(status),
        &format!(
            "{headers}Content-Type: application/json\r\nContent-Length: {}\r\n",
            payload.len()
        ),
    )?;
    stream.write_all(&payload).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

/// Write one JSON response.
fn write_json(stream: &mut TcpStream, status: u16, val: &Value) -> Result<(), String> {
    write_json_with_headers(stream, status, val, "")
}

/// HTTP reason phrase for the statuses this server emits.
fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Content Too Large",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Internal Server Error",
    }
}

/// `error.type` matching the status class.
fn error_type(status: u16) -> &'static str {
    match status {
        404 => "not_found_error",
        400..=413 => "invalid_request_error",
        _ => "server_error",
    }
}

/// OpenAI-compatible error envelope.
fn error_payload(status: u16, code: &str, message: &str) -> Value {
    json!({
        "error": {
            "message": message,
            "type": error_type(status),
            "code": code,
        }
    })
}

/// Write an OpenAI-style error response, plus route-specific headers.
fn write_error_with_headers(
    stream: &mut TcpStream,
    status: u16,
    code: &str,
    message: &str,
    headers: &str,
) -> Result<(), String> {
    write_json_with_headers(
        stream,
        status,
        &error_payload(status, code, message),
        headers,
    )
}

/// Write an OpenAI-style error response.
fn write_error(stream: &mut TcpStream, status: u16, code: &str, message: &str) -> Result<(), String> {
    write_error_with_headers(stream, status, code, message, "")
}

/// Answer an `OPTIONS` preflight for a known route.
fn write_no_content(stream: &mut TcpStream) -> Result<(), String> {
    write_head(stream, 204, "No Content", "")
}

/// Write SSE headers and flush them so the client sees the stream open.
fn write_sse_headers(stream: &mut TcpStream) -> Result<(), String> {
    write_head(
        stream,
        200,
        "OK",
        "Content-Type: text/event-stream\r\nCache-Control: no-cache\r\n",
    )?;
    stream.flush().map_err(|e| e.to_string())
}

/// SSE writer that reuses one buffer instead of building a `String` per token.
struct SseStream {
    buf: Vec<u8>,
    /// Set as soon as a write fails: the peer is gone, so stop generating.
    cancel: Arc<AtomicBool>,
}

impl SseStream {
    fn new(cancel: Arc<AtomicBool>) -> Self {
        Self {
            buf: Vec::with_capacity(512),
            cancel,
        }
    }

    /// Record that the client vanished and report the write as failed.
    fn fail(&self) -> bool {
        self.cancel.store(true, Ordering::Relaxed);
        false
    }

    /// Write one `data: <json>\n\n` event; `false` on a dead socket.
    fn event<T>(&mut self, stream: &mut TcpStream, val: &T) -> bool
    where
        T: Serialize + ?Sized,
    {
        self.buf.clear();
        self.buf.extend_from_slice(b"data: ");
        if serde_json::to_writer(&mut self.buf, val).is_err() {
            return self.fail();
        }
        self.buf.extend_from_slice(b"\n\n");
        if stream.write_all(&self.buf).is_err() {
            return self.fail();
        }
        true
    }

    /// Write the terminal `data: [DONE]` sentinel.
    fn done(&mut self, stream: &mut TcpStream) -> bool {
        self.buf.clear();
        self.buf.extend_from_slice(b"data: [DONE]\n\n");
        if stream.write_all(&self.buf).is_err() {
            return self.fail();
        }
        true
    }
}

/// Identity fields every reply payload repeats, borrowed so a per-token chunk
/// never clones the model id.
#[derive(Debug, Clone, Copy)]
struct ReplyContext<'a> {
    id: &'a str,
    model: &'a str,
    created: u64,
}

/// One `chat.completion.chunk` SSE payload.
#[derive(Debug, Serialize)]
struct ChatChunk<'a> {
    id: &'a str,
    object: &'a str,
    created: u64,
    model: &'a str,
    choices: [ChatChunkChoice<'a>; 1],
}

/// The single choice a chat chunk carries.
#[derive(Debug, Serialize)]
struct ChatChunkChoice<'a> {
    index: usize,
    delta: ChatDelta<'a>,
    finish_reason: Option<&'a str>,
}

/// One streaming delta; only the fields belonging to this step are present.
#[derive(Debug, Default, Serialize)]
struct ChatDelta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<[Value; 1]>,
}

/// Trailing `include_usage` chunk: no choices, one usage object.
#[derive(Debug, Serialize)]
struct ChatUsageChunk<'a> {
    id: &'a str,
    object: &'a str,
    created: u64,
    model: &'a str,
    choices: [(); 0],
    usage: UsageObj,
}

/// One `text_completion` SSE payload.
#[derive(Debug, Serialize)]
struct CompletionChunk<'a> {
    id: &'a str,
    object: &'a str,
    created: u64,
    model: &'a str,
    choices: [CompletionChunkChoice<'a>; 1],
}

/// The single choice a completion chunk carries.
#[derive(Debug, Serialize)]
struct CompletionChunkChoice<'a> {
    index: usize,
    text: &'a str,
    finish_reason: Option<&'a str>,
}

impl<'a> ChatDelta<'a> {
    /// Opening delta: announces the assistant role with empty content.
    fn opening() -> Self {
        Self {
            role: Some("assistant"),
            content: Some(""),
            ..Self::default()
        }
    }

    /// Visible assistant text.
    fn content(text: &'a str) -> Self {
        Self {
            content: Some(text),
            ..Self::default()
        }
    }

    /// Reasoning trace text.
    fn reasoning(text: &'a str) -> Self {
        Self {
            reasoning_content: Some(text),
            ..Self::default()
        }
    }

    /// One tool call, pre-rendered because its shape is fixed by the API.
    fn tool_call(call: Value) -> Self {
        Self {
            tool_calls: Some([call]),
            ..Self::default()
        }
    }
}

impl<'a> ReplyContext<'a> {
    /// Chat chunk carrying `delta` and an optional `finish_reason`.
    fn chat_chunk<'d>(
        &self,
        delta: ChatDelta<'d>,
        finish_reason: Option<&'d str>,
    ) -> ChatChunk<'d>
    where
        'a: 'd,
    {
        ChatChunk {
            id: self.id,
            object: "chat.completion.chunk",
            created: self.created,
            model: self.model,
            choices: [ChatChunkChoice {
                index: 0,
                delta,
                finish_reason,
            }],
        }
    }

    /// Completion chunk carrying one piece of visible text.
    fn completion_chunk<'d>(&self, text: &'d str, finish_reason: Option<&'d str>) -> CompletionChunk<'d>
    where
        'a: 'd,
    {
        CompletionChunk {
            id: self.id,
            object: "text_completion",
            created: self.created,
            model: self.model,
            choices: [CompletionChunkChoice {
                index: 0,
                text,
                finish_reason,
            }],
        }
    }
}

/// Methods a known route accepts, or `None` when the path is unknown.
fn allowed_methods(path: &str) -> Option<&'static str> {
    match path {
        "/" | "/health" | "/v1/models" | "/v1/models/" => Some("GET"),
        "/v1/chat/completions" | "/v1/completions" | "/tokenize" | "/v1/tokenize" => Some("POST"),
        other if model_id_from_path(other).is_some() => Some("GET"),
        _ => None,
    }
}

/// `{id}` from `/v1/models/{id}`, rejecting empty ids and deeper paths.
fn model_id_from_path(path: &str) -> Option<&str> {
    let id = path.strip_prefix("/v1/models/")?;
    (!id.is_empty() && !id.contains('/')).then_some(id)
}

/// A single `model` object, shared by both model routes.
fn model_object(info: &ServerInfo) -> Value {
    json!({
        "id": info.model_id,
        "object": "model",
        "created": info.created,
        "owned_by": "inkwell",
    })
}

/// Route paths in documentation order.
fn route_paths() -> Vec<&'static str> {
    ROUTES.iter().map(|(path, _)| *path).collect()
}

/// Read and answer one connection.
fn handle_conn(mut stream: TcpStream, info: &ServerInfo) -> Result<(), String> {
    let request = match read_request(&mut stream) {
        Ok(request) => request,
        Err(error) => {
            let code = if error.status == 408 {
                "request_timeout"
            } else {
                "invalid_request"
            };
            return write_error(&mut stream, error.status, code, &error.message);
        }
    };
    handle_request(&request, &mut stream, info)
}

/// Route one parsed request. Separated from [`handle_conn`] so the method/path
/// matrix is testable without a socket read.
fn handle_request(
    request: &HttpRequest,
    stream: &mut TcpStream,
    info: &ServerInfo,
) -> Result<(), String> {
    if request.method == "OPTIONS" {
        // Only real routes answer a preflight: an unknown path stays a 404 so a
        // typo'd endpoint cannot look like a working one.
        return match allowed_methods(&request.path) {
            Some(_) => write_no_content(stream),
            None => unknown_endpoint(stream, "OPTIONS", &request.path),
        };
    }
    if let ("GET", Some(id)) = (request.method.as_str(), model_id_from_path(&request.path)) {
        return model_by_id(stream, id, info);
    }
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/") => write_json(
            stream,
            200,
            &json!({ "service": "inkwell", "endpoints": route_paths() }),
        ),
        ("GET", "/health") => write_json(
            stream,
            200,
            &json!({
                "status": "ok",
                "model": info.model_id,
                "max_ctx": info.max_ctx,
                "active_conns": info.active_conns.load(Ordering::Relaxed),
                "endpoints": route_paths(),
            }),
        ),
        ("GET", "/v1/models" | "/v1/models/") => write_json(
            stream,
            200,
            &json!({ "object": "list", "data": [model_object(info)] }),
        ),
        ("POST", "/v1/chat/completions") => handle_chat(stream, &request.body, info),
        ("POST", "/v1/completions") => handle_completions(stream, &request.body, info),
        ("POST", "/tokenize" | "/v1/tokenize") => handle_tokenize(stream, &request.body, info),
        _ => match allowed_methods(&request.path) {
            Some(allow) => write_error_with_headers(
                stream,
                405,
                "method_not_allowed",
                &format!(
                    "method {} is not allowed for {}; use {allow}",
                    request.method, request.path
                ),
                &format!("Allow: {allow}, OPTIONS\r\n"),
            ),
            None => unknown_endpoint(stream, &request.method, &request.path),
        },
    }
}

/// 404 for a path this server does not serve.
fn unknown_endpoint(stream: &mut TcpStream, method: &str, path: &str) -> Result<(), String> {
    write_error(
        stream,
        404,
        "unknown_endpoint",
        &format!("unknown endpoint: {method} {path}"),
    )
}

/// Answer `/v1/models/{id}`: the served model, or a 404 naming the request id.
fn model_by_id(stream: &mut TcpStream, id: &str, info: &ServerInfo) -> Result<(), String> {
    if id == info.model_id {
        return write_json(stream, 200, &model_object(info));
    }
    write_error(
        stream,
        404,
        "model_not_found",
        &format!("model '{id}' not found; this server serves '{}'", info.model_id),
    )
}

/// One queued HTTP rejection: status, `error.code`, and message.
type HttpError = (u16, &'static str, String);

/// `400 invalid_request` for a client-side mistake.
fn invalid_request(message: impl Into<String>) -> HttpError {
    (400, "invalid_request", message.into())
}

/// Write a rejection produced by request validation.
fn respond_error(stream: &mut TcpStream, error: &HttpError) -> Result<(), String> {
    write_error(stream, error.0, error.1, &error.2)
}

/// Queue one job behind the inference worker.
///
/// A full queue and a dead worker both answer 503, but they are different
/// failures: the queue clears on its own, a disconnected worker never does, so
/// the client is told which one happened.
fn submit_job(info: &ServerInfo, job: InferJob) -> Result<(), HttpError> {
    match info.jobs()?.try_send(job) {
        Ok(()) => Ok(()),
        Err(mpsc::TrySendError::Full(_)) => Err((
            503,
            "service_unavailable",
            "inference queue is full".to_owned(),
        )),
        Err(mpsc::TrySendError::Disconnected(_)) => Err((
            503,
            "service_unavailable",
            "inference worker unavailable".to_owned(),
        )),
    }
}

#[derive(Debug, Deserialize)]
struct ApiToolCallFunction {
    name: String,
    #[serde(default)]
    arguments: Value,
}

#[derive(Debug, Deserialize)]
struct ApiToolCall {
    #[serde(default)]
    id: String,
    function: ApiToolCallFunction,
}

#[derive(Debug, Deserialize)]
struct ApiMessage {
    role: String,
    #[serde(default)]
    content: Value,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ApiToolCall>>,
}

#[derive(Debug, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

/// Which framing the prompt uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromptKind {
    Chat,
    Raw,
}

/// Sampling knobs shared by both completion endpoints: one definition keeps the
/// two request types from drifting apart.
#[derive(Debug, Deserialize)]
struct SamplingParams {
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repeat_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    n: Option<usize>,
}

impl SamplingParams {
    /// Reject options this server would otherwise silently ignore: a silent
    /// ignore looks like a working feature that produces wrong output.
    fn validate(&self) -> Result<(), String> {
        if let Some(n) = self.n {
            if n != 1 {
                return Err(format!(
                    "n={n} is not supported: this server returns exactly one choice per request"
                ));
            }
        }
        if let Some(t) = self.temperature {
            if !t.is_finite() || !(0.0..=2.0).contains(&t) {
                return Err(format!(
                    "temperature must be a finite number in [0.0, 2.0], got {t}"
                ));
            }
        }
        if let Some(p) = self.top_p {
            if !p.is_finite() || p <= 0.0 || p > 1.0 {
                return Err(format!("top_p must be a finite number in (0.0, 1.0], got {p}"));
            }
        }
        if let Some(p) = self.min_p {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(format!("min_p must be a finite number in [0.0, 1.0], got {p}"));
            }
        }
        for (name, value) in [
            ("repeat_penalty", self.repeat_penalty),
            ("presence_penalty", self.presence_penalty),
            ("frequency_penalty", self.frequency_penalty),
        ] {
            if let Some(v) = value {
                if !v.is_finite() {
                    return Err(format!("{name} must be a finite number, got {v}"));
                }
            }
        }
        if self.max_tokens == Some(0) {
            return Err("max_tokens must be at least 1".to_owned());
        }
        Ok(())
    }

    /// Build engine parameters from an already validated request.
    fn to_gen(&self, kind: PromptKind, max_tokens: usize) -> Result<GenParams, String> {
        Ok(GenParams {
            max_tokens,
            temperature: self.temperature.unwrap_or(0.7),
            top_p: self.top_p.unwrap_or(0.95),
            top_k: self.top_k.unwrap_or(40),
            min_p: self.min_p.unwrap_or(0.05),
            repeat_penalty: self.repeat_penalty.unwrap_or(1.0),
            presence_penalty: self.presence_penalty.unwrap_or(0.0),
            frequency_penalty: self.frequency_penalty.unwrap_or(0.0),
            seed: self.seed,
            stop: parse_stop(self.stop.as_ref())?,
            chat_mode: kind == PromptKind::Chat,
            sampling_overrides: u8::from(self.temperature.is_some())
                | (u8::from(self.top_p.is_some()) << 1)
                | (u8::from(self.top_k.is_some()) << 2)
                | (u8::from(self.min_p.is_some()) << 3),
        })
    }
}

#[derive(Debug, Deserialize)]
struct ChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ApiMessage>,
    #[serde(default)]
    tools: Option<Value>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    reasoning_effort: Option<Value>,
    #[serde(flatten)]
    sampling: SamplingParams,
}

#[derive(Debug, Deserialize)]
struct CompletionRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: Value,
    #[serde(default)]
    stream: bool,
    #[serde(flatten)]
    sampling: SamplingParams,
}

#[derive(Debug, Deserialize)]
struct TokenizeRequest {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    add_special_tokens: bool,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[expect(
    clippy::struct_field_names,
    reason = "the OpenAI usage schema fixes these field names"
)]
struct UsageObj {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

/// Usage counts reported to the client; `total` includes the prompt.
fn usage_obj(stats: &GenStats) -> UsageObj {
    UsageObj {
        prompt_tokens: stats.prompt_tokens,
        completion_tokens: stats.completion_tokens,
        total_tokens: stats.prompt_tokens + stats.completion_tokens,
    }
}

/// JSON type name for a validation message.
fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// Resolve a request's reasoning effort, falling back to the server default.
fn parse_effort_value(raw: Option<&Value>, default_effort: f32) -> Result<f32, String> {
    match raw {
        None | Some(Value::Null) => Ok(default_effort),
        Some(Value::String(s)) => parse_effort(Some(s)).map_err(|e| e.to_string()),
        Some(Value::Number(n)) => {
            let value = n
                .as_f64()
                .ok_or_else(|| format!("reasoning_effort is out of range: {n}"))?;
            if !(0.0..=0.99).contains(&value) {
                return Err(format!(
                    "reasoning_effort must be in [0.0, 0.99], got {value}"
                ));
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "the value is range-checked to [0.0, 0.99] first"
            )]
            let effort = value as f32;
            Ok(effort)
        }
        Some(other) => Err(format!(
            "reasoning_effort must be a string or number, got {}",
            json_type_name(other)
        )),
    }
}

/// Validate `stop` (a string or up to four strings).
///
/// A non-string entry used to be dropped silently, so the answer ran past a stop
/// sequence the client thought it had set. An empty entry is rejected too: it is
/// a prefix of every reply.
fn parse_stop(raw: Option<&Value>) -> Result<Vec<String>, String> {
    let Some(raw) = raw else { return Ok(Vec::new()) };
    match raw {
        Value::Null => Ok(Vec::new()),
        Value::String(s) if s.is_empty() => Err("stop must not be an empty string".to_owned()),
        Value::String(s) => Ok(vec![s.clone()]),
        Value::Array(items) => {
            if items.len() > MAX_STOP_SEQUENCES {
                return Err(format!(
                    "stop accepts at most {MAX_STOP_SEQUENCES} sequences, got {}",
                    items.len()
                ));
            }
            items
                .iter()
                .enumerate()
                .map(|(index, entry)| match entry {
                    Value::String(s) if s.is_empty() => {
                        Err(format!("stop[{index}] must not be an empty string"))
                    }
                    Value::String(s) => Ok(s.clone()),
                    other => Err(format!(
                        "stop[{index}] must be a string, got {}",
                        json_type_name(other)
                    )),
                })
                .collect()
        }
        other => Err(format!(
            "stop must be a string or an array of strings, got {}",
            json_type_name(other)
        )),
    }
}

/// Flatten a chat message `content` value into plain text.
///
/// `null` is an absent body, a string is the text itself, and an array is a list
/// of text parts. Everything else is rejected instead of becoming empty text.
fn extract_content_text(value: &Value) -> Result<String, String> {
    match value {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                if let Some(text) = part.as_str() {
                    out.push_str(text);
                    continue;
                }
                let kind = part.get("type").and_then(Value::as_str).unwrap_or("text");
                if kind != "text" {
                    return Err(format!(
                        "non-text content parts (e.g. {kind}) are not supported"
                    ));
                }
                let Some(text) = part.get("text").and_then(Value::as_str) else {
                    return Err("text content parts must carry a string 'text' field".to_owned());
                };
                out.push_str(text);
            }
            Ok(out)
        }
        other => Err(format!(
            "message content must be a string, null, or an array of text parts, got {}",
            json_type_name(other)
        )),
    }
}

/// Reject an unknown `model` field instead of silently serving another model.
fn validate_model(requested: Option<&str>, available: &str) -> Result<(), String> {
    match requested {
        Some(model) if model != available => {
            Err(format!("model '{model}' not found; this server serves '{available}'"))
        }
        _ => Ok(()),
    }
}

/// Parse `OpenAI` `tools` definitions for `/v1/chat/completions`.
fn parse_chat_tools(
    tools: Option<&Value>,
    tool_choice: Option<&Value>,
) -> Result<Vec<ToolSpec>, String> {
    if let Some(choice) = tool_choice {
        match choice {
            Value::Null => {}
            Value::String(s) if s == "none" => return Ok(Vec::new()),
            Value::String(s) if s == "auto" || s == "required" => {}
            other => {
                return Err(format!(
                    "unsupported tool_choice: {other}; supported values are \"auto\", \"none\", or \"required\""
                ))
            }
        }
    }
    let defs = match tools {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(defs)) => defs,
        Some(other) => {
            return Err(format!(
                "tools must be an array, got {}",
                json_type_name(other)
            ))
        }
    };
    let mut out = Vec::with_capacity(defs.len());
    for (index, item) in defs.iter().enumerate() {
        let Some(object) = item.as_object() else {
            return Err(format!("tools[{index}] must be an object"));
        };
        let tool_type = object
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("function")
            .to_owned();
        if tool_type != "function" {
            return Err(format!(
                "tools[{index}]: unsupported tool type '{tool_type}' (only 'function' is supported)"
            ));
        }
        let function = object.get("function").and_then(Value::as_object).unwrap_or(object);
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("tools[{index}].function.name must be a non-empty string"))?
            .to_owned();
        out.push(ToolSpec {
            tool_type,
            name,
            description: function
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            parameters: function.get("parameters").cloned().unwrap_or_else(|| json!({})),
        });
    }
    Ok(out)
}

/// Turn the API's tool calls into template tool calls.
fn parse_api_tool_calls(raw: Option<&[ApiToolCall]>) -> Result<Vec<ToolCall>, String> {
    let Some(calls) = raw else { return Ok(Vec::new()) };
    let mut out = Vec::with_capacity(calls.len());
    for (index, call) in calls.iter().enumerate() {
        let name = call.function.name.trim();
        if name.is_empty() {
            return Err(format!(
                "tool_calls[{index}].function.name must be a non-empty string"
            ));
        }
        let arguments = match &call.function.arguments {
            Value::Null => "{}".to_owned(),
            Value::String(s) if s.trim().is_empty() => "{}".to_owned(),
            Value::String(s) => {
                let parsed: Value = serde_json::from_str(s).map_err(|e| {
                    format!("tool_calls[{index}].function.arguments is not valid JSON: {e}")
                })?;
                if !parsed.is_object() {
                    return Err(format!(
                        "tool_calls[{index}].function.arguments must decode to a JSON object"
                    ));
                }
                s.clone()
            }
            Value::Object(_) => call.function.arguments.to_string(),
            other => {
                return Err(format!(
                    "tool_calls[{index}].function.arguments must be a JSON string or object, got {}",
                    json_type_name(other)
                ))
            }
        };
        out.push(ToolCall {
            id: call.id.clone(),
            name: name.to_owned(),
            arguments,
        });
    }
    Ok(out)
}

/// Render one tool call the way the `OpenAI` API expects it.
fn format_tool_call_json(id: &str, index: usize, call: &ToolCall) -> Value {
    let call_id = if call.id.is_empty() {
        format!("call_{id}_{index}")
    } else {
        call.id.clone()
    };
    json!({
        "index": index,
        "id": call_id,
        "type": "function",
        "function": {
            "name": call.name,
            "arguments": call.arguments,
        },
    })
}

/// One request summary line, shared by both completion routes.
fn log_stats(route: &str, stats: &GenStats) {
    eprintln!(
        "{route} prompt={} ({:.1} tok/s) gen={} ({:.1} tok/s) finish={}",
        stats.prefilled_tokens,
        stats.prefill_tps(),
        stats.completion_tokens,
        stats.decode_tps(),
        stats.finish_reason
    );
}

/// A chat request that passed every check and is ready to queue.
#[derive(Debug)]
struct PreparedChat {
    parts: Vec<PromptPart>,
    params: GenParams,
    stream: bool,
    include_usage: bool,
}

/// Parse, validate and render a chat request body.
///
/// Every check that can fail runs before the first SSE byte, so a bad request
/// stays a plain `400` instead of a `200 OK` event stream carrying an error the
/// client has to notice. Rendering here also means tool-call JSON is parsed and
/// validated once per request: the worker only tokenizes the parts.
fn prepare_chat(body: &[u8], info: &ServerInfo) -> Result<PreparedChat, HttpError> {
    let request: ChatRequest = serde_json::from_slice(body)
        .map_err(|e| invalid_request(format!("invalid JSON: {e}")))?;
    if request.messages.is_empty() {
        return Err(invalid_request("messages must not be empty"));
    }
    validate_model(request.model.as_deref(), &info.model_id).map_err(invalid_request)?;
    let effort = parse_effort_value(request.reasoning_effort.as_ref(), info.default_effort)
        .map_err(invalid_request)?;
    request.sampling.validate().map_err(invalid_request)?;
    // `max_completion_tokens` overrides `max_tokens`, so its floor is checked
    // here: a zero used to reach the engine and return an empty reply.
    if request.max_completion_tokens == Some(0) {
        return Err(invalid_request("max_completion_tokens must be at least 1"));
    }
    let tools = parse_chat_tools(request.tools.as_ref(), request.tool_choice.as_ref())
        .map_err(invalid_request)?;
    let mut messages = Vec::with_capacity(request.messages.len());
    for message in &request.messages {
        messages.push(ChatMessage {
            role: message.role.clone(),
            content: extract_content_text(&message.content).map_err(invalid_request)?,
            reasoning_content: message.reasoning_content.clone(),
            name: message.name.clone(),
            tool_call_id: message.tool_call_id.clone(),
            tool_calls: parse_api_tool_calls(message.tool_calls.as_deref()).map_err(invalid_request)?,
        });
    }
    let parts =
        render_parts(&messages, &tools, effort, info.kind).map_err(|e| invalid_request(e.to_string()))?;
    let max_tokens = request
        .max_completion_tokens
        .or(request.sampling.max_tokens)
        // Capped by the context window: an unbounded default let one chat
        // request reserve the whole context for a reply nobody asked for.
        .unwrap_or_else(|| DEFAULT_MAX_TOKENS.min(info.max_ctx));
    let params = request
        .sampling
        .to_gen(PromptKind::Chat, max_tokens)
        .map_err(invalid_request)?;
    Ok(PreparedChat {
        parts,
        params,
        stream: request.stream,
        include_usage: request
            .stream_options
            .as_ref()
            .is_some_and(|options| options.include_usage),
    })
}

/// Answer `/v1/chat/completions`.
fn handle_chat(stream: &mut TcpStream, body: &[u8], info: &ServerInfo) -> Result<(), String> {
    let prepared = match prepare_chat(body, info) {
        Ok(prepared) => prepared,
        Err(error) => return respond_error(stream, &error),
    };
    let id = next_id("chatcmpl");
    let context = ReplyContext {
        id: &id,
        model: &info.model_id,
        created: unix_secs(),
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    let job = InferJob {
        prompt: PromptInput::Chat {
            parts: prepared.parts,
            params: prepared.params,
        },
        cancel: Arc::clone(&cancel),
        reply: tx,
    };
    if let Err(error) = submit_job(info, job) {
        return respond_error(stream, &error);
    }
    if prepared.stream {
        stream_chat(stream, &context, prepared.include_usage, cancel, &rx);
        Ok(())
    } else {
        finish_chat(stream, &context, &cancel, &rx)
    }
}

/// Stream one chat completion as `chat.completion.chunk` events.
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "one flag: whether the client asked for a trailing usage chunk"
)]
fn stream_chat(
    stream: &mut TcpStream,
    context: &ReplyContext<'_>,
    include_usage: bool,
    cancel: Arc<AtomicBool>,
    rx: &mpsc::Receiver<JobEvent>,
) {
    if write_sse_headers(stream).is_err() {
        cancel.store(true, Ordering::Relaxed);
        return;
    }
    let mut sse = SseStream::new(cancel);
    if !sse.event(stream, &context.chat_chunk(ChatDelta::opening(), None)) {
        return;
    }
    let mut streamed_tool_calls = 0usize;
    for event in rx {
        match event {
            JobEvent::Chunk(chunk) => {
                // Match by reference so the delta can borrow the chunk's text.
                let delta = match &chunk {
                    GenChunk::Content(text) => ChatDelta::content(text),
                    GenChunk::Reasoning(text) => ChatDelta::reasoning(text),
                    GenChunk::ToolCall(call) => {
                        let index = streamed_tool_calls;
                        streamed_tool_calls += 1;
                        ChatDelta::tool_call(format_tool_call_json(context.id, index, call))
                    }
                };
                if !sse.event(stream, &context.chat_chunk(delta, None)) {
                    return;
                }
            }
            JobEvent::Tokens(_) => {}
            JobEvent::Done(stats) => {
                let finish = if streamed_tool_calls > 0 && stats.finish_reason == "stop" {
                    "tool_calls"
                } else {
                    stats.finish_reason
                };
                if !sse.event(stream, &context.chat_chunk(ChatDelta::default(), Some(finish))) {
                    return;
                }
                if include_usage {
                    let usage = ChatUsageChunk {
                        id: context.id,
                        object: "chat.completion.chunk",
                        created: context.created,
                        model: context.model,
                        choices: [],
                        usage: usage_obj(&stats),
                    };
                    if !sse.event(stream, &usage) {
                        return;
                    }
                }
                let _ = sse.done(stream);
                log_stats("POST /v1/chat/completions stream=true", &stats);
                return;
            }
            JobEvent::Err { status, code, message } => {
                let _ = sse.event(stream, &error_payload(status, code, &message));
                // A terminal error still ends the stream explicitly: every other
                // exit writes `[DONE]`, and a client reading to the sentinel
                // would otherwise hang.
                let _ = sse.done(stream);
                return;
            }
        }
    }
    // The worker dropped its sender without a final event (shutdown, or a job
    // cancelled mid-reply). Ending a 200 stream silently leaves the client
    // waiting for tokens that will never come.
    let _ = sse.event(
        stream,
        &error_payload(
            503,
            "service_unavailable",
            "engine stopped before the reply completed",
        ),
    );
    let _ = sse.done(stream);
}

/// A non-streaming reply, drained from the worker's events.
#[derive(Debug)]
struct CollectedReply {
    content: String,
    reasoning: String,
    tool_calls: Vec<ToolCall>,
    stats: GenStats,
}

/// One non-blocking peek at the peer's read side.
///
/// `Ok(0)` means the client shut down its write side: it is gone and will never
/// read the reply. The blocking mode is restored immediately, because the
/// descriptor is shared with the response writes on this thread.
fn peer_hung_up(peer: &TcpStream) -> bool {
    if peer.set_nonblocking(true).is_err() {
        return false;
    }
    let mut probe = [0u8; 1];
    let hung_up = match peer.peek(&mut probe) {
        Ok(0) => true,
        Ok(_) => false,
        Err(error) => !matches!(error.kind(), ErrorKind::WouldBlock),
    };
    let _ = peer.set_nonblocking(false);
    hung_up
}

/// Collect a non-streaming reply, polling for client disconnects.
///
/// The channel is read in short slices so a client that hangs up cancels
/// generation instead of leaving the engine decoding a reply nobody will read.
/// The disconnect probe runs on a wall clock rather than on a receive timeout: a
/// fast token stream returns from `recv_timeout` immediately every time, so
/// checking only the timeout arm never probed at all.
fn collect_reply(
    rx: &mpsc::Receiver<JobEvent>,
    peer: Option<&TcpStream>,
    cancel: &AtomicBool,
) -> Result<CollectedReply, HttpError> {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    let mut checked = false;
    let mut last_check = Instant::now();
    loop {
        if !checked && last_check.elapsed() >= PEER_POLL_INTERVAL {
            last_check = Instant::now();
            // The engine notices the flag within one decode step and returns a
            // normal truncated reply, so keep draining rather than bailing out.
            if peer.is_some_and(peer_hung_up) {
                cancel.store(true, Ordering::Relaxed);
                checked = true;
            }
        }
        match rx.recv_timeout(PEER_POLL_INTERVAL) {
            Ok(JobEvent::Chunk(GenChunk::Content(text))) => content.push_str(&text),
            Ok(JobEvent::Chunk(GenChunk::Reasoning(text))) => reasoning.push_str(&text),
            Ok(JobEvent::Chunk(GenChunk::ToolCall(call))) => tool_calls.push(call),
            Ok(JobEvent::Tokens(_)) | Err(mpsc::RecvTimeoutError::Timeout) => {}
            Ok(JobEvent::Done(stats)) => {
                return Ok(CollectedReply {
                    content,
                    reasoning,
                    tool_calls,
                    stats,
                })
            }
            Ok(JobEvent::Err { status, code, message }) => return Err((status, code, message)),
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    Err((
        503,
        "service_unavailable",
        "engine stopped before completion".to_owned(),
    ))
}

/// Answer one non-streaming chat completion.
fn finish_chat(
    stream: &mut TcpStream,
    context: &ReplyContext<'_>,
    cancel: &AtomicBool,
    rx: &mpsc::Receiver<JobEvent>,
) -> Result<(), String> {
    let reply = match collect_reply(rx, Some(stream), cancel) {
        Ok(reply) => reply,
        Err(error) => return respond_error(stream, &error),
    };
    let has_tool_calls = !reply.tool_calls.is_empty();
    let message_content = if has_tool_calls && reply.content.is_empty() {
        Value::Null
    } else {
        Value::String(reply.content)
    };
    let mut message = json!({ "role": "assistant", "content": message_content });
    if !reply.reasoning.is_empty() {
        message["reasoning_content"] = Value::String(reply.reasoning);
    }
    if has_tool_calls {
        message["tool_calls"] = Value::Array(
            reply
                .tool_calls
                .iter()
                .enumerate()
                .map(|(index, call)| format_tool_call_json(context.id, index, call))
                .collect(),
        );
    }
    let finish_reason = if has_tool_calls && reply.stats.finish_reason == "stop" {
        "tool_calls"
    } else {
        reply.stats.finish_reason
    };
    log_stats("POST /v1/chat/completions stream=false", &reply.stats);
    write_json(
        stream,
        200,
        &json!({
            "id": context.id,
            "object": "chat.completion",
            "created": context.created,
            "model": context.model,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }],
            "usage": usage_obj(&reply.stats),
        }),
    )
}

/// A completion request that passed every check and is ready to queue.
#[derive(Debug)]
struct PreparedCompletion {
    prompt: String,
    params: GenParams,
    stream: bool,
}

/// Flatten the completion `prompt` field into a single string.
///
/// An array must hold exactly one prompt: silently answering the first of
/// several produced a reply to a question the client did not ask.
fn extract_prompt(value: &Value) -> Result<String, HttpError> {
    let single = |value: &Value| match value {
        Value::String(s) if !s.is_empty() => Ok(s.clone()),
        Value::String(_) => Err(invalid_request("prompt must not be empty")),
        other => Err(invalid_request(format!(
            "prompt must be a string, got {}",
            json_type_name(other)
        ))),
    };
    if let Value::Array(items) = value {
        if items.len() != 1 {
            return Err(invalid_request(
                "only a single prompt is supported per request",
            ));
        }
        return items.first().map_or_else(
            || Err(invalid_request("prompt must not be empty")),
            single,
        );
    }
    single(value)
}

/// Parse, validate and translate a raw completion request body.
fn prepare_completion(body: &[u8], info: &ServerInfo) -> Result<PreparedCompletion, HttpError> {
    let request: CompletionRequest = serde_json::from_slice(body)
        .map_err(|e| invalid_request(format!("invalid JSON: {e}")))?;
    let prompt = extract_prompt(&request.prompt)?;
    validate_model(request.model.as_deref(), &info.model_id).map_err(invalid_request)?;
    request.sampling.validate().map_err(invalid_request)?;
    let params = request
        .sampling
        .to_gen(
            PromptKind::Raw,
            request.sampling.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
        )
        .map_err(invalid_request)?;
    Ok(PreparedCompletion {
        prompt,
        params,
        stream: request.stream,
    })
}

/// Answer `/v1/completions`.
fn handle_completions(stream: &mut TcpStream, body: &[u8], info: &ServerInfo) -> Result<(), String> {
    let prepared = match prepare_completion(body, info) {
        Ok(prepared) => prepared,
        Err(error) => return respond_error(stream, &error),
    };
    let id = next_id("cmpl");
    let context = ReplyContext {
        id: &id,
        model: &info.model_id,
        created: unix_secs(),
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    let job = InferJob {
        prompt: PromptInput::Raw {
            text: prepared.prompt,
            params: prepared.params,
        },
        cancel: Arc::clone(&cancel),
        reply: tx,
    };
    if let Err(error) = submit_job(info, job) {
        return respond_error(stream, &error);
    }
    if prepared.stream {
        stream_completion(stream, &context, cancel, &rx);
        Ok(())
    } else {
        finish_completion(stream, &context, &cancel, &rx)
    }
}

/// Stream one raw completion as `text_completion` events.
fn stream_completion(
    stream: &mut TcpStream,
    context: &ReplyContext<'_>,
    cancel: Arc<AtomicBool>,
    rx: &mpsc::Receiver<JobEvent>,
) {
    if write_sse_headers(stream).is_err() {
        cancel.store(true, Ordering::Relaxed);
        return;
    }
    let mut sse = SseStream::new(cancel);
    for event in rx {
        match event {
            JobEvent::Chunk(GenChunk::Content(text)) => {
                if !sse.event(stream, &context.completion_chunk(&text, None)) {
                    return;
                }
            }
            JobEvent::Chunk(GenChunk::Reasoning(_) | GenChunk::ToolCall(_))
            | JobEvent::Tokens(_) => {}
            JobEvent::Done(stats) => {
                let _ = sse.event(stream, &context.completion_chunk("", Some(stats.finish_reason)));
                let _ = sse.done(stream);
                log_stats("POST /v1/completions stream=true", &stats);
                return;
            }
            JobEvent::Err { status, code, message } => {
                let _ = sse.event(stream, &error_payload(status, code, &message));
                let _ = sse.done(stream);
                return;
            }
        }
    }
    let _ = sse.event(
        stream,
        &error_payload(
            503,
            "service_unavailable",
            "engine stopped before the reply completed",
        ),
    );
    let _ = sse.done(stream);
}

/// Answer one non-streaming raw completion.
fn finish_completion(
    stream: &mut TcpStream,
    context: &ReplyContext<'_>,
    cancel: &AtomicBool,
    rx: &mpsc::Receiver<JobEvent>,
) -> Result<(), String> {
    let reply = match collect_reply(rx, Some(stream), cancel) {
        Ok(reply) => reply,
        Err(error) => return respond_error(stream, &error),
    };
    log_stats("POST /v1/completions stream=false", &reply.stats);
    write_json(
        stream,
        200,
        &json!({
            "id": context.id,
            "object": "text_completion",
            "created": context.created,
            "model": context.model,
            "choices": [{
                "index": 0,
                "text": reply.content,
                "finish_reason": reply.stats.finish_reason,
            }],
            "usage": usage_obj(&reply.stats),
        }),
    )
}

/// Answer `/tokenize`.
fn handle_tokenize(stream: &mut TcpStream, body: &[u8], info: &ServerInfo) -> Result<(), String> {
    // Reject before parsing: a multi-megabyte body would otherwise sit in the
    // single worker's queue and block real requests.
    if body.len() > MAX_TOKENIZE_BYTES {
        return write_error(
            stream,
            413,
            "payload_too_large",
            &format!(
                "tokenize request body is {} bytes; the limit is {MAX_TOKENIZE_BYTES}",
                body.len()
            ),
        );
    }
    let request: TokenizeRequest = match serde_json::from_slice(body) {
        Ok(request) => request,
        Err(error) => {
            return write_error(stream, 400, "invalid_request", &format!("invalid JSON: {error}"))
        }
    };
    // Exactly one text field: taking the first of several silently ignored the
    // ones that followed.
    let text = match (request.text, request.prompt) {
        (Some(text), None) | (None, Some(text)) => text,
        (None, None) => {
            return write_error(
                stream,
                400,
                "invalid_request",
                "tokenize requires a 'text' field",
            )
        }
        _ => {
            return write_error(
                stream,
                400,
                "invalid_request",
                "tokenize accepts only one of 'text' or 'prompt'",
            )
        }
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    let job = InferJob {
        prompt: PromptInput::Tokenize {
            text,
            special: request.add_special_tokens,
        },
        cancel: Arc::clone(&cancel),
        reply: tx,
    };
    if let Err(error) = submit_job(info, job) {
        return respond_error(stream, &error);
    }
    match await_tokens(&rx, TOKENIZE_TIMEOUT) {
        Ok(ids) => {
            let count = ids.len();
            write_json(stream, 200, &json!({ "ids": ids, "tokens": count, "length": count }))
        }
        Err(error) => {
            cancel.store(true, Ordering::Relaxed);
            respond_error(stream, &error)
        }
    }
}

/// Wait for the ids of a queued tokenize job.
///
/// The error carries the status to report: `504` when the worker is too slow,
/// `503` when it stopped without answering.
fn await_tokens(rx: &mpsc::Receiver<JobEvent>, timeout: Duration) -> Result<Vec<u32>, HttpError> {
    match rx.recv_timeout(timeout) {
        Ok(JobEvent::Tokens(ids)) => Ok(ids),
        Ok(JobEvent::Err { status, code, message }) => Err((status, code, message)),
        // Generation events are not answers to a tokenize job: treat a mismatch
        // as an engine fault instead of hanging on for the real reply.
        Ok(JobEvent::Chunk(_) | JobEvent::Done(_)) => Err((
            500,
            "internal_error",
            "engine sent a generation event to a tokenize request".to_owned(),
        )),
        Err(mpsc::RecvTimeoutError::Timeout) => Err((
            504,
            "gateway_timeout",
            format!(
                "engine did not tokenize the prompt within {}s; retry",
                timeout.as_secs()
            ),
        )),
        Err(mpsc::RecvTimeoutError::Disconnected) => Err((
            503,
            "service_unavailable",
            "engine stopped before tokenize completed".to_owned(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Shutdown, SocketAddr};
    use std::thread::JoinHandle;

    #[test]
    fn admission_caps_connections_at_256_and_reuses_released_slot() {
        let active = AtomicU64::new(0);
        for _ in 0..256 {
            assert!(try_admit_connection(&active));
        }
        assert!(!try_admit_connection(&active));
        assert_eq!(active.fetch_sub(1, Ordering::Relaxed), 256);
        assert!(try_admit_connection(&active));
        assert!(!try_admit_connection(&active));
    }

    #[test]
    fn aborted_non_stream_chat_returns_retryable_json_error() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("address");
        let worker = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            assert!(read_request(&mut stream).is_ok());
            let (tx, rx) = mpsc::channel();
            tx.send(JobEvent::Chunk(GenChunk::Content("partial".into()))).unwrap();
            drop(tx);
            let context = ReplyContext { id: "chat-test", model: "mock", created: 1 };
            finish_chat(&mut stream, &context, &AtomicBool::new(false), &rx).unwrap();
        });
        let (status, head, body) = exchange(addr, "GET", "/health", "");
        worker.join().unwrap();
        assert_eq!(status, 503);
        assert!(head.contains("Retry-After: 1"));
        assert_eq!(json_body(&body)["error"]["code"], "service_unavailable");
        assert!(!body.contains("partial"));
    }

    #[test]
    fn full_inference_queue_returns_retry_after() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let worker = std::thread::spawn(move || {
            let (tx, rx) = mpsc::sync_channel(MAX_PENDING_JOBS);
            let info = ServerInfo {
                model_id: "inkling-2-mini-mock".into(), max_ctx: 4096,
                kind: inkwell_core::ModelKind::Inkling2Mini, default_effort: 0.0,
                created: 1, jobs: Some(tx), active_conns: AtomicU64::new(0),
            };
            for _ in 0..64 {
                let (reply, _) = mpsc::channel();
                submit_job(&info, InferJob {
                    prompt: PromptInput::Tokenize { text: "test".into(), special: false },
                    cancel: Arc::new(AtomicBool::new(false)), reply,
                }).unwrap();
            }
            let (stream, _) = listener.accept().unwrap();
            handle_conn(stream, &info).unwrap();
            assert_eq!(rx.try_iter().count(), 64);
        });
        let (status, head, body) = exchange(addr, "POST", "/v1/chat/completions", &chat_body(""));
        worker.join().unwrap();
        assert_eq!(status, 503);
        assert!(head.contains("Retry-After: 1"));
        assert!(body.contains("inference queue is full"));
    }

    /// A running test server, stopped by dropping it.
    struct TestServer {
        addr: SocketAddr,
        stop: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl Drop for TestServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    fn start_server(reply: Vec<GenChunk>) -> TestServer {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local addr");
        listener.set_nonblocking(true).expect("nonblocking listener");
        let info = ServerInfo {
            model_id: "inkling-2-mini-mock".to_owned(),
            max_ctx: 4096,
            kind: inkwell_core::ModelKind::Inkling2Mini,
            default_effort: 0.0,
            created: 1,
            jobs: None,
            active_conns: AtomicU64::new(0),
        };
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = Arc::clone(&stop);
        let backend: Box<dyn Backend> = Box::new(crate::backend::MockBackend::with_reply(reply));
        let handle = std::thread::spawn(move || {
            serve_with(listener, backend, info, &stop_thread);
        });
        TestServer {
            addr,
            stop,
            handle: Some(handle),
        }
    }

    /// One HTTP exchange: status, raw head, raw body.
    fn exchange(
        addr: SocketAddr,
        method: &str,
        path: &str,
        body: &str,
    ) -> (u16, String, String) {
        let mut stream = TcpStream::connect(addr).expect("connect");
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .expect("read timeout");
        let head = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(head.as_bytes()).expect("write head");
        stream.write_all(body.as_bytes()).expect("write body");
        stream.flush().expect("flush");
        let mut raw = Vec::new();
        let _ = stream.read_to_end(&mut raw);
        let raw = String::from_utf8_lossy(&raw).into_owned();
        let (head, body) = raw.split_once("\r\n\r\n").unwrap_or((raw.as_str(), ""));
        let status = head
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        (status, head.to_owned(), body.to_owned())
    }

    fn json_body(body: &str) -> Value {
        serde_json::from_str(body).expect("response body is JSON")
    }

    fn chat_body(extra: &str) -> String {
        format!(
            r#"{{"model":"inkling-2-mini-mock","messages":[{{"role":"user","content":"hi"}}]{extra}}}"#
        )
    }

    #[test]
    fn streaming_chat_frames_every_event_as_json_and_ends_with_done() {
        let server = start_server(Vec::new());
        let body = chat_body(r#","stream":true,"stream_options":{"include_usage":true}"#);
        let (status, head, response) =
            exchange(server.addr, "POST", "/v1/chat/completions", &body);
        assert_eq!(status, 200);
        assert!(head.contains("Content-Type: text/event-stream"), "{head}");
        let mut data_lines = Vec::new();
        for line in response.lines() {
            if let Some(data) = line.strip_prefix("data: ") {
                data_lines.push(data.to_owned());
            }
        }
        assert!(data_lines.len() >= 4, "{response}");
        assert_eq!(data_lines.last().map(String::as_str), Some("[DONE]"));
        for data in &data_lines[..data_lines.len() - 1] {
            let value = json_body(data);
            assert_eq!(value["object"], "chat.completion.chunk");
            assert_eq!(value["model"], "inkling-2-mini-mock");
        }
        // Opening role delta, content deltas, a finish_reason, then usage.
        let first = json_body(&data_lines[0]);
        assert_eq!(first["choices"][0]["delta"]["role"], "assistant");
        let usage = json_body(&data_lines[data_lines.len() - 2]);
        assert_eq!(usage["choices"].as_array().map(Vec::len), Some(0));
        assert!(usage["usage"]["total_tokens"].as_u64().is_some(), "{usage}");
        let finish = json_body(&data_lines[data_lines.len() - 3]);
        assert_eq!(finish["choices"][0]["finish_reason"], "stop");
    }

    #[test]
    fn non_streaming_chat_returns_the_openai_field_set() {
        let server = start_server(Vec::new());
        let (status, _, body) =
            exchange(server.addr, "POST", "/v1/chat/completions", &chat_body(""));
        assert_eq!(status, 200);
        let value = json_body(&body);
        let expected: Vec<&str> = vec!["id", "object", "created", "model", "choices", "usage"];
        let mut keys: Vec<&str> = value
            .as_object()
            .expect("object")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        let mut expected_sorted = expected;
        expected_sorted.sort_unstable();
        assert_eq!(keys, expected_sorted, "{value}");
        assert_eq!(value["object"], "chat.completion");
        assert_eq!(value["choices"][0]["message"]["role"], "assistant");
        assert!(
            value["choices"][0]["message"]["content"]
                .as_str()
                .is_some_and(|text| text.starts_with("Mock reply: ")),
            "{value}"
        );
        assert_eq!(value["choices"][0]["finish_reason"], "stop");
        assert!(value["usage"]["prompt_tokens"].as_u64().is_some());
        assert!(value["usage"]["completion_tokens"].as_u64().is_some());
        assert!(value["usage"]["total_tokens"].as_u64().is_some());
    }

    #[test]
    fn tool_call_chunks_carry_the_openai_function_shape() {
        let server = start_server(vec![
            GenChunk::Content("checking".to_owned()),
            GenChunk::ToolCall(ToolCall {
                id: String::new(),
                name: "get_weather".to_owned(),
                arguments: r#"{"city":"Paris"}"#.to_owned(),
            }),
        ]);
        let (status, _, response) = exchange(
            server.addr,
            "POST",
            "/v1/chat/completions",
            &chat_body(r#","stream":true"#),
        );
        assert_eq!(status, 200);
        let tool_line = response
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .find(|data| data.contains("tool_calls"))
            .expect("tool call chunk");
        let value = json_body(tool_line);
        let call = &value["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(call["type"], "function");
        assert_eq!(call["function"]["name"], "get_weather");
        assert_eq!(call["function"]["arguments"], r#"{"city":"Paris"}"#);
        assert!(call["id"].as_str().is_some_and(|id| id.starts_with("call_")));
        let finish = response
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|data| data.contains("finish_reason"))
            .find(|data| !data.contains("null"))
            .expect("finish chunk");
        assert_eq!(json_body(finish)["choices"][0]["finish_reason"], "tool_calls");
    }

    #[test]
    fn health_models_and_tokenize_answer_their_contracts() {
        let server = start_server(Vec::new());
        let (status, _, body) = exchange(server.addr, "GET", "/health", "");
        assert_eq!(status, 200);
        let health = json_body(&body);
        assert_eq!(health["status"], "ok");
        assert_eq!(health["model"], "inkling-2-mini-mock");
        assert!(health["active_conns"].as_u64().is_some());
        assert!(health["endpoints"].as_array().is_some());

        let (status, _, body) = exchange(server.addr, "GET", "/v1/models", "");
        assert_eq!(status, 200);
        let models = json_body(&body);
        assert_eq!(models["object"], "list");
        assert_eq!(models["data"][0]["id"], "inkling-2-mini-mock");
        assert_eq!(models["data"][0]["object"], "model");

        let (status, _, body) = exchange(
            server.addr,
            "GET",
            "/v1/models/inkling-2-mini-mock",
            "",
        );
        assert_eq!(status, 200);
        assert_eq!(json_body(&body)["id"], "inkling-2-mini-mock");
        let (status, _, _) = exchange(server.addr, "GET", "/v1/models/other", "");
        assert_eq!(status, 404);

        let (status, _, body) =
            exchange(server.addr, "POST", "/tokenize", r#"{"text":"ab"}"#);
        assert_eq!(status, 200);
        let tokens = json_body(&body);
        assert_eq!(tokens["tokens"], 2);
        assert_eq!(tokens["ids"][0].as_u64(), Some(u64::from(b'a') + (1 << 21)));
        let (status, _, body) = exchange(
            server.addr,
            "POST",
            "/v1/tokenize",
            r#"{"text":"ab","add_special_tokens":true}"#,
        );
        assert_eq!(status, 200);
        assert_eq!(
            json_body(&body)["ids"][0].as_u64(),
            Some(u64::from(b'a') + (1 << 20))
        );

        let (status, _, body) = exchange(server.addr, "POST", "/tokenize", r#"{"x":1}"#);
        assert_eq!(status, 400);
        assert_eq!(json_body(&body)["error"]["type"], "invalid_request_error");
    }

    #[test]
    fn unknown_routes_methods_and_bodies_are_rejected() {
        let server = start_server(Vec::new());
        let (status, _, body) = exchange(server.addr, "GET", "/nope", "");
        assert_eq!(status, 404);
        let error = json_body(&body);
        assert_eq!(error["error"]["code"], "unknown_endpoint");
        assert_eq!(error["error"]["type"], "not_found_error");

        let (status, head, _) = exchange(server.addr, "GET", "/v1/chat/completions", "");
        assert_eq!(status, 405);
        assert!(head.contains("Allow: POST, OPTIONS"), "{head}");

        let (status, _, _) = exchange(server.addr, "OPTIONS", "/v1/chat/completions", "");
        assert_eq!(status, 204);
        let (status, _, _) = exchange(server.addr, "OPTIONS", "/nope", "");
        assert_eq!(status, 404);

        let (status, _, body) = exchange(server.addr, "POST", "/v1/chat/completions", "{oops");
        assert_eq!(status, 400);
        assert_eq!(json_body(&body)["error"]["type"], "invalid_request_error");

        let (status, _, body) = exchange(
            server.addr,
            "POST",
            "/v1/chat/completions",
            r#"{"model":"other","messages":[{"role":"user","content":"hi"}]}"#,
        );
        assert_eq!(status, 400);
        assert!(
            json_body(&body)["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("inkling-2-mini-mock")),
            "{body}"
        );

        let (status, _, body) = exchange(
            server.addr,
            "POST",
            "/v1/chat/completions",
            r#"{"messages":[{"role":"wizard","content":"hi"}]}"#,
        );
        assert_eq!(status, 400);
        assert!(json_body(&body)["error"]["message"].as_str().is_some_and(|m| m.contains("messages[0]")));
    }

    #[test]
    fn completions_stream_and_return_text_completion() {
        let server = start_server(Vec::new());
        let (status, _, body) = exchange(
            server.addr,
            "POST",
            "/v1/completions",
            r#"{"prompt":"hello"}"#,
        );
        assert_eq!(status, 200);
        let value = json_body(&body);
        assert_eq!(value["object"], "text_completion");
        assert!(value["choices"][0]["text"]
            .as_str()
            .is_some_and(|t| t.starts_with("Mock reply:")));

        let (status, _, response) = exchange(
            server.addr,
            "POST",
            "/v1/completions",
            r#"{"prompt":"hello","stream":true}"#,
        );
        assert_eq!(status, 200);
        let mut lines = response
            .lines()
            .filter_map(|line| line.strip_prefix("data: "));
        let first = json_body(lines.next().expect("first chunk"));
        assert_eq!(first["object"], "text_completion");
        assert!(response.contains("data: [DONE]"));

        let (status, _, body) = exchange(
            server.addr,
            "POST",
            "/v1/completions",
            r#"{"prompt":["a","b"]}"#,
        );
        assert_eq!(status, 400);
        assert!(json_body(&body)["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("single prompt")));
    }

    #[test]
    fn a_dropped_streaming_client_does_not_starve_the_worker() {
        let server = start_server(Vec::new());
        {
            // Send a streaming request and walk away after the headers.
            let mut stream = TcpStream::connect(server.addr).expect("connect");
            let body = chat_body(r#","stream":true"#);
            let head = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n",
                body.len()
            );
            stream.write_all(head.as_bytes()).expect("write head");
            stream.write_all(body.as_bytes()).expect("write body");
            stream.flush().expect("flush");
            let _ = stream.shutdown(Shutdown::Both);
        }
        // The worker must still answer the next request promptly.
        let (status, _, body) =
            exchange(server.addr, "POST", "/v1/chat/completions", &chat_body(""));
        assert_eq!(status, 200, "{body}");
        assert!(json_body(&body)["choices"][0]["message"]["content"]
            .as_str()
            .is_some_and(|c| c.starts_with("Mock reply:")));
    }

    #[test]
    fn sampling_validation_and_stop_parsing_reject_bad_input() {
        let params = SamplingParams {
            n: Some(2),
            temperature: None,
            top_p: None,
            top_k: None,
            min_p: None,
            repeat_penalty: None,
            presence_penalty: None,
            frequency_penalty: None,
            max_tokens: None,
            stop: None,
            seed: None,
        };
        assert!(params.validate().is_err());

        let mut params = SamplingParams {
            n: None,
            temperature: Some(f32::NAN),
            top_p: None,
            top_k: None,
            min_p: None,
            repeat_penalty: None,
            presence_penalty: None,
            frequency_penalty: None,
            max_tokens: None,
            stop: None,
            seed: None,
        };
        assert!(params.validate().is_err());
        params.temperature = Some(0.7);
        assert!(params.validate().is_ok());
        params.max_tokens = Some(0);
        assert!(params.validate().is_err());

        assert_eq!(parse_stop(None).expect("no stop"), Vec::<String>::new());
        assert_eq!(
            parse_stop(Some(&json!("END"))).expect("string stop"),
            vec!["END".to_owned()]
        );
        assert_eq!(parse_stop(Some(&json!(["a", "b", "c", "d"]))).unwrap(), ["a", "b", "c", "d"]);
        assert!(parse_stop(Some(&json!(["a", ""]))).is_err());
        assert!(parse_stop(Some(&json!(""))).is_err());
        assert!(parse_stop(Some(&json!(["a", "b", "c", "d", "e"]))).is_err());
        assert!(parse_stop(Some(&json!([1]))).is_err());
        assert!(parse_stop(Some(&json!(7))).is_err());
    }

    #[test]
    #[expect(clippy::float_cmp, reason = "asserts exact literal mappings")]
    fn effort_values_and_content_parts_are_validated() {
        assert_eq!(parse_effort_value(None, 0.7).expect("default"), 0.7);
        assert_eq!(
            parse_effort_value(Some(&json!("low")), 0.7).expect("string"),
            0.2
        );
        assert_eq!(parse_effort_value(Some(&json!(0.5)), 0.7).expect("number"), 0.5);
        assert!(parse_effort_value(Some(&json!(1.5)), 0.7).is_err());
        assert!(parse_effort_value(Some(&json!(true)), 0.7).is_err());

        assert_eq!(extract_content_text(&Value::Null).expect("null"), "");
        assert_eq!(
            extract_content_text(&json!("plain")).expect("string"),
            "plain"
        );
        assert_eq!(
            extract_content_text(&json!([{"type":"text","text":"a"},{"type":"text","text":"b"}]))
                .expect("parts"),
            "ab"
        );
        assert!(extract_content_text(&json!([{"type":"image"}])).is_err());
        assert!(extract_content_text(&json!(5)).is_err());

        assert_eq!(error_type(400), "invalid_request_error");
        assert_eq!(error_type(404), "not_found_error");
        assert_eq!(error_type(503), "server_error");
        assert_eq!(reason_phrase(405), "Method Not Allowed");
    }

    #[test]
    fn tools_and_tool_calls_translate_from_the_api_shape() {
        let tools = parse_chat_tools(
            Some(&json!([{
                "type":"function",
                "function":{
                    "name":"get_weather",
                    "description":"Current weather",
                    "parameters":{"type":"object"}
                }
            }])),
            None,
        )
        .expect("tools");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "get_weather");
        assert_eq!(tools[0].parameters, json!({"type":"object"}));
        assert!(parse_chat_tools(Some(&json!([{"type":"weird"}])), None).is_err());
        assert_eq!(
            parse_chat_tools(Some(&json!([])), Some(&json!("none")))
                .expect("tool_choice none")
                .len(),
            0
        );
        assert!(parse_chat_tools(None, Some(&json!("bogus"))).is_err());

        let calls = parse_api_tool_calls(Some(&[ApiToolCall {
            id: "call_1".to_owned(),
            function: ApiToolCallFunction {
                name: "get_weather".to_owned(),
                arguments: json!(r#"{"city":"Paris"}"#),
            },
        }]))
        .expect("calls");
        assert_eq!(calls[0].arguments, r#"{"city":"Paris"}"#);

        let bad = parse_api_tool_calls(Some(&[ApiToolCall {
            id: String::new(),
            function: ApiToolCallFunction {
                name: "get_weather".to_owned(),
                arguments: json!("[1]"),
            },
        }]));
        assert!(bad.is_err());

        let rendered = format_tool_call_json("chatcmpl-1", 0, &calls[0]);
        assert_eq!(rendered["index"], 0);
        assert_eq!(rendered["id"], "call_1");
        assert_eq!(rendered["function"]["name"], "get_weather");
        let generated = format_tool_call_json(
            "chatcmpl-1",
            3,
            &ToolCall {
                id: String::new(),
                name: "x".to_owned(),
                arguments: "{}".to_owned(),
            },
        );
        assert_eq!(generated["id"], "call_chatcmpl-1_3");
    }

    #[test]
    fn a_chunked_body_is_accepted_and_a_huge_one_is_refused() {
        let server = start_server(Vec::new());
        let body = chat_body("");
        let mut stream = TcpStream::connect(server.addr).expect("connect");
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .expect("timeout");
        stream
            .write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")
            .expect("head");
        let head = format!("{:x}\r\n", body.len());
        stream.write_all(head.as_bytes()).expect("size");
        stream.write_all(body.as_bytes()).expect("body");
        stream.write_all(b"\r\n0\r\n\r\n").expect("end");
        stream.flush().expect("flush");
        let mut raw = String::new();
        let _ = stream.read_to_string(&mut raw);
        assert!(raw.starts_with("HTTP/1.1 200 OK"), "{raw}");

        let oversized = format!(
            r#"{{"text":"{}"}}"#,
            "x".repeat(MAX_TOKENIZE_BYTES + 16)
        );
        let (status, _, _) = exchange(server.addr, "POST", "/tokenize", &oversized);
        assert_eq!(status, 413);
    }
}
