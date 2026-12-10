//! OpenAI-compatible HTTP/1.1 + SSE inference server (`inkwell serve`).

use crate::chat_template::{
    encode_prompt_parts, parse_effort, render_chat_parts, ChatMessage, PromptPart, ToolCall,
    ToolSpec,
};
use crate::engine::{Engine, EngineError, GenChunk, GenParams, GenStats};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender, SyncSender};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static STOP_SERVER: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_sigint(_sig: libc::c_int) {
    STOP_SERVER.store(true, Ordering::SeqCst);
}

#[cfg(unix)]
fn install_sigint_handler() -> libc::sighandler_t {
    STOP_SERVER.store(false, Ordering::SeqCst);
    unsafe {
        libc::signal(
            libc::SIGINT,
            handle_sigint as *const () as libc::sighandler_t,
        )
    }
}

#[cfg(unix)]
fn restore_sigint_handler(prev: libc::sighandler_t) {
    unsafe {
        let _ = libc::signal(libc::SIGINT, prev);
    }
}

/// Server launch configuration.
#[derive(Debug, Clone)]
pub struct ServeOpts {
    /// Model directory or `.gguf` file.
    pub model: String,
    /// Bind host (default `127.0.0.1`).
    pub host: String,
    /// Bind port (default `8080`).
    pub port: u16,
    /// Maximum context window.
    pub ctx: usize,
    /// Default reasoning effort when a request omits `reasoning_effort`.
    pub default_effort: String,
}

static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

/// Requests queued behind the single inference worker.
const MAX_PENDING_JOBS: usize = 64;

/// Concurrent connection cap; extra connections get a retryable 503.
const MAX_ACTIVE_CONNS: u64 = 256;

/// Header lines a request may carry before the blank terminator line.
const MAX_HEADERS: usize = 128;

/// Largest request body the server will read for any endpoint.
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Largest body `/tokenize` accepts: a bigger text cannot be tokenized usefully
/// and would monopolize the single inference worker while it tries.
const MAX_TOKENIZE_BYTES: usize = 1024 * 1024;

/// How long a non-streaming request waits for the next engine event before it
/// checks whether its client is still connected.
const PEER_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Every route the server answers, with its method, as `(path, method)`.
///
/// The index, `/health`, and the startup banner all render this one list, so a
/// new endpoint cannot be documented in one place and forgotten in another.
const ROUTES: &[(&str, &str)] = &[
    ("/v1/models", "GET"),
    ("/v1/chat/completions", "POST"),
    ("/v1/completions", "POST"),
    ("/tokenize", "POST"),
    ("/health", "GET"),
];

/// Route paths in documentation order.
fn route_paths() -> Vec<&'static str> {
    ROUTES.iter().map(|(path, _)| *path).collect()
}

/// `METHOD /path` pairs in documentation order, for the startup banner.
fn route_methods() -> Vec<String> {
    ROUTES
        .iter()
        .map(|(path, method)| format!("{method} {path}"))
        .collect()
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn next_id(prefix: &str) -> String {
    let n = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{}-{n}", unix_secs())
}

/// A queued job, already validated: the worker only tokenizes and generates.
enum PromptInput {
    /// Chat prompt rendered to template/content parts, with its sampling knobs.
    Chat {
        parts: Vec<PromptPart>,
        params: GenParams,
    },
    /// Raw completion prompt text, with its sampling knobs.
    Raw { text: String, params: GenParams },
    /// Text to tokenize; it has neither sampling knobs nor generation.
    Tokenize(String),
}

enum JobEvent {
    Chunk(GenChunk),
    Tokens(Vec<u32>),
    Done(GenStats),
    /// Terminal engine failure plus the HTTP status it must surface as:
    /// 400 for client input errors, 500 for internal decode/engine errors,
    /// 503 when the engine is shutting down or aborting.
    Err {
        /// HTTP status the client should see.
        status: u16,
        /// Machine-readable `error.code` for the response body.
        code: &'static str,
        /// Human-readable failure detail.
        message: String,
    },
}

/// Translate an engine failure into the event the waiting client sees.
fn job_error(e: &EngineError) -> JobEvent {
    JobEvent::Err {
        status: e.http_status(),
        code: e.error_code(),
        message: e.to_string(),
    }
}

/// Answer a tokenize job: its ids, or an explicit failure.
fn dispatch_tokenize(engine: &Engine, text: &str, cancel: &AtomicBool, reply: &Sender<JobEvent>) {
    if cancel.load(Ordering::Relaxed) {
        // Whoever queued this dropped its receiver (client gone, or the route
        // timed out). Answer anyway: dropping the sender silently was
        // indistinguishable from a worker crash.
        let _ = reply.send(JobEvent::Err {
            status: 503,
            code: "service_unavailable",
            message: "tokenize request was cancelled".to_owned(),
        });
        return;
    }
    let _ = reply.send(JobEvent::Tokens(engine.tokenizer().encode(text)));
}

/// Run one queued job on the inference worker and answer on its reply channel.
///
/// The job carries a prompt that is already validated and, for chat, already
/// rendered, so the only work left is tokenization plus the decode loop. Every
/// endpoint funnels through here, which keeps the cancellation check, the event
/// framing, and the error mapping identical for all of them.
fn dispatch_job(engine: &mut Engine, job: InferJob) {
    let InferJob {
        prompt,
        cancel,
        reply,
    } = job;
    let (ids, params) = match prompt {
        PromptInput::Chat { parts, params } => {
            (encode_prompt_parts(engine.tokenizer(), &parts), params)
        }
        PromptInput::Raw { text, params } => (engine.tokenizer().encode(&text), params),
        PromptInput::Tokenize(text) => {
            dispatch_tokenize(engine, &text, &cancel, &reply);
            return;
        }
    };
    let result = engine.generate(&ids, &params, &cancel, |chunk| {
        !STOP_SERVER.load(Ordering::Relaxed)
            && !cancel.load(Ordering::Relaxed)
            && reply.send(JobEvent::Chunk(chunk)).is_ok()
    });
    match result {
        Ok(stats) => {
            let _ = reply.send(JobEvent::Done(stats));
        }
        Err(e) => {
            let _ = reply.send(job_error(&e));
        }
    }
}

struct InferJob {
    prompt: PromptInput,
    /// Flipped by the connection thread as soon as the client is gone, so the
    /// engine stops prefilling/decoding instead of burning GPU time on a dead socket.
    cancel: Arc<AtomicBool>,
    reply: Sender<JobEvent>,
}

struct ServerInfo {
    model_id: String,
    max_ctx: usize,
    /// Pre-validated default reasoning effort for requests that omit one.
    default_effort: f32,
    created: u64,
    jobs: SyncSender<InferJob>,
    active_conns: AtomicU64,
}

/// Start the OpenAI-compatible HTTP server, loading the model and returning the
/// warm [`Engine`] when stopped via Ctrl+C so the caller can switch modes without reloading.
pub fn run_server(opts: &ServeOpts) -> Result<Engine, String> {
    eprintln!(
        "inkwell serve: loading {} (ctx={})...",
        opts.model, opts.ctx
    );
    let mut engine = Engine::load(&opts.model, opts.ctx)?;
    run_server_with_engine(&mut engine, opts)?;
    Ok(engine)
}

/// Serve OpenAI-compatible HTTP/SSE requests using an already-loaded [`Engine`].
/// Stops cleanly on Ctrl+C (`SIGINT`), leaving the engine warm in VRAM.
pub fn run_server_with_engine(engine: &mut Engine, opts: &ServeOpts) -> Result<(), String> {
    // Validate the configured effort once here; every request then reuses the
    // parsed value instead of re-parsing (and re-checking) the same string.
    let default_effort = parse_effort(Some(&opts.default_effort))?;
    let model_id = engine.model_id().to_owned();
    let max_ctx = engine.max_ctx();

    let addr = format!("{}:{}", opts.host, opts.port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("failed to bind {addr}: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("failed to configure listener: {e}"))?;
    log_listening(&listener, &model_id, max_ctx)?;

    #[cfg(unix)]
    let prev_sig = install_sigint_handler();

    let (job_tx, job_rx) = mpsc::sync_channel::<InferJob>(MAX_PENDING_JOBS);
    let info = Arc::new(ServerInfo {
        model_id: model_id.clone(),
        max_ctx,
        default_effort,
        created: unix_secs(),
        jobs: job_tx,
        active_conns: AtomicU64::new(0),
    });

    let accept_info = Arc::clone(&info);
    let accept_handle = std::thread::spawn(move || {
        while !STOP_SERVER.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    // Linux does not inherit O_NONBLOCK from the listener; be explicit.
                    let _ = stream.set_nonblocking(false);
                    // SSE writes are small and latency-critical: Nagle would hold
                    // a token back waiting for more data that arrives after the
                    // client has already given up on it.
                    let _ = stream.set_nodelay(true);
                    let prev = accept_info.active_conns.fetch_add(1, Ordering::Relaxed);
                    if prev >= MAX_ACTIVE_CONNS {
                        accept_info.active_conns.fetch_sub(1, Ordering::Relaxed);
                        // Answer instead of dropping the socket so the client can retry.
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
                        let _ = write_error(
                            &mut stream,
                            503,
                            "service_unavailable",
                            "too many active connections",
                        );
                        drop(stream);
                        continue;
                    }
                    let st = Arc::clone(&accept_info);
                    std::thread::spawn(move || {
                        let _ = handle_conn(stream, &st);
                        st.active_conns.fetch_sub(1, Ordering::Relaxed);
                    });
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    // Short idle sleep: long sleeps here add ~half of the
                    // accept latency to every first request.
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    while !STOP_SERVER.load(Ordering::Relaxed) {
        match job_rx.recv_timeout(Duration::from_millis(10)) {
            Ok(job) => dispatch_job(engine, job),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }

    drop(info);
    let _ = accept_handle.join();
    #[cfg(unix)]
    restore_sigint_handler(prev_sig);
    eprintln!("\ninkwell server stopped.");
    Ok(())
}

/// Print the startup banner with the address that was actually bound, so
/// `--port 0` reports the OS-assigned ephemeral port instead of `:0`.
fn log_listening(listener: &TcpListener, model_id: &str, max_ctx: usize) -> Result<(), String> {
    let bound = listener
        .local_addr()
        .map_err(|e| format!("failed to read bound address: {e}"))?;
    eprintln!(
        "\ninkwell server listening on http://{bound}\n  model:     {model_id}\n  max_ctx:   {max_ctx}\n  endpoints: {}\n",
        route_methods().join(", ")
    );
    Ok(())
}

#[derive(Debug)]
struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

/// A failure while reading a request, plus the HTTP status it must surface as.
///
/// Carrying the status keeps a slow client (`408`) from looking like a malformed
/// one (`400`), and keeps raw OS error strings out of the response body.
#[derive(Debug)]
struct ReadError {
    status: u16,
    message: String,
}

/// `true` when the error is a socket timeout rather than a broken request.
const fn is_timeout(kind: ErrorKind) -> bool {
    matches!(kind, ErrorKind::WouldBlock | ErrorKind::TimedOut)
}

impl ReadError {
    /// Detail reported for a client that did not send its request in time.
    const TIMEOUT_MESSAGE: &str = "request read timed out";

    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            message: message.into(),
        }
    }

    fn timeout() -> Self {
        Self {
            status: 408,
            message: Self::TIMEOUT_MESSAGE.to_owned(),
        }
    }

    /// Classify an I/O failure: a read timeout is the client's fault, anything
    /// else is a malformed or truncated request.
    fn io(err: &std::io::Error) -> Self {
        if is_timeout(err.kind()) {
            Self::timeout()
        } else {
            Self::bad_request(err.to_string())
        }
    }

    /// Report a short read with `message`, unless it was a timeout.
    fn truncated(err: &std::io::Error, message: &str) -> Self {
        if is_timeout(err.kind()) {
            Self::timeout()
        } else {
            Self::bad_request(message)
        }
    }
}

fn read_line_bounded<R: BufRead>(
    reader: &mut R,
    limit: usize,
    out: &mut String,
) -> Result<usize, ReadError> {
    out.clear();
    let n = reader
        .by_ref()
        .take((limit + 1) as u64)
        .read_line(out)
        .map_err(|e| ReadError::io(&e))?;
    if n > limit {
        return Err(ReadError::bad_request("line exceeds length limit"));
    }
    Ok(n)
}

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

fn discard_chunk_trailers<R: BufRead>(reader: &mut R) -> Result<(), ReadError> {
    let mut trailer_bytes = 0usize;
    for _ in 0..MAX_HEADERS {
        let mut line = String::new();
        let n = read_line_bounded(reader, 8192, &mut line)?;
        if n == 0 {
            return Err(ReadError::bad_request("truncated chunk trailers"));
        }
        if line == "\r\n" || line == "\n" {
            return Ok(());
        }
        if !line.ends_with('\n') {
            return Err(ReadError::bad_request("truncated chunk trailers"));
        }
        trailer_bytes += n;
        if trailer_bytes > 64 * 1024 {
            return Err(ReadError::bad_request("chunk trailers exceed 64 KiB"));
        }
    }
    Err(ReadError::bad_request("too many chunk trailers"))
}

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
    /// `Content-Length`, when the request declared one.
    content_len: Option<usize>,
    /// `Transfer-Encoding: chunked`.
    chunked: bool,
    /// `Expect: 100-continue`: the client waits for an interim response.
    expects_continue: bool,
}

/// Read the request line, returning `(method, path)` with the query stripped.
fn read_request_line<R: BufRead>(reader: &mut R) -> Result<(String, String), ReadError> {
    let mut req_line = String::new();
    if read_line_bounded(reader, 8192, &mut req_line)? == 0 {
        return Err(ReadError::bad_request("empty request"));
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_owned();
    let raw_path = parts.next().unwrap_or("/");
    let path = raw_path.split('?').next().unwrap_or("/").to_owned();
    Ok((method, path))
}

/// Read the header block up to its blank terminator line.
fn read_framing<R: BufRead>(reader: &mut R) -> Result<Framing, ReadError> {
    let mut framing = Framing::default();
    let mut header_bytes = 0usize;
    // `MAX_HEADERS` header lines plus the blank terminator line, so a request
    // that sends exactly the cap is not rejected for one line too many.
    for _ in 0..=MAX_HEADERS {
        let mut hline = String::new();
        let hn = read_line_bounded(reader, 8192, &mut hline)?;
        if hn == 0 {
            // EOF inside the header block: the request never closed its headers,
            // so there is no body framing to trust either.
            return Err(ReadError::bad_request(
                "request headers ended without a blank line",
            ));
        }
        if hline == "\r\n" || hline == "\n" {
            if framing.chunked && framing.content_len.is_some() {
                return Err(ReadError::bad_request(
                    "content-length with chunked transfer-encoding",
                ));
            }
            return Ok(framing);
        }
        header_bytes += hn;
        if header_bytes > 64 * 1024 {
            return Err(ReadError::bad_request("headers exceed 64 KiB"));
        }
        // A header line without a colon is malformed: reject it with 400 rather
        // than ignoring it, which would leave the client guessing why the
        // request behaved differently than it asked for.
        let Some((k, v)) = hline.split_once(':') else {
            return Err(ReadError::bad_request(format!(
                "malformed header line (missing ':'): {}",
                hline.trim()
            )));
        };
        let name = k.trim();
        let value = v.trim();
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
            let codings: Vec<&str> = value.split(',').map(str::trim).collect();
            if codings.len() != 1 || !codings[0].eq_ignore_ascii_case("chunked") {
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

/// Read the body `framing` announced: chunked, content-length, or nothing.
fn read_body<R: BufRead>(reader: &mut R, framing: &Framing) -> Result<Vec<u8>, ReadError> {
    if framing.chunked {
        return read_chunked_body(reader);
    }
    let content_len = framing.content_len.unwrap_or(0);
    if content_len > MAX_BODY_BYTES {
        return Err(ReadError::bad_request("request body exceeds 16 MiB"));
    }
    // One allocation of the exact size: a body read that grows a `Vec` by
    // doubling copies every byte it has already buffered.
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

fn read_request(stream: &mut TcpStream) -> Result<HttpRequest, ReadError> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| ReadError::io(&e))?);
    let (method, path) = read_request_line(&mut reader)?;
    let framing = read_framing(&mut reader)?;

    // RFC 9110: a client that sent `Expect: 100-continue` may wait for the
    // interim response before it sends any body at all.
    let has_body = framing.chunked || framing.content_len.is_some_and(|len| len > 0);
    if framing.expects_continue && has_body {
        stream
            .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
            .map_err(|e| ReadError::io(&e))?;
    }

    let body = read_body(&mut reader, &framing)?;
    Ok(HttpRequest { method, path, body })
}

/// Headers every response carries, so browser clients and `curl` agree.
const CORS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n";

/// Write the status line plus CORS / connection headers and any route-specific
/// `extra` headers. `503` responses always advertise a retry delay.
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

fn write_json(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    val: &Value,
) -> Result<(), String> {
    write_json_with_headers(stream, status, reason, val, "")
}

/// JSON response body plus route-specific headers (e.g. `Allow` on a 405).
fn write_json_with_headers(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    val: &Value,
    headers: &str,
) -> Result<(), String> {
    let payload = serde_json::to_vec(val).map_err(|e| e.to_string())?;
    write_head(
        stream,
        status,
        reason,
        &format!(
            "{headers}Content-Type: application/json\r\nContent-Length: {}\r\n",
            payload.len()
        ),
    )?;
    stream.write_all(&payload).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

/// `error.type` that matches the HTTP status class.
fn error_type(status: u16) -> &'static str {
    match status {
        400 | 405 | 408 | 413 => "invalid_request_error",
        404 => "not_found_error",
        _ => "server_error",
    }
}

/// OpenAI-compatible error envelope (`code` is a string, `type` follows the status).
fn error_payload(status: u16, code: &str, message: &str) -> Value {
    json!({
        "error": {
            "message": message,
            "type": error_type(status),
            "code": code,
        }
    })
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

/// Write an OpenAI-style error response.
fn write_error(
    stream: &mut TcpStream,
    status: u16,
    code: &str,
    message: &str,
) -> Result<(), String> {
    write_error_with_headers(stream, status, code, message, "")
}

/// Write an OpenAI-style error response plus route-specific headers (e.g. `Allow`).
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
        reason_phrase(status),
        &error_payload(status, code, message),
        headers,
    )
}

/// Answers an `OPTIONS` preflight for a known route.
fn write_no_content(stream: &mut TcpStream) -> Result<(), String> {
    write_head(stream, 204, "No Content", "")
}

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
///
/// `TcpStream` has no userspace write buffer, so `flush()` is a no-op here: the
/// `write_all` already pushed every byte to the kernel. Calling it anyway cost
/// two syscalls per generated token.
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

    /// Write one `data: <json>\n\n` event. Returns `false` on a dead socket.
    ///
    /// `val` is serialized straight into the reused buffer, so a per-token event
    /// allocates nothing beyond that buffer's first reservation.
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
    /// Completion id (`chatcmpl-…` / `cmpl-…`).
    id: &'a str,
    /// Served model id.
    model: &'a str,
    /// Server start time reported as `created`.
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

/// Trailing `include_usage` chunk: no choices, one `usage` object.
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

#[derive(Debug, Serialize)]
struct CompletionChunkChoice<'a> {
    index: usize,
    text: &'a str,
    finish_reason: Option<&'a str>,
}

impl<'a> ChatDelta<'a> {
    /// Opening delta: announces the assistant role with an empty first content.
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
    /// Chat completion chunk carrying `delta` and an optional `finish_reason`.
    ///
    /// The payload's own borrows (`'d`) are usually shorter than the reply
    /// identity, so the identity fields are reborrowed down to them.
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

    /// Text completion chunk carrying one piece of visible text.
    fn completion_chunk<'d>(
        &self,
        text: &'d str,
        finish_reason: Option<&'d str>,
    ) -> CompletionChunk<'d>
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
/// `OPTIONS` is accepted everywhere a route exists so CORS preflights succeed.
fn allowed_methods(path: &str) -> Option<&'static str> {
    match path {
        // `/` is a plain index and `/v1/models/` the same list route as
        // `/v1/models`: a trailing slash on a collection is not a different route.
        "/" | "/health" | "/v1/models" | "/v1/models/" => Some("GET"),
        "/v1/chat/completions" | "/v1/completions" | "/tokenize" | "/v1/tokenize" => Some("POST"),
        p if model_id_from_path(p).is_some() => Some("GET"),
        _ => None,
    }
}

/// `{id}` from `/v1/models/{id}`, rejecting empty ids and deeper paths.
fn model_id_from_path(path: &str) -> Option<&str> {
    let id = path.strip_prefix("/v1/models/")?;
    (!id.is_empty() && !id.contains('/')).then_some(id)
}

/// A single `model` object, shaped for both `/v1/models` and `/v1/models/{id}`.
fn model_object(state: &ServerInfo) -> Value {
    json!({
        "id": state.model_id,
        "object": "model",
        "created": state.created,
        "owned_by": "inkwell",
    })
}

fn handle_conn(mut stream: TcpStream, state: &ServerInfo) -> Result<(), String> {
    let req = match read_request(&mut stream) {
        Ok(req) => req,
        Err(e) => {
            let code = if e.status == 408 {
                "request_timeout"
            } else {
                "invalid_request"
            };
            return write_error(&mut stream, e.status, code, &e.message);
        }
    };
    handle_request(&req, &mut stream, state)
}

/// Route one parsed request. Separated from [`handle_conn`] so the method/path
/// matrix is testable without a socket read.
fn handle_request(
    req: &HttpRequest,
    stream: &mut TcpStream,
    state: &ServerInfo,
) -> Result<(), String> {
    if req.method == "OPTIONS" {
        // Only real routes answer a preflight; an unknown path stays a 404 so a
        // client cannot mistake a typo'd endpoint for a working one.
        return match allowed_methods(&req.path) {
            Some(_) => write_no_content(stream),
            None => unknown_endpoint(stream, "OPTIONS", &req.path),
        };
    }

    // One path parse for `/v1/models/{id}`: the route guard and the handler used
    // to call the parser twice and needed `unwrap_or_default` to bridge them.
    if let ("GET", Some(id)) = (req.method.as_str(), model_id_from_path(&req.path)) {
        return model_by_id(stream, id, state);
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") => write_json(
            stream,
            200,
            "OK",
            &json!({
                "service": "inkwell",
                "endpoints": route_paths(),
            }),
        ),
        ("GET", "/health") => write_json(
            stream,
            200,
            "OK",
            &json!({
                "status": "ok",
                "model": state.model_id,
                "max_ctx": state.max_ctx,
                "active_conns": state.active_conns.load(Ordering::Relaxed),
                "endpoints": route_paths(),
            }),
        ),
        ("GET", "/v1/models" | "/v1/models/") => write_json(
            stream,
            200,
            "OK",
            &json!({
                "object": "list",
                "data": [model_object(state)],
            }),
        ),
        ("POST", "/v1/chat/completions") => handle_chat(stream, &req.body, state),
        ("POST", "/v1/completions") => handle_completions(stream, &req.body, state),
        ("POST", "/tokenize" | "/v1/tokenize") => handle_tokenize(stream, &req.body, state),
        _ => match allowed_methods(&req.path) {
            Some(allow) => write_error_with_headers(
                stream,
                405,
                "method_not_allowed",
                &format!(
                    "method {} is not allowed for {}; use {}",
                    req.method, req.path, allow
                ),
                &format!("Allow: {allow}, OPTIONS\r\n"),
            ),
            None => unknown_endpoint(stream, &req.method, &req.path),
        },
    }
}

fn unknown_endpoint(stream: &mut TcpStream, method: &str, path: &str) -> Result<(), String> {
    write_error(
        stream,
        404,
        "unknown_endpoint",
        &format!("unknown endpoint: {method} {path}"),
    )
}

/// Answer `/v1/models/{id}`: the served model, or a 404 naming the request id.
fn model_by_id(stream: &mut TcpStream, id: &str, state: &ServerInfo) -> Result<(), String> {
    if id == state.model_id {
        return write_json(stream, 200, "OK", &model_object(state));
    }
    write_error(
        stream,
        404,
        "model_not_found",
        &format!("model '{id}' not found; this server serves '{}'", state.model_id),
    )
}

#[derive(Deserialize)]
struct ApiToolCallFunction {
    name: String,
    #[serde(default)]
    arguments: Value,
}

#[derive(Deserialize)]
struct ApiToolCall {
    #[serde(default)]
    id: String,
    function: ApiToolCallFunction,
}

#[derive(Deserialize)]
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

#[derive(Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

/// Which framing the prompt uses; also selects the matching engine output parser.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromptKind {
    /// Chat template prompt: parse Inkling-2 thinking/text framing.
    Chat,
    /// Raw completion prompt: everything is visible text.
    Raw,
}

/// Sampling knobs shared by both completion endpoints. One definition keeps the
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
    /// Reject request options this server would otherwise silently ignore or
    /// pass to the sampler unchanged: a silent ignore looks like a working
    /// feature that produces wrong output, and `NaN`/`inf` reach the sampler as
    /// comparisons that never hold.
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
                return Err(format!(
                    "top_p must be a finite number in (0.0, 1.0], got {p}"
                ));
            }
        }
        if let Some(p) = self.min_p {
            if !p.is_finite() || p < 0.0 || p > 1.0 {
                return Err(format!(
                    "min_p must be a finite number in [0.0, 1.0], got {p}"
                ));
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
            temperature: self.temperature.unwrap_or(0.0),
            top_p: self.top_p.unwrap_or(0.95),
            top_k: self.top_k.unwrap_or(40),
            min_p: self.min_p.unwrap_or(0.05),
            repeat_penalty: self.repeat_penalty.unwrap_or(1.0),
            presence_penalty: self.presence_penalty.unwrap_or(0.0),
            frequency_penalty: self.frequency_penalty.unwrap_or(0.0),
            seed: self.seed,
            stop: parse_stop(self.stop.as_ref())?,
            chat_mode: kind == PromptKind::Chat,
        })
    }
}

#[derive(Deserialize)]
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

#[derive(Deserialize)]
struct CompletionRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: Value,
    #[serde(default)]
    stream: bool,
    #[serde(flatten)]
    sampling: SamplingParams,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[expect(clippy::struct_field_names, reason = "field names are fixed by the OpenAI usage JSON schema")]
struct UsageObj {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

/// Resolve a request's reasoning effort, falling back to the server default that
/// was already validated at startup.
fn parse_effort_value(raw: Option<&Value>, default_effort: f32) -> Result<f32, String> {
    match raw {
        None | Some(Value::Null) => Ok(default_effort),
        Some(Value::String(s)) => parse_effort(Some(s)),
        Some(Value::Number(n)) => {
            // Read the number directly: rendering it back to a string and
            // re-parsing runs the float formatter on every request.
            let value = n
                .as_f64()
                .ok_or_else(|| format!("reasoning_effort is out of range: {n}"))?;
            if !(0.0..=0.99).contains(&value) {
                return Err(format!(
                    "reasoning_effort must be in [0.0, 0.99], got {value}"
                ));
            }
            Ok(narrow_effort(value))
        }
        Some(other) => Err(format!(
            "reasoning_effort must be a string or number, got {}",
            json_type_name(other)
        )),
    }
}

/// Narrow an effort value that was already range-checked as `f64`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the value is range-checked to [0.0, 0.99] before narrowing"
)]
fn narrow_effort(value: f64) -> f32 {
    value as f32
}

/// `max_tokens` used when a raw completion request omits `max_tokens`.
const DEFAULT_MAX_TOKENS: usize = 2048;

/// Flatten a chat message `content` value into plain text.
///
/// `null` is an absent body, a string is the text itself, and an array is a list
/// of `{"type":"text","text":…}` parts (bare strings allowed). Everything else is
/// rejected instead of being silently replaced by an empty string.
fn extract_content_text(v: &Value) -> Result<String, String> {
    match v {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                if let Some(s) = part.as_str() {
                    out.push_str(s);
                    continue;
                }
                let kind = part.get("type").and_then(Value::as_str).unwrap_or("text");
                if kind != "text" {
                    return Err(format!(
                        "non-text content parts (e.g. {kind}) are not supported"
                    ));
                }
                let Some(text) = part.get("text").and_then(Value::as_str) else {
                    return Err(
                        "text content parts must carry a string 'text' field".to_owned()
                    );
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
        Some(m) if m != available => {
            Err(format!("model '{m}' not found; this server serves '{available}'"))
        }
        _ => Ok(()),
    }
}

/// Usage counts reported to the client; `total` includes the prompt.
fn usage_obj(stats: &GenStats) -> UsageObj {
    UsageObj {
        prompt_tokens: stats.prompt_tokens,
        completion_tokens: stats.completion_tokens,
        total_tokens: stats.prompt_tokens + stats.completion_tokens,
    }
}

/// HTTP status, `error.code`, and message for a request the server rejects.
type HttpError = (u16, &'static str, String);

/// `400 invalid_request` for a client-side mistake in the request body.
fn invalid_request(message: impl Into<String>) -> HttpError {
    (400, "invalid_request", message.into())
}

/// Write a rejection produced by request validation.
fn respond_error(stream: &mut TcpStream, err: &HttpError) -> Result<(), String> {
    write_error(stream, err.0, err.1, &err.2)
}

/// Queue one job behind the inference worker.
///
/// A full queue and a dead worker both answer `503`, but they are not the same
/// failure: a full queue clears on its own, a disconnected worker never does.
/// Telling the client which one happened is the difference between retrying in
/// a second and reporting the server as down.
fn submit_job(state: &ServerInfo, job: InferJob) -> Result<(), HttpError> {
    match state.jobs.try_send(job) {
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

/// Drain a non-streaming reply into its text parts and stats.
///
/// A closed channel without a `Done` event means the engine stopped early
/// (shutdown or abort); that is reported as 503 rather than an empty body.
#[derive(Debug)]
struct CollectedReply {
    content: String,
    reasoning: String,
    tool_calls: Vec<ToolCall>,
    stats: GenStats,
}

/// One non-blocking peek at the peer's read side.
///
/// `Ok(0)` means the client shut the connection down for writing, i.e. it is
/// gone and will never read the reply. The socket's blocking mode is restored
/// immediately: the descriptor is shared with the response writes on this thread.
fn peer_hung_up(peer: &TcpStream) -> bool {
    if peer.set_nonblocking(true).is_err() {
        return false;
    }
    let mut probe = [0u8; 1];
    let hung_up = match peer.peek(&mut probe) {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) => !matches!(e.kind(), ErrorKind::WouldBlock),
    };
    let _ = peer.set_nonblocking(false);
    hung_up
}

/// Collect a non-streaming reply, polling for client disconnects.
///
/// The channel is read in short slices rather than blocked on, so a client that
/// hangs up cancels generation instead of leaving the engine decoding a reply
/// nobody will read. The disconnect probe runs on a wall clock rather than on a
/// receive timeout: a fast token stream returns from `recv_timeout` immediately
/// every time, so checking only the timeout arm never probed at all and a dead
/// client kept the GPU busy for the whole reply.
fn collect_reply(
    rx: &mpsc::Receiver<JobEvent>,
    peer: Option<&TcpStream>,
    cancel: &AtomicBool,
) -> Result<CollectedReply, HttpError> {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    let mut disconnect_checked = false;
    let mut last_check = Instant::now();
    loop {
        if !disconnect_checked && last_check.elapsed() >= PEER_POLL_INTERVAL {
            last_check = Instant::now();
            // The engine notices the flag within one decode step and returns a
            // normal (truncated) reply, so keep draining rather than bailing out.
            if peer.is_some_and(peer_hung_up) {
                cancel.store(true, Ordering::Relaxed);
                disconnect_checked = true;
            }
        }
        match rx.recv_timeout(PEER_POLL_INTERVAL) {
            Ok(JobEvent::Chunk(GenChunk::Content(s))) => content.push_str(&s),
            Ok(JobEvent::Chunk(GenChunk::Reasoning(s))) => reasoning.push_str(&s),
            Ok(JobEvent::Chunk(GenChunk::ToolCall(tc))) => tool_calls.push(tc),
            Ok(JobEvent::Tokens(_)) | Err(mpsc::RecvTimeoutError::Timeout) => {}
            Ok(JobEvent::Done(stats)) => {
                return Ok(CollectedReply {
                    content,
                    reasoning,
                    tool_calls,
                    stats,
                });
            }
            Ok(JobEvent::Err {
                status,
                code,
                message,
            }) => return Err((status, code, message)),
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    Err((
        503,
        "service_unavailable",
        "engine stopped before completion".to_owned(),
    ))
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
                ));
            }
        }
    }
    let Some(tools) = tools else {
        return Ok(Vec::new());
    };
    let defs = match tools {
        Value::Null => return Ok(Vec::new()),
        Value::Array(arr) => arr,
        other => {
            return Err(format!(
                "tools must be an array, got {}",
                json_type_name(other)
            ));
        }
    };
    let mut out = Vec::with_capacity(defs.len());
    for (i, item) in defs.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            return Err(format!("tools[{i}] must be an object"));
        };
        let tool_type = obj
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("function")
            .to_owned();
        if tool_type != "function" {
            return Err(format!(
                "tools[{i}]: unsupported tool type '{tool_type}' (only 'function' is supported)"
            ));
        }
        let fn_obj = obj
            .get("function")
            .and_then(Value::as_object)
            .unwrap_or(obj);
        let name = fn_obj
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("tools[{i}].function.name must be a non-empty string"))?
            .to_owned();
        let description = fn_obj
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let parameters = fn_obj
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({}));
        out.push(ToolSpec {
            tool_type,
            name,
            description,
            parameters,
        });
    }
    Ok(out)
}

fn parse_api_tool_calls(raw: Option<&[ApiToolCall]>) -> Result<Vec<ToolCall>, String> {
    let Some(calls) = raw else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(calls.len());
    for (i, tc) in calls.iter().enumerate() {
        let name = tc.function.name.trim();
        if name.is_empty() {
            return Err(format!(
                "tool_calls[{i}].function.name must be a non-empty string"
            ));
        }
        let arguments = match &tc.function.arguments {
            Value::Null => "{}".to_owned(),
            Value::String(s) => {
                if s.trim().is_empty() {
                    "{}".to_owned()
                } else {
                    let parsed: Value = serde_json::from_str(s).map_err(|e| {
                        format!("tool_calls[{i}].function.arguments is not valid JSON: {e}")
                    })?;
                    if !parsed.is_object() {
                        return Err(format!(
                            "tool_calls[{i}].function.arguments must decode to a JSON object"
                        ));
                    }
                    s.clone()
                }
            }
            Value::Object(_) => serde_json::to_string(&tc.function.arguments)
                .map_err(|e| format!("tool_calls[{i}].function.arguments serialization failed: {e}"))?,
            other => {
                return Err(format!(
                    "tool_calls[{i}].function.arguments must be a JSON string or object, got {}",
                    json_type_name(other)
                ));
            }
        };
        out.push(ToolCall {
            id: tc.id.clone(),
            name: name.to_owned(),
            arguments,
        });
    }
    Ok(out)
}

fn format_tool_call_json(id: &str, idx: usize, tc: &ToolCall) -> Value {
    let call_id = if tc.id.is_empty() {
        format!("call_{id}_{idx}")
    } else {
        tc.id.clone()
    };
    json!({
        "id": call_id,
        "type": "function",
        "function": {
            "name": tc.name,
            "arguments": tc.arguments,
        },
    })
}

/// The API caps `stop` at four sequences.
const MAX_STOP_SEQUENCES: usize = 4;

/// JSON type name for a validation message.
fn json_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// Validate and collect `stop` (a string or an array of up to four strings).
///
/// A non-string entry used to be dropped silently, which made the answer run
/// past a stop sequence the client thought it had set. An empty entry is
/// rejected too: it is a prefix of every reply, so generation would stop before
/// the first token - the CLI refuses `--stop ""` for the same reason.
fn parse_stop(v: Option<&Value>) -> Result<Vec<String>, String> {
    let Some(v) = v else { return Ok(Vec::new()) };
    match v {
        Value::Null => Ok(Vec::new()),
        Value::String(s) if s.is_empty() => {
            Err("stop must not be an empty string".to_owned())
        }
        Value::String(s) => Ok(vec![s.clone()]),
        Value::Array(arr) => {
            if arr.len() > MAX_STOP_SEQUENCES {
                return Err(format!(
                    "stop accepts at most {MAX_STOP_SEQUENCES} sequences, got {}",
                    arr.len()
                ));
            }
            arr.iter()
                .enumerate()
                .map(|(i, entry)| match entry {
                    Value::String(s) if s.is_empty() => {
                        Err(format!("stop[{i}] must not be an empty string"))
                    }
                    Value::String(s) => Ok(s.clone()),
                    other => Err(format!(
                        "stop[{i}] must be a string, got {}",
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
    /// Prompt already rendered (and validated) by [`render_chat_parts`].
    parts: Vec<PromptPart>,
    params: GenParams,
    stream: bool,
    include_usage: bool,
}

/// Parse, validate and translate a chat request body.
///
/// Every check that can fail runs here, before the first SSE byte, so a bad
/// request stays a plain `400` JSON error instead of a `200 OK` event stream
/// that carries an error event the client has to notice. Rendering the prompt
/// here (rather than in the worker) also means the tool-call JSON is parsed and
/// validated exactly once per request: the worker only tokenizes the parts.
fn prepare_chat(body: &[u8], state: &ServerInfo) -> Result<PreparedChat, HttpError> {
    let req: ChatRequest = serde_json::from_slice(body)
        .map_err(|e| invalid_request(format!("invalid JSON: {e}")))?;
    if req.messages.is_empty() {
        return Err(invalid_request("messages must not be empty"));
    }
    if let Err(e) = validate_model(req.model.as_deref(), &state.model_id) {
        return Err((404, "model_not_found", e));
    }
    let effort = parse_effort_value(req.reasoning_effort.as_ref(), state.default_effort)
        .map_err(invalid_request)?;
    req.sampling.validate().map_err(invalid_request)?;
    // `max_completion_tokens` overrides `max_tokens`, so its own floor has to be
    // checked here: a zero used to reach the engine and return an empty reply.
    if req.max_completion_tokens == Some(0) {
        return Err(invalid_request("max_completion_tokens must be at least 1"));
    }
    let tools =
        parse_chat_tools(req.tools.as_ref(), req.tool_choice.as_ref()).map_err(invalid_request)?;

    let mut messages = Vec::with_capacity(req.messages.len());
    for m in &req.messages {
        let content = extract_content_text(&m.content).map_err(invalid_request)?;
        let tool_calls = parse_api_tool_calls(m.tool_calls.as_deref()).map_err(invalid_request)?;
        messages.push(ChatMessage {
            role: m.role.clone(),
            content,
            reasoning_content: m.reasoning_content.clone(),
            name: m.name.clone(),
            tool_call_id: m.tool_call_id.clone(),
            tool_calls,
        });
    }
    // Render the prompt here: it runs every check the template can fail on, so a
    // malformed tool call becomes a 400 instead of a broken SSE stream, and the
    // worker never re-parses the tool-call JSON.
    let parts = render_chat_parts(&messages, &tools, effort).map_err(invalid_request)?;

    let max_tokens = req
        .max_completion_tokens
        .or(req.sampling.max_tokens)
        // Same default as `/v1/completions`, capped by the context window: an
        // unbounded `state.max_ctx` default let one chat request reserve the
        // whole context for a reply the client never asked to be that long.
        .unwrap_or_else(|| DEFAULT_MAX_TOKENS.min(state.max_ctx));
    let params = req
        .sampling
        .to_gen(PromptKind::Chat, max_tokens)
        .map_err(invalid_request)?;
    Ok(PreparedChat {
        parts,
        params,
        stream: req.stream,
        include_usage: req.stream_options.as_ref().is_some_and(|o| o.include_usage),
    })
}

fn handle_chat(stream: &mut TcpStream, body: &[u8], state: &ServerInfo) -> Result<(), String> {
    let prepared = match prepare_chat(body, state) {
        Ok(prepared) => prepared,
        Err(e) => return respond_error(stream, &e),
    };
    let id = next_id("chatcmpl");
    let ctx = ReplyContext {
        id: &id,
        model: &state.model_id,
        created: unix_secs(),
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let (ev_tx, ev_rx) = mpsc::channel();
    let job = InferJob {
        prompt: PromptInput::Chat {
            parts: prepared.parts,
            params: prepared.params,
        },
        cancel: Arc::clone(&cancel),
        reply: ev_tx,
    };
    if let Err(e) = submit_job(state, job) {
        return respond_error(stream, &e);
    }
    if prepared.stream {
        stream_chat(stream, &ctx, prepared.include_usage, cancel, ev_rx);
        Ok(())
    } else {
        finish_chat(stream, &ctx, &cancel, &ev_rx)
    }
}

/// Stream one chat completion as `chat.completion.chunk` events.
#[expect(clippy::fn_params_excessive_bools, reason = "clippy.toml sets max-fn-params-bools = 0; single include_usage flag")]
fn stream_chat(
    stream: &mut TcpStream,
    ctx: &ReplyContext<'_>,
    include_usage: bool,
    cancel: Arc<AtomicBool>,
    ev_rx: mpsc::Receiver<JobEvent>,
) {
    if write_sse_headers(stream).is_err() {
        cancel.store(true, Ordering::Relaxed);
        return;
    }
    let mut sse = SseStream::new(cancel);
    let opening = ctx.chat_chunk(ChatDelta::opening(), None);
    if !sse.event(stream, &opening) {
        return;
    }

    let mut streamed_tool_calls = 0usize;
    for ev in ev_rx {
        match ev {
            JobEvent::Chunk(chunk) => {
                // Match by reference so the delta can borrow the chunk's text
                // and still outlive the match arm.
                let delta = match &chunk {
                    GenChunk::Content(s) => ChatDelta::content(s),
                    GenChunk::Reasoning(s) => ChatDelta::reasoning(s),
                    GenChunk::ToolCall(tc) => {
                        let idx = streamed_tool_calls;
                        streamed_tool_calls += 1;
                        let mut entry = format_tool_call_json(ctx.id, idx, tc);
                        entry["index"] = json!(idx);
                        ChatDelta::tool_call(entry)
                    }
                };
                let msg = ctx.chat_chunk(delta, None);
                if !sse.event(stream, &msg) {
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
                let final_ev = ctx.chat_chunk(ChatDelta::default(), Some(finish));
                if !sse.event(stream, &final_ev) {
                    return;
                }
                if include_usage {
                    // OpenAI reports usage in its own trailing chunk with no
                    // choices, after the finish_reason chunk.
                    let usage_chunk = ChatUsageChunk {
                        id: ctx.id,
                        object: "chat.completion.chunk",
                        created: ctx.created,
                        model: ctx.model,
                        choices: [],
                        usage: usage_obj(&stats),
                    };
                    if !sse.event(stream, &usage_chunk) {
                        return;
                    }
                }
                let _ = sse.done(stream);
                log_stats("POST /v1/chat/completions stream=true", &stats);
                return;
            }
            JobEvent::Err {
                status,
                code,
                message,
            } => {
                let _ = sse.event(stream, &error_payload(status, code, &message));
                // A terminal error still ends the event stream explicitly: every
                // other SSE exit writes `[DONE]`, and a client that only reads
                // until the sentinel would hang without it.
                let _ = sse.done(stream);
                return;
            }
        }
    }
    // The worker dropped its sender without a final event (engine shutdown, or a
    // job cancelled mid-reply). Ending a 200 event stream silently leaves a
    // client waiting for tokens that will never come, so report the failure and
    // close the stream the way every other reply does.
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

/// Answer one non-streaming chat completion.
fn finish_chat(
    stream: &mut TcpStream,
    ctx: &ReplyContext<'_>,
    cancel: &AtomicBool,
    ev_rx: &mpsc::Receiver<JobEvent>,
) -> Result<(), String> {
    let reply = match collect_reply(ev_rx, Some(stream), cancel) {
        Ok(reply) => reply,
        Err(e) => return respond_error(stream, &e),
    };

    let has_tool_calls = !reply.tool_calls.is_empty();
    let content = if has_tool_calls && reply.content.is_empty() {
        Value::Null
    } else {
        Value::String(reply.content)
    };
    let mut message = json!({
        "role": "assistant",
        "content": content,
    });
    if !reply.reasoning.is_empty() {
        message["reasoning_content"] = Value::String(reply.reasoning);
    }
    if has_tool_calls {
        let calls: Vec<Value> = reply
            .tool_calls
            .iter()
            .enumerate()
            .map(|(i, tc)| format_tool_call_json(ctx.id, i, tc))
            .collect();
        message["tool_calls"] = Value::Array(calls);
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
        "OK",
        &json!({
            "id": ctx.id,
            "object": "chat.completion",
            "created": ctx.created,
            "model": ctx.model,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }],
            "usage": usage_obj(&reply.stats),
        }),
    )
}

#[derive(Deserialize)]
struct TokenizeRequest {
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    text: Option<String>,
}

fn handle_tokenize(
    stream: &mut TcpStream,
    body: &[u8],
    state: &ServerInfo,
) -> Result<(), String> {
    handle_tokenize_within(stream, body, state, TOKENIZE_TIMEOUT)
}

/// [`handle_tokenize`] with an explicit worker timeout, so the stalled-worker
/// path can be tested without waiting 30 seconds.
fn handle_tokenize_within(
    stream: &mut TcpStream,
    body: &[u8],
    state: &ServerInfo,
    timeout: Duration,
) -> Result<(), String> {
    // Reject before parsing: a multi-megabyte body would otherwise sit in the
    // single inference worker's queue and block real requests on tokenization
    // nobody asked for.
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
    let req: TokenizeRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            return write_error(stream, 400, "invalid_request", &format!("invalid JSON: {e}"))
        }
    };
    // Exactly one text field: taking the first of several silently ignored the
    // ones that followed, so a client that sent `prompt` and `content` got the
    // tokens of a string it may not have meant.
    let text = match (req.prompt, req.content, req.text) {
        (Some(text), None, None) | (None, Some(text), None) | (None, None, Some(text)) => text,
        (None, None, None) => {
            return write_error(
                stream,
                400,
                "invalid_request",
                "tokenize requires one of 'prompt', 'content', or 'text'",
            )
        }
        _ => {
            return write_error(
                stream,
                400,
                "invalid_request",
                "tokenize accepts only one of 'prompt', 'content', or 'text'",
            )
        }
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let (ev_tx, ev_rx) = mpsc::channel();
    let job = InferJob {
        prompt: PromptInput::Tokenize(text),
        cancel: Arc::clone(&cancel),
        reply: ev_tx,
    };
    if let Err(e) = submit_job(state, job) {
        return respond_error(stream, &e);
    }
    match await_tokens(&ev_rx, timeout) {
        Ok(tokens) => {
            let count = tokens.len();
            write_json(
                stream,
                200,
                "OK",
                &json!({
                    "tokens": tokens,
                    "count": count,
                    "length": count,
                }),
            )
        }
        Err((status, code, message)) => {
            cancel.store(true, Ordering::Relaxed);
            write_error(stream, status, code, &message)
        }
    }
}

/// How long `/tokenize` waits for the single inference worker.
///
/// The worker also serves generations, so a long reply can leave a tokenize job
/// queued; an unbounded `recv()` would then pin the connection thread (and one
/// of the 256 connection slots) for the whole generation.
const TOKENIZE_TIMEOUT: Duration = Duration::from_secs(30);

/// Wait for the token ids of a queued tokenize job.
///
/// The error carries the HTTP status and `error.code` to report: `504` when the
/// worker is too slow, `503` when it stopped without answering.
fn await_tokens(
    ev_rx: &mpsc::Receiver<JobEvent>,
    timeout: Duration,
) -> Result<Vec<u32>, (u16, &'static str, String)> {
    match ev_rx.recv_timeout(timeout) {
        Ok(JobEvent::Tokens(tokens)) => Ok(tokens),
        Ok(JobEvent::Err {
            status,
            code,
            message,
        }) => Err((status, code, message)),
        // Generation events are not answers to a tokenize job; treat the
        // mismatch as an engine fault instead of hanging on for the real reply.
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

/// Flatten the completion `prompt` field into a single string.
///
/// An array must hold exactly one prompt: silently answering the first of
/// several produced a reply to a question the client did not ask, and an empty
/// or non-string element used to surface as a confusing "prompt must not be
/// empty".
fn extract_prompt(v: &Value) -> Result<String, HttpError> {
    let single = |value: &Value| match value {
        Value::String(s) if !s.is_empty() => Ok(s.clone()),
        Value::String(_) => Err(invalid_request("prompt must not be empty")),
        other => Err(invalid_request(format!(
            "prompt must be a string, got {}",
            json_type_name(other)
        ))),
    };
    if let Value::Array(arr) = v {
        if arr.len() != 1 {
            return Err(invalid_request(
                "only a single prompt is supported per request",
            ));
        }
        return arr
            .first()
            .map_or_else(|| Err(invalid_request("prompt must not be empty")), single);
    }
    single(v)
}

/// A completion request that passed every check and is ready to queue.
#[derive(Debug)]
struct PreparedCompletion {
    prompt: String,
    params: GenParams,
    stream: bool,
}

/// Parse, validate and translate a raw completion request body.
fn prepare_completion(body: &[u8], state: &ServerInfo) -> Result<PreparedCompletion, HttpError> {
    let req: CompletionRequest = serde_json::from_slice(body)
        .map_err(|e| invalid_request(format!("invalid JSON: {e}")))?;
    let prompt = extract_prompt(&req.prompt)?;
    if let Err(e) = validate_model(req.model.as_deref(), &state.model_id) {
        return Err((404, "model_not_found", e));
    }
    req.sampling.validate().map_err(invalid_request)?;
    let params = req
        .sampling
        .to_gen(
            PromptKind::Raw,
            req.sampling.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
        )
        .map_err(invalid_request)?;
    Ok(PreparedCompletion {
        prompt,
        params,
        stream: req.stream,
    })
}

fn handle_completions(
    stream: &mut TcpStream,
    body: &[u8],
    state: &ServerInfo,
) -> Result<(), String> {
    let prepared = match prepare_completion(body, state) {
        Ok(prepared) => prepared,
        Err(e) => return respond_error(stream, &e),
    };
    let id = next_id("cmpl");
    let ctx = ReplyContext {
        id: &id,
        model: &state.model_id,
        created: unix_secs(),
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let (ev_tx, ev_rx) = mpsc::channel();
    let job = InferJob {
        prompt: PromptInput::Raw {
            text: prepared.prompt,
            params: prepared.params,
        },
        cancel: Arc::clone(&cancel),
        reply: ev_tx,
    };
    if let Err(e) = submit_job(state, job) {
        return respond_error(stream, &e);
    }
    if prepared.stream {
        stream_completion(stream, &ctx, cancel, ev_rx);
        Ok(())
    } else {
        finish_completion(stream, &ctx, &cancel, &ev_rx)
    }
}

/// Stream one raw completion as `text_completion` events.
fn stream_completion(
    stream: &mut TcpStream,
    ctx: &ReplyContext<'_>,
    cancel: Arc<AtomicBool>,
    ev_rx: mpsc::Receiver<JobEvent>,
) {
    if write_sse_headers(stream).is_err() {
        cancel.store(true, Ordering::Relaxed);
        return;
    }
    let mut sse = SseStream::new(cancel);
    for ev in ev_rx {
        match ev {
            JobEvent::Chunk(GenChunk::Content(s)) => {
                let payload = ctx.completion_chunk(&s, None);
                if !sse.event(stream, &payload) {
                    return;
                }
            }
            JobEvent::Chunk(GenChunk::Reasoning(_) | GenChunk::ToolCall(_))
            | JobEvent::Tokens(_) => {}
            JobEvent::Done(stats) => {
                let payload = ctx.completion_chunk("", Some(stats.finish_reason));
                let _ = sse.event(stream, &payload);
                let _ = sse.done(stream);
                log_stats("POST /v1/completions stream=true", &stats);
                return;
            }
            JobEvent::Err {
                status,
                code,
                message,
            } => {
                let _ = sse.event(stream, &error_payload(status, code, &message));
                // Same as the chat stream: the terminal error still ends with the
                // sentinel every other exit writes.
                let _ = sse.done(stream);
                return;
            }
        }
    }
    // Same as the chat stream: a worker that disappears without a final event
    // must not look like a normal end of stream.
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
    ctx: &ReplyContext<'_>,
    cancel: &AtomicBool,
    ev_rx: &mpsc::Receiver<JobEvent>,
) -> Result<(), String> {
    let CollectedReply {
        content: text,
        stats,
        ..
    } = match collect_reply(ev_rx, Some(stream), cancel) {
        Ok(reply) => reply,
        Err(e) => return respond_error(stream, &e),
    };
    log_stats("POST /v1/completions stream=false", &stats);

    write_json(
        stream,
        200,
        "OK",
        &json!({
            "id": ctx.id,
            "object": "text_completion",
            "created": ctx.created,
            "model": ctx.model,
            "choices": [{
                "index": 0,
                "text": text,
                "finish_reason": stats.finish_reason,
            }],
            "usage": usage_obj(&stats),
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Shutdown;

    fn parse_request_bytes(bytes: &[u8]) -> Result<HttpRequest, String> {
        let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
        let addr = listener.local_addr().map_err(|e| e.to_string())?;
        let mut client = TcpStream::connect(addr).map_err(|e| e.to_string())?;
        let (mut server_side, _) = listener.accept().map_err(|e| e.to_string())?;
        client.write_all(bytes).map_err(|e| e.to_string())?;
        client
            .shutdown(Shutdown::Write)
            .map_err(|e| e.to_string())?;
        read_request(&mut server_side).map_err(|e| e.message)
    }

    #[test]
    fn accepts_a_request_at_the_header_cap() {
        let mut bytes = b"POST / HTTP/1.1\r\n".to_vec();
        for i in 0..MAX_HEADERS {
            bytes.extend_from_slice(format!("x-{i}: y\r\n").as_bytes());
        }
        bytes.extend_from_slice(b"\r\n");
        let req = parse_request_bytes(&bytes).expect("128 headers plus the terminator");
        assert!(req.body.is_empty(), "no body was announced");
    }

    #[test]
    fn expect_100_continue_gets_an_interim_response_before_the_body() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind test listener");
        let addr = listener.local_addr().expect("test listener addr");
        let mut client = TcpStream::connect(addr).expect("connect test client");
        let (mut server_side, _) = listener.accept().expect("accept test client");
        client
            .write_all(
                b"POST /v1/chat/completions HTTP/1.1\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\n{}",
            )
            .expect("write request");
        client.shutdown(Shutdown::Write).expect("shutdown");

        let req = read_request(&mut server_side).expect("request with Expect");
        assert_eq!(req.body, b"{}");

        let expected = b"HTTP/1.1 100 Continue\r\n\r\n";
        let mut interim = vec![0u8; expected.len()];
        client.read_exact(&mut interim).expect("interim response");
        assert_eq!(
            interim.as_slice(),
            &expected[..],
            "client must see the interim response first"
        );
    }

    #[test]
    fn parses_bounded_valid_request() {
        let req = parse_request_bytes(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
        )
        .expect("valid request");
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/v1/chat/completions");
        assert_eq!(req.body, b"{}");
    }

    #[test]
    fn rejects_overlong_request_line_without_allocating_it() {
        let mut bytes = b"GET /".to_vec();
        bytes.extend(std::iter::repeat_n(b'a', 9000));
        bytes.extend_from_slice(b" HTTP/1.1\r\n\r\n");
        assert!(parse_request_bytes(&bytes).is_err());
    }

    #[test]
    fn rejects_unterminated_header_block() {
        let mut bytes = b"POST / HTTP/1.1\r\n".to_vec();
        for i in 0..128 {
            bytes.extend_from_slice(format!("x-{i}: y\r\n").as_bytes());
        }
        assert!(parse_request_bytes(&bytes).is_err());
    }

    #[test]
    fn rejects_conflicting_or_combined_framing() {
        assert!(parse_request_bytes(
            b"POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 1\r\n\r\nx"
        )
        .is_err());
        assert!(parse_request_bytes(
            b"POST / HTTP/1.1\r\nContent-Length: 4\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
        )
        .is_err());
    }

    #[test]
    fn parses_valid_multi_chunk_body_and_ignores_trailers() {
        let req = parse_request_bytes(
            b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWiki\r\n5\r\npedia\r\n0\r\nX-Checksum: ignored\r\n\r\n",
        )
        .expect("valid chunked request");
        assert_eq!(req.body, b"Wikipedia");
    }

    #[test]
    fn parses_chunk_extensions() {
        let req = parse_request_bytes(
            b"POST / HTTP/1.1\r\nTransfer-Encoding: Chunked\r\n\r\n4;foo=bar;baz\r\nWiki\r\n0\r\n\r\n",
        )
        .expect("chunk extensions");
        assert_eq!(req.body, b"Wiki");
    }

    #[test]
    fn rejects_chunked_body_over_cap_before_reading_it() {
        let bytes = format!(
            "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n",
            16 * 1024 * 1024 + 1
        );
        assert!(parse_request_bytes(bytes.as_bytes()).is_err());
    }

    #[test]
    fn rejects_malformed_chunk_size() {
        assert!(parse_request_bytes(
            b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\nWiki\r\n0\r\n\r\n"
        )
        .is_err());
    }

    #[test]
    fn rejects_truncated_chunked_body() {
        assert!(parse_request_bytes(
            b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWi"
        )
        .is_err());
        assert!(parse_request_bytes(
            b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWiki"
        )
        .is_err());
    }

    #[test]
    fn rejects_header_line_without_colon() {
        let err = parse_request_bytes(b"POST / HTTP/1.1\r\nBroken-Header\r\n\r\n")
            .expect_err("malformed header line must be rejected");
        assert!(err.contains("missing ':'"), "unexpected error: {err}");
    }

    /// A response captured from a handler driven against a real socket pair.
    struct RawResponse {
        status: u16,
        head: String,
        body: String,
    }

    /// Drive one handler against a real socket pair and read its whole response.
    fn capture(write: impl FnOnce(&mut TcpStream) -> Result<(), String>) -> RawResponse {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind test listener");
        let addr = listener.local_addr().expect("test listener addr");
        let mut client = TcpStream::connect(addr).expect("connect test client");
        let (mut server_side, _) = listener.accept().expect("accept test client");
        write(&mut server_side).expect("write response");
        drop(server_side);
        let mut raw = Vec::new();
        client.read_to_end(&mut raw).expect("read response");
        let text = String::from_utf8(raw).expect("utf8 response");
        let (head, body) = text.split_once("\r\n\r\n").expect("response separator");
        let status = head
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .expect("status code");
        RawResponse {
            status,
            head: head.to_owned(),
            body: body.to_owned(),
        }
    }

    /// Same as [`capture`] for responses that carry a JSON body.
    fn capture_response(write: impl FnOnce(&mut TcpStream) -> Result<(), String>) -> (u16, Value) {
        let raw = capture(write);
        (
            raw.status,
            serde_json::from_str(&raw.body).expect("json body"),
        )
    }

    fn request(method: &str, path: &str, body: &[u8]) -> HttpRequest {
        HttpRequest {
            method: method.to_owned(),
            path: path.to_owned(),
            body: body.to_vec(),
        }
    }

    fn route(req: &HttpRequest, state: &ServerInfo) -> RawResponse {
        capture(|s| handle_request(req, s, state))
    }

    fn test_state() -> (ServerInfo, mpsc::Receiver<InferJob>) {
        test_state_with_ctx(4096)
    }

    fn test_state_with_ctx(max_ctx: usize) -> (ServerInfo, mpsc::Receiver<InferJob>) {
        let (tx, rx) = mpsc::sync_channel(4);
        let state = ServerInfo {
            model_id: "inkling-test".to_owned(),
            max_ctx,
            default_effort: 0.0,
            created: 1,
            jobs: tx,
            active_conns: AtomicU64::new(0),
        };
        (state, rx)
    }

    /// The rendered prompt text a chat job carries, in order.
    fn parts_text(parts: &[PromptPart]) -> String {
        parts.iter().map(|p| p.text.as_str()).collect()
    }

    fn chat_msg(role: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_owned(),
            ..ChatMessage::default()
        }
    }

    fn sampling() -> SamplingParams {
        SamplingParams {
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
            n: None,
        }
    }

    #[test]
    fn openai_error_json_uses_string_code_and_status_matched_type() {
        let cases = [
            (400u16, "invalid_request", "invalid_request_error"),
            (404, "model_not_found", "not_found_error"),
            (500, "internal_error", "server_error"),
            (503, "service_unavailable", "server_error"),
        ];
        for (status, code, error_type) in cases {
            let (got_status, body) =
                capture_response(|s| write_error(s, status, code, "boom"));
            assert_eq!(got_status, status);
            assert!(
                body["error"]["code"].is_string(),
                "error.code must be a JSON string: {body}"
            );
            assert_eq!(body["error"]["code"], json!(code));
            assert_eq!(body["error"]["type"], json!(error_type));
            assert_eq!(body["error"]["message"], json!("boom"));
        }
    }

    #[test]
    fn chat_validation_accepts_known_roles_only() {
        let ok = [
            chat_msg("system"),
            chat_msg("developer"),
            chat_msg("user"),
            chat_msg("assistant"),
            chat_msg("tool"),
        ];
        assert!(render_chat_parts(&ok, &[], 0.0).is_ok());
        let err = render_chat_parts(&[chat_msg("user"), chat_msg("robot")], &[], 0.0)
            .expect_err("unknown role must be rejected");
        assert_eq!(err, "messages[1]: unsupported message role: robot");
    }

    #[test]
    fn handle_chat_rejects_a_mismatched_assistant_name_before_sse() {
        let (state, _jobs) = test_state();
        let body = br#"{
            "stream": true,
            "messages":[
                {"role":"user","content":"Weather?"},
                {"role":"assistant","name":"other","content":"","tool_calls":[{"id":"call_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]}
            ]
        }"#;
        let (status, json) = capture_response(|s| handle_chat(s, body, &state));
        assert_eq!(status, 400, "a bad tool call must not open an SSE stream");
        assert_eq!(json["error"]["code"], json!("invalid_request"));
        assert_eq!(
            json["error"]["message"],
            json!("assistant name other does not match its tool call get_weather")
        );
    }

    #[test]
    fn validate_model_rejects_a_different_model_id() {
        assert!(validate_model(None, "inkling-test").is_ok());
        assert!(validate_model(Some("inkling-test"), "inkling-test").is_ok());
        assert!(validate_model(Some("other"), "inkling-test").is_err());
    }

    #[test]
    fn handle_chat_returns_404_for_an_unknown_model() {
        let (state, _jobs) = test_state();
        let body = br#"{"model":"not-here","messages":[{"role":"user","content":"hi"}]}"#;
        let (status, json) = capture_response(|s| handle_chat(s, body, &state));
        assert_eq!(status, 404);
        assert_eq!(json["error"]["code"], json!("model_not_found"));
        assert_eq!(json["error"]["type"], json!("not_found_error"));
    }

    #[test]
    fn handle_chat_rejects_non_text_content_parts() {
        let (state, _jobs) = test_state();
        let body = br#"{"messages":[{"role":"user","content":[{"type":"text","text":"what is this"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA"}}]}]}"#;
        let (status, json) = capture_response(|s| handle_chat(s, body, &state));
        assert_eq!(status, 400);
        assert_eq!(json["error"]["code"], json!("invalid_request"));
    }

    #[test]
    fn extract_content_text_accepts_text_and_rejects_other_modalities() {
        assert_eq!(
            extract_content_text(&json!("plain")).expect("string content"),
            "plain"
        );
        assert_eq!(
            extract_content_text(&Value::Null).expect("null content"),
            "",
            "an absent content body is empty, not an error"
        );
        assert_eq!(
            extract_content_text(&json!([{"type": "text", "text": "a"}, {"text": "b"}]))
                .expect("text parts"),
            "ab"
        );
        let err = extract_content_text(&json!([{"type": "image_url", "image_url": {"url": "x"}}]))
            .expect_err("image parts are unsupported");
        assert_eq!(
            err,
            "non-text content parts (e.g. image_url) are not supported"
        );
    }

    #[test]
    fn extract_content_text_rejects_wrong_types_and_text_parts_without_text() {
        let err = extract_content_text(&json!(7)).expect_err("number content");
        assert_eq!(
            err,
            "message content must be a string, null, or an array of text parts, got a number"
        );
        let err = extract_content_text(&json!({"role": "user"})).expect_err("object content");
        assert_eq!(
            err,
            "message content must be a string, null, or an array of text parts, got an object"
        );
        assert!(extract_content_text(&json!(true)).is_err(), "bool content");

        let err = extract_content_text(&json!([{"type": "text"}]))
            .expect_err("text part without a text field");
        assert_eq!(err, "text content parts must carry a string 'text' field");
    }

    #[test]
    fn completions_rejects_multi_element_and_non_string_array_prompts() {
        let (state, _jobs) = test_state();
        let (status, json) =
            capture_response(|s| handle_completions(s, br#"{"prompt":["a","b"]}"#, &state));
        assert_eq!(status, 400);
        assert_eq!(
            json["error"]["message"],
            json!("only a single prompt is supported per request")
        );

        let (status, json) =
            capture_response(|s| handle_completions(s, br#"{"prompt":[1]}"#, &state));
        assert_eq!(status, 400);
        assert_eq!(json["error"]["message"], json!("prompt must be a string, got a number"));

        let (status, json) =
            capture_response(|s| handle_completions(s, br#"{"prompt":[""]}"#, &state));
        assert_eq!(status, 400);
        assert_eq!(json["error"]["message"], json!("prompt must not be empty"));
    }

    #[test]
    fn sampling_params_reject_out_of_range_and_non_finite_values() {
        let mut params = sampling();
        params.temperature = Some(-0.5);
        assert_eq!(
            params.validate().expect_err("negative temperature"),
            "temperature must be a finite number in [0.0, 2.0], got -0.5"
        );
        params.temperature = Some(f32::NAN);
        assert!(params.validate().is_err(), "NaN temperature must be rejected");
        params.temperature = Some(2.5);
        assert!(params.validate().is_err(), "temperature above 2.0");

        let mut params = sampling();
        params.top_p = Some(0.0);
        assert_eq!(
            params.validate().expect_err("zero top_p"),
            "top_p must be a finite number in (0.0, 1.0], got 0"
        );
        params.top_p = Some(f32::INFINITY);
        assert!(params.validate().is_err(), "infinite top_p");

        let mut params = sampling();
        params.min_p = Some(1.5);
        assert_eq!(
            params.validate().expect_err("min_p above 1.0"),
            "min_p must be a finite number in [0.0, 1.0], got 1.5"
        );

        let mut params = sampling();
        params.repeat_penalty = Some(f32::NAN);
        assert_eq!(
            params.validate().expect_err("NaN repeat_penalty"),
            "repeat_penalty must be a finite number, got NaN"
        );

        let mut params = sampling();
        params.max_tokens = Some(0);
        assert_eq!(
            params.validate().expect_err("zero max_tokens"),
            "max_tokens must be at least 1"
        );

        // The defaults a request actually sends still validate.
        assert!(sampling().validate().is_ok());
    }

    #[test]
    fn handle_tokenize_rejects_oversized_bodies() {
        let (state, _jobs) = test_state();
        let mut body = Vec::with_capacity(MAX_TOKENIZE_BYTES + 32);
        body.extend_from_slice(br#"{"prompt":""#);
        body.extend(std::iter::repeat_n(b'a', MAX_TOKENIZE_BYTES + 1));
        body.extend_from_slice(br#""}"#);
        let resp = route(&request("POST", "/tokenize", &body), &state);
        assert_eq!(resp.status, 413);
        let json: Value = serde_json::from_str(&resp.body).expect("json body");
        assert_eq!(json["error"]["code"], json!("payload_too_large"));
    }

    #[test]
    fn aborted_non_stream_reply_reports_503_instead_of_an_empty_body() {
        let (tx, rx) = mpsc::channel::<JobEvent>();
        drop(tx);
        let cancel = AtomicBool::new(false);
        let (status, code, _message) =
            collect_reply(&rx, None, &cancel).expect_err("aborted reply");
        assert_eq!(status, 503);
        assert_eq!(code, "service_unavailable");
    }

    #[test]
    fn non_stream_reply_cancels_when_the_client_hung_up() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind test listener");
        let addr = listener.local_addr().expect("test listener addr");
        let client = TcpStream::connect(addr).expect("connect test client");
        let (server_side, _) = listener.accept().expect("accept test client");
        // Client half-closes: `peek` on the server side then reports Ok(0).
        client.shutdown(Shutdown::Write).expect("client shutdown");

        let (tx, rx) = mpsc::channel::<JobEvent>();
        // Hold the reply channel open across at least one poll interval so the
        // disconnect probe runs, then let the disconnected branch end collection.
        let worker = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(120));
            drop(tx);
        });
        let cancel = AtomicBool::new(false);
        let err = collect_reply(&rx, Some(&server_side), &cancel).expect_err("reply never came");
        worker.join().expect("worker thread");
        assert_eq!(err.0, 503);
        assert!(
            cancel.load(Ordering::Relaxed),
            "a hung-up client must set the engine cancel flag"
        );
        assert!(
            peer_hung_up(&server_side),
            "a half-closed peer is reported as gone"
        );
    }

    #[test]
    fn non_stream_reply_polls_for_a_hung_up_peer_between_fast_tokens() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind test listener");
        let addr = listener.local_addr().expect("test listener addr");
        let client = TcpStream::connect(addr).expect("connect test client");
        let (server_side, _) = listener.accept().expect("accept test client");
        client.shutdown(Shutdown::Write).expect("client shutdown");

        let (tx, rx) = mpsc::channel::<JobEvent>();
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_cancel = Arc::clone(&cancel);
        let started = Instant::now();
        // Tokens arrive every 5 ms: `recv_timeout` then returns immediately every
        // time, so a probe that only ran on the timeout arm never ran at all.
        let worker = std::thread::spawn(move || {
            for _ in 0..200 {
                if tx
                    .send(JobEvent::Chunk(GenChunk::Content("tok".to_owned())))
                    .is_err()
                {
                    return None;
                }
                if worker_cancel.load(Ordering::Relaxed) {
                    return Some(started.elapsed());
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            let _ = tx.send(JobEvent::Done(GenStats {
                prompt_tokens: 4,
                prefilled_tokens: 3,
                completion_tokens: 200,
                prefill_ms: 1.0,
                decode_ms: 1000.0,
                finish_reason: "length",
            }));
            None
        });

        let reply = collect_reply(&rx, Some(&server_side), &cancel);
        let cancelled_after = worker.join().expect("worker thread");

        let cancelled_after =
            cancelled_after.expect("a hung-up client must cancel a fast token stream");
        assert!(
            cancelled_after < Duration::from_millis(400),
            "cancellation took {cancelled_after:?}, which means the disconnect was only \
             noticed at the end of the stream"
        );
        // The worker stops answering, so the collector reports the aborted reply.
        assert_eq!(reply.expect_err("reply never completed").0, 503);
    }

    #[test]
    #[ignore = "release microbenchmark; run with --release --ignored --nocapture"]
    fn bench_sse_chat_chunk_serialize() {
        let ctx = ReplyContext {
            id: "chatcmpl-1700000000-1",
            model: "inkling-2-mini",
            created: 1_700_000_000,
        };
        let text = "a moderately sized streamed token span";
        let mut buf = Vec::with_capacity(512);
        let rounds = 100_000u32;
        let start = std::time::Instant::now();
        let mut bytes = 0u32;
        for _ in 0..rounds {
            let chunk = ctx.chat_chunk(ChatDelta::content(text), None);
            buf.clear();
            buf.extend_from_slice(b"data: ");
            serde_json::to_writer(&mut buf, &chunk).expect("serialize chunk");
            buf.extend_from_slice(b"\n\n");
            bytes += u32::try_from(buf.len()).expect("chunk fits in u32");
        }
        let elapsed = start.elapsed().as_secs_f64();
        eprintln!(
            "sse chat chunk: {:.0} chunks/s, {:.1} MiB/s, {} byte sample",
            f64::from(rounds) / elapsed,
            f64::from(bytes) / elapsed / (1024.0 * 1024.0),
            buf.len()
        );
        assert!(bytes > 0, "benchmark must serialize at least one chunk");
    }

    #[test]
    fn engine_errors_carry_the_right_status_and_code() {
        // No substring matching: the variant decides, so rewording the message
        // can never turn a client error into a 500.
        let overflow = EngineError::PromptTooLong {
            len: 2048,
            max_ctx: 1024,
        };
        let event = job_error(&overflow);
        match event {
            JobEvent::Err {
                status,
                code,
                message,
            } => {
                assert_eq!(status, 400);
                assert_eq!(code, "context_length_exceeded");
                assert_eq!(message, "prompt length (2048) exceeds max_ctx (1024)");
            }
            _ => panic!("expected an error event"),
        }
        for (err, status, code) in [
            (EngineError::EmptyPrompt, 400u16, "invalid_request"),
            (
                EngineError::Decode("bad utf8".to_owned()),
                500,
                "internal_error",
            ),
        ] {
            match job_error(&err) {
                JobEvent::Err {
                    status: got_status,
                    code: got_code,
                    ..
                } => {
                    assert_eq!(got_status, status, "{err}");
                    assert_eq!(got_code, code, "{err}");
                }
                _ => panic!("expected an error event"),
            }
        }
    }

    /// Microbenchmark for the chat request path.
    ///
    /// `prepare_chat` now parses the body, validates the conversation, *and*
    /// renders the prompt once; the old path validated here and then re-parsed
    /// the same tool-call JSON a second time in the worker before encoding.
    ///
    /// Run with `cargo test --release -p inkwell-cli bench_prepare_chat -- --ignored --nocapture`.
    #[test]
    #[ignore = "release microbenchmark; run with --release --ignored --nocapture"]
    fn bench_prepare_chat_tool_calls() {
        let (state, _jobs) = test_state();
        let body = br#"{
            "messages":[
                {"role":"system","content":"You are a terse weather assistant."},
                {"role":"user","content":"What is the weather in Paris?"},
                {"role":"assistant","name":"get_weather","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
                {"role":"tool","tool_call_id":"call_1","content":"{\"temp_c\":17}"},
                {"role":"user","content":"And in Lyon?"},
                {"role":"assistant","name":"get_weather","tool_calls":[{"id":"call_2","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Lyon\"}"}}]},
                {"role":"tool","tool_call_id":"call_2","content":"{\"temp_c\":19}"}
            ],
            "tools":[{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]
        }"#;
        let rounds = 20_000u32;
        let start = Instant::now();
        let mut parts = 0usize;
        for _ in 0..rounds {
            let prepared = prepare_chat(body, &state).expect("valid chat request");
            parts += prepared.parts.len();
        }
        let elapsed = start.elapsed().as_secs_f64();
        let per_request_us = elapsed / f64::from(rounds) * 1e6;
        eprintln!(
            "prepare_chat (parse + validate + render once): {:.0} requests/s, {per_request_us:.2} us/request, {} parts",
            f64::from(rounds) / elapsed,
            parts / usize::try_from(rounds).expect("rounds fit usize")
        );
        assert!(parts > 0);
    }

    #[test]
    fn parse_stop_accepts_a_string_an_array_or_nothing() {
        assert_eq!(parse_stop(None).expect("no stop"), Vec::<String>::new());
        assert_eq!(
            parse_stop(Some(&json!(null))).expect("null stop"),
            Vec::<String>::new()
        );
        assert_eq!(
            parse_stop(Some(&json!("END"))).expect("string stop"),
            vec!["END".to_owned()]
        );
        assert_eq!(
            parse_stop(Some(&json!(["a", "b"]))).expect("array stop"),
            vec!["a".to_owned(), "b".to_owned()]
        );
    }

    #[test]
    fn parse_stop_rejects_non_strings_and_more_than_four_sequences() {
        let err = parse_stop(Some(&json!(["ok", 7]))).expect_err("non-string entry");
        assert_eq!(err, "stop[1] must be a string, got a number");

        let err = parse_stop(Some(&json!(5))).expect_err("non-string stop");
        assert_eq!(
            err,
            "stop must be a string or an array of strings, got a number"
        );

        let err = parse_stop(Some(&json!(["1", "2", "3", "4", "5"]))).expect_err("too many");
        assert_eq!(err, "stop accepts at most 4 sequences, got 5");
        assert!(parse_stop(Some(&json!(["1", "2", "3", "4"]))).is_ok());
    }

    #[test]
    fn sampling_params_plumb_presence_and_frequency_penalties() {
        let req: ChatRequest = serde_json::from_str(
            r#"{"messages":[{"role":"user","content":"hi"}],"presence_penalty":0.5,"frequency_penalty":0.25,"stop":["END"]}"#,
        )
        .expect("valid chat request");
        let params = req.sampling.to_gen(PromptKind::Chat, 16).expect("gen params");
        assert!((params.presence_penalty - 0.5).abs() < f32::EPSILON);
        assert!((params.frequency_penalty - 0.25).abs() < f32::EPSILON);
        assert_eq!(params.stop, vec!["END".to_owned()]);
        assert!(params.chat_mode);
        assert_eq!(params.max_tokens, 16);

        // Omitted penalties stay disabled, so greedy decoding is unchanged.
        let raw: CompletionRequest =
            serde_json::from_str(r#"{"prompt":"hi"}"#).expect("valid completion request");
        let params = raw.sampling.to_gen(PromptKind::Raw, 8).expect("gen params");
        assert_eq!(params.presence_penalty, 0.0);
        assert_eq!(params.frequency_penalty, 0.0);
        assert!(!params.chat_mode);
        assert_eq!(params.max_tokens, 8);
    }

    #[test]
    fn handle_chat_rejects_multiple_choices_instead_of_ignoring_n() {
        let (state, _jobs) = test_state();
        let body = br#"{"messages":[{"role":"user","content":"hi"}],"n":2}"#;
        let (status, json) = capture_response(|s| handle_chat(s, body, &state));
        assert_eq!(status, 400);
        assert_eq!(json["error"]["code"], json!("invalid_request"));
        let message = json["error"]["message"].as_str().expect("message text");
        assert!(message.contains("n=2"), "unexpected message: {message}");
    }

    #[test]
    fn handle_chat_validates_and_serves_tool_calls() {
        // Malformed tool definition (missing function.name) is rejected with 400.
        let (state, _jobs) = test_state();
        let bad = br#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function"}]}"#;
        let (status, json) = capture_response(|s| handle_chat(s, bad, &state));
        assert_eq!(status, 400);
        assert_eq!(json["error"]["code"], json!("invalid_request"));
        let message = json["error"]["message"].as_str().expect("message text");
        assert!(message.contains("tools[0]"), "unexpected message: {message}");

        // Valid tools request returns tool_calls and finish_reason="tool_calls".
        let (state, jobs) = test_state();
        let body = br#"{
            "messages":[{"role":"user","content":"Weather in Paris?"}],
            "tools":[{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]
        }"#;
        let worker = std::thread::spawn(move || {
            let job = jobs.recv().expect("queued job");
            match &job.prompt {
                PromptInput::Chat { parts, params } => {
                    let rendered = parts_text(parts);
                    // The worker receives the rendered prompt, so the tool
                    // declaration is already in it exactly once.
                    assert_eq!(rendered.matches("get_weather").count(), 1, "{rendered}");
                    assert!(rendered.contains("Weather in Paris?"), "{rendered}");
                    assert!(params.chat_mode);
                }
                PromptInput::Raw { .. } | PromptInput::Tokenize(_) => {
                    panic!("expected chat prompt")
                }
            }
            let _ = job.reply.send(JobEvent::Chunk(GenChunk::Reasoning("Need weather.".to_owned())));
            let _ = job.reply.send(JobEvent::Chunk(GenChunk::ToolCall(ToolCall {
                id: String::new(),
                name: "get_weather".to_owned(),
                arguments: r#"{"city":"Paris"}"#.to_owned(),
            })));
            let _ = job.reply.send(JobEvent::Done(GenStats {
                prompt_tokens: 42,
                prefilled_tokens: 42,
                completion_tokens: 12,
                prefill_ms: 10.0,
                decode_ms: 100.0,
                finish_reason: "stop",
            }));
        });
        let (status, json) = capture_response(|s| handle_chat(s, body, &state));
        worker.join().expect("worker thread");
        assert_eq!(status, 200);
        assert_eq!(json["choices"][0]["finish_reason"], json!("tool_calls"));
        assert_eq!(json["choices"][0]["message"]["content"], Value::Null);
        assert_eq!(
            json["choices"][0]["message"]["reasoning_content"],
            json!("Need weather.")
        );
        let calls = json["choices"][0]["message"]["tool_calls"]
            .as_array()
            .expect("tool_calls array");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["type"], json!("function"));
        assert_eq!(calls[0]["function"]["name"], json!("get_weather"));
        assert_eq!(calls[0]["function"]["arguments"], json!(r#"{"city":"Paris"}"#));
    }

    #[test]
    fn handle_chat_streams_tool_calls_over_sse() {
        let (state, jobs) = test_state();
        let body = br#"{
            "stream": true,
            "messages":[
                {"role":"user","content":"Weather in Paris?"},
                {"role":"assistant","content":"","tool_calls":[{"id":"call_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
                {"role":"tool","tool_call_id":"call_0","content":"{\"temp_c\":17}"}
            ],
            "tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}]
        }"#;
        let worker = std::thread::spawn(move || {
            let job = jobs.recv().expect("queued job");
            match &job.prompt {
                PromptInput::Chat { parts, .. } => {
                    let rendered = parts_text(parts);
                    // Replayed turns: the tool result names the call it answers,
                    // and only the newly generated call is not replayed.
                    assert_eq!(
                        rendered.matches("<|message_tool|>get_weather<|content_text|>").count(),
                        1,
                        "{rendered}"
                    );
                    assert!(rendered.contains(r#"{"temp_c":17}"#), "{rendered}");
                    assert!(rendered.contains("<|end_message|>"), "{rendered}");
                }
                PromptInput::Raw { .. } | PromptInput::Tokenize(_) => {
                    panic!("expected chat prompt")
                }
            }
            let _ = job.reply.send(JobEvent::Chunk(GenChunk::ToolCall(ToolCall {
                id: String::new(),
                name: "get_weather".to_owned(),
                arguments: r#"{"city":"Lyon"}"#.to_owned(),
            })));
            let _ = job.reply.send(JobEvent::Done(GenStats {
                prompt_tokens: 50,
                prefilled_tokens: 10,
                completion_tokens: 8,
                prefill_ms: 5.0,
                decode_ms: 80.0,
                finish_reason: "stop",
            }));
        });
        let raw = capture(|s| handle_chat(s, body, &state));
        worker.join().expect("worker thread");
        assert_eq!(raw.status, 200);
        assert!(raw.body.contains(r#""tool_calls":[{"function":{"arguments":"{\"city\":\"Lyon\"}","name":"get_weather"}"#), "missing tool_calls delta in SSE: {}", raw.body);
        assert!(raw.body.contains(r#""finish_reason":"tool_calls""#), "missing tool_calls finish_reason in SSE: {}", raw.body);
    }

    #[test]
    fn handle_tokenize_accepts_prompt_content_or_text() {
        let (state, jobs) = test_state();
        let worker = std::thread::spawn(move || {
            let job = jobs.recv().expect("queued job");
            match job.prompt {
                PromptInput::Tokenize(ref s) => assert_eq!(s, "hello world"),
                _ => panic!("expected tokenize job"),
            }
            let _ = job.reply.send(JobEvent::Tokens(vec![10, 20, 30]));
        });
        let resp = route(
            &request("POST", "/tokenize", br#"{"prompt":"hello world"}"#),
            &state,
        );
        worker.join().expect("worker");
        assert_eq!(resp.status, 200);
        let body: Value = serde_json::from_str(&resp.body).expect("json");
        assert_eq!(body["count"], json!(3));
        assert_eq!(body["length"], json!(3));
        assert_eq!(body["tokens"], json!([10, 20, 30]));
    }

    #[test]
    fn wrong_method_on_a_known_path_is_405_with_allow() {
        let (state, _jobs) = test_state();

        let resp = route(&request("GET", "/v1/chat/completions", b""), &state);
        assert_eq!(resp.status, 405);
        assert!(
            resp.head.contains("Allow: POST, OPTIONS"),
            "405 must advertise the allowed methods: {}",
            resp.head
        );
        let body: Value = serde_json::from_str(&resp.body).expect("json body");
        assert_eq!(body["error"]["code"], json!("method_not_allowed"));
        assert_eq!(body["error"]["type"], json!("invalid_request_error"));

        let resp = route(&request("POST", "/v1/models", b"{}"), &state);
        assert_eq!(resp.status, 405);
        assert!(
            resp.head.contains("Allow: GET, OPTIONS"),
            "405 must advertise the allowed methods: {}",
            resp.head
        );
    }

    #[test]
    fn options_is_204_on_known_routes_and_404_elsewhere() {
        let (state, _jobs) = test_state();

        let resp = route(&request("OPTIONS", "/health", b""), &state);
        assert_eq!(resp.status, 204);
        assert!(resp.head.contains("Access-Control-Allow-Origin: *"));

        let resp = route(&request("OPTIONS", "/v1/models/inkling-test", b""), &state);
        assert_eq!(resp.status, 204);

        let resp = route(&request("OPTIONS", "/v1/unknown", b""), &state);
        assert_eq!(resp.status, 404);
        let body: Value = serde_json::from_str(&resp.body).expect("json body");
        assert_eq!(body["error"]["code"], json!("unknown_endpoint"));
    }

    #[test]
    fn models_by_id_returns_the_model_or_404() {
        let (state, _jobs) = test_state();

        let resp = route(&request("GET", "/v1/models/inkling-test", b""), &state);
        assert_eq!(resp.status, 200);
        let body: Value = serde_json::from_str(&resp.body).expect("json body");
        assert_eq!(body["id"], json!("inkling-test"));
        assert_eq!(body["object"], json!("model"));
        assert_eq!(body["owned_by"], json!("inkwell"));

        let resp = route(&request("GET", "/v1/models/nope", b""), &state);
        assert_eq!(resp.status, 404);
        let body: Value = serde_json::from_str(&resp.body).expect("json body");
        assert_eq!(body["error"]["code"], json!("model_not_found"));
        assert_eq!(body["error"]["type"], json!("not_found_error"));

        // A trailing slash on the collection is the same list route, not a model
        // id; `/v1/models` itself still lists.
        let resp = route(&request("GET", "/v1/models/", b""), &state);
        assert_eq!(resp.status, 200);
        let body: Value = serde_json::from_str(&resp.body).expect("json body");
        assert_eq!(body["object"], json!("list"));
        let resp = route(&request("GET", "/v1/models", b""), &state);
        assert_eq!(resp.status, 200);
        let body: Value = serde_json::from_str(&resp.body).expect("json body");
        assert_eq!(body["object"], json!("list"));
        assert_eq!(body["data"][0]["id"], json!("inkling-test"));
    }

    #[test]
    fn health_reports_active_connections() {
        let (state, _jobs) = test_state();
        state.active_conns.store(3, Ordering::Relaxed);
        let resp = route(&request("GET", "/health", b""), &state);
        assert_eq!(resp.status, 200);
        let body: Value = serde_json::from_str(&resp.body).expect("json body");
        assert_eq!(body["status"], json!("ok"));
        assert_eq!(body["active_conns"], json!(3));
        assert_eq!(body["max_ctx"], json!(4096));
    }

    #[test]
    fn unavailable_responses_tell_the_client_to_retry() {
        let resp = capture(|s| write_error(s, 503, "service_unavailable", "busy"));
        assert_eq!(resp.status, 503);
        assert!(
            resp.head.contains("Retry-After: 1"),
            "503 must carry Retry-After: {}",
            resp.head
        );

        // No other status advertises a retry delay.
        let resp = capture(|s| write_error(s, 400, "invalid_request", "bad"));
        assert!(!resp.head.contains("Retry-After"));
    }

    #[test]
    fn root_index_lists_every_endpoint() {
        let (state, _jobs) = test_state();
        let resp = route(&request("GET", "/", b""), &state);
        assert_eq!(resp.status, 200);
        let body: Value = serde_json::from_str(&resp.body).expect("json body");
        assert_eq!(body["service"], json!("inkwell"));
        assert_eq!(
            body["endpoints"],
            json!([
                "/v1/models",
                "/v1/chat/completions",
                "/v1/completions",
                "/tokenize",
                "/health"
            ])
        );

        // `/` is a GET route, so another method gets 405 with the Allow header
        // instead of being reported as an unknown endpoint.
        let resp = route(&request("POST", "/", b"{}"), &state);
        assert_eq!(resp.status, 405);
        assert!(
            resp.head.contains("Allow: GET, OPTIONS"),
            "got: {}",
            resp.head
        );
        let resp = route(&request("OPTIONS", "/", b""), &state);
        assert_eq!(resp.status, 204);
    }

    #[test]
    fn chat_defaults_max_tokens_to_the_completion_cap_limited_by_context() {
        let (state, _jobs) = test_state();
        let prepared = prepare_chat(br#"{"messages":[{"role":"user","content":"hi"}]}"#, &state)
            .expect("default chat request");
        assert_eq!(
            prepared.params.max_tokens, DEFAULT_MAX_TOKENS,
            "the chat default must match /v1/completions, not the whole context"
        );

        // A context window smaller than the default caps it instead of asking
        // the engine for more tokens than the model can hold.
        let (small, _jobs) = test_state_with_ctx(1024);
        let prepared = prepare_chat(br#"{"messages":[{"role":"user","content":"hi"}]}"#, &small)
            .expect("default chat request under a small ctx");
        assert_eq!(prepared.params.max_tokens, 1024);

        // Explicit values still win over the default.
        let prepared = prepare_chat(
            br#"{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":7}"#,
            &state,
        )
        .expect("max_completion_tokens wins");
        assert_eq!(prepared.params.max_tokens, 7);
        let prepared = prepare_chat(
            br#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":9}"#,
            &state,
        )
        .expect("max_tokens is honoured");
        assert_eq!(prepared.params.max_tokens, 9);
    }

    #[test]
    fn chat_rejects_a_zero_max_completion_tokens() {
        let (state, _jobs) = test_state();
        let body = br#"{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":0}"#;
        let (status, json) = capture_response(|s| handle_chat(s, body, &state));
        assert_eq!(status, 400);
        assert_eq!(json["error"]["code"], json!("invalid_request"));
        assert_eq!(
            json["error"]["message"],
            json!("max_completion_tokens must be at least 1")
        );
    }

    #[test]
    fn empty_stop_sequences_are_rejected_before_a_stream_starts() {
        let (state, _jobs) = test_state();
        for body in [
            r#"{"stream":true,"messages":[{"role":"user","content":"hi"}],"stop":""}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"stop":["END",""]}"#,
        ] {
            let (status, json) = capture_response(|s| handle_chat(s, body.as_bytes(), &state));
            assert_eq!(status, 400, "{body}");
            assert_eq!(json["error"]["code"], json!("invalid_request"), "{body}");
        }
        let (status, json) =
            capture_response(|s| handle_completions(s, br#"{"prompt":"hi","stop":""}"#, &state));
        assert_eq!(status, 400);
        assert_eq!(
            json["error"]["message"],
            json!("stop must not be an empty string")
        );

        assert_eq!(
            parse_stop(Some(&json!(""))).expect_err("empty stop string"),
            "stop must not be an empty string"
        );
        assert_eq!(
            parse_stop(Some(&json!(["ok", ""]))).expect_err("empty stop entry"),
            "stop[1] must not be an empty string"
        );
    }

    #[test]
    fn await_tokens_reports_a_stalled_or_dead_worker() {
        // The normal path returns the ids unchanged.
        let (tx, rx) = mpsc::channel::<JobEvent>();
        tx.send(JobEvent::Tokens(vec![1, 2, 3])).expect("send tokens");
        assert_eq!(
            await_tokens(&rx, Duration::from_secs(5)).expect("tokens"),
            vec![1, 2, 3]
        );

        // Nothing arrives: a 504 instead of an unbounded wait.
        let (_hold, quiet) = mpsc::channel::<JobEvent>();
        let (status, code, message) =
            await_tokens(&quiet, Duration::from_millis(20)).expect_err("timeout");
        assert_eq!(status, 504);
        assert_eq!(code, "gateway_timeout");
        assert!(message.contains("retry"), "got: {message}");

        // The worker is gone: 503 with the message clients already see.
        let (gone_tx, gone_rx) = mpsc::channel::<JobEvent>();
        drop(gone_tx);
        let (status, code, message) =
            await_tokens(&gone_rx, Duration::from_secs(5)).expect_err("disconnected");
        assert_eq!(status, 503);
        assert_eq!(code, "service_unavailable");
        assert_eq!(message, "engine stopped before tokenize completed");

        // A generation event is a worker bug, not a token list.
        let (wrong_tx, wrong_rx) = mpsc::channel::<JobEvent>();
        wrong_tx
            .send(JobEvent::Chunk(GenChunk::Content("x".to_owned())))
            .expect("send chunk");
        let (status, code, _message) =
            await_tokens(&wrong_rx, Duration::from_secs(5)).expect_err("wrong event");
        assert_eq!(status, 500);
        assert_eq!(code, "internal_error");
    }

    #[test]
    fn handle_tokenize_times_out_instead_of_wedging_the_connection() {
        let (state, jobs) = test_state();
        // Hold the job without answering, so the route hits its timeout.
        let worker = std::thread::spawn(move || {
            let _job = jobs.recv().expect("queued tokenize job");
            std::thread::sleep(Duration::from_millis(200));
        });
        let resp = capture(|s| {
            handle_tokenize_within(s, br#"{"prompt":"hi"}"#, &state, Duration::from_millis(20))
        });
        worker.join().expect("worker thread");

        assert_eq!(resp.status, 504);
        assert!(
            resp.head.contains("Gateway Timeout"),
            "504 needs its reason phrase: {}",
            resp.head
        );
        let body: Value = serde_json::from_str(&resp.body).expect("json body");
        assert_eq!(body["error"]["code"], json!("gateway_timeout"));
        assert_eq!(body["error"]["type"], json!("server_error"));
    }

    #[test]
    fn sse_streams_terminate_after_a_terminal_error_event() {
        // The engine failed mid-reply: the error event must still be followed by
        // the `[DONE]` sentinel every other exit writes.
        let (tx, rx) = mpsc::channel::<JobEvent>();
        tx.send(JobEvent::Err {
            status: 500,
            code: "internal_error",
            message: "decode error: bad utf8".to_owned(),
        })
        .expect("send err");
        let raw = capture(|s| {
            stream_chat(
                s,
                &reply_context("chatcmpl-err"),
                false,
                Arc::new(AtomicBool::new(false)),
                rx,
            );
            Ok(())
        });
        assert_eq!(raw.status, 200);
        assert!(
            raw.body.contains(r#""code":"internal_error""#),
            "missing error event: {}",
            raw.body
        );
        assert!(
            raw.body.ends_with("data: [DONE]\n\n"),
            "an error must not leave the stream unterminated: {}",
            raw.body
        );

        let (tx, rx) = mpsc::channel::<JobEvent>();
        tx.send(JobEvent::Err {
            status: 400,
            code: "context_length_exceeded",
            message: "prompt length (4096) exceeds max_ctx (2048)".to_owned(),
        })
        .expect("send err");
        let raw = capture(|s| {
            stream_completion(
                s,
                &reply_context("cmpl-err"),
                Arc::new(AtomicBool::new(false)),
                rx,
            );
            Ok(())
        });
        assert_eq!(raw.status, 200);
        assert!(
            raw.body.contains(r#""code":"context_length_exceeded""#),
            "missing error event: {}",
            raw.body
        );
        assert!(
            raw.body.ends_with("data: [DONE]\n\n"),
            "an error must not leave the stream unterminated: {}",
            raw.body
        );
    }

    #[test]
    fn handle_tokenize_rejects_more_than_one_text_field() {
        let (state, _jobs) = test_state();
        let resp = route(
            &request(
                "POST",
                "/tokenize",
                br#"{"prompt":"a","content":"b"}"#,
            ),
            &state,
        );
        assert_eq!(resp.status, 400);
        let body: Value = serde_json::from_str(&resp.body).expect("json body");
        assert_eq!(body["error"]["code"], json!("invalid_request"));
        assert_eq!(
            body["error"]["message"],
            json!("tokenize accepts only one of 'prompt', 'content', or 'text'")
        );

        // No text field at all keeps its own message.
        let resp = route(&request("POST", "/tokenize", b"{}"), &state);
        assert_eq!(resp.status, 400);
        let body: Value = serde_json::from_str(&resp.body).expect("json body");
        assert_eq!(
            body["error"]["message"],
            json!("tokenize requires one of 'prompt', 'content', or 'text'")
        );
    }

    fn reply_context(id: &str) -> ReplyContext<'_> {
        ReplyContext {
            id,
            model: "inkling-test",
            created: 1,
        }
    }

    #[test]
    fn sse_streams_report_a_worker_that_stops_without_done() {
        // Chat stream: the worker dropped its sender without a Done event.
        let (tx, rx) = mpsc::channel::<JobEvent>();
        drop(tx);
        let raw = capture(|s| {
            stream_chat(
                s,
                &reply_context("chatcmpl-1"),
                false,
                Arc::new(AtomicBool::new(false)),
                rx,
            );
            Ok(())
        });
        assert_eq!(raw.status, 200);
        assert!(
            raw.body.contains(r#""code":"service_unavailable""#),
            "a truncated reply needs an SSE error event: {}",
            raw.body
        );
        assert!(
            raw.body.ends_with("data: [DONE]\n\n"),
            "the stream must still be terminated: {}",
            raw.body
        );

        // Completion stream: same guarantee.
        let (tx, rx) = mpsc::channel::<JobEvent>();
        drop(tx);
        let raw = capture(|s| {
            stream_completion(
                s,
                &reply_context("cmpl-1"),
                Arc::new(AtomicBool::new(false)),
                rx,
            );
            Ok(())
        });
        assert_eq!(raw.status, 200);
        assert!(
            raw.body.contains(r#""code":"service_unavailable""#),
            "a truncated reply needs an SSE error event: {}",
            raw.body
        );
        assert!(
            raw.body.ends_with("data: [DONE]\n\n"),
            "the stream must still be terminated: {}",
            raw.body
        );
    }

    #[test]
    fn sse_streams_still_end_normally_after_done() {
        // A successful reply sends Done once and must not gain a spurious error
        // event from the "channel closed" path.
        let (tx, rx) = mpsc::channel::<JobEvent>();
        tx.send(JobEvent::Done(GenStats {
            prompt_tokens: 4,
            prefilled_tokens: 3,
            completion_tokens: 2,
            prefill_ms: 1.0,
            decode_ms: 2.0,
            finish_reason: "stop",
        }))
        .expect("send done");
        drop(tx);
        let raw = capture(|s| {
            stream_completion(
                s,
                &reply_context("cmpl-2"),
                Arc::new(AtomicBool::new(false)),
                rx,
            );
            Ok(())
        });
        assert_eq!(raw.status, 200);
        assert!(
            !raw.body.contains("service_unavailable"),
            "a completed reply must not report a failure: {}",
            raw.body
        );
        assert!(raw.body.contains(r#""finish_reason":"stop""#), "{}", raw.body);
        assert!(raw.body.ends_with("data: [DONE]\n\n"), "{}", raw.body);
    }
}
