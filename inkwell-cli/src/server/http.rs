use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::TcpStream;
use std::time::Duration;
use serde_json::{json, Value};
use super::{MAX_HEADERS, MAX_BODY_BYTES};

/// One parsed request.
#[derive(Debug)]
pub(super) struct HttpRequest {
    pub(super) method: String,
    pub(super) path: String,
    pub(super) body: Vec<u8>,
}

/// A failure while reading a request, plus the status it must surface as.
///
/// Carrying the status keeps a slow client (`408`) from looking like a malformed
/// one (`400`) and keeps OS error strings out of the response body.
#[derive(Debug)]
pub(super) struct ReadError {
    pub(super) status: u16,
    pub(super) message: String,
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
pub(super) fn read_line_bounded<R: BufRead>(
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
pub(super) fn parse_chunk_size(line: &str) -> Result<usize, ReadError> {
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
pub(super) fn discard_chunk_trailers<R: BufRead>(reader: &mut R) -> Result<(), ReadError> {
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
pub(super) fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>, ReadError> {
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
pub(super) struct Framing {
    pub(super) content_len: Option<usize>,
    pub(super) chunked: bool,
    pub(super) expects_continue: bool,
}

/// Read the header block up to its blank terminator line.
pub(super) fn read_framing<R: BufRead>(reader: &mut R) -> Result<Framing, ReadError> {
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

/// Largest initial `Vec` reservation for a body with `Content-Length`.
///
/// A client declaring the 16 MiB cap must not reserve 16 MiB before sending a
/// byte (256 connections would reserve ~4 GiB); the `Vec` grows as bytes arrive
/// while the read itself stays bounded by [`MAX_BODY_BYTES`].
const BODY_INITIAL_RESERVATION: usize = 64 * 1024;

/// Allocate the buffer `read_body` fills for a declared body length.
pub(super) fn body_buffer(content_len: usize) -> Vec<u8> {
    Vec::with_capacity(content_len.min(BODY_INITIAL_RESERVATION))
}

/// Read the body `framing` announced.
pub(super) fn read_body<R: BufRead>(reader: &mut R, framing: &Framing) -> Result<Vec<u8>, ReadError> {
    if framing.chunked {
        return read_chunked_body(reader);
    }
    let content_len = framing.content_len.unwrap_or(0);
    if content_len > MAX_BODY_BYTES {
        return Err(ReadError::bad_request("request body exceeds 16 MiB"));
    }
    let mut body = body_buffer(content_len);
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
pub(super) fn read_request(stream: &mut TcpStream) -> Result<HttpRequest, ReadError> {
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
pub(super) const CORS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n";

/// Write a status line plus headers. `503` always advertises a retry delay.
pub(super) fn write_head(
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
pub(super) fn write_json_with_headers(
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
pub(super) fn write_json(stream: &mut TcpStream, status: u16, val: &Value) -> Result<(), String> {
    write_json_with_headers(stream, status, val, "")
}

/// Write one plain-text response.
pub(super) fn write_text(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &str,
) -> Result<(), String> {
    write_head(
        stream,
        status,
        reason_phrase(status),
        &format!("Content-Type: {content_type}\r\nContent-Length: {}\r\n", body.len()),
    )?;
    stream.write_all(body.as_bytes()).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

/// HTTP reason phrase for the statuses this server emits.
pub(super) fn reason_phrase(status: u16) -> &'static str {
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
pub(super) fn error_type(status: u16) -> &'static str {
    match status {
        404 => "not_found_error",
        400..=413 => "invalid_request_error",
        _ => "server_error",
    }
}

/// OpenAI-compatible error envelope.
pub(super) fn error_payload(status: u16, code: &str, message: &str) -> Value {
    json!({
        "error": {
            "message": message,
            "type": error_type(status),
            "code": code,
        }
    })
}

/// Write an OpenAI-style error response, plus route-specific headers.
pub(super) fn write_error_with_headers(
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
pub(super) fn write_error(stream: &mut TcpStream, status: u16, code: &str, message: &str) -> Result<(), String> {
    write_error_with_headers(stream, status, code, message, "")
}

/// Answer an `OPTIONS` preflight for a known route.
pub(super) fn write_no_content(stream: &mut TcpStream) -> Result<(), String> {
    write_head(stream, 204, "No Content", "")
}

/// Write SSE headers and flush them so the client sees the stream open.
pub(super) fn write_sse_headers(stream: &mut TcpStream) -> Result<(), String> {
    write_head(
        stream,
        200,
        "OK",
        "Content-Type: text/event-stream\r\nCache-Control: no-cache\r\n",
    )?;
    stream.flush().map_err(|e| e.to_string())
}
