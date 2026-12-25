use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self};
use std::sync::Arc;
use std::time::Duration;
use serde_json::{json, Value};
use inkwell_core::ModelKind;
use crate::backend::{chat_event_chunk, Backend, GenChunk};
use crate::chat_template::{ChatStreamParser, QwenStreamParser, ToolCall};
use super::{MAX_PENDING_JOBS, MAX_TOKENIZE_BYTES, try_admit_connection, serve_with};
use super::admission::{ServerInfo, PromptInput, JobEvent, InferJob, submit_job};
use super::http::{read_request, reason_phrase, error_type};
use super::sse::ReplyContext;
use super::routes::handle_conn;
use super::types::{ApiToolCallFunction, ApiToolCall, SamplingParams};
use super::validation::{parse_effort_value, parse_stop, extract_content_text, parse_chat_tools, parse_api_tool_calls, format_tool_call_json};
use super::streaming::{finish_chat, stream_chat};

use std::net::{Shutdown, SocketAddr};
use std::thread::JoinHandle;

#[cfg(unix)]
#[test]
#[expect(clippy::disallowed_methods, reason = "test subprocess selects its scenario by environment")]
fn signals_stop_idle_and_active_server() {
    const CHILD: &str = "INKWELL_TEST_SERVER_SIGNAL_CHILD";
    if let Ok(mode) = std::env::var(CHILD) {
        let mut backend = crate::backend::MockBackend::new();
        backend.before_reply = Some(if mode == "force" {
            |_| {
                eprintln!("generating");
                std::thread::sleep(Duration::from_secs(10));
            }
        } else {
            |cancel| {
                eprintln!("generating");
                while !cancel.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        });
        let opts = super::ServeOpts {
            model: "mock".to_owned(), host: "127.0.0.1".to_owned(), port: 0,
            ctx: 4096, default_effort: "none".to_owned(), strict_eval: false,
            announce_port: false, allow_prefix_reuse: false, served_model_name: None,
        };
        super::run_server(&opts, Box::new(backend)).unwrap();
        return;
    }
    for (mode, signal) in [
        ("active", libc::SIGHUP), ("idle", libc::SIGHUP),
        ("active", libc::SIGINT), ("active", libc::SIGTERM),
        ("idle", libc::SIGINT), ("idle", libc::SIGTERM),
        ("force", libc::SIGINT),
    ] {
        use std::process::{Command, Stdio};
        use std::time::Instant;
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "server::tests::signals_stop_idle_and_active_server", "--nocapture"])
            .env(CHILD, mode).stderr(Stdio::piped()).stdout(Stdio::null())
            .spawn().unwrap();
        let (tx, rx) = mpsc::channel();
        let stderr = child.stderr.take().unwrap();
        let reader = std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                if tx.send(line).is_err() { break; }
            }
        });
        let read_until = |prefix: &str| {
            let deadline = Instant::now() + Duration::from_secs(3);
            loop {
                let line = rx.recv_timeout(deadline.saturating_duration_since(Instant::now())).ok()?;
                if let Some(suffix) = line.strip_prefix(prefix) { return Some(suffix.to_owned()); }
            }
        };
        let result = (|| {
            let address: SocketAddr = read_until("inkwell server listening on http://")?.parse().ok()?;
            let _client = if mode == "idle" { None } else {
                let mut stream = TcpStream::connect(address).unwrap();
                let body = r#"{"prompt":"hello","max_tokens":8}"#;
                write!(stream, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
                read_until("generating")?;
                Some(stream)
            };
            let start = Instant::now();
            let send_signal = || {
                // SAFETY: child is the live subprocess started above.
                assert_eq!(unsafe { libc::kill(i32::try_from(child.id()).unwrap(), signal) }, 0);
            };
            send_signal();
            if mode == "force" {
                while TcpStream::connect(address).is_ok() {
                    if start.elapsed() >= Duration::from_secs(1) { return None; }
                    std::thread::sleep(Duration::from_millis(5));
                }
                send_signal();
            }
            while start.elapsed() < Duration::from_secs(2) {
                if let Some(status) = child.try_wait().unwrap() {
                    return Some((status.code(), TcpStream::connect(address).is_err()));
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            None
        })();
        if result.is_none() { let _ = child.kill(); }
        child.wait().unwrap();
        reader.join().unwrap();
        let code = if mode == "force" { 128 + signal } else { 0 };
        assert_eq!(result, Some((Some(code), true)), "{mode}, signal {signal}");
    }
}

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
        let mock = crate::backend::MockBackend::new();
        let info = ServerInfo {
            model_id: "inkling-2-mini-mock".into(), max_ctx: 4096,
            default_effort: 0.0,
            prepare: crate::prepared::PrepareContext::from_backend(&mock, crate::prepared::EvalMode::Normal),
            created: 1, jobs: Some(tx), active_conns: AtomicU64::new(0),
            local: true, priority: std::sync::Mutex::default(),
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
    start_family_server(ModelKind::Inkling2Mini, reply)
}

fn start_family_server(kind: ModelKind, reply: Vec<GenChunk>) -> TestServer {
    start_mock_server(crate::backend::MockBackend::with_reply(reply).with_model_kind(kind))
}

fn start_mock_server(backend: crate::backend::MockBackend) -> TestServer {
    start_mock_server_serving(backend, "inkling-2-mini-mock")
}

fn start_mock_server_serving(backend: crate::backend::MockBackend, model_id: &str) -> TestServer {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    listener.set_nonblocking(true).expect("nonblocking listener");
    let info = ServerInfo {
        model_id: model_id.to_owned(),
        max_ctx: 4096,
        default_effort: 0.0,
        prepare: crate::prepared::PrepareContext::from_backend(&backend, crate::prepared::EvalMode::Normal),
        created: 1,
        jobs: None,
        active_conns: AtomicU64::new(0),
        local: true,
        priority: std::sync::Mutex::default(),
    };
    let stop = Arc::new(AtomicBool::new(false));
    let stop_thread = Arc::clone(&stop);
    let backend: Box<dyn Backend> = Box::new(backend);
    let handle = std::thread::spawn(move || {
        serve_with(listener, backend, info, &stop_thread);
    });
    TestServer {
        addr,
        stop,
        handle: Some(handle),
    }
}

fn warm_body() -> Value {
    json!({
        "messages": [{"role": "system", "content": "Be terse. ".repeat(32)}],
        "tools": [{"type": "function", "function": {"name": "fixture_tool", "description": "A fixture tool", "parameters": {"type":"object"}}}],
        "reasoning_effort": "low",
    })
}

#[cfg(unix)]
pub(crate) fn assert_pi_warm_token_prefix(warm: &str, chat: &str, path: &std::path::Path) -> usize {
    const FIXTURE_TILE_ROWS: usize = 256;
    let backend = crate::backend::MockBackend::new().with_model_kind(ModelKind::Qwen4_35BA3B);
    let info = ServerInfo {
        model_id: "inkwell-warm-test".into(),
        max_ctx: 8192,
        default_effort: 0.0,
        prepare: crate::prepared::PrepareContext::from_backend(&backend, crate::prepared::EvalMode::Normal),
        created: 1,
        jobs: None,
        active_conns: AtomicU64::new(0),
        local: true,
        priority: std::sync::Mutex::default(),
    };
    let tokenizer = inkwell_tokenizer::Tokenizer::from_hf_json(path, Some("<|im_end|>")).unwrap();
    let encode = |body: &str, prefill_only: bool| {
        let mut parts = super::routes::prepare_chat(body.as_bytes(), &info).unwrap().request.parts;
        if prefill_only {
            crate::chat_template::remove_assistant_seed(&mut parts);
        }
        crate::chat_template::encode_parts(
            &|text, special| Ok(if special { tokenizer.encode_with_special(text) } else { tokenizer.encode(text) }),
            &parts,
        ).unwrap()
    };
    let warm = encode(warm, true);
    let chat = encode(chat, false);
    let checkpoint = warm.len() / FIXTURE_TILE_ROWS * FIXTURE_TILE_ROWS;
    assert!(checkpoint > 0);
    assert!(chat.len() > checkpoint);
    assert_eq!(warm[..checkpoint], chat[..checkpoint]);
    println!("Pi wire fixture: warm={} chat={} checkpoint={checkpoint}, 0 checkpoint mismatches", warm.len(), chat.len());
    checkpoint
}

#[test]
fn prefix_warm_prefills_template_and_reports_cached_chat_tokens_in_both_modes() {
    let server = start_family_server(ModelKind::Qwen4_35BA3B, vec![]);
    let mut body = warm_body();
    let (status, _, warm) = exchange(server.addr, "POST", "/v1/prefix/warm", &body.to_string());
    assert_eq!(status, 200, "{warm}");
    let warm = json_body(&warm);
    let tokens = warm["prompt_tokens"].as_u64().unwrap();
    let checkpoint = warm["checkpoint_tokens"].as_u64().unwrap();
    assert!(checkpoint >= 256);
    assert_eq!(checkpoint, tokens / 256 * 256);
    assert_eq!(warm["cached_prompt_tokens"], 0);
    assert_eq!(warm.as_object().unwrap().len(), 3);

    body["messages"].as_array_mut().unwrap().push(json!({"role":"user","content":"hello"}));
    let (status, _, reply) = exchange(server.addr, "POST", "/v1/chat/completions", &body.to_string());
    assert_eq!(status, 200, "{reply}");
    assert_eq!(json_body(&reply)["usage"]["prompt_tokens_details"]["cached_tokens"], checkpoint);

    body["stream"] = json!(true);
    body["stream_options"] = json!({"include_usage": true});
    let (status, _, reply) = exchange(server.addr, "POST", "/v1/chat/completions", &body.to_string());
    assert_eq!(status, 200, "{reply}");
    let usage = reply.lines().find_map(|line| {
        serde_json::from_str::<Value>(line.strip_prefix("data: ")?).ok()?.get("usage").cloned()
    }).unwrap();
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], checkpoint);
    assert!(reply.contains("data: [DONE]"));
}

#[test]
fn foreground_requests_preempt_an_active_prefix_warmup() {
    for (path, body) in [
        ("/v1/chat/completions", chat_body("")),
        ("/tokenize", r#"{"text":"hello"}"#.to_owned()),
    ] {
        assert_foreground_preempts_warmup(path, &body);
    }
}

fn assert_foreground_preempts_warmup(path: &str, body: &str) {
    let (started, running) = mpsc::channel();
    let mut backend = crate::backend::MockBackend::new().with_model_kind(ModelKind::Qwen4_35BA3B);
    backend.on_warm = Some(Arc::new(started));
    let server = start_mock_server(backend);
    let warm_addr = server.addr;
    let warm = std::thread::spawn(move || exchange(warm_addr, "POST", "/v1/prefix/warm", &warm_body().to_string()));
    running.recv_timeout(Duration::from_secs(2)).unwrap();
    let (busy_status, _, _) = exchange(server.addr, "POST", "/v1/prefix/warm", &warm_body().to_string());
    assert_eq!(busy_status, 503);
    let start = std::time::Instant::now();
    let (status, _, reply) = exchange(server.addr, "POST", path, body);
    let (warm_status, _, cancelled) = warm.join().unwrap();
    assert_eq!(status, 200, "{path}: {reply}");
    assert_eq!(warm_status, 503, "{path}: {cancelled}");
    assert!(cancelled.contains("prefix warmup was cancelled"));
    assert!(start.elapsed() < Duration::from_secs(2));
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

const QWEN_TOOL_CALL_FRAGMENTS: &[&str] = &[
    "<tool_",
    "call>\n<function=",
    "read>\n<parameter=",
    "path>\nnote.",
    "txt\n</parameter>\n",
    "<parameter=offset>",
    "\n1\n</parameter>\n",
    "</function>\n</tool",
    "_call>",
];

const INKLING_TOOL_CALL_FRAGMENTS: &[&str] = &[
    "<|mess",
    "age_model|>read",
    "<|content_invoke_",
    "tool_json|>{\"name\":\"read\",\"args\":{\"path\":\"note.",
    "txt\",\"offset\":1}}",
    "<|end_",
    "message|><|content_model_",
    "end_sampling|>",
];

const QWEN_VISIBLE_TEXT_FRAGMENTS: &[&str] = &["Hel", "lo from Qw", "en."];

const INKLING_VISIBLE_TEXT_FRAGMENTS: &[&str] = &[
    "<|message_",
    "model|><|content_",
    "text|>Hello from ",
    "Inkling.<|end_",
    "message|><|content_model_",
    "end_sampling|>",
];

/// Run fragmented model output through the real parser, then the same
/// `StreamEvent -> GenChunk` mapping the GPU backend uses.
fn parsed_chunks(kind: ModelKind, fragments: &[&str]) -> Vec<GenChunk> {
    let mut parser = ChatStreamParser::new(kind);
    let mut events = Vec::new();
    for fragment in fragments {
        events.extend(parser.push_text(fragment));
    }
    events.extend(parser.finish());
    events.into_iter().filter_map(chat_event_chunk).collect()
}

fn sse_chunks(response: &str) -> Vec<Value> {
    let data: Vec<&str> = response
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .collect();
    let (last, events) = data.split_last().expect("SSE response has events");
    assert_eq!(*last, "[DONE]", "{response}");
    events.iter().map(|data| json_body(data)).collect()
}

fn streamed_content(chunks: &[Value]) -> String {
    chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect()
}

fn finish_reason(chunks: &[Value]) -> Option<&str> {
    chunks
        .iter()
        .find_map(|chunk| chunk["choices"][0]["finish_reason"].as_str())
}

fn tool_deltas(chunks: &[Value]) -> Vec<&Value> {
    chunks.iter().filter_map(|chunk| chunk["choices"][0]["delta"]["tool_calls"].get(0)).collect()
}

fn joined_arguments(deltas: &[&Value]) -> String {
    deltas.iter().map(|delta| delta["function"]["arguments"].as_str().unwrap()).collect()
}

fn assert_note_arguments(arguments: &str) {
    let parsed: Value = serde_json::from_str(arguments).expect("arguments are JSON");
    let object = parsed.as_object().expect("arguments are an object");
    assert_eq!(object.len(), 2, "{arguments}");
    assert_eq!(
        object.get("path").and_then(Value::as_str),
        Some("note.txt"),
        "{arguments}"
    );
    assert_eq!(object.get("offset").and_then(Value::as_u64), Some(1), "{arguments}");
}

fn assert_call_shape(call: &Value) {
    assert_eq!(call["type"], "function", "{call}");
    assert_eq!(call["function"]["name"], "read", "{call}");
    let call_id = call["id"].as_str().expect("tool call id");
    assert!(call_id.starts_with("call_chatcmpl-"), "{call_id}");
    assert!(call_id.ends_with("_0"), "{call_id}");
    let arguments = call["function"]["arguments"]
        .as_str()
        .expect("arguments string");
    assert_note_arguments(arguments);
}

fn replay_chat_body(call_id: &str, name: &str, arguments: &str) -> String {
    json!({
        "model": "inkling-2-mini-mock",
        "messages": [
            {"role": "user", "content": "read note.txt"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments}
                }]
            },
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": "note body"
            }
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file",
                "parameters": {"type": "object"}
            }
        }]
    })
    .to_string()
}

fn assert_tool_call_round_trip(kind: ModelKind, fragments: &[&str]) {
    let chunks = parsed_chunks(kind, fragments);
    assert!(
        chunks.iter().any(|chunk| matches!(chunk, GenChunk::ToolCall(_))),
        "parser produced no tool call: {chunks:?}"
    );
    let server = start_family_server(kind, chunks);

    let (status, _, response) = exchange(
        server.addr,
        "POST",
        "/v1/chat/completions",
        &chat_body(r#","stream":true"#),
    );
    assert_eq!(status, 200, "{response}");
    let events = sse_chunks(&response);
    assert_eq!(streamed_content(&events), "", "{response}");
    assert_eq!(finish_reason(&events), Some("tool_calls"), "{response}");
    let deltas = tool_deltas(&events);
    let mut call = deltas[0].clone();
    if kind == ModelKind::Qwen4_35BA3B {
        assert_eq!(call["function"]["arguments"], "");
        assert!(deltas.len() > 2);
    }
    call["function"]["arguments"] = Value::String(joined_arguments(&deltas));
    assert_call_shape(&call);

    let (status, _, body) = exchange(
        server.addr,
        "POST",
        "/v1/chat/completions",
        &chat_body(""),
    );
    assert_eq!(status, 200, "{body}");
    let reply = json_body(&body);
    let message = &reply["choices"][0]["message"];
    assert_eq!(message["content"], Value::Null, "{reply}");
    let calls = message["tool_calls"].as_array().expect("tool_calls array");
    assert_eq!(calls.len(), 1, "{reply}");
    assert_call_shape(&calls[0]);
    assert_eq!(reply["choices"][0]["finish_reason"], "tool_calls", "{reply}");

    let call = &calls[0];
    let call_id = call["id"].as_str().expect("tool call id");
    let name = call["function"]["name"].as_str().expect("tool name");
    let arguments = call["function"]["arguments"]
        .as_str()
        .expect("tool arguments");
    let follow_up = replay_chat_body(call_id, name, arguments);
    let (status, _, body) = exchange(server.addr, "POST", "/v1/chat/completions", &follow_up);
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        json_body(&body)["choices"][0]["finish_reason"],
        "tool_calls",
        "{body}"
    );
}

fn assert_visible_text_stops(kind: ModelKind, fragments: &[&str], expected: &str) {
    let chunks = parsed_chunks(kind, fragments);
    assert!(
        chunks.iter().all(|chunk| matches!(chunk, GenChunk::Content(_))),
        "{chunks:?}"
    );
    let server = start_family_server(kind, chunks);

    let (status, _, response) = exchange(
        server.addr,
        "POST",
        "/v1/chat/completions",
        &chat_body(r#","stream":true"#),
    );
    assert_eq!(status, 200, "{response}");
    let events = sse_chunks(&response);
    assert_eq!(streamed_content(&events), expected, "{response}");
    assert_eq!(finish_reason(&events), Some("stop"), "{response}");
    assert!(
        events
            .iter()
            .all(|event| event["choices"][0]["delta"]["tool_calls"].is_null()),
        "{response}"
    );

    let (status, _, body) = exchange(
        server.addr,
        "POST",
        "/v1/chat/completions",
        &chat_body(""),
    );
    assert_eq!(status, 200, "{body}");
    let reply = json_body(&body);
    let message = &reply["choices"][0]["message"];
    assert_eq!(message["content"], expected, "{reply}");
    assert!(message.get("tool_calls").is_none(), "{reply}");
    assert_eq!(reply["choices"][0]["finish_reason"], "stop", "{reply}");
}

#[test]
fn qwen_fragmented_tool_call_round_trips_through_streaming_and_non_streaming() {
    assert_tool_call_round_trip(ModelKind::Qwen4_35BA3B, QWEN_TOOL_CALL_FRAGMENTS);
}

#[test]
fn qwen_write_sse_arrives_before_tool_close_and_keeps_typed_arguments_and_indexes() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = mpsc::channel();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let context = ReplyContext { id: "test", model: "qwen-mock", created: 1 };
        stream_chat(&mut stream, &context, false, Arc::new(AtomicBool::new(false)), &rx);
    });
    let mut socket = BufReader::new(TcpStream::connect(addr).unwrap());
    socket.get_ref().set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let mut read_frame = || loop {
        let mut line = String::new();
        assert_ne!(socket.read_line(&mut line).unwrap(), 0, "premature EOF");
        if let Some(data) = line.strip_prefix("data: ") {
            break data.trim_end().to_owned();
        }
    };
    let mut parser = QwenStreamParser::new();
    let mut send = |fragment: &str| {
        for chunk in parser.feed(fragment).into_iter().filter_map(chat_event_chunk) {
            tx.send(JobEvent::Chunk(chunk)).unwrap();
        }
    };
    send("<think>plan</think><tool_call>\n<function=write>\r\n");
    let _opening = read_frame();
    let reasoning = json_body(&read_frame());
    assert_eq!(reasoning["choices"][0]["delta"]["reasoning_content"], "plan");
    let begin = json_body(&read_frame());
    assert_eq!(tool_deltas(std::slice::from_ref(&begin))[0], &json!({
        "index": 0, "id": "call_test_0", "type": "function",
        "function": {"name": "write", "arguments": ""}
    }));
    let mut events = vec![begin, json_body(&read_frame())];
    send("<parameter=content>\nlet s = \"ação 😀\";\r");
    events.push(json_body(&read_frame()));
    let value = "\\path\t\u{1}\r\nλ\n";
    for _ in 0..256 {
        let mut fragment = value.to_owned();
        fragment.push(' ');
        send(&fragment);
        let frame = json_body(&read_frame());
        let deltas = tool_deltas(std::slice::from_ref(&frame));
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0]["index"], 0);
        assert!(deltas[0].get("id").is_none());
        assert!(deltas[0]["function"].get("name").is_none());
        events.push(frame);
    }
    send("\r\n</param");
    send(concat!("eter>\n<parameter=offset>\n-2.5e2\n</parameter>\n",
                 "<parameter=enabled>\ntrue\n</parameter>\n",
                 "<parameter=options>\n{\"a\":[1,null]}\n</parameter>\n",
                 "<parameter=quoted>\n\"literal\"\n</parameter>\n",
                 "<parameter=path>\nnotes.txt\n</parameter>\n</function>\n"));
    events.push(json_body(&read_frame()));
    assert!(!joined_arguments(&tool_deltas(&events)).ends_with('}'));
    send("</tool_call><tool_call>\n<function=edit>\n</function>\n</tool_call>");
    tx.send(JobEvent::Done(crate::backend::GenStats {
        prompt_tokens: 0, prefilled_tokens: 0, completion_tokens: 0,
        prefill_ms: 0.0, decode_ms: 0.0, finish_reason: "stop",
    })).unwrap();
    loop {
        let frame = read_frame();
        if frame == "[DONE]" { break; }
        events.push(json_body(&frame));
    }
    server.join().unwrap();
    let deltas = tool_deltas(&events);
    let (first, second) = deltas.split_at(deltas.iter().position(|d| d["index"] == 1).unwrap());
    assert_eq!(first.last().unwrap()["function"]["arguments"], "}");
    let expected_content = format!("let s = \"ação 😀\";\r{}", format!("{value} ").repeat(256));
    assert_eq!(json_body(&joined_arguments(first)), json!({
        "content": expected_content, "offset": -250.0, "enabled": true,
        "options": {"a": [1, null]}, "quoted": "literal", "path": "notes.txt",
    }));
    assert_eq!(second[0]["id"], "call_test_1");
    assert_eq!(second[0]["function"]["name"], "edit");
    assert_eq!(joined_arguments(second), "{}");
    assert_eq!(finish_reason(&events), Some("tool_calls"));
}

#[test]
fn qwen_malformed_tool_sse_falls_back_or_aborts_without_committing_partial_arguments() {
    for (raw, partial_arguments) in [
        ("<tool_call>\n{\"name\":\"write\"}</tool_call>", None),
        ("<tool_call>\n<function=write>", None),
        ("<tool_call>\n<function=write>\n<parameter=content>\nabc", Some(serde_json::json!({"content": "abc"}))),
        ("<tool_call>\n<function=write>\n<parameter=content>\nabc</tool_call>", Some(serde_json::json!({"content": "abc"}))),
        ("<tool_call>\n<function=write>\n<parameter=content>\nabc\n</function>\n</tool_call>", Some(serde_json::json!({"content": "abc\n</function>"}))),
        ("<tool_call>\n<function=write>\n<parameter=limit\n</function>\n</tool_call>", Some(serde_json::json!({}))),
    ] {
        let chunks = parsed_chunks(ModelKind::Qwen4_35BA3B, &[raw]);
        let server = start_family_server(ModelKind::Qwen4_35BA3B, chunks);
        let (status, _, response) = exchange(server.addr, "POST", "/v1/chat/completions", &chat_body(r#","stream":true"#));
        assert_eq!(status, 200);
        let events = sse_chunks(&response);
        assert_eq!(streamed_content(&events), raw);
        if let Some(partial_arguments) = partial_arguments {
            assert_eq!(events.last().unwrap()["error"]["code"], "incomplete_tool_call");
            assert_eq!(finish_reason(&events), None);
            assert_eq!(json_body(&joined_arguments(&tool_deltas(&events))), partial_arguments);
        } else {
            assert_eq!(tool_deltas(&events), [] as [&Value; 0]);
            assert_eq!(finish_reason(&events), Some("stop"));
        }
        let (status, _, response) = exchange(server.addr, "POST", "/v1/chat/completions", &chat_body(""));
        assert_eq!(status, 200);
        let reply = json_body(&response);
        assert_eq!(reply["choices"][0]["message"]["content"], raw);
        assert!(reply["choices"][0]["message"].get("tool_calls").is_none());
    }
}

#[test]
fn inkling_fragmented_tool_call_round_trips_through_streaming_and_non_streaming() {
    assert_tool_call_round_trip(ModelKind::Inkling2Mini, INKLING_TOOL_CALL_FRAGMENTS);
}

#[test]
fn qwen_visible_text_stops_without_tool_calls() {
    assert_visible_text_stops(
        ModelKind::Qwen4_35BA3B,
        QWEN_VISIBLE_TEXT_FRAGMENTS,
        "Hello from Qwen.",
    );
}

#[test]
fn inkling_visible_text_stops_without_tool_calls() {
    assert_visible_text_stops(
        ModelKind::Inkling2Mini,
        INKLING_VISIBLE_TEXT_FRAGMENTS,
        "Hello from Inkling.",
    );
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
    assert_eq!(models["data"][0]["context_length"], 4096);
    assert_eq!(models["data"][0]["max_model_len"], 4096);

    let (status, _, body) = exchange(
        server.addr,
        "GET",
        "/v1/models/inkling-2-mini-mock",
        "",
    );
    assert_eq!(status, 200);
    let model = json_body(&body);
    assert_eq!(model["id"], "inkling-2-mini-mock");
    assert_eq!(model["context_length"], 4096);
    assert_eq!(model["max_model_len"], 4096);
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
fn served_model_name_overrides_health_models_and_generation_contracts() {
    const SERVED: &str = "local-ai-model";
    let server = start_mock_server_serving(crate::backend::MockBackend::new(), SERVED);

    let (status, _, body) = exchange(server.addr, "GET", "/health", "");
    assert_eq!(status, 200);
    assert_eq!(json_body(&body)["model"], SERVED);

    let (status, _, body) = exchange(server.addr, "GET", "/v1/models", "");
    assert_eq!(status, 200);
    assert_eq!(json_body(&body)["data"][0]["id"], SERVED);

    let (status, _, body) = exchange(server.addr, "GET", &format!("/v1/models/{SERVED}"), "");
    assert_eq!(status, 200);
    assert_eq!(json_body(&body)["id"], SERVED);
    let (status, _, _) = exchange(server.addr, "GET", "/v1/models/inkling-2-mini-mock", "");
    assert_eq!(status, 404);

    let body = format!(r#"{{"model":"{SERVED}","messages":[{{"role":"user","content":"hi"}}]}}"#);
    let (status, _, reply) = exchange(server.addr, "POST", "/v1/chat/completions", &body);
    assert_eq!(status, 200, "{reply}");
    assert_eq!(json_body(&reply)["model"], SERVED);

    let body = format!(r#"{{"model":"{SERVED}","stream":true,"messages":[{{"role":"user","content":"hi"}}]}}"#);
    let (status, _, reply) = exchange(server.addr, "POST", "/v1/chat/completions", &body);
    assert_eq!(status, 200, "{reply}");
    let chunks = sse_chunks(&reply);
    let first = chunks.first().expect("SSE response has events");
    assert_eq!(first["model"], SERVED, "{reply}");
    assert!(chunks.iter().all(|chunk| chunk["model"] == SERVED), "{reply}");

    let body = r#"{"model":"inkling-2-mini-mock","messages":[{"role":"user","content":"hi"}]}"#;
    let (status, _, reply) = exchange(server.addr, "POST", "/v1/chat/completions", body);
    assert_eq!(status, 404, "{reply}");
    let error = &json_body(&reply)["error"];
    assert_eq!(error["code"], "model_not_found");
    assert!(
        error["message"].as_str().is_some_and(|message| message.contains(SERVED)),
        "{reply}"
    );
}

#[test]
fn prefix_reuse_is_loopback_by_default_and_opt_in_elsewhere() {
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
    let mut opts = super::ServeOpts {
        model: "mock".into(), host: "0.0.0.0".into(), port: 0, ctx: 4096,
        default_effort: "none".into(), strict_eval: false, announce_port: false,
        allow_prefix_reuse: false, served_model_name: None,
    };
    let loopback = IpAddr::V4(Ipv4Addr::LOCALHOST);
    let loopback_v6 = IpAddr::V6(Ipv6Addr::LOCALHOST);
    let wildcard = IpAddr::V4(Ipv4Addr::UNSPECIFIED);

    for bound in [loopback, loopback_v6] {
        let mut mock = crate::backend::MockBackend::new();
        assert!(super::apply_prefix_reuse(&mut mock, bound, &opts), "{bound}");
        assert!(mock.local_prefix_reuse, "{bound}");
    }

    let mut mock = crate::backend::MockBackend::new();
    assert!(!super::apply_prefix_reuse(&mut mock, wildcard, &opts));
    assert!(!mock.local_prefix_reuse);

    opts.allow_prefix_reuse = true;
    let mut mock = crate::backend::MockBackend::new();
    assert!(super::apply_prefix_reuse(&mut mock, wildcard, &opts));
    assert!(mock.local_prefix_reuse);
}

#[test]
fn unknown_model_returns_not_found_in_both_generation_routes() {
    let server = start_server(Vec::new());
    for (path, body) in [
        ("/v1/chat/completions", r#"{"model":"not-loaded","messages":[{"role":"user","content":"hello"}]}"#),
        ("/v1/completions", r#"{"model":"not-loaded","prompt":"hello"}"#),
    ] {
        let (status, _, body) = exchange(server.addr, "POST", path, body);
        assert_eq!(status, 404, "{path}: {body}");
        let error = &json_body(&body)["error"];
        assert_eq!(error["code"], "model_not_found");
        assert_eq!(error["type"], "not_found_error");
    }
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
    assert_eq!(status, 404);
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
#[allow(clippy::float_cmp)]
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

fn weather_tool_json() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Fetch weather",
            "parameters": {
                "type": "object",
                "properties": { "city": { "type": "string" } },
                "required": ["city"],
                "additionalProperties": false
            }
        }
    }])
}

#[test]
fn response_format_wires_constraints_and_reasoning_flag() {
    use crate::backend::ConstraintSpec;

    let backend = crate::backend::MockBackend::new().with_model_kind(ModelKind::Qwen4_35BA3B);
    let recorded = Arc::clone(&backend.last_constraint);
    let server = start_mock_server(backend);
    let send = |body: Value| {
        exchange(server.addr, "POST", "/v1/chat/completions", &body.to_string())
    };
    let take_last = || recorded.lock().expect("mock constraint lock").take();

    // {"type": "text"} stays unconstrained.
    let (status, _, reply) = send(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {"type": "text"},
        "reasoning_effort": "none"
    }));
    assert_eq!(status, 200, "{reply}");
    let seen = take_last().expect("mock recorded");
    assert_eq!(seen.constraint, None);
    assert!(!seen.in_thinking);

    // {"type": "json_object"} wires JsonObject; literal user <think> must not set in_thinking.
    let (status, _, reply) = send(json!({
        "messages": [{"role": "user", "content": "hi <think>"}],
        "response_format": {"type": "json_object"},
        "reasoning_effort": "none"
    }));
    assert_eq!(status, 200, "{reply}");
    let seen = take_last().expect("mock recorded");
    assert_eq!(seen.constraint, Some(ConstraintSpec::JsonObject));
    assert!(!seen.in_thinking);

    // Qwen4 with reasoning_effort="low" opens <think>, so in_thinking=true.
    let (status, _, reply) = send(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {"type": "json_object"},
        "reasoning_effort": "low"
    }));
    assert_eq!(status, 200, "{reply}");
    let seen = take_last().expect("mock recorded");
    assert_eq!(seen.constraint, Some(ConstraintSpec::JsonObject));
    assert!(seen.in_thinking);

    // Valid json_schema (strict=true and omitted strict/name) wires JsonSchema.
    let schema = json!({
        "type": "object",
        "properties": { "answer": { "type": "integer" } },
        "required": ["answer"],
        "additionalProperties": false
    });
    let (status, _, reply) = send(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": { "name": "reply_schema", "schema": schema, "strict": true }
        },
        "reasoning_effort": "none"
    }));
    assert_eq!(status, 200, "{reply}");
    assert_eq!(
        take_last().expect("mock recorded").constraint,
        Some(ConstraintSpec::JsonSchema {
            name: Some("reply_schema".to_owned()),
            schema: schema.clone(),
            strict: true,
        })
    );

    let (status, _, reply) = send(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": { "type": "json_schema", "json_schema": { "schema": schema } },
        "reasoning_effort": "none"
    }));
    assert_eq!(status, 200, "{reply}");
    assert_eq!(
        take_last().expect("mock recorded").constraint,
        Some(ConstraintSpec::JsonSchema { name: None, schema, strict: false })
    );
}

#[test]
fn tool_choice_wires_constraints_and_respects_reasoning_flag() {
    use crate::backend::ConstraintSpec;

    let backend = crate::backend::MockBackend::new().with_model_kind(ModelKind::Qwen4_35BA3B);
    let recorded = Arc::clone(&backend.last_constraint);
    let server = start_mock_server(backend);
    let send = |body: Value| {
        exchange(server.addr, "POST", "/v1/chat/completions", &body.to_string())
    };
    let take_last = || recorded.lock().expect("mock constraint lock").take();

    // tool_choice "auto" and "none" remain unconstrained.
    for choice in ["auto", "none"] {
        let (status, _, reply) = send(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": weather_tool_json(),
            "tool_choice": choice,
            "reasoning_effort": "none"
        }));
        assert_eq!(status, 200, "{choice}: {reply}");
        assert_eq!(take_last().expect("mock recorded").constraint, None);
    }

    // tool_choice "auto" may coexist with response_format json_object.
    let (status, _, reply) = send(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "tools": weather_tool_json(),
        "tool_choice": "auto",
        "response_format": {"type": "json_object"},
        "reasoning_effort": "none"
    }));
    assert_eq!(status, 200, "{reply}");
    assert_eq!(take_last().expect("mock recorded").constraint, Some(ConstraintSpec::JsonObject));

    // tool_choice "required" with tools wires ToolCall { forced_name: None } (even with text format).
    let (status, _, reply) = send(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "tools": weather_tool_json(),
        "tool_choice": "required",
        "response_format": {"type": "text"},
        "reasoning_effort": "low"
    }));
    assert_eq!(status, 200, "{reply}");
    let seen = take_last().expect("mock recorded");
    assert!(matches!(seen.constraint, Some(ConstraintSpec::ToolCall { ref forced_name, .. }) if forced_name.is_none()));
    assert!(seen.in_thinking);

    // Named tool_choice wires ToolCall { forced_name: Some("get_weather") }.
    let (status, _, reply) = send(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "tools": weather_tool_json(),
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        "reasoning_effort": "none"
    }));
    assert_eq!(status, 200, "{reply}");
    let seen = take_last().expect("mock recorded");
    assert!(matches!(
        seen.constraint,
        Some(ConstraintSpec::ToolCall { ref forced_name, ref tools })
            if forced_name.as_deref() == Some("get_weather") && tools.len() == 1
    ));
}

#[test]
fn invalid_constraints_return_400_before_touching_backend() {
    let backend = crate::backend::MockBackend::new().with_model_kind(ModelKind::Qwen4_35BA3B);
    let recorded = Arc::clone(&backend.last_constraint);
    let server = start_mock_server(backend);

    let cases = vec![
        ("unsupported response_format type", json!({
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "xml"}
        })),
        ("non-object response_format", json!({
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": "json_object"
        })),
        ("missing json_schema.schema", json!({
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "x"}}
        })),
        ("non-boolean strict", json!({
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object"}, "strict": "yes"}}
        })),
        ("unsupported schema keyword", json!({
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "string", "pattern": "^a+$"}}}
        })),
        ("external $ref", json!({
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_schema", "json_schema": {"schema": {"$ref": "https://example.com/s.json"}}}
        })),
        ("cyclic $ref", json!({
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_schema", "json_schema": {"schema": {"$defs": {"n": {"$ref": "#/$defs/n"}}, "$ref": "#/$defs/n"}}}
        })),
        ("tool_choice required without tools", json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tool_choice": "required"
        })),
        ("tool_choice named unknown tool", json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": weather_tool_json(),
            "tool_choice": {"type": "function", "function": {"name": "missing"}}
        })),
        ("tool_choice named with unsupported param keyword", json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "bad_tool",
                    "parameters": {"type": "object", "properties": {"x": {"type": "integer", "minimum": 0}}}
                }
            }],
            "tool_choice": {"type": "function", "function": {"name": "bad_tool"}}
        })),
        ("required tool_choice plus json_object conflict", json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": weather_tool_json(),
            "tool_choice": "required",
            "response_format": {"type": "json_object"}
        })),
        ("named tool_choice plus json_schema conflict", json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": weather_tool_json(),
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}
        })),
    ];

    for (label, body) in cases {
        let (status, _, reply) = exchange(server.addr, "POST", "/v1/chat/completions", &body.to_string());
        assert_eq!(status, 400, "{label}: {reply}");
        assert_eq!(json_body(&reply)["error"]["code"], "invalid_request", "{label}: {reply}");
        assert!(
            recorded.lock().expect("mock constraint lock").is_none(),
            "{label}: invalid request must fail before enqueueing backend work"
        );
    }
}

#[test]
fn stop_sequences_are_rejected_with_constraints_for_streaming_and_collected_replies() {
    let backend = crate::backend::MockBackend::new().with_model_kind(ModelKind::Qwen4_35BA3B);
    let recorded = Arc::clone(&backend.last_constraint);
    let server = start_mock_server(backend);
    let schema = json!({
        "type": "object",
        "properties": { "answer": { "type": "integer" } },
        "required": ["answer"],
        "additionalProperties": false
    });
    let cases = vec![
        ("json_object", json!({
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_object"},
            "stop": ["}"]
        })),
        ("json_schema", json!({
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}},
            "stop": ["}"]
        })),
        ("tool_required", json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": weather_tool_json(),
            "tool_choice": "required",
            "stop": ["\n"]
        })),
        ("tool_named", json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": weather_tool_json(),
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            "stop": ["{\"city\""]
        })),
    ];

    for stream in [false, true] {
        for (label, mut body) in cases.clone() {
            body["stream"] = json!(stream);
            let (status, _, reply) = exchange(
                server.addr,
                "POST",
                "/v1/chat/completions",
                &body.to_string(),
            );
            assert_eq!(status, 400, "stream={stream} {label}: {reply}");
            assert_eq!(
                json_body(&reply)["error"]["code"], "invalid_request",
                "stream={stream} {label}: {reply}"
            );
            assert!(
                reply.contains("stop sequences cannot be combined"),
                "stream={stream} {label}: {reply}"
            );
            assert!(
                recorded.lock().expect("mock constraint lock").is_none(),
                "stream={stream} {label}: rejected request must not reach the backend"
            );
        }
    }
}

#[test]
fn stop_validation_keeps_empty_stop_and_unconstrained_stop_working() {
    use crate::backend::ConstraintSpec;

    let backend = crate::backend::MockBackend::new().with_model_kind(ModelKind::Qwen4_35BA3B);
    let recorded = Arc::clone(&backend.last_constraint);
    let server = start_mock_server(backend);
    let send = |body: Value| {
        exchange(server.addr, "POST", "/v1/chat/completions", &body.to_string())
    };

    let (status, _, reply) = send(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {"type": "json_object"},
        "stop": [],
        "reasoning_effort": "none"
    }));
    assert_eq!(status, 200, "{reply}");
    assert_eq!(
        recorded.lock().expect("mock constraint lock").take().map(|seen| seen.constraint),
        Some(Some(ConstraintSpec::JsonObject))
    );

    let (status, _, reply) = send(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "stop": ["}"],
        "reasoning_effort": "none"
    }));
    assert_eq!(status, 200, "{reply}");
    assert_eq!(
        recorded.lock().expect("mock constraint lock").take().map(|seen| seen.constraint),
        Some(None)
    );
}

#[test]
fn validation_helpers_parse_response_format_tool_choice_and_conflicts() {
    use super::validation::{
        parse_response_format, parse_tool_choice, resolve_request_constraint, ParsedToolChoice,
    };
    use crate::backend::ConstraintSpec;

    assert_eq!(parse_tool_choice(None).unwrap(), ParsedToolChoice::Auto);
    assert_eq!(parse_tool_choice(Some(&json!("auto"))).unwrap(), ParsedToolChoice::Auto);
    assert_eq!(parse_tool_choice(Some(&json!("none"))).unwrap(), ParsedToolChoice::None);
    assert_eq!(parse_tool_choice(Some(&json!("required"))).unwrap(), ParsedToolChoice::Required);
    assert_eq!(
        parse_tool_choice(Some(&json!({"type": "function", "function": {"name": "read"}}))).unwrap(),
        ParsedToolChoice::Named("read".to_owned())
    );
    assert!(parse_tool_choice(Some(&json!({"type": "other", "function": {"name": "read"}}))).is_err());
    assert!(parse_tool_choice(Some(&json!({"type": "function", "function": {"name": "  "}}))).is_err());

    assert_eq!(parse_response_format(None).unwrap(), None);
    assert_eq!(parse_response_format(Some(&json!({"type": "text"}))).unwrap(), None);
    assert_eq!(
        parse_response_format(Some(&json!({"type": "json_object"}))).unwrap(),
        Some(ConstraintSpec::JsonObject)
    );
    assert!(parse_response_format(Some(&json!({"type": "json_schema", "json_schema": {"name": " ", "schema": {}}}))).is_err());

    assert!(resolve_request_constraint(&[], &ParsedToolChoice::Required, None).is_err());
    assert!(resolve_request_constraint(
        &[],
        &ParsedToolChoice::Required,
        Some(ConstraintSpec::JsonObject),
    )
    .is_err());
}
