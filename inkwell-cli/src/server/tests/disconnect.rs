//! A client that leaves during prefill must cancel it (`10WH-02`).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use inkwell_core::ModelKind;
use crate::backend::{Backend, EngineError, GenChunk, GenParams, GenStats, SharedEncoder};
use crate::chat_template::{PromptPart, PromptPartKind, ToolCall};
use super::super::admission::{
    dispatch_job, submit_job, InferJob, JobEvent, PromptInput, ServerInfo,
};
use super::super::messages::stream_messages;
use super::super::metrics::{RouteLabel, ServerMetrics};
use super::super::responses::stream_responses;
use super::super::sse::ReplyContext;
use super::super::streaming::{stream_chat, stream_completion};
use super::{event_names, exchange, finish_reason, named_events, sse_chunks, start_mock_server};

/// Whether `flag` is set before `timeout` elapses.
fn set_within(flag: &AtomicBool, timeout: Duration) -> bool {
    let start = Instant::now();
    while !flag.load(Ordering::Relaxed) {
        if start.elapsed() >= timeout {
            return false;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    true
}

struct CountingBackend {
    encode_calls: Arc<AtomicUsize>,
    generate_calls: Arc<AtomicUsize>,
    cancel_on_encode: Option<Arc<AtomicBool>>,
    gate: Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>,
}

impl CountingBackend {
    fn new() -> Self {
        Self {
            encode_calls: Arc::new(AtomicUsize::new(0)),
            generate_calls: Arc::new(AtomicUsize::new(0)),
            cancel_on_encode: None,
            gate: None,
        }
    }
}

impl Backend for CountingBackend {
    fn model_id(&self) -> &'static str {
        "counting-mock"
    }

    fn max_ctx(&self) -> usize {
        4096
    }

    fn model_kind(&self) -> ModelKind {
        ModelKind::Qwen4_35BA3B
    }

    fn encode(&self, text: &str, _special: bool) -> Result<Vec<u32>, EngineError> {
        self.encode_calls.fetch_add(1, Ordering::Relaxed);
        if let Some(cancel) = &self.cancel_on_encode {
            cancel.store(true, Ordering::Relaxed);
        }
        Ok(text.bytes().map(u32::from).collect())
    }

    fn shared_encoder(&self) -> SharedEncoder {
        SharedEncoder::new(|text, _special| Ok(text.bytes().map(u32::from).collect()))
    }

    fn eos_id(&self) -> u32 {
        0
    }

    fn token_id(&self, _tok: &str) -> Option<u32> {
        None
    }

    fn generate(
        &mut self,
        prompt: &[u32],
        _params: &GenParams,
        _cancel: &AtomicBool,
        sink: &mut dyn FnMut(GenChunk) -> bool,
    ) -> Result<GenStats, EngineError> {
        self.generate_calls.fetch_add(1, Ordering::Relaxed);
        if let Some((started, release)) = self.gate.take() {
            let _ = started.send(());
            let _ = release.recv_timeout(Duration::from_secs(3));
        }
        let _ = sink(GenChunk::Prefilled {
            prompt_tokens: prompt.len(),
            cached_tokens: 0,
        });
        Ok(GenStats {
            prompt_tokens: prompt.len(),
            prefilled_tokens: prompt.len(),
            completion_tokens: 0,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            finish_reason: "stop",
            stop_sequence: None,
            cancelled: false,
        })
    }
}

fn test_server_info(backend: &dyn Backend, jobs: mpsc::SyncSender<InferJob>) -> ServerInfo {
    ServerInfo {
        model_id: backend.model_id().to_owned(),
        accept_any_model: false,
        max_ctx: backend.max_ctx(),
        default_effort: 0.0,
        prepare: crate::prepared::PrepareContext::from_backend(
            backend,
            crate::prepared::EvalMode::Normal,
        ),
        created: 1,
        encoder: backend.shared_encoder(),
        jobs: Some(jobs),
        active_conns: AtomicU64::new(0),
        prefix_reuse: true,
        priority: Mutex::default(),
        metrics: ServerMetrics::new(),
    }
}

fn prepared_job(cancel: Arc<AtomicBool>, reply: mpsc::Sender<JobEvent>) -> InferJob {
    InferJob {
        prompt: PromptInput::Prepared {
            parts: vec![PromptPart {
                kind: PromptPartKind::Content,
                text: "hello".to_owned(),
            }],
            params: GenParams::default(),
            strict_eval: false,
        },
        route: RouteLabel::ChatCompletions,
        queued_at: Instant::now(),
        cancel,
        reply,
    }
}

#[test]
fn pre_cancelled_prepared_job_never_encodes_or_generates() {
    let mut backend = CountingBackend::new();
    let (tx, rx) = mpsc::sync_channel(4);
    let info = test_server_info(&backend, tx);
    let (reply, events) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(true));
    submit_job(&info, prepared_job(cancel, reply)).unwrap();
    let job = rx.recv().unwrap();
    dispatch_job(&mut backend, &job, &info);

    assert_eq!(backend.encode_calls.load(Ordering::Relaxed), 0);
    assert_eq!(backend.generate_calls.load(Ordering::Relaxed), 0);
    assert_eq!(info.foreground_count(), 0);
    match events.recv().unwrap() {
        JobEvent::Err { status, code, .. } => {
            assert_eq!(status, 503);
            assert_eq!(code, "service_unavailable");
        }
        other => panic!("expected cancelled error, got {other:?}"),
    }
}

#[test]
fn cancellation_during_encode_skips_generate_and_releases_slot() {
    let cancel = Arc::new(AtomicBool::new(false));
    let mut backend = CountingBackend::new();
    backend.cancel_on_encode = Some(Arc::clone(&cancel));
    let (tx, rx) = mpsc::sync_channel(4);
    let info = test_server_info(&backend, tx);
    let (reply, events) = mpsc::channel();
    submit_job(&info, prepared_job(Arc::clone(&cancel), reply)).unwrap();
    let job = rx.recv().unwrap();
    dispatch_job(&mut backend, &job, &info);

    assert_eq!(backend.encode_calls.load(Ordering::Relaxed), 1);
    assert_eq!(backend.generate_calls.load(Ordering::Relaxed), 0);
    assert_eq!(info.foreground_count(), 0);
    match events.recv().unwrap() {
        JobEvent::Err { status, code, .. } => {
            assert_eq!(status, 503);
            assert_eq!(code, "service_unavailable");
        }
        other => panic!("expected cancelled error, got {other:?}"),
    }
}

#[test]
fn ten_cancelled_jobs_behind_a_live_job_skip_engine_and_zero_foreground() {
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let mut backend = CountingBackend::new();
    let encode_calls = Arc::clone(&backend.encode_calls);
    let generate_calls = Arc::clone(&backend.generate_calls);
    backend.gate = Some((started_tx, release_rx));
    let (tx, rx) = mpsc::sync_channel(16);
    let info = Arc::new(test_server_info(&backend, tx));

    let (live_reply, live_events) = mpsc::channel();
    submit_job(&info, prepared_job(Arc::new(AtomicBool::new(false)), live_reply)).unwrap();

    let worker_info = Arc::clone(&info);
    let worker = std::thread::spawn(move || {
        for _ in 0..11 {
            let job = rx.recv_timeout(Duration::from_secs(3)).unwrap();
            dispatch_job(&mut backend, &job, &worker_info);
        }
    });

    started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    let mut cancelled_events = Vec::with_capacity(10);
    for _ in 0..10 {
        let cancel = Arc::new(AtomicBool::new(true));
        let (reply, events) = mpsc::channel();
        submit_job(&info, prepared_job(cancel, reply)).unwrap();
        cancelled_events.push(events);
    }
    release_tx.send(()).unwrap();
    worker.join().unwrap();

    let live_done = live_events
        .into_iter()
        .any(|event| matches!(event, JobEvent::Done(_)));
    assert!(live_done, "live job did not finish with Done");
    for events in cancelled_events {
        match events.recv().unwrap() {
            JobEvent::Err { status, code, .. } => {
                assert_eq!(status, 503);
                assert_eq!(code, "service_unavailable");
            }
            other => panic!("expected cancelled error, got {other:?}"),
        }
    }
    assert_eq!(encode_calls.load(Ordering::Relaxed), 1);
    assert_eq!(generate_calls.load(Ordering::Relaxed), 1);
    assert_eq!(info.foreground_count(), 0);
}

#[test]
fn a_dropped_sse_client_cancels_a_blocked_prefill_on_every_route() {
    static PREFILLING: AtomicBool = AtomicBool::new(false);
    static CANCELLED: AtomicBool = AtomicBool::new(false);
    for (path, body) in [
        ("/v1/chat/completions", r#"{"stream":true,"messages":[{"role":"user","content":"hi"}]}"#),
        ("/v1/completions", r#"{"stream":true,"prompt":"hi"}"#),
        ("/v1/responses", r#"{"stream":true,"input":"hi"}"#),
        ("/v1/messages",
         r#"{"stream":true,"max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#),
    ] {
        PREFILLING.store(false, Ordering::Relaxed);
        CANCELLED.store(false, Ordering::Relaxed);
        let mut backend = crate::backend::MockBackend::new();
        backend.before_reply = Some(|cancel| {
            PREFILLING.store(true, Ordering::Relaxed);
            if set_within(cancel, Duration::from_secs(3)) {
                CANCELLED.store(true, Ordering::Relaxed);
            }
        });
        let server = start_mock_server(backend);
        let mut client = TcpStream::connect(server.addr).unwrap();
        write!(
            client,
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        assert!(set_within(&PREFILLING, Duration::from_secs(2)), "{path}: prefill never started");
        // A connected client must not be mistaken for a dead one.
        std::thread::sleep(Duration::from_millis(150));
        assert!(!CANCELLED.load(Ordering::Relaxed), "{path}: live client was cancelled");
        drop(client);
        assert!(
            set_within(&CANCELLED, Duration::from_millis(500)),
            "{path}: prefill outlived its client"
        );
    }
}

#[derive(Clone, Copy, Debug)]
enum StreamRoute {
    Chat,
    Completions,
    Responses,
    Messages,
}

fn test_stats(prompt_tokens: usize) -> GenStats {
    GenStats {
        prompt_tokens,
        prefilled_tokens: prompt_tokens,
        completion_tokens: 1,
        prefill_ms: 0.0,
        decode_ms: 0.0,
        finish_reason: "stop",
        stop_sequence: None,
        cancelled: false,
    }
}

fn spawn_stream_route(
    route: StreamRoute,
    mut stream: TcpStream,
    cancel: Arc<AtomicBool>,
    rx: mpsc::Receiver<JobEvent>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let context = ReplyContext {
            id: "ka-test",
            model: "mock",
            created: 1,
        };
        match route {
            StreamRoute::Chat => stream_chat(&mut stream, &context, false, cancel, &rx),
            StreamRoute::Completions => stream_completion(&mut stream, &context, cancel, &rx),
            StreamRoute::Responses => stream_responses(&mut stream, &context, cancel, &rx),
            StreamRoute::Messages => stream_messages(&mut stream, &context, cancel, &rx),
        }
    })
}

fn read_sse_body(client: &mut TcpStream) -> String {
    let mut raw = String::new();
    client
        .read_to_string(&mut raw)
        .expect("read streaming response");
    let (_, body) = raw.split_once("\r\n\r\n").expect("HTTP header separator");
    body.to_owned()
}

fn wait_for_marker(client: &TcpStream, marker: &str) {
    let mut reader = BufReader::new(client.try_clone().expect("clone client"));
    let mut line = String::new();
    loop {
        line.clear();
        let read = reader.read_line(&mut line).expect("read SSE line");
        assert_ne!(read, 0, "premature EOF waiting for {marker:?}");
        if line.contains(marker) {
            return;
        }
    }
}

fn wait_for_headers(client: &TcpStream) {
    let mut reader = BufReader::new(client.try_clone().expect("clone client"));
    let mut line = String::new();
    loop {
        line.clear();
        let read = reader.read_line(&mut line).expect("read HTTP header line");
        assert_ne!(read, 0, "premature EOF waiting for headers");
        if line == "\r\n" {
            return;
        }
    }
}

#[test]
fn keepalive_comments_during_slow_prefill_do_not_corrupt_sse() {
    for (path, body) in [
        (
            "/v1/chat/completions",
            r#"{"stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
        ),
        ("/v1/completions", r#"{"stream":true,"prompt":"hi"}"#),
        ("/v1/responses", r#"{"stream":true,"input":"hi"}"#),
    ] {
        let mut backend = crate::backend::MockBackend::new();
        backend.before_reply = Some(|_| std::thread::sleep(Duration::from_millis(600)));
        let server = start_mock_server(backend);
        let (status, head, response) = exchange(server.addr, "POST", path, body);
        assert_eq!(status, 200, "{path}: {response}");
        assert!(head.contains("text/event-stream"), "{path}: {head}");
        let keepalives = response.matches(": keepalive\n\n").count();
        assert!(
            keepalives >= 2,
            "{path}: expected >=2 keepalive comments during slow prefill, got {keepalives}: {response}"
        );
        if path == "/v1/responses" {
            let events = named_events(&response);
            assert_eq!(event_names(&events).last(), Some(&"response.completed"), "{path}");
        } else {
            let chunks = sse_chunks(&response);
            assert_eq!(finish_reason(&chunks), Some("stop"), "{path}: {response}");
        }
    }
}

#[test]
fn keepalive_comments_during_buffered_tool_call_preserve_valid_sse_json() {
    let args = r#"{"path":"dog.svg","content":"<svg/>"}"#;
    for route in [StreamRoute::Chat, StreamRoute::Responses] {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let mut client = TcpStream::connect(addr).expect("connect");
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("read timeout");
        let (stream, _) = listener.accept().expect("accept");
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let server = spawn_stream_route(route, stream, cancel, rx);

        tx.send(JobEvent::Chunk(GenChunk::Prefilled {
            prompt_tokens: 5603,
            cached_tokens: 0,
        }))
        .expect("send prefilled");
        tx.send(JobEvent::Chunk(GenChunk::Reasoning("planning dog SVG".to_owned())))
            .expect("send reasoning");
        // Simulate silent buffering inside a long Inkling write tool-call frame.
        std::thread::sleep(Duration::from_millis(600));
        tx.send(JobEvent::Chunk(GenChunk::ToolCall(ToolCall {
            id: String::new(),
            name: "write".to_owned(),
            arguments: args.to_owned(),
        })))
        .expect("send tool call");
        tx.send(JobEvent::Done(test_stats(5603))).expect("send done");
        drop(tx);

        let body = read_sse_body(&mut client);
        server.join().expect("server thread");

        let (start_marker, end_marker) = match route {
            StreamRoute::Chat => ("\"reasoning_content\"", "\"tool_calls\""),
            StreamRoute::Responses => (
                "response.reasoning_summary_text.delta",
                "response.function_call_arguments.delta",
            ),
            StreamRoute::Completions | StreamRoute::Messages => continue,
        };
        let start = body.find(start_marker).expect("reasoning frame present");
        let end = body.find(end_marker).expect("tool call frame present");
        let gap_keepalives = body[start..end].matches(": keepalive\n\n").count();
        assert!(
            gap_keepalives >= 2,
            "{route:?}: expected >=2 keepalives inside buffered tool call, got {gap_keepalives}: {body}"
        );

        match route {
            StreamRoute::Chat => {
                let chunks = sse_chunks(&body);
                assert_eq!(finish_reason(&chunks), Some("tool_calls"), "{body}");
                let tool = chunks
                    .iter()
                    .find_map(|chunk| chunk["choices"][0]["delta"]["tool_calls"].get(0))
                    .expect("tool call chunk");
                assert_eq!(tool["function"]["name"], "write");
                assert_eq!(tool["function"]["arguments"], args);
            }
            StreamRoute::Responses => {
                let events = named_events(&body);
                assert_eq!(event_names(&events).last(), Some(&"response.completed"));
                let done = events
                    .iter()
                    .find(|(name, ev)| {
                        name == "response.output_item.done" && ev["item"]["type"] == "function_call"
                    })
                    .expect("function_call item done");
                assert_eq!(done.1["item"]["name"], "write");
                assert_eq!(done.1["item"]["arguments"], args);
            }
            StreamRoute::Completions | StreamRoute::Messages => {}
        }
    }
}

#[test]
fn keepalive_comments_fire_during_suppressed_chunk_stream() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("local addr");
    let mut client = TcpStream::connect(addr).expect("connect");
    client
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("read timeout");
    let (stream, _) = listener.accept().expect("accept");
    let (tx, rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let server = spawn_stream_route(StreamRoute::Completions, stream, cancel, rx);

    // Emit suppressed reasoning chunks faster than PEER_POLL_INTERVAL so
    // recv_timeout never times out; keepalives must still fire on wall clock.
    for _ in 0..24 {
        tx.send(JobEvent::Chunk(GenChunk::Reasoning("hidden".to_owned())))
            .expect("send hidden reasoning");
        std::thread::sleep(Duration::from_millis(25));
    }
    tx.send(JobEvent::Chunk(GenChunk::Content("visible".to_owned())))
        .expect("send content");
    tx.send(JobEvent::Done(test_stats(10))).expect("send done");
    drop(tx);

    let body = read_sse_body(&mut client);
    server.join().expect("server thread");
    let keepalives = body.matches(": keepalive\n\n").count();
    assert!(
        keepalives >= 2,
        "expected >=2 keepalives during suppressed chunk stream, got {keepalives}: {body}"
    );
    let chunks = sse_chunks(&body);
    assert_eq!(chunks[0]["choices"][0]["text"], "visible");
    assert_eq!(finish_reason(&chunks), Some("stop"));
}

#[test]
fn keepalive_write_error_cancels_silent_stream_on_every_route() {
    for route in [
        StreamRoute::Chat,
        StreamRoute::Completions,
        StreamRoute::Responses,
        StreamRoute::Messages,
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let client = TcpStream::connect(addr).expect("connect");
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("read timeout");
        let (stream, _) = listener.accept().expect("accept");
        let killer = stream.try_clone().expect("clone server stream");
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let server = spawn_stream_route(route, stream, Arc::clone(&cancel), rx);

        match route {
            StreamRoute::Chat => wait_for_marker(&client, "\"assistant\""),
            StreamRoute::Responses => wait_for_marker(&client, "response.in_progress"),
            StreamRoute::Completions | StreamRoute::Messages => wait_for_headers(&client),
        }
        // Shut down only the server's write half so peer_hung_up stays false
        // and cancellation must come from the keepalive write/flush error.
        killer
            .shutdown(Shutdown::Write)
            .expect("shutdown server write half");
        assert!(
            set_within(&cancel, Duration::from_millis(800)),
            "{route:?}: keepalive write error did not cancel silent stream"
        );
        drop(tx);
        drop(client);
        server.join().expect("server thread");
    }
}

#[test]
fn dropped_client_during_silent_tool_call_buffering_cancels_promptly() {
    for route in [StreamRoute::Chat, StreamRoute::Responses] {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let client = TcpStream::connect(addr).expect("connect");
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("read timeout");
        let (stream, _) = listener.accept().expect("accept");
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let server = spawn_stream_route(route, stream, Arc::clone(&cancel), rx);

        tx.send(JobEvent::Chunk(GenChunk::Prefilled {
            prompt_tokens: 128,
            cached_tokens: 0,
        }))
        .expect("send prefilled");
        tx.send(JobEvent::Chunk(GenChunk::Reasoning("thinking".to_owned())))
            .expect("send reasoning");
        wait_for_marker(&client, "thinking");
        // Drop the peer while the worker is silent (buffering a tool call).
        drop(client);
        assert!(
            set_within(&cancel, Duration::from_millis(500)),
            "{route:?}: silent tool-call buffering outlived dropped client"
        );
        drop(tx);
        server.join().expect("server thread");
    }
}
