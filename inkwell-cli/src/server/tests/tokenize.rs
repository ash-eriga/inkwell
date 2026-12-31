//! Token counting must not disturb the inference worker (`10WH-21`).

use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use inkwell_core::ModelKind;
use super::super::admission::{
    dispatch_job, submit_job, InferJob, JobEvent, PromptInput, ServerInfo,
};
use super::super::metrics::{RouteLabel, ServerMetrics};
use super::{exchange, handle_conn, json_body, start_mock_server, warm_body};
use crate::backend::{Backend, MockBackend};
use crate::chat_template::{PromptPart, PromptPartKind};

const COUNTING: [(&str, &str); 3] = [
    ("/tokenize", r#"{"text":"hello"}"#),
    ("/v1/tokenize", r#"{"text":"hello","add_special_tokens":true}"#),
    ("/v1/messages/count_tokens", r#"{"messages":[{"role":"user","content":"hello"}]}"#),
];

const GENERATING: [(&str, &str); 4] = [
    ("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"hi"}]}"#),
    ("/v1/completions", r#"{"prompt":"hi"}"#),
    ("/v1/responses", r#"{"input":"hi"}"#),
    ("/v1/messages", r#"{"max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#),
];

fn qwen_mock() -> MockBackend {
    MockBackend::new().with_model_kind(ModelKind::Qwen4_35BA3B)
}

/// Server state over a queue the test drains itself, standing in for a worker
/// that is busy for as long as the test wants.
fn undrained_server(capacity: usize) -> (Arc<ServerInfo>, mpsc::Receiver<InferJob>) {
    let backend = qwen_mock();
    let (jobs, queued) = mpsc::sync_channel(capacity);
    let info = ServerInfo {
        model_id: "mock".to_owned(),
        accept_any_model: false,
        max_ctx: backend.max_ctx(),
        default_effort: 0.0,
        prepare: crate::prepared::PrepareContext::from_backend(
            &backend,
            crate::prepared::EvalMode::Normal,
        ),
        created: 1,
        encoder: backend.shared_encoder(),
        jobs: Some(jobs),
        active_conns: AtomicU64::new(0),
        prefix_reuse: true,
        priority: Mutex::default(),
        metrics: ServerMetrics::new(),
    };
    (Arc::new(info), queued)
}

/// Queue a warm-up, returning its cancel flag and events.
fn submit_warm(info: &ServerInfo) -> (Arc<AtomicBool>, mpsc::Receiver<JobEvent>) {
    let cancel = Arc::new(AtomicBool::new(false));
    let (reply, events) = mpsc::channel();
    submit_job(info, InferJob {
        prompt: PromptInput::Warm(vec![PromptPart {
            kind: PromptPartKind::Content,
            text: "x".repeat(300),
        }]),
        route: RouteLabel::PrefixWarm,
        queued_at: std::time::Instant::now(),
        cancel: Arc::clone(&cancel),
        reply,
    })
    .expect("an idle worker accepts a warm-up");
    (cancel, events)
}

/// Send one request through a real connection thread.
fn request(info: &Arc<ServerInfo>, path: &'static str, body: &'static str) -> JoinHandle<(u16, String)> {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let info = Arc::clone(info);
    std::thread::spawn(move || {
        let server = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            handle_conn(stream, &info).unwrap();
        });
        let (status, _, reply) = exchange(addr, "POST", path, body);
        server.join().unwrap();
        (status, reply)
    })
}

#[test]
fn counting_tokens_bypasses_a_full_queue_and_leaves_the_warmup_alone() {
    // The warm-up fills the queue and nothing drains it, so an answer proves
    // the request never needed the worker.
    let (info, queued) = undrained_server(1);
    let (cancel, events) = submit_warm(&info);
    for (path, body) in COUNTING {
        let (status, reply) = request(&info, path, body).join().unwrap();
        assert_eq!(status, 200, "{path}: {reply}");
        let reply = json_body(&reply);
        let count = reply["tokens"].as_u64().or_else(|| reply["input_tokens"].as_u64());
        assert!(count.is_some_and(|count| count >= 5), "{path}: {reply}");
        assert_eq!(info.foreground_count(), 0, "{path}");
        assert!(!cancel.load(Ordering::Relaxed), "{path} cancelled the warm-up");
    }

    dispatch_job(&mut qwen_mock(), &queued.try_recv().unwrap(), &info);
    assert!(matches!(events.recv().unwrap(), JobEvent::Warmed(_)));
    assert!(queued.try_recv().is_err(), "token counting queued a job");
}

#[test]
fn every_generation_route_cancels_the_warmup_and_balances_the_counters() {
    for (path, body) in GENERATING {
        let (info, queued) = undrained_server(4);
        let mut backend = qwen_mock();
        let (cancel, events) = submit_warm(&info);
        let warm = queued.recv().unwrap();
        assert!(!cancel.load(Ordering::Relaxed));

        let client = request(&info, path, body);
        let generation = queued.recv_timeout(Duration::from_secs(5)).unwrap();
        // Counting takes the admission lock, which orders this thread after
        // the submission that set the cancel flag.
        assert_eq!(info.foreground_count(), 1, "{path}");
        assert!(cancel.load(Ordering::Relaxed), "{path} did not cancel the warm-up");

        dispatch_job(&mut backend, &warm, &info);
        assert!(matches!(events.recv().unwrap(), JobEvent::Err { status: 503, .. }), "{path}");
        dispatch_job(&mut backend, &generation, &info);
        let (status, reply) = client.join().unwrap();
        assert_eq!(status, 200, "{path}: {reply}");
        assert_eq!(info.foreground_count(), 0, "{path}");
        // Only a worker with nothing outstanding accepts another warm-up.
        submit_warm(&info);
    }
}

#[test]
fn a_running_warmup_finishes_and_is_reused_after_tokens_are_counted() {
    let (started, running) = mpsc::channel();
    let release = Arc::new(AtomicBool::new(false));
    let mut backend = qwen_mock();
    backend.on_warm = Some(Arc::new(started));
    backend.warm_release = Some(Arc::clone(&release));
    let server = start_mock_server(backend);
    let addr = server.addr;
    let mut body = warm_body();
    let warm_request = body.to_string();
    let warm = std::thread::spawn(move || exchange(addr, "POST", "/v1/prefix/warm", &warm_request));
    running.recv_timeout(Duration::from_secs(2)).unwrap();
    for (path, request) in COUNTING {
        let (status, _, reply) = exchange(addr, "POST", path, request);
        assert_eq!(status, 200, "{path}: {reply}");
    }
    release.store(true, Ordering::Relaxed);
    let (status, _, warmed) = warm.join().unwrap();
    assert_eq!(status, 200, "{warmed}");
    let checkpoint = json_body(&warmed)["checkpoint_tokens"].as_u64().unwrap();
    assert!(checkpoint > 0);

    body["messages"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({"role": "user", "content": "hello"}));
    let (status, _, reply) = exchange(addr, "POST", "/v1/chat/completions", &body.to_string());
    assert_eq!(status, 200, "{reply}");
    let usage = &json_body(&reply)["usage"];
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], checkpoint);
}
