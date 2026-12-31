//! A client that leaves during prefill must cancel it (`10WH-02`).

use std::io::Write;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use inkwell_core::ModelKind;
use crate::backend::{Backend, EngineError, GenChunk, GenParams, GenStats, SharedEncoder};
use crate::chat_template::{PromptPart, PromptPartKind};
use super::super::admission::{
    dispatch_job, submit_job, InferJob, JobEvent, PromptInput, ServerInfo,
};
use super::super::metrics::{RouteLabel, ServerMetrics};
use super::start_mock_server;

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
