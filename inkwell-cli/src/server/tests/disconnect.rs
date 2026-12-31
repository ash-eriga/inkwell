//! A client that leaves during prefill must cancel it (`10WH-02`).

use std::io::Write;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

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
