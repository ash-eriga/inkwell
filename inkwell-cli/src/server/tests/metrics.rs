use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};
use inkwell_core::ModelKind;
use crate::backend::{GenChunk, MockBackend};
use crate::chat_template::ToolCall;
use crate::server::metrics::{ServerMetrics, LATENCY_US_BOUNDS};
use super::{
    chat_body, exchange, json_body, start_family_server, start_mock_server,
    start_mock_server_serving, start_server, warm_body,
};

const MODEL: &str = "model=\"inkling-2-mini-mock\"";

fn scrape(addr: SocketAddr) -> String {
    let (status, head, body) = exchange(addr, "GET", "/metrics", "");
    assert_eq!(status, 200, "{body}");
    assert!(head.contains("Content-Type: text/plain; version=0.0.4; charset=utf-8"), "{head}");
    body
}

/// The value of the sample whose name and labels are exactly `series`.
fn sample<'a>(text: &'a str, series: &str) -> &'a str {
    text.lines()
        .find_map(|line| line.strip_prefix(series)?.strip_prefix(' '))
        .unwrap_or_else(|| panic!("no sample {series} in:\n{text}"))
}

fn requests(route: &str, finish: &str) -> String {
    format!("inkwell_requests_total{{{MODEL},route=\"{route}\",finish_reason=\"{finish}\"}}")
}

/// Scrape until `series` reads `value`, returning that scrape.
fn wait_for(addr: SocketAddr, series: &str, value: &str) -> String {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let text = scrape(addr);
        if sample(&text, series) == value {
            return text;
        }
        assert!(Instant::now() < deadline, "{series} never reached {value}:\n{text}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Send a chat request and keep the connection open.
fn open_chat(addr: SocketAddr, body: &str) -> TcpStream {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    write!(
        stream,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    stream
}

/// Every sample belongs to a family announced once above it and has a number.
fn assert_valid_exposition(text: &str) {
    assert!(text.ends_with('\n'));
    let mut kinds = HashMap::new();
    let mut helped = None;
    for line in text.lines() {
        if let Some(help) = line.strip_prefix("# HELP ") {
            helped = help.split_whitespace().next();
        } else if let Some(family) = line.strip_prefix("# TYPE ") {
            let (name, kind) = family.split_once(' ').unwrap();
            assert_eq!(helped, Some(name), "{line}");
            assert!(["counter", "gauge", "histogram"].contains(&kind), "{line}");
            assert!(kinds.insert(name, kind).is_none(), "duplicate family: {line}");
        } else {
            let (series, value) = line.rsplit_once(' ').unwrap();
            assert!(value.parse::<f64>().is_ok(), "{line}");
            let name = series.split('{').next().unwrap();
            let histogram = ["_bucket", "_sum", "_count"]
                .iter()
                .filter_map(|suffix| name.strip_suffix(suffix))
                .any(|family| kinds.get(family) == Some(&"histogram"));
            assert!(histogram || kinds.contains_key(name), "undeclared family: {line}");
        }
    }
}

#[test]
fn exposition_is_valid_and_counts_one_chat_completion_exactly() {
    let server = start_mock_server_serving(MockBackend::new(), r#"we"ird\name"#);
    let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
    let (status, _, reply) = exchange(server.addr, "POST", "/v1/chat/completions", body);
    assert_eq!(status, 200, "{reply}");
    let usage = &json_body(&reply)["usage"];

    let text = scrape(server.addr);
    assert_valid_exposition(&text);
    let model = r#"model="we\"ird\\name""#;
    assert_eq!(
        sample(&text, &format!(r#"inkwell_requests_total{{{model},route="chat_completions",finish_reason="stop"}}"#)),
        "1"
    );
    for (name, value) in [
        ("inkwell_prompt_tokens_total", usage["prompt_tokens"].to_string()),
        ("inkwell_prompt_tokens_cached_total", "0".to_owned()),
        ("inkwell_completion_tokens_total", usage["completion_tokens"].to_string()),
        ("inkwell_time_to_first_token_seconds_count", "1".to_owned()),
        ("inkwell_inter_token_latency_seconds_count", "1".to_owned()),
        ("inkwell_request_duration_seconds_count", "1".to_owned()),
        ("inkwell_model_context_tokens", "4096".to_owned()),
    ] {
        assert_eq!(sample(&text, &format!("{name}{{{model}}}")), value, "{name}");
    }
    assert_eq!(sample(&text, &format!("inkwell_up{{{model}}}")), "1");
    assert_eq!(sample(&text, &format!("inkwell_requests_queued{{{model}}}")), "0");
    assert_eq!(sample(&text, &format!("inkwell_request_in_flight{{{model}}}")), "0");
    assert_eq!(
        sample(&text, &format!("inkwell_queue_rejections_total{{{model},reason=\"queue_full\"}}")),
        "0"
    );

    let text = ServerMetrics::new().render_prometheus("a\nb", 1, 0);
    assert_eq!(sample(&text, r#"inkwell_model_context_tokens{model="a\nb"}"#), "1");
}

#[test]
fn outcomes_and_prefix_reuse_are_labelled_by_route() {
    let call = ToolCall { id: String::new(), name: "read".to_owned(), arguments: "{}".to_owned() };
    let server = start_server(vec![GenChunk::ToolCall(call)]);
    let (status, _, _) = exchange(server.addr, "POST", "/v1/chat/completions", &chat_body(""));
    assert_eq!(status, 200);
    let text = scrape(server.addr);
    assert_eq!(sample(&text, &requests("chat_completions", "tool_calls")), "1");
    assert_eq!(sample(&text, &requests("chat_completions", "stop")), "0");

    let server = start_family_server(ModelKind::Qwen4_35BA3B, Vec::new());
    let (status, _, reply) = exchange(server.addr, "POST", "/v1/prefix/warm", &warm_body().to_string());
    assert_eq!(status, 200, "{reply}");
    let checkpoint = json_body(&reply)["checkpoint_tokens"].to_string();
    let (status, _, _) = exchange(server.addr, "POST", "/v1/completions", r#"{"prompt":"hello","max_tokens":1}"#);
    assert_eq!(status, 200);
    let (status, _, _) = exchange(server.addr, "POST", "/tokenize", r#"{"text":"ab"}"#);
    assert_eq!(status, 200);
    let text = scrape(server.addr);
    assert_eq!(sample(&text, &requests("prefix_warm", "stop")), "1");
    assert_eq!(sample(&text, &requests("completions", "length")), "1");
    assert_eq!(sample(&text, &requests("tokenize", "stop")), "1");
    assert_eq!(sample(&text, &format!("inkwell_prefix_checkpoint_tokens{{{MODEL}}}")), checkpoint);
}

#[test]
fn a_client_that_leaves_mid_stream_counts_as_cancelled() {
    let mut backend = MockBackend::with_reply(vec![GenChunk::Content("piece".to_owned()); 1000]);
    backend.chunk_delay = Duration::from_millis(5);
    let server = start_mock_server(backend);
    let mut reader = BufReader::new(open_chat(server.addr, &chat_body(r#","stream":true"#)));
    let mut line = String::new();
    while !line.contains("piece") {
        line.clear();
        assert_ne!(reader.read_line(&mut line).unwrap(), 0, "stream ended early");
    }
    drop(reader);

    let text = wait_for(server.addr, &requests("chat_completions", "cancelled"), "1");
    assert_eq!(sample(&text, &requests("chat_completions", "stop")), "0");
    let tokens = sample(&text, &format!("inkwell_completion_tokens_total{{{MODEL}}}"));
    assert!((1..1000).contains(&tokens.parse::<u64>().unwrap()), "{tokens}");
}

#[cfg(unix)]
#[test]
fn scrapes_do_not_wait_for_a_blocked_worker() {
    let mut backend = MockBackend::new();
    backend.before_reply = Some(|cancel| {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !cancel.load(std::sync::atomic::Ordering::Relaxed) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
    });
    let server = start_mock_server(backend);
    let client = open_chat(server.addr, &chat_body(""));
    let in_flight = format!("inkwell_request_in_flight{{{MODEL}}}");
    wait_for(server.addr, &in_flight, "1");
    let start = Instant::now();
    let text = scrape(server.addr);
    assert!(start.elapsed() < Duration::from_millis(200), "{:?}", start.elapsed());
    assert_eq!(sample(&text, &in_flight), "1");
    assert_eq!(sample(&text, &format!("inkwell_requests_queued{{{MODEL}}}")), "0");

    // Leaving before the first token is a cancellation with no latency sample.
    drop(client);
    wait_for(server.addr, &requests("chat_completions", "cancelled"), "1");
    let text = wait_for(server.addr, &in_flight, "0");
    assert_eq!(sample(&text, &format!("inkwell_request_duration_seconds_count{{{MODEL}}}")), "0");
    assert_eq!(sample(&text, &format!("inkwell_inter_token_latency_seconds_count{{{MODEL}}}")), "0");
}

#[test]
fn histogram_buckets_are_cumulative_and_inf_matches_count() {
    let metrics = ServerMetrics::new();
    // On a bound, just past it, in a later bucket, and beyond every bound.
    for micros in [10_000, 10_001, 2_000_000, 400_000_000] {
        metrics.request_duration_us.observe(micros);
    }
    let text = metrics.render_prometheus("m", 1, 0);
    let name = "inkwell_request_duration_seconds";
    let prefix = format!("{name}_bucket{{");
    let buckets: Vec<u64> = text
        .lines()
        .filter(|line| line.starts_with(&prefix))
        .map(|line| line.rsplit_once(' ').unwrap().1.parse().unwrap())
        .collect();
    assert_eq!(buckets.len(), LATENCY_US_BOUNDS.len() + 1);
    assert!(buckets.is_sorted(), "{buckets:?}");
    for (le, count) in [("0.01", "1"), ("0.025", "2"), ("1", "2"), ("2.5", "3"), ("300", "3"), ("+Inf", "4")] {
        assert_eq!(sample(&text, &format!("{name}_bucket{{model=\"m\",le=\"{le}\"}}")), count, "{le}");
    }
    assert_eq!(sample(&text, &format!("{name}_count{{model=\"m\"}}")), "4");
    assert_eq!(sample(&text, &format!("{name}_sum{{model=\"m\"}}")), "402.020001");
}

#[test]
fn metrics_route_only_accepts_get_and_options() {
    let server = start_server(Vec::new());
    let (status, head, _) = exchange(server.addr, "POST", "/metrics", "");
    assert_eq!(status, 405);
    assert!(head.contains("Allow: GET, OPTIONS"), "{head}");
    let (status, _, body) = exchange(server.addr, "OPTIONS", "/metrics", "");
    assert_eq!(status, 204);
    assert_eq!(body, "");
}
