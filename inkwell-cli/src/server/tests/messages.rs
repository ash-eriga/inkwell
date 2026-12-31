use serde_json::{json, Value};

use inkwell_core::ModelKind;

use super::{
    event_names, exchange, json_body, named_events, parsed_chunks, start_configured_server,
    start_family_server, start_server,
};
use crate::backend::{GenChunk, MockBackend};
use crate::chat_template::{ToolCall, ToolProgress};

const PATH: &str = "/v1/messages";
const COUNT_PATH: &str = "/v1/messages/count_tokens";

fn call() -> GenChunk {
    GenChunk::ToolCall(ToolCall {
        id: String::new(),
        name: "read".to_owned(),
        arguments: r#"{"path":"a.txt"}"#.to_owned(),
    })
}

fn agent_request() -> Value {
    json!({
        "model": "inkling-2-mini-mock",
        "max_tokens": 64,
        "system": [{"type": "text", "text": "be terse", "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": "read a.txt"}],
        "tools": [{"name": "read", "description": "Read a file", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "auto"},
        "thinking": {"type": "enabled", "budget_tokens": 4000},
        "metadata": {"user_id": "u"},
    })
}

fn joined_deltas(events: &[(String, Value)], index: usize, field: &str) -> String {
    events
        .iter()
        .filter(|(name, _)| name == "content_block_delta")
        .filter(|(_, event)| event["index"].as_u64() == u64::try_from(index).ok())
        .filter_map(|(_, event)| event["delta"][field].as_str())
        .collect()
}

#[test]
fn non_streaming_message_round_trips_a_tool_call() {
    let server = start_server(vec![
        GenChunk::Reasoning("plan".to_owned()),
        GenChunk::Content("checking".to_owned()),
        call(),
    ]);
    let mut request = agent_request();
    let (status, _, body) = exchange(server.addr, "POST", PATH, &request.to_string());
    assert_eq!(status, 200, "{body}");
    let message = json_body(&body);
    assert_eq!(message["type"], "message");
    assert_eq!(message["role"], "assistant");
    assert_eq!(message["stop_reason"], "tool_use");
    assert_eq!(message["stop_sequence"], Value::Null);
    let content = &message["content"];
    assert_eq!(content[0]["type"], "thinking");
    assert_eq!(content[0]["thinking"], "plan");
    assert_eq!(content[1], json!({"type": "text", "text": "checking"}));
    assert_eq!(content[2]["type"], "tool_use");
    assert_eq!(content[2]["input"], json!({"path": "a.txt"}));
    assert_eq!(message["usage"]["output_tokens"], 3);
    assert_eq!(message["usage"]["cache_read_input_tokens"], 0);

    let (status, _, counted) = exchange(server.addr, "POST", COUNT_PATH, &request.to_string());
    assert_eq!(status, 200, "{counted}");
    assert_eq!(json_body(&counted), json!({"input_tokens": message["usage"]["input_tokens"]}));

    let messages = request["messages"].as_array_mut().unwrap();
    messages.push(json!({"role": "assistant", "content": content}));
    messages.push(json!({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": content[2]["id"], "content": "note body"},
        {"type": "text", "text": "summarize"},
    ]}));
    let (status, _, body) = exchange(server.addr, "POST", PATH, &request.to_string());
    assert_eq!(status, 200, "{body}");
}

#[test]
fn streaming_message_frames_thinking_text_and_both_tool_call_forms() {
    let server = start_server(vec![
        GenChunk::Reasoning("pl".to_owned()),
        GenChunk::Reasoning("an".to_owned()),
        GenChunk::Content("checking".to_owned()),
        GenChunk::ToolProgress(ToolProgress::Begin("read".to_owned())),
        GenChunk::ToolProgress(ToolProgress::Arguments(r#"{"path":"a.txt""#.to_owned())),
        call(),
        call(),
    ]);
    let mut request = agent_request();
    request["stream"] = json!(true);
    let (status, head, body) = exchange(server.addr, "POST", PATH, &request.to_string());
    assert_eq!(status, 200, "{body}");
    assert!(head.contains("text/event-stream"), "{head}");
    let mut events = named_events(&body);
    // A stalled test machine may legitimately earn a keepalive.
    events.retain(|(name, _)| name != "ping");
    assert_eq!(event_names(&events), [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]);
    let usage = &events[0].1["message"]["usage"];
    assert!(usage["input_tokens"].as_u64().unwrap() > 0);
    assert_eq!(usage["cache_read_input_tokens"], 0);
    assert_eq!(usage["cache_creation_input_tokens"], 0);
    assert_eq!(usage["output_tokens"], 0);
    assert_eq!(joined_deltas(&events, 0, "thinking"), "plan");
    assert_eq!(joined_deltas(&events, 1, "text"), "checking");
    for index in [2, 3] {
        let arguments = joined_deltas(&events, index, "partial_json");
        assert_eq!(json_body(&arguments), json!({"path": "a.txt"}));
    }
    let ids: Vec<&Value> = events
        .iter()
        .filter(|(_, event)| event["content_block"]["type"] == "tool_use")
        .map(|(_, event)| &event["content_block"]["id"])
        .collect();
    assert_eq!(ids.len(), 2);
    assert_ne!(ids[0], ids[1]);
    let delta = &events[events.len() - 2].1;
    assert_eq!(delta["delta"]["stop_reason"], "tool_use");
    assert_eq!(delta["usage"]["output_tokens"], 7);
}

#[test]
fn cached_prompt_tokens_are_split_out_of_input_tokens() {
    let server = start_family_server(ModelKind::Qwen4_35BA3B, Vec::new());
    let system = "Be terse. ".repeat(64);
    let warm = json!({"messages": [{"role": "system", "content": system}]});
    let (status, _, body) = exchange(server.addr, "POST", "/v1/prefix/warm", &warm.to_string());
    assert_eq!(status, 200, "{body}");
    let checkpoint = json_body(&body)["checkpoint_tokens"].as_u64().unwrap();
    assert!(checkpoint > 0);
    let request = json!({
        "max_tokens": 8, "system": system, "messages": [{"role": "user", "content": "hi"}],
    });
    let (_, _, counted) = exchange(server.addr, "POST", COUNT_PATH, &request.to_string());
    let total = json_body(&counted)["input_tokens"].as_u64().unwrap();
    let (status, _, body) = exchange(server.addr, "POST", PATH, &request.to_string());
    assert_eq!(status, 200, "{body}");
    let usage = &json_body(&body)["usage"];
    assert_eq!(usage["cache_read_input_tokens"], checkpoint);
    assert_eq!(usage["input_tokens"], total - checkpoint);
}

#[test]
fn stop_reasons_follow_the_anthropic_vocabulary() {
    let server = start_server(Vec::new());
    for (field, value, reason, sequence) in [
        ("max_tokens", json!(1), "max_tokens", Value::Null),
        ("stop_sequences", json!(["zzz", "prompt"]), "stop_sequence", json!("prompt")),
        ("stop_sequences", json!([]), "end_turn", Value::Null),
    ] {
        let mut request = json!({"max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]});
        request[field] = value;
        let (status, _, body) = exchange(server.addr, "POST", PATH, &request.to_string());
        assert_eq!(status, 200, "{body}");
        let message = json_body(&body);
        assert_eq!(message["stop_reason"], reason, "{body}");
        assert_eq!(message["stop_sequence"], sequence, "{body}");

        request["stream"] = json!(true);
        let (_, _, body) = exchange(server.addr, "POST", PATH, &request.to_string());
        let events = named_events(&body);
        let (_, delta) = events.iter().find(|(name, _)| name == "message_delta").unwrap();
        assert_eq!(delta["delta"]["stop_reason"], reason, "{body}");
        assert_eq!(delta["delta"]["stop_sequence"], sequence, "{body}");
    }
}

#[cfg(unix)]
#[test]
fn a_blocked_prefill_is_kept_alive_with_pings() {
    let mut backend = MockBackend::new();
    backend.before_reply = Some(|_| std::thread::sleep(std::time::Duration::from_millis(900)));
    let server = super::start_mock_server(backend);
    let request = r#"{"max_tokens":8,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    let (status, _, body) = exchange(server.addr, "POST", PATH, request);
    assert_eq!(status, 200, "{body}");
    let events = named_events(&body);
    let names = event_names(&events);
    let start = names.iter().position(|name| *name == "message_start").unwrap();
    assert!(start >= 2, "expected pings before message_start: {names:?}");
    assert!(names[..start].iter().all(|name| *name == "ping"), "{names:?}");
    assert_eq!(names.last(), Some(&"message_stop"));
}

#[test]
fn an_unfinished_tool_call_ends_the_stream_with_an_error() {
    let raw = "<tool_call>\n<function=write>\n<parameter=content>\nabc";
    let chunks = parsed_chunks(ModelKind::Qwen4_35BA3B, &[raw]);
    let server = start_family_server(ModelKind::Qwen4_35BA3B, chunks);
    let request = r#"{"max_tokens":8,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    let (status, _, body) = exchange(server.addr, "POST", PATH, request);
    assert_eq!(status, 200, "{body}");
    let events = named_events(&body);
    let (name, last) = events.last().unwrap();
    assert_eq!(name, "error");
    assert_eq!(last["error"]["type"], "api_error");
    assert!(!event_names(&events).contains(&"message_stop"));
}

#[test]
fn errors_use_the_anthropic_envelope() {
    let server = start_server(Vec::new());
    for (field, value, status, kind) in [
        ("max_tokens", Value::Null, 400, "invalid_request_error"),
        ("max_tokens", json!(0), 400, "invalid_request_error"),
        ("messages", json!([]), 400, "invalid_request_error"),
        ("tool_choice", json!({"type": "any"}), 400, "invalid_request_error"),
        ("tool_choice", json!({"type": "tool", "name": "read"}), 400, "invalid_request_error"),
        ("tools", json!([{"type": "web_search_20250305", "name": "web_search"}]), 400,
         "invalid_request_error"),
        ("model", json!("claude-sonnet-4-5"), 404, "not_found_error"),
    ] {
        let mut request = agent_request();
        request[field] = value;
        let (actual, _, body) = exchange(server.addr, "POST", PATH, &request.to_string());
        assert_eq!(actual, status, "{field}: {body}");
        let error = json_body(&body);
        assert_eq!(error["type"], "error", "{body}");
        assert_eq!(error["error"]["type"], kind, "{body}");
        assert!(error["error"]["message"].as_str().is_some_and(|m| !m.is_empty()), "{body}");
    }
    // The mock encodes one token per byte, so this overflows its window.
    let mut request = agent_request();
    request["messages"][0]["content"] = json!("x".repeat(5_000));
    let (status, _, body) = exchange(server.addr, "POST", PATH, &request.to_string());
    assert_eq!(status, 400, "{body}");
    assert!(body.contains("prompt is too long"), "{body}");
}

#[test]
fn accept_any_model_routes_client_aliases_to_the_local_model() {
    let server = start_configured_server(MockBackend::new(), |info| info.accept_any_model = true);
    for (path, body) in [
        (PATH, json!({"max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]})),
        (COUNT_PATH, json!({"messages": [{"role": "user", "content": "hi"}]})),
        ("/v1/responses", json!({"input": "hi"})),
        ("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "hi"}]})),
        ("/v1/completions", json!({"prompt": "hi"})),
    ] {
        let mut request = body;
        request["model"] = json!("claude-sonnet-4-5");
        let (status, _, body) = exchange(server.addr, "POST", path, &request.to_string());
        assert_eq!(status, 200, "{path}: {body}");
    }
}
