use serde_json::{json, Value};

use inkwell_core::ModelKind;

use super::{event_names, exchange, json_body, named_events, parsed_chunks, start_family_server, start_server};
use crate::backend::GenChunk;
use crate::chat_template::{ToolCall, ToolProgress};

const PATH: &str = "/v1/responses";
const ARGUMENTS: &str = r#"{"path":"a.txt"}"#;

fn call() -> GenChunk {
    GenChunk::ToolCall(ToolCall {
        id: String::new(),
        name: "read".to_owned(),
        arguments: ARGUMENTS.to_owned(),
    })
}

/// Reasoning, text, one incremental call and one atomic call.
fn agent_reply() -> Vec<GenChunk> {
    vec![
        GenChunk::Reasoning("pl".to_owned()),
        GenChunk::Reasoning("an".to_owned()),
        GenChunk::Content("check".to_owned()),
        GenChunk::Content("ing".to_owned()),
        GenChunk::ToolProgress(ToolProgress::Begin("read".to_owned())),
        GenChunk::ToolProgress(ToolProgress::Arguments(r#"{"path":"a.txt""#.to_owned())),
        call(),
        call(),
    ]
}

fn agent_request() -> Value {
    json!({
        "model": "inkling-2-mini-mock",
        "instructions": "be terse",
        "input": [{"type": "message", "role": "user",
                   "content": [{"type": "input_text", "text": "read a.txt"}]}],
        "tools": [
            {"type": "function", "name": "read", "description": "Read a file",
             "parameters": {"type": "object"}, "strict": false},
            {"type": "function", "function": {"name": "write", "parameters": {"type": "object"}}},
        ],
        "tool_choice": "auto",
        "parallel_tool_calls": true,
        "reasoning": {"effort": "low", "summary": "auto"},
        "store": false,
        "metadata": {"k": "v"},
        "previous_response_id": null,
    })
}

#[test]
fn non_streaming_response_round_trips_a_tool_call() {
    let server = start_server(vec![
        GenChunk::Reasoning("plan".to_owned()),
        GenChunk::Content("checking".to_owned()),
        call(),
    ]);
    let mut request = agent_request();
    let (status, _, body) = exchange(server.addr, "POST", PATH, &request.to_string());
    assert_eq!(status, 200, "{body}");
    let response = json_body(&body);
    assert_eq!(response["object"], "response");
    assert_eq!(response["status"], "completed");
    assert_eq!(response["output_text"], "checking");
    let output = response["output"].as_array().unwrap();
    let types: Vec<&str> = output.iter().map(|item| item["type"].as_str().unwrap()).collect();
    assert_eq!(types, ["reasoning", "message", "function_call"]);
    assert_eq!(output[0]["summary"][0]["text"], "plan");
    assert_eq!(output[1]["content"][0]["text"], "checking");
    assert_eq!(output[2]["name"], "read");
    assert_eq!(output[2]["arguments"], ARGUMENTS);
    let usage = &response["usage"];
    assert_eq!(usage["input_tokens_details"]["cached_tokens"], 0);
    assert_eq!(usage["output_tokens"], 3);
    assert_eq!(usage["output_tokens_details"]["reasoning_tokens"], 1);
    assert_eq!(
        usage["total_tokens"].as_u64().unwrap(),
        usage["input_tokens"].as_u64().unwrap() + 3
    );

    let input = request["input"].as_array_mut().unwrap();
    input.extend(output.iter().cloned());
    input.push(json!({
        "type": "function_call_output",
        "call_id": output[2]["call_id"],
        "output": "note body",
    }));
    let (status, _, body) = exchange(server.addr, "POST", PATH, &request.to_string());
    assert_eq!(status, 200, "{body}");
}

#[test]
fn streaming_response_emits_ordered_items_for_both_tool_call_forms() {
    let server = start_server(agent_reply());
    let mut request = agent_request();
    request["stream"] = json!(true);
    let (status, head, body) = exchange(server.addr, "POST", PATH, &request.to_string());
    assert_eq!(status, 200, "{body}");
    assert!(head.contains("text/event-stream"), "{head}");
    let events = named_events(&body);
    assert_eq!(event_names(&events), [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.reasoning_summary_part.added",
        "response.reasoning_summary_text.delta",
        "response.reasoning_summary_text.delta",
        "response.reasoning_summary_text.done",
        "response.reasoning_summary_part.done",
        "response.output_item.done",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_text.delta",
        "response.output_text.delta",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.completed",
    ]);
    for (sequence, (_, event)) in events.iter().enumerate() {
        assert_eq!(event["sequence_number"].as_u64(), u64::try_from(sequence).ok(), "{event}");
    }
    let done: Vec<&Value> = events
        .iter()
        .filter(|(name, _)| name == "response.output_item.done")
        .map(|(_, event)| event)
        .collect();
    for (index, event) in done.iter().enumerate() {
        assert_eq!(event["output_index"].as_u64(), u64::try_from(index).ok(), "{event}");
    }
    assert_eq!(done[0]["item"]["summary"][0]["text"], "plan");
    assert_eq!(done[1]["item"]["content"][0]["text"], "checking");
    assert_eq!(done[2]["item"]["arguments"], ARGUMENTS);
    assert_eq!(done[3]["item"]["arguments"], ARGUMENTS);
    assert_ne!(done[2]["item"]["call_id"], done[3]["item"]["call_id"]);

    let completed = &events.last().unwrap().1["response"];
    assert_eq!(completed["status"], "completed");
    let items: Vec<&Value> = done.iter().map(|event| &event["item"]).collect();
    assert_eq!(completed["output"], json!(items));
    assert_eq!(completed["usage"]["output_tokens_details"]["reasoning_tokens"], 2);
}

#[test]
fn output_limit_reports_an_incomplete_response() {
    let server = start_server(Vec::new());
    let mut request = json!({"input": "hi", "max_output_tokens": 1});
    let (status, _, body) = exchange(server.addr, "POST", PATH, &request.to_string());
    assert_eq!(status, 200, "{body}");
    let response = json_body(&body);
    assert_eq!(response["status"], "incomplete");
    assert_eq!(response["incomplete_details"]["reason"], "max_output_tokens");
    assert_eq!(response["output"][0]["status"], "incomplete");

    request["stream"] = json!(true);
    let (_, _, body) = exchange(server.addr, "POST", PATH, &request.to_string());
    let events = named_events(&body);
    let (name, last) = events.last().unwrap();
    assert_eq!(name, "response.incomplete");
    assert_eq!(last["response"]["incomplete_details"]["reason"], "max_output_tokens");
}

#[test]
fn an_unfinished_tool_call_fails_the_stream() {
    let raw = "<tool_call>\n<function=write>\n<parameter=content>\nabc";
    let chunks = parsed_chunks(ModelKind::Qwen4_35BA3B, &[raw]);
    let server = start_family_server(ModelKind::Qwen4_35BA3B, chunks);
    let request = r#"{"input":"hi","stream":true}"#;
    let (status, _, body) = exchange(server.addr, "POST", PATH, request);
    assert_eq!(status, 200, "{body}");
    let events = named_events(&body);
    let (name, last) = events.last().unwrap();
    assert_eq!(name, "response.failed");
    assert_eq!(last["response"]["error"]["code"], "incomplete_tool_call");
    assert!(!event_names(&events).contains(&"response.function_call_arguments.done"));
}

#[test]
fn unsupported_requests_are_rejected_before_streaming() {
    let server = start_server(Vec::new());
    for (field, value, expected) in [
        ("previous_response_id", json!("resp_1"), "previous_response_id"),
        ("tools", json!([{"type": "web_search_preview"}]), "web_search_preview"),
        ("tools", json!([{"type": "file_search"}]), "file_search"),
        ("tool_choice", json!("required"), "required"),
        ("tool_choice", json!({"type": "function", "name": "read"}), "tool_choice"),
        ("max_output_tokens", json!(0), "max_output_tokens"),
        ("input", json!([]), "input"),
    ] {
        let mut request = json!({"input": "hi", "stream": true});
        request[field] = value;
        let (status, _, body) = exchange(server.addr, "POST", PATH, &request.to_string());
        assert_eq!(status, 400, "{field}: {body}");
        let error = &json_body(&body)["error"];
        assert_eq!(error["type"], "invalid_request_error");
        assert!(error["message"].as_str().unwrap().contains(expected), "{body}");
    }
    let (status, _, _) = exchange(server.addr, "GET", PATH, "");
    assert_eq!(status, 405);
}
