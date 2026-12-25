//! Anthropic Messages API (`POST /v1/messages` and
//! `POST /v1/messages/count_tokens`), the protocol Claude Code speaks.

mod stream;
mod types;

use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;

use serde_json::{json, Value};

use crate::backend::GenParams;
use crate::prepared::{PreparedRequest, RequestSurface};
use crate::server::admission::{
    await_tokens, submit_job, submit_prepared, InferJob, JobEvent, PromptInput, ServerInfo,
};
use crate::server::http::write_json;
use crate::server::routes::{invalid_request, prepare_http_error, HttpError};
use crate::server::sse::ReplyContext;
use crate::server::streaming::{collect_reply, log_stats, next_id, unix_secs};
use crate::server::types::{PromptKind, SamplingParams};
use crate::server::validation::validate_model;
use crate::server::TOKENIZE_TIMEOUT;
use stream::stream_messages;
use types::{
    chat_messages, input_usage, parse_tools, stop_reason, stop_sequence, thinking_effort,
    tool_use_id, MessagesRequest,
};

/// Anthropic error envelope.
fn error_payload(status: u16, code: &str, message: &str) -> Value {
    let kind = match status {
        404 => "not_found_error",
        400..=413 => "invalid_request_error",
        503 => "overloaded_error",
        _ => "api_error",
    };
    // Claude Code compacts the conversation when it recognizes this wording.
    let message = if code == "context_length_exceeded" {
        format!("prompt is too long: {message}")
    } else {
        message.to_owned()
    };
    json!({ "type": "error", "error": { "type": kind, "message": message } })
}

fn respond_error(stream: &mut TcpStream, error: &HttpError) -> Result<(), String> {
    write_json(stream, error.0, &error_payload(error.0, error.1, &error.2))
}

fn parse(body: &[u8]) -> Result<MessagesRequest, HttpError> {
    serde_json::from_slice(body).map_err(|e| invalid_request(format!("invalid JSON: {e}")))
}

/// Validate and render the prompt side of a request, shared by both routes so a
/// token count always matches what generation would prefill.
fn render(
    request: &MessagesRequest,
    params: &GenParams,
    info: &ServerInfo,
) -> Result<PreparedRequest, HttpError> {
    validate_model(request.model.as_deref(), info)
        .map_err(|message| (404, "model_not_found", message))?;
    let effort = thinking_effort(request.thinking.as_ref(), info.default_effort)
        .map_err(invalid_request)?;
    let tools = parse_tools(request.tools.as_ref(), request.tool_choice.as_ref())
        .map_err(invalid_request)?;
    let messages = chat_messages(request.system.as_ref(), &request.messages)
        .map_err(invalid_request)?;
    PreparedRequest::prepare_chat(
        &info.prepare,
        &messages,
        &tools,
        effort,
        params,
        RequestSurface::ServeMessages,
    )
    .map_err(prepare_http_error)
}

/// Resolve the generation parameters of a `/v1/messages` request.
fn generation_params(request: &MessagesRequest) -> Result<GenParams, HttpError> {
    let max_tokens = match request.max_tokens {
        None => return Err(invalid_request("max_tokens: field required")),
        Some(0) => return Err(invalid_request("max_tokens must be at least 1")),
        Some(max_tokens) => max_tokens,
    };
    let sampling = SamplingParams {
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: request.top_k,
        stop: request.stop_sequences.clone(),
        ..SamplingParams::default()
    };
    sampling.validate().map_err(invalid_request)?;
    sampling
        .to_gen(PromptKind::Chat, max_tokens)
        .map_err(|error| invalid_request(format!("stop_sequences: {error}")))
}

/// Answer `/v1/messages`.
pub(super) fn handle_messages(
    stream: &mut TcpStream,
    body: &[u8],
    info: &ServerInfo,
) -> Result<(), String> {
    let prepared = parse(body).and_then(|request| {
        let params = generation_params(&request)?;
        Ok((render(&request, &params, info)?, request.stream))
    });
    let (prepared, streaming) = match prepared {
        Ok(prepared) => prepared,
        Err(error) => return respond_error(stream, &error),
    };
    prepared.emit_eval_provenance_if_strict();
    let id = next_id("msg");
    let context = ReplyContext {
        id: &id,
        model: &info.model_id,
        created: unix_secs(),
    };
    let (cancel, rx) = match submit_prepared(info, prepared) {
        Ok(queued) => queued,
        Err(error) => return respond_error(stream, &error),
    };
    if streaming {
        stream_messages(stream, &context, cancel, &rx);
        Ok(())
    } else {
        finish_message(stream, &context, &cancel, &rx)
    }
}

/// Answer one non-streaming message.
fn finish_message(
    stream: &mut TcpStream,
    context: &ReplyContext<'_>,
    cancel: &AtomicBool,
    rx: &mpsc::Receiver<JobEvent>,
) -> Result<(), String> {
    let reply = match collect_reply(rx, Some(stream), cancel) {
        Ok(reply) => reply,
        Err(error) => return respond_error(stream, &error),
    };
    let stats = &reply.stats;
    let mut blocks = Vec::with_capacity(reply.tool_calls.len() + 2);
    if !reply.reasoning.is_empty() {
        blocks.push(json!({ "type": "thinking", "thinking": reply.reasoning, "signature": "" }));
    }
    if !reply.content.is_empty() {
        blocks.push(json!({ "type": "text", "text": reply.content }));
    }
    for (index, call) in reply.tool_calls.iter().enumerate() {
        let input: Value = match serde_json::from_str(&call.arguments) {
            Ok(input) => input,
            Err(error) => {
                let message = format!("generated tool arguments are not valid JSON: {error}");
                return respond_error(stream, &(500, "internal_error", message));
            }
        };
        blocks.push(json!({
            "type": "tool_use",
            "id": tool_use_id(context.id, index, &call.id),
            "name": call.name,
            "input": input,
        }));
    }
    let mut usage = input_usage(stats.prompt_tokens, stats.prompt_tokens - stats.prefilled_tokens);
    usage["output_tokens"] = json!(stats.completion_tokens);
    let reason = stop_reason(stats, reply.tool_calls.len());
    log_stats("POST /v1/messages stream=false", stats);
    write_json(
        stream,
        200,
        &json!({
            "id": context.id,
            "type": "message",
            "role": "assistant",
            "model": context.model,
            "content": blocks,
            "stop_reason": reason,
            "stop_sequence": stop_sequence(stats, reason),
            "usage": usage,
        }),
    )
}

/// Answer `/v1/messages/count_tokens`.
pub(super) fn handle_count_tokens(
    stream: &mut TcpStream,
    body: &[u8],
    info: &ServerInfo,
) -> Result<(), String> {
    let prepared = parse(body).and_then(|request| render(&request, &GenParams::default(), info));
    let prepared = match prepared {
        Ok(prepared) => prepared,
        Err(error) => return respond_error(stream, &error),
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let (reply, events) = mpsc::channel();
    let job = InferJob {
        prompt: PromptInput::TokenizeParts(prepared.parts),
        cancel: Arc::clone(&cancel),
        reply,
    };
    match submit_job(info, job).and_then(|()| await_tokens(&events, TOKENIZE_TIMEOUT)) {
        Ok(ids) => write_json(stream, 200, &json!({ "input_tokens": ids.len() })),
        Err(error) => {
            cancel.store(true, Ordering::Relaxed);
            respond_error(stream, &error)
        }
    }
}
