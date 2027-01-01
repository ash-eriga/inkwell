//! `OpenAI` Responses API (`POST /v1/responses`), the protocol Codex CLI speaks.
//!
//! The server keeps no conversation state: each request carries its whole
//! history, and `previous_response_id` is refused rather than ignored.

mod stream;
mod types;

use std::net::TcpStream;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc;

use crate::prepared::{PreparedRequest, RequestSurface};
use crate::server::admission::{submit_prepared, JobEvent, ServerInfo};
use crate::server::metrics::RouteLabel;
use crate::server::http::write_json;
use crate::server::routes::{invalid_request, prepare_http_error, respond_error, HttpError};
use crate::server::sse::ReplyContext;
use crate::server::streaming::{collect_reply, log_stats, next_id, unix_secs, CollectedReply};
use crate::server::types::{PromptKind, SamplingParams};
use crate::server::validation::{parse_chat_tools, parse_effort_value, validate_model};
pub(super) use stream::stream_responses;
use types::{
    chat_messages, check_tool_choice, finished_response, is_truncated, ItemKind, OutputItem,
    ResponsesRequest,
};

/// A responses request that passed every check and is ready to queue.
struct PreparedResponse {
    request: PreparedRequest,
    stream: bool,
}

/// Parse, validate and render a responses request body.
fn prepare(body: &[u8], info: &ServerInfo) -> Result<PreparedResponse, HttpError> {
    let request: ResponsesRequest = serde_json::from_slice(body)
        .map_err(|e| invalid_request(format!("invalid JSON: {e}")))?;
    if request.previous_response_id.is_some() {
        return Err(invalid_request(
            "previous_response_id is not supported: this server stores no responses; send the full conversation in 'input'",
        ));
    }
    validate_model(request.model.as_deref(), info)
        .map_err(|message| (404, "model_not_found", message))?;
    let effort = request.reasoning.as_ref().and_then(|reasoning| reasoning.effort.as_ref());
    let effort = parse_effort_value(effort, info.default_effort).map_err(invalid_request)?;
    if request.max_output_tokens == Some(0) {
        return Err(invalid_request("max_output_tokens must be at least 1"));
    }
    let sampling = SamplingParams {
        temperature: request.temperature,
        top_p: request.top_p,
        ..SamplingParams::default()
    };
    sampling.validate().map_err(invalid_request)?;
    // Codex never sends a limit, and a default cap would cut long edits short.
    // The backend bounds this by the context left after the prompt.
    let max_tokens = request.max_output_tokens.unwrap_or(info.max_ctx);
    let params = sampling.to_gen(PromptKind::Chat, max_tokens).map_err(invalid_request)?;
    check_tool_choice(request.tool_choice.as_ref()).map_err(invalid_request)?;
    let tools = parse_chat_tools(request.tools.as_ref(), request.tool_choice.as_ref())
        .map_err(invalid_request)?;
    let messages = chat_messages(request.instructions.as_deref(), &request.input)
        .map_err(invalid_request)?;
    let prepared = PreparedRequest::prepare_chat(
        &info.prepare,
        &messages,
        &tools,
        effort,
        &params,
        RequestSurface::ServeResponses,
    )
    .map_err(prepare_http_error)?;
    Ok(PreparedResponse {
        request: prepared,
        stream: request.stream,
    })
}

/// Answer `/v1/responses`.
pub(super) fn handle_responses(
    stream: &mut TcpStream,
    body: &[u8],
    info: &ServerInfo,
) -> Result<(), String> {
    let prepared = match prepare(body, info) {
        Ok(prepared) => prepared,
        Err(error) => return respond_error(stream, &error),
    };
    prepared.request.emit_eval_provenance_if_strict();
    let id = next_id("resp");
    let context = ReplyContext {
        id: &id,
        model: &info.model_id,
        created: unix_secs(),
    };
    let (cancel, rx) = match submit_prepared(info, prepared.request, RouteLabel::Responses) {
        Ok(queued) => queued,
        Err(error) => return respond_error(stream, &error),
    };
    if prepared.stream {
        stream_responses(stream, &context, cancel, &rx);
        Ok(())
    } else {
        finish_response(stream, &context, &cancel, &rx)
    }
}

/// Output items of a complete reply, in the order the stream would emit them.
fn output_items(response_id: &str, reply: CollectedReply) -> Vec<OutputItem> {
    let mut items = Vec::with_capacity(reply.tool_calls.len() + 2);
    if !reply.reasoning.is_empty() {
        items.push(OutputItem { kind: ItemKind::Reasoning, text: reply.reasoning });
    }
    if !reply.content.is_empty() {
        items.push(OutputItem { kind: ItemKind::Message, text: reply.content });
    }
    for call in reply.tool_calls {
        let mut item = OutputItem::function_call(response_id, items.len(), call.id, call.name);
        item.text = call.arguments;
        items.push(item);
    }
    items
}

/// Answer one non-streaming response.
fn finish_response(
    stream: &mut TcpStream,
    context: &ReplyContext<'_>,
    cancel: &AtomicBool,
    rx: &mpsc::Receiver<JobEvent>,
) -> Result<(), String> {
    let reply = match collect_reply(rx, Some(stream), cancel) {
        Ok(reply) => reply,
        Err(error) => return respond_error(stream, &error),
    };
    let stats = reply.stats.clone();
    let reasoning_tokens = reply.reasoning_chunks;
    let items = output_items(context.id, reply);
    let last = items.len().saturating_sub(1);
    let output = items
        .iter()
        .enumerate()
        .map(|(index, item)| {
            let cut = is_truncated(&stats) && index == last;
            item.to_json(context.id, index, if cut { "incomplete" } else { "completed" })
        })
        .collect();
    log_stats("POST /v1/responses stream=false", &stats);
    write_json(
        stream,
        200,
        &finished_response(context, &stats, output, reasoning_tokens),
    )
}
