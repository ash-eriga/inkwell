use std::io::ErrorKind;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use serde_json::{json, Value};
use crate::backend::{GenChunk, GenStats};
use crate::chat_template::{ToolCall, ToolProgress};
use super::{REQ_SEQ, PEER_POLL_INTERVAL};
use super::admission::JobEvent;
use super::http::{write_json, error_payload, write_sse_headers};
use super::sse::{SseStream, ReplyContext, ChatDelta, ChatUsageChunk};
use super::routes::{HttpError, respond_error};
use super::types::usage_obj;
use super::validation::format_tool_call_json;

/// Seconds since the epoch, reported as `created`.
pub(super) fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// A unique completion id.
pub(super) fn next_id(prefix: &str) -> String {
    let n = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{}-{n}", unix_secs())
}

/// One request summary line, shared by both completion routes.
pub(super) fn log_stats(route: &str, stats: &GenStats) {
    eprintln!(
        "{route} prompt={} ({:.1} tok/s) gen={} ({:.1} tok/s) finish={} cached_prompt_tokens={}",
        stats.prefilled_tokens,
        stats.prefill_tps(),
        stats.completion_tokens,
        stats.decode_tps(),
        stats.finish_reason,
        stats.prompt_tokens - stats.prefilled_tokens
    );
}

/// What one bounded wait on a job's event channel produced.
#[derive(Debug)]
pub(super) enum JobPoll {
    /// The worker reported something.
    Event(JobEvent),
    /// Nothing yet, and the client is still there.
    Idle,
    /// The client hung up, or the worker stopped without a final event.
    Closed,
}

/// Wait up to [`PEER_POLL_INTERVAL`] for an event, probing the client on
/// silence. A client that hung up sets `cancel`, which is what stops a long
/// prefill: no SSE write happens there that could fail instead.
pub(super) fn poll_job_event(
    rx: &mpsc::Receiver<JobEvent>,
    stream: &TcpStream,
    cancel: &AtomicBool,
) -> JobPoll {
    match rx.recv_timeout(PEER_POLL_INTERVAL) {
        Ok(event) => JobPoll::Event(event),
        Err(mpsc::RecvTimeoutError::Timeout) => {
            if peer_hung_up(stream) {
                cancel.store(true, Ordering::Relaxed);
                JobPoll::Closed
            } else {
                JobPoll::Idle
            }
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => JobPoll::Closed,
    }
}

/// How a streaming route keeps an otherwise silent SSE connection alive.
#[derive(Debug, Clone, Copy)]
pub(super) enum KeepaliveKind {
    /// SSE comment (`: keepalive\n\n`), ignored by compliant SSE parsers.
    Comment,
    /// Anthropic `ping` event (`event: ping\ndata: {"type":"ping"}\n\n`).
    AnthropicPing,
}

/// Outcome of waiting for the next worker event on a streaming reply.
#[derive(Debug)]
pub(super) enum StreamEventWait {
    /// The worker sent an event.
    Event(JobEvent),
    /// The client hung up or the worker closed before a terminal event.
    Closed,
    /// Writing a keepalive failed; `cancel` is already set and the socket is dead.
    WriteFailed,
}

/// Next event of a streaming reply, emitting keepalives during silent waits
/// (prefill, buffered tool calls, or suppressed chunks).
pub(super) fn wait_job_event(
    rx: &mpsc::Receiver<JobEvent>,
    stream: &mut TcpStream,
    sse: &mut SseStream,
    keepalive: KeepaliveKind,
) -> StreamEventWait {
    loop {
        if sse.keepalive_due() {
            let ok = match keepalive {
                KeepaliveKind::Comment => sse.keepalive(stream),
                KeepaliveKind::AnthropicPing => sse.ping(stream),
            };
            if !ok {
                return StreamEventWait::WriteFailed;
            }
        }
        match poll_job_event(rx, stream, &sse.cancel) {
            JobPoll::Event(event) => return StreamEventWait::Event(event),
            JobPoll::Idle => {}
            JobPoll::Closed => return StreamEventWait::Closed,
        }
    }
}

/// End an SSE stream with an error payload and the terminal `[DONE]` sentinel.
fn emit_stream_error(sse: &mut SseStream, stream: &mut TcpStream, status: u16, code: &str, message: &str) {
    let _ = sse.event(stream, &error_payload(status, code, message));
    // A terminal error still ends the stream explicitly: every other exit
    // writes `[DONE]`, and a client reading to the sentinel would otherwise hang.
    let _ = sse.done(stream);
}

/// Stream one chat completion as `chat.completion.chunk` events.
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "one flag: whether the client asked for a trailing usage chunk"
)]
pub(super) fn stream_chat(
    stream: &mut TcpStream,
    context: &ReplyContext<'_>,
    include_usage: bool,
    cancel: Arc<AtomicBool>,
    rx: &mpsc::Receiver<JobEvent>,
) {
    if write_sse_headers(stream).is_err() {
        cancel.store(true, Ordering::Relaxed);
        return;
    }
    let mut sse = SseStream::new(cancel);
    if !sse.event(stream, &context.chat_chunk(ChatDelta::opening(), None)) {
        return;
    }
    let mut streamed_tool_calls = 0usize;
    let mut tool_in_progress = false;
    loop {
        let event = match wait_job_event(rx, stream, &mut sse, KeepaliveKind::Comment) {
            StreamEventWait::Event(event) => event,
            StreamEventWait::WriteFailed => return,
            StreamEventWait::Closed => break,
        };
        match event {
            JobEvent::Chunk(chunk) => {
                // Match by reference so the delta can borrow the chunk's text.
                let delta = match &chunk {
                    GenChunk::Prefilled { .. } => continue,
                    GenChunk::Content(text) => ChatDelta::content(text),
                    GenChunk::Reasoning(text) => ChatDelta::reasoning(text),
                    GenChunk::ToolProgress(ToolProgress::Begin(name)) => {
                        tool_in_progress = true;
                        ChatDelta::tool_call(json!({
                            "index": streamed_tool_calls,
                            "id": format!("call_{}_{streamed_tool_calls}", context.id),
                            "type": "function",
                            "function": { "name": name, "arguments": "" },
                        }))
                    }
                    GenChunk::ToolProgress(ToolProgress::Arguments(fragment)) => {
                        ChatDelta::tool_arguments(streamed_tool_calls, fragment)
                    }
                    GenChunk::ToolProgress(ToolProgress::Abort(closing)) => {
                        let delta = ChatDelta::tool_arguments(streamed_tool_calls, closing);
                        if sse.event(stream, &context.chat_chunk(delta, None)) {
                            // OpenAI SSE has no retraction. Fail the turn rather than
                            // let a client execute a provisional call.
                            emit_stream_error(&mut sse, stream, 500, "incomplete_tool_call", "generated tool call did not complete");
                        }
                        sse.cancel.store(true, Ordering::Relaxed);
                        return;
                    }
                    GenChunk::ToolCall(call) => {
                        let index = streamed_tool_calls;
                        streamed_tool_calls += 1;
                        if std::mem::take(&mut tool_in_progress) {
                            ChatDelta::tool_arguments(index, "}")
                        } else {
                            ChatDelta::tool_call(format_tool_call_json(context.id, index, call))
                        }
                    }
                };
                if !sse.event(stream, &context.chat_chunk(delta, None)) {
                    return;
                }
            }
            JobEvent::Warmed(_) => {}
            JobEvent::Done(stats) => {
                let finish = if streamed_tool_calls > 0 && stats.finish_reason == "stop" {
                    "tool_calls"
                } else {
                    stats.finish_reason
                };
                if !sse.event(stream, &context.chat_chunk(ChatDelta::default(), Some(finish))) {
                    return;
                }
                if include_usage {
                    let usage = ChatUsageChunk {
                        id: context.id,
                        object: "chat.completion.chunk",
                        created: context.created,
                        model: context.model,
                        choices: [],
                        usage: usage_obj(&stats),
                    };
                    if !sse.event(stream, &usage) {
                        return;
                    }
                }
                let _ = sse.done(stream);
                log_stats("POST /v1/chat/completions stream=true", &stats);
                return;
            }
            JobEvent::Err { status, code, message } => {
                emit_stream_error(&mut sse, stream, status, code, &message);
                return;
            }
        }
    }
    // The worker dropped its sender without a final event (shutdown, or a job
    // cancelled mid-reply). Ending a 200 stream silently leaves the client
    // waiting for tokens that will never come.
    emit_stream_error(&mut sse, stream, 503, "service_unavailable", "engine stopped before the reply completed");
}

/// A non-streaming reply, drained from the worker's events.
#[derive(Debug)]
pub(super) struct CollectedReply {
    pub(super) content: String,
    pub(super) reasoning: String,
    /// Reasoning pieces received, roughly one per reasoning token.
    pub(super) reasoning_chunks: usize,
    pub(super) tool_calls: Vec<ToolCall>,
    pub(super) stats: GenStats,
}

/// One non-blocking peek at the peer's read side.
///
/// `Ok(0)` means the client shut down its write side: it is gone and will never
/// read the reply. The blocking mode is restored immediately, because the
/// descriptor is shared with the response writes on this thread.
pub(super) fn peer_hung_up(peer: &TcpStream) -> bool {
    if peer.set_nonblocking(true).is_err() {
        return false;
    }
    let mut probe = [0u8; 1];
    let hung_up = match peer.peek(&mut probe) {
        Ok(0) => true,
        Ok(_) => false,
        Err(error) => !matches!(error.kind(), ErrorKind::WouldBlock),
    };
    let _ = peer.set_nonblocking(false);
    hung_up
}

/// Collect a non-streaming reply, polling for client disconnects.
///
/// The channel is read in short slices so a client that hangs up cancels
/// generation instead of leaving the engine decoding a reply nobody will read.
/// The disconnect probe runs on a wall clock rather than on a receive timeout: a
/// fast token stream returns from `recv_timeout` immediately every time, so
/// checking only the timeout arm never probed at all.
pub(super) fn collect_reply(
    rx: &mpsc::Receiver<JobEvent>,
    peer: Option<&TcpStream>,
    cancel: &AtomicBool,
) -> Result<CollectedReply, HttpError> {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut reasoning_chunks = 0usize;
    let mut tool_calls = Vec::new();
    let mut checked = false;
    let mut last_check = Instant::now();
    loop {
        if !checked && last_check.elapsed() >= PEER_POLL_INTERVAL {
            last_check = Instant::now();
            // The engine notices the flag within one decode step and returns a
            // normal truncated reply, so keep draining rather than bailing out.
            if peer.is_some_and(peer_hung_up) {
                cancel.store(true, Ordering::Relaxed);
                checked = true;
            }
        }
        match rx.recv_timeout(PEER_POLL_INTERVAL) {
            Ok(JobEvent::Chunk(GenChunk::Content(text))) => content.push_str(&text),
            Ok(JobEvent::Chunk(GenChunk::Reasoning(text))) => {
                reasoning.push_str(&text);
                reasoning_chunks += 1;
            }
            Ok(JobEvent::Chunk(GenChunk::ToolCall(call))) => tool_calls.push(call),
            Ok(
                JobEvent::Chunk(GenChunk::ToolProgress(_) | GenChunk::Prefilled { .. })
                | JobEvent::Warmed(_),
            )
            | Err(mpsc::RecvTimeoutError::Timeout) => {}
            Ok(JobEvent::Done(stats)) => {
                return Ok(CollectedReply {
                    content,
                    reasoning,
                    reasoning_chunks,
                    tool_calls,
                    stats,
                })
            }
            Ok(JobEvent::Err { status, code, message }) => return Err((status, code, message)),
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    Err((
        503,
        "service_unavailable",
        "engine stopped before completion".to_owned(),
    ))
}

/// Answer one non-streaming chat completion.
pub(super) fn finish_chat(
    stream: &mut TcpStream,
    context: &ReplyContext<'_>,
    cancel: &AtomicBool,
    rx: &mpsc::Receiver<JobEvent>,
) -> Result<(), String> {
    let reply = match collect_reply(rx, Some(stream), cancel) {
        Ok(reply) => reply,
        Err(error) => return respond_error(stream, &error),
    };
    let has_tool_calls = !reply.tool_calls.is_empty();
    let message_content = if has_tool_calls && reply.content.is_empty() {
        Value::Null
    } else {
        Value::String(reply.content)
    };
    let mut message = json!({ "role": "assistant", "content": message_content });
    if !reply.reasoning.is_empty() {
        message["reasoning_content"] = Value::String(reply.reasoning);
    }
    if has_tool_calls {
        message["tool_calls"] = Value::Array(
            reply
                .tool_calls
                .iter()
                .enumerate()
                .map(|(index, call)| format_tool_call_json(context.id, index, call))
                .collect(),
        );
    }
    let finish_reason = if has_tool_calls && reply.stats.finish_reason == "stop" {
        "tool_calls"
    } else {
        reply.stats.finish_reason
    };
    log_stats("POST /v1/chat/completions stream=false", &reply.stats);
    write_json(
        stream,
        200,
        &json!({
            "id": context.id,
            "object": "chat.completion",
            "created": context.created,
            "model": context.model,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }],
            "usage": usage_obj(&reply.stats),
        }),
    )
}

/// Stream one raw completion as `text_completion` events.
pub(super) fn stream_completion(
    stream: &mut TcpStream,
    context: &ReplyContext<'_>,
    cancel: Arc<AtomicBool>,
    rx: &mpsc::Receiver<JobEvent>,
) {
    if write_sse_headers(stream).is_err() {
        cancel.store(true, Ordering::Relaxed);
        return;
    }
    let mut sse = SseStream::new(cancel);
    loop {
        let event = match wait_job_event(rx, stream, &mut sse, KeepaliveKind::Comment) {
            StreamEventWait::Event(event) => event,
            StreamEventWait::WriteFailed => return,
            StreamEventWait::Closed => break,
        };
        match event {
            JobEvent::Chunk(GenChunk::Content(text)) => {
                if !sse.event(stream, &context.completion_chunk(&text, None)) {
                    return;
                }
            }
            JobEvent::Chunk(
                GenChunk::Reasoning(_) | GenChunk::ToolCall(_) | GenChunk::ToolProgress(_)
                | GenChunk::Prefilled { .. },
            )
            | JobEvent::Warmed(_) => {}
            JobEvent::Done(stats) => {
                let _ = sse.event(stream, &context.completion_chunk("", Some(stats.finish_reason)));
                let _ = sse.done(stream);
                log_stats("POST /v1/completions stream=true", &stats);
                return;
            }
            JobEvent::Err { status, code, message } => {
                let _ = sse.event(stream, &error_payload(status, code, &message));
                let _ = sse.done(stream);
                return;
            }
        }
    }
    let _ = sse.event(
        stream,
        &error_payload(
            503,
            "service_unavailable",
            "engine stopped before the reply completed",
        ),
    );
    let _ = sse.done(stream);
}

/// Answer one non-streaming raw completion.
pub(super) fn finish_completion(
    stream: &mut TcpStream,
    context: &ReplyContext<'_>,
    cancel: &AtomicBool,
    rx: &mpsc::Receiver<JobEvent>,
) -> Result<(), String> {
    let reply = match collect_reply(rx, Some(stream), cancel) {
        Ok(reply) => reply,
        Err(error) => return respond_error(stream, &error),
    };
    log_stats("POST /v1/completions stream=false", &reply.stats);
    write_json(
        stream,
        200,
        &json!({
            "id": context.id,
            "object": "text_completion",
            "created": context.created,
            "model": context.model,
            "choices": [{
                "index": 0,
                "text": reply.content,
                "finish_reason": reply.stats.finish_reason,
            }],
            "usage": usage_obj(&reply.stats),
        }),
    )
}
