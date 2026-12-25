//! Streaming state machine for `/v1/messages`.

use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::backend::{GenChunk, GenStats};
use crate::chat_template::{ToolCall, ToolProgress};
use crate::server::admission::JobEvent;
use crate::server::http::write_sse_headers;
use crate::server::sse::{ReplyContext, SseStream};
use crate::server::streaming::{log_stats, poll_job_event, JobPoll};

use super::error_payload;
use super::types::{input_usage, stop_reason, stop_sequence, tool_use_id};

/// Longest silence before a `ping`, shortened in tests so they need not block
/// a worker for seconds.
const PING_INTERVAL: Duration = Duration::from_millis(if cfg!(test) { 200 } else { 5_000 });

/// Kind of the content block currently open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Block {
    Thinking,
    Text,
    ToolUse,
}

/// One message being streamed. Every method returning `bool` reports whether
/// the stream is still open.
struct MessageStream<'a> {
    stream: &'a mut TcpStream,
    sse: SseStream,
    context: ReplyContext<'a>,
    /// `message_start` was sent.
    started: bool,
    /// Index of the open block, or of the next one.
    index: usize,
    open: Option<Block>,
    tool_calls: usize,
}

impl MessageStream<'_> {
    fn emit(&mut self, name: &str, mut payload: Value) -> bool {
        payload["type"] = json!(name);
        self.sse.named_event(self.stream, name, &payload)
    }

    /// Send `message_start` once; prefill decides the numbers it carries.
    fn start(&mut self, prompt_tokens: usize, cached_tokens: usize) -> bool {
        if std::mem::replace(&mut self.started, true) {
            return true;
        }
        let message = json!({
            "id": self.context.id,
            "type": "message",
            "role": "assistant",
            "model": self.context.model,
            "content": [],
            "stop_reason": null,
            "stop_sequence": null,
            "usage": input_usage(prompt_tokens, cached_tokens),
        });
        self.emit("message_start", json!({ "message": message }))
    }

    /// Close whatever is open and start a block.
    fn open(&mut self, block: Block, content_block: &Value) -> bool {
        if !self.close() {
            return false;
        }
        self.open = Some(block);
        let index = self.index;
        self.emit(
            "content_block_start",
            json!({ "index": index, "content_block": content_block }),
        )
    }

    fn close(&mut self) -> bool {
        if self.open.take().is_none() {
            return true;
        }
        let index = self.index;
        self.index += 1;
        self.emit("content_block_stop", json!({ "index": index }))
    }

    fn delta(&mut self, delta: &Value) -> bool {
        let index = self.index;
        self.emit("content_block_delta", json!({ "index": index, "delta": delta }))
    }

    fn arguments(&mut self, fragment: &str) -> bool {
        self.delta(&json!({ "type": "input_json_delta", "partial_json": fragment }))
    }

    fn open_tool(&mut self, call_id: &str, name: &str) -> bool {
        let id = tool_use_id(self.context.id, self.tool_calls, call_id);
        self.open(
            Block::ToolUse,
            &json!({ "type": "tool_use", "id": id, "name": name, "input": {} }),
        )
    }

    fn chunk(&mut self, chunk: GenChunk) -> bool {
        match chunk {
            GenChunk::Prefilled { prompt_tokens, cached_tokens } => {
                self.start(prompt_tokens, cached_tokens)
            }
            GenChunk::Reasoning(text) => {
                let block = json!({ "type": "thinking", "thinking": "", "signature": "" });
                (self.open == Some(Block::Thinking) || self.open(Block::Thinking, &block))
                    && self.delta(&json!({ "type": "thinking_delta", "thinking": text }))
            }
            // The parser replays a malformed call as text right before aborting
            // it; the abort fails the message, so the replay is dropped.
            GenChunk::Content(_) if self.open == Some(Block::ToolUse) => true,
            GenChunk::Content(text) => {
                let block = json!({ "type": "text", "text": "" });
                (self.open == Some(Block::Text) || self.open(Block::Text, &block))
                    && self.delta(&json!({ "type": "text_delta", "text": text }))
            }
            GenChunk::ToolProgress(ToolProgress::Begin(name)) => self.open_tool("", &name),
            GenChunk::ToolProgress(ToolProgress::Arguments(fragment)) => self.arguments(&fragment),
            GenChunk::ToolProgress(ToolProgress::Abort(_)) => {
                self.fail(500, "incomplete_tool_call", "generated tool call did not complete");
                false
            }
            GenChunk::ToolCall(call) => self.tool_call(&call),
        }
    }

    /// Commit a validated call. Incremental fragments leave out the closing
    /// brace until this point; an atomic call arrives whole.
    fn tool_call(&mut self, call: &ToolCall) -> bool {
        let sent = if self.open == Some(Block::ToolUse) {
            self.arguments("}")
        } else {
            self.open_tool(&call.id, &call.name) && self.arguments(&call.arguments)
        };
        self.tool_calls += 1;
        sent && self.close()
    }

    fn finish(&mut self, stats: &GenStats) {
        if self.open == Some(Block::ToolUse) {
            self.fail(500, "incomplete_tool_call", "generated tool call did not complete");
            return;
        }
        let reason = stop_reason(stats, self.tool_calls);
        let sent = self.start(stats.prompt_tokens, stats.prompt_tokens - stats.prefilled_tokens)
            && self.close()
            && self.emit("message_delta", json!({
                "delta": {
                    "stop_reason": reason,
                    "stop_sequence": stop_sequence(stats, reason),
                },
                "usage": { "output_tokens": stats.completion_tokens },
            }))
            && self.emit("message_stop", json!({}));
        if sent {
            log_stats("POST /v1/messages stream=true", stats);
        }
    }

    /// End the stream with an `error` event and stop generating.
    fn fail(&mut self, status: u16, code: &str, message: &str) {
        let _ = self.emit("error", error_payload(status, code, message));
        self.sse.cancel.store(true, Ordering::Relaxed);
    }
}

/// Stream one message as Messages API events, with `ping` keepalives whenever
/// the worker is silent (queued, prefilling, or buffering a tool call).
pub(super) fn stream_messages(
    stream: &mut TcpStream,
    context: &ReplyContext<'_>,
    cancel: Arc<AtomicBool>,
    rx: &mpsc::Receiver<JobEvent>,
) {
    if write_sse_headers(stream).is_err() {
        cancel.store(true, Ordering::Relaxed);
        return;
    }
    let mut message = MessageStream {
        stream,
        sse: SseStream::new(cancel),
        context: *context,
        started: false,
        index: 0,
        open: None,
        tool_calls: 0,
    };
    let mut last_sent = Instant::now();
    loop {
        let event = match poll_job_event(rx, message.stream, &message.sse.cancel) {
            JobPoll::Event(event) => event,
            JobPoll::Idle => {
                if last_sent.elapsed() >= PING_INTERVAL {
                    if !message.sse.ping(message.stream) {
                        return;
                    }
                    last_sent = Instant::now();
                }
                continue;
            }
            JobPoll::Closed => break,
        };
        match event {
            JobEvent::Chunk(chunk) => {
                if !message.chunk(chunk) {
                    return;
                }
                last_sent = Instant::now();
            }
            JobEvent::Tokens(_) | JobEvent::Warmed(_) => {}
            JobEvent::Done(stats) => {
                message.finish(&stats);
                return;
            }
            JobEvent::Err { status, code, message: detail } => {
                message.fail(status, code, &detail);
                return;
            }
        }
    }
    message.fail(503, "service_unavailable", "engine stopped before the reply completed");
}
