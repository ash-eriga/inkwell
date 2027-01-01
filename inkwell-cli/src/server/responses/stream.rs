//! Streaming state machine for `/v1/responses`.

use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;

use serde_json::{json, Value};

use crate::backend::{GenChunk, GenStats};
use crate::chat_template::{ToolCall, ToolProgress};
use crate::server::admission::JobEvent;
use crate::server::http::write_sse_headers;
use crate::server::sse::{ReplyContext, SseStream};
use crate::server::streaming::{log_stats, wait_job_event, KeepaliveKind, StreamEventWait};

use super::types::{finished_response, is_truncated, response_object, ItemKind, OutputItem};

/// One response being streamed. Every method returning `bool` reports whether
/// the stream is still open.
struct ResponseStream<'a> {
    stream: &'a mut TcpStream,
    sse: SseStream,
    context: ReplyContext<'a>,
    /// Next `sequence_number`.
    sequence: u64,
    /// Items already closed; its length is the open item's `output_index`.
    output: Vec<Value>,
    open: Option<OutputItem>,
    reasoning_chunks: usize,
}

impl ResponseStream<'_> {
    fn emit(&mut self, name: &str, mut payload: Value) -> bool {
        payload["type"] = json!(name);
        payload["sequence_number"] = json!(self.sequence);
        self.sequence += 1;
        self.sse.named_event(self.stream, name, &payload)
    }

    fn begin(&mut self) -> bool {
        let response = response_object(&self.context, "in_progress", Vec::new());
        self.emit("response.created", json!({ "response": response }))
            && self.emit("response.in_progress", json!({ "response": response }))
    }

    /// Fields that tie an event to `item`, which is or is about to be open.
    fn locate(&self, item: &OutputItem) -> Value {
        let output_index = self.output.len();
        let mut at = json!({
            "item_id": item.id(self.context.id, output_index),
            "output_index": output_index,
        });
        if let Some((_, index_key)) = item.wire().part {
            at[index_key] = json!(0);
        }
        at
    }

    /// Close whatever is open and announce `item`.
    fn open(&mut self, item: OutputItem) -> bool {
        if !self.close("completed") {
            return false;
        }
        let output_index = self.output.len();
        let added = item.to_json(self.context.id, output_index, "in_progress");
        let part = item.wire().part.map(|(prefix, _)| {
            let mut payload = self.locate(&item);
            payload["part"] = item.part();
            (format!("{prefix}.added"), payload)
        });
        self.open = Some(item);
        self.emit(
            "response.output_item.added",
            json!({ "output_index": output_index, "item": added }),
        ) && part.is_none_or(|(name, payload)| self.emit(&name, payload))
    }

    /// Extend the open item's text.
    fn append(&mut self, delta: &str) -> bool {
        let Some(mut item) = self.open.take() else { return true };
        item.text.push_str(delta);
        let name = format!("{}.delta", item.wire().text);
        let mut payload = self.locate(&item);
        payload["delta"] = json!(delta);
        self.open = Some(item);
        self.emit(&name, payload)
    }

    /// Finish the open item, if any, with `status`.
    fn close(&mut self, status: &str) -> bool {
        let Some(item) = self.open.take() else { return true };
        let wire = item.wire();
        let output_index = self.output.len();
        let at = self.locate(&item);
        let finished = item.to_json(self.context.id, output_index, status);
        self.output.push(finished.clone());

        let mut text_done = at.clone();
        text_done[wire.text_key] = json!(item.text);
        if !self.emit(&format!("{}.done", wire.text), text_done) {
            return false;
        }
        if let Some((prefix, _)) = wire.part {
            let mut part_done = at;
            part_done["part"] = item.part();
            if !self.emit(&format!("{prefix}.done"), part_done) {
                return false;
            }
        }
        self.emit(
            "response.output_item.done",
            json!({ "output_index": output_index, "item": finished }),
        )
    }

    /// A tool call was announced but its closing fence has not arrived.
    fn tool_pending(&self) -> bool {
        self.open.as_ref().is_some_and(OutputItem::is_function_call)
    }

    fn open_call(&mut self, call_id: String, name: String) -> bool {
        let item = OutputItem::function_call(self.context.id, self.next_index(), call_id, name);
        self.open(item)
    }

    /// Output index the next opened item gets.
    fn next_index(&self) -> usize {
        self.output.len() + usize::from(self.open.is_some())
    }

    fn chunk(&mut self, chunk: GenChunk) -> bool {
        match chunk {
            GenChunk::Prefilled { .. } => true,
            GenChunk::Reasoning(text) => {
                self.reasoning_chunks += 1;
                let open = matches!(self.open, Some(OutputItem { kind: ItemKind::Reasoning, .. }));
                (open || self.open(OutputItem { kind: ItemKind::Reasoning, text: String::new() }))
                    && self.append(&text)
            }
            // The parser replays a malformed call as text right before aborting
            // it; the abort fails the response, so the replay is dropped.
            GenChunk::Content(_) if self.tool_pending() => true,
            GenChunk::Content(text) => {
                let open = matches!(self.open, Some(OutputItem { kind: ItemKind::Message, .. }));
                (open || self.open(OutputItem { kind: ItemKind::Message, text: String::new() }))
                    && self.append(&text)
            }
            GenChunk::ToolProgress(ToolProgress::Begin(name)) => self.open_call(String::new(), name),
            GenChunk::ToolProgress(ToolProgress::Arguments(fragment)) => self.append(&fragment),
            GenChunk::ToolProgress(ToolProgress::Abort(_)) => {
                self.fail("incomplete_tool_call", "generated tool call did not complete");
                false
            }
            GenChunk::ToolCall(call) => self.tool_call(call),
        }
    }

    /// Commit a validated call. Incremental fragments leave out the closing
    /// brace until this point; an atomic call arrives whole.
    fn tool_call(&mut self, call: ToolCall) -> bool {
        let sent = if self.tool_pending() {
            self.append("}")
        } else {
            self.open_call(call.id, call.name) && self.append(&call.arguments)
        };
        sent && self.close("completed")
    }

    fn finish(&mut self, stats: &GenStats) {
        if self.tool_pending() {
            self.fail("incomplete_tool_call", "generated tool call did not complete");
            return;
        }
        let outcome = if is_truncated(stats) { "incomplete" } else { "completed" };
        if !self.close(outcome) {
            return;
        }
        let output = std::mem::take(&mut self.output);
        let response = finished_response(&self.context, stats, output, self.reasoning_chunks);
        if self.emit(&format!("response.{outcome}"), json!({ "response": response })) {
            log_stats("POST /v1/responses stream=true", stats);
        }
    }

    /// End the response as failed and stop generating.
    fn fail(&mut self, code: &str, message: &str) {
        let output = std::mem::take(&mut self.output);
        let mut response = response_object(&self.context, "failed", output);
        response["error"] = json!({ "code": code, "message": message });
        let _ = self.emit("response.failed", json!({ "response": response }));
        self.sse.cancel.store(true, Ordering::Relaxed);
    }
}

/// Stream one response as Responses API events.
pub(in crate::server) fn stream_responses(
    stream: &mut TcpStream,
    context: &ReplyContext<'_>,
    cancel: Arc<AtomicBool>,
    rx: &mpsc::Receiver<JobEvent>,
) {
    if write_sse_headers(stream).is_err() {
        cancel.store(true, Ordering::Relaxed);
        return;
    }
    let mut response = ResponseStream {
        stream,
        sse: SseStream::new(cancel),
        context: *context,
        sequence: 0,
        output: Vec::new(),
        open: None,
        reasoning_chunks: 0,
    };
    if !response.begin() {
        return;
    }
    loop {
        let event = match wait_job_event(
            rx,
            response.stream,
            &mut response.sse,
            KeepaliveKind::Comment,
        ) {
            StreamEventWait::Event(event) => event,
            StreamEventWait::WriteFailed => return,
            StreamEventWait::Closed => break,
        };
        match event {
            JobEvent::Chunk(chunk) => {
                if !response.chunk(chunk) {
                    return;
                }
            }
            JobEvent::Warmed(_) => {}
            JobEvent::Done(stats) => {
                response.finish(&stats);
                return;
            }
            JobEvent::Err { code, message, .. } => {
                response.fail(code, &message);
                return;
            }
        }
    }
    response.fail("service_unavailable", "engine stopped before the reply completed");
}
