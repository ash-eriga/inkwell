use std::io::Write;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use serde::Serialize;
use serde_json::Value;
use super::types::UsageObj;

/// SSE writer that reuses one buffer instead of building a `String` per token.
pub(super) struct SseStream {
    pub(super) buf: Vec<u8>,
    /// Set as soon as a write fails: the peer is gone, so stop generating.
    pub(super) cancel: Arc<AtomicBool>,
}

impl SseStream {
    pub(super) fn new(cancel: Arc<AtomicBool>) -> Self {
        Self {
            buf: Vec::with_capacity(512),
            cancel,
        }
    }

    /// Record that the client vanished and report the write as failed.
    fn fail(&self) -> bool {
        self.cancel.store(true, Ordering::Relaxed);
        false
    }

    /// Write one `data: <json>\n\n` event; `false` on a dead socket.
    pub(super) fn event<T>(&mut self, stream: &mut TcpStream, val: &T) -> bool
    where
        T: Serialize + ?Sized,
    {
        self.buf.clear();
        self.buf.extend_from_slice(b"data: ");
        if serde_json::to_writer(&mut self.buf, val).is_err() {
            return self.fail();
        }
        self.buf.extend_from_slice(b"\n\n");
        if stream.write_all(&self.buf).is_err() {
            return self.fail();
        }
        true
    }

    /// Write one `event: <name>\ndata: <json>\n\n` event; `false` on a dead socket.
    pub(super) fn named_event<T: Serialize>(
        &mut self,
        stream: &mut TcpStream,
        event_name: &str,
        val: &T,
    ) -> bool {
        self.buf.clear();
        self.buf.extend_from_slice(b"event: ");
        self.buf.extend_from_slice(event_name.as_bytes());
        self.buf.extend_from_slice(b"\ndata: ");
        if serde_json::to_writer(&mut self.buf, val).is_err() {
            return self.fail();
        }
        self.buf.extend_from_slice(b"\n\n");
        if stream.write_all(&self.buf).is_err() {
            return self.fail();
        }
        true
    }

    /// Write one Anthropic `ping` keepalive.
    pub(super) fn ping(&mut self, stream: &mut TcpStream) -> bool {
        self.named_event(stream, "ping", &serde_json::json!({ "type": "ping" }))
    }

    /// Write the terminal `data: [DONE]` sentinel.
    pub(super) fn done(&mut self, stream: &mut TcpStream) -> bool {
        self.buf.clear();
        self.buf.extend_from_slice(b"data: [DONE]\n\n");
        if stream.write_all(&self.buf).is_err() {
            return self.fail();
        }
        true
    }
}

/// Identity fields every reply payload repeats, borrowed so a per-token chunk
/// never clones the model id.
#[derive(Debug, Clone, Copy)]
pub(super) struct ReplyContext<'a> {
    pub(super) id: &'a str,
    pub(super) model: &'a str,
    pub(super) created: u64,
}

/// One `chat.completion.chunk` SSE payload.
#[derive(Debug, Serialize)]
pub(super) struct ChatChunk<'a> {
    pub(super) id: &'a str,
    pub(super) object: &'a str,
    pub(super) created: u64,
    pub(super) model: &'a str,
    pub(super) choices: [ChatChunkChoice<'a>; 1],
}

/// The single choice a chat chunk carries.
#[derive(Debug, Serialize)]
pub(super) struct ChatChunkChoice<'a> {
    pub(super) index: usize,
    pub(super) delta: ChatDelta<'a>,
    pub(super) finish_reason: Option<&'a str>,
}

/// One streaming delta; only the fields belonging to this step are present.
#[derive(Debug, Default, Serialize)]
pub(super) struct ChatDelta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) role: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) reasoning_content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) tool_calls: Option<[Value; 1]>,
}

/// Trailing `include_usage` chunk: no choices, one usage object.
#[derive(Debug, Serialize)]
pub(super) struct ChatUsageChunk<'a> {
    pub(super) id: &'a str,
    pub(super) object: &'a str,
    pub(super) created: u64,
    pub(super) model: &'a str,
    pub(super) choices: [(); 0],
    pub(super) usage: UsageObj,
}

/// One `text_completion` SSE payload.
#[derive(Debug, Serialize)]
pub(super) struct CompletionChunk<'a> {
    pub(super) id: &'a str,
    pub(super) object: &'a str,
    pub(super) created: u64,
    pub(super) model: &'a str,
    pub(super) choices: [CompletionChunkChoice<'a>; 1],
}

/// The single choice a completion chunk carries.
#[derive(Debug, Serialize)]
pub(super) struct CompletionChunkChoice<'a> {
    pub(super) index: usize,
    pub(super) text: &'a str,
    pub(super) finish_reason: Option<&'a str>,
}

impl<'a> ChatDelta<'a> {
    /// Opening delta: announces the assistant role with empty content.
    pub(super) fn opening() -> Self {
        Self {
            role: Some("assistant"),
            content: Some(""),
            ..Self::default()
        }
    }

    /// Visible assistant text.
    pub(super) fn content(text: &'a str) -> Self {
        Self {
            content: Some(text),
            ..Self::default()
        }
    }

    /// Reasoning trace text.
    pub(super) fn reasoning(text: &'a str) -> Self {
        Self {
            reasoning_content: Some(text),
            ..Self::default()
        }
    }

    /// One tool call, pre-rendered because its shape is fixed by the API.
    pub(super) fn tool_call(call: Value) -> Self {
        Self {
            tool_calls: Some([call]),
            ..Self::default()
        }
    }

    pub(super) fn tool_arguments(index: usize, arguments: &str) -> Self {
        Self::tool_call(serde_json::json!({
            "index": index,
            "function": { "arguments": arguments },
        }))
    }
}

impl<'a> ReplyContext<'a> {
    /// Chat chunk carrying `delta` and an optional `finish_reason`.
    pub(super) fn chat_chunk<'d>(
        &self,
        delta: ChatDelta<'d>,
        finish_reason: Option<&'d str>,
    ) -> ChatChunk<'d>
    where
        'a: 'd,
    {
        ChatChunk {
            id: self.id,
            object: "chat.completion.chunk",
            created: self.created,
            model: self.model,
            choices: [ChatChunkChoice {
                index: 0,
                delta,
                finish_reason,
            }],
        }
    }

    /// Completion chunk carrying one piece of visible text.
    pub(super) fn completion_chunk<'d>(&self, text: &'d str, finish_reason: Option<&'d str>) -> CompletionChunk<'d>
    where
        'a: 'd,
    {
        CompletionChunk {
            id: self.id,
            object: "text_completion",
            created: self.created,
            model: self.model,
            choices: [CompletionChunkChoice {
                index: 0,
                text,
                finish_reason,
            }],
        }
    }
}
