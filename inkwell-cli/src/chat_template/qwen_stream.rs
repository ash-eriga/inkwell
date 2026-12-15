use inkwell_core::ModelKind;
use serde_json::{Map, Value};
use super::ToolCall;
use super::render::{THINK_OPEN, THINK_CLOSE};
use super::stream::{StreamChannel, StreamEvent, InklingTextParser};

/// Every marker the Qwen parser splits on.
#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
pub(super) const QWEN_MARKERS: &[&str] = &["<tool_call>", "</tool_call>", THINK_OPEN, THINK_CLOSE];

/// Position and text of the earliest marker in `buf`.
#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
pub(super) fn first_marker<'a>(buf: &str, markers: &[&'a str]) -> Option<(usize, &'a str)> {
    markers
        .iter()
        .filter_map(|m| buf.find(m).map(|pos| (pos, *m)))
        .min_by_key(|(pos, _)| *pos)
}

/// Length of the longest suffix of `buf` that is a proper prefix of a marker, so
/// a marker split across two chunks is not emitted as text.
#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
pub(super) fn partial_marker_len(buf: &str, markers: &[&str]) -> usize {
    let mut keep = 0usize;
    for marker in markers {
        let max = marker.len().min(buf.len());
        for len in 1..max {
            if buf.ends_with(marker.get(..len).unwrap_or_default()) {
                keep = keep.max(len);
            }
        }
    }
    keep
}

/// Byte-level parser for Qwen4's `ChatML` thinking and tool fences.
#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
#[derive(Debug)]
pub struct QwenStreamParser {
    pub(super) buf: String,
    pub(super) channel: StreamChannel,
    pub(super) tool: String,
}

impl Default for QwenStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
impl QwenStreamParser {
    /// New parser positioned in the content channel.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: String::new(),
            channel: StreamChannel::Content,
            tool: String::new(),
        }
    }

    /// Feed decoded output; returns every event that became complete.
    pub fn feed(&mut self, text: &str) -> Vec<StreamEvent> {
        self.buf.push_str(text);
        let mut events = Vec::new();
        loop {
            let Some((pos, marker)) = first_marker(&self.buf, QWEN_MARKERS) else {
                let keep = partial_marker_len(&self.buf, QWEN_MARKERS);
                let take = self.buf.len() - keep;
                if take > 0 {
                    let chunk: String = self.buf.drain(..take).collect();
                    self.emit(chunk, &mut events);
                }
                return events;
            };
            if pos > 0 {
                let chunk: String = self.buf.drain(..pos).collect();
                self.emit(chunk, &mut events);
            }
            self.buf.drain(..marker.len());
            match marker {
                "<tool_call>" => {
                    self.tool.clear();
                    self.channel = StreamChannel::ToolJson;
                }
                "</tool_call>" => {
                    let raw = std::mem::take(&mut self.tool);
                    self.channel = StreamChannel::Content;
                    match parse_tool_invocation(StreamChannel::ToolJson, "", &raw) {
                        Some(call) => events.push(StreamEvent::ToolCall(call)),
                        None => {
                            events.push(StreamEvent::Text(StreamChannel::ToolJson, raw));
                        }
                    }
                }
                THINK_OPEN => self.channel = StreamChannel::Reasoning,
                _ => self.channel = StreamChannel::Content,
            }
        }
    }

    /// Flush whatever is buffered and close the turn.
    #[must_use]
    pub fn finish(mut self) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        let rest = std::mem::take(&mut self.buf);
        self.emit(rest, &mut events);
        events.push(StreamEvent::Done);
        events
    }

    /// Route one text run to the active channel.
    pub(super) fn emit(&mut self, text: String, events: &mut Vec<StreamEvent>) {
        if text.is_empty() {
            return;
        }
        match self.channel {
            StreamChannel::ToolJson => self.tool.push_str(&text),
            other => events.push(StreamEvent::Text(other, text)),
        }
    }
}

/// Family-agnostic text parser: the seam a backend that only sees decoded text
/// drives with [`Self::push_text`].
#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
#[derive(Debug)]
pub enum ChatStreamParser {
    /// Inkling-2 framing.
    Inkling(InklingTextParser),
    /// Qwen4 `ChatML` framing.
    Qwen(QwenStreamParser),
}

#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
impl ChatStreamParser {
    /// Parser for `kind`.
    #[must_use]
    pub fn new(kind: ModelKind) -> Self {
        match kind {
            ModelKind::Inkling2Mini => Self::Inkling(InklingTextParser::new()),
            ModelKind::Qwen4_35BA3B => Self::Qwen(QwenStreamParser::new()),
        }
    }

    /// Feed decoded output.
    pub fn push_text(&mut self, text: &str) -> Vec<StreamEvent> {
        match self {
            Self::Inkling(parser) => parser.feed(text),
            Self::Qwen(parser) => parser.feed(text),
        }
    }

    /// Flush buffered output and close the turn.
    #[must_use]
    pub fn finish(self) -> Vec<StreamEvent> {
        match self {
            Self::Inkling(parser) => parser.finish(),
            Self::Qwen(parser) => parser.finish(),
        }
    }
}

/// Parse one completed tool-invocation payload into a [`ToolCall`].
///
/// Returns `None` when the payload is not a usable invocation: for
/// [`StreamChannel::ToolJson`] that means it is not a JSON object with a name or
/// a header name to fall back on. Any other channel treats the payload as text
/// and wraps it under `input`.
#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
#[must_use]
pub fn parse_tool_invocation(
    channel: StreamChannel,
    header_name: &str,
    raw_payload: &str,
) -> Option<ToolCall> {
    let header_name = header_name.trim();
    let trimmed = raw_payload.trim();
    if channel == StreamChannel::ToolJson {
        let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(trimmed) else {
            return None;
        };
        let wrapped = obj
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(header_name);
        if name.is_empty() {
            return None;
        }
        let arguments = match obj.get("args").or_else(|| obj.get("arguments")) {
            Some(Value::String(s)) => s.clone(),
            Some(value) => value.to_string(),
            None if !wrapped && !header_name.is_empty() => trimmed.to_owned(),
            None => "{}".to_owned(),
        };
        return Some(ToolCall {
            id: String::new(),
            name: name.to_owned(),
            arguments,
        });
    }
    if header_name.is_empty() {
        return None;
    }
    let arguments = if serde_json::from_str::<Value>(trimmed).is_ok_and(|v| v.is_object()) {
        trimmed.to_owned()
    } else {
        Value::Object(Map::from_iter([(
            "input".to_owned(),
            Value::String(raw_payload.to_owned()),
        )]))
        .to_string()
    };
    Some(ToolCall {
        id: String::new(),
        name: header_name.to_owned(),
        arguments,
    })
}
