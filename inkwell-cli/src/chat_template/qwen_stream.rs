use inkwell_core::ModelKind;
use serde_json::{Map, Value};
use super::{ToolCall, ToolParamTypes};
use super::render::{THINK_OPEN, THINK_CLOSE};
use super::stream::{StreamChannel, StreamEvent, InklingTextParser};
use super::qwen_tool_stream::{PARAMETER_CLOSE, PARAMETER_OPEN, QwenToolStream};

const TOOL_OPEN_TAG: &str = "<tool_call>";
const TOOL_CLOSE_TAG: &str = "</tool_call>";

/// Every marker the Qwen text parser splits on.
#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
pub(super) const QWEN_MARKERS: &[&str] = &[TOOL_OPEN_TAG, TOOL_CLOSE_TAG, THINK_OPEN, THINK_CLOSE];

const REASONING_MARKERS: &[&str] = &[THINK_CLOSE];
const TOOL_MARKERS: &[&str] = &[TOOL_CLOSE_TAG];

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
        let max = (marker.len() - 1).min(buf.len());
        for len in 1..=max {
            if buf.ends_with(marker.get(..len).unwrap_or_default()) {
                keep = keep.max(len);
            }
        }
    }
    keep
}

/// One explicit Qwen4 protocol control token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QwenControl {
    /// Opening `<think>` tag.
    ThinkOpen,
    /// Closing `</think>` tag.
    ThinkClose,
    /// Opening `<tool_call>` tag.
    ToolOpen,
    /// Closing `</tool_call>` tag.
    ToolClose,
}

impl QwenControl {
    /// Textual spelling of the control marker.
    fn marker(self) -> &'static str {
        match self {
            Self::ThinkOpen => THINK_OPEN,
            Self::ThinkClose => THINK_CLOSE,
            Self::ToolOpen => TOOL_OPEN_TAG,
            Self::ToolClose => TOOL_CLOSE_TAG,
        }
    }
}

/// Where the parser currently is in the Qwen4 assistant response grammar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Start of a textual response, before any data or leading think block.
    Start,
    /// Inside an open `<think>` block.
    Reasoning,
    /// Visible content; outside both think and tool blocks.
    Content,
    /// Inside a `<tool_call>` block.
    Tool,
}

/// Byte-level parser for Qwen4's `ChatML` thinking and tool fences.
///
/// The typed path (`with_reasoning`, `push_data`, `push_control`) takes decoded
/// token text plus explicit control-token events, so control-looking ordinary
/// bytes are always data. `feed` is the textual fixture path: it scans decoded
/// text for control markers while tolerating markers split across chunks.
#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
#[derive(Debug)]
pub struct QwenStreamParser {
    pub(super) buf: String,
    pub(super) channel: StreamChannel,
    pub(super) tool: String,
    phase: Phase,
    tool_invalid: bool,
    tool_stream: QwenToolStream,
    param_types: ToolParamTypes,
}

impl Default for QwenStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
impl QwenStreamParser {
    /// New textual parser positioned before any leading think block.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: String::new(),
            channel: StreamChannel::Content,
            tool: String::new(),
            phase: Phase::Start,
            tool_invalid: false,
            tool_stream: QwenToolStream::default(),
            param_types: ToolParamTypes::default(),
        }
    }

    /// New parser for the typed token path, positioned after the prompt prefill.
    ///
    /// `reasoning` is true when the prompt ended with an open `<think>` control
    /// token, so the first data belongs to reasoning until a `ThinkClose`
    /// control arrives.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the public constructor takes the prefilled reasoning state directly"
    )]
    #[must_use]
    pub fn with_reasoning(reasoning: bool) -> Self {
        let phase = if reasoning {
            Phase::Reasoning
        } else {
            Phase::Content
        };
        let mut parser = Self::new();
        parser.set_phase(phase);
        parser
    }

    /// Attach declared tool parameter types so string parameters stay strings.
    #[must_use]
    pub fn with_tool_types(mut self, param_types: ToolParamTypes) -> Self {
        self.set_tool_types(param_types);
        self
    }

    /// Replace the declared tool parameter types.
    pub fn set_tool_types(&mut self, param_types: ToolParamTypes) {
        self.param_types = param_types;
    }

    fn set_phase(&mut self, phase: Phase) {
        self.phase = phase;
        self.channel = match phase {
            Phase::Start | Phase::Content => StreamChannel::Content,
            Phase::Reasoning => StreamChannel::Reasoning,
            Phase::Tool => StreamChannel::ToolJson,
        };
    }

    fn active_markers(&self) -> &'static [&'static str] {
        match self.phase {
            Phase::Reasoning => REASONING_MARKERS,
            Phase::Tool => TOOL_MARKERS,
            Phase::Start | Phase::Content => QWEN_MARKERS,
        }
    }

    /// Feed ordinary decoded text on the typed path.
    ///
    /// Control-looking bytes such as `<tool_call>` or `<function=...>` are data
    /// here; only [`Self::push_control`] changes parsing state.
    pub fn push_data(&mut self, text: &str) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        self.data_into(text, &mut events);
        events
    }

    /// Apply one explicit protocol control token on the typed path.
    ///
    /// Invalid, incomplete, or stray controls are retained as visible text
    /// instead of being dropped or turned into a tool call.
    pub fn push_control(&mut self, control: QwenControl) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        self.control_into(control, &mut events);
        events
    }

    /// Feed decoded textual output and split on textual control markers.
    ///
    /// Markers split across chunks are buffered; ordinary UTF-8 text is
    /// emitted as soon as it is complete.
    pub fn feed(&mut self, text: &str) -> Vec<StreamEvent> {
        self.buf.push_str(text);
        let mut events = Vec::new();
        self.scan_buf(&mut events);
        events
    }

    fn scan_buf(&mut self, events: &mut Vec<StreamEvent>) {
        loop {
            let markers = self.active_markers();
            let Some((pos, marker)) = first_marker(&self.buf, markers) else {
                let keep = partial_marker_len(&self.buf, markers);
                let take = self.buf.len() - keep;
                if take > 0 {
                    let chunk: String = self.buf.drain(..take).collect();
                    self.data_into(&chunk, events);
                }
                return;
            };
            if pos > 0 {
                let chunk: String = self.buf.drain(..pos).collect();
                self.data_into(&chunk, events);
            }
            self.buf.drain(..marker.len());
            let control = if marker == THINK_OPEN {
                QwenControl::ThinkOpen
            } else if marker == THINK_CLOSE {
                QwenControl::ThinkClose
            } else if marker == TOOL_OPEN_TAG {
                QwenControl::ToolOpen
            } else {
                QwenControl::ToolClose
            };
            self.control_into(control, events);
        }
    }

    fn data_into(&mut self, text: &str, events: &mut Vec<StreamEvent>) {
        if text.is_empty() {
            return;
        }
        match self.phase {
            Phase::Tool => {
                self.tool.push_str(text);
                if !self.tool_invalid {
                    self.tool_stream.advance(&self.tool, events, &self.param_types);
                }
            }
            Phase::Reasoning => {
                events.push(StreamEvent::Text(StreamChannel::Reasoning, text.to_owned()));
            }
            Phase::Content => {
                events.push(StreamEvent::Text(StreamChannel::Content, text.to_owned()));
            }
            Phase::Start => {
                self.set_phase(Phase::Content);
                events.push(StreamEvent::Text(StreamChannel::Content, text.to_owned()));
            }
        }
    }

    fn control_into(&mut self, control: QwenControl, events: &mut Vec<StreamEvent>) {
        match (self.phase, control) {
            (Phase::Tool, QwenControl::ToolClose) => {
                let raw = std::mem::take(&mut self.tool);
                let invalid = std::mem::take(&mut self.tool_invalid);
                let tool_stream = std::mem::take(&mut self.tool_stream);
                self.set_phase(Phase::Content);
                if !invalid {
                    if let Some(call) = parse_qwen_tool_call(&raw, &self.param_types) {
                        events.push(StreamEvent::ToolCall(call));
                        return;
                    }
                }
                let mut visible =
                    String::with_capacity(TOOL_OPEN_TAG.len() + raw.len() + TOOL_CLOSE_TAG.len());
                visible.push_str(TOOL_OPEN_TAG);
                visible.push_str(&raw);
                visible.push_str(TOOL_CLOSE_TAG);
                events.push(StreamEvent::Text(StreamChannel::Content, visible));
                tool_stream.abort(events);
            }
            (Phase::Tool, other) => {
                self.tool_invalid = true;
                self.tool.push_str(other.marker());
            }
            (Phase::Start, QwenControl::ThinkOpen) => {
                self.set_phase(Phase::Reasoning);
            }
            (Phase::Start | Phase::Reasoning, QwenControl::ThinkClose) => {
                self.set_phase(Phase::Content);
            }
            (Phase::Start | Phase::Content, QwenControl::ToolOpen) => {
                self.tool.clear();
                self.tool_invalid = false;
                self.set_phase(Phase::Tool);
            }
            (phase, stray) => {
                if phase == Phase::Start {
                    self.set_phase(Phase::Content);
                }
                let channel = if phase == Phase::Reasoning {
                    StreamChannel::Reasoning
                } else {
                    StreamChannel::Content
                };
                events.push(StreamEvent::Text(channel, stray.marker().to_owned()));
            }
        }
    }

    /// Flush whatever is buffered and close the turn.
    ///
    /// An unfinished tool block or a partial trailing marker is preserved as
    /// visible content.
    #[must_use]
    pub fn finish(mut self) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        let rest = std::mem::take(&mut self.buf);
        self.data_into(&rest, &mut events);
        if self.phase == Phase::Tool {
            let raw = std::mem::take(&mut self.tool);
            let mut visible = String::with_capacity(TOOL_OPEN_TAG.len() + raw.len());
            visible.push_str(TOOL_OPEN_TAG);
            visible.push_str(&raw);
            events.push(StreamEvent::Text(StreamChannel::Content, visible));
            self.tool_stream.abort(&mut events);
        }
        events.push(StreamEvent::Done);
        events
    }
}

/// Split text at the first `>` that is followed by an LF or CRLF line break.
pub(super) fn split_line_after_gt(text: &str) -> Option<(&str, &str)> {
    let mut offset = 0usize;
    while let Some(rel) = text.get(offset..)?.find('>') {
        let gt = offset + rel;
        let after = &text[gt + 1..];
        if let Some(rest) = after.strip_prefix("\r\n") {
            return Some((&text[..gt], rest));
        }
        if let Some(rest) = after.strip_prefix('\n') {
            return Some((&text[..gt], rest));
        }
        offset = gt + 1;
    }
    None
}

/// Find the next `<parameter=` that begins the body or follows a newline.
fn find_parameter_start(body: &str, from: usize) -> Option<usize> {
    let bytes = body.as_bytes();
    let mut search = from;
    while let Some(rel) = body.get(search..)?.find(PARAMETER_OPEN) {
        let pos = search + rel;
        if pos == 0 || bytes.get(pos - 1) == Some(&b'\n') {
            return Some(pos);
        }
        search = pos + 1;
    }
    None
}

/// Parse `<parameter=key>\nvalue\n</parameter>` pairs out of a function body.
fn parse_qwen_parameters(
    body: &str,
    param_types: &ToolParamTypes,
    tool: &str,
) -> Option<Map<String, Value>> {
    let mut args = Map::new();
    let mut search = 0usize;
    while let Some(start) = find_parameter_start(body, search) {
        let key_start = start + PARAMETER_OPEN.len();
        let (key, after_key) = body.get(key_start..).and_then(split_line_after_gt)?;
        let value_start = body.len() - after_key.len();
        let (value, after_close) = find_parameter_value(body, value_start)?;
        let parsed = if param_types.is_string(tool, key) {
            Value::String(value.to_owned())
        } else {
            serde_json::from_str::<Value>(value)
                .unwrap_or_else(|_| Value::String(value.to_owned()))
        };
        args.insert(key.to_owned(), parsed);
        search = after_close;
    }
    Some(args)
}

/// Find the next `\n</parameter>` close for a parameter value.
fn find_parameter_value(body: &str, value_start: usize) -> Option<(&str, usize)> {
    let rel = body.get(value_start..)?.find(PARAMETER_CLOSE)?;
    let newline = value_start + rel;
    let mut end = newline;
    if end > value_start && body.as_bytes().get(end - 1) == Some(&b'\r') {
        end -= 1;
    }
    let after = newline + PARAMETER_CLOSE.len();
    Some((&body[value_start..end], after))
}

pub(super) fn function_header(raw: &str) -> Option<(&str, &str)> {
    let rest = raw.strip_prefix("\r\n").or_else(|| raw.strip_prefix('\n'))?;
    let rest = rest.strip_prefix("<function=")?;
    let (name, after_header) = split_line_after_gt(rest)?;
    if name.is_empty() || name.contains(['\n', '\r', '>']) {
        return None;
    }
    Some((name, after_header))
}

/// Parse the markup between real `<tool_call>` and `</tool_call>` controls.
fn parse_qwen_tool_call(raw: &str, param_types: &ToolParamTypes) -> Option<ToolCall> {
    let (name, after_header) = function_header(raw)?;
    let body = after_header.strip_suffix("</function>\r\n")
        .or_else(|| after_header.strip_suffix("</function>\n"))?;
    let args = parse_qwen_parameters(body, param_types, name)?;
    Some(ToolCall {
        id: String::new(),
        name: name.to_owned(),
        arguments: Value::Object(args).to_string(),
    })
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
