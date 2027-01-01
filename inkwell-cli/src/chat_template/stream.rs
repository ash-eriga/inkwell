use super::ToolCall;
use super::render::{
    MSG_MODEL, MSG_SYSTEM, MSG_TOOL, MSG_USER, CONTENT_TEXT, CONTENT_THINKING, CONTENT_TOOL_JSON,
    CONTENT_XML, END_MESSAGE, MODEL_END_SAMPLING,
};
use super::qwen_stream::{first_marker, partial_marker_len};

/// Output channel for structured chat generation.
#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamChannel {
    /// Header text between the role token and the content token (e.g. tool name).
    Header,
    /// Assistant reasoning trace.
    Reasoning,
    /// Assistant visible text.
    Content,
    /// Assistant tool-invocation payload.
    ToolJson,
}


/// Typed Inkling control token, independent of how the backend transports it.
#[allow(dead_code)] // the live GPU path and the tests are its consumers
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InklingControl {
    /// `<|message_model|>`
    MessageModel,
    /// `<|message_system|>`
    MessageSystem,
    /// `<|message_user|>`
    MessageUser,
    /// `<|message_tool|>`
    MessageTool,
    /// `<|content_thinking|>`
    ContentThinking,
    /// `<|content_text|>`
    ContentText,
    /// `<|content_xml|>`
    ContentXml,
    /// `<|content_invoke_tool_json|>`
    ContentInvokeToolJson,
    /// `<|end_message|>`
    EndMessage,
    /// `<|content_model_end_sampling|>`
    ContentModelEndSampling,
    /// `<|endoftext|>`
    EndOfText,
}

/// Every Inkling control token and its exact marker string.
#[allow(dead_code)] // the live GPU path and the tests are its consumers
pub const INKLING_CONTROLS: &[(InklingControl, &str)] = &[
    (InklingControl::MessageModel, MSG_MODEL),
    (InklingControl::MessageSystem, MSG_SYSTEM),
    (InklingControl::MessageUser, MSG_USER),
    (InklingControl::MessageTool, MSG_TOOL),
    (InklingControl::ContentThinking, CONTENT_THINKING),
    (InklingControl::ContentText, CONTENT_TEXT),
    (InklingControl::ContentXml, CONTENT_XML),
    (InklingControl::ContentInvokeToolJson, CONTENT_TOOL_JSON),
    (InklingControl::EndMessage, END_MESSAGE),
    (InklingControl::ContentModelEndSampling, MODEL_END_SAMPLING),
    (InklingControl::EndOfText, "<|endoftext|>"),
];

/// One piece of parsed generation output.
#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    /// Text for one channel.
    Text(StreamChannel, String),
    /// A complete, parsed tool invocation.
    ToolCall(ToolCall),
    /// Progress on a tool call that has not yet been validated.
    ToolProgress(ToolProgress),
    /// The turn ended.
    Done,
}

/// An incremental tool call is provisional until a matching `ToolCall` arrives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolProgress {
    Begin(String),
    Arguments(String),
    Abort(&'static str),
}

/// Every special token either text parser splits on, longest first so a marker
/// that prefixes another cannot shadow it.
#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
pub(super) const INKLING_MARKERS: &[&str] = &[
    "<|content_model_end_sampling|>",
    "<|content_invoke_tool_json|>",
    "<|message_system|>",
    "<|message_model|>",
    "<|message_user|>",
    "<|message_tool|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|content_xml|>",
    "<|end_message|>",
    "<|endoftext|>",
];

/// Control named by `marker`, if it is a known Inkling control.
fn control_for_marker(marker: &str) -> Option<InklingControl> {
    INKLING_CONTROLS
        .iter()
        .find_map(|(control, text)| (*text == marker).then_some(*control))
}

/// Match a malformed object key at `i`: `""key:`, `""key":`, or `"key:` in
/// key position (after `{` or `,` inside an object). Returns `(start, end, next_i)`.
fn repaired_key_range(
    chars: &[char],
    i: usize,
    in_object: &[bool],
    prev: Option<char>,
) -> Option<(usize, usize, usize)> {
    let double = chars.get(i + 1) == Some(&'"');
    let key_pos = in_object.last() == Some(&true) && matches!(prev, Some('{' | ','));
    if !double && !key_pos {
        return None;
    }
    let start = i + if double { 2 } else { 1 };
    let mut end = start;
    while end < chars.len() && (chars[end].is_ascii_alphanumeric() || chars[end] == '_') {
        end += 1;
    }
    if end == start {
        return None;
    }
    if chars.get(end) == Some(&':') {
        Some((start, end, end + 1))
    } else if double && chars.get(end) == Some(&'"') && chars.get(end + 1) == Some(&':') {
        Some((start, end, end + 2))
    } else {
        None
    }
}

/// Repair the recurring Inkling tool-JSON quote slips before giving up on a
/// frame: a key with its closing quote moved to the opening or missing before
/// `:` (`""args:` / `"args:` instead of `"args":`), and literal double quotes
/// left unescaped inside a string.
pub(super) fn repair_inkling_tool_payload(payload: &str) -> String {
    let chars: Vec<char> = payload.chars().collect();
    let mut out = String::with_capacity(payload.len() + 8);
    let (mut in_string, mut escaped) = (false, false);
    let (mut in_object, mut last_non_ws) = (Vec::new(), None);
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if !in_string {
            if ch == '"' {
                if let Some((start, end, next_i)) =
                    repaired_key_range(&chars, i, &in_object, last_non_ws)
                {
                    out.push('"');
                    out.extend(&chars[start..end]);
                    out.push_str("\":");
                    last_non_ws = Some(':');
                    i = next_i;
                    continue;
                }
                in_string = true;
            }
            match ch {
                '{' => in_object.push(true),
                '[' => in_object.push(false),
                '}' | ']' => {
                    in_object.pop();
                }
                _ => {}
            }
            out.push(ch);
            if !ch.is_whitespace() {
                last_non_ws = Some(ch);
            }
            i += 1;
            continue;
        }
        if escaped {
            out.push(ch);
            escaped = false;
        } else if ch == '\\' {
            out.push(ch);
            escaped = true;
        } else if ch == '"' {
            let next = chars[i + 1..].iter().copied().find(|c| !c.is_whitespace());
            if next.is_none_or(|c| matches!(c, ':' | ',' | '}' | ']')) {
                out.push('"');
                in_string = false;
                last_non_ws = Some('"');
            } else {
                out.push_str("\\\"");
            }
        } else {
            out.push(ch);
        }
        i += 1;
    }
    out
}

/// Parse a complete assistant tool frame into a [`ToolCall`].
///
fn parse_inkling_tool_call(header: &str, payload: &str) -> Option<ToolCall> {
    #[derive(serde::Deserialize)]
    struct Invocation {
        name: String,
        args: serde_json::Map<String, serde_json::Value>,
    }

    if header.is_empty() {
        return None;
    }
    let parsed = serde_json::from_str::<Invocation>(payload).ok().or_else(|| {
        let repaired = repair_inkling_tool_payload(payload);
        if repaired == payload {
            return None;
        }
        serde_json::from_str::<Invocation>(&repaired).ok()
    });
    let Invocation { name, args } = parsed?;
    if name != header {
        return None;
    }
    Some(ToolCall {
        id: String::new(),
        name,
        arguments: serde_json::Value::Object(args).to_string(),
    })
}

/// Byte-level parser for Inkling framing over decoded text.
///
/// A native backend drives it with [`Self::push_data`] for decoded token text
/// and [`Self::push_control`] for actual control token ids. [`Self::feed`]
/// keeps the text-level marker scanner for fragmented text fixtures. Malformed
/// or truncated tool frames are preserved as content rather than being dropped.
#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
#[derive(Debug)]
pub struct InklingTextParser {
    pub(super) buf: String,
    pub(super) channel: StreamChannel,
    pub(super) header: String,
    pub(super) payload: String,
    header_is_model: bool,
    done: bool,
}

impl Default for InklingTextParser {
    fn default() -> Self {
        Self::new()
    }
}

#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
impl InklingTextParser {
    /// New parser positioned in the content channel.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: String::new(),
            channel: StreamChannel::Content,
            header: String::new(),
            payload: String::new(),
            header_is_model: false,
            done: false,
        }
    }

    /// Feed decoded token text that is not a control token.
    pub fn push_data(&mut self, text: &str) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        if text.is_empty() || self.done {
            return events;
        }
        match self.channel {
            StreamChannel::Header => {
                self.header.push_str(text);
                events.push(StreamEvent::Text(StreamChannel::Header, text.to_owned()));
            }
            StreamChannel::ToolJson => self.payload.push_str(text),
            other => events.push(StreamEvent::Text(other, text.to_owned())),
        }
        events
    }

    /// Feed one native control token.
    pub fn push_control(&mut self, control: InklingControl) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        if self.done {
            return events;
        }
        match control {
            InklingControl::MessageModel => {
                self.flush_open_tool(&mut events);
                self.flush_orphan_header(&mut events);
                self.channel = StreamChannel::Header;
                self.header.clear();
                self.payload.clear();
                self.header_is_model = true;
            }
            InklingControl::MessageSystem
            | InklingControl::MessageUser
            | InklingControl::MessageTool => {
                self.flush_open_tool(&mut events);
                self.flush_orphan_header(&mut events);
                self.channel = StreamChannel::Header;
                self.header.clear();
                self.payload.clear();
                self.header_is_model = false;
            }
            InklingControl::ContentThinking => {
                self.flush_open_tool(&mut events);
                self.clear_block();
                self.channel = StreamChannel::Reasoning;
            }
            InklingControl::ContentText | InklingControl::ContentXml => {
                self.flush_open_tool(&mut events);
                self.clear_block();
                self.channel = StreamChannel::Content;
            }
            InklingControl::ContentInvokeToolJson => {
                self.flush_open_tool(&mut events);
                self.payload.clear();
                self.channel = StreamChannel::ToolJson;
            }
            InklingControl::EndMessage => {
                match self.channel {
                    StreamChannel::ToolJson => {
                        let call = if self.header_is_model {
                            parse_inkling_tool_call(&self.header, &self.payload)
                        } else {
                            None
                        };
                        if let Some(call) = call {
                            events.push(StreamEvent::ToolCall(call));
                        } else if let Some(mut blob) = self.preserved_tool() {
                            blob.push_str(END_MESSAGE);
                            events.push(StreamEvent::Text(StreamChannel::Content, blob));
                        }
                    }
                    StreamChannel::Header => {
                        if let Some(blob) = self.preserved_header() {
                            events.push(StreamEvent::Text(StreamChannel::Content, blob));
                        }
                    }
                    _ => {}
                }
                self.clear_block();
                self.channel = StreamChannel::Content;
            }
            InklingControl::ContentModelEndSampling | InklingControl::EndOfText => {
                self.flush_open_tool(&mut events);
                self.flush_orphan_header(&mut events);
                self.clear_block();
                self.channel = StreamChannel::Content;
                self.done = true;
                events.push(StreamEvent::Done);
            }
        }
        events
    }

    /// Feed decoded output; returns every event that became complete.
    pub fn feed(&mut self, text: &str) -> Vec<StreamEvent> {
        if self.done {
            return Vec::new();
        }
        self.buf.push_str(text);
        let mut events = Vec::new();
        loop {
            if self.done {
                self.buf.clear();
                return events;
            }
            let Some((pos, marker)) = first_marker(&self.buf, INKLING_MARKERS) else {
                let keep = partial_marker_len(&self.buf, INKLING_MARKERS);
                let take = self.buf.len() - keep;
                if take > 0 {
                    let chunk: String = self.buf.drain(..take).collect();
                    events.extend(self.push_data(&chunk));
                }
                return events;
            };
            if pos > 0 {
                let chunk: String = self.buf.drain(..pos).collect();
                events.extend(self.push_data(&chunk));
            }
            self.buf.drain(..marker.len());
            match control_for_marker(marker) {
                Some(control) => events.extend(self.push_control(control)),
                None => events.extend(self.push_data(marker)),
            }
        }
    }

    /// Flush whatever is buffered and close the turn.
    #[must_use]
    pub fn finish(mut self) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        if !self.done {
            let rest = std::mem::take(&mut self.buf);
            if !rest.is_empty() {
                events.extend(self.push_data(&rest));
            }
            match self.channel {
                StreamChannel::ToolJson => {
                    if let Some(blob) = self.preserved_tool() {
                        events.push(StreamEvent::Text(StreamChannel::Content, blob));
                    }
                }
                StreamChannel::Header => {
                    if let Some(blob) = self.preserved_header() {
                        events.push(StreamEvent::Text(StreamChannel::Content, blob));
                    }
                }
                _ => {}
            }
            self.clear_block();
            self.done = true;
        }
        events.push(StreamEvent::Done);
        events
    }

    /// Preserve an open tool block before a different control takes over.
    fn flush_open_tool(&mut self, events: &mut Vec<StreamEvent>) {
        if self.channel != StreamChannel::ToolJson {
            return;
        }
        if let Some(blob) = self.preserved_tool() {
            events.push(StreamEvent::Text(StreamChannel::Content, blob));
        }
        self.clear_block();
        self.channel = StreamChannel::Content;
    }

    /// Preserve header text from a block that never opened a content token.
    fn flush_orphan_header(&mut self, events: &mut Vec<StreamEvent>) {
        if self.channel != StreamChannel::Header {
            return;
        }
        if let Some(blob) = self.preserved_header() {
            events.push(StreamEvent::Text(StreamChannel::Content, blob));
        }
        self.clear_block();
    }

    /// Reset the per-block state without changing the active channel.
    fn clear_block(&mut self) {
        self.header.clear();
        self.payload.clear();
        self.header_is_model = false;
    }

    /// Header text as it would appear in the original frame.
    fn preserved_header(&self) -> Option<String> {
        if self.header.is_empty() {
            return None;
        }
        if self.header_is_model {
            Some(format!("{MSG_MODEL}{}", self.header))
        } else {
            Some(self.header.clone())
        }
    }

    /// Open tool frame as it would appear in the original output.
    fn preserved_tool(&self) -> Option<String> {
        if self.header.is_empty() && self.payload.is_empty() {
            return None;
        }
        let mut blob = String::new();
        if self.header_is_model {
            blob.push_str(MSG_MODEL);
        }
        blob.push_str(&self.header);
        blob.push_str(CONTENT_TOOL_JSON);
        blob.push_str(&self.payload);
        Some(blob)
    }
}
