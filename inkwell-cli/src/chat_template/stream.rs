use super::ToolCall;
use super::render::{MSG_MODEL, CONTENT_TEXT, CONTENT_THINKING, CONTENT_TOOL_JSON, END_MESSAGE};
use super::qwen_stream::{first_marker, partial_marker_len, parse_tool_invocation};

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

/// Action produced by feeding one generated token id to [`InklingStreamParser`].
#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenAction {
    /// Emit this token's decoded bytes on the channel.
    Emit(StreamChannel),
    /// A control token closed the active block.
    EndMessage(StreamChannel),
    /// Control token consumed internally.
    Skip,
    /// End of the assistant turn.
    Stop,
}

/// Special token ids [`InklingStreamParser`] needs, resolved once at load time so
/// a generation request never repeats the lookups.
#[expect(
    clippy::struct_field_names,
    reason = "every field holds a special token id"
)]
#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
#[derive(Debug, Clone, Copy, Default)]
pub struct InklingSpecialIds {
    /// End-of-sequence id.
    pub eos_id: u32,
    /// `<|endoftext|>` id.
    pub eot_id: Option<u32>,
    /// `<|message_model|>` id.
    pub msg_model_id: Option<u32>,
    /// `<|content_text|>` id.
    pub content_text_id: Option<u32>,
    /// `<|content_thinking|>` id.
    pub content_thinking_id: Option<u32>,
    /// `<|content_invoke_tool_json|>` id.
    pub content_invoke_tool_json_id: Option<u32>,
    /// `<|end_message|>` id.
    pub end_message_id: Option<u32>,
}

#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
impl InklingSpecialIds {
    /// Resolve every parser id through a backend's token lookup.
    #[must_use]
    pub fn resolve(backend: &dyn crate::backend::Backend) -> Self {
        Self {
            eos_id: backend.eos_id(),
            eot_id: backend.token_id("<|endoftext|>"),
            msg_model_id: backend.token_id(MSG_MODEL),
            content_text_id: backend.token_id(CONTENT_TEXT),
            content_thinking_id: backend.token_id(CONTENT_THINKING),
            content_invoke_tool_json_id: backend.token_id(CONTENT_TOOL_JSON),
            end_message_id: backend.token_id(END_MESSAGE),
        }
    }
}

/// Token-level parser for Inkling-2's `<|message_model|>` / `<|content_*|>`
/// framing. Classifies one id at a time, so a GPU backend can stream tokens
/// without decoding them first.
#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
#[derive(Debug)]
pub struct InklingStreamParser {
    /// Special ids, copied in so `feed` never does a lookup.
    pub(super) ids: InklingSpecialIds,
    /// Channel the next emitted token belongs to.
    pub(super) channel: StreamChannel,
}

#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
impl InklingStreamParser {
    /// Build a parser from already-resolved special ids.
    #[must_use]
    pub fn from_ids(ids: InklingSpecialIds) -> Self {
        Self {
            ids,
            channel: StreamChannel::Content,
        }
    }

    /// Classify one generated token id.
    pub fn feed(&mut self, id: u32) -> TokenAction {
        let ids = self.ids;
        if id == ids.eos_id || ids.eot_id == Some(id) {
            return TokenAction::Stop;
        }
        if ids.msg_model_id == Some(id) {
            self.channel = StreamChannel::Header;
            return TokenAction::Skip;
        }
        if ids.end_message_id == Some(id) {
            return TokenAction::EndMessage(self.channel);
        }
        if ids.content_thinking_id == Some(id) {
            self.channel = StreamChannel::Reasoning;
            return TokenAction::Skip;
        }
        if ids.content_text_id == Some(id) {
            self.channel = StreamChannel::Content;
            return TokenAction::Skip;
        }
        if ids.content_invoke_tool_json_id == Some(id) {
            self.channel = StreamChannel::ToolJson;
            return TokenAction::Skip;
        }
        TokenAction::Emit(self.channel)
    }
}

/// One piece of parsed generation output.
#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    /// Text for one channel.
    Text(StreamChannel, String),
    /// A complete, parsed tool invocation.
    ToolCall(ToolCall),
    /// The turn ended.
    Done,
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

/// Byte-level parser for Inkling framing over decoded text.
///
/// A backend that hands back decoded text (rather than ids) still needs the
/// header/reasoning/content split and the tool-invocation payload, so this
/// mirrors [`InklingStreamParser`] at the text level.
#[allow(dead_code)] // the P1 GPU path and the tests are its consumers
#[derive(Debug)]
pub struct InklingTextParser {
    pub(super) buf: String,
    pub(super) channel: StreamChannel,
    pub(super) header: String,
    pub(super) payload: String,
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
        }
    }

    /// Feed decoded output; returns every event that became complete.
    pub fn feed(&mut self, text: &str) -> Vec<StreamEvent> {
        self.buf.push_str(text);
        let mut events = Vec::new();
        loop {
            let Some((pos, marker)) = first_marker(&self.buf, INKLING_MARKERS) else {
                let keep = partial_marker_len(&self.buf, INKLING_MARKERS);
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
                "<|message_model|>" | "<|message_system|>" | "<|message_user|>"
                | "<|message_tool|>" => {
                    self.header.clear();
                    self.payload.clear();
                    self.channel = StreamChannel::Header;
                }
                "<|content_thinking|>" => self.channel = StreamChannel::Reasoning,
                "<|content_text|>" | "<|content_xml|>" => self.channel = StreamChannel::Content,
                "<|content_invoke_tool_json|>" => {
                    self.payload.clear();
                    self.channel = StreamChannel::ToolJson;
                }
                "<|end_message|>" => {
                    if self.channel == StreamChannel::ToolJson {
                        let header = std::mem::take(&mut self.header);
                        let payload = std::mem::take(&mut self.payload);
                        match parse_tool_invocation(StreamChannel::ToolJson, &header, &payload) {
                            Some(call) => events.push(StreamEvent::ToolCall(call)),
                            None => events.push(StreamEvent::Text(
                                StreamChannel::ToolJson,
                                payload,
                            )),
                        }
                    }
                    self.channel = StreamChannel::Content;
                }
                _ => {
                    events.push(StreamEvent::Done);
                    return events;
                }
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
            StreamChannel::Header => {
                self.header.push_str(&text);
                events.push(StreamEvent::Text(StreamChannel::Header, text));
            }
            StreamChannel::ToolJson => self.payload.push_str(&text),
            other => events.push(StreamEvent::Text(other, text)),
        }
    }
}
