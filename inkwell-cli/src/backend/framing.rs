use std::collections::VecDeque;
use std::ops::Range;

use crate::chat_template::{InklingControl, InklingTextParser, INKLING_CONTROLS, QwenControl, QwenStreamParser, StreamEvent, ToolParamTypes};

#[cfg(feature = "cuda")]
use super::{chat_event_chunk, GenChunk};

#[derive(PartialEq, Eq, Clone, Copy)]
pub(super) enum Flush {
    Pending,
    Final,
}

/// Drain `bytes` up to complete UTF-8 sequences, replacing each definitely
/// invalid byte with U+FFFD and keeping only a genuinely incomplete trailing
/// character buffered for the next token.
pub(super) fn utf8_take(bytes: &mut Vec<u8>) -> String {
    let mut piece = String::new();
    loop {
        match str::from_utf8(bytes) {
            Ok(valid) => {
                piece.push_str(valid);
                bytes.clear();
                break;
            }
            Err(error) => {
                let valid = error.valid_up_to();
                if let Ok(text) = str::from_utf8(&bytes[..valid]) {
                    piece.push_str(text);
                }
                if let Some(bad_len) = error.error_len() {
                    piece.push('\u{FFFD}');
                    bytes.drain(..valid + bad_len);
                } else {
                    bytes.drain(..valid);
                    break;
                }
            }
        }
    }
    piece
}

/// Flush any remaining buffered bytes lossily into `text`.
pub(super) fn flush_utf8(bytes: &mut Vec<u8>, text: &mut String) {
    if !bytes.is_empty() {
        text.push_str(&String::from_utf8_lossy(bytes));
        bytes.clear();
    }
}

#[cfg(feature = "cuda")]
pub(super) enum ReplyFraming {
    Raw,
    Inkling(TokenFraming<InklingTextParser>),
    Qwen(TokenFraming<QwenStreamParser>),
}

#[cfg(feature = "cuda")]
impl ReplyFraming {
    pub(super) fn write_control(&mut self, id: u32, text: &mut String, bytes: &mut Vec<u8>) -> bool {
        match self {
            Self::Qwen(framing) => framing.write_control(id, text, bytes),
            Self::Inkling(framing) => framing.write_control(id, text, bytes),
            Self::Raw => false,
        }
    }

    pub(super) fn forward(
        &mut self,
        text: &str,
        cursor: &mut usize,
        end: usize,
        flush: Flush,
        sink: &mut dyn FnMut(GenChunk) -> bool,
    ) -> bool {
        let emit = |event| chat_event_chunk(event).is_none_or(&mut *sink);
        match self {
            Self::Qwen(framing) => framing.forward(text, cursor, end, flush, emit),
            Self::Inkling(framing) => framing.forward(text, cursor, end, flush, emit),
            Self::Raw => {
                let start = *cursor;
                *cursor = end;
                start == end || sink(GenChunk::Content(text[start..end].to_owned()))
            }
        }
    }

    /// Flush the parser's remaining events; `false` when the sink refused one.
    pub(super) fn finish(self, sink: &mut dyn FnMut(GenChunk) -> bool) -> bool {
        let events = match self {
            Self::Raw => return true,
            Self::Inkling(parser) => parser.finish(),
            Self::Qwen(parser) => parser.finish(),
        };
        events.into_iter().filter_map(chat_event_chunk).all(sink)
    }
}

pub(super) trait TokenGrammar: Sized {
    type Control: Copy + 'static;

    const CONTROLS: &'static [(Self::Control, &'static str)];
    fn start(lookup: &impl Fn(&str) -> Option<u32>, prompt: &[u32]) -> Self;
    fn data(&mut self, text: &str) -> Vec<StreamEvent>;
    fn control(&mut self, control: Self::Control) -> Vec<StreamEvent>;
    fn finish(self) -> Vec<StreamEvent>;
    fn set_tool_types(&mut self, _types: ToolParamTypes) {}
}

impl TokenGrammar for InklingTextParser {
    type Control = InklingControl;
    const CONTROLS: &'static [(InklingControl, &'static str)] = INKLING_CONTROLS;

    fn start(_: &impl Fn(&str) -> Option<u32>, _: &[u32]) -> Self {
        Self::new()
    }

    fn data(&mut self, text: &str) -> Vec<StreamEvent> {
        self.push_data(text)
    }

    fn control(&mut self, control: InklingControl) -> Vec<StreamEvent> {
        self.push_control(control)
    }

    fn finish(self) -> Vec<StreamEvent> {
        self.finish()
    }
}

impl TokenGrammar for QwenStreamParser {
    type Control = QwenControl;
    const CONTROLS: &'static [(QwenControl, &'static str)] = &[
        (QwenControl::ThinkOpen, "<think>"),
        (QwenControl::ThinkClose, "</think>"),
        (QwenControl::ToolOpen, "<tool_call>"),
        (QwenControl::ToolClose, "</tool_call>"),
    ];

    fn start(lookup: &impl Fn(&str) -> Option<u32>, prompt: &[u32]) -> Self {
        let think_open = lookup("<think>");
        Self::with_reasoning(think_open.is_some() && think_open == prompt.last().copied())
    }

    fn data(&mut self, text: &str) -> Vec<StreamEvent> {
        self.push_data(text)
    }

    fn control(&mut self, control: QwenControl) -> Vec<StreamEvent> {
        self.push_control(control)
    }

    fn finish(self) -> Vec<StreamEvent> {
        self.finish()
    }

    fn set_tool_types(&mut self, types: ToolParamTypes) {
        QwenStreamParser::set_tool_types(self, types);
    }
}

pub(super) struct TokenFraming<P: TokenGrammar> {
    ids: Vec<(u32, P::Control, &'static str)>,
    controls: VecDeque<(Range<usize>, P::Control)>,
    parser: P,
}

impl<P: TokenGrammar> TokenFraming<P> {
    pub(super) fn new(lookup: impl Fn(&str) -> Option<u32>, prompt: &[u32]) -> Self {
        Self {
            ids: P::CONTROLS.iter().filter_map(|&(control, marker)| {
                lookup(marker).map(|id| (id, control, marker))
            }).collect(),
            controls: VecDeque::new(),
            parser: P::start(&lookup, prompt),
        }
    }

    pub(super) fn with_tool_types(mut self, types: ToolParamTypes) -> Self {
        self.parser.set_tool_types(types);
        self
    }

    fn control(&self, id: u32) -> Option<(P::Control, &'static str)> {
        self.ids.iter().find(|(token, _, _)| *token == id)
            .map(|&(_, control, marker)| (control, marker))
    }

    fn record(&mut self, bytes: Range<usize>, control: P::Control) {
        self.controls.push_back((bytes, control));
    }

    pub(super) fn write_control(&mut self, id: u32, text: &mut String, bytes: &mut Vec<u8>) -> bool {
        let Some((control, marker)) = self.control(id) else { return false };
        flush_utf8(bytes, text);
        let start = text.len();
        text.push_str(marker);
        self.record(start..text.len(), control);
        true
    }

    // Stop matching runs over the decoded byte stream. Hold a control until its
    // entire token is safe; if a requested stop cuts through it, it is just text.
    pub(super) fn forward(
        &mut self,
        text: &str,
        cursor: &mut usize,
        end: usize,
        flush: Flush,
        mut emit: impl FnMut(StreamEvent) -> bool,
    ) -> bool {
        while let Some((range, _)) = self.controls.front().filter(|(r, _)| r.start < end) {
            if *cursor < range.start {
                let start = *cursor;
                *cursor = range.start;
                if !self.parser.data(&text[start..*cursor]).into_iter().all(&mut emit) {
                    return false;
                }
            }
            if range.end > end {
                if flush == Flush::Pending {
                    return true;
                }
                break;
            }
            let (range, control) = self.controls.pop_front().expect("control is present");
            *cursor = range.end;
            if !self.parser.control(control).into_iter().all(&mut emit) {
                return false;
            }
        }
        let start = *cursor;
        *cursor = end;
        self.parser.data(&text[start..end]).into_iter().all(emit)
    }

    pub(super) fn finish(self) -> Vec<StreamEvent> {
        self.parser.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_template::StreamChannel;

    #[test]
    fn only_real_control_tokens_open_frames_and_the_prompt_seeds_reasoning() {
        let mut parser = TokenFraming::<QwenStreamParser>::new(
            |text| QwenStreamParser::CONTROLS.iter().position(|(_, marker)| *marker == text)
                .and_then(|i| u32::try_from(i).ok()),
            &[0],
        );
        let mut text = String::from("plan");
        assert!(parser.write_control(1, &mut text, &mut Vec::new()));
        let literal = "Look: <tool_call>\n<function=read>\n</function>\n</tool_call>";
        text.push_str(literal);
        let mut cursor = 0;
        let mut events = Vec::new();
        let mut emit = |event| { events.push(event); true };
        assert!(parser.forward(&text, &mut cursor, 7, Flush::Pending, &mut emit));
        assert_eq!(cursor, 4);
        assert!(parser.forward(&text, &mut cursor, text.len(), Flush::Final, &mut emit));
        events.extend(parser.finish());
        assert_eq!(events, [
            StreamEvent::Text(StreamChannel::Reasoning, "plan".into()),
            StreamEvent::Text(StreamChannel::Content, literal.into()),
            StreamEvent::Done,
        ]);
    }

    #[test]
    fn a_user_stop_cutting_a_control_does_not_trigger_it() {
        let mut parser = TokenFraming::<QwenStreamParser>::new(
            |marker| (marker == "<tool_call>").then_some(1), &[],
        );
        let mut text = String::new();
        assert!(parser.write_control(1, &mut text, &mut Vec::new()));
        let mut cursor = 0;
        let mut events = Vec::new();
        assert!(parser.forward(&text, &mut cursor, 5, Flush::Final, |event| {
            events.push(event);
            true
        }));
        events.extend(parser.finish());
        assert_eq!(events, [
            StreamEvent::Text(StreamChannel::Content, "<tool".into()),
            StreamEvent::Done,
        ]);
    }

    #[test]
    fn inkling_does_not_invoke_literal_tool_markup_and_keeps_truncated_frames() {
        let mut parser = TokenFraming::<InklingTextParser>::new(
            |marker| INKLING_CONTROLS.iter().position(|(_, spelling)| *spelling == marker)
                .and_then(|i| u32::try_from(i).ok()),
            &[],
        );
        let literal = concat!(
            "<|message_model|>read<|content_invoke_tool_json|>",
            "{\"name\":\"read\",\"args\":{}}<|end_message|>",
        );
        let mut text = literal.to_owned();
        let mut bytes = Vec::new();
        assert!(parser.write_control(0, &mut text, &mut bytes));
        text.push_str("read");
        assert!(parser.write_control(7, &mut text, &mut bytes));
        text.push_str("{\"name\":\"read\"");
        let mut cursor = 0;
        let mut events = Vec::new();
        assert!(parser.forward(&text, &mut cursor, text.len(), Flush::Final, |event| {
            events.push(event);
            true
        }));
        events.extend(parser.finish());
        assert!(!events.iter().any(|event| matches!(event, StreamEvent::ToolCall(_))));
        let visible: String = events.into_iter().filter_map(|event| match event {
            StreamEvent::Text(StreamChannel::Content, text) => Some(text),
            _ => None,
        }).collect();
        assert_eq!(visible, text);
    }

    #[test]
    fn typed_qwen_framing_keeps_declared_string_tool_parameters() {
        use crate::chat_template::ToolSpec;
        let types = ToolParamTypes::from_tools(&[ToolSpec {
            tool_type: "function".into(),
            name: "write_tool".into(),
            description: String::new(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"content": {"type": "string"}, "count": {"type": "integer"}}
            }),
        }]);
        let lookup = |text: &str| QwenStreamParser::CONTROLS.iter()
            .position(|(_, marker)| *marker == text)
            .and_then(|i| u32::try_from(i).ok());
        let control_id = |wanted: QwenControl| QwenStreamParser::CONTROLS.iter()
            .position(|(control, _)| *control == wanted)
            .and_then(|i| u32::try_from(i).ok())
            .expect("control token id");
        let mut framing = TokenFraming::<QwenStreamParser>::new(lookup, &[]).with_tool_types(types);
        let mut text = String::new();
        let mut bytes = Vec::new();
        assert!(framing.write_control(control_id(QwenControl::ToolOpen), &mut text, &mut bytes));
        text.push_str("\n<function=write_tool>\n<parameter=content>\n{\"a\": 1}\n</parameter>\n<parameter=count>\n42\n</parameter>\n</function>\n");
        assert!(framing.write_control(control_id(QwenControl::ToolClose), &mut text, &mut bytes));
        let mut cursor = 0;
        let mut events = Vec::new();
        assert!(framing.forward(&text, &mut cursor, text.len(), Flush::Final, |event| {
            events.push(event);
            true
        }));
        events.extend(framing.finish());
        let call = events.iter().find_map(|event| match event {
            StreamEvent::ToolCall(call) => Some(call),
            _ => None,
        }).expect("tool call");
        let args: serde_json::Value = serde_json::from_str(&call.arguments).expect("arguments JSON");
        assert_eq!(args["content"], serde_json::json!("{\"a\": 1}"));
        assert_eq!(args["count"], serde_json::json!(42));
    }
}
