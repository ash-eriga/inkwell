use serde::de::IgnoredAny;
use serde_json::Value;

use super::qwen_stream::{first_marker, function_header, partial_marker_len, split_line_after_gt};
use super::{StreamEvent, ToolParamTypes, ToolProgress};

pub(super) const PARAMETER_OPEN: &str = "<parameter=";
pub(super) const PARAMETER_CLOSE: &str = "\n</parameter>";
const CLOSE_MARKERS: &[&str] = &["\r\n</parameter>", PARAMETER_CLOSE];

#[derive(Debug, Default)]
enum Phase {
    #[default]
    Function,
    Seek,
    Key(usize),
    Value(Argument),
}

#[derive(Debug)]
struct Argument {
    key: String,
    start: usize,
    next_probe: usize,
    streaming_string: bool,
    opened: bool,
}

#[derive(Debug, Default)]
pub(super) struct QwenToolStream {
    phase: Phase,
    cursor: usize,
    separator: &'static str,
    tool: String,
}

impl QwenToolStream {
    pub(super) fn advance(&mut self, raw: &str, events: &mut Vec<StreamEvent>, param_types: &ToolParamTypes) {
        let mut delta = String::new();
        loop {
            match &mut self.phase {
                Phase::Function => {
                    let Some((name, body)) = function_header(raw) else { break };
                    events.push(StreamEvent::ToolProgress(ToolProgress::Begin(name.to_owned())));
                    self.tool.clear();
                    self.tool.push_str(name);
                    delta.push('{');
                    self.cursor = raw.len() - body.len();
                    self.phase = Phase::Seek;
                }
                Phase::Seek => {
                    if !self.seek_parameter(raw) { break; }
                }
                Phase::Key(start) => {
                    let Some((key, tail)) = split_line_after_gt(&raw[*start..]) else { break };
                    self.cursor = raw.len() - tail.len();
                    let string_param = param_types.is_string(&self.tool, key);
                    self.phase = Phase::Value(Argument {
                        key: key.to_owned(),
                        start: self.cursor,
                        next_probe: 1,
                        streaming_string: string_param,
                        opened: false,
                    });
                }
                Phase::Value(argument) => {
                    let tail = &raw[self.cursor..];
                    let close = first_marker(tail, CLOSE_MARKERS);
                    let end = self.cursor + close.map_or_else(
                        || tail.len() - partial_marker_len(tail, CLOSE_MARKERS),
                        |(pos, _)| pos,
                    );
                    argument.advance(raw, self.cursor, end, close.map(|(_, marker)| marker),
                                     &mut self.separator, &mut delta);
                    let Some((_, marker)) = close else {
                        self.cursor = end;
                        break;
                    };
                    self.cursor = end + marker.len();
                    self.phase = Phase::Seek;
                }
            }
        }
        if !delta.is_empty() {
            events.push(StreamEvent::ToolProgress(ToolProgress::Arguments(delta)));
        }
    }

    fn seek_parameter(&mut self, raw: &str) -> bool {
        let tail = &raw[self.cursor..];
        // The body boundary counts as a newline, as does an actual LF.
        if self.cursor > 0 && raw.as_bytes()[self.cursor - 1] == b'\n' {
            if tail.starts_with(PARAMETER_OPEN) {
                self.phase = Phase::Key(self.cursor + PARAMETER_OPEN.len());
                return true;
            }
            if PARAMETER_OPEN.starts_with(tail) {
                return false;
            }
        }
        while let Some(line) = raw[self.cursor..].find('\n') {
            self.cursor += line + 1;
            let tail = &raw[self.cursor..];
            if tail.starts_with(PARAMETER_OPEN) {
                self.phase = Phase::Key(self.cursor + PARAMETER_OPEN.len());
                return true;
            }
            if PARAMETER_OPEN.starts_with(tail) {
                return false;
            }
        }
        self.cursor = raw.len();
        false
    }

    pub(super) fn abort(&self, events: &mut Vec<StreamEvent>) {
        if !matches!(self.phase, Phase::Function) {
            let closing = if self.incomplete_field() { "\"}" } else { "}" };
            events.push(StreamEvent::ToolProgress(ToolProgress::Abort(closing)));
        }
    }

    pub(super) fn incomplete_field(&self) -> bool {
        matches!(&self.phase, Phase::Value(argument) if argument.streaming_string && argument.opened)
    }
}

impl Argument {
    fn advance(
        &mut self,
        raw: &str,
        cursor: usize,
        end: usize,
        marker: Option<&str>,
        separator: &mut &'static str,
        delta: &mut String,
    ) {
        if self.streaming_string {
            if !self.opened {
                self.write_key(separator, delta);
                delta.push('"');
                self.opened = true;
            }
            push_escaped(delta, &raw[cursor..end]);
            if marker.is_some() {
                delta.push('"');
            }
            return;
        }
        let value = &raw[self.start..end];
        if marker.is_some() {
            self.write_key(separator, delta);
            let parsed = serde_json::from_str::<Value>(value)
                .unwrap_or_else(|_| Value::String(value.to_owned()));
            delta.push_str(&parsed.to_string());
        } else if value.len() >= self.next_probe {
            // JSON-like prefixes may still become typed values. Probe syntax
            // without number coercion and amortize repeated probes on long JSON.
            self.next_probe = value.len().saturating_mul(2);
            if cannot_be_json_prefix(value) {
                self.write_key(separator, delta);
                self.streaming_string = true;
                self.opened = true;
                delta.push('"');
                push_escaped(delta, value);
            }
        }
    }

    fn write_key(&self, separator: &mut &'static str, delta: &mut String) {
        delta.push_str(std::mem::replace(separator, ","));
        delta.push_str(&serde_json::to_string(&self.key).expect("keys are JSON strings"));
        delta.push(':');
    }
}

fn cannot_be_json_prefix(value: &str) -> bool {
    serde_json::from_str::<IgnoredAny>(value).is_err_and(|error| {
        // IgnoredAny reports some truncated numbers (e.g. `0.`) as syntax
        // errors, not EOF. Only commit once the error is before the input end.
        let (lines, column) = value.bytes().fold((1, 0), |(line, column), byte| {
            if byte == b'\n' { (line + 1, 0) } else { (line, column + 1) }
        });
        error.is_syntax() && (error.line(), error.column()) < (lines, column)
    })
}

fn push_escaped(delta: &mut String, text: &str) {
    let quoted = serde_json::to_string(text).expect("text is a JSON string");
    delta.push_str(&quoted[1..quoted.len() - 1]);
}
