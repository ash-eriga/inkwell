/// Earliest byte offset where any stop sequence starts in `text`, and which one.
/// Sequences starting at the same offset resolve to the first one listed.
fn find_stop<'a>(text: &str, stop: &'a [String]) -> Option<(usize, &'a str)> {
    stop.iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()).map(|pos| (pos, s.as_str())))
        .min_by_key(|(pos, _)| *pos)
}

/// Byte offset it is safe to stream up to: every stop sequence that could
/// still complete must stay buffered behind it.
fn safe_flush_len(text: &str, holdback: usize) -> usize {
    let mut end = text.len().saturating_sub(holdback);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    end
}

/// Incremental stop matcher over one growing reply.
///
/// Each call searches only the appended text plus the held-back tail of the
/// previous call, so a whole reply costs time linear in its length instead of
/// rescanning everything generated so far on every token.
pub(super) struct StopScanner<'a> {
    stop: &'a [String],
    /// One byte less than the longest stop sequence: the most of an unfinished
    /// match that can already be in the text.
    holdback: usize,
    /// Where the next search starts. Always a character boundary. A match
    /// starting before it would have fit entirely in the text already searched.
    pub(super) resume: usize,
}

impl<'a> StopScanner<'a> {
    pub(super) fn new(stop: &'a [String]) -> Self {
        let longest = stop.iter().map(String::len).max().unwrap_or(0);
        Self { stop, holdback: longest.saturating_sub(1), resume: 0 }
    }

    /// Streamable length of `text`, plus the stop sequence that ended it. A
    /// match truncates `text` to what precedes the sequence.
    ///
    /// Between calls `text` may only be appended to.
    pub(super) fn advance(&mut self, text: &mut String) -> (usize, Option<String>) {
        // Appending keeps `resume` a boundary. Should a caller ever shorten the
        // text instead, search all of it rather than slice out of range.
        let start = if text.is_char_boundary(self.resume) { self.resume } else { 0 };
        if let Some((offset, sequence)) = find_stop(&text[start..], self.stop) {
            let end = start + offset;
            text.truncate(end);
            return (end, Some(sequence.to_owned()));
        }
        self.resume = safe_flush_len(text, self.holdback);
        (self.resume, None)
    }
}
