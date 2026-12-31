/// Earliest byte offset where any stop sequence starts in `text`, and which one.
pub(super) fn find_stop<'a>(text: &str, stop: &'a [String]) -> Option<(usize, &'a str)> {
    stop.iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()).map(|pos| (pos, s.as_str())))
        .min_by_key(|(pos, _)| *pos)
}

/// Byte offset it is safe to stream up to: every stop sequence that could
/// still complete must stay buffered behind it.
pub(super) fn safe_flush_len(text: &str, holdback: usize) -> usize {
    let mut end = text.len().saturating_sub(holdback);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    end
}

/// Streamable length of `text`, plus the stop sequence that ended it. A match
/// truncates `text` to what precedes the sequence.
pub(super) fn stream_boundary(
    text: &mut String,
    stop: &[String],
    holdback: usize,
) -> (usize, Option<String>) {
    if let Some((end, sequence)) = find_stop(text, stop) {
        text.truncate(end);
        (end, Some(sequence.to_owned()))
    } else {
        (safe_flush_len(text, holdback), None)
    }
}
