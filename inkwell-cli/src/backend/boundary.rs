/// Earliest byte offset where any stop sequence starts in `text`.
pub(super) fn find_stop(text: &str, stop: &[String]) -> Option<usize> {
    stop.iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min()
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


pub(super) fn stream_boundary(text: &mut String, stop: &[String], holdback: usize) -> (usize, bool) {
    if let Some(end) = find_stop(text, stop) {
        text.truncate(end);
        (end, true)
    } else {
        (safe_flush_len(text, holdback), false)
    }
}
