//! The two pre-tokenizer rule sets V0.2 serves, as hand-written scanners
//! that reproduce their reference regex exactly (see the parity tests).

use crate::unicode::{char_at, char_class, CLASS_LETTER, CLASS_NUMBER, CLASS_SPACE, CLASS_WORD};

/// Which fixed pre-tokenizer rule set a tokenizer runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PreTok {
/// The llama.cpp GPT-4o branch (`inkling2`): case-split word runs,  `\p{N}{1,3}`, symbol runs closed by `[\r\n/]*`.
    #[default]
    Gpt4o,
    /// The Qwen2/Qwen4 pattern: contractions, word runs, one digit each.
    Qwen,
}

/// End offset of the pre-token that starts at `pos`, or `None` at the end  of `s`. Every alternative consumes at least one character, so the
/// splitter can never stall or leave a gap.
#[must_use]
pub fn split_end(pretok: PreTok, s: &str, pos: usize) -> Option<usize> {
    let c0 = char_at(s, pos)?;
    let class = char_class(c0);
    match pretok {
        PreTok::Gpt4o => gpt4o_split(s, pos, c0, class),
        PreTok::Qwen => qwen_split(s, pos, c0, class),
    }
}

/// GPT-4o alternatives 1 and 2: an optional prefix (only a mark here),  then `A*B+` / `A+B*`, then a contraction suffix.
fn gpt4o_split(s: &str, pos: usize, c0: char, class: u8) -> Option<usize> {
    let prefixed = class & (CLASS_LETTER | CLASS_NUMBER) == 0 && c0 != '\r' && c0 != '\n';
    let prefixed_at = if prefixed { Some(pos + c0.len_utf8()) } else { None };
    let starts = match prefixed_at {
        Some(at) => [Some(at), Some(pos)],
        None => [Some(pos), None],
    };
    // Alternative 1 (`A*B+`) with both prefix attempts, then alternative 2.
    for start in starts {
        if let Some(end) = start.and_then(|at| a_star_b_plus(s, at)) {
            return Some(contraction_end(s, end));
        }
    }
    for start in starts {
        if let Some(end) = start.and_then(|at| a_plus_b_star(s, at)) {
            return Some(contraction_end(s, end));
        }
    }
    whitespace_or_symbols(s, pos, c0, class, Rule::Gpt4o)
}

/// Qwen alternatives: contraction first, then `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`,  then `\p{N}`.
fn qwen_split(s: &str, pos: usize, c0: char, class: u8) -> Option<usize> {
    if let Some(end) = contraction_at(s, pos) {
        return Some(end);
    }
    // The prefix is a greedy `?`: try it consumed, then empty.
    let prefixed = class & (CLASS_LETTER | CLASS_NUMBER) == 0 && c0 != '\r' && c0 != '\n';
    let mut i = if prefixed { pos + c0.len_utf8() } else { pos };
    let word_start = i;
    while let Some(c) = char_at(s, i) {
        if char_class(c) & CLASS_WORD == 0 {
            break;
        }
        i += c.len_utf8();
    }
    if i > word_start {
        return Some(i);
    }
    if prefixed {
        // Backtrack the prefix: a mark before digits is a word pre-token on
        // its own, so the empty-prefix attempt can still match.
        let mut j = pos;
        while let Some(c) = char_at(s, j) {
            if char_class(c) & CLASS_WORD == 0 {
                break;
            }
            j += c.len_utf8();
        }
        if j > pos {
            return Some(j);
        }
    }
    // `\p{N}`: exactly one digit.
    if class & CLASS_NUMBER != 0 {
        return Some(pos + c0.len_utf8());
    }
    whitespace_or_symbols(s, pos, c0, class, Rule::Qwen)
}

/// The rule set a shared scanner stage runs.
#[derive(Debug, Clone, Copy)]
enum Rule {
    /// GPT-4o: digits in threes, symbol runs close with `[\r\n/]*`.
    Gpt4o,
    /// Qwen: symbol runs close with `[\r\n]*`.
    Qwen,
}

/// The whitespace and symbol-run alternatives, shared by both rule sets.  GPT-4o takes up to three digits first and closes runs with `[\r\n/]*`;
/// the Qwen pattern closes with `[\r\n]*`. Alternatives 5-7 are shared.
fn whitespace_or_symbols(
    s: &str,
    pos: usize,
    c0: char,
    class: u8,
    rule: Rule,
) -> Option<usize> {
    let gpt4o = matches!(rule, Rule::Gpt4o);
    if gpt4o {
        // 3: `\p{N}{1,3}`.
        let mut i = pos;
        let mut digits = 0usize;
        while digits < 3 {
            let Some(c) = char_at(s, i) else { break };
            if char_class(c) & CLASS_NUMBER == 0 {
                break;
            }
            i += c.len_utf8();
            digits += 1;
        }
        if digits > 0 {
            return Some(i);
        }
    }
    // 4: ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*` (`[\r\n/]*` on GPT-4o). GPT-4o's
    // exclusion tests `\p{L}` only, so a combining mark joins a symbol run
    // there and breaks one on the Qwen pattern.
    let stop = if gpt4o {
        CLASS_SPACE | CLASS_LETTER | CLASS_NUMBER
    } else {
        CLASS_SPACE | CLASS_WORD | CLASS_NUMBER
    };
    let mut i = if c0 == ' ' { pos + 1 } else { pos };
    while let Some(c) = char_at(s, i) {
        if char_class(c) & stop != 0 {
            break;
        }
        i += c.len_utf8();
    }
    if i > pos + usize::from(c0 == ' ') {
        let close = |c: char| {
            if gpt4o {
                c == '\r' || c == '\n' || c == '/'
            } else {
                c == '\r' || c == '\n'
            }
        };
        while matches!(char_at(s, i), Some(c) if close(c)) {
            i += 1;
        }
        return Some(i);
    }
    if class & CLASS_SPACE == 0 {
        return None;
    }
    // 5-7 all match a whitespace run; scan it once.
    let mut i = pos;
    let mut last_break = None;
    let mut last_char = pos;
    while let Some(c) = char_at(s, i) {
        if char_class(c) & CLASS_SPACE == 0 {
            break;
        }
        if c == '\r' || c == '\n' {
            last_break = Some(i);
        }
        last_char = i;
        i += c.len_utf8();
    }
    // 5: `\s*[\r\n]+` — the greedy `\s*` gives back to the last line break.
    if let Some(j) = last_break {
        return Some(j + 1);
    }
    // 6: `\s+(?!\S)` — trailing whitespace keeps every char, whitespace
    // followed by text gives back its last char.
    if i == s.len() {
        return Some(i);
    }
    if last_char > pos {
        return Some(last_char);
    }
    // 7: `\s+`, a single whitespace char followed by text.
    Some(i)
}

/// `A*B+`: a run of word characters, split so the tail is made of `B`.
fn a_star_b_plus(s: &str, pos: usize) -> Option<usize> {
    let mut i = pos;
    // The last `A` in the run that also matches `B`: the greedy `A*` gives
    // characters back from the right until `B+` can start.
    let mut split = None;
    while let Some(c) = char_at(s, i) {
        if !is_a(c) {
            break;
        }
        if is_b(c) {
            split = Some(i);
        }
        i += c.len_utf8();
    }
    let start = match char_at(s, i) {
        Some(c) if is_b(c) => i,
        _ => split?,
    };
    Some(b_run_end(s, start))
}

/// `A+B*`: a run of word characters, the head made of `A`.
fn a_plus_b_star(s: &str, pos: usize) -> Option<usize> {
    let mut i = pos;
    while let Some(c) = char_at(s, i) {
        if !is_a(c) {
            break;
        }
        i += c.len_utf8();
    }
    if i > pos {
        Some(b_run_end(s, i))
    } else {
        None
    }
}

/// End of the `B` run starting at `pos`.
fn b_run_end(s: &str, pos: usize) -> usize {
    let mut i = pos;
    while let Some(c) = char_at(s, i) {
        if !is_b(c) {
            break;
        }
        i += c.len_utf8();
    }
    i
}

/// `([^a-z])` guarded by `(?=[\p{L}\p{M}])`.
#[inline]
fn is_a(c: char) -> bool {
    char_class(c) & CLASS_WORD != 0 && !c.is_ascii_lowercase()
}

/// `([^A-Z])` guarded by `(?=[\p{L}\p{M}])`.
#[inline]
fn is_b(c: char) -> bool {
    char_class(c) & CLASS_WORD != 0 && !c.is_ascii_uppercase()
}

/// End of one of `'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d` (any case) at  `pos`, or `pos` when none matches. Used as a *suffix* by the GPT-4o word
/// alternatives and as a *standalone* alternative by the Qwen pattern.
fn contraction_end(s: &str, pos: usize) -> usize {
    let Some(rest) = s.as_bytes().get(pos..) else {
        return pos;
    };
    if rest.len() < 2 || rest[0] != b'\'' {
        return pos;
    }
    let lower = |at: usize| rest.get(at).map(u8::to_ascii_lowercase);
    match lower(1) {
        Some(b's' | b't' | b'm' | b'd') => pos + 2,
        Some(b'r' | b'v') if lower(2) == Some(b'e') => pos + 3,
        Some(b'l') if lower(2) == Some(b'l') => pos + 3,
        _ => pos,
    }
}

/// End of a standalone contraction at `pos`, or `None` (the Qwen pattern's  first alternative, which can decline to match).
fn contraction_at(s: &str, pos: usize) -> Option<usize> {
    let end = contraction_end(s, pos);
    (end > pos).then_some(end)
}
