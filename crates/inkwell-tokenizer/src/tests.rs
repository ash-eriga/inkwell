use super::*;
use super::load::byte_maps;

// ------------------------------------------------------------------
// Reference splitter: a naive, independent matcher for the two fixed
// rule sets. It re-derives every match position by explicit backtracking
// over the pattern's alternatives, so a transcription bug in the
// production scanner cannot hide behind the same code shape.
// ------------------------------------------------------------------

fn is_word(c: char) -> bool {
    unicode::char_class(c) & unicode::CLASS_WORD != 0
}
fn is_digit(c: char) -> bool {
    unicode::char_class(c) & unicode::CLASS_NUMBER != 0
}
fn is_space(c: char) -> bool {
    unicode::char_class(c) & unicode::CLASS_SPACE != 0
}

fn contraction(chars: &[char], at: usize) -> Option<usize> {
    let rest = &chars[at..];
    let eq = |s: &str| rest.iter().take(s.len()).collect::<String>().eq_ignore_ascii_case(s);
    for (pat, len) in [("'s", 2), ("'t", 2), ("'re", 3), ("'ve", 3), ("'m", 2), ("'ll", 3), ("'d", 2)] {
        if rest.first() == Some(&'\'') && eq(pat) {
            return Some(at + len);
        }
    }
    None
}

/// Maximal word run at `at` for one structural variant: `A*B+` or
/// `A+B*` (GPT-4o), or the plain Qwen run.
#[expect(clippy::fn_params_excessive_bools, reason = "test-only reference mirrors the two regex alternatives")]
fn word_end(chars: &[char], at: usize, gpt4o: bool, star_plus: bool) -> Option<usize> {
    if !gpt4o {
        let mut i = at;
        while i < chars.len() && is_word(chars[i]) {
            i += 1;
        }
        return (i > at).then_some(i);
    }
    let is_a = |c: char| is_word(c) && !c.is_ascii_lowercase();
    let is_b = |c: char| is_word(c) && !c.is_ascii_uppercase();
    if star_plus {
        // `A+B*`: the whole A+ head, then the B* tail.
        let mut i = at;
        while i < chars.len() && is_a(chars[i]) {
            i += 1;
        }
        if i > at {
            let mut j = i;
            while j < chars.len() && is_b(chars[j]) {
                j += 1;
            }
            return Some(j);
        }
        None
    } else {
        // `A*B+`: the A* give-back points, longest first.
        let mut i = at;
        while i < chars.len() && is_a(chars[i]) {
            i += 1;
        }
        if i < chars.len() && is_b(chars[i]) {
            let mut j = i;
            while j < chars.len() && is_b(chars[j]) {
                j += 1;
            }
            return Some(j);
        }
        let mut split = i;
        while split > at {
            split -= 1;
            if is_b(chars[split]) {
                let mut j = split;
                while j < chars.len() && is_b(chars[j]) {
                    j += 1;
                }
                return Some(j);
            }
        }
        None
    }
}

/// One alternative match at `at`, tried in the pattern's own order.
fn alt_end(pretok: PreTok, chars: &[char], at: usize) -> Option<usize> {
    let gpt4o = pretok == PreTok::Gpt4o;
    if !gpt4o {
        if let Some(end) = contraction(chars, at) {
            return Some(end);
        }
    }
    // Word alternatives: alternative 1 (`A*B+`) with the prefix consumed
    // then empty, then alternative 2 (`A+B*`) the same way — the regex's
    // own backtracking order.
    let c0 = chars[at];
    let prefixed = unicode::char_class(c0) & (unicode::CLASS_LETTER | unicode::CLASS_NUMBER) == 0
        && c0 != '\r'
        && c0 != '\n';
    let word_at = |start: usize, star_plus: bool| -> Option<usize> {
        word_end(chars, start, gpt4o, star_plus).map(|end| {
            if gpt4o {
                contraction(chars, end).unwrap_or(end)
            } else {
                end
            }
        })
    };
    // The prefix is a greedy `?`: the engine tries it consumed, then
    // empty, per alternative.
    for star_plus in [false, true] {
        for start in if prefixed { [Some(at + 1), Some(at)] } else { [Some(at), None] } {
            let Some(start) = start else { continue };
            if let Some(end) = word_at(start, star_plus) {
                return Some(end);
            }
        }
    }
    if gpt4o {
        let mut i = at;
        let mut digits = 0;
        while i < chars.len() && is_digit(chars[i]) && digits < 3 {
            i += 1;
            digits += 1;
        }
        if digits > 0 {
            return Some(i);
        }
    } else if is_digit(c0) {
        return Some(at + 1);
    }
    // Symbol run ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n/]*`.
    let is_symbol = |c: char| {
        if gpt4o {
            !is_space(c) && unicode::char_class(c) & unicode::CLASS_LETTER == 0 && !is_digit(c)
        } else {
            !is_space(c) && !is_word(c) && !is_digit(c)
        }
    };
    for (start, had_space) in [(at + usize::from(c0 == ' '), c0 == ' '), (at, false)] {
        let mut i = start;
        while i < chars.len() && is_symbol(chars[i]) {
            i += 1;
        }
        if i > start {
            while i < chars.len() && matches!(chars[i], '\r' | '\n' | '/' if gpt4o || chars[i] != '/')
            {
                i += 1;
            }
            return Some(i);
        }
        let _ = had_space;
    }
    // Whitespace alternatives.
    if !is_space(c0) {
        return None;
    }
    let mut i = at;
    let mut last_break = None;
    while i < chars.len() && is_space(chars[i]) {
        if matches!(chars[i], '\r' | '\n') {
            last_break = Some(i);
        }
        i += 1;
    }
    if let Some(j) = last_break {
        return Some(j + 1);
    }
    if i == chars.len() {
        return Some(i);
    }
    if i > at + 1 {
        return Some(i - 1);
    }
    Some(at + 1)
}

/// Reference pre-token spans over the whole string.
fn ref_spans(pretok: PreTok, s: &str) -> Vec<(usize, usize)> {
    let chars: Vec<char> = s.chars().collect();
    // Byte offsets per char position for span reporting.
    let mut offsets = Vec::with_capacity(chars.len() + 1);
    let mut off = 0usize;
    for c in &chars {
        offsets.push(off);
        off += c.len_utf8();
    }
    offsets.push(off);
    let mut spans = Vec::new();
    let mut at = 0usize;
    while at < chars.len() {
        let Some(end) = alt_end(pretok, &chars, at) else {
            let ctx: String = chars[at..(at + 8).min(chars.len())].iter().collect();
            panic!("reference splitter stalled at char {at} (rest {ctx:?}) of {s:?}");
        };
        spans.push((offsets[at], offsets[end]));
        at = end;
    }
    spans
}

/// Production pre-token spans over the whole string.
fn scan_spans(pretok: PreTok, s: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut pos = 0usize;
    while let Some(end) = pretok::split_end(pretok, s, pos) {
        spans.push((pos, end));
        pos = end;
    }
    spans
}

fn assert_splits_match(pretok: PreTok, text: &str) {
    let (r, s) = (ref_spans(pretok, text), scan_spans(pretok, text));
    assert_eq!(r, s, "splitter mismatch for {text:?} ({pretok:?})");
}

fn splitter_corpus() -> Vec<String> {
    [
        "Hello, world!",
        "it's the '90s and we're CAN'T reVert 'LL",
        "don't  can't won't 'tis",
        "1234 12 1 12345",
        "0x1F 3.14 1,000,000",
        "  leading spaces",
        "trailing spaces   ",
        "tabs\t\tand\tnewlines\n\n\nmixed \n\r\n ",
        "a\n\nb",
        "\r\n",
        "\n\n \n \n\nx",
        "function_call(arg1, arg2)",
        "x = y + z * w",
        "<html><body>hi</body></html>",
        "user@example.com",
        "http://example.com/path?q=1&r=2",
        "C:\\Users\\name\\file.txt",
        "café naïve résumé",
        "日本語のテキスト、日本語テキスト",
        "Привет мир",
        "Ελληνικά",
        "العربية",
        "עברית",
        "हिन्दी",
        "ตัวอักษรไทย",
        "한국어 텍스트",
        "混exed中English文 text",
        "emoji 👍🏽 test 🇺🇸",
        "combining marks: é áͅ ि",
        "각 hangul jamo",
        "ʼn̄固a",
        "''s '''s 's's",
        "a'b'c",
        "''",
        "'",
        "'s",
        "s'",
        " 's",
        "' s",
        "word's",
        "no\ntrailing",
        "  \n",
        "\u{a0}nbsp\u{a0}",
        "ﬀ ligature ﬁ",
        "½ ¾ numbers Ⅻ",
        "٠١٢ arabic digits",
        "foo_bar baz-qux",
        "ALLCAPS lowercase MiXeD",
        "aB Ab aA bB AA bb",
        "ẞß",
        "İı",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect()
}

#[test]
fn splitter_matches_reference_on_corpus() {
    for text in splitter_corpus() {
        for pretok in [PreTok::Gpt4o, PreTok::Qwen] {
            assert_splits_match(pretok, &text);
        }
    }
}

#[test]
fn splitter_matches_reference_on_every_short_input() {
    let alphabet: Vec<char> = "abA B's\n\r1é́".chars().collect();
    // All strings of length <= 3 over the alphabet (~1400): every
    // alternative boundary shows up in this space.
    let mut buf: Vec<char> = Vec::new();
    for &a in &alphabet {
        assert_splits_match_pair(&mut buf, a, &alphabet);
    }
}

fn assert_splits_match_pair(buf: &mut Vec<char>, a: char, alphabet: &[char]) {
    buf.push(a);
    let s: String = buf.iter().collect();
    assert_splits_match_both(&s);
    if buf.len() < 3 {
        for &b in alphabet {
            assert_splits_match_pair(buf, b, alphabet);
        }
    }
    buf.pop();
}

fn assert_splits_match_both(s: &str) {
    for pretok in [PreTok::Gpt4o, PreTok::Qwen] {
        assert_splits_match(pretok, s);
    }
}

#[test]
fn splitter_matches_reference_on_random_text() {
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let alphabet: Vec<char> = "abcxyzABC 1-' àé\n\r\t.,!中日".chars().collect();
    for _ in 0..2000 {
        let len = (next() % 40) as usize;
        let s: String = (0..len)
            .map(|_| alphabet[usize::try_from(next()).unwrap_or(0) % alphabet.len()])
            .collect();
        assert_splits_match_both(&s);
    }
}

// ------------------------------------------------------------------
// End-to-end encoding against a naive BPE reference.
// ------------------------------------------------------------------

/// Build a small synthetic tokenizer and its (naive) reference tables:
/// all 256 byte tokens (id == byte value), then `ab`, `abc`, `de`,
/// `abcde` (ids 256..), then one special. Merge `rank` produces token
/// `256 + rank`.
fn synthetic() -> (Tokenizer, Vec<(u32, u32)>) {
    let (bm, _) = byte_maps();
    let mut tokens: Vec<String> = bm.iter().map(ToString::to_string).collect();
    tokens.extend(["ab".to_owned(), "abc".to_owned(), "de".to_owned(), "abcde".to_owned(), "<|test|>".to_owned()]);
    let merges: Vec<(u32, u32)> = vec![(97, 98), (256, 99), (100, 101), (257, 258)];
    let merge_strings: Vec<String> = vec![
        "a b".to_owned(),
        "ab c".to_owned(),
        "d e".to_owned(),
        "abc de".to_owned(),
    ];
    let token_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let merge_refs: Vec<&str> = merge_strings.iter().map(String::as_str).collect();
    let tk = Tokenizer::from_tables(&token_refs, &merge_refs, PreTok::Gpt4o, None)
        .expect("synthetic tokenizer");
    (tk, merges)
}

/// Naive BPE reference: repeatedly apply the lowest-rank merge. Merge
/// `rank` produces token `256 + rank`.
fn ref_bpe(merges: &[(u32, u32)], mut syms: Vec<u32>) -> Vec<u32> {
    loop {
        let mut best: Option<(u32, usize)> = None;
        for (i, w) in syms.windows(2).enumerate() {
            if let Some(rank) = merges
                .iter()
                .position(|&(l, r)| l == w[0] && r == w[1])
            {
                let rank = u32::try_from(rank).expect("few merges");
                if best.is_none_or(|(br, _)| rank < br) {
                    best = Some((rank, i));
                }
            }
        }
        let Some((rank, i)) = best else { break };
        syms[i] = 256 + rank;
        syms.remove(i + 1);
    }
    syms
}

#[test]
fn synthetic_encode_matches_reference_bpe() {
    const SPECIAL: &str = "<|test|>";
    let (tk, merges) = synthetic();
    for text in ["abcde", "abc abc", "de de", "dabc", "e", "abcdeabcde", " <|test|>"] {
        // Plain segments (between specials) encode via the reference BPE;
        // each special passes through verbatim (id 260).
        let mut expect = Vec::new();
        let mut rest = text;
        while let Some(at) = rest.find(SPECIAL) {
            for (a, b) in scan_spans(PreTok::Gpt4o, &rest[..at]) {
                let piece = &rest[..at][a..b];
                expect.extend(ref_bpe(&merges, piece.bytes().map(u32::from).collect()));
            }
            expect.push(260);
            rest = &rest[at + SPECIAL.len()..];
        }
        for (a, b) in scan_spans(PreTok::Gpt4o, rest) {
            let piece = &rest[a..b];
            expect.extend(ref_bpe(&merges, piece.bytes().map(u32::from).collect()));
        }
        let got = tk.encode_with_special(text);
        assert_eq!(got, expect, "encode mismatch for {text:?}");
    }
}

#[test]
fn heap_bpe_does_not_merge_from_a_removed_node() {
    let (bm, _) = byte_maps();
    let mut tokens: Vec<String> = bm.iter().map(ToString::to_string).collect();
    tokens.extend(["ab", "bc", "de", "cde", "abcde"].map(str::to_owned));
    let tk = Tokenizer::from_tables(
        &tokens.iter().map(String::as_str).collect::<Vec<_>>(),
        &["a b", "b c", "d e", "c de", "ab cde"], PreTok::Gpt4o, None,
    ).unwrap();
    let text = "abcdexxxxxxxxxxxx";
    let expected = [vec![260], vec![u32::from(b'x'); 12]].concat();
    assert_eq!(tk.encode(text), expected);
}

#[test]
fn byte_map_round_trips_all_bytes() {
    let (b2c, c2b) = byte_maps();
    for (b, &c) in b2c.iter().enumerate() {
        assert_eq!(usize::from(c2b[c as usize]), b);
    }
    // 188 printable bytes keep their own code points; 68 map to U+0100+.
    assert_eq!(c2b.iter().filter(|&&x| x == u16::MAX).count(), 256);
}

#[test]
fn decode_round_trips_through_the_byte_map() {
    let (tk, _) = synthetic();
    let text = "abcde abcabc dede";
    let ids = tk.encode(text);
    assert_eq!(tk.decode(&ids).expect("decode"), text);
}

#[test]
fn specials_are_matched_verbatim_and_longest_first() {
    let (bm, _) = byte_maps();
    let mut tokens: Vec<String> = bm.iter().map(ToString::to_string).collect();
    tokens.extend(["<|a|>".to_owned(), "<|ab|>".to_owned(), "<|ab|><|a|>".to_owned()]);
    let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let tk = Tokenizer::from_tables(&refs, &[], PreTok::Gpt4o, None).expect("tk");
    // The longest special starting at a position wins, as in HF.
    let out = tk.encode_with_special("x<|ab|><|a|>y");
    assert_eq!(
        out,
        vec![
            tk.token_id("x").expect("x"),
            tk.token_id("<|ab|><|a|>").expect("longest match"),
            tk.token_id("y").expect("y"),
        ]
    );
    // A special embedded in other text still matches verbatim.
    let out = tk.encode_with_special("<|a|>!");
    assert_eq!(
        out,
        vec![tk.token_id("<|a|>").expect("a"), u32::from(b'!')]
    );
}

#[test]
fn real_qwen4_tokenizer_loads_and_encodes() {
    let path = std::path::Path::new(
        "/home/ash/models/qwen4-35b-a3b-exl3-v2-12gb/tokenizer.json",
    );
    if !path.exists() {
        eprintln!("qwen4 tokenizer.json not present; skipping");
        return;
    }
    let tk = Tokenizer::from_hf_json(path, Some("<|im_end|>")).expect("loads");
    assert_eq!(tk.vocab_size(), 248_077);
    assert_eq!(tk.eos_id(), tk.token_id("<|im_end|>"));
    // Specials pass through verbatim.
    let ids = tk.encode_with_special("<|im_start|>user\nHello, world! 你好、世界<|im_end|>");
    assert!(ids.contains(&tk.token_id("<|im_start|>").expect("im_start")));
    assert_eq!(ids.last().copied(), tk.eos_id());
    // Plain text does not contain special ids.
    let plain = tk.encode("Hello, world! This is a plain sentence.");
    assert!(!plain.contains(&tk.token_id("<|im_start|>").expect("im_start")));
    // Round trip.
    let text = "The quick brown fox jumps over the lazy dog. 1234 it's";
    assert_eq!(tk.decode(&tk.encode(text)).expect("decode"), text);
    // CJK runs (one long pre-token) exercise the heap merge path.
    let cjk = "机器学习是人工智能的一个分支";
    let ids = tk.encode(cjk);
    assert_ne!(ids, [] as [u32; 0]);
    assert_eq!(tk.decode(&ids).expect("decode"), cjk);
    // Code text.
    let code = "fn main() { let x = vec![1, 2, 3]; println!(\"{}\", x.len()); }";
    assert_eq!(tk.decode(&tk.encode(code)).expect("decode"), code);
}

#[test]
fn control_mask_word_and_vocab_boundaries() {
    assert_eq!(control_mask([0, 31, 32, 33, u32::MAX].into_iter(), 33), [0x8000_0001, 1]);
    assert_eq!(control_mask([0].into_iter(), 0), [] as [u32; 0]);
}
