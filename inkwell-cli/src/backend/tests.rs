use std::sync::atomic::AtomicBool;
use inkwell_core::ModelKind;
use super::types::{
    EngineError, GenParams, GenChunk, GenStats, ModelSamplingConfig, SamplingConfigState,
};
use super::mock::MockBackend;
use super::{Backend, boundary::StopScanner};
use super::completion_budget;

/// Reference matcher: rescan the whole reply, position by position.
fn naive_boundary(text: &mut String, stop: &[String]) -> (usize, Option<String>) {
    let bytes = text.as_bytes();
    let matched = (0..bytes.len()).find_map(|at| {
        stop.iter()
            .find(|s| !s.is_empty() && bytes[at..].starts_with(s.as_bytes()))
            .map(|s| (at, s.clone()))
    });
    if let Some((at, sequence)) = matched {
        text.truncate(at);
        return (at, Some(sequence));
    }
    let longest = stop.iter().map(String::len).max().unwrap_or(0);
    let limit = text.len().saturating_sub(longest.saturating_sub(1));
    let safe = (0..=limit).rev().find(|&at| text.is_char_boundary(at)).unwrap_or(0);
    (safe, None)
}

/// Feed `pieces` to the scanner and the reference in lockstep, requiring the
/// same boundary, stop sequence, and text after every piece.
fn assert_matches_reference<S: AsRef<str>>(pieces: &[S], stop: &[String]) -> (String, Option<String>) {
    let mut scanner = StopScanner::new(stop);
    let mut text = String::new();
    let mut reference = String::new();
    for (index, piece) in pieces.iter().enumerate() {
        text.push_str(piece.as_ref());
        reference.push_str(piece.as_ref());
        let actual = scanner.advance(&mut text);
        let expected = naive_boundary(&mut reference, stop);
        assert_eq!(actual, expected, "piece {index} of {reference:?}, stop {stop:?}");
        assert_eq!(text, reference, "piece {index}, stop {stop:?}");
        if actual.1.is_some() {
            return (text, actual.1);
        }
    }
    (text, None)
}

/// Pieces the decode loop appends when `text` arrives `size()` bytes per token:
/// a character split across tokens lands whole, with its last byte.
fn decoded_pieces(text: &str, mut size: impl FnMut() -> usize) -> Vec<&str> {
    let mut pieces = Vec::new();
    let (mut start, mut received) = (0, 0);
    while start < text.len() {
        received = (received + size()).min(text.len());
        let end = (start..=received).rev().find(|&at| text.is_char_boundary(at)).unwrap_or(start);
        if end > start {
            pieces.push(&text[start..end]);
            start = end;
        }
    }
    pieces
}

/// Deterministic pseudo-random numbers, so a failure always reproduces.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, limit: usize) -> usize {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        usize::try_from(self.0 >> 33).unwrap() % limit
    }
}

fn owned(stop: &[&str]) -> Vec<String> {
    stop.iter().map(|&s| s.to_owned()).collect()
}

#[test]
fn stop_scan_handles_overlaps_splits_and_ties() {
    /// Stop list, pieces, kept text, matched sequence.
    type Case<'a> = (&'a [&'a str], &'a [&'a str], &'a str, Option<&'a str>);
    let cases: &[Case<'_>] = &[
        // A failed partial match overlaps the real one.
        (&["aba"], &["ab", "aba"], "", Some("aba")),
        (&["aab"], &["a", "a", "ab"], "a", Some("aab")),
        (&["aab"], &["a", "a", "a", "b", "c"], "a", Some("aab")),
        // Split across three and more pieces, and through wide characters.
        (&["STOP"], &["x", "S", "T", "O", "P", "y"], "x", Some("STOP")),
        (&["終🛑é"], &["🙂終", "🛑", "é!"], "🙂", Some("終🛑é")),
        // The earliest start wins, whatever the list order.
        (&["late", "ear"], &["an ear, then late"], "an ", Some("ear")),
        // Equal starts resolve to the first listed sequence...
        (&["ab", "abc"], &["xabc"], "x", Some("ab")),
        (&["abc", "ab"], &["xabc"], "x", Some("abc")),
        // ...unless a shorter one completes in an earlier piece.
        (&["abc", "ab"], &["xab", "c"], "x", Some("ab")),
        // A long sequence completes late but starts before a short one.
        (&["d", "abcde"], &["abc", "de"], "", Some("abcde")),
        // Nothing to match.
        (&[], &["abc", "def"], "abcdef", None),
        (&[""], &["abc", "def"], "abcdef", None),
        (&["", "ef"], &["abc", "def"], "abcd", Some("ef")),
        (&["STOP"], &["abc", "STO"], "abcSTO", None),
    ];
    for &(stop, pieces, text, matched) in cases {
        let (actual, sequence) = assert_matches_reference(pieces, &owned(stop));
        assert_eq!(actual, text, "{pieces:?}, stop {stop:?}");
        assert_eq!(sequence.as_deref(), matched, "{pieces:?}, stop {stop:?}");
    }
}

/// Every two-letter reply of seven characters, cut in every possible way.
#[test]
fn stop_scan_matches_the_reference_for_every_split() {
    const LEN: usize = 7;
    let shapes: [&[&str]; 9] = [
        &[],
        &[""],
        &["x"],
        &["xyx"],
        &["xxy"],
        &["yx", "xyx"],
        &["xy", "xyx"],
        &["xyx", "xy"],
        &["", "xxyx", "yy"],
    ];
    for [x, y] in [["a", "b"], ["終", "🛑"], ["é", "e"]] {
        for shape in shapes {
            let stop: Vec<String> =
                shape.iter().map(|s| s.replace('x', x).replace('y', y)).collect();
            for letters in 0..1u32 << LEN {
                for cuts in 0..1u32 << (LEN - 1) {
                    let mut pieces = vec![String::new()];
                    for at in 0..LEN {
                        if at > 0 && cuts >> (at - 1) & 1 == 1 {
                            pieces.push(String::new());
                        }
                        let letter = if letters >> at & 1 == 0 { x } else { y };
                        pieces.last_mut().unwrap().push_str(letter);
                    }
                    assert_matches_reference(&pieces, &stop);
                }
            }
        }
    }
}

#[test]
fn stop_scan_matches_the_reference_on_random_unicode_and_chunk_sizes() {
    const ALPHABET: [&str; 6] = ["a", "b", "é", "終", "🛑", "\n"];
    let mut rng = Lcg(1021);
    let mut hits = 0;
    for _ in 0..3000 {
        let word = |rng: &mut Lcg, len: usize| -> String {
            (0..len).map(|_| ALPHABET[rng.below(ALPHABET.len())]).collect()
        };
        let reply_len = rng.below(48);
        let reply = word(&mut rng, reply_len);
        let stop: Vec<String> = (0..=rng.below(4))
            .map(|_| {
                let len = 1 + rng.below(5);
                word(&mut rng, len)
            })
            .collect();
        for size in 1..=4 {
            assert_matches_reference(&decoded_pieces(&reply, || size), &stop);
        }
        let random = decoded_pieces(&reply, || 1 + rng.below(11));
        let (_, matched) = assert_matches_reference(&random, &stop);
        hits += usize::from(matched.is_some());
    }
    assert!((300..2900).contains(&hits), "{hits} matches do not exercise both outcomes");
}

#[test]
fn stop_scan_work_is_linear_in_a_long_reply() {
    const PIECES: usize = 32 * 1024;
    // Every piece is four bytes, and the reply keeps nearly matching.
    let cycle = ["<|en", "d|> ", "終\n", "🛑"];
    let stop = owned(&["<|end|>🛑", "🛑🛑", "\n終"]);
    let longest = stop.iter().map(String::len).max().unwrap();
    let mut scanner = StopScanner::new(&stop);
    let mut text = String::new();
    let mut searched = 0;
    for piece in cycle.iter().cycle().take(PIECES) {
        text.push_str(piece);
        searched += text.len() - scanner.resume;
        let (safe, matched) = scanner.advance(&mut text);
        assert_eq!(matched, None);
        assert!(text.is_char_boundary(safe));
        // Rounding down to a character boundary costs at most three bytes.
        assert!(text.len() - safe <= longest - 1 + 3);
    }
    assert_eq!(text.len(), 128 * 1024);
    assert!(searched <= text.len() + PIECES * (longest + 2), "searched {searched} bytes");

    text.push_str("🛑 suffix");
    let mut reference = text.clone();
    let expected = (128 * 1024 - "🛑".len(), Some("🛑🛑".to_owned()));
    assert_eq!(scanner.advance(&mut text), expected);
    assert_eq!(naive_boundary(&mut reference, &stop), expected);
    assert_eq!(text, reference);
}

#[cfg(test)]
#[test]
fn stream_stop_and_final_flush() {
    for (marker, pieces, expected) in [
        ("STOP", &["helloSTOPsuffix"][..], "hello"),
        ("STOP", &["helloST", "OPsuffix"][..], "hello"),
        ("STOP", &["hello", "ST"][..], "helloST"),
        ("終🛑", &["é🙂終", "🛑suffix"][..], "é🙂"),
    ] {
        let stop = [marker.to_owned()];
        let mut scanner = StopScanner::new(&stop);
        let mut text = String::new();
        let mut streamed = 0;
        let mut actual = String::new();
        for piece in pieces {
            text.push_str(piece);
            let (safe, stopped) = scanner.advance(&mut text);
            actual.push_str(&text[streamed..safe]);
            streamed = safe;
            if let Some(sequence) = stopped {
                assert_eq!(sequence, marker);
                break;
            }
        }
        actual.push_str(&text[streamed..]);
        assert_eq!(actual.as_bytes(), expected.as_bytes(), "pieces: {pieces:?}");
    }
}

#[cfg(test)]
#[test]
fn completion_budget_respects_context() {
    assert_eq!(completion_budget(8, 3, 2), 2);
    assert_eq!(completion_budget(8, 7, usize::MAX), 1);
    assert_eq!(completion_budget(8, 8, 1), 0);
    assert_eq!(completion_budget(8, 3, 0), 0);
}

#[test]
fn utf8_take_replaces_invalid_bytes_and_flushes_a_trailing_partial() {
    let mut bytes = b"A\xffB".to_vec();
    assert_eq!(super::framing::utf8_take(&mut bytes), "A\u{FFFD}B");
    assert_eq!(bytes, [] as [u8; 0]);

    let mut bytes = b"ok\xff\xfeand".to_vec();
    assert_eq!(super::framing::utf8_take(&mut bytes), "ok\u{FFFD}\u{FFFD}and");
    assert_eq!(bytes, [] as [u8; 0]);

    let e = [0xC3, 0xA9];
    let mut bytes = e[..1].to_vec();
    assert_eq!(super::framing::utf8_take(&mut bytes), "");
    assert_eq!(bytes, vec![e[0]]);
    bytes.extend_from_slice(&e[1..]);
    assert_eq!(super::framing::utf8_take(&mut bytes), String::from_utf8(e.to_vec()).unwrap());
    assert_eq!(bytes, [] as [u8; 0]);

    let mut bytes = vec![b'x', 0xF0, 0x9F];
    assert_eq!(super::framing::utf8_take(&mut bytes), "x");
    assert_eq!(bytes, vec![0xF0, 0x9F]);
    let mut text = String::new();
    super::framing::flush_utf8(&mut bytes, &mut text);
    assert_eq!(text, "\u{FFFD}");
    assert_eq!(bytes, [] as [u8; 0]);
}


    fn collect(backend: &mut MockBackend, params: &GenParams) -> (String, GenStats) {
        let cancel = AtomicBool::new(false);
        let mut text = String::new();
        let stats = backend
            .generate(&[1, 2, 3], params, &cancel, &mut |chunk| {
                if let GenChunk::Content(s) = chunk {
                    text.push_str(&s);
                }
                true
            })
            .expect("mock generate");
        (text, stats)
    }

    #[test]
    fn mock_encoding_is_deterministic_and_flags_special_runs() {
        let backend = MockBackend::new();
        let plain = backend.encode("ab", false).expect("encode");
        assert_eq!(plain, vec![u32::from(b'a') + (1 << 21), u32::from(b'b') + (1 << 21)]);
        assert_eq!(plain, backend.encode("ab", false).expect("encode"));
        let special = backend.encode("ab", true).expect("encode");
        assert_eq!(
            special,
            vec![u32::from(b'a') + (1 << 20), u32::from(b'b') + (1 << 20)]
        );
        assert_ne!(plain, special, "the special flag must change the ids");
        assert_eq!(backend.encode("", true).expect("encode"), Vec::<u32>::new());
        assert_eq!(backend.eos_id(), 0);
        assert_eq!(backend.token_id("<|message_model|>"), Some(3));
        assert_eq!(backend.token_id("not-a-special-token"), None);
        assert_eq!(backend.model_kind(), ModelKind::Inkling2Mini);
    }

    #[test]
    fn mock_generate_streams_the_canned_reply() {
        let mut backend = MockBackend::new();
        let (text, stats) = collect(&mut backend, &GenParams::default());
        assert_eq!(text, "Mock reply: 3 prompt tokens.");
        assert_eq!(stats.prompt_tokens, 3);
        assert_eq!(stats.completion_tokens, 3);
        assert_eq!(stats.finish_reason, "stop");
        assert!(stats.decode_ms >= 0.0);
    }

    #[test]
    fn mock_generate_honors_max_tokens_cancel_and_stop() {
        let mut backend = MockBackend::new();
        let params = GenParams {
            max_tokens: 1,
            ..GenParams::default()
        };
        let (text, stats) = collect(&mut backend, &params);
        assert_eq!(text, "Mock reply: ");
        assert_eq!(stats.finish_reason, "length");

        let params = GenParams {
            stop: vec!["prompt".to_owned()],
            ..GenParams::default()
        };
        let (text, stats) = collect(&mut backend, &params);
        assert_eq!(text, "Mock reply: 3 ");
        assert_eq!(stats.finish_reason, "stop");
        assert_eq!(stats.stop_sequence.as_deref(), Some("prompt"));
        assert!(!stats.cancelled, "a stop sequence is not a cancellation");

        let cancel = AtomicBool::new(true);
        let stats = backend
            .generate(&[1, 2, 3], &GenParams::default(), &cancel, &mut |_| true)
            .expect("cancelled generate is a normal reply");
        assert_eq!(stats.completion_tokens, 0);
        assert_eq!(stats.finish_reason, "stop");
        assert!(stats.cancelled);

        // A consumer that walks away ends the stream without an error.
        let cancel = AtomicBool::new(false);
        let stats = backend
            .generate(&[1, 2, 3], &GenParams::default(), &cancel, &mut |_| false)
            .expect("abandoned sink is a normal reply");
        assert_eq!(stats.completion_tokens, 0);
        assert!(stats.cancelled);
    }

    #[test]
    fn mock_generate_rejects_an_empty_or_oversized_prompt() {
        let mut backend = MockBackend::new();
        let cancel = AtomicBool::new(false);
        let err = backend
            .generate(&[], &GenParams::default(), &cancel, &mut |_| true)
            .expect_err("empty prompt");
        assert_eq!(err, EngineError::EmptyPrompt);
        assert_eq!(err.http_status(), 400);
        assert_eq!(err.error_code(), "invalid_request");

        let long = vec![0u32; backend.max_ctx() + 1];
        let err = backend
            .generate(&long, &GenParams::default(), &cancel, &mut |_| true)
            .expect_err("oversized prompt");
        assert!(matches!(err, EngineError::PromptTooLong { .. }));
        assert_eq!(err.http_status(), 400);
        assert_eq!(err.error_code(), "context_length_exceeded");
    }

    #[test]
    fn engine_error_codes_match_their_status_class() {
        assert_eq!(EngineError::Cancelled.http_status(), 503);
        assert_eq!(EngineError::Cancelled.error_code(), "service_unavailable");
        assert_eq!(EngineError::Decode("x".to_owned()).http_status(), 500);
        assert_eq!(EngineError::Decode("x".to_owned()).error_code(), "internal_error");
        assert_eq!(EngineError::Internal("x").http_status(), 500);
        assert_eq!(EngineError::Internal("x").error_code(), "internal_error");
        assert_eq!(EngineError::Unsupported("x".to_owned()).http_status(), 500);
        assert_eq!(EngineError::Unsupported("x".to_owned()).error_code(), "unsupported");
        assert_eq!(
            EngineError::PromptTooLong { len: 9, max_ctx: 4 }.to_string(),
            "prompt has 9 tokens but the context window holds 4"
        );
    }
#[test]
fn generation_json_defaults_respect_explicit_zero() {
    let defaults = GenParams::from_generation_json(br#"{"temperature":1.0,"top_k":20,"top_p":0.95}"#);
    let p = GenParams { temperature: 0.0, sampling_overrides: 1, ..GenParams::default() };
    let p = p.with_model_defaults(&defaults);
    assert_eq!(p.temperature.to_bits(), 0.0f32.to_bits());
    assert_eq!(p.top_k, 20);
    assert_eq!(p.min_p.to_bits(), 0.05f32.to_bits());
}

#[test]
fn checkpoint_sampling_config_records_loaded_and_fallback_origins() {
    let base = std::env::temp_dir().join(format!("inkwell-sampling-config-{}", std::process::id()));
    let valid = base.join("valid");
    std::fs::create_dir_all(&valid).unwrap();
    std::fs::write(
        valid.join("generation_config.json"),
        r#"{"do_sample":true,"temperature":1.0,"top_k":20,"top_p":0.95}"#,
    )
    .unwrap();
    let cfg = ModelSamplingConfig::from_checkpoint(&valid);
    assert_eq!(cfg.provenance.state, SamplingConfigState::Loaded);
    assert_eq!(cfg.provenance.do_sample, Some(true));
    assert_eq!(
        cfg.provenance.declared_fields,
        vec!["do_sample", "temperature", "top_k", "top_p"]
    );
    assert!(cfg
        .provenance
        .path
        .as_deref()
        .is_some_and(|path| path.ends_with("generation_config.json")));
    assert_eq!(cfg.params.temperature.to_bits(), 1.0f32.to_bits());
    assert_eq!(cfg.params.top_k, 20);
    assert_eq!(cfg.params.top_p.to_bits(), 0.95f32.to_bits());
    assert_eq!(cfg.params.min_p.to_bits(), 0.05f32.to_bits());
    assert_eq!(cfg.declared.as_ref().and_then(|d| d.min_p), None);

    let invalid = base.join("invalid");
    std::fs::create_dir_all(&invalid).unwrap();
    std::fs::write(invalid.join("generation_config.json"), "{not json").unwrap();
    let cfg = ModelSamplingConfig::from_checkpoint(&invalid);
    assert_eq!(cfg.provenance.state, SamplingConfigState::Invalid);
    assert!(cfg.provenance.error.is_some());
    assert!(cfg.declared.is_none());
    assert_eq!(cfg.params.temperature.to_bits(), GenParams::default().temperature.to_bits());

    let missing = base.join("missing");
    let cfg = ModelSamplingConfig::from_checkpoint(&missing);
    assert_eq!(cfg.provenance.state, SamplingConfigState::Missing);
    assert!(cfg.provenance.error.is_some());
    assert!(cfg.declared.is_none());
    assert_eq!(cfg.params.top_k, GenParams::default().top_k);

    std::fs::remove_dir_all(&base).unwrap();
}
