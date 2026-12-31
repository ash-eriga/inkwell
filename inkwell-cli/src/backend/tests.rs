use std::sync::atomic::AtomicBool;
use inkwell_core::ModelKind;
use super::types::{
    EngineError, GenParams, GenChunk, GenStats, ModelSamplingConfig, SamplingConfigState,
};
use super::mock::MockBackend;
use super::{Backend, boundary::stream_boundary};
use super::completion_budget;

#[cfg(test)]
#[test]
fn stream_stop_and_final_flush() {
    for (marker, pieces, expected) in [
        ("STOP", &["helloSTOPsuffix"][..], "hello"),
        ("STOP", &["helloST", "OPsuffix"][..], "hello"),
        ("STOP", &["hello", "ST"][..], "helloST"),
        ("終🛑", &["é🙂終", "🛑suffix"][..], "é🙂"),
    ] {
        let mut text = String::new();
        let mut streamed = 0;
        let mut actual = String::new();
        for piece in pieces {
            text.push_str(piece);
            let (safe, stopped) =
                stream_boundary(&mut text, &[marker.to_owned()], marker.len() - 1);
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

        let cancel = AtomicBool::new(true);
        let stats = backend
            .generate(&[1, 2, 3], &GenParams::default(), &cancel, &mut |_| true)
            .expect("cancelled generate is a normal reply");
        assert_eq!(stats.completion_tokens, 0);
        assert_eq!(stats.finish_reason, "stop");

        // A consumer that walks away ends the stream without an error.
        let cancel = AtomicBool::new(false);
        let stats = backend
            .generate(&[1, 2, 3], &GenParams::default(), &cancel, &mut |_| false)
            .expect("abandoned sink is a normal reply");
        assert_eq!(stats.completion_tokens, 0);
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
