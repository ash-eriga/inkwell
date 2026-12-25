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
            if stopped {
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

fn test_byte_tokenizer(extra: &[&str], eos: u32) -> inkwell_tokenizer::Tokenizer {
    let mut owned: Vec<String> = Vec::with_capacity(256 + extra.len());
    let mut n = 0_u32;
    for b in 0_u32..256 {
        let ch = if matches!(b, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff) {
            char::from_u32(b).expect("printable byte is a valid char")
        } else {
            let mapped = char::from_u32(0x100 + n).expect("byte-map char is valid");
            n += 1;
            mapped
        };
        owned.push(ch.to_string());
    }
    owned.extend(extra.iter().map(|&tok| tok.to_owned()));
    let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
    inkwell_tokenizer::Tokenizer::from_tables(&refs, &[], inkwell_tokenizer::PreTok::Qwen, Some(eos))
        .expect("synthetic byte tokenizer builds")
}

fn feed_checked(
    constraint: &mut dyn inkwell_sampler::TokenConstraint,
    vocab: &inkwell_sampler::fsm::VocabTable,
    tokens: &[u32],
) {
    let mut mask = inkwell_sampler::TokenBitmask::new(vocab.vocab_size());
    for &id in tokens {
        mask.clear();
        if constraint.fill_mask(&mut mask) {
            assert!(
                mask.allows(id),
                "token {id} ({:?}) rejected by constraint mask",
                vocab.token_bytes(id).map(String::from_utf8_lossy)
            );
        }
        constraint.advance(id);
    }
}

fn sample_read_tool() -> crate::chat_template::ToolSpec {
    crate::chat_template::ToolSpec {
        tool_type: "function".to_owned(),
        name: "read".to_owned(),
        description: "Read a file".to_owned(),
        parameters: serde_json::json!({
            "type": "object",
            "properties": { "path": { "type": "string" } },
            "required": ["path"],
            "additionalProperties": false
        }),
    }
}

#[test]
fn tokenizer_builds_qwen4_constraints_end_to_end() {
    use std::sync::Arc;
    use inkwell_sampler::fsm::ReasoningPreamble;
    use super::{build_constraint, build_vocab_table, resolve_special_tokens, ConstraintSpec};

    let qwen_tok = test_byte_tokenizer(
        &["<|im_end|>", "<|endoftext|>", "</think>", "<tool_call>", "</tool_call>"],
        256,
    );
    let qwen_special = resolve_special_tokens(
        ModelKind::Qwen4_35BA3B,
        qwen_tok.eos_id().expect("eos"),
        |name| qwen_tok.token_id(name),
        qwen_tok.special_token_ids().iter().copied(),
    );
    let qwen_vocab = Arc::new(
        build_vocab_table(qwen_tok.decoded_bytes(), qwen_tok.decoded_offsets(), qwen_special)
            .expect("qwen vocab table"),
    );

    // JsonObject with active reasoning preamble: EOS forbidden until </think>, then JSON enforced.
    let mut json_obj = build_constraint(
        Arc::clone(&qwen_vocab),
        ModelKind::Qwen4_35BA3B,
        &ConstraintSpec::JsonObject,
        ReasoningPreamble::Active,
    )
    .expect("qwen json_object");
    let mut mask = inkwell_sampler::TokenBitmask::new(qwen_vocab.vocab_size());
    assert!(json_obj.fill_mask(&mut mask));
    assert!(!mask.allows(256), "EOS must be blocked inside <think>");
    assert!(mask.allows(258), "</think> must be allowed inside <think>");
    json_obj.advance(258);
    feed_checked(json_obj.as_mut(), &qwen_vocab, &qwen_tok.encode(r#"{"ok":true}"#));
    assert!(json_obj.is_complete());

    // JsonSchema constraint.
    let schema = serde_json::json!({
        "type": "object",
        "properties": { "count": { "type": "integer" } },
        "required": ["count"],
        "additionalProperties": false
    });
    let mut json_schema = build_constraint(
        Arc::clone(&qwen_vocab),
        ModelKind::Qwen4_35BA3B,
        &ConstraintSpec::JsonSchema {
            name: Some("counter".to_owned()),
            schema,
            strict: true,
        },
        ReasoningPreamble::Inactive,
    )
    .expect("qwen json_schema");
    feed_checked(json_schema.as_mut(), &qwen_vocab, &qwen_tok.encode(r#"{"count":42}"#));
    assert!(json_schema.is_complete());

    // Qwen4 forced named tool call.
    let mut qwen_tool = build_constraint(
        Arc::clone(&qwen_vocab),
        ModelKind::Qwen4_35BA3B,
        &ConstraintSpec::ToolCall {
            tools: vec![sample_read_tool()],
            forced_name: Some("read".to_owned()),
        },
        ReasoningPreamble::Inactive,
    )
    .expect("qwen tool_call");
    let mut seq = vec![259_u32]; // <tool_call>
    seq.extend(qwen_tok.encode("\n<function=read>\n<parameter=path>\nnote.txt\n</parameter>\n</function>\n"));
    seq.push(260); // </tool_call>
    feed_checked(qwen_tool.as_mut(), &qwen_vocab, &seq);
    assert!(qwen_tool.is_complete());
}

#[test]
fn tokenizer_builds_inkling_tool_constraint_end_to_end() {
    use std::sync::Arc;
    use inkwell_sampler::fsm::ReasoningPreamble;
    use super::{build_constraint, build_vocab_table, resolve_special_tokens, ConstraintSpec};

    let ink_tok = test_byte_tokenizer(
        &["<|endoftext|>", "<|message_model|>", "<|content_invoke_tool_json|>", "<|end_message|>"],
        256,
    );
    let ink_special = resolve_special_tokens(
        ModelKind::Inkling2Mini,
        ink_tok.eos_id().expect("eos"),
        |name| ink_tok.token_id(name),
        ink_tok.special_token_ids().iter().copied(),
    );
    let ink_vocab = Arc::new(
        build_vocab_table(ink_tok.decoded_bytes(), ink_tok.decoded_offsets(), ink_special)
            .expect("inkling vocab table"),
    );

    let mut ink_tool = build_constraint(
        Arc::clone(&ink_vocab),
        ModelKind::Inkling2Mini,
        &ConstraintSpec::ToolCall {
            tools: vec![sample_read_tool()],
            forced_name: None,
        },
        ReasoningPreamble::Inactive,
    )
    .expect("inkling tool_call");
    let mut ink_seq = vec![257_u32]; // <|message_model|>
    ink_seq.extend(ink_tok.encode("read"));
    ink_seq.push(258); // <|content_invoke_tool_json|>
    ink_seq.extend(ink_tok.encode(r#"{"name":"read","args":{"path":"note.txt"}}"#));
    ink_seq.push(259); // <|end_message|>
    feed_checked(ink_tool.as_mut(), &ink_vocab, &ink_seq);
    assert!(ink_tool.is_complete());
}

#[test]
fn prompt_opens_in_thinking_only_for_template_suffix() {
    use crate::chat_template::{PromptPart, PromptPartKind};
    use super::prompt_opens_in_thinking;

    assert!(prompt_opens_in_thinking(&[PromptPart {
        kind: PromptPartKind::Template,
        text: "<|im_start|>assistant\n<think>".to_owned(),
    }]));
    assert!(!prompt_opens_in_thinking(&[PromptPart {
        kind: PromptPartKind::Template,
        text: "<|im_start|>assistant\n<think></think>".to_owned(),
    }]));
    assert!(!prompt_opens_in_thinking(&[PromptPart {
        kind: PromptPartKind::Content,
        text: "literal <think>".to_owned(),
    }]));
    assert!(prompt_opens_in_thinking(&[
        PromptPart {
            kind: PromptPartKind::Template,
            text: "<think>".to_owned(),
        },
        PromptPart {
            kind: PromptPartKind::Content,
            text: String::new(),
        },
    ]));
}

#[test]
fn validate_constraint_rejects_invalid_schemas_tools_and_missing_tokens() {
    use inkwell_sampler::fsm::ReasoningPreamble;
    use crate::chat_template::ToolSpec;
    use super::{resolve_special_tokens, validate_constraint, ConstraintSpec};

    let qwen_special = resolve_special_tokens(
        ModelKind::Qwen4_35BA3B,
        0,
        |name| match name {
            "</think>" => Some(1),
            "<tool_call>" => Some(2),
            "</tool_call>" => Some(3),
            _ => None,
        },
        [],
    );
    let no_think_special = resolve_special_tokens(ModelKind::Inkling2Mini, 0, |_| None, []);

    assert!(validate_constraint(
        ModelKind::Qwen4_35BA3B,
        &ConstraintSpec::JsonObject,
        &qwen_special,
        ReasoningPreamble::Active,
    )
    .is_ok());
    assert!(validate_constraint(
        ModelKind::Inkling2Mini,
        &ConstraintSpec::JsonObject,
        &no_think_special,
        ReasoningPreamble::Active,
    )
    .is_err());

    assert!(validate_constraint(
        ModelKind::Qwen4_35BA3B,
        &ConstraintSpec::JsonSchema {
            name: None,
            schema: serde_json::json!({ "type": "string", "pattern": "^[a-z]+$" }),
            strict: true,
        },
        &qwen_special,
        ReasoningPreamble::Inactive,
    )
    .is_err());

    assert!(validate_constraint(
        ModelKind::Qwen4_35BA3B,
        &ConstraintSpec::JsonSchema {
            name: None,
            schema: serde_json::json!({ "$defs": { "a": { "$ref": "#/$defs/a" } }, "$ref": "#/$defs/a" }),
            strict: true,
        },
        &qwen_special,
        ReasoningPreamble::Inactive,
    )
    .is_err());

    assert!(validate_constraint(
        ModelKind::Qwen4_35BA3B,
        &ConstraintSpec::ToolCall { tools: Vec::new(), forced_name: None },
        &qwen_special,
        ReasoningPreamble::Inactive,
    )
    .is_err());

    let bad_tool = ToolSpec {
        tool_type: "function".to_owned(),
        name: "bad>name".to_owned(),
        description: String::new(),
        parameters: serde_json::json!({"type": "object"}),
    };
    assert!(validate_constraint(
        ModelKind::Qwen4_35BA3B,
        &ConstraintSpec::ToolCall { tools: vec![bad_tool], forced_name: None },
        &qwen_special,
        ReasoningPreamble::Inactive,
    )
    .is_err());

    let good_tool = ToolSpec {
        tool_type: "function".to_owned(),
        name: "ping".to_owned(),
        description: String::new(),
        parameters: serde_json::json!({"type": "object"}),
    };
    assert!(validate_constraint(
        ModelKind::Qwen4_35BA3B,
        &ConstraintSpec::ToolCall {
            tools: vec![good_tool],
            forced_name: Some("missing".to_owned()),
        },
        &qwen_special,
        ReasoningPreamble::Inactive,
    )
    .is_err());
}
