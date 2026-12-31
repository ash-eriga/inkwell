use crate::{config, FLAGS, SUBCOMMANDS, CliError, GenParams, run, unknown_runtime_env};
use crate::backend::{
    BackendProvenance, DeclaredSampling, ModelSamplingConfig, SamplingConfigProvenance,
    SamplingConfigState,
};
use crate::chat_template::ChatMessage;
use crate::prepared::{
    PrepareContext, PrepareError, PreparedRequest, RequestSurface, SamplingFieldSource,
};
use super::args::{
    suggest, nearest, edit_distance, parse_port, parse_ctx, parse_run_opts,
    parse_run_opts_with_lora, apply_lora, LoraMode, LoraSelection,
};
use super::bench::{bench_prompt_ids, parse_bench, resize_prompt, bench_summary};
#[cfg(not(feature = "cuda"))]
use super::bench::bench;

#[test]
fn runtime_env_typo_and_sampling_defaults() {
    assert!(unknown_runtime_env("INKWELL_Q4_DRAFTS").unwrap().contains("did you mean INKWELL_MTP_DRAFTS?"));
    assert!(unknown_runtime_env("INKWELL_Q4_MTP_MIN_PROB").is_none());
    assert!(unknown_runtime_env("INKWELL_Q4_FILL_THREADS").is_none());
    assert!(GenParams::default().temperature > 0.0);
}

#[cfg(feature = "server")]
#[test]
fn bench_and_serve_apply_config_before_loading_backend() {
    const CHILD: &str = "INKWELL_CONFIG_COMMAND_TEST";
    let keys = ["INKWELL_Q4_VRAM_RESERVE_MB", "INKWELL_Q4_KV_MODE", "INKWELL_MTP_DRAFTS"];
    if let Some((_, mode)) = std::env::vars().find(|(key, _)| key == CHILD) {
        let (command, explicit) = mode.split_once(':').unwrap();
        let mut cfg = config::UserConfig::default();
        cfg.resources.vram_reserve_mib = 777;
        cfg.defaults.mtp_drafts = Some(4);
        cfg.save().unwrap();
        let err = run(&[command.into(), "--invalid-test-option".into()]).unwrap_err();
        assert!(err.to_string().contains("--invalid-test-option"));
        let expected = if explicit == "yes" { ["888", "fp16_vram", "2"] } else { ["777", "nvfp4_ram", "4"] };
        let env: std::collections::HashMap<_, _> = std::env::vars().collect();
        assert_eq!(keys.map(|key| env[key].as_str()), expected);
        return;
    }
    let base = std::env::temp_dir().join(format!("inkwell-config-command-{}", std::process::id()));
    for command in ["bench", "serve"] {
        for explicit in ["yes", "no"] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.args(["--exact", "cmd::tests::bench_and_serve_apply_config_before_loading_backend"])
                .env(CHILD, format!("{command}:{explicit}"))
                .env("XDG_CONFIG_HOME", base.join(format!("{command}-{explicit}")));
            for (key, value) in keys.into_iter().zip(["888", "fp16_vram", "2"]) {
                if explicit == "yes" { child.env(key, value); } else { child.env_remove(key); }
            }
            assert!(child.status().unwrap().success());
        }
    }
    std::fs::remove_dir_all(base).unwrap();
}

/// Structured `LoRA` flags are captured across every command without prematurely mutating env vars.
#[test]
fn lora_flags_reach_the_environment_from_every_command() {
    let lora = |scale: &str| args(&["--lora", "/adapters/a", "--lora-scale", scale]);

    let mut prompt = None;
    let (_, run_lora) =
        parse_run_opts_with_lora(&[lora("-0.5"), args(&["hello"])].concat(), &mut prompt).unwrap();
    assert_eq!(prompt.as_deref(), Some("hello"));
    assert_eq!(run_lora.mode, LoraMode::Explicit("/adapters/a".to_owned()));
    assert_eq!(run_lora.scale.unwrap().to_bits(), (-0.5_f32).to_bits());

    let (_, no_lora) = parse_run_opts_with_lora(&args(&["--no-lora", "hi"]), &mut None).unwrap();
    assert_eq!(no_lora.mode, LoraMode::Disabled);

    let bench_opts = parse_bench(&lora("-0.5")).unwrap();
    assert_eq!(bench_opts.lora.mode, LoraMode::Explicit("/adapters/a".to_owned()));
    assert_eq!(bench_opts.lora.scale.unwrap().to_bits(), (-0.5_f32).to_bits());
    assert_eq!(parse_bench(&args(&["--no-lora"])).unwrap().lora.mode, LoraMode::Disabled);

    #[cfg(feature = "server")]
    {
        let line = [args(&["serve"]), lora("-0.5"), args(&["--no-lora", "--invalid-test-option"])].concat();
        let err = run(&line).unwrap_err().to_string();
        assert!(err.contains("unknown flag --invalid-test-option"), "{err}");
    }
}

#[test]
fn lora_flags_reject_bad_values() {
    let cases: [(&[&str], &str); 8] = [
        (&["--lora"], "--lora needs a value"),
        (&["--lora", ""], "non-empty"),
        (&["--lora", " \t"], "non-empty"),
        (&["--lora-scale"], "--lora-scale needs a value"),
        (&["--lora-scale", "strong"], "finite number"),
        (&["--lora-scale", "NaN"], "finite number"),
        (&["--lora-scale", "-inf"], "finite number"),
        (&["--lora-scale", "1e99"], "finite number"),
    ];
    for (line, needle) in cases {
        let line = args(line);
        let err = apply_lora(&line, &mut 0, &mut LoraSelection::default()).expect_err("bad adapter flag");
        assert_eq!(err.exit_code(), 2);
        assert!(err.to_string().contains(needle), "{line:?}: {err}");
        assert!(matches!(parse_run_opts(&line, &mut None), Err(CliError::Usage(_))), "{line:?}");
        assert!(matches!(parse_bench(&line), Err(CliError::Usage(_))), "{line:?}");
    }
    let mut index = 0;
    let mut sel = LoraSelection::default();
    assert!(!apply_lora(&args(&["--loopcd", "off"]), &mut index, &mut sel).unwrap());
    assert_eq!(index, 0);
    assert_eq!(sel, LoraSelection::default());
    assert_eq!(nearest("--lroa", FLAGS), Some("--lora"));
    assert_eq!(nearest("--lora-scal", FLAGS), Some("--lora-scale"));
    assert_eq!(nearest("--no-lroa", FLAGS), Some("--no-lora"));
}

#[test]
fn bench_sampling_flags_and_inheritance() {
    let args = ["--prompt-len", "512", "--temperature", "0", "--top-k", "12",
        "--top-p", "0.5", "--min-p", "0.125", "--seed", "9", "--max-tokens", "64"]
        .map(str::to_owned);
    let opts = parse_bench(&args).unwrap();
    let defaults = GenParams { temperature: 0.875, ..GenParams::default() };
    let p = opts.params.with_model_defaults(&defaults);
    assert_eq!(opts.prompt_len, Some(512));
    assert_eq!(p.seed, Some(9));
    assert_eq!((p.top_k, p.max_tokens), (12, 64));
    assert_eq!([p.temperature, p.top_p, p.min_p].map(f32::to_bits), [0.0_f32, 0.5, 0.125].map(f32::to_bits));
    let inherited = parse_bench(&[]).unwrap().params.with_model_defaults(&defaults);
    assert_eq!(inherited.temperature.to_bits(), defaults.temperature.to_bits());
}

#[test]
fn bench_prompt_resize_preserves_framing() {
    for (n, expected) in [(8, vec![1, 2, 3, 4, 3, 5, 1, 6]), (6, vec![1, 2, 3, 5, 1, 6])] {
        assert_eq!(resize_prompt(vec![1, 2], &[3, 4], vec![5, 1, 6], n).unwrap(), expected);
    }
    assert!(resize_prompt(vec![1, 2], &[3, 4], vec![5, 1, 6], 4).is_err());
}


#[test]
fn qwen4_prompt_resize_targets_user_body_and_keeps_framing() {
    use inkwell_core::ModelKind;
    use crate::backend::{Backend, MockBackend};
    use crate::chat_template::{encode_parts, render_parts, PromptPartKind};

    let effort = crate::chat_template::parse_effort(Some("high")).expect("effort");
    let backend = MockBackend::new();
    let encode = |parts: &[crate::chat_template::PromptPart]| -> Result<Vec<u32>, CliError> {
        Ok(encode_parts(&|text, special| backend.encode(text, special), parts)?)
    };
    let render = |content: &str| {
        render_parts(
            &[ChatMessage { role: "user".to_owned(), content: content.to_owned(), ..ChatMessage::default() }],
            &[],
            effort,
            ModelKind::Qwen4_35BA3B,
        )
        .expect("render qwen4 prompt")
    };

    // Long prompt: truncate the user body to hit --prompt-len while keeping the
    // system effort framing (the previous position() picked that Content part).
    let long = "word ".repeat(240);
    let long_parts = render(&long);
    let effort_text = long_parts
        .iter()
        .find(|part| part.kind == PromptPartKind::Content && part.text != long)
        .expect("system effort instruction")
        .text
        .clone();
    assert!(effort_text.contains("Reasoning effort"));
    let body = long_parts
        .iter()
        .rposition(|part| part.kind == PromptPartKind::Content && part.text == long)
        .expect("user body part");
    assert!(body > 1, "user body must follow the system effort instruction");
    let prefix = encode(&long_parts[..body]).expect("long prefix");
    let suffix = encode(&long_parts[body + 1..]).expect("long suffix");
    let target = 512;
    assert!(target < encode(&long_parts).expect("full long prompt").len());
    let ids = bench_prompt_ids(&long_parts, &long, None, Some(target), 4096, encode).expect("resized long ids");
    assert_eq!(ids.len(), target);
    assert!(ids.starts_with(&prefix));
    assert!(ids.ends_with(&suffix));
    let effort_ids = encode(std::slice::from_ref(
        long_parts.iter().find(|part| part.kind == PromptPartKind::Content && part.text == effort_text).expect("effort part"),
    ))
    .expect("effort ids");
    assert!(prefix.windows(effort_ids.len()).any(|window| window == effort_ids.as_slice()));
    assert!(!ids[prefix.len()..target - suffix.len()]
        .windows(effort_ids.len())
        .any(|window| window == effort_ids.as_slice()));

    // Short prompt: cycle the user body, not the effort instruction, to reach
    // the exact target token count.
    let short = "hello world".to_owned();
    let short_parts = render(&short);
    let body = short_parts
        .iter()
        .rposition(|part| part.kind == PromptPartKind::Content && part.text == short)
        .expect("short user body");
    let prefix = encode(&short_parts[..body]).expect("short prefix");
    let suffix = encode(&short_parts[body + 1..]).expect("short suffix");
    let body_ids = encode(&short_parts[body..=body]).expect("short body ids");
    let target = prefix.len() + suffix.len() + body_ids.len() * 3 + 7;
    let ids = bench_prompt_ids(&short_parts, &short, None, Some(target), 4096, encode).expect("resized short ids");
    assert_eq!(ids.len(), target);
    assert!(ids.starts_with(&prefix));
    assert!(ids.ends_with(&suffix));
    assert_eq!(ids[prefix.len()..prefix.len() + body_ids.len()], body_ids);
}

#[test]
fn bench_summary_ignores_warmup() {
    let mut passes = [(0.1, 9999.0), (40.0, 600.0), (20.0, 300.0), (30.0, 900.0)];
    let (min, median, max, prefill) = bench_summary(&mut passes[1..]);
    assert_eq!([min, median, max, prefill].map(f64::to_bits),
        [20.0_f64, 30.0, 40.0, 600.0].map(f64::to_bits));
}


    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parse_port_accepts_zero_and_rejects_out_of_range() {
        assert_eq!(parse_port("0").expect("ephemeral port"), 0);
        assert_eq!(parse_port("8080").expect("port"), 8080);
        assert!(parse_port("99999").is_err());
        assert!(parse_port("http").is_err());
    }

    #[test]
    fn parse_ctx_a_positive_length() {
        assert_eq!(parse_ctx("4096").expect("ctx"), 4096);
        assert!(parse_ctx("0").is_err());
        assert!(parse_ctx("-1").is_err());
        assert!(parse_ctx("99999999999").is_err());
    }

    #[cfg(feature = "server")]
    #[test]
    fn serve_flags_parse_served_model_name_and_prefix_reuse() {
        let cfg = config::UserConfig::default();
        let defaults = super::serve::parse_serve_args(&[], &cfg).expect("defaults");
        assert_eq!(defaults.served_model_name, None);
        assert!(!defaults.allow_prefix_reuse);
        assert!(!defaults.accept_any_model);

        let parsed = super::serve::parse_serve_args(
            &args(&["--served-model-name", "local-ai-model", "--allow-prefix-reuse", "--accept-any-model"]),
            &cfg,
        )
        .expect("serve flags");
        assert_eq!(parsed.served_model_name.as_deref(), Some("local-ai-model"));
        assert!(parsed.allow_prefix_reuse);
        assert!(parsed.accept_any_model);

        let missing = super::serve::parse_serve_args(&args(&["--served-model-name"]), &cfg)
            .expect_err("missing served model name");
        assert!(missing.to_string().contains("--served-model-name needs a value"), "{missing}");
        for empty in ["", "   \t"] {
            let error = super::serve::parse_serve_args(&args(&["--served-model-name", empty]), &cfg)
                .expect_err("empty served model name");
            assert!(error.to_string().contains("--served-model-name must not be empty"), "{error}");
            assert_eq!(error.exit_code(), 2);
        }
    }

    #[test]
    fn nearest_flag_suggestion_stays_within_two_edits() {
        assert_eq!(nearest("--modle", FLAGS), Some("--model"));
        assert_eq!(nearest("--temprature", FLAGS), Some("--temperature"));
        assert_eq!(nearest("--served-model-nam", FLAGS), Some("--served-model-name"));
        assert_eq!(nearest("--allow-prefix-reus", FLAGS), Some("--allow-prefix-reuse"));
        assert_eq!(nearest("--completely-unrelated-flag", FLAGS), None);
        assert_eq!(edit_distance("serve", "serve"), 0);
        assert_eq!(edit_distance("serv", "serve"), 1);
        assert_eq!(nearest("serv", SUBCOMMANDS), Some("serve"));
        assert!(suggest("serv", SUBCOMMANDS).contains("did you mean serve?"));
    }

    #[test]
    fn run_flags_build_options_and_sampling() {
        let mut prompt = None;
        let opts = parse_run_opts(
            &args(&[
                "--model",
                "/models/inkling2",
                "--ctx",
                "8192",
                "--effort",
                "medium",
                "--max-tokens",
                "64",
                "--temperature",
                "0.5",
                "--stop",
                "END",
                "hello world",
            ]),
            &mut prompt,
        )
        .expect("parse");
        assert_eq!(opts.model.as_deref(), Some("/models/inkling2"));
        assert_eq!(opts.ctx, 8192);
        assert!((opts.effort - 0.7).abs() < f32::EPSILON);
        assert_eq!(opts.params.max_tokens, 64);
        assert_eq!(opts.params.stop, vec!["END".to_owned()]);
        assert_eq!(prompt.as_deref(), Some("hello world"));
    }

    #[test]
    fn unknown_flags_and_bad_values_are_usage_errors() {
        let mut prompt = None;
        let err = parse_run_opts(&args(&["--modle", "x"]), &mut prompt).expect_err("unknown flag");
        assert!(matches!(err, CliError::Usage(_)));
        assert!(err.to_string().contains("did you mean --model?"), "{err}");
        assert_eq!(err.exit_code(), 2);

        let mut prompt = None;
        assert!(parse_run_opts(&args(&["--ctx", "zero"]), &mut prompt).is_err());
        let mut prompt = None;
        assert!(parse_run_opts(&args(&["--stop", ""]), &mut prompt).is_err());
        assert!(matches!(
            run(&args(&["nonsense"])),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(run(&args(&["serve-metadata"])), Err(CliError::Usage(_))));
        assert!(matches!(run(&args(&["--help"])), Ok(())));
    }

    #[test]
    #[cfg(not(feature = "cuda"))]
    fn bench_does_not_fall_back_to_mock() {
        assert!(matches!(bench(&args(&["--passes", "2"])), Err(CliError::Runtime(_))));
    }

    fn loaded_context() -> PrepareContext {
        let declared = DeclaredSampling {
            do_sample: Some(true),
            temperature: Some(1.0),
            top_k: Some(20),
            top_p: Some(0.95),
            min_p: None,
        };
        let params = declared.to_params();
        let model_sampling = ModelSamplingConfig {
            params,
            provenance: SamplingConfigProvenance {
                state: SamplingConfigState::Loaded,
                path: Some("/models/qwen4/generation_config.json".to_owned()),
                error: None,
                do_sample: Some(true),
                declared_fields: vec!["do_sample", "temperature", "top_k", "top_p"],
            },
            declared: Some(declared),
        };
        let backend = BackendProvenance {
            backend: "engine",
            model_id: "qwen4-test".to_owned(),
            model_kind: "qwen4_35b_a3b",
            model_path: Some("/models/qwen4".to_owned()),
            max_ctx: 4096,
            sampling_config: model_sampling.provenance.clone(),
            runtime: None,
        };
        PrepareContext {
            backend,
            model_sampling,
            kind: inkwell_core::ModelKind::Qwen4_35BA3B,
            strict_eval: false,
        }
    }

    fn chat_message() -> Vec<ChatMessage> {
        vec![ChatMessage {
            role: "user".to_owned(),
            content: "hello".to_owned(),
            ..ChatMessage::default()
        }]
    }

    #[test]
    fn prepared_requests_share_template_sampling_and_provenance() {
        let context = loaded_context();
        let messages = chat_message();
        let requested = GenParams::default();
        let run = PreparedRequest::prepare_chat(
            &context,
            &messages,
            &[],
            0.0,
            &requested,
            RequestSurface::Run,
        )
        .unwrap();
        let serve = PreparedRequest::prepare_chat(
            &context,
            &messages,
            &[],
            0.0,
            &requested,
            RequestSurface::ServeChat,
        )
        .unwrap();
        assert_eq!(run.parts, serve.parts);
        assert_eq!(run.params.temperature.to_bits(), 1.0f32.to_bits());
        assert_eq!(run.params.top_k, 20);
        assert_eq!(run.params.top_p.to_bits(), 0.95f32.to_bits());
        assert_eq!(run.params.min_p.to_bits(), 0.05f32.to_bits());
        assert!(run.params.chat_mode);
        assert_eq!(run.stop_policy.max_tokens, run.params.max_tokens);
        let fields: Vec<_> = run
            .provenance
            .sampling
            .fields
            .iter()
            .map(|field| (field.field, field.source))
            .collect();
        assert_eq!(
            fields,
            vec![
                ("temperature", SamplingFieldSource::CheckpointConfig),
                ("top_p", SamplingFieldSource::CheckpointConfig),
                ("top_k", SamplingFieldSource::CheckpointConfig),
                ("min_p", SamplingFieldSource::EngineDefault),
            ]
        );

        let raw = PreparedRequest::prepare_raw(
            &context,
            "raw prompt".to_owned(),
            &requested,
            RequestSurface::ServeCompletion,
        )
        .unwrap();
        assert_eq!(raw.parts.len(), 1);
        assert_eq!(raw.parts[0].text, "raw prompt");
        assert!(!raw.params.chat_mode);
        assert_eq!(raw.params.top_k, 20);
        let report = run.eval_report();
        assert_eq!(report["schema"], 1);
        assert_eq!(report["surface"], "run");
        assert_eq!(report["backend"]["model_id"], "qwen4-test");
        assert_eq!(
            report["sampling"]["provenance"]["fields"][3]["source"],
            "engine_default"
        );
    }

    #[test]
    fn strict_eval_report_matches_shared_protocol() {
        let mut context = loaded_context();
        context.strict_eval = true;
        let requested = GenParams {
            max_tokens: 64,
            seed: Some(42),
            stop: vec!["</html>".to_owned()],
            ..GenParams::default()
        };
        let report = PreparedRequest::prepare_chat(
            &context,
            &chat_message(),
            &[],
            0.0,
            &requested,
            RequestSurface::Run,
        )
        .unwrap()
        .eval_report();
        assert_eq!(report["schema"], 1);
        assert_eq!(report["surface"], "run");
        assert_eq!(report["strict_eval"], true);
        assert_eq!(report["effort"], 0.0);
        assert_eq!(report["backend"]["backend"], "engine");
        assert_eq!(report["backend"]["sampling_config"]["state"], "loaded");
        assert_eq!(report["backend"]["sampling_config"]["do_sample"], true);
        let resolved = &report["sampling"]["resolved"];
        for (field, expected) in [("temperature", 1.0), ("top_p", 0.95), ("min_p", 0.05)] {
            let actual = resolved[field].as_f64().expect("numeric sampling field");
            assert!((actual - expected).abs() < 1e-6, "{field}={actual}");
        }
        assert_eq!(resolved["top_k"], 20);
        assert_eq!(resolved["max_tokens"], 64);
        assert_eq!(resolved["seed"], 42);
        assert_eq!(resolved["stop"], serde_json::json!(["</html>"]));
        assert_eq!(resolved["chat_mode"], true);
        assert_eq!(resolved["repeat_penalty"], 1.0);
        assert_eq!(resolved["presence_penalty"], 0.0);
        assert_eq!(resolved["frequency_penalty"], 0.0);
        let fields = report["sampling"]["provenance"]["fields"]
            .as_array()
            .expect("provenance fields");
        let sources: std::collections::BTreeMap<&str, &str> = fields
            .iter()
            .map(|field| {
                (
                    field["field"].as_str().expect("field name"),
                    field["source"].as_str().expect("field source"),
                )
            })
            .collect();
        assert_eq!(
            sources,
            std::collections::BTreeMap::from([
                ("temperature", "checkpoint_config"),
                ("top_p", "checkpoint_config"),
                ("top_k", "checkpoint_config"),
                ("min_p", "engine_default"),
            ])
        );
    }

    #[test]
    fn strict_eval_rejects_fallback_and_degenerate_sampling() {
        let mut context = loaded_context();
        context.strict_eval = true;
        let messages = chat_message();
        let ok = PreparedRequest::prepare_chat(
            &context,
            &messages,
            &[],
            0.0,
            &GenParams::default(),
            RequestSurface::Run,
        )
        .unwrap();
        assert!(ok.provenance.strict_eval);

        let greedy = GenParams {
            temperature: 0.0,
            sampling_overrides: 1,
            ..GenParams::default()
        };
        let err = PreparedRequest::prepare_chat(
            &context,
            &messages,
            &[],
            0.0,
            &greedy,
            RequestSurface::Run,
        )
        .expect_err("greedy is diagnostic, not strict official");
        assert!(matches!(err, PrepareError::Request(_)), "{err}");
        assert!(err.to_string().contains("temperature=0.0 from explicit"));

        let degenerate = GenParams {
            top_p: 0.0,
            sampling_overrides: 2,
            ..GenParams::default()
        };
        let err = PreparedRequest::prepare_chat(
            &context,
            &messages,
            &[],
            0.0,
            &degenerate,
            RequestSurface::Run,
        )
        .expect_err("top_p=0 collapses");
        assert!(matches!(err, PrepareError::Request(_)), "{err}");

        let top_one = GenParams { top_k: 1, sampling_overrides: 4, ..GenParams::default() };
        let err = PreparedRequest::prepare_chat(
            &context, &messages, &[], 0.0, &top_one, RequestSurface::Run,
        ).expect_err("top_k=1 is greedy regardless of temperature");
        assert!(err.to_string().contains("top_k=1 from explicit"));

        let mut missing = context.clone();
        missing.model_sampling = ModelSamplingConfig::built_in();
        missing.backend.sampling_config = missing.model_sampling.provenance.clone();
        let err = PreparedRequest::prepare_chat(
            &missing,
            &messages,
            &[],
            0.0,
            &GenParams::default(),
            RequestSurface::Run,
        )
        .expect_err("mock or missing config cannot be strict");
        assert!(matches!(err, PrepareError::ModelConfig(_)), "{err}");
        assert!(err.to_string().contains("generation_config.json"));

        let mut disabled = context.clone();
        disabled.model_sampling.provenance.do_sample = Some(false);
        disabled.backend.sampling_config = disabled.model_sampling.provenance.clone();
        let err = PreparedRequest::prepare_chat(
            &disabled,
            &messages,
            &[],
            0.0,
            &GenParams::default(),
            RequestSurface::Run,
        )
        .expect_err("do_sample=false cannot be strict");
        assert!(matches!(err, PrepareError::ModelConfig(_)), "{err}");
    }

    #[test]
    fn run_accepts_prompt_file_and_stdin_sources() {
        let mut prompt = None;
        let opts = parse_run_opts(&args(&["--prompt-file", "/tmp/prompt.txt"]), &mut prompt).unwrap();
        assert_eq!(opts.prompt_file.as_deref(), Some("/tmp/prompt.txt"));
        assert!(prompt.is_none());

        let mut prompt = None;
        let opts = parse_run_opts(&args(&["--stdin", "--strict-eval"]), &mut prompt).unwrap();
        assert!(opts.read_stdin);
        assert!(opts.strict_eval);
        assert!(prompt.is_none());

        let mut prompt = None;
        assert!(parse_run_opts(&args(&["--prompt-file", "a", "--stdin"]), &mut prompt).is_err());
        let mut prompt = None;
        assert!(parse_run_opts(&args(&["-p", "a", "--stdin"]), &mut prompt).is_err());

        let mut reader = std::io::Cursor::new(b"line one\nline two".as_slice());
        assert_eq!(
            super::run::read_prompt_from(&mut reader).unwrap(),
            "line one\nline two"
        );

        let path = std::env::temp_dir().join(format!("inkwell-prompt-file-{}", std::process::id()));
        std::fs::write(&path, "from file").unwrap();
        let path_arg = path.to_string_lossy().into_owned();
        let mut prompt = None;
        let opts = parse_run_opts(&args(&["--prompt-file", &path_arg]), &mut prompt).unwrap();
        assert_eq!(super::run::resolve_prompt(&opts, prompt).unwrap(), "from file");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn validate_profile_for_session_blocks_dedicated_on_desktop() {
        use config::MachineProfile::{Custom, Dedicated, MainDesktop};
        use crate::hardware::SessionKind::{Desktop, Headless};
        assert!(super::run::validate_profile_for_session(Dedicated, Desktop).is_err());
        assert!(super::run::validate_profile_for_session(Dedicated, Headless).is_ok());
        assert!(super::run::validate_profile_for_session(MainDesktop, Desktop).is_ok());
        assert!(super::run::validate_profile_for_session(Custom, Desktop).is_ok());
    }

    #[test]
    #[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
    fn configured_args_blocks_dedicated_in_desktop_session() {
        const CHILD: &str = "INKWELL_TEST_DEDICATED_GUARD_CHILD";
        if let Ok(mode) = std::env::var(CHILD) {
            let res = super::run::configured_args(
                &args(&["--profile", "dedicated"]),
                config::UserConfig::default(),
            );
            if mode == "desktop" {
                let err = res.expect_err("dedicated must be rejected in desktop session");
                assert!(matches!(err, CliError::Usage(_)));
            } else {
                let (_, cfg, _) = res.expect("dedicated must be accepted in headless session");
                assert_eq!(cfg.machine_profile, config::MachineProfile::Dedicated);
            }
            return;
        }
        for mode in ["desktop", "headless"] {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args(["--exact", "cmd::tests::configured_args_blocks_dedicated_in_desktop_session"])
                .env(CHILD, mode)
                .env_remove("WAYLAND_DISPLAY")
                .env_remove("DISPLAY")
                .env_remove("XDG_CURRENT_DESKTOP");
            if mode == "desktop" {
                cmd.env("WAYLAND_DISPLAY", "wayland-1");
            }
            assert!(cmd.status().unwrap().success(), "mode={mode}");
        }
    }
