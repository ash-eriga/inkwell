use crate::{config, FLAGS, SUBCOMMANDS, CliError, GenParams, run, unknown_runtime_env};
use super::args::{suggest, nearest, edit_distance, parse_port, parse_ctx, parse_run_opts};
use super::bench::{parse_bench, resize_prompt, bench_summary};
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

    #[test]
    fn nearest_flag_suggestion_stays_within_two_edits() {
        assert_eq!(nearest("--modle", FLAGS), Some("--model"));
        assert_eq!(nearest("--temprature", FLAGS), Some("--temperature"));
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
