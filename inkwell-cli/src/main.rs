//! Inkwell V0.2 CLI: `serve`, `run`, `bench`, `info`, `models`, and the chat
//! REPL. The HTTP surface lives behind the `server` feature so a lean build does
//! not carry it.

#[cfg(feature = "server")]
mod server;

mod backend;
mod chat_template;
mod cli_ui;
mod config;
mod hardware;
mod models;
mod onboarding;
mod theme;
mod update;

use std::fmt;
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;

use backend::{Backend, EngineError, GenParams};
use chat_template::{encode_parts, render_parts, ChatMessage};
use cli_ui::CliRunOpts;

/// Subcommands, for `--help` and for flag/command suggestions.
const SUBCOMMANDS: &[&str] = &["serve", "run", "chat", "bench", "info", "models", "setup", "profile", "update", "help"];

/// Flags `run` and `chat` accept, for the nearest-flag suggestion.
const FLAGS: &[&str] = &[
    "--profile",
    "--kv-mode",
    "--model",
    "--ctx",
    "--effort",
    "--system",
    "--prompt",
    "--no-stats",
    "--max-tokens",
    "--temperature",
    "--top-p",
    "--top-k",
    "--min-p",
    "--repeat-penalty",
    "--seed",
    "--stop",
    "--host",
    "--port",
    "--passes",
    "--help",
];

/// Why a command failed, and the exit status it maps to.
#[derive(Debug)]
enum CliError {
    /// The arguments are wrong (exit 2).
    Usage(String),
    /// The run itself failed (exit 1).
    Runtime(EngineError),
    Update(String),
}

impl CliError {
    /// Shell exit status: `2` for usage, `1` for everything else.
    const fn exit_code(&self) -> u8 {
        match self {
            Self::Usage(_) => 2,
            Self::Runtime(_) | Self::Update(_) => 1,
        }
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage(message) => write!(f, "{message}; try `inkwell --help`"),
            Self::Runtime(error) => write!(f, "{error}"),
            Self::Update(error) => write!(f, "{error}"),
        }
    }
}

impl From<EngineError> for CliError {
    fn from(error: EngineError) -> Self {
        Self::Runtime(error)
    }
}

const KNOWN_RUNTIME_ENV: &[&str] = &[
    "INKWELL_MTP_DRAFTS",
    "INKWELL_POOL_MB",
    "INKWELL_POOL_RESERVE_MB",
    "INKWELL_Q4_ATTN_ONLINE_PF",
    "INKWELL_Q4_ATTN_ONLINE_PP",
    "INKWELL_Q4_ATTN_PF_SPLITS",
    "INKWELL_Q4_DECODE_DP4A",
    "INKWELL_Q4_DN_RESIDENT",
    "INKWELL_Q4_GRAPHS",
    "INKWELL_Q4_HC_F16_DP4A",
    "INKWELL_Q4_HC_F16_GEMM",
    "INKWELL_Q4_HC_NORM_F32",
    "INKWELL_Q4_HOST_RAM_MB",
    "INKWELL_Q4_HOST_RAM_PRELOAD",
    "INKWELL_Q4_HOST_RAM_RESERVE_MB",
    "INKWELL_Q4_KEEP_RESIDENCY",
    "INKWELL_Q4_KV_CACHE",
    "INKWELL_Q4_KV_MODE",
    "INKWELL_Q4_MEMDBG",
    "INKWELL_Q4_MOE_NARROW_DP4A",
    "INKWELL_Q4_MOE_NARROW_MAX",
    "INKWELL_Q4_MOE_NARROW_MIN",
    "INKWELL_Q4_MOE_PANEL_MIN",
    "INKWELL_Q4_MOE_WIDE_GROUPED",
    "INKWELL_Q4_MOE_WIDE_GROUPED_MAX",
    "INKWELL_Q4_NOFUSED",
    "INKWELL_Q4_NO_DP",
    "INKWELL_Q4_PANEL_FUSE",
    "INKWELL_Q4_PF_ROWS",
    "INKWELL_Q4_PROFILE",
    "INKWELL_Q4_RECLAIM_MTP",
    "INKWELL_Q4_VRAM_CAP_MB",
    "INKWELL_Q4_VRAM_RESERVE_MB",
];

fn unknown_runtime_env(key: &str) -> Option<String> {
    if !["INKWELL_Q4_", "INKWELL_MTP_", "INKWELL_POOL_"].iter().any(|p| key.starts_with(p))
        || KNOWN_RUNTIME_ENV.contains(&key) { return None; }
    let hint = if key == "INKWELL_Q4_DRAFTS" { " (did you mean INKWELL_MTP_DRAFTS?)" } else { "" };
    Some(format!("unknown runtime environment variable {key}{hint}"))
}

fn check_unknown_inkwell_env_vars() {
    for (key, _) in std::env::vars_os() {
        if let Some(warning) = key.to_str().and_then(unknown_runtime_env) {
            eprintln!("inkwell: warning: {warning}");
        }
    }
}

#[test]
fn runtime_env_typo_and_sampling_defaults() {
    assert!(unknown_runtime_env("INKWELL_Q4_DRAFTS").unwrap().contains("did you mean INKWELL_MTP_DRAFTS?"));
    assert!(KNOWN_RUNTIME_ENV.iter().all(|key| unknown_runtime_env(key).is_none()));
    assert!(GenParams::default().temperature > 0.0);
}

fn main() -> ExitCode {
    check_unknown_inkwell_env_vars();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("inkwell: {error}");
            ExitCode::from(error.exit_code())
        }
    }
}

/// Dispatch one command line. A bare invocation (or a leading flag) is the REPL.
fn run(args: &[String]) -> Result<(), CliError> {
    let Some(first) = args.first().map(String::as_str) else {
        return chat(args);
    };
    let rest = &args[1..];
    match first {
        "--version" | "-V" => {
            println!("inkwell {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "-h" | "--help" | "help" => {
            print_help();
            Ok(())
        }
        "serve" => serve(rest),
        "setup" => {
            if theme::interactive() {
                onboarding::run(load_config()?).map_err(setup_error)?;
            }
            Ok(())
        }
        "profile" => profile(rest),
        "run" => run_prompt(rest),
        "bench" => bench(rest),
        "info" => info(rest),
        "models" => {
            models::print_catalog();
            Ok(())
        }
        "chat" => chat(rest),
        "update" => update::run_update(rest.iter().cloned()).map_err(CliError::Update),
        other if other.starts_with('-') => chat(args),
        other => Err(CliError::Usage(format!(
            "unknown command {other}{}",
            suggest(other, SUBCOMMANDS)
        ))),
    }
}

/// `; did you mean X?` when `word` is close to one of `known`.
fn suggest(word: &str, known: &[&str]) -> String {
    nearest(word, known).map_or_else(String::new, |near| format!("; did you mean {near}?"))
}

/// Closest entry of `known` within an edit distance of two.
fn nearest<'a>(word: &str, known: &[&'a str]) -> Option<&'a str> {
    known
        .iter()
        .map(|candidate| (*candidate, edit_distance(word, candidate)))
        .filter(|(_, distance)| *distance <= 2)
        .min_by_key(|(_, distance)| *distance)
        .map(|(candidate, _)| candidate)
}

/// Levenshtein distance, used only for suggestions.
fn edit_distance(a: &str, b: &str) -> usize {
    let b_chars: Vec<char> = b.chars().collect();
    let mut previous: Vec<usize> = (0..=b_chars.len()).collect();
    let mut current = vec![0usize; b_chars.len() + 1];
    for (row, a_char) in a.chars().enumerate() {
        current[0] = row + 1;
        for (column, b_char) in b_chars.iter().enumerate() {
            let cost = usize::from(a_char != *b_char);
            current[column + 1] = (previous[column] + cost)
                .min(previous[column + 1] + 1)
                .min(current[column] + 1);
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[b_chars.len()]
}

/// The value that follows a flag.
fn next_val(args: &[String], index: &mut usize, flag: &str) -> Result<String, CliError> {
    *index += 1;
    args.get(*index)
        .cloned()
        .ok_or_else(|| CliError::Usage(format!("{flag} needs a value")))
}

/// Parse a listen port, including `0` (the OS picks one).
#[cfg_attr(not(feature = "server"), allow(dead_code))]
fn parse_port(value: &str) -> Result<u16, CliError> {
    value.parse::<u16>().map_err(|_| {
        CliError::Usage(format!("--port must be 0-65535, got {value}"))
    })
}

/// Parse a context window length.
fn parse_ctx(value: &str) -> Result<usize, CliError> {
    match value.parse::<usize>() {
        Ok(ctx) if ctx > 0 && ctx <= 1 << 21 => Ok(ctx),
        _ => Err(CliError::Usage(format!(
            "--ctx must be 1-2097152, got {value}"
        ))),
    }
}

/// Parse a positive count.
fn parse_count(flag: &str, value: &str) -> Result<usize, CliError> {
    match value.parse::<usize>() {
        Ok(n) if n > 0 => Ok(n),
        _ => Err(CliError::Usage(format!("{flag} must be at least 1, got {value}"))),
    }
}

/// Parse a finite float.
fn parse_float(flag: &str, value: &str) -> Result<f32, CliError> {
    value
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| CliError::Usage(format!("{flag} must be a finite number, got {value}")))
}

/// `true` when `flag` is one of the sampling flags [`apply_sampling`] handles.
fn is_sampling_flag(flag: &str) -> bool {
    matches!(
        flag,
        "--max-tokens"
            | "--temperature"
            | "--top-p"
            | "--top-k"
            | "--min-p"
            | "--repeat-penalty"
            | "--seed"
            | "--stop"
    )
}

/// Apply one sampling flag.
fn apply_sampling(flag: &str, value: &str, params: &mut GenParams) -> Result<(), CliError> {
    match flag {
        "--max-tokens" => params.max_tokens = parse_count(flag, value)?,
        "--temperature" => {
            params.temperature = parse_float(flag, value)?;
            params.sampling_overrides |= 1;
        }
        "--top-p" => {
            params.top_p = parse_float(flag, value)?;
            params.sampling_overrides |= 2;
        }
        "--top-k" => {
            params.top_k = parse_count(flag, value)?;
            params.sampling_overrides |= 4;
        }
        "--min-p" => {
            params.min_p = parse_float(flag, value)?;
            params.sampling_overrides |= 8;
        }
        "--repeat-penalty" => params.repeat_penalty = parse_float(flag, value)?,
        "--seed" => {
            params.seed = Some(
                value
                    .parse::<u64>()
                    .map_err(|_| CliError::Usage(format!("--seed must be a u64, got {value}")))?,
            );
        }
        "--stop" => {
            if value.is_empty() {
                return Err(CliError::Usage(
                    "--stop must not be empty: it is a prefix of every reply".to_owned(),
                ));
            }
            params.stop.push(value.to_owned());
        }
        _ => {
            return Err(CliError::Usage(format!("unknown flag {flag}")));
        }
    }
    Ok(())
}

/// Flags shared by `run` and `chat`.
fn parse_run_opts(args: &[String], prompt: &mut Option<String>) -> Result<CliRunOpts, CliError> {
    let mut opts = CliRunOpts::default();
    let mut index = 0usize;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--model" => opts.model = Some(next_val(args, &mut index, arg)?),
            "--ctx" => opts.ctx = parse_ctx(&next_val(args, &mut index, arg)?)?,
            "--effort" => {
                let value = next_val(args, &mut index, arg)?;
                opts.effort = chat_template::parse_effort(Some(&value))
                    .map_err(|error| CliError::Usage(error.to_string()))?;
            }
            "--system" => opts.system = Some(next_val(args, &mut index, arg)?),
            "--prompt" | "-p" => *prompt = Some(next_val(args, &mut index, arg)?),
            "--no-stats" => opts.show_stats = false,
            other => {
                if is_sampling_flag(other) {
                    let value = next_val(args, &mut index, other)?;
                    apply_sampling(other, &value, &mut opts.params)?;
                } else if prompt.is_none() && !other.starts_with('-') {
                    *prompt = Some(other.to_owned());
                } else {
                    return Err(CliError::Usage(format!(
                        "unknown flag {other}{}",
                        suggest(other, FLAGS)
                    )));
                }
            }
        }
        index += 1;
    }
    Ok(opts)
}

#[expect(clippy::needless_pass_by_value, reason = "adapter for Result::map_err")]
fn setup_error(error: std::io::Error) -> CliError {
    CliError::Runtime(EngineError::Unsupported(error.to_string()))
}

fn load_config() -> Result<config::UserConfig, CliError> {
    config::UserConfig::load().map_err(setup_error)
}

fn profile(args: &[String]) -> Result<(), CliError> {
    let mut cfg = load_config()?;
    if let Some(value) = args.first().filter(|v| v.as_str() != "show") {
        let profile = config::MachineProfile::parse(value)
            .ok_or_else(|| CliError::Usage("profile expects desktop, dedicated, or show".into()))?;
        cfg.machine_profile = profile;
        cfg.resources = profile.resources();
        cfg.save().map_err(setup_error)?;
    }
    println!("{} · {} MiB VRAM reserve · {} MiB RAM reserve\n{}",
        cfg.machine_profile.label(), cfg.resources.vram_reserve_mib,
        cfg.resources.host_ram_reserve_mib, config::path().display());
    Ok(())
}

fn configured_args(args: &[String], mut cfg: config::UserConfig) -> Result<(Vec<String>, config::UserConfig), CliError> {
    let mut filtered = Vec::new();
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--profile" => {
                let value = next_val(args, &mut index, "--profile")?;
                cfg.machine_profile = config::MachineProfile::parse(&value)
                    .ok_or_else(|| CliError::Usage("--profile expects desktop or dedicated".into()))?;
                cfg.resources = cfg.machine_profile.resources();
            }
            "--kv-mode" => {
                let value = next_val(args, &mut index, "--kv-mode")?;
                if !matches!(value.as_str(), "nvfp4_ram" | "fp16_vram") {
                    return Err(CliError::Usage("--kv-mode expects nvfp4_ram or fp16_vram".into()));
                }
                std::env::set_var("INKWELL_Q4_KV_MODE", value);
            }
            _ => filtered.push(args[index].clone()),
        }
        index += 1;
    }
    cfg.apply_env_defaults();
    Ok((filtered, cfg))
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
            child.args(["--exact", "bench_and_serve_apply_config_before_loading_backend"])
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

fn configured_opts(args: &[String], prompt: &mut Option<String>, cfg: config::UserConfig) -> Result<CliRunOpts, CliError> {
    let (filtered, cfg) = configured_args(args, cfg)?;
    let mut opts = parse_run_opts(&filtered, prompt)?;
    if opts.model.is_none() {
        opts.model = cfg.defaults.model_path.as_ref().map(|p| p.to_string_lossy().into_owned());
    }
    if !filtered.iter().any(|v| v == "--ctx") {
        opts.ctx = cfg.defaults.ctx;
    }
    if !filtered.iter().any(|v| v == "--effort") {
        opts.effort = chat_template::parse_effort(Some(&cfg.defaults.effort))
            .map_err(|e| CliError::Usage(e.to_string()))?;
    }
    Ok(opts)
}

/// Load the GPU backend, or explain why this build cannot.
#[cfg(feature = "cuda")]
fn load_backend(model: Option<&str>, ctx: usize) -> Result<Box<dyn Backend>, CliError> {
    let choice = models::select_or_detect(model.map(str::to_owned))?;
    Ok(Box::new(backend::EngineBackend::load(&choice.path, ctx)?))
}

/// Builds without the engine can still bench, but cannot answer requests.
#[cfg(not(feature = "cuda"))]
fn load_backend(model: Option<&str>, ctx: usize) -> Result<Box<dyn Backend>, CliError> {
    // Validate the model argument anyway, so a typo in `--model` is reported as
    // a checkpoint problem instead of as a missing GPU.
    if model.is_some() {
        models::select_or_detect(model.map(str::to_owned))?;
    }
    let _ = ctx;
    Err(CliError::Runtime(EngineError::Unsupported(
        "this build has no GPU engine: rebuild with --features cuda and run it on a CUDA host"
            .to_owned(),
    )))
}

/// `inkwell run`: answer one prompt.
fn run_prompt(args: &[String]) -> Result<(), CliError> {
    let mut prompt = None;
    let opts = configured_opts(args, &mut prompt, load_config()?)?;
    let Some(prompt) = prompt else {
        return Err(CliError::Usage(
            "run needs a prompt: pass it as the last argument or with -p".to_owned(),
        ));
    };
    let mut backend = load_backend(opts.model.as_deref(), opts.ctx)?;
    cli_ui::run_oneshot(&opts, backend.as_mut(), &prompt)?;
    Ok(())
}

/// `inkwell chat`: the interactive REPL.
fn chat(args: &[String]) -> Result<(), CliError> {
    let mut prompt = None;
    let mut cfg = load_config()?;
    if args.is_empty() && !config::path().exists() && theme::interactive() {
        let Some(saved) = onboarding::run(cfg).map_err(setup_error)? else { return Ok(()); };
        cfg = saved;
    }
    if cfg.onboarding_complete && theme::interactive() && !args.iter().any(|arg| arg == "--model")
        && onboarding::launch_hub(&mut cfg).map_err(setup_error)?.is_none()
    {
        return Ok(());
    }
    let opts = configured_opts(args, &mut prompt, cfg)?;
    if let Some(prompt) = prompt {
        return Err(CliError::Usage(format!(
            "chat takes no prompt argument (got {prompt}); use `inkwell run` for one-shot"
        )));
    }
    if theme::interactive() {
        use std::io::Write as _;
        if let Ok(choice) = models::select_or_detect(opts.model.clone()) {
            eprintln!("{}", theme::Theme::detect().muted(&format!("Loading {}…", choice.label)));
            let _ = std::io::stderr().flush();
        }
    }
    let mut backend = load_backend(opts.model.as_deref(), opts.ctx)?;
    cli_ui::run_chat(&opts, backend.as_mut())?;
    Ok(())
}

struct BenchOpts {
    model: Option<String>,
    ctx: usize,
    passes: usize,
    warmup: usize,
    require_ram: bool,
    prompt_len: Option<usize>,
    params: GenParams,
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

fn parse_bench(args: &[String]) -> Result<BenchOpts, CliError> {
    let mut model = None;
    let mut ctx = 4096usize;
    let mut passes = 8usize;
    let mut warmup = 1usize;
    let mut require_ram = false;
    let mut prompt_len = None;
    let mut params = GenParams { max_tokens: 256, ..GenParams::default() };
    let mut index = 0usize;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--model" => model = Some(next_val(args, &mut index, arg)?),
            "--ctx" => ctx = parse_ctx(&next_val(args, &mut index, arg)?)?,
            "--warmup" => warmup = next_val(args, &mut index, arg)?.parse().map_err(|_| CliError::Usage("--warmup expects a nonnegative integer".into()))?,
            "--require-ram" => require_ram = true,
            "--passes" => passes = parse_count(arg, &next_val(args, &mut index, arg)?)?,
            "--prompt-len" => prompt_len = Some(parse_count(arg, &next_val(args, &mut index, arg)?)?),
            other if is_sampling_flag(other) => apply_sampling(other, &next_val(args, &mut index, other)?, &mut params)?,
            other => {
                return Err(CliError::Usage(format!(
                    "unknown flag {other}{}",
                    suggest(other, FLAGS)
                )))
            }
        }
        index += 1;
    }
    Ok(BenchOpts { model, ctx, passes, warmup, require_ram, prompt_len, params })
}

fn resize_prompt(prefix: Vec<u32>, body: &[u32], suffix: Vec<u32>, n: usize) -> Result<Vec<u32>, CliError> {
    let framing = prefix.len() + suffix.len();
    if n < framing || (n > framing && body.is_empty()) {
        return Err(CliError::Usage(format!("--prompt-len cannot fit the {framing}-token chat framing and user body")));
    }
    Ok(prefix.into_iter().chain(body.iter().copied().cycle().take(n - framing)).chain(suffix).collect())
}

fn bench_runtime(backend: &dyn Backend) -> Option<(usize, bool, &'static str, usize, usize, String)> {
    #[cfg(feature = "cuda")]
    { backend.runtime_summary().map(|s| (s.mtp_drafts, s.graphs_enabled, s.kv_mode, s.experts_resident, s.experts_total, s.host_ram_mode)) }
    #[cfg(not(feature = "cuda"))]
    { let _ = backend; None }
}

#[expect(clippy::fn_params_excessive_bools, reason = "mirrors the --require-ram flag")]
fn check_bench_ram(backend: &dyn Backend, require: bool) -> Result<(), CliError> {
    if !require { return Ok(()); }
    match bench_runtime(backend) {
        Some((_, _, _, resident, total, _)) if resident >= total => Ok(()),
        summary => {
            let slots = summary.map_or_else(|| "unknown".to_owned(), |(_, _, _, r, t, _)| format!("{r}/{t}"));
            let available = std::fs::read_to_string("/proc/meminfo").ok().and_then(|s| {
                s.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?.split_whitespace().next()?.parse::<u64>().ok()
            }).map_or_else(|| "unknown".to_owned(), |kb| (kb / 1024).to_string());
            Err(CliError::Usage(format!("RAM residency {slots}; MemAvailable {available} MiB. Close memory-heavy apps or run with --profile dedicated.")))
        }
    }
}

/// \`inkwell bench\`: repeated generation passes with min/median/max throughput.
fn bench(args: &[String]) -> Result<(), CliError> {
    let (args, cfg) = configured_args(args, load_config()?)?;
    let BenchOpts { model, ctx, passes, warmup, require_ram, prompt_len, params } = parse_bench(&args)?;
    let model = model.or_else(|| cfg.defaults.model_path.map(|p| p.to_string_lossy().into_owned()));
    let ctx = if args.iter().any(|v| v == "--ctx") { ctx } else { cfg.defaults.ctx };
    let mut backend = load_backend(model.as_deref(), ctx)?;
    check_bench_ram(backend.as_ref(), require_ram)?;
    let mut params = params.with_model_defaults(&backend.sampling_defaults());
    let parity = if params.temperature == 0.0 && args.windows(2).any(|pair| pair[0] == "--temperature") {
        Some(inkwell_core::official_sampling::ParityGreedy)
    } else {
        let official = inkwell_core::official_sampling::OfficialSampling::new(
            params.temperature, params.top_k, params.top_p, params.min_p,
        ).map_err(|message| CliError::Usage(message.into()))?;
        (params.temperature, params.top_k, params.top_p, params.min_p) = official.settings();
        None
    };
    let messages = [ChatMessage {
        role: "user".to_owned(),
        content: "Explain in three sentences why a KV cache makes long-context decoding cheaper than recomputing the prefix.".to_owned(),
        ..ChatMessage::default()
    }];
    let parts = render_parts(&messages, &[], 0.0, backend.model_kind())?;
    let encode = |parts: &[chat_template::PromptPart]| {
        encode_parts(&|text, special| backend.encode(text, special), parts)
    };
    let ids = if let Some(n) = prompt_len {
        if n == 0 || n >= ctx {
            return Err(CliError::Usage("--prompt-len must be positive and leave room in the context for completion".into()));
        }
        let body = parts.iter().position(|part| part.kind == chat_template::PromptPartKind::Content)
            .ok_or_else(|| CliError::Usage("benchmark template has no user body".into()))?;
        resize_prompt(encode(&parts[..body])?, &encode(&parts[body..=body])?, encode(&parts[body + 1..])?, n)?
    } else {
        encode(&parts)?
    };
    let cancel = AtomicBool::new(false);
    let (mtp, graphs, kv, resident, total, mode) = bench_runtime(backend.as_ref())
        .unwrap_or((0, false, "unknown", 0, 0, "unknown".into()));
    let graph = if graphs { "on" } else { "off" };
    println!(
        "bench {}: {} prompt tokens, {warmup} warmup + {} passes of <= {} tokens | temp={:?} top_k={} top_p={} min_p={} seed={:?} | mtp={mtp} graphs={graph} kv={kv} ram={resident}/{total} ({mode})",
        backend.model_id(),
        ids.len(),
        passes,
        params.max_tokens, params.temperature, params.top_k, params.top_p, params.min_p, params.seed
    );
    if parity.is_some() {
        eprintln!("inkwell: warning: NON-STANDARD GREEDY temp=0.0 — parity/debug only, NOT an official speed benchmark");
    }
    for pass in 0..warmup {
        let stats = backend.generate(&ids, &params, &cancel, &mut |_| true)?;
        println!("  warmup {pass}: {:.1} tok/s decode | {:.1} tok/s prefill", stats.decode_tps(), stats.prefill_tps());
        check_bench_ram(backend.as_ref(), require_ram)?;
    }
    let mut measured = Vec::with_capacity(passes);
    for pass in 0..passes {
        let stats = backend.generate(&ids, &params, &cancel, &mut |_| true)?;
        check_bench_ram(backend.as_ref(), require_ram)?;
        measured.push((stats.decode_tps(), stats.prefill_tps()));
        println!(
            "  pass {pass}: {} tok out | {:.1} tok/s decode | {:.1} tok/s prefill | {}",
            stats.completion_tokens,
            stats.decode_tps(),
            stats.prefill_tps(),
            stats.finish_reason
        );
    }
    let (min, median, max, prefill) = bench_summary(&mut measured);
    println!(
        "prefill {prefill:.1} tok/s | decode min {min:.1} / median {median:.1} / max {max:.1} tok/s over {passes} passes"
    );
    Ok(())
}

#[expect(clippy::cast_precision_loss, reason = "pass count fits in f64")]
fn bench_summary(measured: &mut [(f64, f64)]) -> (f64, f64, f64, f64) {
    let prefill = measured.iter().map(|p| p.1).sum::<f64>() / measured.len() as f64;
    measured.sort_by(|a, b| a.0.total_cmp(&b.0));
    let pick = |index: usize| measured.get(index).map_or(0.0, |p| p.0);
    (pick(0), pick(measured.len() / 2), pick(measured.len().saturating_sub(1)), prefill)
}

#[test]
fn bench_summary_ignores_warmup() {
    let mut passes = [(0.1, 9999.0), (40.0, 600.0), (20.0, 300.0), (30.0, 900.0)];
    let (min, median, max, prefill) = bench_summary(&mut passes[1..]);
    assert_eq!([min, median, max, prefill].map(f64::to_bits),
        [20.0_f64, 30.0, 40.0, 600.0].map(f64::to_bits));
}

/// `inkwell info`: what a checkpoint is, or the local catalog.
fn info(args: &[String]) -> Result<(), CliError> {
    const MIB: usize = 1024 * 1024;
    println!("{}", hardware::Hardware::probe().summary());
    profile(&[])?;
    let mut model = None;
    let mut index = 0usize;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == "--model" {
            model = Some(next_val(args, &mut index, arg)?);
        } else {
            return Err(CliError::Usage(format!(
                "unknown flag {arg}{}",
                suggest(arg, FLAGS)
            )));
        }
        index += 1;
    }
    match model {
        Some(path) => {
            let (kind, label) = models::detect_model(Path::new(&path))?;
            println!("{label}\n  kind: {kind:?}\n  path: {path}");
            // Load the engine so `info` reports what a real run would hold; a
            // build without the engine (or a load failure) stays informational.
            match load_backend(Some(&path), 4096) {
                Ok(backend) => {
                    if let Some((device, pinned)) = backend.memory_bytes() {
                        println!(
                            "  engine: {} MiB device, {} MiB pinned",
                            device / MIB,
                            pinned / MIB
                        );
                    }
                }
                Err(error) => eprintln!("  engine: not loaded ({error})"),
            }
        }
        None => models::print_catalog(),
    }
    Ok(())
}

/// `inkwell serve`: the OpenAI-compatible HTTP + SSE server.
#[cfg(feature = "server")]
fn serve(args: &[String]) -> Result<(), CliError> {
    let (args, cfg) = configured_args(args, load_config()?)?;
    let args = args.as_slice();
    let mut model = cfg.defaults.model_path.map(|p| p.to_string_lossy().into_owned());
    let mut host = "127.0.0.1".to_owned();
    let mut port = 8080u16;
    let mut ctx = cfg.defaults.ctx;
    let mut effort = cfg.defaults.effort;
    let mut index = 0usize;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--model" => model = Some(next_val(args, &mut index, arg)?),
            "--host" => host = next_val(args, &mut index, arg)?,
            "--port" => port = parse_port(&next_val(args, &mut index, arg)?)?,
            "--ctx" => ctx = parse_ctx(&next_val(args, &mut index, arg)?)?,
            "--effort" => effort = next_val(args, &mut index, arg)?,
            other => {
                return Err(CliError::Usage(format!(
                    "unknown flag {other}{}",
                    suggest(other, FLAGS)
                )))
            }
        }
        index += 1;
    }
    chat_template::parse_effort(Some(&effort)).map_err(|error| CliError::Usage(error.to_string()))?;
    let backend = load_backend(model.as_deref(), ctx)?;
    let opts = server::ServeOpts {
        model: model.unwrap_or_else(|| backend.model_id().to_owned()),
        host,
        port,
        ctx,
        default_effort: effort,
    };
    server::run_server(&opts, backend)?;
    Ok(())
}

/// `inkwell serve` in a build without the HTTP module.
#[cfg(not(feature = "server"))]
fn serve(_args: &[String]) -> Result<(), CliError> {
    Err(CliError::Usage(
        "the server requires the `server` feature: rebuild with --features server".to_owned(),
    ))
}

/// Usage text.
fn print_help() {
    println!("Setup: inkwell setup · inkwell profile [desktop|dedicated|show]\nSession overrides: --profile <desktop|dedicated> · --kv-mode <nvfp4_ram|fp16_vram>");
    println!(
        r"inkwell {version}

USAGE:
    inkwell [COMMAND] [OPTIONS]

COMMANDS:
    (none), chat   interactive REPL over stdin
    run <prompt>   answer one prompt, then exit
    bench          throughput passes (8 x 256 tokens) on a fixed prompt
    models         list local EXL3 checkpoints
    update         check, install, or roll back an Inkwell release
    info           classify one checkpoint (--model <dir>)
    serve          OpenAI-compatible HTTP + SSE server

OPTIONS:
    --model <dir>      checkpoint directory (default: the single local one)
    --ctx <n>          context window (default 4096)
    --effort <level>   none/low/medium/high/xhigh or 0.0-0.99 (default 0)
    --system <text>    system prompt
    -p, --prompt <t>   prompt, as an alternative to the positional one
    --no-stats         hide reasoning traces and the timing line
    --max-tokens <n>   tokens to generate at most
    --temperature <f>  sampling temperature (0 is greedy)
    --top-p <f>        nucleus sampling cutoff
    --top-k <n>        top-k sampling cutoff
    --min-p <f>        minimum token probability
    --repeat-penalty <f>  repetition penalty over prompt plus reply
    --seed <n>         fixed RNG seed
    --stop <text>      stop sequence (repeatable)

SERVE OPTIONS:
    --host <addr>      bind address (default 127.0.0.1)
    --port <n>         bind port (default 8080, 0 picks one)
    --effort also sets the server default when a request omits it",
        version = env!("CARGO_PKG_VERSION")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
