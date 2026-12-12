//! Inkwell V0.2 CLI: `serve`, `run`, `bench`, `info`, `models`, and the chat
//! REPL. The HTTP surface lives behind the `server` feature so a lean build does
//! not carry it.

#[cfg(feature = "server")]
mod server;

mod backend;
mod chat_template;
mod cli_ui;
mod models;

use std::fmt;
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;

use backend::{Backend, EngineError, GenParams};
use chat_template::{encode_parts, render_parts, ChatMessage};
use cli_ui::CliRunOpts;

/// Subcommands, for `--help` and for flag/command suggestions.
const SUBCOMMANDS: &[&str] = &["serve", "run", "chat", "bench", "info", "models", "help"];

/// Flags `run` and `chat` accept, for the nearest-flag suggestion.
const FLAGS: &[&str] = &[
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
}

impl CliError {
    /// Shell exit status: `2` for usage, `1` for everything else.
    const fn exit_code(&self) -> u8 {
        match self {
            Self::Usage(_) => 2,
            Self::Runtime(_) => 1,
        }
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage(message) => write!(f, "{message}; try `inkwell --help`"),
            Self::Runtime(error) => write!(f, "{error}"),
        }
    }
}

impl From<EngineError> for CliError {
    fn from(error: EngineError) -> Self {
        Self::Runtime(error)
    }
}

fn main() -> ExitCode {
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
        "-h" | "--help" | "help" => {
            print_help();
            Ok(())
        }
        "serve" => serve(rest),
        "run" => run_prompt(rest),
        "bench" => bench(rest),
        "info" => info(rest),
        "models" => {
            models::print_catalog();
            Ok(())
        }
        "chat" => chat(rest),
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
        "--temperature" => params.temperature = parse_float(flag, value)?,
        "--top-p" => params.top_p = parse_float(flag, value)?,
        "--top-k" => params.top_k = parse_count(flag, value)?,
        "--min-p" => params.min_p = parse_float(flag, value)?,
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
    let opts = parse_run_opts(args, &mut prompt)?;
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
    let opts = parse_run_opts(args, &mut prompt)?;
    if let Some(prompt) = prompt {
        return Err(CliError::Usage(format!(
            "chat takes no prompt argument (got {prompt}); use `inkwell run` for one-shot"
        )));
    }
    let mut backend = load_backend(opts.model.as_deref(), opts.ctx)?;
    cli_ui::run_chat(&opts, backend.as_mut())?;
    Ok(())
}

/// `inkwell bench`: repeated generation passes with min/median/max throughput.
fn bench(args: &[String]) -> Result<(), CliError> {
    let mut model = None;
    let mut ctx = 4096usize;
    let mut passes = 8usize;
    let mut index = 0usize;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--model" => model = Some(next_val(args, &mut index, arg)?),
            "--ctx" => ctx = parse_ctx(&next_val(args, &mut index, arg)?)?,
            "--passes" => passes = parse_count(arg, &next_val(args, &mut index, arg)?)?,
            other => {
                return Err(CliError::Usage(format!(
                    "unknown flag {other}{}",
                    suggest(other, FLAGS)
                )))
            }
        }
        index += 1;
    }
    let mut backend = match load_backend(model.as_deref(), ctx) {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("inkwell: {error}\n  benching the mock backend instead");
            Box::new(backend::MockBackend::new())
        }
    };
    let params = GenParams {
        max_tokens: 256,
        temperature: 0.7,
        ..GenParams::default()
    };
    let messages = [ChatMessage {
        role: "user".to_owned(),
        content: "Explain in three sentences why a KV cache makes long-context decoding cheaper than recomputing the prefix.".to_owned(),
        ..ChatMessage::default()
    }];
    let parts = render_parts(&messages, &[], 0.0, backend.model_kind())?;
    let ids = encode_parts(&|text, special| backend.encode(text, special), &parts)?;
    let cancel = AtomicBool::new(false);
    println!(
        "bench {}: {} prompt tokens, {} passes of <= {} tokens",
        backend.model_id(),
        ids.len(),
        passes,
        params.max_tokens
    );
    let mut decode = Vec::with_capacity(passes);
    let mut prefill = 0.0f64;
    for pass in 0..passes {
        let stats = backend.generate(&ids, &params, &cancel, &mut |_| true)?;
        decode.push(stats.decode_tps());
        prefill += stats.prefill_tps();
        println!(
            "  pass {pass}: {} tok out | {:.1} tok/s decode | {:.1} tok/s prefill | {}",
            stats.completion_tokens,
            stats.decode_tps(),
            stats.prefill_tps(),
            stats.finish_reason
        );
    }
    decode.sort_by(f64::total_cmp);
    #[expect(
        clippy::cast_precision_loss,
        reason = "pass counts stay far below 2^53"
    )]
    let pass_count = passes as f64;
    let median = decode.get(decode.len() / 2).copied().unwrap_or(0.0);
    println!(
        "prefill {:.1} tok/s | decode min {:.1} / median {median:.1} / max {:.1} tok/s over {} passes",
        prefill / pass_count,
        decode.first().copied().unwrap_or(0.0),
        decode.last().copied().unwrap_or(0.0),
        passes
    );
    Ok(())
}

/// `inkwell info`: what a checkpoint is, or the local catalog.
fn info(args: &[String]) -> Result<(), CliError> {
    const MIB: usize = 1024 * 1024;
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
    let mut model = None;
    let mut host = "127.0.0.1".to_owned();
    let mut port = 8080u16;
    let mut ctx = 4096usize;
    let mut effort = "medium".to_owned();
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
    println!(
        r"inkwell {version}

USAGE:
    inkwell [COMMAND] [OPTIONS]

COMMANDS:
    (none), chat   interactive REPL over stdin
    run <prompt>   answer one prompt, then exit
    bench          throughput passes (8 x 256 tokens) on a fixed prompt
    models         list local EXL3 checkpoints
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
    fn bench_runs_against_the_mock_backend() {
        bench(&args(&["--passes", "2"])).expect("bench runs without a GPU");
    }
}
