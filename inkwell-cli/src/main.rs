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
#[cfg(all(feature = "server", unix))]
mod harness;
mod loras;
mod models;
mod onboarding;
mod prepared;
mod sha256;
mod theme;
mod update;
mod cmd;

use std::fmt;
use std::path::Path;
use std::process::ExitCode;

use backend::{Backend, EngineError, GenParams};

/// Subcommands, for `--help` and for flag/command suggestions.
const SUBCOMMANDS: &[&str] = &["serve", "open", "run", "chat", "bench", "info", "models", "loras", "setup", "profile", "update", "help"];

/// Flags `run` and `chat` accept, for the nearest-flag suggestion.
const FLAGS: &[&str] = &[
    "--profile",
    "--kv-mode",
    "--dfly2",
    "--loopcd",
    "--no-loopcd",
    "--loopcd-omega",
    "--loopcd-ref",
    "--lora",
    "--lora-scale",
    "--no-lora",
    "--model",
    "--ctx",
    "--effort",
    "--system",
    "--prompt",
    "--prompt-file",
    "--stdin",
    "--strict-eval",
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
    "--served-model-name",
    "--allow-prefix-reuse",
    "--accept-any-model",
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

fn unknown_runtime_env(key: &str) -> Option<String> {
    if !["INKWELL_Q4_", "INKWELL_MTP_", "INKWELL_POOL_"].iter().any(|p| key.starts_with(p))
        || inkwell_core::runtime_config::KNOWN_ENV_VARS.contains(&key) { return None; }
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
            println!("inkwell {} ({}{})", env!("CARGO_PKG_VERSION"), env!("INKWELL_BUILD_COMMIT"), if env!("INKWELL_BUILD_DIRTY") == "1" { "-dirty" } else { "" });
            Ok(())
        }
        "-h" | "--help" | "help" => {
            print_help();
            Ok(())
        }
        "serve" => serve(rest),
        "open" => cmd::open::open(rest),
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
        "loras" => loras::cmd_loras(rest),
        "chat" => chat(rest),
        "update" => update::run_update(rest.iter().cloned()).map_err(CliError::Update),
        other if other.starts_with('-') => chat(args),
        other => Err(CliError::Usage(format!(
            "unknown command {other}{}",
            suggest(other, SUBCOMMANDS)
        ))),
    }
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
            let cfg = load_config().unwrap_or_default();
            // Load the engine so `info` reports what a real run would hold; a
            // build without the engine (or a load failure) stays informational.
            match load_backend(Some(&path), 4096, &cfg, &cmd::args::LoraSelection::default()) {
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
    bench          throughput passes (natural completion, --effort medium default) on a fixed prompt
    models         list local EXL3 checkpoints
    loras          manage family-isolated LoRA adapters (list, install, use, remove)
    update         check, install, or roll back an Inkwell release
    info           classify one checkpoint (--model <dir>)
    serve          OpenAI-compatible HTTP + SSE server
    open <model>   launch an installed harness with a managed local server

OPTIONS:
    --model <dir>      checkpoint directory (default: the single local one)
    --ctx <n>          context window (default 4096)
    --effort <level>   none/low/medium/high/xhigh or 0.0-0.99 (default 0)
    --system <text>    system prompt
    -p, --prompt <t>   prompt, as an alternative to the positional one
    --prompt-file <p>  read the prompt from a file (run only)
    --stdin            read the prompt from stdin (run only)
    --strict-eval      strict sampling/config validation with stderr provenance
    --no-stats         hide reasoning traces and the timing line
    --max-tokens <n>   tokens to generate at most
    --temperature <f>  sampling temperature (0 is greedy)
    --top-p <f>        nucleus sampling cutoff
    --top-k <n>        top-k sampling cutoff
    --min-p <f>        minimum token probability
    --repeat-penalty <f>  repetition penalty over prompt plus reply
    --seed <n>         fixed RNG seed
    --stop <text>      stop sequence (repeatable)
    --loopcd <mode>    Inkling correction: off, hidden, logits or adaptive
    --no-loopcd        disable LoopCD (same as --loopcd off)
    --loopcd-omega <f> correction weight
    --loopcd-ref <n>   reference pass index
    --lora <spec>      unmerged LoRA adapter: library slug, directory, or .safetensors
    --lora-scale <f>   multiplier on the adapter's own scale (default 1)
    --no-lora          disable any active LoRA adapter for this run

SERVE OPTIONS:
    --host <addr>              bind address (default 127.0.0.1)
    --port <n>                 bind port (default 8080, 0 picks one)
    --served-model-name <id>   API model id (default: checkpoint label)
    --allow-prefix-reuse       allow prefix reuse on a non-loopback bind
                               (single-tenant container port-forwarding)
    --accept-any-model         serve requests for any model name with this model
                               (Claude Code and Codex sub-agent aliases)
    --effort also sets the server default when a request omits it

OPEN OPTIONS:
    --harness pi       use Pi Agent (default)
    --port <n>         loopback port (default 0, picked by the OS)
    --ctx <n>          context window (default: Inkwell config)",
        version = env!("CARGO_PKG_VERSION")
    );
}
use cmd::args::{suggest, next_val};
use cmd::run::{setup_error, load_config, profile, load_backend, run_prompt, chat};
use cmd::bench::{bench};
use cmd::serve::serve;
