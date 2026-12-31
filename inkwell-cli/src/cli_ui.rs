//! Terminal front end: one-shot prompt and the interactive REPL, both driving a
//! [`Backend`] through the shared chat template and prompt cache.

use std::io::{self, BufRead, IsTerminal, Write};

use crate::backend::{Backend, EngineError, GenChunk, GenParams, GenStats};
use crate::chat_template::{encode_parts, ChatMessage, ChatPromptCache};
use crate::prepared::{PrepareContext, PreparedRequest, RequestSurface};

/// Options for one CLI run.
#[derive(Debug, Clone)]
pub struct CliRunOpts {
    /// Explicit checkpoint path; `None` uses the single discovered model.
    pub model: Option<String>,
    /// Context window to load with.
    pub ctx: usize,
    /// Sampling knobs.
    pub params: GenParams,
    /// Print reasoning traces and the closing stats line.
    pub show_stats: bool,
    /// System prompt prepended to the conversation.
    pub system: Option<String>,
    /// Reasoning effort in `[0.0, 0.99]`.
    pub effort: f32,
    /// `--prompt-file`: read the one-shot prompt from this path.
    pub prompt_file: Option<String>,
    /// `--stdin`: read the one-shot prompt from stdin.
    pub read_stdin: bool,
    /// `--strict-eval`: fail closed on sampling/config fallback and emit provenance.
    pub strict_eval: bool,
}

impl Default for CliRunOpts {
    fn default() -> Self {
        Self {
            model: None,
            ctx: 4096,
            params: GenParams::default(),
            show_stats: true,
            system: None,
            effort: 0.0,
            prompt_file: None,
            read_stdin: false,
            strict_eval: false,
        }
    }
}

/// Writes reply chunks to the terminal: content on stdout, reasoning on stderr.
#[derive(Debug)]
pub struct StreamPrinter {
    show_stats: bool,
    content: String,
    reasoning: String,
    wrote_content: bool,
    stderr_dim: bool,
}

impl StreamPrinter {
    /// Printer for one reply.
    #[must_use]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "one flag: show reasoning and stats or stay quiet"
    )]
    pub fn new(show_stats: bool) -> Self {
        Self {
            show_stats,
            content: String::new(),
            reasoning: String::new(),
            wrote_content: false,
            stderr_dim: io::stderr().is_terminal(),
        }
    }

    /// Handle one chunk. Always continues: the REPL never abandons a reply.
    pub fn on_chunk(&mut self, chunk: GenChunk) -> bool {
        match chunk {
            GenChunk::Content(text) => {
                self.content.push_str(&text);
                let mut out = io::stdout().lock();
                let _ = out.write_all(text.as_bytes());
                let _ = out.flush();
                self.wrote_content = true;
            }
            GenChunk::Reasoning(text) => {
                self.reasoning.push_str(&text);
                if self.show_stats {
                    let mut err = io::stderr().lock();
                    if self.stderr_dim {
                        let _ = err.write_all(b"\x1b[2m");
                    }
                    let _ = err.write_all(text.as_bytes());
                    if self.stderr_dim {
                        let _ = err.write_all(b"\x1b[0m");
                    }
                    let _ = err.flush();
                }
            }
            GenChunk::ToolCall(call) => {
                if self.show_stats {
                    eprintln!("\n  [tool call {} {}]", call.name, call.arguments);
                }
            }
            GenChunk::ToolProgress(_) | GenChunk::Prefilled { .. } => {}
        }
        true
    }

    /// Terminate the reply with a newline.
    pub fn finish(&mut self) {
        if self.wrote_content || !self.reasoning.is_empty() {
            println!();
        }
    }

    /// The assistant turn this reply produced, ready to replay as history.
    #[must_use]
    pub fn reply(&self) -> ChatMessage {
        ChatMessage {
            role: "assistant".to_owned(),
            content: self.content.clone(),
            reasoning_content: (!self.reasoning.is_empty()).then(|| self.reasoning.clone()),
            ..ChatMessage::default()
        }
    }

}

/// Print the one-line timing summary.
pub fn print_stats(stats: &GenStats) {
    eprintln!(
        "  [prompt {} tok | {} tok out | {:.0} ms | {:.1} tok/s]",
        stats.prompt_tokens,
        stats.completion_tokens,
        stats.decode_ms,
        stats.decode_tps()
    );
}

/// Answer `prompt` once and exit.
///
/// # Errors
///
/// A template or generation failure.
pub fn run_oneshot(
    opts: &CliRunOpts,
    backend: &mut dyn Backend,
    prompt: &str,
) -> Result<(), EngineError> {
    let mut messages = Vec::with_capacity(2);
    if let Some(system) = &opts.system {
        messages.push(ChatMessage {
            role: "system".to_owned(),
            content: system.clone(),
            ..ChatMessage::default()
        });
    }
    messages.push(ChatMessage {
        role: "user".to_owned(),
        content: prompt.to_owned(),
        ..ChatMessage::default()
    });
    let context = PrepareContext::from_backend(&*backend, opts.strict_eval.into());
    let prepared = PreparedRequest::prepare_chat(
        &context,
        &messages,
        &[],
        opts.effort,
        &opts.params,
        RequestSurface::Run,
    )?;
    prepared.emit_eval_provenance_if_strict();
    let ids = encode_parts(
        &|text, special| backend.encode(text, special),
        &prepared.parts,
    )?;
    check_fits(ids.len(), backend.max_ctx())?;

    let cancel = std::sync::atomic::AtomicBool::new(false);
    let mut printer = StreamPrinter::new(opts.show_stats);
    let stats = backend.generate(&ids, &prepared.params, &cancel, &mut |chunk| {
        printer.on_chunk(chunk)
    })?;
    printer.finish();
    if opts.strict_eval {
        stats.emit_eval_stats();
    }
    if opts.show_stats {
        print_stats(&stats);
    }
    Ok(())
}

/// Reject a prompt longer than the context window before generating.
fn check_fits(len: usize, max_ctx: usize) -> Result<(), EngineError> {
    if len > max_ctx {
        return Err(EngineError::PromptTooLong { len, max_ctx });
    }
    Ok(())
}

/// Apply one REPL command; `true` when the loop should exit.
fn handle_command(
    line: &str,
    history: &mut Vec<ChatMessage>,
    cache: &mut ChatPromptCache,
    show_stats: &mut bool,
) -> bool {
    match line {
        "/exit" | "/quit" => return true,
        "/clear" => {
            history.retain(|msg| msg.role == "system" || msg.role == "developer");
            cache.invalidate();
        }
        "/stats" => {
            *show_stats = !*show_stats;
            eprintln!("stats {}", if *show_stats { "on" } else { "off" });
        }
        _ => {
            if let Some(system) = line.strip_prefix("/system ") {
                history.retain(|msg| msg.role != "system" && msg.role != "developer");
                history.insert(
                    0,
                    ChatMessage {
                        role: "system".to_owned(),
                        content: system.trim().to_owned(),
                        ..ChatMessage::default()
                    },
                );
                cache.invalidate();
            }
        }
    }
    false
}

/// Interactive REPL over stdin.
///
/// Each turn encodes only the new tail of the conversation through
/// [`ChatPromptCache`], which is what keeps a long session linear in tokens
/// instead of quadratic.
///
/// # Errors
///
/// A template, encode or generation failure, or an unrecoverable stdin error.
static CHAT_CANCEL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

extern "C" fn cancel_chat(_: libc::c_int) {
    CHAT_CANCEL.store(true, std::sync::atomic::Ordering::Relaxed);
}

struct SigintGuard(libc::sighandler_t);

impl SigintGuard {
    fn install() -> Self {
        // SAFETY: the handler only stores to a static atomic.
        Self(unsafe { libc::signal(libc::SIGINT, cancel_chat as *const () as libc::sighandler_t) })
    }
}

impl Drop for SigintGuard {
    fn drop(&mut self) {
        if self.0 != libc::SIG_ERR {
            // SAFETY: this is the previous disposition returned by signal.
            unsafe { libc::signal(libc::SIGINT, self.0); }
        }
    }
}

#[expect(clippy::too_many_lines, reason = "owns the interactive generation session")]
pub fn run_chat(opts: &CliRunOpts, backend: &mut dyn Backend) -> Result<(), EngineError> {
    let kind = backend.model_kind();
    let context = PrepareContext::from_backend(&*backend, opts.strict_eval.into());
    let mut history: Vec<ChatMessage> = Vec::new();
    if let Some(system) = &opts.system {
        history.push(ChatMessage {
            role: "system".to_owned(),
            content: system.clone(),
            ..ChatMessage::default()
        });
    }
    if opts.strict_eval {
        let initial = PreparedRequest::prepare_chat(
            &context,
            &history,
            &[],
            opts.effort,
            &opts.params,
            RequestSurface::Chat,
        )?;
        initial.emit_eval_provenance_if_strict();
    }
    let mut cache = ChatPromptCache::default();
    let mut show_stats = opts.show_stats;
    let stdin = io::stdin();
    let interactive = stdin.is_terminal();
    if crate::theme::interactive() {
        let cfg = crate::config::UserConfig::load().unwrap_or_default();
        let family = match kind {
            inkwell_core::ModelKind::Qwen4_35BA3B => "Qwen4-35B-A3B",
            inkwell_core::ModelKind::Inkling2Mini => "Inkling-2-Mini",
        };
        let header = crate::theme::Theme::detect().accent(&format!("Inkwell v{} · {family}", env!("CARGO_PKG_VERSION")));
        println!("{header}\n{} · {} MiB VRAM reserve · {} tokens\n/help for commands",
            cfg.machine_profile.label(), cfg.resources.vram_reserve_mib, opts.ctx);
    }
    let mut line = String::new();

    loop {
        line.clear();
        #[cfg(unix)]
        let raw = crate::theme::interactive();
        #[cfg(not(unix))]
        let raw = false;
        #[cfg(unix)]
        if raw {
            let Some(text) = crate::theme::chat_line().map_err(|e| EngineError::Decode(e.to_string()))? else { break; };
            line = text;
        }
        if !raw {
        if interactive { print!("❯ "); let _ = io::stdout().flush(); }
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                eprintln!("^C");
                break;
            }
            Err(e) => return Err(EngineError::Decode(format!("stdin: {e}"))),
        }
        }
        let text = line.trim();
        if text.is_empty() {
            continue;
        }
        match text {
            "/help" => {
                println!("/model · /profile · /setup · /stats · /clear · /quit");
                continue;
            }
            "/quit" => break,
            "/setup" | "/profile" | "/model" => {
                if let Err(e) = setup_command(text) {
                    eprintln!("inkwell: {e}");
                }
                continue;
            }
            _ => {}
        }
        if handle_command(text, &mut history, &mut cache, &mut show_stats) {
            break;
        }
        if text.starts_with('/') && !text.starts_with("/system ") {
            eprintln!("unknown command {text}; try /clear, /stats, /system <text>, /exit");
            continue;
        }

        history.push(ChatMessage {
            role: "user".to_owned(),
            content: text.to_owned(),
            ..ChatMessage::default()
        });
        let prepared = match PreparedRequest::prepare_chat(
            &context,
            &history,
            &[],
            opts.effort,
            &opts.params,
            RequestSurface::Chat,
        ) {
            Ok(prepared) => prepared,
            Err(e) => {
                history.pop();
                eprintln!("inkwell: {e}");
                continue;
            }
        };
        let ids = match cache.encode_rendered(
            &|part, special| backend.encode(part, special),
            &prepared.parts,
            history.len(),
            opts.effort,
            kind,
        ) {
            Ok(ids) => ids,
            Err(e) => {
                history.pop();
                eprintln!("inkwell: {e}");
                continue;
            }
        };
        if let Err(e) = check_fits(ids.len(), backend.max_ctx()) {
            history.pop();
            eprintln!("inkwell: {e}");
            continue;
        }

        CHAT_CANCEL.store(false, std::sync::atomic::Ordering::Relaxed);
        let _sigint = SigintGuard::install();
        let mut printer = StreamPrinter::new(show_stats);
        match backend.generate(&ids, &prepared.params, &CHAT_CANCEL, &mut |chunk| printer.on_chunk(chunk)) {
            Ok(stats) => {
                printer.finish();
                if opts.strict_eval {
                    stats.emit_eval_stats();
                }
                if show_stats {
                    print_stats(&stats);
                }
                history.push(printer.reply());
                // The reply is appended, not rewritten, so the cache still holds
                // a prefix of the next render and the next encode stays O(new).
            }
            Err(e) => {
                history.pop();
                if e == EngineError::Cancelled { eprintln!("^C"); } else { eprintln!("inkwell: {e}"); }
            }
        }
    }
    Ok(())
}

fn setup_command(command: &str) -> io::Result<()> {
    if !crate::theme::interactive() { return Ok(()); }
    let mut cfg = crate::config::UserConfig::load()?;
    let changed = match command {
        "/setup" => crate::onboarding::run(cfg)?.is_some(),
        "/profile" => {
            let hw = crate::hardware::Hardware::probe();
            if !crate::onboarding::choose_profile("Machine profile", &mut cfg, &hw)? { return Ok(()); }
            cfg.save()?;
            true
        }
        "/model" => {
            crate::onboarding::launch_hub(&mut cfg)?.is_some()
        }
        _ => false,
    };
    if changed { println!("Saved. Restart chat to apply the change."); }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[cfg(all(unix, feature = "server"))]
    mod interrupt;
    use super::*;
    use crate::backend::MockBackend;

    #[test]
    fn oneshot_streams_and_reports_stats() {
        let opts = CliRunOpts::default();
        let mut backend = MockBackend::new();
        run_oneshot(&opts, &mut backend, "hello").expect("one-shot reply");
    }

    #[test]
    fn oneshot_rejects_a_prompt_longer_than_the_context() {
        let opts = CliRunOpts::default();
        let mut backend = MockBackend::new();
        // The mock encodes one id per byte, so this overflows its 4096 window.
        let prompt = "x".repeat(backend.max_ctx() + 1);
        let err = run_oneshot(&opts, &mut backend, &prompt).expect_err("prompt too long");
        assert!(matches!(err, EngineError::PromptTooLong { .. }), "{err}");
    }

    #[test]
    fn repl_commands_edit_history_and_cache() {
        let mut history = vec![ChatMessage {
            role: "system".to_owned(),
            content: "old".to_owned(),
            ..ChatMessage::default()
        }];
        let mut cache = ChatPromptCache::default();
        let mut show_stats = true;

        assert!(!handle_command("/system be terse", &mut history, &mut cache, &mut show_stats));
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].content, "be terse");

        assert!(!handle_command("/stats", &mut history, &mut cache, &mut show_stats));
        assert!(!show_stats);
        assert!(!handle_command("/stats", &mut history, &mut cache, &mut show_stats));
        assert!(show_stats);

        history.push(ChatMessage {
            role: "user".to_owned(),
            content: "hi".to_owned(),
            ..ChatMessage::default()
        });
        assert!(!handle_command("/clear", &mut history, &mut cache, &mut show_stats));
        assert_eq!(history.len(), 1, "only the system turn survives /clear");
        assert!(handle_command("/exit", &mut history, &mut cache, &mut show_stats));
        assert!(handle_command("/quit", &mut history, &mut cache, &mut show_stats));
    }
}
