//! Terminal UI/UX for `inkwell run` (one-shot) and `inkwell chat` (interactive REPL).

use crate::chat_template::{encode_chat_prompt, parse_effort, ChatMessage, ChatPromptCache};
use crate::engine::{Engine, EngineError, GenChunk, GenParams, GenStats};
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};

/// Shared ANSI SGR styling so `main`, `cli_ui`, and `models` agree on colors.
pub mod ansi {
    /// Reset all attributes.
    pub const RESET: &str = "\x1b[0m";
    /// Bold.
    pub const BOLD: &str = "\x1b[1m";
    /// Faint / dim.
    pub const DIM: &str = "\x1b[2m";
    /// Italic.
    pub const ITALIC: &str = "\x1b[3m";
    /// Cyan foreground.
    pub const CYAN: &str = "\x1b[36m";
    /// Green foreground.
    pub const GREEN: &str = "\x1b[32m";
    /// Yellow foreground.
    pub const YELLOW: &str = "\x1b[33m";

    /// The escape code when writing to a terminal, otherwise nothing.
    #[must_use]
    #[expect(clippy::fn_params_excessive_bools, reason = "clippy.toml sets max-fn-params-bools = 0; single tty toggle")]
    pub fn color(tty: bool, code: &'static str) -> &'static str {
        if tty { code } else { "" }
    }
}

use ansi::{color, BOLD, CYAN, DIM, GREEN, ITALIC, RESET, YELLOW};

/// Options shared by `inkwell run` and `inkwell chat`.
#[derive(Debug, Clone)]
pub struct CliRunOpts {
    /// Model directory or `.gguf` file.
    pub model: String,
    /// Maximum context window.
    pub ctx: usize,
    /// Maximum tokens to generate per turn.
    pub max_tokens: usize,
    /// Sampling temperature (`0.0` = greedy).
    pub temperature: f32,
    /// Nucleus sampling threshold.
    pub top_p: f32,
    /// Top-k cap.
    pub top_k: usize,
    /// Optional system prompt.
    pub system: Option<String>,
    /// Reasoning effort (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`).
    pub effort: String,
    /// One-shot prompt text (`inkwell run`).
    pub prompt: Option<String>,
    /// Skip chat template wrapping (`inkwell run --raw`).
    pub raw: bool,
    /// Stop strings: generation halts as soon as the reply ends with one.
    pub stop: Vec<String>,
}

impl Default for CliRunOpts {
    fn default() -> Self {
        Self {
            model: String::new(),
            ctx: 4096,
            max_tokens: 2048,
            temperature: 0.0,
            top_p: 0.95,
            top_k: 40,
            system: None,
            effort: "none".to_owned(),
            prompt: None,
            raw: false,
            stop: Vec::new(),
        }
    }
}

/// Set by the `SIGINT` handler.
///
/// Ctrl+C then cancels the running [`Engine::generate`] instead of killing the
/// process in the middle of a `[thinking]` block: the printer is closed, the
/// stats line still prints, and `chat` returns to its prompt.
static INTERRUPTED: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_sigint(_sig: libc::c_int) {
    INTERRUPTED.store(true, Ordering::SeqCst);
}

/// Routes `SIGINT` to [`INTERRUPTED`] for as long as it lives.
struct SigintGuard {
    /// Handler that was installed before ours.
    #[cfg(unix)]
    prev: libc::sighandler_t,
}

impl SigintGuard {
    /// Install the Ctrl+C handler and clear any stale interrupt.
    #[cfg(unix)]
    fn install() -> Self {
        INTERRUPTED.store(false, Ordering::SeqCst);
        // SAFETY: the handler only stores to an atomic, which is async-signal-safe,
        // and `libc::signal` just records the pointer.
        let prev = unsafe {
            libc::signal(
                libc::SIGINT,
                handle_sigint as *const () as libc::sighandler_t,
            )
        };
        Self { prev }
    }

    /// Non-Unix platforms keep the default Ctrl+C behaviour.
    #[cfg(not(unix))]
    fn install() -> Self {
        INTERRUPTED.store(false, Ordering::SeqCst);
        Self {}
    }
}

impl Drop for SigintGuard {
    fn drop(&mut self) {
        #[cfg(unix)]
        // SAFETY: restoring the handler the process started with.
        unsafe {
            let _ = libc::signal(libc::SIGINT, self.prev);
        }
    }
}

#[cfg(unix)]
fn flush_stdin_tty() {
    if io::stdin().is_terminal() {
        // SAFETY: `tcflush` only discards queued input on fd 0, a live terminal.
        unsafe {
            let _ = libc::tcflush(0, libc::TCIFLUSH);
        }
    }
}

#[cfg(not(unix))]
fn flush_stdin_tty() {}

/// Bracketed paste markers written to a terminal.
const PASTE_ON: &[u8] = b"\x1b[?2004h";
/// Bracketed paste marker that turns the mode back off.
const PASTE_OFF: &[u8] = b"\x1b[?2004l";
/// Sequence a terminal wraps the start of a paste in.
const PASTE_START: &[u8] = b"\x1b[200~";
/// Sequence a terminal wraps the end of a paste in.
const PASTE_END: &[u8] = b"\x1b[201~";

#[cfg(unix)]
struct RawTtyGuard {
    orig: libc::termios,
    /// Bracketed paste is only toggled when stdout is a terminal.
    tty_out: bool,
}

#[cfg(unix)]
impl RawTtyGuard {
    /// Put stdin in raw mode and enable bracketed paste when `tty_out`.
    ///
    /// `IXON` is cleared as well, so Ctrl+S cannot freeze the terminal while the
    /// REPL reads byte by byte.
    #[expect(clippy::fn_params_excessive_bools, reason = "clippy.toml sets max-fn-params-bools = 0; single tty_out toggle")]
    fn enter(tty_out: bool) -> Option<Self> {
        // SAFETY: `tcgetattr` fills the whole `termios` before any field is read.
        let mut orig: libc::termios = unsafe { std::mem::zeroed() };
        // SAFETY: fd 0 is a live terminal (checked by the caller) and `orig` is
        // a `termios` this frame owns.
        if unsafe { libc::tcgetattr(0, std::ptr::from_mut(&mut orig)) } != 0 {
            return None;
        }
        let mut raw = orig;
        raw.c_lflag &= !(libc::ICANON | libc::ECHO | libc::ISIG);
        raw.c_iflag &= !libc::IXON;
        raw.c_cc[libc::VMIN] = 1;
        raw.c_cc[libc::VTIME] = 0;
        // SAFETY: same fd and a fully initialized `termios` on this frame.
        if unsafe { libc::tcsetattr(0, libc::TCSANOW, std::ptr::from_mut(&mut raw)) } != 0 {
            return None;
        }
        if tty_out {
            let _ = io::stdout().write_all(PASTE_ON);
            let _ = io::stdout().flush();
        }
        Some(Self { orig, tty_out })
    }
}

#[cfg(unix)]
impl Drop for RawTtyGuard {
    fn drop(&mut self) {
        if self.tty_out {
            let _ = io::stdout().write_all(PASTE_OFF);
            let _ = io::stdout().flush();
        }
        // SAFETY: restoring the attributes captured by `enter` on the same fd.
        unsafe {
            let _ = libc::tcsetattr(0, libc::TCSANOW, std::ptr::from_mut(&mut self.orig));
        }
    }
}

#[cfg(unix)]
fn stdin_has_more(timeout_ms: i32) -> bool {
    let mut pfd = libc::pollfd {
        fd: 0,
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: one valid `pollfd` for a zero-initialized array of length 1.
    unsafe {
        libc::poll(std::ptr::from_mut(&mut pfd), 1, timeout_ms) > 0
            && (pfd.revents & libc::POLLIN) != 0
    }
}

#[cfg(unix)]
fn read_fd0_byte() -> Result<Option<u8>, String> {
    let mut b = 0u8;
    loop {
        // SAFETY: fd 0 is read into a one-byte buffer this frame owns.
        let n = unsafe { libc::read(0, std::ptr::from_mut(&mut b).cast(), 1) };
        if n == 1 {
            return Ok(Some(b));
        }
        if n == 0 {
            return Ok(None);
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(format!("stdin read error: {err}"));
    }
}

/// What the TTY reader should do after one input byte.
#[derive(Debug, PartialEq, Eq)]
enum Step {
    /// Keep reading; nothing is printed.
    Continue,
    /// Write these bytes back to the terminal.
    Echo(Vec<u8>),
    /// Ctrl+C on a non-empty line: the line was cleared.
    Interrupt,
    /// Ctrl+U: the line was cleared.
    ClearLine,
    /// A multi-line paste ended; the value is the number of lines pasted.
    PasteBanner(usize),
    /// Enter: the assembled line is ready.
    Submit(String),
    /// Ctrl+D on an empty line.
    Eof,
}

/// Byte-at-a-time line editor with bracketed-paste support.
///
/// While a paste is in flight every byte is accumulated raw and only the whole
/// `ESC[201~` marker ends it, so an ANSI-coloured paste (or one that ends in the
/// middle of an escape sequence) can never be mistaken for editor input.
#[derive(Debug, Default)]
struct LineEditor {
    buf: Vec<u8>,
    paste: Vec<u8>,
    in_paste: bool,
    /// Partial CSI sequence seen outside a paste (a lone ESC included).
    esc: Vec<u8>,
}

impl LineEditor {
    /// `true` while a bracketed paste is in flight.
    #[cfg(test)]
    fn in_paste(&self) -> bool {
        self.in_paste
    }

    /// The line assembled so far.
    #[cfg(test)]
    fn line(&self) -> String {
        String::from_utf8_lossy(&self.buf).into_owned()
    }

    /// Put a submitted line back, with a newline, for the multi-line fallback.
    fn reopen(&mut self, line: String) {
        self.buf = line.into_bytes();
        self.buf.push(b'\n');
    }

    /// Consume one input byte.
    fn feed(&mut self, byte: u8) -> Step {
        // Paste first: inside a paste nothing is a command.
        if self.in_paste {
            return self.feed_paste(byte);
        }
        if !self.esc.is_empty() {
            return self.feed_escape(byte);
        }
        match byte {
            0x1b => {
                self.esc.push(byte);
                Step::Continue
            }
            // Ctrl+C: clear the pending line, or leave the REPL when it is empty.
            3 => {
                if self.buf.is_empty() {
                    Step::Eof
                } else {
                    self.buf.clear();
                    Step::Interrupt
                }
            }
            // Ctrl+D on an empty line is EOF; mid-line it must not insert 0x04
            // into the prompt (a stray byte the model would then read).
            4 => {
                if self.buf.is_empty() {
                    Step::Eof
                } else {
                    Step::Continue
                }
            }
            b'\r' | b'\n' => {
                let line = String::from_utf8_lossy(&self.buf).into_owned();
                self.buf.clear();
                Step::Submit(line)
            }
            // Backspace / DEL.
            0x7f | 0x08 => {
                let Some(last) = self.buf.pop() else {
                    return Step::Continue;
                };
                // Drop the rest of a multi-byte character.
                if (last & 0xC0) == 0x80 {
                    while let Some(&prev) = self.buf.last() {
                        self.buf.pop();
                        if (prev & 0xC0) != 0x80 {
                            break;
                        }
                    }
                }
                Step::Echo(b"\x08 \x08".to_vec())
            }
            // Ctrl+U: clear the current line.
            21 => {
                self.buf.clear();
                Step::ClearLine
            }
            // Every remaining ASCII control byte is a key chord this editor does
            // not implement (F-keys, Alt-chords, Ctrl+letter). Pushing it into the
            // buffer used to send raw control bytes to the model and echo them.
            other if other < 0x20 => Step::Continue,
            other => {
                self.buf.push(other);
                Step::Echo(vec![other])
            }
        }
    }

    /// One byte of a CSI sequence (or a lone ESC) outside a paste.
    fn feed_escape(&mut self, byte: u8) -> Step {
        if self.esc.len() == 1 {
            if byte == b'[' {
                self.esc.push(byte);
                return Step::Continue;
            }
            // A lone ESC or an unrecognized chord: drop the ESC and treat this
            // byte as ordinary input so the next character is not swallowed.
            self.esc.clear();
            return self.feed(byte);
        }
        self.esc.push(byte);
        // The final byte of a CSI sequence ends it; cap the length so a broken
        // sequence cannot grow without bound.
        if (0x40..=0x7e).contains(&byte) || self.esc.len() >= 12 {
            let seq = std::mem::take(&mut self.esc);
            return self.escape(&seq);
        }
        Step::Continue
    }

    /// Handle one complete escape sequence.
    fn escape(&mut self, seq: &[u8]) -> Step {
        if seq == PASTE_START {
            self.in_paste = true;
            self.paste.clear();
        }
        // Arrow keys and every other sequence have nothing to do here.
        Step::Continue
    }

    /// One raw byte inside a bracketed paste.
    fn feed_paste(&mut self, byte: u8) -> Step {
        self.paste.push(byte);
        if !self.paste.ends_with(PASTE_END) {
            return Step::Continue;
        }
        self.in_paste = false;
        let end = self.paste.len() - PASTE_END.len();
        self.paste.truncate(end);
        self.finish_paste()
    }

    /// Commit the pasted bytes, normalizing CRLF/CR to LF and counting lines.
    fn finish_paste(&mut self) -> Step {
        let raw = std::mem::take(&mut self.paste);
        let mut lines = 0usize;
        let mut after_cr = false;
        for &b in &raw {
            if b == b'\r' {
                self.buf.push(b'\n');
                lines += 1;
                after_cr = true;
            } else if b == b'\n' {
                if !after_cr {
                    self.buf.push(b'\n');
                    lines += 1;
                }
                after_cr = false;
            } else {
                self.buf.push(b);
                after_cr = false;
            }
        }
        if lines == 0 {
            Step::Echo(raw)
        } else {
            Step::PasteBanner(lines)
        }
    }
}

/// Read one line from stdin, retrying through `SIGINT`-interrupted reads.
///
/// Used for piped input and as the fallback when raw mode is unavailable.
fn read_line_stdin() -> Result<Option<String>, String> {
    let mut line = String::new();
    loop {
        match io::stdin().lock().read_line(&mut line) {
            Ok(0) => return Ok(None),
            Ok(_) => return Ok(Some(line)),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                // Ctrl+C at the prompt: leave the REPL instead of spinning.
                if INTERRUPTED.swap(false, Ordering::SeqCst) {
                    return Ok(None);
                }
            }
            Err(e) => return Err(format!("stdin read error: {e}")),
        }
    }
}

/// Whether the prompt about to be shown keeps or discards queued keystrokes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TypeAhead {
    /// Already-typed input belongs to the next message.
    Keep,
    /// The interrupted reply left a stale line behind; drop what is queued.
    Discard,
}

/// Whether the next prompt must throw away input typed during the last reply.
///
/// Type-ahead is a feature: a user who starts typing the next message while the
/// model is still answering should keep those keystrokes. Only Ctrl+C leaves a
/// stale line behind (the partial reply and its `^C` echo), so only then is the
/// queued input flushed. Flushing on every turn used to discard typed-ahead text
/// silently.
#[derive(Debug, Default)]
struct TypeAheadFlush {
    /// Set when the previous reply was interrupted.
    pending: bool,
}

impl TypeAheadFlush {
    /// The reply that just ended was cut short by Ctrl+C.
    fn interrupt(&mut self) {
        self.pending = true;
    }

    /// The reply that just ended completed, so queued input is still wanted.
    fn clear(&mut self) {
        self.pending = false;
    }

    /// Consume the decision for the prompt about to be shown.
    fn take(&mut self) -> TypeAhead {
        if std::mem::take(&mut self.pending) {
            TypeAhead::Discard
        } else {
            TypeAhead::Keep
        }
    }
}

/// Read one user turn from stdin.
///
/// On a Unix TTY this reads unbuffered from fd 0 with bracketed paste so
/// `Ctrl+Shift+V` (single or multi-line) and `Ctrl+C` behave cleanly without
/// premature sends. `type_ahead` is only [`TypeAhead::Discard`] after an
/// interrupted reply: input typed while the model is still answering is the
/// user's next message and must survive to the prompt.
fn read_chat_turn(term: Term, type_ahead: TypeAhead) -> Result<Option<String>, String> {
    if !io::stdin().is_terminal() {
        return read_line_stdin();
    }

    #[cfg(unix)]
    {
        raw_chat_turn(term, type_ahead)
    }

    #[cfg(not(unix))]
    {
        let _ = (term, type_ahead);
        read_line_stdin()
    }
}

/// The TTY half of [`read_chat_turn`].
#[cfg(unix)]
fn raw_chat_turn(term: Term, type_ahead: TypeAhead) -> Result<Option<String>, String> {
    if type_ahead == TypeAhead::Discard {
        // Ctrl+C left a partial line and `^C` echo behind; anything still queued
        // in the terminal buffer belongs to that abandoned input.
        flush_stdin_tty();
    }
    let Some(_guard) = RawTtyGuard::enter(term.tty) else {
        // Raw mode is unavailable: a buffered line read beats hanging on
        // unbuffered fd 0 reads with echo switched off.
        return read_line_stdin();
    };
    let tty_out = term.tty;
    let mut out = io::stdout();
    let mut editor = LineEditor::default();
    loop {
        let Some(byte) = read_fd0_byte()? else {
            return Ok(None);
        };
        match editor.feed(byte) {
            Step::Continue => {}
            Step::Echo(bytes) => {
                if tty_out {
                    let _ = out.write_all(&bytes);
                    let _ = out.flush();
                }
            }
            Step::Interrupt => {
                if tty_out {
                    let _ = writeln!(out, "^C");
                    let _ = write!(out, "{}", term.input_prompt());
                    let _ = out.flush();
                }
            }
            Step::ClearLine => {
                if tty_out {
                    let _ = write!(out, "\r\x1b[2K{}", term.input_prompt());
                    let _ = out.flush();
                }
            }
            Step::PasteBanner(lines) => {
                if tty_out {
                    let _ = write!(
                        out,
                        "{}[pasted {lines} lines — press Enter to send]{} ",
                        color(tty_out, DIM),
                        color(tty_out, RESET)
                    );
                    let _ = out.flush();
                }
            }
            Step::Submit(line) => {
                // Fallback for terminals without bracketed paste: bytes that
                // arrive right after a newline are a multi-line paste.
                if stdin_has_more(20) {
                    editor.reopen(line);
                    if tty_out {
                        let _ = writeln!(out);
                        let _ = out.flush();
                    }
                    continue;
                }
                if tty_out {
                    let _ = writeln!(out);
                    let _ = out.flush();
                }
                return Ok(Some(line));
            }
            Step::Eof => return Ok(None),
        }
    }
}

/// Terminal capabilities shared by the REPL and the line reader.
///
/// Styling and cursor control are only written when stdout is a terminal, so
/// redirecting the REPL to a file yields plain text instead of escape codes.
#[derive(Debug, Clone, Copy)]
struct Term {
    /// `true` when stdout is a terminal.
    tty: bool,
}

impl Term {
    /// Detect stdout's tty-ness once per REPL.
    fn detect() -> Self {
        Self {
            tty: io::stdout().is_terminal(),
        }
    }

    /// The `you ›` input prompt, styled only on a terminal.
    fn input_prompt(self) -> String {
        format!(
            "{}{}you ›{} ",
            color(self.tty, BOLD),
            color(self.tty, GREEN),
            color(self.tty, RESET)
        )
    }

    /// The `inkwell ›` reply marker, styled only on a terminal.
    fn reply_marker(self) -> String {
        format!(
            "{}{}inkwell ›{} ",
            color(self.tty, BOLD),
            color(self.tty, CYAN),
            color(self.tty, RESET)
        )
    }
}

/// Load the model behind the shared `inkwell loading …` banner.
///
/// The banner goes to stderr, so it is styled by stderr's tty-ness even when
/// stdout is redirected to a file.
fn load_engine(opts: &CliRunOpts) -> Result<Engine, String> {
    let tty_err = io::stderr().is_terminal();
    eprintln!(
        "{}inkwell{} loading {} (ctx={})...",
        color(tty_err, BOLD),
        color(tty_err, RESET),
        opts.model,
        opts.ctx
    );
    Engine::load(&opts.model, opts.ctx)
}

/// Read the whole of stdin as a `run` prompt (piped input, no `-p`).
fn read_piped_prompt() -> Result<String, String> {
    let mut text = String::new();
    io::stdin()
        .read_to_string(&mut text)
        .map_err(|e| format!("stdin read error: {e}"))?;
    let trimmed = text.trim_end();
    if trimmed.is_empty() {
        return Err(
            "missing prompt: pass -p \"<prompt>\" (stdin was empty or not piped)".to_owned(),
        );
    }
    Ok(trimmed.to_owned())
}

/// Streams generation chunks to stdout, owning the `[thinking]` → answer
/// transition so `run` and `chat` render identical output.
struct StreamPrinter {
    /// Style escapes are only emitted on a terminal.
    tty: bool,
    /// Newline written before the `[thinking]` banner (chat prints on the same
    /// line as its prompt, so it needs one).
    thinking_lead: &'static str,
    /// One-time prefix (e.g. the chat `inkwell ›` prompt marker).
    prefix_printed: bool,
    in_thinking: bool,
}

impl StreamPrinter {
    /// Printer bound to stdout, styling only when stdout is a terminal.
    fn stdout(thinking_lead: &'static str) -> Self {
        Self {
            tty: io::stdout().is_terminal(),
            thinking_lead,
            prefix_printed: false,
            in_thinking: false,
        }
    }

    /// Emit `prefix` before the first streamed byte; later calls do nothing.
    fn begin<W: Write>(&mut self, out: &mut W, prefix: &str) {
        if self.prefix_printed {
            return;
        }
        self.prefix_printed = true;
        let _ = out.write_all(prefix.as_bytes());
    }

    /// Print one streamed chunk, closing or opening the `[thinking]` block.
    fn chunk<W: Write>(&mut self, out: &mut W, chunk: &GenChunk) {
        let text = match chunk {
            GenChunk::Reasoning(s) => {
                if !self.in_thinking {
                    let _ = write!(
                        out,
                        "{}{}{}[thinking] ",
                        self.thinking_lead,
                        color(self.tty, DIM),
                        color(self.tty, ITALIC)
                    );
                    self.in_thinking = true;
                }
                s
            }
            GenChunk::Content(s) => {
                if self.in_thinking {
                    let _ = write!(out, "{}\n\n", color(self.tty, RESET));
                    self.in_thinking = false;
                }
                s
            }
            GenChunk::ToolCall(_) => return,
        };
        // `write_all` on the raw bytes skips the `format!` machinery `write!` uses.
        let _ = out.write_all(text.as_bytes());
        // A redirected stdout only needs a flush per line; a terminal shows the
        // bytes as they arrive.
        if self.tty || text.contains('\n') {
            let _ = out.flush();
        }
    }

    /// Close a `[thinking]` block left open by the last chunk.
    fn finish<W: Write>(&mut self, out: &mut W) {
        if self.in_thinking {
            let _ = write!(out, "{}", color(self.tty, RESET));
            self.in_thinking = false;
        }
        let _ = out.flush();
    }
}

/// Shared `prefill … · decode … · finish=…` throughput line.
fn format_stats(stats: &GenStats) -> String {
    let trunc = if stats.finish_reason == "length" {
        " · truncated (max_tokens)"
    } else {
        ""
    };
    format!(
        "prefill {} tok ({:.1} tok/s) · decode {} tok ({:.1} tok/s) · finish={}{trunc}",
        stats.prefilled_tokens,
        stats.prefill_tps(),
        stats.completion_tokens,
        stats.decode_tps(),
        stats.finish_reason
    )
}

/// Commands shared by both the banner and `/help`.
const COMMAND_HELP: &str = "/clear|/reset  /effort <none|minimal|low|medium|high|xhigh|max>  \
/temp <f32>  /system <text>  /help  /exit|/quit|/q";

/// Usage line for `/effort` with no argument.
const EFFORT_USAGE: &str = "usage: /effort <none|minimal|low|medium|high|xhigh|max>";

/// One slash command from the interactive REPL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChatCommand<'a> {
    /// `/exit`, `/quit`, `/q`
    Quit,
    /// `/clear`, `/reset`
    Clear,
    /// `/effort <level>` (validated by [`parse_effort`] at the call site)
    Effort(&'a str),
    /// `/temp <f32>` (validated at the call site)
    Temp(&'a str),
    /// `/system <text>`
    System(&'a str),
    /// `/help`
    Help,
    /// Unknown command name, without the leading slash.
    Unknown(&'a str),
}

/// Parse one REPL line into a [`ChatCommand`], or `None` when the line is a
/// chat message rather than a slash command.
///
/// The name is matched case-insensitively and split on any whitespace, so
/// `/Help` and `/effort<TAB>xhigh` work like their lowercase spellings.
fn parse_command(input: &str) -> Option<ChatCommand<'_>> {
    let cmd = input.strip_prefix('/')?;
    let mut parts = cmd.trim().splitn(2, char::is_whitespace);
    let name = parts.next().unwrap_or_default();
    let arg = parts.next().map_or("", str::trim);
    Some(match name.to_ascii_lowercase().as_str() {
        "exit" | "quit" | "q" => ChatCommand::Quit,
        "clear" | "reset" => ChatCommand::Clear,
        "effort" => ChatCommand::Effort(arg),
        "temp" => ChatCommand::Temp(arg),
        "system" => ChatCommand::System(arg),
        "help" => ChatCommand::Help,
        _ => ChatCommand::Unknown(name),
    })
}

/// One-shot prompt execution with live token streaming.
///
/// # Errors
///
/// Returns `Err` when no prompt is available (`-p` or piped stdin), the model
/// cannot be loaded, or generation fails.
pub fn run_oneshot(opts: &CliRunOpts) -> Result<(), String> {
    let effort = parse_effort(Some(&opts.effort))?;
    // `run` without `-p` reads the prompt from a pipe, so `echo hi | inkwell run m`
    // works; an interactive terminal is still told to pass `-p`.
    let prompt = opts.prompt.clone().map_or_else(read_piped_prompt, Ok)?;
    let tty_err = io::stderr().is_terminal();

    let mut engine = load_engine(opts)?;
    // Ctrl+C during the load aborts the process; after it, Ctrl+C cancels the
    // generation and keeps the stats line.
    let _sigint = SigintGuard::install();

    let ids = if opts.raw {
        engine.tokenizer().encode(&prompt)
    } else {
        let mut msgs = Vec::new();
        if let Some(sys) = &opts.system {
            msgs.push(ChatMessage {
                role: "system".to_owned(),
                content: sys.clone(),
                ..ChatMessage::default()
            });
        }
        msgs.push(ChatMessage {
            role: "user".to_owned(),
            content: prompt.clone(),
            ..ChatMessage::default()
        });
        encode_chat_prompt(engine.tokenizer(), &msgs, effort)?
    };

    let params = GenParams {
        max_tokens: opts.max_tokens,
        temperature: opts.temperature,
        top_p: opts.top_p,
        top_k: opts.top_k,
        stop: opts.stop.clone(),
        chat_mode: !opts.raw,
        ..GenParams::default()
    };

    let mut out = io::stdout().lock();
    let mut printer = StreamPrinter::stdout("");
    let stats = engine
        .generate(&ids, &params, &INTERRUPTED, |chunk| {
            printer.chunk(&mut out, &chunk);
            true
        })
        .map_err(|e| e.to_string())?;
    printer.finish(&mut out);
    let interrupted = INTERRUPTED.swap(false, Ordering::SeqCst);
    let _ = writeln!(out);
    if interrupted {
        let _ = writeln!(
            out,
            "{}interrupted (Ctrl+C){}",
            color(tty_err, DIM),
            color(tty_err, RESET)
        );
    }
    let _ = out.flush();
    eprintln!(
        "{}{}{}",
        color(tty_err, DIM),
        format_stats(&stats),
        color(tty_err, RESET)
    );
    Ok(())
}

/// Interactive multi-turn terminal chat REPL (loads model, then runs [`run_chat_with_engine`]).
///
/// # Errors
///
/// Returns `Err` when the model cannot be loaded or a turn fails to encode.
pub fn run_chat(opts: &CliRunOpts) -> Result<Engine, String> {
    let mut engine = load_engine(opts)?;
    run_chat_with_engine(&mut engine, opts)?;
    Ok(engine)
}

/// Interactive multi-turn terminal chat REPL using an already-loaded [`Engine`].
///
/// Ctrl+C during a reply cancels that reply, prints its stats, and returns to the
/// prompt instead of killing the process.
///
/// # Errors
///
/// Returns `Err` when a turn cannot be encoded or stdin fails to read.
pub fn run_chat_with_engine(engine: &mut Engine, opts: &CliRunOpts) -> Result<(), String> {
    let term = Term::detect();
    let mut repl = Repl::new(opts, term)?;
    let _sigint = SigintGuard::install();
    repl.announce(engine);

    loop {
        print!("{}", term.input_prompt());
        let _ = io::stdout().flush();
        let Some(line) = read_chat_turn(term, repl.type_ahead.take())? else {
            // One newline closes the prompt line (Ctrl+D used to add a second).
            println!();
            break;
        };
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if let Some(cmd) = parse_command(input) {
            if repl.command(cmd) == ReplFlow::Quit {
                break;
            }
            continue;
        }
        repl.turn(engine, input)?;
    }
    Ok(())
}

/// Whether the REPL keeps reading input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReplFlow {
    /// The command was handled; read the next line.
    Next,
    /// Leave the REPL.
    Quit,
}

/// Everything the chat REPL carries from one line to the next.
struct Repl<'a> {
    opts: &'a CliRunOpts,
    term: Term,
    effort: f32,
    effort_label: String,
    temperature: f32,
    history: Vec<ChatMessage>,
    /// Ids of the turns already encoded, so a turn only tokenizes what is new.
    prompt_cache: ChatPromptCache,
    /// Type-ahead handling for the prompt that follows the previous reply.
    type_ahead: TypeAheadFlush,
}

impl<'a> Repl<'a> {
    /// Build the REPL state from the CLI options.
    fn new(opts: &'a CliRunOpts, term: Term) -> Result<Self, String> {
        let effort = parse_effort(Some(&opts.effort))?;
        let mut history: Vec<ChatMessage> = Vec::new();
        if let Some(sys) = &opts.system {
            history.push(ChatMessage {
                role: "system".to_owned(),
                content: sys.clone(),
                ..ChatMessage::default()
            });
        }
        Ok(Self {
            opts,
            term,
            effort,
            effort_label: opts.effort.clone(),
            temperature: opts.temperature,
            history,
            prompt_cache: ChatPromptCache::default(),
            type_ahead: TypeAheadFlush::default(),
        })
    }

    /// Print the banner shown once at startup.
    fn announce(&self, engine: &Engine) {
        let (tty, label) = (self.term.tty, &self.effort_label);
        println!(
            "\n{}{}inkwell chat{}  {}model={} · ctx={} · effort={label} · temp={:.2}{}",
            color(tty, BOLD),
            color(tty, CYAN),
            color(tty, RESET),
            color(tty, DIM),
            engine.model_id(),
            engine.max_ctx(),
            self.temperature,
            color(tty, RESET)
        );
        println!(
            "{}commands: {}{}\n",
            color(tty, DIM),
            COMMAND_HELP,
            color(tty, RESET)
        );
    }

    /// Handle one slash command.
    fn command(&mut self, cmd: ChatCommand<'_>) -> ReplFlow {
        let tty = self.term.tty;
        match cmd {
            ChatCommand::Quit => return ReplFlow::Quit,
            ChatCommand::Clear => {
                self.history.retain(|m| m.role == "system");
                self.prompt_cache.invalidate();
                println!("{}history cleared.{}\n", color(tty, DIM), color(tty, RESET));
            }
            ChatCommand::Effort(arg) => self.set_effort(arg),
            ChatCommand::Temp(arg) => self.set_temperature(arg),
            ChatCommand::System(arg) => self.set_system(arg),
            ChatCommand::Help => {
                println!("{}{COMMAND_HELP}{}\n", color(tty, DIM), color(tty, RESET));
            }
            ChatCommand::Unknown(name) => println!(
                "{}unknown command: /{name} (try /help){}\n",
                color(tty, YELLOW),
                color(tty, RESET)
            ),
        }
        ReplFlow::Next
    }

    /// `/effort`: apply a level, or print the usage line when none was given.
    fn set_effort(&mut self, arg: &str) {
        let tty = self.term.tty;
        if arg.is_empty() {
            println!("{}{EFFORT_USAGE}{}\n", color(tty, YELLOW), color(tty, RESET));
            return;
        }
        match parse_effort(Some(arg)) {
            Ok(level) => {
                self.effort = level;
                arg.clone_into(&mut self.effort_label);
                // The effort block is part of the prompt text, so the ids of the
                // turns encoded for the old level are no longer a prefix.
                self.prompt_cache.invalidate();
                println!(
                    "{}effort set to {} ({level}).{}\n",
                    color(tty, DIM),
                    self.effort_label,
                    color(tty, RESET)
                );
            }
            Err(e) => println!("{}{e}{}\n", color(tty, YELLOW), color(tty, RESET)),
        }
    }

    /// `/temp`: apply a temperature in `0.0..=2.0`.
    fn set_temperature(&mut self, arg: &str) {
        let tty = self.term.tty;
        // The finite range check rejects NaN and both infinities.
        match arg.parse::<f32>().ok().filter(|v| (0.0..=2.0).contains(v)) {
            Some(v) => {
                self.temperature = v;
                println!(
                    "{}temperature set to {v:.2}.{}\n",
                    color(tty, DIM),
                    color(tty, RESET)
                );
            }
            None => println!(
                "{}usage: /temp <float in 0.0..=2.0>{}\n",
                color(tty, YELLOW),
                color(tty, RESET)
            ),
        }
    }

    /// `/system`: replace the system prompt, or clear it when no text is given.
    fn set_system(&mut self, arg: &str) {
        let tty = self.term.tty;
        self.history.retain(|m| m.role != "system");
        self.prompt_cache.invalidate();
        if arg.is_empty() {
            println!(
                "{}system prompt cleared.{}\n",
                color(tty, DIM),
                color(tty, RESET)
            );
            return;
        }
        self.history.insert(
            0,
            ChatMessage {
                role: "system".to_owned(),
                content: arg.to_owned(),
                ..ChatMessage::default()
            },
        );
        println!(
            "{}system prompt updated.{}\n",
            color(tty, DIM),
            color(tty, RESET)
        );
    }

    /// Send one user message and print the reply (Ctrl+C cancels it).
    fn turn(&mut self, engine: &mut Engine, input: &str) -> Result<(), String> {
        self.history.push(ChatMessage {
            role: "user".to_owned(),
            content: input.to_owned(),
            ..ChatMessage::default()
        });

        let ids = self
            .prompt_cache
            .encode(engine.tokenizer(), &self.history, self.effort)?;
        let params = GenParams {
            max_tokens: self.opts.max_tokens,
            temperature: self.temperature,
            top_p: self.opts.top_p,
            top_k: self.opts.top_k,
            stop: self.opts.stop.clone(),
            chat_mode: true,
            ..GenParams::default()
        };
        let marker = self.term.reply_marker();
        let tty = self.term.tty;

        INTERRUPTED.store(false, Ordering::SeqCst);
        let mut reply = String::new();
        let mut reasoning = String::new();
        let mut printer = StreamPrinter::stdout("\n");
        let mut out = io::stdout().lock();

        let result = engine.generate(&ids, &params, &INTERRUPTED, |chunk| {
            printer.begin(&mut out, &marker);
            match &chunk {
                GenChunk::Reasoning(s) => reasoning.push_str(s),
                GenChunk::Content(s) => reply.push_str(s),
                GenChunk::ToolCall(_) => {}
            }
            printer.chunk(&mut out, &chunk);
            true
        });
        let interrupted = INTERRUPTED.swap(false, Ordering::SeqCst);
        // Only an interrupted reply leaves a stale line (and its `^C` echo) in
        // the terminal buffer, so only then may the next prompt discard it.
        if interrupted {
            self.type_ahead.interrupt();
        } else {
            self.type_ahead.clear();
        }
        printer.finish(&mut out);
        let _ = writeln!(out);
        let _ = out.flush();
        drop(out);

        match result {
            Ok(stats) => {
                if interrupted {
                    println!("{}interrupted (Ctrl+C){}", color(tty, DIM), color(tty, RESET));
                }
                println!(
                    "{}{}{}\n",
                    color(tty, DIM),
                    format_stats(&stats),
                    color(tty, RESET)
                );
                self.history.push(ChatMessage {
                    role: "assistant".to_owned(),
                    content: reply,
                    reasoning_content: if reasoning.is_empty() {
                        None
                    } else {
                        Some(reasoning)
                    },
                    ..ChatMessage::default()
                });
            }
            Err(e) => {
                self.history.pop();
                // The cached ids covered the turn that just failed, so the next
                // prompt must be encoded from scratch.
                self.prompt_cache.invalidate();
                // A full context window is recoverable interactively.
                let hint = if matches!(e, EngineError::PromptTooLong { .. }) {
                    " (try /clear)"
                } else {
                    ""
                };
                println!(
                    "\n{}error: {e}{hint}{}\n",
                    color(tty, YELLOW),
                    color(tty, RESET)
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_command, ChatCommand, LineEditor, Step, TypeAhead, TypeAheadFlush};

    /// A line editor helper: feed every byte, keep the last non-`Continue` step.
    fn feed(editor: &mut LineEditor, bytes: &[u8]) -> Step {
        let mut last = Step::Continue;
        for &byte in bytes {
            let step = editor.feed(byte);
            if step != Step::Continue {
                last = step;
            }
        }
        last
    }

    #[test]
    fn bracketed_paste_keeps_ansi_sequences_and_a_trailing_escape() {
        let mut editor = LineEditor::default();
        assert_eq!(feed(&mut editor, b"\x1b[200~"), Step::Continue);
        // ANSI colour codes inside a paste are data, not editor commands.
        assert_eq!(feed(&mut editor, b"\x1b[31mred\x1b[0m"), Step::Continue);
        // A trailing partial ESC belongs to the pasted text; it must not be
        // parsed as an escape sequence and must not end the paste.
        assert_eq!(feed(&mut editor, b"\x1b["), Step::Continue);
        assert!(editor.in_paste(), "paste must still be open");
        assert_eq!(
            feed(&mut editor, b"\x1b[201~"),
            Step::Echo(b"\x1b[31mred\x1b[0m\x1b[".to_vec())
        );
        assert!(!editor.in_paste(), "paste must be closed");
        assert_eq!(
            feed(&mut editor, b"\r"),
            Step::Submit("\x1b[31mred\x1b[0m\x1b[".to_owned())
        );
    }

    #[test]
    fn multi_line_paste_counts_lines_and_normalizes_crlf() {
        let mut editor = LineEditor::default();
        assert_eq!(feed(&mut editor, b"\x1b[200~"), Step::Continue);
        assert_eq!(feed(&mut editor, b"a\r\nb\rc\x1b[201~"), Step::PasteBanner(2));
        assert_eq!(editor.line(), "a\nb\nc");
    }

    #[test]
    fn paste_survives_a_lone_escape_and_arrow_keys_are_ignored() {
        let mut editor = LineEditor::default();
        // A bare ESC outside a paste does not swallow the next character.
        assert_eq!(feed(&mut editor, b"\x1bh"), Step::Echo(b"h".to_vec()));
        // An arrow key is a CSI sequence and changes nothing.
        assert_eq!(feed(&mut editor, b"\x1b[A"), Step::Continue);
        assert_eq!(editor.line(), "h");
    }

    #[test]
    fn ctrl_c_and_ctrl_d_end_or_clear_the_line() {
        let mut editor = LineEditor::default();
        assert_eq!(feed(&mut editor, b"\x04"), Step::Eof);
        assert_eq!(feed(&mut editor, b"abc\x15"), Step::ClearLine);
        assert_eq!(editor.line(), "");
        assert_eq!(feed(&mut editor, b"abc\x03"), Step::Interrupt);
        assert_eq!(editor.line(), "");
        assert_eq!(feed(&mut editor, b"\x03"), Step::Eof);
    }

    #[test]
    fn ctrl_d_mid_line_is_ignored_instead_of_inserting_a_control_byte() {
        let mut editor = LineEditor::default();
        assert_eq!(feed(&mut editor, b"abc\x04def"), Step::Echo(b"f".to_vec()));
        assert_eq!(editor.line(), "abcdef", "Ctrl+D must not enter the line");
        // On an empty line Ctrl+D is still end-of-file.
        let mut empty = LineEditor::default();
        assert_eq!(empty.feed(0x04), Step::Eof);
    }

    #[test]
    fn unimplemented_control_bytes_never_reach_the_line() {
        let mut editor = LineEditor::default();
        assert_eq!(editor.feed(b'a'), Step::Echo(b"a".to_vec()));
        // Chords the editor does not implement: Ctrl+@/A/B/E/F/G/Tab/K/L/N/Z/\
        // (0x03, 0x08, 0x0a, 0x0d, 0x15 and 0x1b are real commands, above).
        for byte in [0x00u8, 0x01, 0x02, 0x05, 0x06, 0x07, 0x09, 0x0b, 0x0c, 0x0e, 0x1a, 0x1c] {
            assert_eq!(
                editor.feed(byte),
                Step::Continue,
                "0x{byte:02x} must be swallowed"
            );
        }
        assert_eq!(editor.line(), "a");
        // DEL is backspace, which still works.
        assert_eq!(editor.feed(0x7f), Step::Echo(b"\x08 \x08".to_vec()));
        assert_eq!(editor.line(), "");
    }

    #[test]
    fn backspace_drops_a_whole_multibyte_character() {
        let mut editor = LineEditor::default();
        // "é" is C3 A9.
        assert_eq!(feed(&mut editor, b"a\xc3\xa9"), Step::Echo(vec![0xA9]));
        assert_eq!(feed(&mut editor, b"\x7f"), Step::Echo(b"\x08 \x08".to_vec()));
        assert_eq!(editor.line(), "a");
    }

    #[test]
    fn parse_command_recognizes_clear_and_reset() {
        assert_eq!(parse_command("/clear"), Some(ChatCommand::Clear));
        assert_eq!(parse_command("/reset"), Some(ChatCommand::Clear));
    }

    #[test]
    fn parse_command_keeps_the_effort_argument_verbatim() {
        assert_eq!(
            parse_command("/effort xhigh"),
            Some(ChatCommand::Effort("xhigh"))
        );
        // The level itself is validated by `parse_effort` at the call site.
        assert_eq!(
            parse_command("/effort bogus"),
            Some(ChatCommand::Effort("bogus"))
        );
        assert_eq!(parse_command("/effort"), Some(ChatCommand::Effort("")));
    }

    #[test]
    fn parse_command_ignores_case_and_any_whitespace() {
        assert_eq!(parse_command("/Help"), Some(ChatCommand::Help));
        assert_eq!(parse_command("/HELP"), Some(ChatCommand::Help));
        assert_eq!(parse_command("/effort\txhigh"), Some(ChatCommand::Effort("xhigh")));
        assert_eq!(parse_command("/Quit"), Some(ChatCommand::Quit));
        assert_eq!(parse_command("/q"), Some(ChatCommand::Quit));
        // An empty argument is kept empty, so the REPL can print usage.
        assert_eq!(parse_command("/effort"), Some(ChatCommand::Effort("")));
        assert_eq!(parse_command("/system"), Some(ChatCommand::System("")));
    }

    #[test]
    fn parse_command_passes_temperature_text_through_for_validation() {
        // `nan` parses as f32 but must be rejected by the REPL's range check.
        assert_eq!(parse_command("/temp nan"), Some(ChatCommand::Temp("nan")));
        assert_eq!(parse_command("/temp 3.0"), Some(ChatCommand::Temp("3.0")));
    }

    #[test]
    fn parse_command_keeps_spaces_in_the_system_prompt() {
        assert_eq!(
            parse_command("/system be terse and exact"),
            Some(ChatCommand::System("be terse and exact"))
        );
        assert_eq!(
            parse_command("/system   padded  "),
            Some(ChatCommand::System("padded"))
        );
    }

    #[test]
    fn parse_command_reports_unknown_commands_and_ignores_plain_messages() {
        assert_eq!(parse_command("/nope"), Some(ChatCommand::Unknown("nope")));
        assert_eq!(parse_command("/"), Some(ChatCommand::Unknown("")));
        assert_eq!(parse_command("hello /clear"), None);
        assert_eq!(parse_command(""), None);
    }

    #[test]
    fn type_ahead_is_only_discarded_after_an_interrupted_reply() {
        let mut flush = TypeAheadFlush::default();
        assert_eq!(
            flush.take(),
            TypeAhead::Keep,
            "the first prompt must keep input typed while the model was loading"
        );

        // A reply that ran to completion leaves typed-ahead input alone.
        flush.clear();
        assert_eq!(
            flush.take(),
            TypeAhead::Keep,
            "typed-ahead text belongs to the next message"
        );

        // Ctrl+C asks for exactly one flush: the stale line it left behind.
        flush.interrupt();
        assert_eq!(
            flush.take(),
            TypeAhead::Discard,
            "an interrupted reply must discard its line"
        );
        assert_eq!(flush.take(), TypeAhead::Keep, "the request must not repeat");

        // A later clean reply clears an older request instead of stacking.
        flush.interrupt();
        flush.clear();
        assert_eq!(flush.take(), TypeAhead::Keep);
    }
}
