//! High-level inference engine wrapping `Runner`, `Tokenizer`, and `Sampler`.

use crate::chat_template::{
    parse_tool_invocation, InklingSpecialIds, InklingStreamParser, StreamChannel, TokenAction,
    ToolCall,
};
use inkwell_core::InklingConfig;
use inkwell_gguf::GgufFile;
use inkwell_run::runner::Runner;
use inkwell_sampler::{apply_penalties, Penalties, Rng, Sampler};
use inkwell_tokenizer::Tokenizer;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// GGUF tokenizer sidecar that ships next to the EXL3 safetensors shards.
pub const TOKENIZER_GGUF: &str = "Inkling-2-Mini-UD-IQ2_XXS.gguf";

/// Why a generation request failed.
///
/// The HTTP server used to recover the status and `error.code` by substring
/// matching the message text, so any rewording silently turned a client error
/// into a 500. The variant now carries both facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineError {
    /// The prompt had no tokens at all.
    EmptyPrompt,
    /// The prompt does not fit the configured context window.
    PromptTooLong {
        /// Prompt length (or the position the prompt would end at).
        len: usize,
        /// Configured context window.
        max_ctx: usize,
    },
    /// The tokenizer could not decode a generated token id.
    Decode(String),
    /// An engine invariant failed (position or length overflow).
    Internal(&'static str),
}

impl EngineError {
    /// HTTP status this failure must surface as: `400` for bad client input,
    /// `500` for an internal engine failure.
    #[must_use]
    pub const fn http_status(&self) -> u16 {
        match self {
            Self::EmptyPrompt | Self::PromptTooLong { .. } => 400,
            Self::Decode(_) | Self::Internal(_) => 500,
        }
    }

    /// OpenAI-compatible `error.code` that pairs with [`Self::http_status`].
    #[must_use]
    pub const fn error_code(&self) -> &'static str {
        match self {
            Self::EmptyPrompt => "invalid_request",
            Self::PromptTooLong { .. } => "context_length_exceeded",
            Self::Decode(_) | Self::Internal(_) => "internal_error",
        }
    }
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyPrompt => f.write_str("prompt cannot be empty"),
            Self::PromptTooLong { len, max_ctx } => {
                write!(f, "prompt length ({len}) exceeds max_ctx ({max_ctx})")
            }
            Self::Decode(detail) => write!(f, "decode error: {detail}"),
            Self::Internal(detail) => f.write_str(detail),
        }
    }
}

impl std::error::Error for EngineError {}

/// Locate the GGUF file that carries the tokenizer for `model_path`.
///
/// A standalone `.gguf` is its own tokenizer. For an EXL3 shard directory the
/// sidecar is looked for beside the shards, then in the installed models
/// directory (`INKWELL_MODELS_DIR`, default `~/models`), and `INKWELL_TOK_GGUF`
/// overrides every one of those. Shared by `Engine::load` and the developer
/// harness so both honour the same override chain.
///
/// # Errors
///
/// Returns the missing-sidecar message (naming `INKWELL_TOK_GGUF`) when an EXL3
/// directory has no reachable tokenizer GGUF.
pub fn resolve_tokenizer_sidecar(model_path: &str) -> Result<std::path::PathBuf, String> {
    let p = Path::new(model_path);
    if !p.is_dir() {
        return Ok(p.to_path_buf());
    }
    if let Ok(env_gg) = std::env::var("INKWELL_TOK_GGUF") {
        if !env_gg.trim().is_empty() {
            return Ok(Path::new(&env_gg).to_path_buf());
        }
    }
    let local = p.join(TOKENIZER_GGUF);
    if local.is_file() {
        return Ok(local);
    }
    // Shared sidecar next to the installed models, honouring INKWELL_MODELS_DIR
    // instead of assuming ~/models.
    let models_dir = crate::models::models_dir();
    for candidate in [
        models_dir.join("inkling").join(TOKENIZER_GGUF),
        models_dir.join(TOKENIZER_GGUF),
    ] {
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(format!(
        "no tokenizer sidecar for {model_path}: expected {TOKENIZER_GGUF} next to the shards or in {}, or set INKWELL_TOK_GGUF to the GGUF path",
        models_dir.display()
    ))
}

/// Repetition-penalty history depth.
///
/// `Penalties::last_n` is 64, so older ids never affect a sample; dropping them
/// keeps a long generation from growing its history without bound.
const PENALTY_WINDOW: usize = 64;

/// The last [`PENALTY_WINDOW`] generated ids, kept in a fixed-size ring.
///
/// [`apply_penalties`] only needs the *multiset* of recent ids: it copies the
/// window, sorts it, and counts occurrences, so neither the order nor anything
/// older than the window can change a logit. With `Penalties::last_n` equal to
/// `PENALTY_WINDOW`, overwriting the oldest slot is exactly equivalent to
/// `Vec::remove(0)` but stays O(1) per generated token instead of shifting 63
/// ids for every token of a long reply.
#[derive(Debug)]
struct RecentTokens {
    ids: Vec<u32>,
    /// Slot the next id overwrites once the ring is full.
    pos: usize,
}

impl RecentTokens {
    fn new() -> Self {
        Self {
            ids: Vec::with_capacity(PENALTY_WINDOW),
            pos: 0,
        }
    }

    /// Record a freshly sampled id, forgetting the oldest one when full.
    fn push(&mut self, id: u32) {
        if self.ids.len() < PENALTY_WINDOW {
            self.ids.push(id);
            return;
        }
        self.ids[self.pos] = id;
        self.pos = (self.pos + 1) % PENALTY_WINDOW;
    }

    /// The ids currently in the window, in ring order.
    fn as_slice(&self) -> &[u32] {
        &self.ids
    }
}

/// Sampling and stop controls for one generation request.
#[derive(Debug, Clone)]
pub struct GenParams {
    /// Maximum tokens to generate.
    pub max_tokens: usize,
    /// Sampling temperature (`0.0` = fast greedy path).
    pub temperature: f32,
    /// Nucleus sampling threshold (`1.0` = disabled).
    pub top_p: f32,
    /// Top-k sampling cap (`0` = disabled).
    pub top_k: usize,
    /// Min-p threshold (`0.0` = disabled).
    pub min_p: f32,
    /// Repetition penalty (`1.0` = disabled).
    pub repeat_penalty: f32,
    /// Presence penalty (`0.0` = disabled): subtracted once from every logit
    /// whose token already appeared in the recent window.
    pub presence_penalty: f32,
    /// Frequency penalty (`0.0` = disabled): subtracted once per occurrence.
    pub frequency_penalty: f32,
    /// Optional deterministic RNG seed.
    pub seed: Option<u64>,
    /// Stop strings (generation halts when output ends with any stop string).
    pub stop: Vec<String>,
    /// When true, parse Inkling-2 `<|content_thinking|>` / `<|content_text|>` framing.
    pub chat_mode: bool,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            max_tokens: 2048,
            temperature: 0.0,
            top_p: 0.95,
            top_k: 40,
            min_p: 0.05,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: None,
            stop: Vec::new(),
            chat_mode: true,
        }
    }
}

/// One streamed delta piece.
#[derive(Debug, Clone)]
pub enum GenChunk {
    /// Visible assistant / completion text.
    Content(String),
    /// Reasoning text (`<|content_thinking|>`).
    Reasoning(String),
    /// Structured tool invocation (`<|content_invoke_tool_json|>` / `<|content_invoke_tool_text|>`).
    ToolCall(ToolCall),
}

/// Completed generation summary.
#[derive(Debug, Clone)]
pub struct GenStats {
    /// Full prompt length in tokens (API usage accounting).
    pub prompt_tokens: usize,
    /// Prompt tokens newly processed during this call after KV-prefix reuse.
    pub prefilled_tokens: usize,
    /// Number of tokens generated.
    pub completion_tokens: usize,
    /// Wall-clock prefill time in milliseconds.
    pub prefill_ms: f64,
    /// Wall-clock decode time in milliseconds.
    pub decode_ms: f64,
    /// `finish_reason` reported to the API client: `"stop"` or `"length"`.
    pub finish_reason: &'static str,
}

impl GenStats {
    /// Prefill throughput in tokens/sec.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "throughput counters fit f64's mantissa"
    )]
    pub fn prefill_tps(&self) -> f64 {
        if self.prefill_ms > 0.0 {
            self.prefilled_tokens as f64 / (self.prefill_ms * 1e-3)
        } else {
            0.0
        }
    }

    /// Decode throughput in tokens/sec.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "throughput counters fit f64's mantissa"
    )]
    pub fn decode_tps(&self) -> f64 {
        if self.decode_ms > 0.0 {
            self.completion_tokens as f64 / (self.decode_ms * 1e-3)
        } else {
            0.0
        }
    }
}

/// Tokens actually processed by prefill for a `prompt_len`-token prompt when
/// the KV cache already held `start_pos` tokens. The last prompt token seeds
/// decoding and never belongs to the prefill delta, so it is excluded.
fn prefill_delta_len(prompt_len: usize, start_pos: usize) -> usize {
    prompt_len.saturating_sub(1).saturating_sub(start_pos)
}

/// Byte offset of the earliest stop-string occurrence in `hay`, if any.
fn find_stop(hay: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| hay.find(s.as_str()))
        .min()
}

/// Bytes at the tail of `buf` that must be held back because they could still
/// grow into a stop string.
///
/// Only a tail that is a proper prefix of some stop string is held, so ordinary
/// text streams out as soon as it cannot become a match.
fn prefix_holdback_len(buf: &str, stops: &[String], max_stop_len: usize) -> usize {
    let max_hold = max_stop_len.saturating_sub(1).min(buf.len());
    for len in (1..=max_hold).rev() {
        let start = buf.len() - len;
        if !buf.is_char_boundary(start) {
            continue;
        }
        let tail = &buf[start..];
        if stops
            .iter()
            .any(|s| s.len() > tail.len() && s.starts_with(tail))
        {
            return len;
        }
    }
    0
}

/// Result of feeding one decoded content chunk through a [`StopGate`].
#[derive(Debug, PartialEq, Eq)]
enum GateOut {
    /// Emit these bytes (possibly none) and keep generating.
    Continue(String),
    /// A stop string matched: emit these bytes (possibly none), then halt.
    Stop(String),
}

/// Holds back reply bytes that could still turn into a stop string.
///
/// Without the holdback a stop split across two chunks (`"ST"` + `"OP"` for
/// stop `"STOP"`) would leak its prefix into the stream before the match is
/// detected. Held bytes are released when generation ends without a match.
#[derive(Debug, Default)]
struct StopGate {
    /// Bytes received but not yet safe to emit.
    pending: String,
    /// Longest stop string (`0` = nothing to wait for, hold nothing back).
    max_stop_len: usize,
}

impl StopGate {
    fn new(stops: &[String]) -> Self {
        Self {
            pending: String::new(),
            max_stop_len: stops.iter().map(String::len).max().unwrap_or(0),
        }
    }

    /// `true` when no usable stop string is configured.
    fn disabled(&self) -> bool {
        self.max_stop_len == 0
    }

    /// Append `text` and decide which bytes may be emitted now.
    fn feed(&mut self, text: &str, stops: &[String]) -> GateOut {
        self.pending.push_str(text);
        if self.disabled() {
            return GateOut::Continue(std::mem::take(&mut self.pending));
        }
        // The pending buffer only ever holds back a stop prefix, so it is at
        // most `max_stop_len - 1` bytes plus this chunk: scanning it is O(chunk).
        if let Some(end) = find_stop(&self.pending, stops) {
            let mut emitted = std::mem::take(&mut self.pending);
            emitted.truncate(end);
            return GateOut::Stop(emitted);
        }
        let hold = prefix_holdback_len(&self.pending, stops, self.max_stop_len);
        let emit_len = self.pending.len() - hold;
        let mut emitted = std::mem::take(&mut self.pending);
        self.pending = emitted.split_off(emit_len);
        GateOut::Continue(emitted)
    }

    /// Everything still held back when generation ended without a stop match.
    fn flush(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

/// Incremental UTF-8 decoder that buffers incomplete multi-byte sequences across tokens.
#[derive(Debug, Default)]
struct Utf8StreamDecoder {
    buf: Vec<u8>,
}

impl Utf8StreamDecoder {
    /// Decode `bytes`, appending every complete sequence to `out`.
    ///
    /// An invalid byte yields one `U+FFFD`; an incomplete trailing sequence is
    /// kept for the next call.
    fn push_into(&mut self, bytes: &[u8], out: &mut String) {
        self.buf.extend_from_slice(bytes);
        while !self.buf.is_empty() {
            match std::str::from_utf8(&self.buf) {
                Ok(s) => {
                    out.push_str(s);
                    self.buf.clear();
                    return;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        // SAFETY: `valid_up_to` is exactly the length of the
                        // valid UTF-8 prefix `from_utf8` just accepted, so
                        // re-validating it with a second scan is wasted work.
                        out.push_str(unsafe { std::str::from_utf8_unchecked(&self.buf[..valid]) });
                    }
                    let Some(bad) = e.error_len() else {
                        // Incomplete trailing sequence: keep it for the next push.
                        self.buf.drain(..valid);
                        return;
                    };
                    out.push('\u{FFFD}');
                    self.buf.drain(..valid + bad);
                }
            }
        }
    }

    /// Decode whatever is left, replacing a truncated tail with `U+FFFD`.
    fn flush_into(&mut self, out: &mut String) {
        if self.buf.is_empty() {
            return;
        }
        out.push_str(&String::from_utf8_lossy(&self.buf));
        self.buf.clear();
    }
}

/// Loaded model runner + tokenizer ready for interactive or HTTP serving.
#[derive(Debug)]
pub struct Engine {
    runner: Runner,
    tokenizer: Tokenizer,
    model_id: String,
    max_ctx: usize,
    /// Stream-parser special token ids, resolved once at load time.
    special: InklingSpecialIds,
    /// Exact sequence of token ids currently committed in the runner's KV cache + conv state.
    cached_ids: Vec<u32>,
    /// Shortest prompt delta worth batching (`INKWELL_PREFILL_MIN`, read once at load).
    prefill_min: usize,
    /// Batched prefill on/off (EXL3 checkpoints only, `INKWELL_NO_PREFILL`, read once at load).
    prefill_batched: bool,
}

impl Engine {
    /// Load a model directory (EXL3 safetensors + GGUF tokenizer sidecar) or standalone `.gguf`.
    ///
    /// # Errors
    ///
    /// Returns `Err` when the GGUF (or its `INKWELL_TOK_GGUF` override) cannot be
    /// opened, the tokenizer cannot be built from it, a standalone GGUF carries an
    /// invalid config, or the weights fail to load into the runner.
    pub fn load(model_path: &str, max_ctx: usize) -> Result<Self, String> {
        inkwell_run::prof::init();
        let p = Path::new(model_path);
        let is_dir = p.is_dir();
        let gguf_path = resolve_tokenizer_sidecar(model_path)?;
        let gg = {
            let _g = inkwell_run::prof::guard("gguf_open");
            GgufFile::open(&gguf_path).map_err(|e| {
                format!("failed to open GGUF {}: {e}", gguf_path.display())
            })?
        };
        let tokenizer = {
            let _g = inkwell_run::prof::guard("tokenizer");
            Tokenizer::from_gguf(&gg).map_err(|e| format!("failed to load tokenizer: {e}"))?
        };
        inkwell_run::prof::mark("tokenizer_done");
        let cfg = if is_dir {
            InklingConfig::rexl3()
        } else {
            InklingConfig::from_gguf(&gg)
                .map_err(|e| format!("invalid GGUF config: {e}"))?
        };
        let model_id = p
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.strip_suffix(".gguf").unwrap_or(s))
            .filter(|s| !s.is_empty())
            .unwrap_or("inkling-2-mini")
            .to_owned();

        let max_ctx_i64 = i64::try_from(max_ctx).map_err(|_| "max_ctx overflow".to_owned())?;
        let runner = if is_dir {
            let repo = {
                let _g = inkwell_run::prof::guard("strepo_open");
                inkwell_st::StRepo::open(model_path)
                    .map_err(|e| format!("failed to open safetensors repo {model_path}: {e}"))?
            };
            inkwell_run::prof::mark("strepo_done");
            Runner::load_st(&repo, &cfg, max_ctx_i64)
        } else {
            Runner::load(&gg, &cfg, max_ctx_i64)
        };

        inkwell_run::prof::mark("engine_ready");
        let special = InklingSpecialIds::new(&tokenizer);
        // Legacy tuning knobs, resolved once instead of on every request.
        let prefill_min = std::env::var("INKWELL_PREFILL_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(24);
        // `Runner::prefill_chunked` panics on a non-EXL3 model when the prompt
        // spans more than one row, so gate batched prefill on EXL3 support.
        let prefill_batched =
            runner.supports_batched_prefill() && std::env::var_os("INKWELL_NO_PREFILL").is_none();
        Ok(Self {
            runner,
            tokenizer,
            model_id,
            max_ctx,
            special,
            cached_ids: Vec::new(),
            prefill_min,
            prefill_batched,
        })
    }

    /// Model identifier exposed in CLI headers and `/v1/models`.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Configured maximum context length.
    #[must_use]
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Access the loaded tokenizer.
    #[must_use]
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Run prefill + decode for `prompt_ids`, invoking `on_chunk` for each decoded piece.
    ///
    /// `cancel` is polled before prefill, between serial prefill tokens, and before
    /// every decode step, so a client that hung up (or Ctrl+C in the terminal) stops
    /// costing GPU time at once. Return `false` from `on_chunk` to abort early too.
    ///
    /// # Errors
    ///
    /// Returns `Err` for an empty prompt, a prompt that does not fit `max_ctx`,
    /// a context position overflow, or a tokenizer decode failure.
    #[allow(
        clippy::too_many_lines,
        reason = "prefill -> decode -> flush reads better as one linear pipeline"
    )]
    pub fn generate<F>(
        &mut self,
        prompt_ids: &[u32],
        params: &GenParams,
        cancel: &AtomicBool,
        on_chunk: F,
    ) -> Result<GenStats, EngineError>
    where
        F: FnMut(GenChunk) -> bool,
    {
        if prompt_ids.is_empty() {
            return Err(EngineError::EmptyPrompt);
        }
        if prompt_ids.len() >= self.max_ctx {
            return Err(EngineError::PromptTooLong {
                len: prompt_ids.len(),
                max_ctx: self.max_ctx,
            });
        }

        let prompt_len = prompt_ids.len();
        // A client that is already gone must not cost a single GPU op.
        if cancel.load(Ordering::Relaxed) {
            return Ok(empty_stats(prompt_len));
        }

        let t_prefill = Instant::now();
        let prefill = self.prefill_prompt(prompt_ids, cancel, t_prefill)?;
        if prefill.cancelled {
            // Prefill stopped part-way: report what was done and never decode.
            let mut stats = empty_stats(prompt_len);
            stats.prefilled_tokens = prefill.prefilled_tokens;
            stats.prefill_ms = prefill.prefill_ms;
            return Ok(stats);
        }
        let mut pos = prefill.pos;

        let t_decode = Instant::now();
        let DecodeSetup {
            max_gen,
            mut rng,
            sampler,
            penalties,
            fast_greedy,
        } = decode_setup(params, self.max_ctx, prompt_len);
        let mut parser = InklingStreamParser::from_ids(self.special);
        let eos_id = self.special.eos_id;
        let end_turn_id = self.special.eot_id;

        let mut streamer = Streamer::new(on_chunk, &params.stop);
        let mut recent = RecentTokens::new();
        let mut tok_bytes: Vec<u8> = Vec::with_capacity(32);
        let mut cur_id = prompt_ids[prompt_len - 1];
        let mut completion_tokens = 0usize;
        let mut finish_reason = "length";
        // Set when generation stops on a stop string or an aborted consumer:
        // whatever bytes the UTF-8 decoders still buffer are a truncated tail,
        // so flushing them would leak a trailing U+FFFD into the reply.
        let mut cut_mid_stream = false;

        // `pos` is the KV position prefill left off at, not a loop index, so
        // `enumerate` would not express it.
        #[allow(
            clippy::explicit_counter_loop,
            reason = "pos continues from the prefill position instead of starting at zero"
        )]
        for _ in 0..max_gen {
            // Per-decode-step cancellation: a hung-up client burns at most one
            // more token before the engine wins back its GPU time.
            if cancel.load(Ordering::Relaxed) {
                finish_reason = "stop";
                cut_mid_stream = true;
                break;
            }
            let next_id = if fast_greedy {
                self.runner.step_id(cur_id, pos)
            } else {
                let mut logits = self.runner.step(cur_id, pos);
                apply_penalties(&mut logits, recent.as_slice(), &penalties);
                sampler.sample(&logits, &mut rng)
            };
            self.cached_ids.push(cur_id);
            pos += 1;
            cur_id = next_id;
            completion_tokens += 1;
            if !fast_greedy {
                recent.push(next_id);
            }

            let action = if params.chat_mode {
                parser.feed(next_id)
            } else if next_id == eos_id || end_turn_id == Some(next_id) {
                TokenAction::Stop
            } else {
                TokenAction::Emit(StreamChannel::Content)
            };

            match action {
                // Natural end of sequence: flush the decoders afterwards.
                TokenAction::Stop => {
                    finish_reason = "stop";
                    break;
                }
                TokenAction::Skip => {}
                other => {
                    tok_bytes.clear();
                    self.tokenizer
                        .decode_bytes_into(next_id, &mut tok_bytes)
                        .map_err(|e| EngineError::Decode(e.to_string()))?;
                    if !streamer.act(other, &tok_bytes) {
                        finish_reason = "stop";
                        cut_mid_stream = true;
                        break;
                    }
                }
            }
        }

        if !cut_mid_stream {
            streamer.finish();
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1e3;
        Ok(GenStats {
            prompt_tokens: prompt_len,
            prefilled_tokens: prefill.prefilled_tokens,
            completion_tokens,
            prefill_ms: prefill.prefill_ms,
            decode_ms,
            finish_reason,
        })
    }

    /// Bring the runner's KV + conv state up to `prompt_ids[..len - 1]`.
    ///
    /// The last prompt token seeds decoding and is never prefilled.
    ///
    /// # Errors
    ///
    /// Returns `Err` when a context position or length does not fit `i64`/`max_ctx`.
    fn prefill_prompt(
        &mut self,
        prompt_ids: &[u32],
        cancel: &AtomicBool,
        t0: Instant,
    ) -> Result<PrefillOutcome, EngineError> {
        let prompt_len = prompt_ids.len();
        // Reuse existing KV + conv state when the new prompt strictly extends the
        // exact token sequence already committed on the GPU (multi-turn chat / serve).
        let can_reuse = !self.cached_ids.is_empty()
            && self.cached_ids.len() < prompt_len
            && prompt_ids.starts_with(&self.cached_ids);

        let start_pos = if can_reuse {
            self.cached_ids.len()
        } else {
            self.runner.reset();
            self.cached_ids.clear();
            0
        };

        let mut pos =
            i64::try_from(start_pos).map_err(|_| EngineError::Internal("start position overflow"))?;
        if start_pos < prompt_len - 1 {
            let delta = &prompt_ids[start_pos..prompt_len - 1];
            self.prefill(delta, pos, cancel)?;
            if cancel.load(Ordering::Relaxed) {
                return Ok(PrefillOutcome {
                    pos,
                    prefill_ms: t0.elapsed().as_secs_f64() * 1e3,
                    prefilled_tokens: self.cached_ids.len().saturating_sub(start_pos),
                    cancelled: true,
                });
            }
            pos += i64::try_from(delta.len())
                .map_err(|_| EngineError::Internal("prefill length overflow"))?;
            self.runner.clear_step_cache();
        }
        Ok(PrefillOutcome {
            pos,
            prefill_ms: t0.elapsed().as_secs_f64() * 1e3,
            prefilled_tokens: prefill_delta_len(prompt_len, start_pos),
            cancelled: false,
        })
    }

    /// Write `delta` into the runner's KV + conv state starting at `pos`.
    ///
    /// `cached_ids` only gains the tokens the runner actually accepted, so a
    /// cancelled prefill never leaves the engine claiming state it does not have.
    /// The batched prefill's last-row logits belong to the token before the decode
    /// seed and are never sampled, so only the state write matters.
    ///
    /// # Errors
    ///
    /// Returns `Err` when `pos + delta.len()` would index past `max_ctx`.
    fn prefill(
        &mut self,
        delta: &[u32],
        pos: i64,
        cancel: &AtomicBool,
    ) -> Result<(), EngineError> {
        if delta.is_empty() {
            return Ok(());
        }
        let start = usize::try_from(pos)
            .map_err(|_| EngineError::Internal("negative prefill position"))?;
        let end = start
            .checked_add(delta.len())
            .ok_or(EngineError::Internal("context position overflow"))?;
        // `Runner::prefill_chunked` asserts (rather than returns) on a span that
        // would index past the KV arenas, so reject it here as a client error.
        if end > self.max_ctx {
            return Err(EngineError::PromptTooLong {
                len: end,
                max_ctx: self.max_ctx,
            });
        }

        if self.prefill_batched && delta.len() >= self.prefill_min {
            // Batched prefill only needs the KV state, never the last-row logits.
            self.runner.prefill_chunked_state_only(delta, start);
            self.cached_ids.extend_from_slice(delta);
            return Ok(());
        }

        let mut done = 0usize;
        for &tid in delta {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            let at = i64::try_from(start + done)
                .map_err(|_| EngineError::Internal("prefill position overflow"))?;
            self.runner.step_prompt_state(tid, at);
            done += 1;
        }
        self.cached_ids.extend_from_slice(&delta[..done]);
        Ok(())
    }
}

/// What [`Engine::prefill_prompt`] did.
#[derive(Debug, Clone, Copy)]
struct PrefillOutcome {
    /// Position of the decode seed token.
    pos: i64,
    /// Wall-clock prefill time in milliseconds.
    prefill_ms: f64,
    /// Prompt tokens actually processed in this call.
    prefilled_tokens: usize,
    /// Cancellation stopped prefill part-way: the caller must not decode.
    cancelled: bool,
}

/// Sampling state for one decode loop, resolved once from [`GenParams`].
#[derive(Debug)]
struct DecodeSetup {
    /// Tokens this call may still generate.
    max_gen: usize,
    /// Deterministic RNG, seeded from `params.seed` or the clock.
    rng: Rng,
    /// Top-k / top-p / min-p / temperature.
    sampler: Sampler,
    /// Repetition penalties over the recent-token window.
    penalties: Penalties,
    /// `true` when the greedy step can skip penalties and sampling entirely.
    fast_greedy: bool,
}

/// Resolve the decode-loop sampling knobs for `params`.
fn decode_setup(params: &GenParams, max_ctx: usize, prompt_len: usize) -> DecodeSetup {
    let max_gen = params.max_tokens.min(max_ctx.saturating_sub(prompt_len));
    let seed = params.seed.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(42, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
    });
    // Penalties only reorder the distribution, so they are free to skip when
    // they are all at their disabled values.
    let no_penalties = (params.repeat_penalty - 1.0).abs() < 1e-6
        && params.frequency_penalty == 0.0
        && params.presence_penalty == 0.0;
    DecodeSetup {
        max_gen,
        rng: Rng::new(seed),
        sampler: Sampler {
            top_k: params.top_k,
            top_p: params.top_p,
            min_p: params.min_p,
            temperature: params.temperature,
        },
        penalties: Penalties {
            repeat: params.repeat_penalty,
            frequency: params.frequency_penalty,
            presence: params.presence_penalty,
            last_n: PENALTY_WINDOW,
        },
        fast_greedy: params.temperature == 0.0 && no_penalties,
    }
}

/// Per-generation streaming state: one decoder per channel, the stop gate, the
/// tool payload buffers, and the consumer callback.
///
/// It owns the `[thinking]`/content/tool bookkeeping that used to sit inline in
/// [`Engine::generate`], so an aborted stream, a stop string, and an end-of-turn
/// tool payload all take the same path.
struct Streamer<'a, F> {
    on_chunk: F,
    /// Stop strings, borrowed from the request params.
    stops: &'a [String],
    stop_gate: StopGate,
    content_dec: Utf8StreamDecoder,
    reasoning_dec: Utf8StreamDecoder,
    header_dec: Utf8StreamDecoder,
    tool_dec: Utf8StreamDecoder,
    /// Raw tool name between `<|message_model|>` and `<|content_*|>`.
    header_buf: String,
    /// Raw tool payload accumulated for the open tool block.
    tool_buf: String,
    /// Scratch for one decoded text chunk.
    text_buf: String,
    /// Channel of the open tool block (`None` = no tool block in flight).
    ///
    /// The channel is read when generation ends before `<|end_message|>`, so it
    /// cannot collapse to a bare `bool`.
    tool_channel: Option<StreamChannel>,
}

impl<'a, F> Streamer<'a, F>
where
    F: FnMut(GenChunk) -> bool,
{
    fn new(on_chunk: F, stops: &'a [String]) -> Self {
        Self {
            on_chunk,
            stops,
            stop_gate: StopGate::new(stops),
            content_dec: Utf8StreamDecoder::default(),
            reasoning_dec: Utf8StreamDecoder::default(),
            header_dec: Utf8StreamDecoder::default(),
            tool_dec: Utf8StreamDecoder::default(),
            header_buf: String::new(),
            tool_buf: String::new(),
            text_buf: String::new(),
            tool_channel: None,
        }
    }

    /// Apply one parser action to the bytes decoded from `next_id`; `false`
    /// means the decode loop must stop.
    fn act(&mut self, action: TokenAction, bytes: &[u8]) -> bool {
        match action {
            TokenAction::Emit(channel) => self.emit(channel, bytes),
            TokenAction::EndMessage(channel) => self.end_message(channel),
            TokenAction::Stop | TokenAction::Skip => true,
        }
    }

    fn emit(&mut self, channel: StreamChannel, bytes: &[u8]) -> bool {
        match channel {
            StreamChannel::Header => {
                self.header_dec.push_into(bytes, &mut self.header_buf);
                true
            }
            StreamChannel::ToolJson | StreamChannel::ToolText => {
                self.tool_channel = Some(channel);
                self.tool_dec.push_into(bytes, &mut self.tool_buf);
                true
            }
            StreamChannel::Reasoning => {
                self.reasoning_dec.push_into(bytes, &mut self.text_buf);
                if self.text_buf.is_empty() {
                    return true;
                }
                let text = std::mem::take(&mut self.text_buf);
                (self.on_chunk)(GenChunk::Reasoning(text))
            }
            StreamChannel::Content => {
                self.content_dec.push_into(bytes, &mut self.text_buf);
                self.content()
            }
        }
    }

    /// Emit the decoded content chunk sitting in `text_buf` through the stop gate.
    fn content(&mut self) -> bool {
        if self.text_buf.is_empty() {
            return true;
        }
        let text = std::mem::take(&mut self.text_buf);
        if self.stop_gate.disabled() {
            return (self.on_chunk)(GenChunk::Content(text));
        }
        match self.stop_gate.feed(&text, self.stops) {
            GateOut::Continue(emitted) => {
                emitted.is_empty() || (self.on_chunk)(GenChunk::Content(emitted))
            }
            GateOut::Stop(emitted) => {
                if !emitted.is_empty() {
                    let _ = (self.on_chunk)(GenChunk::Content(emitted));
                }
                false
            }
        }
    }

    fn end_message(&mut self, channel: StreamChannel) -> bool {
        let is_tool = matches!(channel, StreamChannel::ToolJson | StreamChannel::ToolText);
        if is_tool {
            self.tool_dec.flush_into(&mut self.tool_buf);
        }
        self.header_dec.flush_into(&mut self.header_buf);
        let keep_going = if is_tool { self.flush_tool() } else { true };
        self.header_buf.clear();
        if is_tool {
            self.tool_buf.clear();
        }
        keep_going
    }

    /// Parse the buffered tool payload into a [`GenChunk::ToolCall`].
    ///
    /// A payload that does not parse is passed through as content so a malformed
    /// call is never silently dropped; an empty payload emits nothing.
    fn flush_tool(&mut self) -> bool {
        let Some(channel) = self.tool_channel.take() else {
            return true;
        };
        let parsed = parse_tool_invocation(channel, &self.header_buf, &self.tool_buf);
        if let Some(tc) = parsed {
            return (self.on_chunk)(GenChunk::ToolCall(tc));
        }
        if self.tool_buf.is_empty() {
            return true;
        }
        let payload = std::mem::take(&mut self.tool_buf);
        (self.on_chunk)(GenChunk::Content(payload))
    }

    /// Flush every decoder once generation ends without a truncated tail.
    ///
    /// Callers skip this when generation stopped on a stop string or an aborted
    /// consumer: the decoders then hold a truncated tail whose replacement
    /// character would leak into the reply.
    fn finish(&mut self) {
        self.reasoning_dec.flush_into(&mut self.text_buf);
        if !self.text_buf.is_empty() {
            let text = std::mem::take(&mut self.text_buf);
            let _ = (self.on_chunk)(GenChunk::Reasoning(text));
        }
        self.content_dec.flush_into(&mut self.text_buf);
        let _ = self.content();
        // Release whatever the gate held back in case it was only a stop prefix.
        let held = self.stop_gate.flush();
        if !held.is_empty() {
            let _ = (self.on_chunk)(GenChunk::Content(held));
        }
        if self.tool_channel.is_some() {
            self.header_dec.flush_into(&mut self.header_buf);
            self.tool_dec.flush_into(&mut self.tool_buf);
            if !self.tool_buf.is_empty() {
                let _ = self.flush_tool();
            }
        }
    }
}

/// Zeroed stats for a request that produced nothing (cancelled before decode).
fn empty_stats(prompt_len: usize) -> GenStats {
    GenStats {
        prompt_tokens: prompt_len,
        prefilled_tokens: 0,
        completion_tokens: 0,
        prefill_ms: 0.0,
        decode_ms: 0.0,
        finish_reason: "stop",
    }
}

#[cfg(test)]
mod tests {
    use super::{
        find_stop, prefill_delta_len, prefix_holdback_len, EngineError, GateOut, GenStats, StopGate,
        Utf8StreamDecoder,
    };

    fn stops(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn prefill_delta_excludes_the_decode_seed_token() {
        // Fresh prompt: every token but the last one goes through prefill.
        assert_eq!(prefill_delta_len(120, 0), 119);
        // KV-prefix reuse: only the new tail is prefilled.
        assert_eq!(prefill_delta_len(120, 30), 89);
        // Single-token and fully-reused prompts prefill nothing.
        assert_eq!(prefill_delta_len(1, 0), 0);
        assert_eq!(prefill_delta_len(5, 5), 0);
        // Empty prompt saturates instead of underflowing.
        assert_eq!(prefill_delta_len(0, 0), 0);
    }

    #[test]
    fn usage_prompt_tokens_is_full_prompt_while_prefill_rate_uses_delta() {
        let stats = GenStats {
            prompt_tokens: 120,
            prefilled_tokens: 30,
            completion_tokens: 7,
            prefill_ms: 10.0,
            decode_ms: 14.0,
            finish_reason: "stop",
        };
        assert_eq!(stats.prompt_tokens, 120);
        assert!((stats.prefill_tps() - 3000.0).abs() < 1e-9);
    }

    #[test]
    fn engine_errors_carry_their_own_status_and_code() {
        let cases = [
            (EngineError::EmptyPrompt, 400, "invalid_request"),
            (
                EngineError::PromptTooLong {
                    len: 2048,
                    max_ctx: 1024,
                },
                400,
                "context_length_exceeded",
            ),
            (EngineError::Decode("bad utf8".to_owned()), 500, "internal_error"),
            (
                EngineError::Internal("context position overflow"),
                500,
                "internal_error",
            ),
        ];
        for (err, status, code) in cases {
            assert_eq!(err.http_status(), status, "{err}");
            assert_eq!(err.error_code(), code, "{err}");
        }

        // The prose clients already see is preserved verbatim.
        assert_eq!(
            EngineError::EmptyPrompt.to_string(),
            "prompt cannot be empty"
        );
        assert_eq!(
            EngineError::PromptTooLong {
                len: 2048,
                max_ctx: 1024
            }
            .to_string(),
            "prompt length (2048) exceeds max_ctx (1024)"
        );
        assert_eq!(
            EngineError::Decode("bad utf8".to_owned()).to_string(),
            "decode error: bad utf8"
        );
        assert_eq!(
            EngineError::Internal("negative prefill position").to_string(),
            "negative prefill position"
        );
    }

    #[test]
    fn stop_string_can_end_inside_a_token_chunk() {
        let stops = stops(&["STOP"]);
        let mut gate = StopGate::new(&stops);
        assert_eq!(
            gate.feed("hello ", &stops),
            GateOut::Continue("hello ".to_owned())
        );
        // "lo " precedes the match inside this chunk and must still be emitted.
        assert_eq!(gate.feed("lo STOP extra", &stops), GateOut::Stop("lo ".to_owned()));
    }

    #[test]
    fn stop_string_split_across_chunks_never_leaks_its_prefix() {
        let stops = stops(&["STOP"]);
        let mut gate = StopGate::new(&stops);
        // "ST" is a stop prefix, so it is held back instead of streamed out.
        assert_eq!(gate.feed("ST", &stops), GateOut::Continue(String::new()));
        // The rest of the stop string arrives: nothing leaks, generation stops.
        assert_eq!(gate.feed("OP", &stops), GateOut::Stop(String::new()));
    }

    #[test]
    fn stop_string_spanning_chunks_emits_no_extra_text() {
        let stops = stops(&["STOP"]);
        let mut gate = StopGate::new(&stops);
        assert_eq!(
            gate.feed("abc ST", &stops),
            GateOut::Continue("abc ".to_owned())
        );
        assert_eq!(gate.feed("OPxyz", &stops), GateOut::Stop(String::new()));
    }

    #[test]
    fn no_stop_string_keeps_streaming() {
        let stops = stops(&["STOP"]);
        let mut gate = StopGate::new(&stops);
        let mut emitted = String::new();
        for text in ["a", "b", "cd", "ef"] {
            match gate.feed(text, &stops) {
                GateOut::Continue(s) => emitted.push_str(&s),
                GateOut::Stop(s) => {
                    emitted.push_str(&s);
                    panic!("unexpected stop for {text:?}");
                }
            }
        }
        emitted.push_str(&gate.flush());
        assert_eq!(emitted, "abcdef");
        assert_eq!(find_stop("abcdef", &stops), None);
    }

    #[test]
    fn partial_stop_prefix_is_flushed_when_generation_ends() {
        let stops = stops(&["STOP"]);
        let mut gate = StopGate::new(&stops);
        assert_eq!(
            gate.feed("hello ST", &stops),
            GateOut::Continue("hello ".to_owned())
        );
        // Natural EOS with only a stop prefix pending: the reply is complete.
        assert_eq!(gate.flush(), "ST");
        assert_eq!(gate.flush(), "");
    }

    #[test]
    fn holdback_never_splits_a_multibyte_char() {
        let stop_list = stops(&["STOP"]);
        // "é" is two bytes; a hold that would split it backs off to the boundary.
        assert_eq!(prefix_holdback_len("é", &stop_list, 4), 0);
        let one_byte_stop = stops(&["S"]);
        // With a one-byte stop nothing is held back (`max_stop_len - 1 == 0`).
        assert_eq!(prefix_holdback_len("abc", &one_byte_stop, 1), 0);
        assert_eq!(prefix_holdback_len("abcST", &stop_list, 4), 2);
    }

    #[test]
    fn utf8_push_into_holds_a_split_multibyte_sequence() {
        let mut dec = Utf8StreamDecoder::default();
        let mut out = String::new();
        // "é" is C3 A9, split across two pushes.
        dec.push_into(&[0xC3], &mut out);
        assert!(out.is_empty(), "a split sequence must not emit yet: {out:?}");
        dec.push_into(&[0xA9], &mut out);
        assert_eq!(out, "é");
    }

    #[test]
    fn utf8_push_into_replaces_invalid_bytes_without_panicking() {
        let mut dec = Utf8StreamDecoder::default();
        let mut out = String::new();
        dec.push_into(b"ok\xFFmore", &mut out);
        assert_eq!(out, "ok\u{FFFD}more");
        // A truncated tail stays buffered and is replaced on flush.
        dec.push_into(b"tail\xE2", &mut out);
        assert_eq!(out, "ok\u{FFFD}moretail");
        out.clear();
        dec.flush_into(&mut out);
        assert_eq!(out, "\u{FFFD}");
    }

    #[test]
    fn recent_tokens_ring_holds_the_same_window_a_growing_vec_would() {
        use super::{RecentTokens, PENALTY_WINDOW};
        use inkwell_sampler::{apply_penalties, Penalties};

        // The pre-ring implementation: push and drop the oldest id once full.
        let mut window: Vec<u32> = Vec::new();
        let mut ring = RecentTokens::new();
        // Partial fill, exactly-full, and many wraps.
        for id in 0..(u32::try_from(PENALTY_WINDOW).expect("window fits u32") * 3 + 7) {
            ring.push(id);
            window.push(id);
            if window.len() > PENALTY_WINDOW {
                window.remove(0);
            }
        }
        assert_eq!(ring.as_slice().len(), PENALTY_WINDOW);
        let mut ring_sorted = ring.as_slice().to_vec();
        let mut window_sorted = window.clone();
        ring_sorted.sort_unstable();
        window_sorted.sort_unstable();
        assert_eq!(ring_sorted, window_sorted, "the ring must hold the last window");

        // The ring is unordered, so this is the claim that makes it correct:
        // `apply_penalties` gives identical logits for either arrangement.
        let penalties = Penalties {
            repeat: 1.3,
            frequency: 0.5,
            presence: 0.25,
            last_n: PENALTY_WINDOW,
        };
        let mut ring_logits = vec![2.0f32; 256];
        let mut window_logits = vec![2.0f32; 256];
        apply_penalties(&mut ring_logits, ring.as_slice(), &penalties);
        apply_penalties(&mut window_logits, &window, &penalties);
        assert_eq!(ring_logits, window_logits);

        // A short history is the plain chronological prefix, as before.
        let mut short = RecentTokens::new();
        for id in 0..3u32 {
            short.push(id);
        }
        assert_eq!(short.as_slice(), &[0, 1, 2]);
    }
}
