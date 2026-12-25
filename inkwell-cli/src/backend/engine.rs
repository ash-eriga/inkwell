use super::boundary::stream_boundary;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use inkwell_core::ModelKind;
use super::Backend;
use super::framing::{Flush, ReplyFraming, TokenFraming};
use super::types::{
    model_kind_name, BackendProvenance, EngineError, GenChunk, GenParams, GenStats,
    ModelSamplingConfig, RuntimeProvenance,
};
use super::completion_budget;

/// Map an engine failure onto the error the CLI and server surface. A family
/// or checkpoint this build refuses stays `Unsupported`; everything else is a
/// decode-time fault.
#[cfg(feature = "cuda")]
pub(super) fn engine_error(error: &inkwell_core::Error) -> EngineError {
    match error {
        inkwell_core::Error::Unsupported(message) => EngineError::Unsupported(message.clone()),
        inkwell_core::Error::Cancelled => EngineError::Cancelled,
        other => EngineError::Decode(other.to_string()),
    }
}

/// How many recent tokens the repetition/frequency/presence window covers
/// (the llama.cpp default window; the penalties default to off anyway).
#[cfg(feature = "cuda")]
pub(super) const PENALTY_WINDOW: usize = 64;

/// Adapter over the real engine, available in `cuda` builds only: it drives
/// either family through the engine facade's `prefill` / `step` logits, owns
/// the sampling chain, and streams detokenized text through the chat-frame
/// parser. Only local chat requests may reuse a committed prompt checkpoint.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct EngineBackend {
    pub(super) engine: inkwell_engine::Engine,
    pub(super) sampling: ModelSamplingConfig,
    pub(super) model_id: String,
    pub(super) model_path: String,
    pub(super) kind: ModelKind,
    pub(super) ctx: usize,
    vocab_table: std::sync::OnceLock<
        Result<std::sync::Arc<inkwell_sampler::fsm::VocabTable>, String>,
    >,
    local_prefix_reuse: bool,
}

#[cfg(feature = "cuda")]
impl EngineBackend {
    /// Load a checkpoint directory as an engine-backed backend.
    ///
    /// # Errors
    ///
    /// [`EngineError::Unsupported`] when the directory is not a checkpoint this
    /// build knows, or when the engine rejects the configuration.
    pub fn load(model_path: &std::path::Path, max_ctx: usize) -> Result<Self, EngineError> {
        use inkwell_core::{InklingConfig, Qwen4Config};
        use inkwell_engine::ModelConfig;

        let (kind, label) = crate::models::detect_model(model_path)?;
        let config = match kind {
            ModelKind::Inkling2Mini => ModelConfig::Inkling(InklingConfig::inkling2_mini()),
            ModelKind::Qwen4_35BA3B => ModelConfig::Qwen4(Qwen4Config::qwen4_35b_a3b()),
        };
        // The Qwen4 plan sizes its KV from this env at load; `--ctx` is the
        // documented context window, so it names the same number.
        if kind == ModelKind::Qwen4_35BA3B {
            std::env::set_var("INKWELL_QWEN4_CTX", max_ctx.to_string());
        }
        let engine =
            inkwell_engine::Engine::open(&config, model_path, max_ctx).map_err(|ref e| {
                match e {
                    inkwell_core::Error::Unsupported(message) => {
                        EngineError::Unsupported(message.clone())
                    }
                    other => EngineError::Unsupported(format!("engine load failed: {other}")),
                }
            })?;
        Ok(Self {
            engine,
            sampling: ModelSamplingConfig::from_checkpoint(model_path),
            model_id: label,
            model_path: model_path.display().to_string(),
            kind,
            ctx: max_ctx,
            vocab_table: std::sync::OnceLock::new(),
            local_prefix_reuse: false,
        })
    }

    /// Build the constraint vocabulary table on first constrained request, so
    /// unconstrained sessions do not pay its startup cost.
    fn constraint_vocab(
        &self,
    ) -> Result<&std::sync::Arc<inkwell_sampler::fsm::VocabTable>, String> {
        let engine = &self.engine;
        let kind = self.kind;
        self.vocab_table
            .get_or_init(|| {
                let tok = engine.tokenizer();
                let eos = engine.eos_id();
                let special = super::resolve_special_tokens(
                    kind,
                    eos,
                    |name| engine.token_id(name),
                    tok.special_token_ids().iter().copied(),
                );
                super::build_vocab_table(tok.decoded_bytes(), tok.decoded_offsets(), special)
                    .map(std::sync::Arc::new)
                    .map_err(|err| err.to_string())
            })
            .as_ref()
            .map_err(Clone::clone)
    }
}

/// Sample one token from `logits` with one request's knobs.
#[cfg(feature = "cuda")]
pub(super) fn sample_token(
    mut logits: Vec<f32>,
    recent: &[u32],
    sampler: &inkwell_sampler::Sampler,
    penalties: &inkwell_sampler::Penalties,
    rng: &mut inkwell_sampler::Rng,
    scratch: &mut inkwell_sampler::SamplerScratch,
) -> u32 {
    inkwell_sampler::apply_penalties(&mut logits, recent, penalties);
    sampler.sample_into(&logits, rng, scratch)
}

/// Sample the first token after prefill while enforcing `constraint`.
#[cfg(feature = "cuda")]
fn sample_token_constrained(
    mut logits: Vec<f32>,
    recent: &[u32],
    sampler: &inkwell_sampler::Sampler,
    penalties: &inkwell_sampler::Penalties,
    rng: &mut inkwell_sampler::Rng,
    scratch: &mut inkwell_sampler::SamplerScratch,
    constraint: &mut dyn inkwell_sampler::TokenConstraint,
) -> Result<u32, EngineError> {
    let greedy = sampler.temperature <= 0.0
        && penalties.repeat.to_bits() == 1.0f32.to_bits()
        && penalties.frequency == 0.0
        && penalties.presence == 0.0;
    inkwell_sampler::apply_penalties(&mut logits, recent, penalties);
    let mut mask = inkwell_sampler::TokenBitmask::new(logits.len());
    let token = if constraint.fill_mask(&mut mask) {
        if greedy {
            mask.argmax(&mut logits)
                .ok_or_else(|| EngineError::Decode("token constraint allows no token".to_owned()))?
        } else {
            sampler
                .distribution_masked(&mut logits, &mask, scratch)
                .ok_or_else(|| EngineError::Decode("token constraint allows no token".to_owned()))?
                .sample(rng)
        }
    } else {
        sampler.sample_into(&logits, rng, scratch)
    };
    constraint.advance(token);
    Ok(token)
}

/// Drain `bytes` up to the last UTF-8 boundary into a fresh `String`, keeping
/// any partial character buffered for the next token.
#[cfg(feature = "cuda")]
pub(super) fn utf8_take(bytes: &mut Vec<u8>) -> String {
    let valid = str::from_utf8(bytes).map_or_else(|e| e.valid_up_to(), str::len);
    let piece = String::from_utf8_lossy(&bytes[..valid]).into_owned();
    bytes.drain(..valid);
    piece
}

/// A time-derived seed for unseeded requests.
#[cfg(feature = "cuda")]
#[expect(clippy::cast_possible_truncation, reason = "a 64-bit seed keeps the low nanos")]
pub(super) fn seed_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0x9e37_79b9_7f4a_7c15, |d| d.as_nanos() as u64)
}

#[cfg(feature = "cuda")]
impl Backend for EngineBackend {
    #[cfg(feature = "server")]
    fn enable_local_prefix_reuse(&mut self) {
        self.local_prefix_reuse = true;
    }

    #[cfg(feature = "server")]
    fn warm_prefix(&mut self, prompt: &[u32], cancel: &AtomicBool) -> Result<super::WarmStats, EngineError> {
        if !self.local_prefix_reuse || self.kind != ModelKind::Qwen4_35BA3B {
            return Err(EngineError::Unsupported("prefix warming requires a local Qwen4 server".into()));
        }
        if prompt.is_empty() {
            return Err(EngineError::EmptyPrompt);
        }
        if prompt.len() > self.ctx {
            return Err(EngineError::PromptTooLong { len: prompt.len(), max_ctx: self.ctx });
        }
        let (_, prefilled) = self.engine.prefill_interruptible(
            prompt, true, &|| cancel.load(Ordering::Relaxed),
        ).map_err(|ref e| engine_error(e))?;
        Ok(super::WarmStats {
            prompt_tokens: prompt.len(),
            cached_prompt_tokens: prompt.len() - prefilled,
            checkpoint_tokens: self.engine.prefix_checkpoint_len(),
        })
    }

    fn sampling_config(&self) -> ModelSamplingConfig { self.sampling.clone() }
    fn sampling_defaults(&self) -> GenParams { self.sampling.params.clone() }
    fn runtime_summary(&self) -> Option<inkwell_engine::RuntimeSummary> { Some(self.engine.runtime_summary()) }
    fn provenance(&self) -> BackendProvenance {
        let summary = self.engine.runtime_summary();
        BackendProvenance {
            backend: "engine",
            model_id: self.model_id.clone(),
            model_kind: model_kind_name(self.kind),
            model_path: Some(self.model_path.clone()),
            max_ctx: self.ctx,
            sampling_config: self.sampling.provenance.clone(),
            runtime: Some(RuntimeProvenance {
                mtp_drafts: summary.mtp_drafts,
                graphs_enabled: summary.graphs_enabled,
                kv_mode: summary.kv_mode.to_owned(),
                experts_resident: summary.experts_resident,
                experts_total: summary.experts_total,
                host_ram_mode: summary.host_ram_mode,
            }),
        }
    }
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn max_ctx(&self) -> usize {
        self.ctx
    }

    fn model_kind(&self) -> ModelKind {
        self.kind
    }

    fn encode(&self, text: &str, special: bool) -> Result<Vec<u32>, EngineError> {
        Ok(self.engine.tokenize(text, special))
    }

    fn eos_id(&self) -> u32 {
        self.engine.eos_id()
    }

    fn token_id(&self, tok: &str) -> Option<u32> {
        self.engine.token_id(tok)
    }

    fn memory_bytes(&self) -> Option<(usize, usize)> {
        Some(self.engine.memory_bytes())
    }

    #[expect(clippy::too_many_lines, reason = "one prefill-then-stream decode loop")]
    fn generate(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        cancel: &AtomicBool,
        sink: &mut dyn FnMut(GenChunk) -> bool,
    ) -> Result<GenStats, EngineError> {
        use inkwell_sampler::{Penalties, Rng, Sampler, SamplerScratch};
        let params = params.with_model_defaults(&self.sampling.params);

        if prompt.is_empty() {
            return Err(EngineError::EmptyPrompt);
        }
        if prompt.len() > self.ctx {
            return Err(EngineError::PromptTooLong {
                len: prompt.len(),
                max_ctx: self.ctx,
            });
        }
        let max_completion = completion_budget(self.ctx, prompt.len(), params.max_tokens);
        let sampler = Sampler {
            top_k: params.top_k,
            top_p: params.top_p,
            min_p: params.min_p,
            temperature: params.temperature,
        };
        let penalties = Penalties {
            repeat: params.repeat_penalty,
            frequency: params.frequency_penalty,
            presence: params.presence_penalty,
            last_n: PENALTY_WINDOW,
        };
        let mut rng = Rng::new(params.seed.unwrap_or_else(seed_now));
        let mut scratch = SamplerScratch::new(sampler.top_k.max(64));

        let reuse = self.local_prefix_reuse && params.chat_mode;
        if !reuse {
            self.engine.reset();
        }
        let prefill_start = Instant::now();
        let (logits, prefilled_tokens) = self.engine.prefill_interruptible(
            prompt, reuse, &|| cancel.load(Ordering::Relaxed),
        ).map_err(|ref e| engine_error(e))?;
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
        if max_completion == 0 {
            return Ok(GenStats {
                prompt_tokens: prompt.len(),
                prefilled_tokens,
                completion_tokens: 0,
                prefill_ms,
                decode_ms: 0.0,
                finish_reason: "length",
            });
        }
        let decode_start = Instant::now();

        self.engine.profile_start();
        let eos = self.engine.eos_id();
        let eot = params.chat_mode.then(|| self.engine.token_id("<|endoftext|>")).flatten();
        let holdback = params
            .stop
            .iter()
            .map(String::len)
            .max()
            .unwrap_or(0)
            .saturating_sub(1);
        let mut framing = match (params.chat_mode, self.kind) {
            (false, _) => ReplyFraming::Raw,
            (true, ModelKind::Inkling2Mini) => ReplyFraming::Inkling(TokenFraming::new(
                |marker| self.engine.token_id(marker), prompt,
            )),
            (true, ModelKind::Qwen4_35BA3B) => ReplyFraming::Qwen(TokenFraming::new(
                |marker| self.engine.token_id(marker), prompt,
            )),
        };
        let mut active_constraint = match params.constraint.as_ref() {
            None => None,
            Some(spec) => {
                let vocab = self.constraint_vocab().map_err(|msg| {
                    EngineError::Decode(format!("constraint vocabulary unavailable: {msg}"))
                })?;
                let preamble = if params.in_thinking {
                    inkwell_sampler::fsm::ReasoningPreamble::Active
                } else {
                    inkwell_sampler::fsm::ReasoningPreamble::Inactive
                };
                Some(
                    super::build_constraint(std::sync::Arc::clone(vocab), self.kind, spec, preamble)
                        .map_err(|err| EngineError::Decode(format!("constraint compile failed: {err}")))?,
                )
            }
        };
        let mut recent: Vec<u32> = prompt.to_vec();
        let mut bytes: Vec<u8> = Vec::new();
        let mut text = String::new();
        let mut streamed = 0usize;
        let mut completion_tokens = 0usize;
        let mut finish_reason = "stop";
        let greedy = params.temperature <= 0.0 && penalties.repeat.to_bits() == 1.0f32.to_bits()
            && penalties.frequency == 0.0 && penalties.presence == 0.0;
        let mut next = if let Some(constraint) = active_constraint.as_deref_mut() {
            sample_token_constrained(
                logits, &recent, &sampler, &penalties, &mut rng, &mut scratch, constraint,
            )?
        } else {
            sample_token(logits, &recent, &sampler, &penalties, &mut rng, &mut scratch)
        };
        let mut disconnected = false;
        let mut pending = Vec::new().into_iter();
        loop {
            if next == eos || eot == Some(next) {
                break;
            }
            if completion_tokens >= max_completion {
                finish_reason = "length";
                break;
            }
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            recent.push(next);
            completion_tokens += 1;
            let before = text.len();
            if !framing.write_control(next, &mut text, &mut bytes) {
                self.engine.detokenize_into(next, &mut bytes).map_err(|_| {
                    EngineError::Internal("generated token id is outside the vocabulary")
                })?;
                text.push_str(&utf8_take(&mut bytes));
            }
            if text.len() > before {
                let (safe, stopped) = stream_boundary(&mut text, &params.stop, holdback);
                let flush = if stopped { Flush::Final } else { Flush::Pending };
                if safe > streamed
                    && !framing.forward(&text, &mut streamed, safe, flush, sink)
                {
                    disconnected = true;
                }
                if stopped {
                    break;
                }
            }
            if disconnected {
                break;
            }
            if completion_tokens == max_completion {
                finish_reason = "length";
                break;
            }
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            next = if let Some(id) = pending.next() {
                id
            } else if let Some(constraint) = active_constraint.as_deref_mut() {
                let emitted = if greedy {
                    self.engine.step_speculative_greedy_constrained(
                        next, max_completion - completion_tokens, constraint,
                    )
                } else {
                    self.engine.step_speculative_sampled_constrained(
                        next, max_completion - completion_tokens,
                        &sampler, &penalties, &mut rng, &mut scratch, &recent, constraint,
                    )
                };
                pending = emitted.map_err(|ref e| engine_error(e))?.into_iter();
                pending.next().ok_or(EngineError::Internal("missing constrained successor"))?
            } else if greedy {
                pending = self.engine.step_speculative_greedy(next, max_completion - completion_tokens)
                    .map_err(|ref e| engine_error(e))?.into_iter();
                pending.next().ok_or(EngineError::Internal("missing greedy successor"))?
            } else {
                pending = self.engine.step_speculative_sampled(next, max_completion - completion_tokens,
                    &sampler, &penalties, &mut rng, &mut scratch, &recent)
                    .map_err(|ref e| engine_error(e))?.into_iter();
                pending.next().ok_or(EngineError::Internal("missing sampled successor"))?
            };
        }
        self.engine.profile_finish(completion_tokens as u64);
        if !disconnected && framing.forward(&text, &mut streamed, text.len(), Flush::Final, sink) {
            framing.finish(sink);
        }
        Ok(GenStats {
            prompt_tokens: prompt.len(),
            prefilled_tokens,
            completion_tokens,
            prefill_ms,
            decode_ms: decode_start.elapsed().as_secs_f64() * 1000.0,
            finish_reason,
        })
    }
}
