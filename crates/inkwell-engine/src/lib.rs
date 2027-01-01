//! The direct driver: per-block-kind step functions, prefill, M=4 spec
//! verify, `MoE` dispatch and expert tiering, CUDA-graph capture. No graph
//! builder, no callbacks - the engine launches kernels directly (DESIGN §2).
//!
//! [`Engine`] is the one facade both model families surface through: tokenize
//! / detokenize, prefill, step, greedy generate and session reset behave the
//! same for [`Engine::Inkling`] and [`Engine::Qwen4`], so the CLI and the
//! server drive either engine through one match.

#[cfg(feature = "cuda")]
pub mod inkling;
#[cfg(feature = "cuda")]
pub mod lora;
#[cfg(feature = "cuda")]
pub mod qwen4;
#[cfg(feature = "cuda")]
mod loopcd;
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod expert_fill;
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod inkling_arena;
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod inkling_host_pager;
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod smart_mem;
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod swa_window;
#[cfg(all(test, feature = "cuda"))]
mod test_device;

#[cfg(feature = "cuda")]
use std::path::Path;
#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use inkwell_core::{Error, InklingConfig, ModelKind, Qwen4Config, Result};
#[cfg(feature = "cuda")]
use inkwell_tokenizer::Tokenizer;

/// The Qwen4 family's end-of-turn token (`ChatML`): the checkpoint's
/// `tokenizer.json` marks it as `eos`.
#[cfg(feature = "cuda")]
const QWEN4_EOS: &str = "<|im_end|>";

/// The error for a constraint state whose mask allows no token.
#[cfg(feature = "cuda")]
fn constraint_dead_end() -> Error {
    Error::Invalid("the token constraint allows no token".to_owned())
}

/// Which checkpoint the engine was built for, with its typed config.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub enum ModelConfig {
    /// Inkling-2-Mini EXL3
    Inkling(InklingConfig),
    /// Qwen4-35B-A3B EXL3
    Qwen4(Qwen4Config),
}

#[cfg(feature = "cuda")]
impl ModelConfig {
    /// The model family.
    #[must_use]
    pub fn kind(&self) -> ModelKind {
        match self {
            ModelConfig::Inkling(_) => ModelKind::Inkling2Mini,
            ModelConfig::Qwen4(_) => ModelKind::Qwen4_35BA3B,
        }
    }
}

/// The Qwen4 engine with its `tokenizer.json` vocabulary: the engine drives
/// kernels only, so the vocab rides beside it and the [`Engine`] facade can
/// tokenize and detokenize for both families.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct Qwen4Engine {
    /// the kernel engine
    pub engine: Box<qwen4::Engine>,
    /// HF byte-level BPE vocab from the checkpoint's `tokenizer.json`
    tokenizer: Arc<Tokenizer>,
    /// end-of-turn id (`<|im_end|>`)
    eos: u32,
}

/// The engine over a loaded model.
#[cfg(feature = "cuda")]
#[derive(Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "one engine lives per process and every caller drives it by reference"
)]
pub enum Engine {
    /// The Inkling-2-Mini engine (EXL3 checkpoints).
    Inkling(inkling::InklingEngine),
    /// The Qwen4-35B-A3B engine (EXL3 checkpoints) with its vocab.
    Qwen4(Qwen4Engine),
}

#[cfg(feature = "cuda")]
impl Engine {
    /// Build an engine for the checkpoint directory named by `INKWELL_MODEL`.
    /// The session window is the CLI's default context (`4096`); pass
    /// [`Engine::open`] for a different one.
    ///
    /// # Errors
    /// Missing env, [`Error::Config`] when the config fails validation,
    /// [`Error::Format`] for a missing/malformed vocab, or any loader/CUDA
    /// failure below.
    pub fn new(config: &ModelConfig) -> Result<Self> {
        let dir = inkwell_core::runtime_config::startup_var_os("INKWELL_MODEL").ok_or_else(|| {
            Error::Invalid("INKWELL_MODEL must name the checkpoint directory".to_owned())
        })?;
        Self::open(config, Path::new(&dir), 4096)
    }

    /// Open the checkpoint at `dir` as an engine. `max_ctx` is the session's
    /// context window, which the Inkling loader sizes its caches by; the
    /// Qwen4 plan sizes its KV from `INKWELL_QWEN4_CTX` instead.
    ///
    /// # Errors
    /// [`Error::Config`] when the config fails validation;
    /// [`Error::Format`] for a missing/malformed vocab; any loader or CUDA
    /// failure below.
    pub fn open(config: &ModelConfig, dir: &Path, max_ctx: usize) -> Result<Self> {
        match config {
            ModelConfig::Inkling(c) => {
                c.validate()?;
                Ok(Self::Inkling(inkling::InklingEngine::load(dir, max_ctx)?))
            }
            ModelConfig::Qwen4(c) => {
                loopcd::Config::from_env(0)?;
                c.validate()?;
                let engine = qwen4::Engine::open(config, dir.as_os_str())?;
                let tok_path = dir.join("tokenizer.json");
                let tokenizer = Tokenizer::from_hf_json(&tok_path, Some(QWEN4_EOS))
                    .map_err(|e| Error::Format(format!("{}: {e}", tok_path.display())))?;
                let eos = tokenizer
                    .eos_id()
                    .or_else(|| tokenizer.token_id(QWEN4_EOS))
                    .unwrap_or(0);
                Ok(Self::Qwen4(Qwen4Engine {
                    engine: Box::new(engine),
                    tokenizer: Arc::new(tokenizer),
                    eos,
                }))
            }
        }
    }

    /// The model family.
    #[must_use]
    pub fn model_kind(&self) -> ModelKind {
        match self {
            Self::Inkling(_) => ModelKind::Inkling2Mini,
            Self::Qwen4(_) => ModelKind::Qwen4_35BA3B,
        }
    }

    /// The loaded vocabulary, shared so other threads can encode while this
    /// engine runs a forward. It is immutable host data and owns no GPU state.
    #[must_use]
    pub fn shared_tokenizer(&self) -> Arc<Tokenizer> {
        match self {
            Self::Inkling(e) => Arc::clone(e.tokenizer()),
            Self::Qwen4(q) => Arc::clone(&q.tokenizer),
        }
    }

    /// Encode `text`; `special` allows special tokens (template framing
    /// only, never user text).
    #[must_use]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "`special` is the template-versus-plain-text switch"
    )]
    pub fn tokenize(&self, text: &str, special: bool) -> Vec<u32> {
        match (self, special) {
            (Self::Inkling(e), true) => e.tokenizer().encode_with_special(text),
            (Self::Inkling(e), false) => e.tokenizer().encode(text),
            (Self::Qwen4(q), true) => q.tokenizer.encode_with_special(text),
            (Self::Qwen4(q), false) => q.tokenizer.encode(text),
        }
    }

    /// Decode ids back to text (lossy on invalid UTF-8).
    #[must_use]
    pub fn detokenize(&self, ids: &[u32]) -> String {
        match self {
            Self::Inkling(e) => e.tokenizer().decode(ids).unwrap_or_default(),
            Self::Qwen4(q) => q.tokenizer.decode(ids).unwrap_or_default(),
        }
    }

    /// Append one token's decoded bytes to `out`. Streaming detok appends
    /// per token; the caller buffers to UTF-8 boundaries before printing.
    ///
    /// # Errors
    /// [`Error::Invalid`] when the id is out of range.
    pub fn detokenize_into(&self, id: u32, out: &mut Vec<u8>) -> Result<()> {
        match self {
            Self::Inkling(e) => e.tokenizer().decode_bytes_into(id, out),
            Self::Qwen4(q) => q.tokenizer.decode_bytes_into(id, out),
        }
    }

    /// End-of-sequence token id.
    #[must_use]
    pub fn eos_id(&self) -> u32 {
        match self {
            Self::Inkling(e) => e.eos_id(),
            Self::Qwen4(q) => q.eos,
        }
    }

    /// Look up a (special) token's id, when the vocabulary defines it.
    #[must_use]
    pub fn token_id(&self, token: &str) -> Option<u32> {
        match self {
            Self::Inkling(e) => e.tokenizer().token_id(token),
            Self::Qwen4(q) => q.tokenizer.token_id(token),
        }
    }

    /// Prefill a prompt; returns the last token's logits (the distribution
    /// of the first generated token).
    ///
    /// # Errors
    /// [`Error::Invalid`] for an empty prompt; any forward failure below.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.prefill_interruptible(ids, false, &|| false).map(|(logits, _)| logits)
    }

    /// Prefill a prompt, polling `cancelled` between units of GPU work.
    ///
    /// # Errors
    /// An empty prompt, cancellation, or a forward failure.
    pub fn prefill_interruptible(
        &mut self, ids: &[u32], reuse: bool, cancelled: &dyn Fn() -> bool,
    ) -> Result<(Vec<f32>, usize)> {
        if ids.is_empty() {
            return Err(Error::Invalid("empty prompt".to_owned()));
        }
        match (self, reuse) {
            (Self::Inkling(e), true) => e.prefill_continuation(ids, cancelled),
            (Self::Qwen4(q), true) => q.engine.prefill_continuation(ids, cancelled),
            (Self::Inkling(e), false) => e.prefill_logits(ids, cancelled).map(|logits| (logits, ids.len())),
            (Self::Qwen4(q), false) => q.engine.prefill_interruptible(ids, cancelled).map(|logits| (logits, ids.len())),
        }
    }

    /// Start a request on a trusted local server. Reuse a complete prefill
    /// chunk from an exact continuation when the model supports it.
    /// Returns logits and the number of rows actually prefilled.
    ///
    /// # Errors
    /// Any forward or CUDA failure.
    pub fn prefill_continuation(&mut self, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        self.prefill_interruptible(ids, true, &|| false)
    }

    /// Number of tokens in the reusable Qwen4 checkpoint, or zero if absent.
    #[must_use]
    pub fn prefix_checkpoint_len(&self) -> usize {
        match self {
            Self::Qwen4(q) => q.engine.prefix_checkpoint_len(),
            Self::Inkling(e) => e.prefix_checkpoint_len(),
        }
    }

    /// Feed one token at the session's next position; returns the logits of
    /// the token that follows it.
    ///
    /// # Errors
    /// Any forward or CUDA failure.
    pub fn step(&mut self, id: u32) -> Result<Vec<f32>> {
        match self {
            Self::Inkling(e) => e.step_logits(id),
            Self::Qwen4(q) => q.engine.step(id),
        }
    }

    /// Feed one token and return its greedy successor.
    ///
    /// # Errors
    /// Returns any forward error.
    pub fn step_greedy(&mut self, token: u32) -> Result<u32> {
        match self {
            Self::Inkling(e) => e.step_greedy(token),
            Self::Qwen4(q) => Ok(qwen4::mtp::group_bounded(&mut q.engine, token, 0)?.next),
        }
    }

    /// Feed the seed and return up to `max_emit` successors.
    /// The last returned token is not yet fed into the model.
    ///
    /// # Errors
    /// Returns any forward error.
    pub fn step_speculative_greedy(&mut self, seed: u32, max_emit: usize) -> Result<Vec<u32>> {
        if max_emit == 0 {
            return Ok(Vec::new());
        }
        match self {
            Self::Inkling(e) => e.step_speculative_greedy(seed, max_emit),
            Self::Qwen4(q) => {
                let mut group = qwen4::mtp::group_bounded(&mut q.engine, seed, max_emit - 1)?;
                group.emitted.remove(0);
                group.emitted.push(group.next);
                Ok(group.emitted)
            }
        }
    }

    /// Feed the anchor and return sampled MTP successors when enabled.
    ///
    /// # Errors
    /// Returns any forward error.
    #[allow(clippy::too_many_arguments)]
    pub fn step_speculative_sampled(
        &mut self, seed: u32, max_emit: usize, sampler: &inkwell_sampler::Sampler,
        penalties: &inkwell_sampler::Penalties, rng: &mut inkwell_sampler::Rng,
        scratch: &mut inkwell_sampler::SamplerScratch, recent: &[u32],
    ) -> Result<Vec<u32>> {
        if max_emit == 0 { return Ok(Vec::new()); }
        if let Self::Inkling(e) = self {
            return e.step_speculative_sampled(seed, max_emit, sampler, penalties, rng, scratch, recent);
        }
        if let Self::Qwen4(q) = self {
            if q.engine.drafts > 0 {
                let sampling = qwen4::mtp::Sampling { sampler, penalties, rng, scratch, recent };
                let mut group = qwen4::mtp::group_impl(&mut q.engine, seed, max_emit - 1, Some(sampling), None)?;
                group.emitted.remove(0);
                group.emitted.push(group.next);
                return Ok(group.emitted);
            }
        }
        let mut logits = self.step(seed)?;
        inkwell_sampler::apply_penalties(&mut logits, recent, penalties);
        Ok(vec![sampler.sample_into(&logits, rng, scratch)])
    }

    /// [`Self::step_speculative_greedy`] restricted to tokens `constraint`
    /// allows. The constraint must already have consumed `seed`; on success
    /// it has consumed every returned token.
    ///
    /// # Errors
    /// Any forward error, or [`Error::Invalid`] when the constraint allows no
    /// token. The model may have consumed `seed` by then, so reset it.
    pub fn step_speculative_greedy_constrained(
        &mut self, seed: u32, max_emit: usize,
        constraint: &mut dyn inkwell_sampler::TokenConstraint,
    ) -> Result<Vec<u32>> {
        if max_emit == 0 { return Ok(Vec::new()); }
        match self {
            Self::Inkling(e) => {
                let mut logits = e.step_logits(seed)?;
                let mut mask = inkwell_sampler::TokenBitmask::new(logits.len());
                if !constraint.fill_mask(&mut mask) { mask.allow_all(); }
                let token = mask.argmax(&mut logits).ok_or_else(constraint_dead_end)?;
                constraint.advance(token);
                Ok(vec![token])
            }
            Self::Qwen4(q) => q.engine.step_speculative_greedy_constrained(seed, max_emit, constraint),
        }
    }

    /// [`Self::step_speculative_sampled`] restricted to tokens `constraint`
    /// allows, under the same contract as
    /// [`Self::step_speculative_greedy_constrained`].
    ///
    /// # Errors
    /// Any forward error, or [`Error::Invalid`] when the constraint allows no
    /// token. The model may have consumed `seed` by then, so reset it.
    #[allow(clippy::too_many_arguments)]
    pub fn step_speculative_sampled_constrained(
        &mut self, seed: u32, max_emit: usize, sampler: &inkwell_sampler::Sampler,
        penalties: &inkwell_sampler::Penalties, rng: &mut inkwell_sampler::Rng,
        scratch: &mut inkwell_sampler::SamplerScratch, recent: &[u32],
        constraint: &mut dyn inkwell_sampler::TokenConstraint,
    ) -> Result<Vec<u32>> {
        if max_emit == 0 { return Ok(Vec::new()); }
        match self {
            Self::Inkling(e) => {
                let mut logits = e.step_logits(seed)?;
                inkwell_sampler::apply_penalties(&mut logits, recent, penalties);
                let mut mask = inkwell_sampler::TokenBitmask::new(logits.len());
                let token = if constraint.fill_mask(&mut mask) {
                    sampler.distribution_masked(&mut logits, &mask, scratch)
                        .ok_or_else(constraint_dead_end)?
                        .sample(rng)
                } else {
                    sampler.sample_into(&logits, rng, scratch)
                };
                constraint.advance(token);
                Ok(vec![token])
            }
            Self::Qwen4(q) => {
                let sampling = qwen4::mtp::Sampling { sampler, penalties, rng, scratch, recent };
                q.engine.step_speculative_sampled_constrained(seed, max_emit, sampling, constraint)
            }
        }
    }

    /// Greedy generation of `n_gen` tokens from an encoded prompt (the
    /// Qwen4 path runs its MTP verify groups; Inkling decodes serially).
    ///
    /// # Errors
    /// [`Error::Invalid`] for an empty prompt; any forward failure below.
    pub fn generate(&mut self, prompt: &[u32], n_gen: usize) -> Result<Vec<u32>> {
        match self {
            Self::Inkling(e) => e.generate_greedy(prompt, n_gen),
            Self::Qwen4(q) => q.engine.generate(prompt, n_gen),
        }
    }

    /// Start profiling Qwen4 decode when enabled.
    pub fn profile_start(&self) {
        if matches!(self, Self::Qwen4(_)) {
            qwen4::profile::start();
            if let Err(error) = qwen4::profile::start_events(false) {
                eprintln!("decode timing: {error}");
            }
        }
    }

    /// Print Qwen4 decode profiling counters when enabled.
    pub fn profile_finish(&self, tokens: u64) {
        if let Self::Qwen4(q) = self {
            qwen4::profile::tokens(tokens);
            if inkwell_core::runtime_config::RuntimeConfig::global()
                .is_ok_and(|cfg| cfg.qwen4().telemetry_policy.memdbg)
            {
                let _ = q.engine.runtime_summary();
            }
            qwen4::profile::dump();
            if let Err(error) = qwen4::profile::dump_events() {
                eprintln!("decode timing: {error}");
            }
        }
    }

    /// Reset to an empty sequence: every piece of session state returns to
    /// zero, on the device and in the session.
    pub fn reset(&mut self) {
        match self {
            Self::Inkling(e) => e.reset(),
            Self::Qwen4(q) => q.engine.reset(),
        }
    }

    /// `(device bytes, host-pinned bytes)` the loaded model holds.
    #[must_use]
    pub fn memory_bytes(&self) -> (usize, usize) {
        match self {
            Self::Inkling(e) => (e.vram_bytes, e.pinned_bytes),
            Self::Qwen4(q) => (q.engine.w.weight_bytes, 0),
        }
    }
}

/// Live loaded-engine benchmark settings.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
pub struct RuntimeSummary {
    /// Active draft limit.
    pub mtp_drafts: usize,
    /// Whether graph dispatch is enabled.
    pub graphs_enabled: bool,
    /// Active KV storage.
    pub kv_mode: &'static str,
    /// Number of resident experts.
    pub experts_resident: usize,
    /// Number of checkpoint experts.
    pub experts_total: usize,
    /// Forward expert reads from the checkpoint instead of the resident pool.
    pub ssd_expert_reads: u64,
    /// Configured host RAM tier.
    pub host_ram_mode: String,
}
#[cfg(feature = "cuda")]
impl RuntimeSummary {
    /// Whether the complete expert set is resident.
    #[must_use]
    pub fn all_experts_in_ram(&self) -> bool { self.experts_total > 0 && self.experts_resident == self.experts_total }
}
#[cfg(feature = "cuda")]
impl Engine {
    /// Inspect the loaded engine, without inferring residency from environment settings.
    #[must_use]
    pub fn runtime_summary(&self) -> RuntimeSummary {
        match self {
            Self::Qwen4(q) => q.engine.runtime_summary(),
            Self::Inkling(e) => e.runtime_summary(),
        }
    }
}
