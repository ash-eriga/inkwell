//! Speculative step drivers (`step_speculative_greedy` and
//! `step_speculative_sampled`) plus draft dispatch.

use inkwell_core::Result;
use inkwell_cuda::inkling::spec::SPEC_MAX_B;

use super::super::InklingEngine;
use super::{EMB, VOCAB};

impl InklingEngine {
    /// Propose up to `max_k` draft tokens according to `self.spec_cfg`.
    /// `seed` has NOT yet been pushed into `self.ngram`.
    pub(super) fn propose_drafts(&mut self, seed: u32, max_k: usize) -> Result<Vec<u32>> {
        let cap = max_k.min(self.spec_cfg.max_k).min(SPEC_MAX_B - 1);
        if cap == 0 || self.spec_cfg.mode == super::super::mtp::SpecMode::Off {
            return Ok(Vec::new());
        }
        let max_ctx_rem = self
            .max_ctx
            .min(self.cfg.ctx_train as usize)
            .saturating_sub(self.pos as usize + 1);
        let cap = cap.min(max_ctx_rem);
        if cap == 0 {
            return Ok(Vec::new());
        }
        match self.spec_cfg.mode {
            super::super::mtp::SpecMode::Off => Ok(Vec::new()),
            super::super::mtp::SpecMode::Ngram => Ok(self.ngram.propose(seed, cap, false)),
            super::super::mtp::SpecMode::Mtp => self.propose_mtp(seed, cap),
            super::super::mtp::SpecMode::Hybrid => {
                let ng = self.ngram.propose(seed, cap, false);
                if !ng.is_empty() {
                    Ok(ng)
                } else {
                    self.propose_mtp(seed, cap)
                }
            }
        }
    }

    fn propose_mtp(&mut self, seed: u32, max_k: usize) -> Result<Vec<u32>> {
        let Some(mtp) = self.mtp.as_ref() else {
            return Ok(Vec::new());
        };
        if mtp.ctx_pos != self.pos as usize || self.pos == 0 {
            return Ok(Vec::new());
        }
        let conf_ths = match self.spec_cfg.mtp_th {
            Some(th) => [th, th, th],
            None if self.pool.is_paged() => [0.65, 0.75, 0.85],
            None => [0.0, 0.0, 0.0],
        };
        mtp.propose(
            seed,
            max_k,
            self.spec_cfg.mtp_nb,
            conf_ths,
            &self.ws.embed,
            self.ws.embed_off,
            &self.ws.tok_norm,
            &self.ws.unembed,
            self.cfg.softcap,
            &mut self.up,
            &self.stream,
        )
    }

    /// Bit-exact greedy speculative step: drafts up to
    /// `min(max_emit - 1, spec_cfg.max_k)` tokens, verifies in one ragged
    /// `B = 2..=4` block, accepts the longest exact prefix, rolls back
    /// conv/KV/MTP state, and returns `1..=max_emit` successor tokens.
    ///
    /// # Errors
    /// Context exhaustion or CUDA failures.
    pub fn step_speculative_greedy(&mut self, seed: u32, max_emit: usize) -> Result<Vec<u32>> {
        if max_emit == 0 {
            return Ok(Vec::new());
        }
        let drafts = self.propose_drafts(seed, max_emit.saturating_sub(1))?;
        if drafts.is_empty() {
            return Ok(vec![self.step_greedy(seed)?]);
        }
        let mut block = Vec::with_capacity(1 + drafts.len());
        block.push(seed);
        block.extend_from_slice(&drafts);
        let verdicts = self.verify_block_greedy(&block)?;
        let mut accepted = 0usize;
        while accepted < drafts.len() && verdicts[accepted] == drafts[accepted] {
            accepted += 1;
        }
        let emit = accepted + 1;
        self.rollback_spec(emit)?;
        self.ngram.extend(&block[..emit]);
        if let Some(mut mtp) = self.mtp.take() {
            let tap = mtp.tap_buf;
            let stride = mtp.max_b * EMB;
            let res = mtp.ctx_append(&tap, stride, emit, &self.stream);
            self.mtp = Some(mtp);
            res?;
        }
        let mut out = Vec::with_capacity(emit);
        out.extend_from_slice(&drafts[..accepted]);
        out.push(verdicts[accepted]);
        Ok(out)
    }

    /// Lossless sampled speculative step: verifies deterministic drafts
    /// (MTP greedy or n-gram) against the exact target distribution via
    /// [`inkwell_sampler::SampleDist::one_hot`] + `SampleDist::verify`.
    ///
    /// # Errors
    /// Context exhaustion or CUDA failures.
    #[allow(clippy::too_many_arguments)]
    pub fn step_speculative_sampled(
        &mut self,
        seed: u32,
        max_emit: usize,
        sampler: &inkwell_sampler::Sampler,
        penalties: &inkwell_sampler::Penalties,
        rng: &mut inkwell_sampler::Rng,
        scratch: &mut inkwell_sampler::SamplerScratch,
        recent: &[u32],
    ) -> Result<Vec<u32>> {
        if max_emit == 0 {
            return Ok(Vec::new());
        }
        let drafts = self.propose_drafts(seed, max_emit.saturating_sub(1))?;
        if drafts.is_empty() {
            let mut logits = self.step_logits(seed)?;
            inkwell_sampler::apply_penalties(&mut logits, recent, penalties);
            return Ok(vec![sampler.sample_into(&logits, rng, scratch)]);
        }
        let mut block = Vec::with_capacity(1 + drafts.len());
        block.push(seed);
        block.extend_from_slice(&drafts);
        let all_logits = self.verify_block_logits(&block)?;
        let repeat_on = penalties.repeat > 0.0 && (penalties.repeat - 1.0).abs() > f32::EPSILON;
        let use_pen = penalties.last_n != 0
            && (repeat_on || penalties.frequency != 0.0 || penalties.presence != 0.0);
        let mut hist: Vec<u32> = if use_pen {
            recent[recent.len().saturating_sub(penalties.last_n)..].to_vec()
        } else {
            Vec::new()
        };
        let mut row_buf = if use_pen { Vec::with_capacity(VOCAB) } else { Vec::new() };
        let mut emitted = Vec::with_capacity(block.len());
        let mut accepted = 0usize;
        let bonus_or_fix = loop {
            let row_slice = &all_logits[accepted * VOCAB..(accepted + 1) * VOCAB];
            let p = if use_pen {
                row_buf.clear();
                row_buf.extend_from_slice(row_slice);
                inkwell_sampler::apply_penalties(&mut row_buf, &hist, penalties);
                sampler.distribution(&row_buf, scratch)
            } else {
                sampler.distribution(row_slice, scratch)
            };
            if accepted == drafts.len() {
                break p.sample(rng);
            }
            let d = drafts[accepted];
            let q = inkwell_sampler::SampleDist::one_hot(d);
            match p.verify(&q, d, rng) {
                Ok(()) => {
                    emitted.push(d);
                    if use_pen {
                        hist.push(d);
                    }
                    accepted += 1;
                }
                Err(fix) => break fix,
            }
        };
        let emit = accepted + 1;
        emitted.push(bonus_or_fix);
        self.rollback_spec(emit)?;
        self.ngram.extend(&block[..emit]);
        if let Some(mut mtp) = self.mtp.take() {
            let tap = mtp.tap_buf;
            let stride = mtp.max_b * EMB;
            let res = mtp.ctx_append(&tap, stride, emit, &self.stream);
            self.mtp = Some(mtp);
            res?;
        }
        Ok(emitted)
    }

    #[cfg(test)]
    pub(super) fn configure_spec_for_test(
        &mut self,
        mode: super::super::mtp::SpecMode,
        max_k: usize,
    ) -> Result<()> {
        let _ = self.stream.synchronize();
        self.spec_cfg.mode = mode;
        self.spec_cfg.max_k = max_k.clamp(1, SPEC_MAX_B - 1);
        if matches!(mode, super::super::mtp::SpecMode::Mtp | super::super::mtp::SpecMode::Hybrid)
            && self.mtp.is_none()
        {
            let nb = self.spec_cfg.mtp_nb.max(self.spec_cfg.max_k + 1);
            let m = super::super::mtp::MtpDrafter::load(
                &self.model_dir,
                self.max_ctx,
                SPEC_MAX_B,
                nb,
                &mut self.up,
            )?;
            self.mtp = Some(Box::new(m));
            for slot in &mut self.token_exec {
                if let Some(exec) = slot.take() {
                    // SAFETY: owned by this engine; stream drained above.
                    unsafe { inkwell_cuda::sys::graph_exec_destroy(exec); }
                }
            }
            if let Some(sp) = self.spec.as_mut() {
                sp.destroy_execs();
            }
        }
        Ok(())
    }
}
