//! Speculative step drivers (`step_speculative_greedy` and
//! `step_speculative_sampled`) plus draft dispatch.

use inkwell_core::Result;
use inkwell_cuda::inkling::spec::SPEC_MAX_B;
use inkwell_cuda::inkling::KvFormat;

use super::super::InklingEngine;
use super::{EMB, VOCAB};

impl InklingEngine {
    /// Effective draft cap for the next round, adapting depth on paged mode
    /// from past-round acceptance unless `INKWELL_INK_SPEC_K` pinned it.
    fn effective_draft_cap(&self, max_k: usize) -> usize {
        if self.spec_cfg.mode == super::super::mtp::SpecMode::Off {
            return 0;
        }
        let mut cap = max_k.min(self.spec_cfg.max_k).min(SPEC_MAX_B - 1);
        if self.pool.is_paged() && !self.spec_cfg.k_explicit {
            if let Some(sp) = self.spec.as_ref() {
                cap = cap.min(sp.adaptive_k(cap));
            }
        }
        let max_ctx_rem = self
            .max_ctx
            .min(self.cfg.ctx_train as usize)
            .saturating_sub(self.pos as usize + 1);
        cap.min(max_ctx_rem)
    }

    /// Propose up to `max_k` draft tokens according to `self.spec_cfg`.
    /// `seed` has NOT yet been pushed into `self.ngram`.
    pub(super) fn propose_drafts(&mut self, seed: u32, max_k: usize) -> Result<Vec<u32>> {
        let cap = self.effective_draft_cap(max_k);
        if cap == 0 {
            return Ok(Vec::new());
        }
        if cap == 0 {
            return Ok(Vec::new());
        }
        match self.spec_cfg.mode {
            super::super::mtp::SpecMode::Off => Ok(Vec::new()),
            super::super::mtp::SpecMode::Ngram => Ok(self.ngram.propose(seed, cap, false)),
            super::super::mtp::SpecMode::Mtp | super::super::mtp::SpecMode::DFlash2 => {
                self.propose_mtp(seed, cap)
            }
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
        if mtp.ctx_pos() != self.pos as usize || self.pos == 0 {
            return Ok(Vec::new());
        }
        let conf_ths = match self.spec_cfg.mtp_th {
            Some(th) => [th, th, th],
            None if self.pool.is_paged() => [0.40, 0.50, 0.60],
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
        if self.kv_fmt == KvFormat::K8V4 {
            // The batched ragged verifier kernels are FP16-only. Verify the
            // K8V4 draft block with exact single-token steps instead.
            let mut out = Vec::with_capacity(drafts.len() + 1);
            let mut cur = seed;
            let mut accepted = 0usize;
            for &draft in &drafts {
                let next = self.step_greedy(cur)?;
                if next != draft {
                    out.push(next);
                    if let Some(sp) = self.spec.as_mut() {
                        sp.record_acceptance(drafts.len(), accepted);
                    }
                    return Ok(out);
                }
                out.push(draft);
                accepted += 1;
                cur = draft;
            }
            out.push(self.step_greedy(cur)?);
            if let Some(sp) = self.spec.as_mut() {
                sp.record_acceptance(drafts.len(), accepted);
            }
            return Ok(out);
        }
        let mut block = Vec::with_capacity(1 + drafts.len());
        block.push(seed);
        block.extend_from_slice(&drafts);
        let verdicts = self.verify_block_greedy(&block)?;
        let mut accepted = 0usize;
        while accepted < drafts.len() && verdicts[accepted] == drafts[accepted] {
            accepted += 1;
        }
        if let Some(sp) = self.spec.as_mut() {
            sp.record_acceptance(drafts.len(), accepted);
        }
        let emit = accepted + 1;
        self.rollback_spec(emit)?;
        self.ngram.extend(&block[..emit]);
        if let Some(mut mtp) = self.mtp.take() {
            let tap = mtp.tap_buf();
            let stride = mtp.max_b() * EMB;
            let res = mtp.ctx_append(&tap, stride, emit, &self.stream);
            self.mtp = Some(mtp);
            res?;
        }
        let mut out = Vec::with_capacity(emit);
        out.extend_from_slice(&drafts[..accepted]);
        out.push(verdicts[accepted]);
        Ok(out)
    }

    /// Propose up to `max_k` sampled drafts together with their exact proposal
    /// distributions (`SampleDist::one_hot` for deterministic n-gram drafts;
    /// full `SampleDist` from MTP logits for `SpecMode::Mtp` / `Hybrid`).
    #[expect(clippy::too_many_arguments, reason = "forwards sampler state to MTP drafter")]
    fn propose_drafts_sampled(
        &mut self,
        seed: u32,
        max_k: usize,
        sampler: &inkwell_sampler::Sampler,
        penalties: &inkwell_sampler::Penalties,
        recent: &[u32],
        rng: &mut inkwell_sampler::Rng,
        scratch: &mut inkwell_sampler::SamplerScratch,
    ) -> Result<(Vec<u32>, Vec<inkwell_sampler::SampleDist>)> {
        let cap = self.effective_draft_cap(max_k);
        if cap == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let one_hot_pair = |ds: Vec<u32>| {
            let qs = ds.iter().map(|&d| inkwell_sampler::SampleDist::one_hot(d)).collect();
            (ds, qs)
        };
        match self.spec_cfg.mode {
            super::super::mtp::SpecMode::Off => Ok((Vec::new(), Vec::new())),
            super::super::mtp::SpecMode::Ngram => Ok(one_hot_pair(self.ngram.propose(seed, cap, false))),
            super::super::mtp::SpecMode::Mtp | super::super::mtp::SpecMode::DFlash2 => {
                self.propose_mtp_sampled(seed, cap, sampler, penalties, recent, rng, scratch)
            }
            super::super::mtp::SpecMode::Hybrid => {
                let ng = self.ngram.propose(seed, cap, false);
                if !ng.is_empty() {
                    Ok(one_hot_pair(ng))
                } else {
                    self.propose_mtp_sampled(seed, cap, sampler, penalties, recent, rng, scratch)
                }
            }
        }
    }

    #[expect(clippy::too_many_arguments, reason = "forwards sampler state to MTP drafter")]
    fn propose_mtp_sampled(
        &mut self,
        seed: u32,
        max_k: usize,
        sampler: &inkwell_sampler::Sampler,
        penalties: &inkwell_sampler::Penalties,
        recent: &[u32],
        rng: &mut inkwell_sampler::Rng,
        scratch: &mut inkwell_sampler::SamplerScratch,
    ) -> Result<(Vec<u32>, Vec<inkwell_sampler::SampleDist>)> {
        let Some(mtp) = self.mtp.as_ref() else {
            return Ok((Vec::new(), Vec::new()));
        };
        if mtp.ctx_pos() != self.pos as usize || self.pos == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let conf_ths = match self.spec_cfg.mtp_th {
            Some(th) => [th, th, th],
            None => [0.0, 0.0, 0.0],
        };
        mtp.propose_sampled(
            seed,
            max_k,
            self.spec_cfg.mtp_nb,
            conf_ths,
            &self.ws.embed,
            self.ws.embed_off,
            &self.ws.tok_norm,
            &self.ws.unembed,
            self.cfg.softcap,
            sampler,
            penalties,
            recent,
            rng,
            scratch,
            &mut self.up,
            &mut self.down,
            &self.stream,
        )
    }

    /// Lossless sampled speculative step: verifies full-distribution MTP
    /// drafts (or one-hot n-gram drafts) against the exact target distribution
    /// via exact block verification (or tokenwise `SampleDist::verify` when
    /// `INKWELL_BLOCK_VERIFY=0`).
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
        if self.kv_fmt == KvFormat::K8V4 {
            // K8V4 has no batched verifier; sample one exact token per step.
            let mut logits = self.step_logits(seed)?;
            inkwell_sampler::apply_penalties(&mut logits, recent, penalties);
            return Ok(vec![sampler.sample_into(&logits, rng, scratch)]);
        }
        let (drafts, proposals) = self.propose_drafts_sampled(
            seed,
            max_emit.saturating_sub(1),
            sampler,
            penalties,
            recent,
            rng,
            scratch,
        )?;
        if drafts.is_empty() {
            let mut logits = self.step_logits(seed)?;
            inkwell_sampler::apply_penalties(&mut logits, recent, penalties);
            return Ok(vec![sampler.sample_into(&logits, rng, scratch)]);
        }
        let mut block = Vec::with_capacity(1 + drafts.len());
        block.push(seed);
        block.extend_from_slice(&drafts);
        let repeat_on = penalties.repeat > 0.0 && (penalties.repeat - 1.0).abs() > f32::EPSILON;
        let use_pen = penalties.last_n != 0
            && (repeat_on || penalties.frequency != 0.0 || penalties.presence != 0.0);
        let mut hist: Vec<u32> = if use_pen {
            recent[recent.len().saturating_sub(penalties.last_n)..].to_vec()
        } else {
            Vec::new()
        };
        let base_len = hist.len();
        let block_verify = self.block_verify;
        let mut row_buf = if use_pen { Vec::with_capacity(VOCAB) } else { Vec::new() };
        let (mut emitted, accepted, bonus_or_fix) = self.with_verify_block_logits(&block, |all_logits| {
            let (accepted, bonus_or_fix) = if block_verify {
                inkwell_sampler::verify_block_with(
                    &drafts,
                    &proposals,
                    |j| {
                        let row_slice = &all_logits[j * VOCAB..(j + 1) * VOCAB];
                        if use_pen {
                            while hist.len() < base_len + j {
                                hist.push(drafts[hist.len() - base_len]);
                            }
                            row_buf.clear();
                            row_buf.extend_from_slice(row_slice);
                            inkwell_sampler::apply_penalties(&mut row_buf, &hist, penalties);
                            sampler.distribution(&row_buf, scratch)
                        } else {
                            sampler.distribution(row_slice, scratch)
                        }
                    },
                    rng,
                )
            } else {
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
                    match p.verify(&proposals[accepted], d, rng) {
                        Ok(()) => {
                            if use_pen {
                                hist.push(d);
                            }
                            accepted += 1;
                        }
                        Err(fix) => break fix,
                    }
                };
                (accepted, bonus_or_fix)
            };
            let mut emitted = Vec::with_capacity(accepted + 1);
            emitted.extend_from_slice(&drafts[..accepted]);
            (emitted, accepted, bonus_or_fix)
        })?;
        if let Some(sp) = self.spec.as_mut() {
            sp.record_acceptance(drafts.len(), accepted);
        }
        let emit = accepted + 1;
        emitted.push(bonus_or_fix);
        self.rollback_spec(emit)?;
        self.ngram.extend(&block[..emit]);
        if let Some(mut mtp) = self.mtp.take() {
            let tap = mtp.tap_buf();
            let stride = mtp.max_b() * EMB;
            let res = mtp.ctx_append(&tap, stride, emit, &self.stream);
            self.mtp = Some(mtp);
            res?;
        }
        Ok(emitted)
    }

    #[cfg(test)]
    pub(in crate::inkling) fn configure_spec_for_test(
        &mut self,
        mode: super::super::mtp::SpecMode,
        max_k: usize,
    ) -> Result<()> {
        let _ = self.stream.synchronize();
        self.spec_cfg.mode = mode;
        self.spec_cfg.k_explicit = true;
        self.spec_cfg.max_k = max_k.clamp(1, SPEC_MAX_B - 1);
        let need_drafter = matches!(
            mode,
            super::super::mtp::SpecMode::Mtp
                | super::super::mtp::SpecMode::Hybrid
                | super::super::mtp::SpecMode::DFlash2
        );
        if need_drafter && self.mtp.is_none() {
            let nb = self.spec_cfg.mtp_nb.max(self.spec_cfg.max_k + 1);
            let d = if mode == super::super::mtp::SpecMode::DFlash2 {
                super::super::mtp::Drafter::DFlash2(super::super::dflash::DFlashDrafter::load(
                    &self.model_dir,
                    self.max_ctx,
                    SPEC_MAX_B,
                    nb,
                    &mut self.up,
                )?)
            } else {
                super::super::mtp::Drafter::Mtp(super::super::mtp::MtpDrafter::load(
                    &self.model_dir,
                    self.max_ctx,
                    SPEC_MAX_B,
                    nb,
                    &mut self.up,
                )?)
            };
            self.mtp = Some(Box::new(d));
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
