//! Speculative step drivers (`step_speculative_greedy` and
//! `step_speculative_sampled`) plus draft dispatch.

use inkwell_core::Result;
use inkwell_cuda::inkling::spec::SPEC_MAX_B;

use super::super::InklingEngine;
use super::{EMB, VOCAB};

impl InklingEngine {
    /// Effective draft cap for the next round, adapting depth on paged mode
    /// from past-round acceptance unless `INKWELL_INK_SPEC_K` pinned it.
    fn plan_draft_cap(&mut self, max_k: usize) -> (usize, bool) {
        if self.spec_cfg.mode == super::super::mtp::SpecMode::Off {
            return (0, false);
        }
        let max_ctx_rem = self
            .max_ctx
            .min(self.cfg.ctx_train as usize)
            .saturating_sub(self.pos as usize + 1);
        let mut cap = max_k
            .min(self.spec_cfg.max_k)
            .min(SPEC_MAX_B - 1)
            .min(max_ctx_rem);
        let mut adaptive = false;
        if self.pool.is_paged() && !self.spec_cfg.k_explicit && cap > 0 {
            if let Some(sp) = self.spec.as_mut() {
                adaptive = true;
                cap = if sp.use_nonlinear {
                    sp.depth_ctrl.plan_depth(cap).depth
                } else {
                    cap.min(sp.adaptive_k(cap))
                };
            }
        }
        (cap, adaptive)
    }

    pub(super) fn paged_misses(&self) -> u64 {
        match &self.pool.host {
            super::super::residency::HostBacking::Paged(ph) => ph.pager.misses,
            super::super::residency::HostBacking::Pinned(_) => self.pool.pager.misses,
        }
    }

    fn observe_spec_round(&mut self, drafted: usize, accepted: usize, total_ms: f64, fills: Option<u64>) {
        if let Some(sp) = self.spec.as_mut() {
            if sp.use_nonlinear {
                sp.depth_ctrl.observe(&crate::depth_ctrl::GroupObs {
                    drafts: drafted,
                    accepted,
                    fills: fills.unwrap_or(sp.block_misses),
                    total_ms,
                    draft_ms: None,
                    trunk_ms: None,
                    skip_cost_curve: false,
                    signals: [crate::depth_ctrl::SlotSignal::default(); crate::depth_ctrl::MAX_CTRL_DRAFTS],
                });
            }
            if drafted > 0 {
                sp.record_acceptance(drafted, accepted);
            }
        }
    }

    /// Propose up to `max_k` draft tokens according to `self.spec_cfg`.
    /// `seed` has NOT yet been pushed into `self.ngram`.
    #[cfg(test)]
    pub(super) fn propose_drafts(&mut self, seed: u32, max_k: usize) -> Result<Vec<u32>> {
        let (cap, _) = self.plan_draft_cap(max_k);
        self.propose_drafts_capped(seed, cap)
    }

    fn propose_drafts_capped(&mut self, seed: u32, cap: usize) -> Result<Vec<u32>> {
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
        let started = std::time::Instant::now();
        let (cap, adaptive) = self.plan_draft_cap(max_emit.saturating_sub(1));
        let drafts = self.propose_drafts_capped(seed, cap)?;
        if drafts.is_empty() {
            let misses_before = self.paged_misses();
            let tok = self.step_greedy(seed)?;
            if adaptive && cap == 0 {
                let serial_misses = self.paged_misses().saturating_sub(misses_before);
                self.observe_spec_round(0, 0, started.elapsed().as_secs_f64() * 1000.0, Some(serial_misses));
            }
            return Ok(vec![tok]);
        }
        let mut block = Vec::with_capacity(1 + drafts.len());
        block.push(seed);
        block.extend_from_slice(&drafts);
        let verdicts = self.verify_block_greedy(&block)?;
        let mut accepted = 0usize;
        while accepted < drafts.len() && verdicts[accepted] == drafts[accepted] {
            accepted += 1;
        }
        self.observe_spec_round(drafts.len(), accepted, started.elapsed().as_secs_f64() * 1000.0, None);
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
        if max_k == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let one_hot_pair = |ds: Vec<u32>| {
            let qs = ds.iter().map(|&d| inkwell_sampler::SampleDist::one_hot(d)).collect();
            (ds, qs)
        };
        match self.spec_cfg.mode {
            super::super::mtp::SpecMode::Off => Ok((Vec::new(), Vec::new())),
            super::super::mtp::SpecMode::Ngram => Ok(one_hot_pair(self.ngram.propose(seed, max_k, false))),
            super::super::mtp::SpecMode::Mtp | super::super::mtp::SpecMode::DFlash2 => {
                self.propose_mtp_sampled(seed, max_k, sampler, penalties, recent, rng, scratch)
            }
            super::super::mtp::SpecMode::Hybrid => {
                let ng = self.ngram.propose(seed, max_k, false);
                if !ng.is_empty() {
                    Ok(one_hot_pair(ng))
                } else {
                    self.propose_mtp_sampled(seed, max_k, sampler, penalties, recent, rng, scratch)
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
    /// via `SampleDist::verify`.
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
        let started = std::time::Instant::now();
        let (cap, adaptive) = self.plan_draft_cap(max_emit.saturating_sub(1));
        let (drafts, proposals) = self.propose_drafts_sampled(
            seed,
            cap,
            sampler,
            penalties,
            recent,
            rng,
            scratch,
        )?;
        if drafts.is_empty() {
            let misses_before = self.paged_misses();
            let mut logits = self.step_logits(seed)?;
            inkwell_sampler::apply_penalties(&mut logits, recent, penalties);
            let tok = sampler.sample_into(&logits, rng, scratch);
            if adaptive && cap == 0 {
                let serial_misses = self.paged_misses().saturating_sub(misses_before);
                self.observe_spec_round(0, 0, started.elapsed().as_secs_f64() * 1000.0, Some(serial_misses));
            }
            return Ok(vec![tok]);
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
        let mut row_buf = if use_pen { Vec::with_capacity(VOCAB) } else { Vec::new() };
        let (mut emitted, accepted, bonus_or_fix) = self.with_verify_block_logits(&block, |all_logits| {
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
                match p.verify(&proposals[accepted], d, rng) {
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
            (emitted, accepted, bonus_or_fix)
        })?;
        self.observe_spec_round(drafts.len(), accepted, started.elapsed().as_secs_f64() * 1000.0, None);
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
