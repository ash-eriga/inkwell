//! The verify group's token-constrained draft and verdict phases.

use inkwell_sampler::{SampleDist, TokenBitmask, TokenConstraint};

use super::super::{draft_next, draft_node, draft_vocab_rows, Engine, Error, HeadOut, Result};
use super::{decode_row, draft_distribution, group_impl, penalty_history, sample_row, Sampling};

impl Engine {
    /// Feed the seed and return up to `max_emit` greedy successors that
    /// satisfy `constraint`, which must already have consumed the seed. On
    /// success it has consumed every returned token.
    ///
    /// # Errors
    /// Any kernel failure, or a constraint state that allows no token. The
    /// model may have consumed the seed by then, so reset the sequence.
    pub fn step_speculative_greedy_constrained(
        &mut self, seed: u32, max_emit: usize, constraint: &mut dyn TokenConstraint,
    ) -> Result<Vec<u32>> {
        self.step_constrained(seed, max_emit, None, constraint)
    }

    /// [`Self::step_speculative_greedy_constrained`] with sampled successors.
    pub(crate) fn step_speculative_sampled_constrained(
        &mut self, seed: u32, max_emit: usize, sampling: Sampling<'_>,
        constraint: &mut dyn TokenConstraint,
    ) -> Result<Vec<u32>> {
        self.step_constrained(seed, max_emit, Some(sampling), constraint)
    }

    fn step_constrained(
        &mut self, seed: u32, max_emit: usize, sampling: Option<Sampling<'_>>,
        constraint: &mut dyn TokenConstraint,
    ) -> Result<Vec<u32>> {
        if max_emit == 0 { return Ok(Vec::new()); }
        let mut group = group_impl(self, seed, max_emit - 1, sampling, Some(constraint))?;
        group.emitted.remove(0);
        group.emitted.push(group.next);
        Ok(group.emitted)
    }
}

/// A constraint driven through one verify group, with its reusable mask.
pub(super) struct Guided<'a> {
    constraint: &'a mut dyn TokenConstraint,
    pub(super) mask: TokenBitmask,
    /// the constraint's state after the group's anchor
    start: usize,
}

impl<'a> Guided<'a> {
    pub(super) fn new(constraint: &'a mut dyn TokenConstraint, vocab: usize) -> Self {
        let start = constraint.checkpoint();
        Self { constraint, mask: TokenBitmask::new(vocab), start }
    }

    /// Load the current state's mask; `false` means any token may follow.
    pub(super) fn fill(&mut self) -> bool {
        self.mask.clear();
        self.constraint.fill_mask(&mut self.mask)
    }

    /// Return the constraint to its state after the group's anchor.
    pub(super) fn rewind(&mut self) {
        self.constraint.rollback(self.start);
    }

    /// Consume `first` and the forced tokens that follow it, up to `limit`.
    pub(super) fn forced_run(&mut self, first: u32, limit: usize) -> Vec<u32> {
        let mut run = Vec::with_capacity(limit);
        let mut next = Some(first);
        while let Some(token) = next.filter(|_| run.len() < limit) {
            self.constraint.advance(token);
            run.push(token);
            next = if self.fill() { self.mask.single_allowed() } else { None };
        }
        run
    }

    /// Best token of a raw logits row under the current mask.
    fn argmax(&self, bytes: &[u8], row: &mut Vec<f32>) -> Result<u32> {
        decode_row(bytes, row);
        self.mask.argmax(row).ok_or_else(crate::constraint_dead_end)
    }

    /// [`sample_row`] under the current mask.
    fn distribution(
        &self, s: &mut Sampling<'_>, bytes: &[u8], row: &mut Vec<f32>, history: Option<&[u32]>,
    ) -> Result<SampleDist> {
        decode_row(bytes, row);
        if let Some(recent) = history {
            inkwell_sampler::apply_penalties(row, recent, s.penalties);
        }
        s.sampler.distribution_masked(row, &self.mask, s.scratch)
            .ok_or_else(crate::constraint_dead_end)
    }
}

/// Proposals of one constrained draft phase.
#[derive(Default)]
pub(super) struct Drafted {
    pub(super) tokens: Vec<u32>,
    /// one distribution per token when sampling, otherwise empty
    pub(super) proposals: Vec<SampleDist>,
    /// leading tokens proposed by a draft node; the rest were forced
    pub(super) nodes_run: usize,
    pub(super) any_forced: bool,
}

/// Draft up to `kd` tokens the constraint allows, leaving it advanced past
/// them. Forced tokens skip the drafter and end the phase, so the nodes that
/// touched its ring always cover a contiguous prefix.
pub(super) fn draft_constrained(
    e: &mut Engine, t0: u32, pos: usize, kd: usize, mut sampling: Option<&mut Sampling<'_>>,
    guided: &mut Guided<'_>,
) -> Result<Drafted> {
    let draft_n = e.plan.draft_head.as_ref().map_or_else(
        || draft_vocab_rows(e.w.config.vocab as usize),
        |h| h.n,
    );
    let mut out = Drafted::default();
    let mut recent = sampling.as_deref().and_then(penalty_history);
    let mut tok = t0;
    let mut ple_prefix = vec![t0];
    for j in 0..kd {
        let masked = guided.fill();
        if masked {
            if let Some(forced) = guided.mask.single_allowed() {
                let run = guided.forced_run(forced, kd - j);
                if sampling.is_some() {
                    out.proposals.extend(run.iter().map(|&token| SampleDist::deterministic(token)));
                }
                out.tokens.extend(run);
                out.any_forced = true;
                break;
            }
            // The draft head cannot score any allowed token.
            if !guided.mask.intersects_prefix(draft_n) { break; }
        }
        let mut stop = false;
        if let Some(s) = sampling.as_deref_mut() {
            let q = if masked {
                let (plane, n) = draft_node(e, tok, pos + j, HeadOut::Logits)?;
                let q = e.with_host_logits(&plane, n * 4, |bytes, row| {
                    guided.distribution(s, bytes, row, recent.as_deref())
                })??;
                e.chain_ring.reset();
                q
            } else {
                draft_distribution(e, s, tok, pos + j, draft_n, recent.as_deref())?
            };
            tok = q.sample(s.rng);
            stop = e.min_draft_prob > 0.0 && q.prob(tok) < e.min_draft_prob;
            out.proposals.push(q);
        } else if masked {
            let (plane, n) = draft_node(e, tok, pos + j, HeadOut::Logits)?;
            tok = e.with_host_logits(&plane, n * 4, |bytes, row| guided.argmax(bytes, row))??;
            e.chain_ring.reset();
        } else {
            let pending = draft_next(e, tok, pos + j)?;
            tok = pending.take(&e.gpu.streams.compute)?;
        }
        out.nodes_run += 1;
        out.tokens.push(tok);
        guided.constraint.advance(tok);
        // Keep the triggering token in verification; only its successors are optional.
        if stop { break; }
        crate::qwen4::ple::prefetch_token(&e.w, &e.plan, &e.sess.tokens, &ple_prefix, tok);
        ple_prefix.push(tok);
        if let Some(recent) = &mut recent { recent.push(tok); }
    }
    Ok(out)
}

/// Read the trunk's logits back and settle a constrained group: the accepted
/// draft count and the next token, both already consumed by the constraint.
pub(super) fn verify_constrained(
    e: &mut Engine, sampling: Option<&mut Sampling<'_>>, guided: &mut Guided<'_>,
    proposals: &[SampleDist], drafts: &[u32],
) -> Result<(usize, u32)> {
    let n = e.scratch.width("logits");
    let plane = e.scratch.all("logits");
    // Without drafts row 0 is the bonus row, which rejects all of them.
    let drafts: &[u32] = if e.force_reject { &[] } else { drafts };
    let verdict = e.with_host_logits(&plane, (drafts.len() + 1) * n * 4, |bytes, row| {
        verify_rows_constrained(sampling, guided, bytes, n * 4, row, proposals, drafts)
    })?;
    e.chain_ring.reset();
    verdict
}

pub(super) fn verify_rows_constrained(
    mut sampling: Option<&mut Sampling<'_>>, guided: &mut Guided<'_>, bytes: &[u8],
    row_bytes: usize, scratch: &mut Vec<f32>, proposals: &[SampleDist], drafts: &[u32],
) -> Result<(usize, u32)> {
    let mut recent = sampling.as_deref().and_then(penalty_history);
    for (j, row) in bytes.chunks_exact(row_bytes).enumerate() {
        let masked = guided.fill();
        let draft = drafts.get(j).copied();
        let token = if let Some(s) = sampling.as_deref_mut() {
            let p = if masked {
                guided.distribution(s, row, scratch, recent.as_deref())?
            } else {
                sample_row(s, row, scratch, recent.as_deref())
            };
            match draft {
                Some(d) => p.verify(&proposals[j], d, s.rng).err().unwrap_or(d),
                None => p.sample(s.rng),
            }
        } else {
            if !masked { guided.mask.allow_all(); }
            guided.argmax(row, scratch)?
        };
        guided.constraint.advance(token);
        if draft != Some(token) { return Ok((j, token)); }
        if let Some(recent) = &mut recent { recent.push(token); }
    }
    Err(Error::Invalid("verify readback is missing its bonus row".to_owned()))
}
