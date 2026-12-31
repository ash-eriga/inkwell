//! `DFlash` 2 host selector walk: greedy and sampled drafting.
//!
//! The selector rescores each position's top-16 with a low-rank bigram term
//! conditioned on the token drafted just before it, so only this walk is
//! sequential; the device pass ran once for the whole block.

use inkwell_core::{Error, Result};
use inkwell_cuda::CudaStream;
use inkwell_sampler::{apply_penalties, Penalties, Rng, SampleDist, Sampler, SamplerScratch};

use super::super::weights::{Exl3W, Up};
use super::forward::{Candidates, TargetEmbed};
use super::load::DFlashDrafter;
use super::{SEL_RANK, TOP_K};

fn bf16_values(raw: &[u8]) -> impl Iterator<Item = f32> + '_ {
    raw.as_chunks::<2>().0.iter().map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
}

/// Index of the best score (first on ties) and its softmax probability.
pub(super) fn best_of(scores: &[f32; TOP_K]) -> (usize, f32) {
    let mut best = 0usize;
    for (i, &s) in scores.iter().enumerate() {
        if s > scores[best] {
            best = i;
        }
    }
    let den: f32 = scores.iter().map(|&s| (s - scores[best]).exp()).sum();
    (best, 1.0 / den)
}

/// Apply the shared penalty formula to 16 `(id, score)` pairs. The history
/// window is cut first, then remapped to candidate indices, so each score
/// changes exactly as it would in a full-vocabulary row.
pub(super) fn penalize(scores: &mut [f32; TOP_K], ids: &[u32], hist: &[u32], pen: &Penalties) {
    let window = &hist[hist.len().saturating_sub(pen.last_n)..];
    let local: Vec<u32> = window
        .iter()
        .filter_map(|t| ids.iter().position(|id| id == t))
        .filter_map(|i| u32::try_from(i).ok())
        .collect();
    apply_penalties(&mut scores[..], &local, pen);
}

impl DFlashDrafter {
    /// One BF16 codebook row, straight from the checkpoint mapping.
    fn codebook_row(&self, base: usize, id: u32) -> Result<&[u8]> {
        let off = base + id as usize * SEL_RANK * 2;
        if id as usize >= super::CODEBOOK_ROWS {
            return Err(Error::Invalid(format!("dflash2 codebook row {id} out of range")));
        }
        self.st_mmap
            .get(off..off + SEL_RANK * 2)
            .ok_or_else(|| Error::Invalid(format!("dflash2 codebook row {id} leaves the file")))
    }

    /// Selector scores of proposal `r`'s candidates given the token before it.
    /// The softcap applies after the correction.
    fn score_row(
        &self,
        cands: &Candidates,
        r: usize,
        prev: u32,
        softcap: f32,
        scores: &mut [f32; TOP_K],
    ) -> Result<()> {
        let hp = &cands.hp[r * SEL_RANK..(r + 1) * SEL_RANK];
        let mut query = [0f32; SEL_RANK];
        let pred = bf16_values(self.codebook_row(self.pred_off, prev)?);
        for ((q, p), h) in query.iter_mut().zip(pred).zip(hp) {
            *q = p * h;
        }
        let row = r * TOP_K..(r + 1) * TOP_K;
        let pairs = cands.ids[row.clone()].iter().zip(&cands.vals[row]);
        for (score, (&id, &val)) in scores.iter_mut().zip(pairs) {
            let succ = bf16_values(self.codebook_row(self.succ_off, id)?);
            let raw = val + query.iter().zip(succ).map(|(q, s)| q * s).sum::<f32>();
            *score = if softcap > 0.0 { softcap * (raw / softcap).tanh() } else { raw };
        }
        Ok(())
    }

    /// Draft up to `max_k` greedy tokens after `anchor`.
    #[allow(clippy::too_many_arguments, reason = "borrows target embeddings and unembed without copying")]
    pub(in crate::inkling) fn propose(
        &self,
        anchor: u32,
        max_k: usize,
        nb_override: usize,
        conf_ths: [f32; 3],
        target_embed: &[u8],
        target_embed_off: usize,
        target_tok_norm: &[f32],
        target_unembed: &Exl3W,
        softcap: f32,
        up: &mut Up,
        stream: &CudaStream,
    ) -> Result<Vec<u32>> {
        let k = max_k.min(self.max_nb - 1);
        if k == 0 {
            return Ok(Vec::new());
        }
        let target = TargetEmbed { table: target_embed, off: target_embed_off, norm: target_tok_norm };
        let cands = self.candidates(anchor, k, nb_override, &target, target_unembed, up, stream)?;
        let mut prev = anchor;
        let mut drafts = Vec::with_capacity(k);
        let mut scores = [0f32; TOP_K];
        for r in 0..k {
            self.score_row(&cands, r, prev, softcap, &mut scores)?;
            let (best, prob) = best_of(&scores);
            let step_th = conf_ths[r.min(2)];
            if step_th > 0.0 && prob < step_th {
                break;
            }
            prev = cands.ids[r * TOP_K + best];
            drafts.push(prev);
        }
        Ok(drafts)
    }

    /// Draft up to `max_k` sampled tokens with the exact distributions they
    /// were drawn from. Each `q` is supported on at most 16 tokens, which
    /// `p.verify(&q, d, rng)` handles losslessly like any other proposal.
    #[allow(clippy::too_many_arguments, reason = "borrows target weights and sampler state without copying")]
    pub(in crate::inkling) fn propose_sampled(
        &self,
        anchor: u32,
        max_k: usize,
        nb_override: usize,
        conf_ths: [f32; 3],
        target_embed: &[u8],
        target_embed_off: usize,
        target_tok_norm: &[f32],
        target_unembed: &Exl3W,
        softcap: f32,
        sampler: &Sampler,
        penalties: &Penalties,
        recent: &[u32],
        rng: &mut Rng,
        scratch: &mut SamplerScratch,
        up: &mut Up,
        stream: &CudaStream,
    ) -> Result<(Vec<u32>, Vec<SampleDist>)> {
        let k = max_k.min(self.max_nb - 1);
        if k == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let target = TargetEmbed { table: target_embed, off: target_embed_off, norm: target_tok_norm };
        let cands = self.candidates(anchor, k, nb_override, &target, target_unembed, up, stream)?;

        let repeat_on = penalties.repeat > 0.0 && (penalties.repeat - 1.0).abs() > f32::EPSILON;
        let use_pen = penalties.last_n != 0
            && (repeat_on || penalties.frequency != 0.0 || penalties.presence != 0.0);
        let mut hist: Vec<u32> = if use_pen {
            recent[recent.len().saturating_sub(penalties.last_n)..].to_vec()
        } else {
            Vec::new()
        };
        // `distribution_from_candidates` requires a positive temperature.
        let greedy = !sampler.temperature.is_finite() || sampler.temperature <= 0.0;

        let mut prev = anchor;
        let mut drafts = Vec::with_capacity(k);
        let mut proposals = Vec::with_capacity(k);
        let mut scores = [0f32; TOP_K];
        for r in 0..k {
            self.score_row(&cands, r, prev, softcap, &mut scores)?;
            let ids = &cands.ids[r * TOP_K..(r + 1) * TOP_K];
            if use_pen {
                penalize(&mut scores, ids, &hist, penalties);
            }
            let q = if greedy {
                SampleDist::one_hot(ids[best_of(&scores).0])
            } else {
                sampler.distribution_from_candidates(ids, &scores, scratch)
            };
            // The gate depends only on `q`, never on `rng`, so it cannot bias
            // the accepted distribution.
            let step_th = conf_ths[r.min(2)];
            if step_th > 0.0 && q.max_prob() < f64::from(step_th) {
                break;
            }
            prev = q.sample(rng);
            drafts.push(prev);
            proposals.push(q);
            if use_pen {
                hist.push(prev);
            }
        }
        Ok((drafts, proposals))
    }
}
