//! Full-distribution speculative drafting for sampled decoding.
//!
//! Draws each draft token `d ~ q` from the drafter's own `SampleDist` (using
//! the same `Sampler` and penalties as verification) so `p.verify(&q, d, rng)`
//! accepts with `min(1, p(d) / q(d))` while remaining mathematically lossless.

use inkwell_core::Result;
use inkwell_cuda::{inkling as ink, sys, CudaStream, PinnedRing};
use inkwell_sampler::{apply_penalties, Penalties, Rng, SampleDist, Sampler, SamplerScratch};

use super::super::weights::{Exl3W, Up};
use super::load::MtpDrafter;
use super::VOCAB;

impl MtpDrafter {
    /// Draft up to `max_k` sampled tokens and their exact proposal
    /// distributions `q_i` for lossless Leviathan/Chen speculative sampling.
    #[expect(clippy::too_many_arguments, reason = "borrows target weights, sampler, and pinned rings without copying")]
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
        down: &mut PinnedRing,
        stream: &CudaStream,
    ) -> Result<(Vec<u32>, Vec<SampleDist>)> {
        let k = max_k.min(self.max_nb - 1);
        if k == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let nb = nb_override.clamp(k + 1, self.max_nb);
        self.run_body(anchor, nb, target_embed, target_embed_off, target_tok_norm, up, stream)?;

        let repeat_on = penalties.repeat > 0.0 && (penalties.repeat - 1.0).abs() > f32::EPSILON;
        let use_pen = penalties.last_n != 0
            && (repeat_on || penalties.frequency != 0.0 || penalties.presence != 0.0);
        let mut hist: Vec<u32> = if use_pen {
            recent[recent.len().saturating_sub(penalties.last_n)..].to_vec()
        } else {
            Vec::new()
        };
        let mut row_buf = if use_pen { Vec::with_capacity(VOCAB) } else { Vec::new() };

        let mut prev = anchor;
        let mut drafts = Vec::with_capacity(k);
        let mut proposals = Vec::with_capacity(k);
        for i in 1..=k {
            self.step_markov_logits(prev, i, target_unembed, up, stream)?;
            if softcap > 0.0 {
                ink::softcap(&self.m_logits, VOCAB, softcap, stream)?;
            }
            let nbytes = VOCAB * 4;
            let pin = down.alloc(nbytes)?;
            sys::memcpy_async(
                pin.ptr().cast(),
                self.m_logits.as_const_ptr().cast(),
                nbytes,
                sys::MEMCPY_D2H,
                stream.raw(),
            )?;
            stream.synchronize()?;

            let q = {
                let raw = &pin.as_slice()[..nbytes];
                // SAFETY: pinned CUDA host allocations are >= 256-byte aligned and
                // every 4-byte pattern produced by the kernel is a valid f32.
                let (pre, aligned, suf) = unsafe { raw.align_to::<f32>() };
                let fast = cfg!(target_endian = "little") && pre.is_empty() && suf.is_empty();
                if use_pen {
                    row_buf.clear();
                    if fast {
                        row_buf.extend_from_slice(aligned);
                    } else {
                        row_buf.extend(raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)));
                    }
                    apply_penalties(&mut row_buf, &hist, penalties);
                    sampler.distribution(&row_buf, scratch)
                } else if fast {
                    sampler.distribution(aligned, scratch)
                } else {
                    row_buf.clear();
                    row_buf.extend(raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)));
                    sampler.distribution(&row_buf, scratch)
                }
            };
            down.reset();

            // Deterministic pre-draw gate depends only on `q` (never on `rng`),
            // preserving exactness of `p.verify(&q, d, rng)`.
            let step_th = conf_ths[(i - 1).min(2)];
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
        up.ring.reset();
        Ok((drafts, proposals))
    }
}
