use super::super::Engine;
use super::{sys, Result};

pub(crate) struct Sampling<'a> {
    pub sampler: &'a inkwell_sampler::Sampler,
    pub penalties: &'a inkwell_sampler::Penalties,
    pub rng: &'a mut inkwell_sampler::Rng,
    pub scratch: &'a mut inkwell_sampler::SamplerScratch,
    pub recent: &'a [u32],
}

pub(crate) fn penalty_history(s: &Sampling<'_>) -> Option<Vec<u32>> {
    let p = s.penalties;
    let repeat_on = p.repeat > 0.0 && (p.repeat - 1.0).abs() > f32::EPSILON;
    (p.last_n != 0 && (repeat_on || p.frequency != 0.0 || p.presence != 0.0))
        .then(|| s.recent[s.recent.len().saturating_sub(p.last_n)..].to_vec())
}


pub(super) fn decode_row(bytes: &[u8], row: &mut Vec<f32>) {
    row.clear();
    row.extend(bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)));
}

pub(super) fn sample_row(
    s: &mut Sampling<'_>, bytes: &[u8], scratch: &mut Vec<f32>, history: Option<&[u32]>,
) -> inkwell_sampler::SampleDist {
    if history.is_none() && cfg!(target_endian = "little") {
        // SAFETY: every initialized four-byte pattern is a valid f32.
        let (prefix, row, suffix) = unsafe { bytes.align_to::<f32>() };
        if prefix.is_empty() && suffix.is_empty() {
            return s.sampler.distribution(row, s.scratch);
        }
    }
    decode_row(bytes, scratch);
    if let Some(recent) = history {
        inkwell_sampler::apply_penalties(scratch, recent, s.penalties);
    }
    s.sampler.distribution(scratch, s.scratch)
}

pub(crate) fn can_gpu_topk(sampler: &inkwell_sampler::Sampler, vocab: usize) -> bool {
    cfg!(not(feature = "host-glue"))
        && sampler.top_k >= 1
        && sampler.top_k <= 64
        && sampler.top_k < vocab
        && sampler.temperature.is_finite()
        && sampler.temperature > 0.0
}

pub(super) fn read_topk_candidates(
    e: &mut Engine,
    plane: &inkwell_cuda::DeviceSlice,
    vocab: usize,
    rows: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<f32>, usize)> {
    let per_row = crate::qwen4::glue::topk_blocks(vocab) * k;
    let total = rows * per_row;
    let half = total * 4;
    let t_head = e.scratch.all("t_head");
    let out_id = t_head.range(0, half);
    let out_val = t_head.range(half, half);
    crate::qwen4::glue::topk_rows(plane, &out_id, &out_val, vocab, rows, k, &e.gpu.streams.compute)?;
    let block = e.chain_ring.alloc(half * 2)?;
    sys::memcpy_async(
        block.ptr().cast(),
        t_head.as_const_ptr().cast(),
        half * 2,
        sys::MEMCPY_D2H,
        e.gpu.streams.compute.raw(),
    )?;
    e.gpu.streams.compute.synchronize()?;
    let raw = &block.as_slice()[..half * 2];
    let ids: Vec<u32> = raw[..half]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let vals: Vec<f32> = raw[half..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    e.chain_ring.reset();
    Ok((ids, vals, per_row))
}

pub(super) fn verify_topk(
    s: &mut Sampling<'_>,
    ids: &[u32],
    vals: &[f32],
    per_row: usize,
    proposals: &[inkwell_sampler::SampleDist],
    drafts: &[u32],
    block_verify: bool,
) -> (usize, u32) {
    if block_verify {
        let sampler = s.sampler;
        let scratch = &mut *s.scratch;
        return inkwell_sampler::verify_block_with(
            drafts,
            proposals,
            |j| {
                let at = j * per_row;
                sampler.distribution_from_candidates(
                    &ids[at..at + per_row],
                    &vals[at..at + per_row],
                    scratch,
                )
            },
            s.rng,
        );
    }
    for j in 0..=drafts.len() {
        let at = j * per_row;
        let p = s.sampler.distribution_from_candidates(
            &ids[at..at + per_row],
            &vals[at..at + per_row],
            s.scratch,
        );
        if j == drafts.len() {
            return (j, p.sample(s.rng));
        }
        if let Err(token) = p.verify(&proposals[j], drafts[j], s.rng) {
            return (j, token);
        }
    }
    unreachable!("verify readback includes a bonus row")
}

pub(super) fn verify_rows(
    s: &mut Sampling<'_>,
    bytes: &[u8],
    row_bytes: usize,
    scratch: &mut Vec<f32>,
    recent: &mut Option<Vec<u32>>,
    proposals: &[inkwell_sampler::SampleDist],
    drafts: &[u32],
    block_verify: bool,
) -> (usize, u32) {
    if block_verify {
        let base_len = recent.as_ref().map_or(0, Vec::len);
        let sampler = s.sampler;
        let penalties = s.penalties;
        let samp_scratch = &mut *s.scratch;
        return inkwell_sampler::verify_block_with(
            drafts,
            proposals,
            |j| {
                let row = &bytes[j * row_bytes..(j + 1) * row_bytes];
                if let Some(hist) = recent.as_mut() {
                    while hist.len() < base_len + j {
                        hist.push(drafts[hist.len() - base_len]);
                    }
                    scratch.clear();
                    scratch.extend(row.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)));
                    inkwell_sampler::apply_penalties(scratch, hist, penalties);
                    sampler.distribution(scratch, samp_scratch)
                } else if cfg!(target_endian = "little") {
                    // SAFETY: every initialized four-byte pattern is a valid f32.
                    let (prefix, vals, suffix) = unsafe { row.align_to::<f32>() };
                    if prefix.is_empty() && suffix.is_empty() {
                        sampler.distribution(vals, samp_scratch)
                    } else {
                        scratch.clear();
                        scratch.extend(row.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)));
                        sampler.distribution(scratch, samp_scratch)
                    }
                } else {
                    scratch.clear();
                    scratch.extend(row.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)));
                    sampler.distribution(scratch, samp_scratch)
                }
            },
            s.rng,
        );
    }
    for (j, row) in bytes.chunks_exact(row_bytes).enumerate() {
        let p = sample_row(s, row, scratch, recent.as_deref());
        if j == drafts.len() { return (j, p.sample(s.rng)); }
        match p.verify(&proposals[j], drafts[j], s.rng) {
            Ok(()) => { if let Some(recent) = recent { recent.push(drafts[j]); } }
            Err(token) => return (j, token),
        }
    }
    unreachable!("verify readback includes a bonus row")
}
