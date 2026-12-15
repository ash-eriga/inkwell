use super::{Engine, Result, GroupOut, Error, victim_count, k, MTP_KV_POS, draft_node, head_logits, finish_node, draft_chain, RowMarks, sys, profile, ALPHA, undo, fold, set_res_in, push_cell_impl, CellInput};

/// One verify group at the session's next position: draft, verify in one
/// batched pass, accept the longest verified prefix, restore and fold.
///
/// # Errors
/// Any kernel failure.
pub fn group(e: &mut Engine, t0: u32) -> Result<GroupOut> {
    group_bounded(e, t0, usize::MAX)
}

pub(crate) fn group_bounded(e: &mut Engine, t0: u32, max_drafts: usize) -> Result<GroupOut> {
    group_impl(e, t0, max_drafts, None)
}

pub(crate) struct Sampling<'a> {
    pub sampler: &'a inkwell_sampler::Sampler,
    pub penalties: &'a inkwell_sampler::Penalties,
    pub rng: &'a mut inkwell_sampler::Rng,
    pub scratch: &'a mut inkwell_sampler::SamplerScratch,
    pub recent: &'a [u32],
}

pub(super) fn read_sample_logits(e: &mut Engine, src: &inkwell_cuda::DeviceSlice, n: usize) -> Result<Vec<f32>> {
    e.copy_to_host(src, n * 4)
}

fn after_anchor(
    (base, head, len): (usize, usize, usize), pos: usize, cap: usize,
) -> ((usize, usize, usize), usize) {
    if len == cap {
        ((base + 1, (head + 1) % cap, cap), 1)
    } else {
        ((if len == 0 { pos } else { base }, head, len + 1), 0)
    }
}

#[allow(clippy::too_many_lines)]
pub(crate) fn group_impl(e: &mut Engine, t0: u32, max_drafts: usize, mut sampling: Option<Sampling<'_>>) -> Result<GroupOut> {
    let pos = e.sess.tokens.len();
    crate::qwen4::check_context(e.plan.ctx_cap, pos, 1)?;
    let kd = if sampling.is_some() && e.force_reject { 0 } else {
        e.drafts.min(max_drafts).min(e.plan.ctx_cap - pos - 1)
    };
    if e.reclaim_mtp && kd > 0 {
        return Err(Error::Invalid("MTP bank was reclaimed at engine startup".to_owned()));
    }
    let mut proposals = Vec::new();
    let mut drafts: Vec<u32> = Vec::with_capacity(kd);
    let original = (e.sess.mtp_base, e.sess.mtp_head, e.sess.mtp_len);
    let victims = victim_count(original.2, kd);
    let (anchored, skip_victims) = after_anchor(original, pos, MTP_KV_POS);
    let backup = e.scratch.all("m_victims");
    let cell = crate::qwen4::state::MTP_CELL;
    if kd > 0 {
        for j in skip_victims..victims {
            let slot = (original.1 + j) % MTP_KV_POS;
            k::conv_copy(&backup.range(j * cell, cell), &e.plan.mtp_kv.range(slot * cell, cell),
                cell / 4, &e.gpu.streams.compute)?;
        }
        if let Some(s) = sampling.as_mut() {
            let mut recent = s.recent[s.recent.len().saturating_sub(s.penalties.last_n)..].to_vec();
            let mut tok = t0;
            for j in 0..kd {
                draft_node(e, tok, pos + j)?;
                let (plane, n) = head_logits(e)?;
                finish_node(e)?;
                let mut logits = read_sample_logits(e, &plane, n)?;
                e.chain_ring.reset();
                inkwell_sampler::apply_penalties(&mut logits, &recent, s.penalties);
                let q = s.sampler.distribution(&logits, s.scratch);
                tok = q.sample(s.rng);
                proposals.push(q);
                drafts.push(tok);
                recent.push(tok);
            }
        } else {
            draft_chain(e, t0, pos, kd, &mut drafts)?;
        }
    }
    let mut rows_tokens = vec![t0];
    rows_tokens.extend_from_slice(&drafts);
    let rows = rows_tokens.len();
    let mut marks = RowMarks::new(rows);
    step_forward_marked(e, &rows_tokens, pos, &mut marks)?;
    let (hits, a, next) = if let Some(s) = sampling {
        let n = e.scratch.width("logits");
        let plane = e.scratch.all("logits");
        let mut logits = read_sample_logits(e, &plane, rows * n)?;
        e.chain_ring.reset();
        let mut recent = s.recent[s.recent.len().saturating_sub(s.penalties.last_n)..].to_vec();
        let mut accepted = 0;
        let mut next = 0;
        for (j, row) in logits.chunks_exact_mut(n).enumerate() {
            inkwell_sampler::apply_penalties(row, &recent, s.penalties);
            let p = s.sampler.distribution(row, s.scratch);
            if j == kd { next = p.sample(s.rng); break; }
            match p.verify(&proposals[j], drafts[j], s.rng) {
                Ok(()) => { accepted += 1; recent.push(drafts[j]); }
                Err(token) => { next = token; break; }
            }
        }
        (accepted, accepted, next)
    } else {
        // verdicts: the trunk's own argmax per row, in one batched readback —
        // this sync is the group's single full-stream drain, and it retires
        // every chain_ring transfer staged by the draft chain before the rewind.
        let vb = e.chain_ring.alloc(rows * 4)?;
        sys::memcpy_async(
            vb.ptr().cast(), e.scratch.all("argmax").as_const_ptr().cast(), rows * 4,
            sys::MEMCPY_D2H, e.gpu.streams.compute.raw(),
        )?;
        e.gpu.streams.compute.synchronize()?;
        let verdict: Vec<u32> = vb.as_slice()[..rows * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        e.chain_ring.reset();
        let mut hits = 0usize;
        while hits < kd && verdict[hits] == drafts[hits] {
            hits += 1;
        }
        let accepted = if e.force_reject { 0 } else { hits };
        (hits, accepted, verdict[accepted])
    };
    profile::count("groups", 1);
    profile::count("drafts_proposed", kd as u64);
    profile::count("tokens_emitted", (a + 1) as u64);
    for (j, name) in ALPHA.iter().enumerate().take(kd) {
        // alpha_j = P(the trunk reproduces draft j); the denominator is
        // `groups` (the chain always proposes all kd drafts), so the dump's
        // alpha_j = hits_j / groups.
        profile::count(name, 0);
        if j < hits {
            profile::count(name, 1);
        }
    }
    if a + 1 < rows {
        undo(e, a, &marks)?;
    }
    fold(e, a)?;
    e.sess.tokens.extend_from_slice(&rows_tokens[..=a]);
    if kd > 0 {
        // Link zero already used the trunk residual. Later links write
        // distinct cells, so rewind around it rather than rebuilding it.
        for j in skip_victims..victims {
            let slot = (original.1 + j) % MTP_KV_POS;
            k::conv_copy(&e.plan.mtp_kv.range(slot * cell, cell), &backup.range(j * cell, cell),
                cell / 4, &e.gpu.streams.compute)?;
        }
        (e.sess.mtp_base, e.sess.mtp_head, e.sess.mtp_len) = anchored;
        for (j, d) in drafts[..a].iter().enumerate() {
            let res = e.scratch.row("res", j);
            set_res_in(e, &res)?;
            push_cell_impl(e, *d, pos + 1 + j, CellInput::Chain)?;
        }
    }
    let res = e.scratch.row("res", a);
    set_res_in(e, &res)?;
    let mut emitted = vec![t0];
    emitted.extend_from_slice(&drafts[..a]);
    Ok(GroupOut {
        emitted,
        next,
    })
}

#[test]
fn retained_anchor_matches_replay() {
    use std::collections::VecDeque;
    const CAP: usize = 8;
    const POS: usize = 100;
    for head in 0..CAP {
        for len in 0..=CAP {
            for kd in 1..=4 {
                for accepted in 0..=kd {
                    let original = (POS - len, head, len);
                    let mut cells = [0; CAP];
                    for j in 0..len {
                        cells[(head + j) % CAP] = j + 1;
                    }
                    let before = cells;
                    let mut index = (head + len) % CAP;
                    for j in 0..kd {
                        cells[index] = if j == 0 { 100 } else { 200 + j };
                        index = (index + 1) % CAP;
                    }
                    let ((mut base, mut first, mut live), skip) = after_anchor(original, POS, CAP);
                    for j in skip..(len + kd).saturating_sub(CAP) {
                        let slot = (head + j) % CAP;
                        cells[slot] = before[slot];
                    }
                    for j in 0..accepted {
                        if live == CAP {
                            first = (first + 1) % CAP;
                            base += 1;
                            live -= 1;
                        }
                        cells[(first + live) % CAP] = 101 + j;
                        live += 1;
                    }
                    let mut expected: VecDeque<_> = (1..=len).collect();
                    expected.extend(100..=100 + accepted);
                    while expected.len() > CAP { expected.pop_front(); }
                    assert_eq!(base + live, POS + accepted + 1);
                    assert_eq!(live, expected.len());
                    assert!((0..live).map(|j| cells[(first + j) % CAP]).eq(expected));
                }
            }
        }
    }
}

/// The verify batch's pass (layers + head) with row marks collected.
pub(super) fn step_forward_marked(
    e: &mut Engine,
    tokens: &[u32],
    pos0: usize,
    marks: &mut RowMarks,
) -> Result<()> {
    e.pass_marked(tokens, pos0, marks, true)
}

/// Run a sampled group with a bounded emitted prefix.
///
/// # Errors
/// Returns any model or CUDA error.
pub fn group_sampled(
    engine: &mut Engine, seed: u32, max_emit: usize, sampler: &inkwell_sampler::Sampler,
    rng: &mut inkwell_sampler::Rng, scratch: &mut inkwell_sampler::SamplerScratch, recent: &[u32],
) -> Result<GroupOut> {
    let penalties = inkwell_sampler::Penalties { repeat: 1.0, frequency: 0.0, presence: 0.0, last_n: 0 };
    group_impl(engine, seed, max_emit.saturating_sub(1), Some(Sampling { sampler, penalties: &penalties, rng, scratch, recent }))
}
