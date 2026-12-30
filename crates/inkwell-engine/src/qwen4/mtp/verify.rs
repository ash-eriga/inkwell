use std::time::Instant;

use super::adaptive::Observation;
use super::{Engine, Result, GroupOut, Error, victim_count, k, MTP_KV_POS, draft_node, HeadOut, draft_chain, draft_vocab_rows, RowMarks, sys, profile, ALPHA, undo, defer_fold, set_res_in, push_cell_impl, CellInput};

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

fn penalty_history(s: &Sampling<'_>) -> Option<Vec<u32>> {
    let p = s.penalties;
    let repeat_on = p.repeat > 0.0 && (p.repeat - 1.0).abs() > f32::EPSILON;
    (p.last_n != 0 && (repeat_on || p.frequency != 0.0 || p.presence != 0.0))
        .then(|| s.recent[s.recent.len().saturating_sub(p.last_n)..].to_vec())
}

fn sample_row(
    s: &mut Sampling<'_>, bytes: &[u8], scratch: &mut Vec<f32>, history: Option<&[u32]>,
) -> inkwell_sampler::SampleDist {
    if history.is_none() && cfg!(target_endian = "little") {
        // SAFETY: every initialized four-byte pattern is a valid f32.
        let (prefix, row, suffix) = unsafe { bytes.align_to::<f32>() };
        if prefix.is_empty() && suffix.is_empty() {
            return s.sampler.distribution(row, s.scratch);
        }
    }
    scratch.clear();
    scratch.extend(bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)));
    if let Some(recent) = history {
        inkwell_sampler::apply_penalties(scratch, recent, s.penalties);
    }
    s.sampler.distribution(scratch, s.scratch)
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

fn can_gpu_topk(sampler: &inkwell_sampler::Sampler, vocab: usize) -> bool {
    cfg!(not(feature = "host-glue"))
        && sampler.top_k >= 1
        && sampler.top_k <= 64
        && sampler.top_k < vocab
        && sampler.temperature.is_finite()
        && sampler.temperature > 0.0
}

fn read_topk_candidates(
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

#[allow(clippy::too_many_lines)]
pub(crate) fn group_impl(e: &mut Engine, t0: u32, max_drafts: usize, mut sampling: Option<Sampling<'_>>) -> Result<GroupOut> {
    let started = Instant::now();
    let pos = e.sess.tokens.len();
    crate::qwen4::check_context(e.plan.ctx_cap, pos, 1)?;
    let sampled = sampling.is_some();
    let cap = e.drafts.min(max_drafts).min(e.plan.ctx_cap - pos - 1);
    let use_dfly = e.dfly2.is_some();
    let mut kd = if sampled && e.force_reject {
        0
    } else if use_dfly {
        // DFly2's 8-slot trunk pass is fixed-cost and its correction cost is
        // per slot; live sweeps of depths 1..4 peak at 3 on this target (the
        // fourth verify row costs more than its acceptance returns).
        cap.min(crate::qwen4::dfly2::MAX_DRAFTS)
    } else {
        e.mtp_adaptive.as_ref().map_or(cap, |policy| policy.choose(cap))
    };
    if use_dfly && !e.dfly2.as_ref().is_some_and(|d| d.tap_ready) {
        kd = 0;
    }
    if e.reclaim_mtp && kd > 0 && !use_dfly {
        return Err(Error::Invalid("MTP bank was reclaimed at engine startup".to_owned()));
    }
    let native = !use_dfly;
    let mut proposals = Vec::new();
    let mut drafts: Vec<u32> = Vec::with_capacity(kd);
    let original = (e.sess.mtp_base, e.sess.mtp_head, e.sess.mtp_len);
    let victims = victim_count(original.2, kd);
    let (anchored, skip_victims) = after_anchor(original, pos, MTP_KV_POS);
    let backup = e.scratch.all("m_victims");
    let cell = crate::qwen4::state::MTP_CELL;
    if native && kd > 0 {
        crate::qwen4::ple::prefetch_token(&e.w, &e.plan, &e.sess.tokens, &[], t0);
        for j in skip_victims..victims {
            let slot = (original.1 + j) % MTP_KV_POS;
            k::conv_copy(&backup.range(j * cell, cell), &e.plan.mtp_kv.range(slot * cell, cell),
                cell / 4, &e.gpu.streams.compute)?;
        }
        if let Some(s) = sampling.as_mut() {
            let mut recent = penalty_history(s);
            let mut tok = t0;
            let mut ple_prefix = Vec::with_capacity(kd + 1);
            ple_prefix.push(t0);
            let draft_n = e.plan.draft_head.as_ref().map_or_else(
                || draft_vocab_rows(e.w.config.vocab as usize),
                |h| h.n,
            );
            for j in 0..kd {
                let use_topk = recent.is_none() && can_gpu_topk(s.sampler, draft_n);
                let out_mode = if use_topk {
                    HeadOut::TopK(s.sampler.top_k)
                } else {
                    HeadOut::Logits
                };
                let (plane, n) = draft_node(e, tok, pos + j, out_mode)?;
                let q = if use_topk {
                    let per_row = crate::qwen4::glue::topk_blocks(n) * s.sampler.top_k;
                    let half = per_row * 4;
                    let t_head = e.scratch.all("t_head");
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
                    s.sampler.distribution_from_candidates(&ids, &vals, s.scratch)
                } else {
                    let q = e.with_host_logits(&plane, n * 4, |bytes, scratch| {
                        sample_row(s, bytes, scratch, recent.as_deref())
                    })?;
                    e.chain_ring.reset();
                    q
                };
                tok = q.sample(s.rng);
                crate::qwen4::ple::prefetch_token(&e.w, &e.plan, &e.sess.tokens, &ple_prefix, tok);
                ple_prefix.push(tok);
                let stop = e.min_draft_prob > 0.0 && q.prob(tok) < e.min_draft_prob;
                proposals.push(q);
                drafts.push(tok);
                // Keep the triggering token in verification; only its successors are optional.
                if stop { break; }
                if let Some(recent) = &mut recent { recent.push(tok); }
            }
        } else {
            draft_chain(e, t0, pos, kd, &mut drafts)?;
        }
    } else if use_dfly && kd > 0 {
        crate::qwen4::dfly2::draft_forward(
            e.dfly2.as_mut().expect("dfly2 drafter"), &e.w, &e.scratch, &e.plan,
            &mut e.ring, &e.gpu.streams.compute, &e.sess.tokens, t0, pos, kd,
            // The DFly2 trunk already paid for every slot, so a low-probability
            // early stop only drops useful verify rows.
            0.0, sampling.as_mut(), &mut proposals, &mut drafts,
        )?;
    }
    let mut rows_tokens = vec![t0];
    rows_tokens.extend_from_slice(&drafts);
    let actual_kd = drafts.len();
    let rows = rows_tokens.len();
    let mut marks = RowMarks::new(rows);
    let head_mode = if sampling.is_some() { crate::qwen4::step::HeadMode::Logits }
        else { crate::qwen4::step::HeadMode::Argmax };
    if use_dfly {
        e.plan.dfly_capture_abs = None;
        e.plan.dfly_capture_all = true;
        e.plan.dfly_sel_mask.set(0);
        e.plan.dfly_compact.reset();
    }
    e.pass_marked_async(&rows_tokens, pos, &mut marks, head_mode)?;
    if use_dfly {
        e.plan.dfly_capture_all = false;
    }
    let (hits, a, next) = if let Some(mut s) = sampling {
        let n = e.scratch.width("logits");
        let plane = e.scratch.all("logits");
        let mut recent = penalty_history(&s);
        let (accepted, next) = if recent.is_none() && can_gpu_topk(s.sampler, n) {
            let (ids, vals, per_row) = read_topk_candidates(e, &plane, n, rows, s.sampler.top_k)?;
            let mut out = None;
            for j in 0..rows {
                let at = j * per_row;
                let p = s.sampler.distribution_from_candidates(
                    &ids[at..at + per_row],
                    &vals[at..at + per_row],
                    s.scratch,
                );
                if j == drafts.len() {
                    out = Some((j, p.sample(s.rng)));
                    break;
                }
                if let Err(token) = p.verify(&proposals[j], drafts[j], s.rng) {
                    out = Some((j, token));
                    break;
                }
            }
            out.expect("verify readback includes a bonus row")
        } else {
            let res = e.with_host_logits(&plane, rows * n * 4, |bytes, scratch| {
                verify_rows(&mut s, bytes, n * 4, scratch, &mut recent, &proposals, &drafts)
            })?;
            e.chain_ring.reset();
            res
        };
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
        while hits < actual_kd && verdict[hits] == drafts[hits] {
            hits += 1;
        }
        let accepted = if e.force_reject { 0 } else { hits };
        (hits, accepted, verdict[accepted])
    };
    if let Some(d) = e.dfly2.as_mut() {
        crate::qwen4::dfly2::capture_tap(
            d, &e.plan, &e.scratch, &e.gpu.streams.compute, pos + a, a, a, a,
        )?;
    }
    profile::count("groups", 1);
    profile::count("drafts_proposed", actual_kd as u64);
    profile::count("tokens_emitted", (a + 1) as u64);
    for (j, name) in ALPHA.iter().enumerate().take(kd) {
        // alpha_j = P(the trunk reproduces draft j); the denominator is
        // `groups` (including groups that stop before draft j), so the dump's
        // alpha_j = hits_j / groups.
        profile::count(name, 0);
        if j < hits {
            profile::count(name, 1);
        }
    }
    e.prefetch_embed(next);
    if a + 1 < rows {
        undo(e, a, &marks)?;
    }
    defer_fold(e, a);
    e.sess.tokens.extend_from_slice(&rows_tokens[..=a]);
    if native && actual_kd > 0 {
        // Link zero already used the trunk residual. Later links write
        // distinct cells, so rewind around it rather than rebuilding it.
        for j in skip_victims..victim_count(original.2, actual_kd) {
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
    if native {
        let res = e.scratch.row("res", a);
        set_res_in(e, &res)?;
    }
    let mut emitted = vec![t0];
    emitted.extend_from_slice(&drafts[..a]);
    if kd > 0 {
        if let Some(policy) = e.mtp_adaptive.as_mut() {
            policy.observe(Observation {
                drafts: actual_kd,
                accepted: a,
                fills: e.group_fills.load(std::sync::atomic::Ordering::Relaxed),
                core_ms: started.elapsed().as_secs_f64() * 1000.0,
            });
        }
    }
    Ok(GroupOut {
        emitted,
        next,
    })
}

fn verify_rows(
    s: &mut Sampling<'_>, bytes: &[u8], row_bytes: usize, scratch: &mut Vec<f32>,
    recent: &mut Option<Vec<u32>>, proposals: &[inkwell_sampler::SampleDist], drafts: &[u32],
) -> (usize, u32) {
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

#[test]
fn readback_matches_owned_distributions_and_verdicts() {
    use inkwell_sampler::{Penalties, Rng, Sampler, SamplerScratch, apply_penalties};
    let sampler = Sampler { top_k: 20, top_p: 0.95, min_p: 0.05, temperature: 1.0 };
    let neutral = Penalties { repeat: 1.0, frequency: 0.0, presence: 0.0, last_n: 0 };
    let active = Penalties { repeat: 1.2, frequency: 0.1, presence: 0.2, last_n: 3 };
    let mut row = vec![-32.0_f32; 248_320];
    row[..3].copy_from_slice(&[4.0, 3.5, 3.0]);
    for (penalties, offset) in [(&neutral, 0), (&neutral, 1), (&active, 0)] {
        let mut staging = vec![0_u8; 1 + row.len() * 4];
        assert_eq!(staging.as_ptr().align_offset(4), 0);
        let bytes = &mut staging[offset..offset + row.len() * 4];
        for (dst, &value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(&row) {
            *dst = value.to_le_bytes();
        }
        let mut rng = Rng::new(2781);
        let mut oracle_rng = Rng::new(2781);
        let mut scratch = SamplerScratch::new(20);
        let mut oracle_scratch = SamplerScratch::new(20);
        let mut s = Sampling { sampler: &sampler, penalties, rng: &mut rng,
            scratch: &mut scratch, recent: &[0, 0, 2] };
        let mut host = Vec::new();
        let history = penalty_history(&s);
        let mut owned = row.clone();
        apply_penalties(&mut owned, s.recent, penalties);
        let oracle = sampler.distribution(&owned, &mut oracle_scratch);
        let first = sample_row(&mut s, bytes, &mut host, history.as_deref());
        let allocation = host.as_ptr();
        let again = sample_row(&mut s, bytes, &mut host, history.as_deref());
        assert_eq!(allocation, host.as_ptr());
        if offset == 0 && history.is_none() && cfg!(target_endian = "little") {
            assert_eq!(host.capacity(), 0);
        } else {
            assert_eq!(host.len(), row.len());
        }
        for token in 0..248_320 {
            assert_eq!(first.prob(token).to_bits(), oracle.prob(token).to_bits());
            assert_eq!(again.prob(token).to_bits(), oracle.prob(token).to_bits());
        }
        let token = first.sample(s.rng);
        assert_eq!(token, oracle.sample(&mut oracle_rng));
        let mut batch = bytes.to_vec();
        batch.extend_from_slice(bytes);
        let mut bonus = row.clone();
        let mut recent = s.recent.to_vec();
        recent.push(token);
        apply_penalties(&mut bonus, &recent, penalties);
        let expected = sampler.distribution(&bonus, &mut oracle_scratch).sample(&mut oracle_rng);
        assert_eq!(verify_rows(&mut s, &batch, bytes.len(), &mut host,
            &mut history.clone(), &[first], &[token]), (1, expected));
        let mut rejected = vec![-32.0; row.len()];
        rejected[7] = 10.0;
        let q = sampler.distribution(&rejected, &mut oracle_scratch);
        assert_eq!(oracle.verify(&q, 7, &mut oracle_rng).err().map(|next| (0, next)),
            Some(verify_rows(&mut s, bytes, bytes.len(), &mut host, &mut history.clone(), &[q], &[7])));
        assert_eq!(s.rng.uniform().to_bits(), oracle_rng.uniform().to_bits());
    }
}

#[test]
fn retained_anchor_matches_replay() {
    use std::collections::VecDeque;
    const CAP: usize = 8;
    const POS: usize = 100;
    for head in 0..CAP {
        for len in 0..=CAP {
            for kd in 1..=4 {
                for actual_kd in 1..=kd {
                    for accepted in 0..=actual_kd {
                        let original = (POS - len, head, len);
                        let mut cells = [0; CAP];
                        for j in 0..len {
                            cells[(head + j) % CAP] = j + 1;
                        }
                        let mut backup = [0; 4];
                        let ((mut base, mut first, mut live), skip) = after_anchor(original, POS, CAP);
                        for (j, entry) in backup.iter_mut().enumerate().take((len + kd).saturating_sub(CAP)).skip(skip) {
                            *entry = cells[(head + j) % CAP];
                        }
                        let mut index = (head + len) % CAP;
                        for j in 0..actual_kd {
                            cells[index] = if j == 0 { 100 } else { 200 + j };
                            index = (index + 1) % CAP;
                        }
                        for (j, entry) in backup.iter().enumerate().take((len + actual_kd).saturating_sub(CAP)).skip(skip) {
                            let slot = (head + j) % CAP;
                            cells[slot] = *entry;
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
