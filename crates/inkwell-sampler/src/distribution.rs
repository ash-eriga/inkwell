use super::Rng;
use super::simd::exp_fast;

/// Nonzero normalized mass, sorted by token ID.
#[derive(Debug, Clone)]
pub struct SampleDist(pub(super) Vec<(u32, f64)>);

impl SampleDist {
    /// All mass on one token: verification accepts exactly that token and
    /// replaces any other proposal with it.
    #[must_use]
    pub fn deterministic(token: u32) -> Self {
        Self::one_hot(token)
    }

    /// Deterministic one-hot proposal distribution placing mass `1.0` on `token`.
    /// Passing this to [`Self::verify`] yields exact lossless rejection sampling
    /// for greedy/n-gram drafts (accept with `p(token)`, else resample from
    /// normalized `max(0, p - 1_token)`).
    #[must_use]
    pub fn one_hot(token: u32) -> Self {
        Self(vec![(token, 1.0)])
    }

    /// Probability of a token, or zero outside the support.
    #[must_use]
    pub fn prob(&self, token: u32) -> f64 {
        self.0.binary_search_by_key(&token, |c| c.0).map_or(0.0, |i| self.0[i].1)
    }

    /// Peak probability mass across the distribution's support.
    #[must_use]
    pub fn max_prob(&self) -> f64 {
        self.0.iter().map(|c| c.1).fold(0.0_f64, f64::max)
    }

    /// Draw a token from this distribution.
    pub fn sample(&self, rng: &mut Rng) -> u32 {
        draw_mass(self.0.iter().copied(), 1.0, rng)
    }

    /// Accept the proposal with min(1, p/q), or draw from positive residual mass.
    ///
    /// # Errors
    /// The error value is the replacement token when the proposal is rejected.
    pub fn verify(&self, draft: &Self, token: u32, rng: &mut Rng) -> Result<(), u32> {
        let p = self.prob(token);
        let q = draft.prob(token);
        if q > 0.0 && (p >= q || f64::from(rng.uniform()) * q < p) {
            return Ok(());
        }
        let residual = || self.0.iter().map(|&(id, mass)| (id, (mass - draft.prob(id)).max(0.0)));
        let sum: f64 = residual().map(|c| c.1).sum();
        Err(if sum > 0.0 { draw_mass(residual(), sum, rng) } else { self.sample(rng) })
    }
}

/// Exact block verification (Sun et al., "Block Verification Accelerates
/// Speculative Decoding", Algorithm 2) over precomputed target distributions.
///
/// `targets` must have length `drafts.len() + 1` (the last entry is the bonus
/// distribution after all drafts) and `proposals` must have length
/// `drafts.len()`. Returns `(accepted, token)` with `accepted <= drafts.len()`.
///
/// # Panics
/// If `targets.len() <= drafts.len()` or `proposals.len() < drafts.len()`.
#[must_use]
pub fn verify_block(
    targets: &[SampleDist],
    proposals: &[SampleDist],
    drafts: &[u32],
    rng: &mut Rng,
) -> (usize, u32) {
    assert!(
        targets.len() > drafts.len(),
        "verify_block requires a bonus target distribution after all drafts"
    );
    verify_block_with(
        drafts,
        proposals,
        |j| targets[j].clone(),
        rng,
    )
}

/// Exact block verification with lazy target-distribution materialization.
///
/// `drafts[0..k]` must be drawn sequentially from `proposals[0..k]`, and
/// `target_at(j)` returns the target distribution at prefix `drafts[0..j]`
/// (with `target_at(k)` as the bonus distribution after all `k` drafts).
/// Calls `target_at` strictly in ascending order `j = 0, 1, ...`, stopping
/// early once the cumulative capped ratio reaches zero and skipping the bonus
/// row whenever the full block is rejected.
///
/// # Panics
/// If `proposals.len() < drafts.len()`.
pub fn verify_block_with(
    drafts: &[u32],
    proposals: &[SampleDist],
    mut target_at: impl FnMut(usize) -> SampleDist,
    rng: &mut Rng,
) -> (usize, u32) {
    assert!(
        proposals.len() >= drafts.len(),
        "verify_block_with requires at least one proposal distribution per draft"
    );
    let mut c = Vec::with_capacity(drafts.len() + 1);
    c.push(1.0_f64);
    let mut targets = Vec::with_capacity(drafts.len());
    let mut active_k = drafts.len();

    for (j, &tok) in drafts.iter().enumerate() {
        let q = proposals[j].prob(tok);
        if q <= 0.0 {
            // Draft token has zero proposal mass; reject before this position.
            active_k = j;
            break;
        }
        let p_dist = target_at(j);
        let p = p_dist.prob(tok);
        let prev = c[j];
        let next = if prev == 0.0 || p == 0.0 {
            0.0
        } else if prev * p >= q {
            1.0
        } else {
            (prev * p) / q
        };
        targets.push(p_dist);
        c.push(next);
        if next == 0.0 {
            // All longer prefixes have c == 0 and cannot be accepted.
            break;
        }
    }

    if active_k == 0 {
        let p0 = if targets.is_empty() { target_at(0) } else { targets.swap_remove(0) };
        return (0, p0.sample(rng));
    }

    if targets.len() == active_k {
        let c_last = c[active_k];
        if c_last > 0.0 && (c_last >= 1.0 || f64::from(rng.uniform()) < c_last) {
            return (active_k, target_at(active_k).sample(rng));
        }
    }

    for i in (1..=targets.len()).rev() {
        let prev_c = c[i - 1];
        if prev_c == 0.0 {
            continue;
        }
        let p_dist = &targets[i - 1];
        let q_dist = &proposals[i - 1];
        let (p_plus, q_minus) = residual_sums(p_dist, q_dist, prev_c);
        if i == 1 {
            // c[0] == 1 so p_plus == q_minus in exact arithmetic; always stop here.
            let tok = if p_plus > 0.0 {
                draw_residual(p_dist, q_dist, prev_c, p_plus, rng)
            } else {
                p_dist.sample(rng)
            };
            return (0, tok);
        }
        if p_plus > 0.0 && (q_minus <= 0.0 || f64::from(rng.uniform()) * q_minus < p_plus) {
            return (i - 1, draw_residual(p_dist, q_dist, prev_c, p_plus, rng));
        }
    }

    unreachable!("i == 1 has c[0] == 1 and always terminates")
}

/// Compute `sum (scale * p - q)_+` and `sum (q - scale * p)_+` over two sorted supports.
pub(super) fn residual_sums(target: &SampleDist, proposal: &SampleDist, scale: f64) -> (f64, f64) {
    let mut ti = 0;
    let mut qi = 0;
    let mut p_plus = 0.0_f64;
    let mut q_minus = 0.0_f64;
    while ti < target.0.len() && qi < proposal.0.len() {
        let (pid, pm) = target.0[ti];
        let (qid, qm) = proposal.0[qi];
        match pid.cmp(&qid) {
            std::cmp::Ordering::Less => {
                p_plus += scale * pm;
                ti += 1;
            }
            std::cmp::Ordering::Greater => {
                q_minus += qm;
                qi += 1;
            }
            std::cmp::Ordering::Equal => {
                let diff = scale * pm - qm;
                if diff > 0.0 {
                    p_plus += diff;
                } else if diff < 0.0 {
                    q_minus -= diff;
                }
                ti += 1;
                qi += 1;
            }
        }
    }
    for &(_, pm) in &target.0[ti..] {
        p_plus += scale * pm;
    }
    for &(_, qm) in &proposal.0[qi..] {
        q_minus += qm;
    }
    (p_plus, q_minus)
}

/// Sample proportionally to `(scale * p(y) - q(y))_+` given precomputed `p_plus`.
fn draw_residual(
    target: &SampleDist,
    proposal: &SampleDist,
    scale: f64,
    p_plus: f64,
    rng: &mut Rng,
) -> u32 {
    let mut threshold = f64::from(rng.uniform()) * p_plus;
    let mut ti = 0;
    let mut qi = 0;
    let mut last = 0;
    while ti < target.0.len() {
        let (pid, pm) = target.0[ti];
        while qi < proposal.0.len() && proposal.0[qi].0 < pid {
            qi += 1;
        }
        let qm = if qi < proposal.0.len() && proposal.0[qi].0 == pid {
            qi += 1;
            proposal.0[qi - 1].1
        } else {
            0.0
        };
        let weight = scale * pm - qm;
        if weight > 0.0 {
            last = pid;
            if threshold < weight {
                return pid;
            }
            threshold -= weight;
        }
        ti += 1;
    }
    last
}

#[test]
fn confidence_gate_preserves_two_token_joint() {
    let p = SampleDist(vec![(0, 0.375), (1, 0.625)]);
    let q = SampleDist(vec![(0, 0.75), (1, 0.25)]);
    let verify = |token, rng: &mut Rng| p.verify(&q, token, rng).err().unwrap_or(token);
    let expected = [0.140_625, 0.234_375, 0.234_375, 0.390_625];
    let mut observed = [[0.0; 4]; 2];
    for (arm, tau) in [0.0, 0.5].into_iter().enumerate() {
        for x in 0..2 {
            for y in 0..2 {
                let accepted = p.prob(x).min(q.prob(x));
                let rejected_into_x = (p.prob(x) - q.prob(x)).max(0.0);
                let continuation_mass = if q.prob(x) < tau { p.prob(y) } else {
                    p.prob(y).min(q.prob(y)) + (p.prob(y) - q.prob(y)).max(0.0)
                };
                let joint = accepted * continuation_mass + rejected_into_x * p.prob(y);
                assert!((joint - expected[(2*x+y) as usize]).abs() < f64::EPSILON);
            }
        }
        let mut rng = Rng::new(137);
        let mut stops = 0;
        for _ in 0..200_000 {
            let draft = q.sample(&mut rng);
            let stop = q.prob(draft) < tau;
            stops += u32::from(stop);
            let second = (!stop).then(|| q.sample(&mut rng));
            let (x, y) = match p.verify(&q, draft, &mut rng) {
                Ok(()) => (draft, second.unwrap_or(2)),
                Err(token) => (token, 2),
            };
            let y = if y == 2 { p.sample(&mut rng) } else { verify(y, &mut rng) };
            observed[arm][(2*x+y) as usize] += 1.0 / 200_000.0;
        }
        if arm == 0 { assert_eq!(stops, 0); } else { assert!((48_000..52_000).contains(&stops)); }
        for (actual, expected) in observed[arm].into_iter().zip(expected) {
            assert!((actual - expected).abs() < 0.004);
        }
    }
    let tvd = observed[0].into_iter().zip(observed[1]).map(|(a,b)| (a-b).abs()).sum::<f64>() / 2.0;
    assert!(tvd < 0.007);
}

#[test]
fn pre_draw_confidence_gate_preserves_target_distribution() {
    let p = SampleDist(vec![(0, 0.30), (1, 0.50), (2, 0.20)]);
    let q = SampleDist(vec![(0, 0.45), (1, 0.40), (2, 0.15)]);
    assert!((q.max_prob() - 0.45).abs() < f64::EPSILON);
    for tau in [0.0, 0.40, 0.50] {
        let mut rng = Rng::new(77);
        let mut counts = [0.0_f64; 3];
        let n = 150_000usize;
        let inv_n = 1.0 / f64::from(u32::try_from(n).expect("sample count fits u32"));
        for _ in 0..n {
            let tok = if q.max_prob() < tau {
                p.sample(&mut rng)
            } else {
                let d = q.sample(&mut rng);
                match p.verify(&q, d, &mut rng) {
                    Ok(()) => d,
                    Err(fix) => fix,
                }
            };
            counts[tok as usize] += inv_n;
        }
        for (got, want) in counts.into_iter().zip([0.30, 0.50, 0.20]) {
            assert!((got - want).abs() < 0.005, "tau={tau}: got {got}, want {want}");
        }
    }
}

pub(super) fn draw_mass(weights: impl Iterator<Item = (u32, f64)>, sum: f64, rng: &mut Rng) -> u32 {
    let mut threshold = f64::from(rng.uniform()) * sum;
    let mut last = 0;
    for (id, weight) in weights.filter(|c| c.1 > 0.0) {
        last = id;
        if threshold < weight { return id; }
        threshold -= weight;
    }
    last
}

/// Reusable per-request sampling memory.
/// Truncate `cand` (descending weights, `sum` = the softmax denominator) to
/// the top-p nucleus and then the min-p set, in place.
pub(super) fn apply_thresholds(cand: &mut Vec<(u32, f32)>, sum: f32, top_p: f32, min_p: f32) {
    if cand.is_empty() {
        return;
    }
    let min_thresh = if min_p > 0.0 {
        cand[0].1 * min_p.min(1.0)
    } else {
        f32::NEG_INFINITY
    };
    let top_thresh = if sum.is_nan() { 0.0 } else { top_p * sum };
    let mut cutoff = 0usize;
    let mut acc = 0.0f32;
    for (i, c) in cand.iter().enumerate() {
        if c.1.is_nan() || c.1 < min_thresh {
            break;
        }
        acc += c.1;
        cutoff = i + 1;
        if acc >= top_thresh {
            break;
        }
    }
    let cutoff = if cutoff == 0 { 1 } else { cutoff };
    cand.truncate(cutoff);
}

/// Draw proportionally to the (already truncated) candidate weights.
pub(super) fn draw(cand: &[(u32, f32)], rng: &mut Rng) -> u32 {
    draw_mass(cand.iter().map(|&(id, w)| (id, f64::from(w))),
        cand.iter().map(|c| f64::from(c.1)).sum(), rng)
}

/// Replace every candidate's logit with its softmax weight and return the
/// denominator.
pub(super) fn softmax_weights(cand: &mut [(u32, f32)], max: f32, inv_t: f32) -> f32 {
    let mut sum = 0.0f32;
    for c in cand.iter_mut() {
        c.1 = exp_fast((c.1 - max) * inv_t);
        sum += c.1;
    }
    sum
}
