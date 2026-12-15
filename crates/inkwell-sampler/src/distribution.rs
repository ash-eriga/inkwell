use super::Rng;
use super::simd::exp_fast;

/// Nonzero normalized mass, sorted by token ID.
#[derive(Debug)]
pub struct SampleDist(pub(super) Vec<(u32, f64)>);

impl SampleDist {
    /// Probability of a token, or zero outside the support.
    #[must_use]
    pub fn prob(&self, token: u32) -> f64 {
        self.0.binary_search_by_key(&token, |c| c.0).map_or(0.0, |i| self.0[i].1)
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
