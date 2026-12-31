//! Causal nonlinear verifier depth controller.
//!
//! Replaces linear-cost heuristics and fixed acceptance thresholds with a
//! renewal-reward controller that maximizes expected emitted tokens per
//! millisecond using only completed past history and causal pre-draw proposal
//! signals:
//!
//! - Per-depth measured cost `T_hat(k)` ([`cost::CostModel`]), separating fixed `T_trunk`.
//! - Censoring-unbiased `alpha(j, bin) = P(A > j | A >= j, actual_kd > j, bin)`.
//! - Exact renewal-reward `plan_depth`: `argmax_{k in 0..=cap} E[N_k] / T_hat(k)` (incl. `k=0`).
//! - Exact Bellman lookahead `decide_slot` vs Dinkelbach `R*` with anti-censoring probes.

mod cost;

use cost::CostModel;

/// Maximum draft width supported by the controller (`Qwen4 = 4`, `Inkling = 3`).
pub(crate) const MAX_CTRL_DRAFTS: usize = 4;

/// Number of confidence bins used for conditioned survival estimation.
pub(crate) const CONF_BINS: usize = 4;

/// Exponential decay for conditional acceptance counters (~17-sample half-life).
const SURVIVAL_DECAY: f64 = 0.96;
/// EWMA weight for the overall achieved throughput `R_current` (tok/ms).
const RATE_EMA: f64 = 0.08;
/// Minimum prior pseudo-count strength for position-level Beta smoothing.
const POS_PRIOR_WEIGHT: f64 = 1.0;
/// Shrinkage pseudo-counts pulling sparse confidence bins toward `alpha_pos[j]`.
const BIN_PRIOR_WEIGHT: f64 = 4.0;
/// Position-only prior means used only before real observations arrive.
const POS_PRIOR: [f64; MAX_CTRL_DRAFTS] = [0.65, 0.55, 0.45, 0.35];
/// Groups parked at `k = 0` before probing a drafting depth again.
const REPROBE_FROM_ZERO: u32 = 24;
/// Faster reprobe cadence from `k = 0` when `alpha_1` is high, preventing
/// transient SSD stalls from locking the controller at `k = 0`.
const REPROBE_FROM_ZERO_HIGH_ALPHA: u32 = 6;
/// `alpha_1` threshold above which `k = 0` parking is treated as suspect.
const HIGH_ALPHA_THRESHOLD: f64 = 0.70;
/// Groups drafting before re-measuring baseline `k = 0` cost.
const REPROBE_ZERO: u32 = 64;
/// Groups at a pruned depth `k < cap` before probing `k + 1`.
const REPROBE_TAIL: u32 = 24;
/// Any depth older than this is treated as stale (e.g. cold-to-warm cache drift)
/// and scheduled for an unclipped probe rather than poisoning `DeltaT_k`.
const STALE_DEPTH_GROUPS: u32 = 24;
/// Clipped slot decisions before letting one probe through to un-censor the bin.
const SLOT_PROBE_EVERY: u32 = 16;
/// Minimum samples at `k = 0` and at least one drafting depth before
/// `k = 0` lock-in or intra-block clipping engages.
const MIN_READY_GROUPS: u32 = 12;
const MIN_BASE_SAMPLES: u32 = 3;
const MIN_SLOT0_CLIP_SAMPLES: u32 = 3;

/// Structural cost archetype of the drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DrafterKind {
    /// Each proposal pays a sequential draft + verify step (e.g., native MTP).
    Sequential,
    /// First proposal pays a fixed block-trunk cost `T_trunk` (e.g., `DFly2` / `DFlash2`).
    Block,
}

/// Causal pre-draw signal available for one draft slot.
///
/// None of these fields may depend on the sampled draft token or target routes
/// of the current unverified group.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SlotSignal {
    /// Trained confidence-head probability in `[0, 1]` (e.g., `DFly2` sigmoid head).
    pub conf: Option<f64>,
    /// Peak probability mass of the proposal distribution `q_j` in `[0, 1]`.
    pub max_prob: Option<f64>,
    /// Shannon entropy (nats) of the proposal distribution `q_j`.
    pub entropy: Option<f64>,
}

impl SlotSignal {
    /// Reduce available causal signals into a scalar confidence score in `[0, 1]`.
    /// Returns `None` when no confidence or distribution signal is available.
    #[must_use]
    pub(crate) fn confidence_score(self) -> Option<f64> {
        // Real GTX 1060 DFly2 traces showed exp(-H) dominates both max_prob and
        // the trained confidence head (AUC 0.796/0.843, Brier 0.172/0.167 vs
        // conf head AUC 0.663/0.723, Brier 0.214/0.214). Fall back to conf in
        // greedy mode where the proposal distribution is not materialized.
        if let Some(h) = self.entropy.filter(|v| v.is_finite() && *v >= 0.0) {
            return Some((-h).exp().clamp(0.0, 1.0));
        }
        if let Some(p) = self.max_prob.filter(|v| v.is_finite()) {
            return Some(p.clamp(0.0, 1.0));
        }
        self.conf.filter(|v| v.is_finite()).map(|c| c.clamp(0.0, 1.0))
    }
}

/// Decision returned before launching the drafter for a verify group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DepthChoice {
    /// Target draft depth in `0..=cap`.
    pub depth: usize,
    /// True when this depth was picked to refresh stale/censored telemetry.
    pub probe: bool,
}

/// Decision returned for slot `slot_idx` inside an active draft loop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum SlotDecision {
    /// Include slot `slot_idx` and continue with updated survival probability.
    Extend { survival: f64, probe: bool },
    /// Clip slot `slot_idx` and all subsequent slots before verification.
    Clip,
}

/// Completed verify-group observation fed back to the controller.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GroupObs {
    /// Actual number of drafts submitted to the verifier (`0` for anchor-only).
    pub drafts: usize,
    /// Accepted prefix length in `0..=drafts`.
    pub accepted: usize,
    /// Total routed expert fills (or misses) during verification.
    pub fills: u64,
    /// Wall-clock duration (ms) of the complete group (draft + verify + rollback).
    pub total_ms: f64,
    /// Optional measured drafter duration (ms) (zero extra GPU syncs).
    pub draft_ms: Option<f64>,
    /// Optional measured fixed block-trunk duration (ms) for [`DrafterKind::Block`].
    pub trunk_ms: Option<f64>,
    /// True when `actual_kd == 0` after running a block trunk so `t_ema[0]` stays clean.
    pub skip_cost_curve: bool,
    /// Causal signals observed for slots `0..drafts`.
    pub signals: [SlotSignal; MAX_CTRL_DRAFTS],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CurveUpdate {
    Record,
    Skip,
}

#[derive(Debug, Clone, Copy, Default)]
struct BetaStat {
    attempts: f64,
    hits: f64,
}

impl BetaStat {
    fn decay(&mut self, f: f64) { self.attempts *= f; self.hits *= f; }
    fn record_hit(&mut self) { self.attempts += 1.0; self.hits += 1.0; }
    fn record_miss(&mut self) { self.attempts += 1.0; }

    fn posterior_mean(self, prior_mean: f64, prior_weight: f64) -> f64 {
        let num = self.hits + prior_mean * prior_weight;
        let den = self.attempts + prior_weight;
        if den > 0.0 {
            (num / den).clamp(0.0, 1.0)
        } else {
            prior_mean.clamp(0.0, 1.0)
        }
    }
}

fn conf_bin(score: f64) -> usize {
    let c = score.clamp(0.0, 1.0);
    if c < 0.25 { 0 } else if c < 0.50 { 1 } else if c < 0.75 { 2 } else { 3 }
}

pub(super) fn to_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

#[derive(Debug, Clone)]
pub(crate) struct DepthController {
    max_drafts: usize,
    cost: CostModel,
    since_seen: [u32; MAX_CTRL_DRAFTS + 1],
    since_probed: [u32; MAX_CTRL_DRAFTS + 1],
    warmup_attempts: [u32; MAX_CTRL_DRAFTS + 1],
    rate_ema: f64,
    alpha_pos: [BetaStat; MAX_CTRL_DRAFTS],
    alpha_bin: [[BetaStat; CONF_BINS]; MAX_CTRL_DRAFTS],
    clip_streak: [u32; MAX_CTRL_DRAFTS],
    zero_streak: u32,
    groups_total: u32,
    actual_hist: [u32; MAX_CTRL_DRAFTS + 1],
    clipped_groups: u32,
    active_probe: bool,
}

impl DepthController {
    /// Construct a new controller for up to `max_drafts` (`0..=MAX_CTRL_DRAFTS`).
    #[must_use]
    pub(crate) fn new(kind: DrafterKind, max_drafts: usize, draws_per_row: usize) -> Self {
        let max_drafts = max_drafts.min(MAX_CTRL_DRAFTS);
        Self {
            max_drafts,
            cost: CostModel::new(kind, max_drafts, to_f64(draws_per_row)),
            since_seen: [0; MAX_CTRL_DRAFTS + 1],
            since_probed: [0; MAX_CTRL_DRAFTS + 1],
            warmup_attempts: [0; MAX_CTRL_DRAFTS + 1],
            rate_ema: -1.0,
            alpha_pos: [BetaStat::default(); MAX_CTRL_DRAFTS],
            alpha_bin: [[BetaStat::default(); CONF_BINS]; MAX_CTRL_DRAFTS],
            clip_streak: [0; MAX_CTRL_DRAFTS],
            zero_streak: 0,
            groups_total: 0,
            actual_hist: [0; MAX_CTRL_DRAFTS + 1],
            clipped_groups: 0,
            active_probe: false,
        }
    }

    /// Sequence-boundary reset: retain learned hardware cost curves and survival
    /// estimates while clearing transient probe streaks.
    pub(crate) fn reset_sequence(&mut self) {
        self.clip_streak = [0; MAX_CTRL_DRAFTS];
        self.zero_streak = 0;
        self.active_probe = false;
        // Encourage a quick refresh of older depths when sequence/cache warmth shifts.
        for (seen, probed) in self.since_seen.iter_mut().zip(&mut self.since_probed) {
            *seen = (*seen).max(STALE_DEPTH_GROUPS);
            *probed = (*probed).max(STALE_DEPTH_GROUPS);
        }
    }

    /// Measured EWMA wall time (ms) at depth `k`, if observed.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn measured_ms(&self, k: usize) -> Option<f64> {
        self.cost.measured_ms(k)
    }

    /// Conditional acceptance `P(A > slot | A >= slot, signal)`.
    #[must_use]
    pub(crate) fn cond_alpha(&self, slot: usize, signal: SlotSignal) -> f64 {
        if slot >= self.max_drafts {
            return 0.0;
        }
        let pos_rate = self.alpha_pos[slot].posterior_mean(POS_PRIOR[slot], POS_PRIOR_WEIGHT);
        let Some(score) = signal.confidence_score() else {
            return pos_rate;
        };
        let prior = if signal.entropy.is_some() || signal.conf.is_some() {
            0.30 * pos_rate + 0.70 * score
        } else {
            pos_rate
        };
        self.alpha_bin[slot][conf_bin(score)].posterior_mean(prior, BIN_PRIOR_WEIGHT)
    }

    /// Expected emitted tokens `E[N_k] = 1 + sum_{i=1..=k} S_i` at depth `k`.
    #[must_use]
    pub(crate) fn expected_tokens(&self, k: usize) -> f64 {
        let mut expected = 1.0;
        let mut surv = 1.0;
        for (stat, &prior) in self.alpha_pos.iter().zip(&POS_PRIOR).take(k.min(self.max_drafts)) {
            surv *= stat.posterior_mean(prior, POS_PRIOR_WEIGHT);
            expected += surv;
        }
        expected
    }

    fn stale_mask(&self) -> [bool; MAX_CTRL_DRAFTS + 1] {
        let mut stale = [false; MAX_CTRL_DRAFTS + 1];
        for (slot, &age) in stale.iter_mut().zip(&self.since_seen) {
            *slot = age > STALE_DEPTH_GROUPS;
        }
        stale
    }

    /// Monotone PAVA-projected total group duration (ms) at depth `k` under current `fill_ema`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn predict_cost_ms(&self, k: usize) -> f64 {
        let proj = self.cost.projected_costs(self.max_drafts, self.stale_mask());
        proj[k.min(self.max_drafts)]
    }

    /// Marginal time cost (ms) of adding draft slot `k` (`k in 1..=max_drafts`)
    /// from the PAVA-projected monotone cost curve.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn marginal_step_cost_ms(&self, k: usize) -> f64 {
        let stale = self.stale_mask();
        let proj = self.cost.projected_costs(self.max_drafts, stale);
        let cur = if k <= MAX_CTRL_DRAFTS && stale[k] { cost::Endpoint::Stale } else { cost::Endpoint::Fresh };
        let prev = if (1..=MAX_CTRL_DRAFTS).contains(&k) && stale[k - 1] { cost::Endpoint::Stale } else { cost::Endpoint::Fresh };
        self.cost.marginal_step_cost_ms(k, &proj, cur, prev, self.max_drafts)
    }

    fn ready(&self, cap: usize) -> bool {
        self.groups_total >= MIN_READY_GROUPS
            && self.cost.t_count[0] >= MIN_BASE_SAMPLES
            && (1..=cap).any(|k| self.cost.t_count[k] >= MIN_BASE_SAMPLES)
    }

    /// One-line diagnostic summary for `memdbg`/profile output.
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn summary(&self) -> String {
        let (t_raw, t_proj) = self.cost.format_curves(self.stale_mask());
        let a_str: Vec<String> = self.alpha_pos.iter().zip(&POS_PRIOR).take(self.max_drafts)
            .map(|(s, &p)| format!("{:.2}", s.posterior_mean(p, POS_PRIOR_WEIGHT))).collect();
        format!(
            "depth_ctrl groups={} hist={:?} clips={} t_ms=[{}] proj=[{}] alpha=[{}] fill={:.2} slope={:.1} trunk={:.1} rate={:.2}tps",
            self.groups_total, &self.actual_hist[..=self.max_drafts], self.clipped_groups,
            t_raw, t_proj, a_str.join(","),
            self.cost.fill_ema(), self.cost.fill_slope_ms, self.cost.trunk_estimate_ms(),
            self.rate_ema.max(0.0) * 1000.0,
        )
    }

    /// Pick the draft depth `k in 0..=cap` before launching the drafter.
    pub(crate) fn plan_depth(&mut self, cap: usize) -> DepthChoice {
        let cap = cap.min(self.max_drafts);
        if cap == 0 {
            return DepthChoice { depth: 0, probe: false };
        }
        // Interleaved cold-start warmup: avoids hitting a cold NP4+NP1 cliff
        // on group 0 and ensures both anchor (0) and nominal drafting (min(cap,3))
        // have bounded attempts before any k=0 lock-in or aggressive clipping.
        let anchor_draft = cap.min(3);
        let anchor_tries = self.cost.t_count[anchor_draft].max(self.warmup_attempts[anchor_draft]);
        let zero_tries = self.cost.t_count[0].max(self.warmup_attempts[0]);
        if anchor_tries < MIN_BASE_SAMPLES && anchor_tries <= zero_tries {
            self.warmup_attempts[anchor_draft] = self.warmup_attempts[anchor_draft].saturating_add(1);
            self.since_probed[anchor_draft] = 0;
            self.active_probe = true;
            return DepthChoice { depth: anchor_draft, probe: true };
        }
        if zero_tries < MIN_BASE_SAMPLES {
            self.warmup_attempts[0] = self.warmup_attempts[0].saturating_add(1);
            self.since_probed[0] = 0;
            self.active_probe = true;
            return DepthChoice { depth: 0, probe: true };
        }
        if let Some(unseen) = (1..=cap)
            .rev()
            .find(|&k| self.cost.t_count[k] == 0 && self.warmup_attempts[k] == 0)
        {
            self.warmup_attempts[unseen] = self.warmup_attempts[unseen].saturating_add(1);
            self.since_probed[unseen] = 0;
            self.active_probe = true;
            return DepthChoice { depth: unseen, probe: true };
        }

        let stale = self.stale_mask();
        let proj = self.cost.projected_costs(cap, stale);
        let mut best_k = 0usize;
        let mut best_rate = 1.0 / proj[0];
        for (k, &ck) in proj.iter().enumerate().take(cap + 1).skip(1) {
            let rate = self.expected_tokens(k) / ck;
            if rate > best_rate {
                best_rate = rate;
                best_k = k;
            }
        }

        // Refresh the stalest drafting depth when it exceeds STALE_DEPTH_GROUPS
        // so cold-start SSD stalls cannot permanently poison DeltaT_k.
        let alpha1 = self.alpha_pos[0].posterior_mean(POS_PRIOR[0], POS_PRIOR_WEIGHT);
        let reprobe_from_zero = if alpha1 >= HIGH_ALPHA_THRESHOLD {
            REPROBE_FROM_ZERO_HIGH_ALPHA
        } else {
            REPROBE_FROM_ZERO
        };
        let stalest = (1..=cap)
            .filter(|&k| self.since_seen[k] >= STALE_DEPTH_GROUPS && self.since_probed[k] >= STALE_DEPTH_GROUPS)
            .max_by_key(|&k| self.since_seen[k]);
        let choice = if best_k == 0 && self.zero_streak >= reprobe_from_zero {
            DepthChoice { depth: anchor_draft, probe: true }
        } else if best_k > 0 && best_k < cap && self.since_probed[best_k + 1] >= REPROBE_TAIL {
            DepthChoice { depth: best_k + 1, probe: true }
        } else if let Some(k) = stalest {
            DepthChoice { depth: k, probe: true }
        } else if best_k > 0 && self.since_probed[0] >= REPROBE_ZERO {
            DepthChoice { depth: 0, probe: true }
        } else if best_k > 0 && self.cost.kind == DrafterKind::Block {
            // Once the fixed trunk is paid, let per-slot causal clipping
            // trim low-survival tails and capture high-confidence bursts up to cap.
            DepthChoice { depth: cap, probe: false }
        } else {
            DepthChoice { depth: best_k, probe: false }
        };
        if choice.probe {
            self.since_probed[choice.depth] = 0;
        }
        self.active_probe = choice.probe;
        choice
    }

    /// Exact Dinkelbach reference rate `R* = max_{k in 0..=cap} E[N_k] / T_proj(k)`.
    fn best_expected_rate_proj(&self, cap: usize, proj: &[f64; MAX_CTRL_DRAFTS + 1]) -> f64 {
        let mut best = 1.0 / proj[0];
        for (k, &ck) in proj.iter().enumerate().take(cap.min(self.max_drafts) + 1).skip(1) {
            best = best.max(self.expected_tokens(k) / ck);
        }
        best
    }

    /// Intra-block / intra-chain causal Bellman lookahead stopping rule on the
    /// monotone PAVA-projected cost curve.
    pub(crate) fn decide_slot(
        &mut self,
        slot_idx: usize,
        prev_survival: f64,
        signal: SlotSignal,
        cap: usize,
    ) -> SlotDecision {
        let cap = cap.min(self.max_drafts);
        let survival = prev_survival * self.cond_alpha(slot_idx, signal);
        if self.active_probe || !self.ready(cap) {
            return SlotDecision::Extend { survival, probe: self.active_probe };
        }
        if slot_idx == 0 && (self.cost.t_count[0] < MIN_SLOT0_CLIP_SAMPLES || self.cost.t_count[1] < 2) {
            return SlotDecision::Extend { survival, probe: false };
        }
        let stale = self.stale_mask();
        let proj = self.cost.projected_costs(cap, stale);
        let r_star = self.best_expected_rate_proj(cap, &proj);
        let mut gain = survival;
        let mut tail_surv = survival;
        let mut extend = gain > r_star * self.cost.window_cost_ms(slot_idx, slot_idx + 1, &proj, stale, cap);
        if !extend {
            for (m, (stat, &prior)) in self.alpha_pos.iter().zip(&POS_PRIOR).enumerate().take(cap).skip(slot_idx + 1) {
                tail_surv *= stat.posterior_mean(prior, POS_PRIOR_WEIGHT);
                gain += tail_surv;
                if gain > r_star * self.cost.window_cost_ms(slot_idx, m + 1, &proj, stale, cap) {
                    extend = true;
                    break;
                }
            }
        }
        if extend {
            self.clip_streak[slot_idx] = 0;
            SlotDecision::Extend { survival, probe: false }
        } else {
            self.clip_streak[slot_idx] = self.clip_streak[slot_idx].saturating_add(1);
            if self.clip_streak[slot_idx] >= SLOT_PROBE_EVERY {
                self.clip_streak[slot_idx] = 0;
                SlotDecision::Extend { survival, probe: true }
            } else {
                self.clipped_groups = self.clipped_groups.saturating_add(1);
                SlotDecision::Clip
            }
        }
    }

    /// Record one completed verify group (including `drafts == 0`).
    pub(crate) fn observe(&mut self, obs: &GroupObs) {
        let k = obs.drafts.min(self.max_drafts);
        let accepted = obs.accepted.min(k);
        self.active_probe = false;
        self.groups_total = self.groups_total.saturating_add(1);
        self.actual_hist[k] = self.actual_hist[k].saturating_add(1);
        for (j, (seen, probed)) in self.since_seen.iter_mut().zip(&mut self.since_probed).enumerate() {
            *seen = if j == k && !obs.skip_cost_curve { 0 } else { seen.saturating_add(1) };
            *probed = if j == k && !obs.skip_cost_curve { 0 } else { probed.saturating_add(1) };
        }
        self.zero_streak = if k == 0 && !obs.skip_cost_curve {
            self.zero_streak.saturating_add(1)
        } else {
            0
        };

        let curve = if obs.skip_cost_curve { CurveUpdate::Skip } else { CurveUpdate::Record };
        if let Some(ms) = self.cost.update(k, obs.fills, obs.total_ms, obs.draft_ms, obs.trunk_ms, curve) {
            let rate = to_f64(accepted + 1) / ms;
            self.rate_ema = if self.rate_ema < 0.0 {
                rate
            } else {
                self.rate_ema * (1.0 - RATE_EMA) + rate * RATE_EMA
            };
        }

        // Censoring-unbiased conditional acceptance updates.
        for j in 0..k {
            if accepted < j {
                break;
            }
            let hit = accepted > j;
            self.alpha_pos[j].decay(SURVIVAL_DECAY);
            if hit { self.alpha_pos[j].record_hit(); } else { self.alpha_pos[j].record_miss(); }
            if let Some(score) = obs.signals[j].confidence_score() {
                let b = conf_bin(score);
                self.alpha_bin[j][b].decay(SURVIVAL_DECAY);
                if hit { self.alpha_bin[j][b].record_hit(); } else { self.alpha_bin[j][b].record_miss(); }
            }
        }
    }
}

/// True when clipped draft work would distort `T_hat(actual_kd)`.
pub(crate) const fn should_skip_cost_curve(kind: DrafterKind, kd: usize, actual_kd: usize, executed_nodes: usize) -> bool {
    let clipped = match kind { DrafterKind::Sequential => executed_nodes > actual_kd, DrafterKind::Block => actual_kd < kd };
    (kd > 0 && actual_kd == 0) || clipped
}
#[cfg(test)]
mod tests;
