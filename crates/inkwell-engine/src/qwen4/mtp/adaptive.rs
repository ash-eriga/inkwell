//! Runtime MTP draft-depth policy.
//!
//! The resident expert bank cannot hold the whole MoE checkpoint, so each
//! verify row filled from host memory pays PCIe cost. Every verify group
//! reports how many routed expert draws missed the bank and how many tokens
//! were accepted; an EWMA of the fill fraction per verify row drives the
//! draft width. Cheap fills keep the configured maximum so dense weights
//! stay amortized over the full draft chain; fill-bound decoding drops to a
//! single draft to cut the verify rows, unless draft acceptance is high
//! enough that the extra rows remain productive.

use super::super::MAX_DRAFTS;

/// Fraction of routed expert draws filled per verify row at which depth
/// selection can engage.
const FILL_ENTER: f64 = 0.35;
/// Fill fraction below which the policy returns to the configured maximum.
const FILL_EXIT: f64 = 0.25;
/// First-draft acceptance above which the maximum depth is retained even
/// under fill pressure (the extra rows are productive).
const ACCEPT_GUARD: f64 = 0.85;
/// Minimum first-draft observations before the acceptance guard applies.
const ACCEPT_SAMPLES: f64 = 8.0;
/// Per-group decay for the first-draft acceptance statistics.
const ACCEPT_DECAY: f64 = 0.99;
/// Per-group weight for the fill-rate EWMA.
const FILL_EMA: f64 = 0.25;
/// Groups observed at each width before committing to a fill-bound change.
const TRIAL_GROUPS: u32 = 4;
/// Groups staying in decided minimum width before allowing a re-probe.
const REPROBE_GROUPS: u32 = 32;
/// Fill fraction drop from the decision point that triggers a re-probe.
const REPROBE_FILL_DROP: f64 = 0.05;
/// Required throughput gain over the maximum width to keep the change.
const RATE_MARGIN: f64 = 0.015;
/// Weight for the per-mode throughput EWMA.
const RATE_EMA: f64 = 0.25;

#[derive(Debug, Clone, Copy, Default)]
struct Acceptance {
    attempts: f64,
    hits: f64,
}

impl Acceptance {
    fn decay(&mut self) {
        self.attempts *= ACCEPT_DECAY;
        self.hits *= ACCEPT_DECAY;
    }

    fn observe(&mut self, accepted: bool) {
        self.attempts += 1.0;
        if accepted {
            self.hits += 1.0;
        }
    }

    /// Acceptance rate with a 0.5 prior of one observation.
    fn rate(&self) -> f64 {
        (self.hits + 0.25) / (self.attempts + 0.5)
    }
}

/// One verify group's observation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Observation {
    /// Drafts actually proposed.
    pub drafts: usize,
    /// Accepted prefix length.
    pub accepted: usize,
    /// Expert fills performed by this group's verify pass.
    pub fills: u64,
    /// Group wall time in milliseconds.
    pub core_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DepthMode {
    /// Keep the configured maximum draft width.
    Max,
    /// Fill-bound regime: verify only the anchor plus one draft.
    Min,
}

/// Live draft-depth selector.
#[derive(Debug)]
pub(crate) struct Adaptive {
    max_drafts: usize,
    /// Routed draws per verify row across all MoE layers.
    draws_per_row: f64,
    /// EWMA of the fraction of routed draws filled per verify row.
    fill_ema: f64,
    /// First-draft acceptance statistics.
    first: Acceptance,
    mode: DepthMode,
    /// Throughput EWMA (emitted tokens per millisecond) at full and minimum width.
    max_rate: f64,
    min_rate: f64,
    /// Minimum-width groups observed in the current trial.
    trial_groups: u32,
    /// Minimum-width groups observed since committing to `DepthMode::Min`.
    decided_groups: u32,
    /// `fill_ema` snapshot when `DepthMode::Min` was decided.
    decided_fill: f64,
    /// Remaining `Max` groups before a re-probe can switch back to `Min`.
    reprobe_wait: u32,
    /// Whether the current fill episode has chosen between the two widths.
    decided: bool,
}

impl Adaptive {
    pub(crate) fn new(max_drafts: usize, draws_per_row: usize) -> Self {
        let draws_per_row = f64::from(u32::try_from(draws_per_row).unwrap_or(u32::MAX));
        Self {
            max_drafts: max_drafts.clamp(1, MAX_DRAFTS),
            draws_per_row,
            // A path without host-visible fills treats pressure as high.
            fill_ema: if draws_per_row <= 0.0 { 1.0 } else { -1.0 },
            first: Acceptance::default(),
            mode: DepthMode::Max,
            max_rate: -1.0,
            min_rate: -1.0,
            trial_groups: 0,
            decided_groups: 0,
            decided_fill: 1.0,
            reprobe_wait: 0,
            decided: false,
        }
    }

    /// Start a new sequence with the statistics carried from prior work.
    pub(crate) fn reset(&mut self) {
        if self.fill_ema < FILL_EXIT || self.high_acceptance() {
            self.mode = DepthMode::Max;
            self.decided = false;
            self.decided_groups = 0;
        } else if self.mode == DepthMode::Max && !self.decided && self.fill_bound() {
            self.mode = DepthMode::Min;
            self.min_rate = -1.0;
            self.trial_groups = 0;
            self.decided_groups = 0;
        }
    }

    /// Pick drafts for the next group, in `0..=cap`.
    pub(crate) fn choose(&self, cap: usize) -> usize {
        let cap = cap.min(self.max_drafts);
        match self.mode {
            DepthMode::Max => cap,
            DepthMode::Min => cap.min(1),
        }
    }

    /// Update the live fill and acceptance state with one completed group.
    pub(crate) fn observe(&mut self, obs: Observation) {
        if obs.drafts == 0 {
            return;
        }
        self.first.decay();
        self.first.observe(obs.accepted > 0);
        let rows = f64::from(u32::try_from(obs.drafts + 1).unwrap_or(u32::MAX));
        let fills = f64::from(u32::try_from(obs.fills).unwrap_or(u32::MAX));
        let fraction = if self.draws_per_row > 0.0 {
            (fills / (self.draws_per_row * rows)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let old_mode = self.mode;
        self.fill_ema = if self.fill_ema < 0.0 {
            fraction
        } else {
            self.fill_ema * (1.0 - FILL_EMA) + fraction * FILL_EMA
        };
        if obs.core_ms > 0.0 && obs.core_ms.is_finite() {
            let emitted = f64::from(u32::try_from(obs.accepted + 1).unwrap_or(u32::MAX));
            let rate = emitted / obs.core_ms;
            let target = match old_mode {
                DepthMode::Max => &mut self.max_rate,
                DepthMode::Min => {
                    self.trial_groups += 1;
                    &mut self.min_rate
                }
            };
            *target = if *target < 0.0 {
                rate
            } else {
                *target * (1.0 - RATE_EMA) + rate * RATE_EMA
            };
        }
        if self.mode == DepthMode::Min {
            if self.fill_ema < FILL_EXIT || self.high_acceptance() {
                self.mode = DepthMode::Max;
                self.decided = false;
                self.decided_groups = 0;
            } else if !self.decided && self.trial_groups >= TRIAL_GROUPS {
                self.decided = true;
                self.decided_groups = 0;
                self.decided_fill = self.fill_ema;
                if self.min_rate < self.max_rate * (1.0 + RATE_MARGIN) {
                    self.mode = DepthMode::Max;
                }
            } else if self.decided {
                self.decided_groups += 1;
                if self.decided_groups >= REPROBE_GROUPS
                    || self.fill_ema + REPROBE_FILL_DROP < self.decided_fill
                {
                    self.mode = DepthMode::Max;
                    self.decided = false;
                    self.decided_groups = 0;
                    self.reprobe_wait = TRIAL_GROUPS;
                    self.max_rate = -1.0;
                }
            }
        } else if self.fill_ema < FILL_EXIT {
            self.decided = false;
            self.decided_groups = 0;
            self.reprobe_wait = 0;
        } else if self.reprobe_wait > 0 {
            self.reprobe_wait -= 1;
        } else if !self.decided && self.fill_bound() {
            self.mode = DepthMode::Min;
            self.min_rate = -1.0;
            self.trial_groups = 0;
            self.decided_groups = 0;
        }
    }

    fn high_acceptance(&self) -> bool {
        self.first.attempts >= ACCEPT_SAMPLES && self.first.rate() > ACCEPT_GUARD
    }

    fn fill_bound(&self) -> bool {
        self.fill_ema >= FILL_ENTER
            && self.first.attempts >= ACCEPT_SAMPLES
            && self.first.rate() <= ACCEPT_GUARD
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obs(drafts: usize, accepted: usize, fills: u64) -> Observation {
        Observation { drafts, accepted, fills, core_ms: 80.0 }
    }

    #[test]
    fn cheap_fills_keep_max_depth() {
        let mut adaptive = Adaptive::new(4, 320);
        for _ in 0..8 {
            // 400 heavy fills would be ~25% of 320 * 5 rows.
            adaptive.observe(obs(4, 2, 400));
        }
        assert_eq!(adaptive.mode, DepthMode::Max);
        assert_eq!(adaptive.choose(4), 4);
        assert_eq!(adaptive.choose(2), 2);
    }

    #[test]
    fn fill_pressure_switches_to_minimum_depth() {
        let mut adaptive = Adaptive::new(4, 320);
        for _ in 0..10 {
            // 800 fills of 1600 routed draws (50%) with low acceptance.
            adaptive.observe(obs(4, 0, 800));
        }
        assert_eq!(adaptive.mode, DepthMode::Min);
        assert_eq!(adaptive.choose(4), 1);
        assert_eq!(adaptive.choose(0), 0);
        // A faster minimum-width trial keeps the reduced depth.
        for _ in 0..TRIAL_GROUPS {
            adaptive.observe(Observation {
                drafts: 1, accepted: 1, fills: 200, core_ms: 50.0,
            });
        }
        assert_eq!(adaptive.mode, DepthMode::Min);
    }

    #[test]
    fn slower_minimum_trial_reverts_to_max() {
        let mut adaptive = Adaptive::new(4, 320);
        for _ in 0..10 {
            adaptive.observe(Observation {
                drafts: 4, accepted: 0, fills: 800, core_ms: 50.0,
            });
        }
        assert_eq!(adaptive.mode, DepthMode::Min);
        for _ in 0..TRIAL_GROUPS {
            adaptive.observe(Observation {
                drafts: 1, accepted: 0, fills: 200, core_ms: 80.0,
            });
        }
        assert!(adaptive.decided);
        assert_eq!(adaptive.mode, DepthMode::Max);
    }

    #[test]
    fn high_acceptance_keeps_max_under_fill_pressure() {
        let mut adaptive = Adaptive::new(4, 320);
        for _ in 0..8 {
            adaptive.observe(Observation {
                drafts: 4, accepted: 4, fills: 800, core_ms: 80.0,
            });
        }
        assert!(adaptive.first.rate() > ACCEPT_GUARD);
        assert_eq!(adaptive.mode, DepthMode::Max);
        assert_eq!(adaptive.choose(4), 4);
    }

    #[test]
    fn fills_dropping_releases_minimum_depth() {
        let mut adaptive = Adaptive::new(4, 320);
        for _ in 0..10 {
            adaptive.observe(obs(4, 0, 800));
        }
        assert_eq!(adaptive.mode, DepthMode::Min);
        for _ in 0..16 {
            adaptive.observe(obs(1, 0, 100));
        }
        assert!(adaptive.fill_ema < FILL_EXIT);
        assert_eq!(adaptive.mode, DepthMode::Max);
        assert_eq!(adaptive.choose(4), 4);
    }

    #[test]
    fn rising_acceptance_exits_minimum_depth() {
        let mut adaptive = Adaptive::new(4, 320);
        for _ in 0..10 {
            adaptive.observe(Observation {
                drafts: 4, accepted: 0, fills: 800, core_ms: 80.0,
            });
        }
        assert_eq!(adaptive.mode, DepthMode::Min);
        for _ in 0..TRIAL_GROUPS {
            adaptive.observe(Observation {
                drafts: 1, accepted: 1, fills: 300, core_ms: 40.0,
            });
        }
        assert_eq!(adaptive.mode, DepthMode::Min);
        assert!(adaptive.decided);
        // Sustained first-draft hits push acceptance above ACCEPT_GUARD.
        for _ in 0..80 {
            if adaptive.mode == DepthMode::Max { break; }
            adaptive.observe(Observation {
                drafts: 1, accepted: 1, fills: 300, core_ms: 40.0,
            });
        }
        assert_eq!(adaptive.mode, DepthMode::Max);
        assert!(!adaptive.decided);
    }

    #[test]
    fn cold_start_min_reprobes_after_fill_drop_or_window() {
        let mut adaptive = Adaptive::new(4, 320);
        for _ in 0..10 {
            adaptive.observe(Observation {
                drafts: 4, accepted: 0, fills: 960, core_ms: 120.0,
            });
        }
        assert_eq!(adaptive.mode, DepthMode::Min);
        for _ in 0..TRIAL_GROUPS {
            adaptive.observe(Observation {
                drafts: 1, accepted: 0, fills: 384, core_ms: 60.0,
            });
        }
        assert_eq!(adaptive.mode, DepthMode::Min);
        assert!(adaptive.decided);
        // Moderate fill drop (> REPROBE_FILL_DROP while still >= FILL_EXIT) triggers a re-probe.
        for _ in 0..8 {
            if adaptive.mode == DepthMode::Max { break; }
            adaptive.observe(Observation {
                drafts: 1, accepted: 0, fills: 224, core_ms: 60.0,
            });
        }
        assert_eq!(adaptive.mode, DepthMode::Max);
        assert!(!adaptive.decided);
        assert!(adaptive.max_rate < 0.0);

        // Also verify REPROBE_GROUPS unlocks Min even at steady fill_ema.
        let mut steady = Adaptive::new(4, 320);
        for _ in 0..10 {
            steady.observe(Observation {
                drafts: 4, accepted: 0, fills: 800, core_ms: 120.0,
            });
        }
        for _ in 0..TRIAL_GROUPS {
            steady.observe(Observation {
                drafts: 1, accepted: 0, fills: 320, core_ms: 60.0,
            });
        }
        assert_eq!(steady.mode, DepthMode::Min);
        assert!(steady.decided);
        for _ in 0..REPROBE_GROUPS {
            steady.observe(Observation {
                drafts: 1, accepted: 0, fills: 320, core_ms: 60.0,
            });
        }
        assert_eq!(steady.mode, DepthMode::Max);
        assert!(!steady.decided);
    }

    #[test]
    fn reset_keeps_armed_state_without_discarding_statistics() {
        let mut adaptive = Adaptive::new(4, 320);
        for _ in 0..10 {
            adaptive.observe(obs(4, 0, 800));
        }
        assert_eq!(adaptive.mode, DepthMode::Min);
        // Depth-1 groups have a lower fill fraction per row than full groups,
        // but the armed state must survive until the explicit exit threshold.
        adaptive.observe(obs(1, 1, 170));
        assert!(adaptive.fill_ema >= FILL_EXIT);
        adaptive.reset();
        assert_eq!(adaptive.mode, DepthMode::Min);
    }
}
