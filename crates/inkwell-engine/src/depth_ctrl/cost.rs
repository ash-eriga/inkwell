//! Online per-depth group cost model with fill-pressure adjustment.

use super::{to_f64, CurveUpdate, DrafterKind, MAX_CTRL_DRAFTS};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Endpoint { Fresh, Stale }

/// EWMA weight for per-depth wall-time measurements.
const COST_EMA: f64 = 0.25;
/// EWMA weight for the fill-fraction tracker.
const FILL_EMA: f64 = 0.25;
/// EWMA weight for the online fill-cost slope (ms per fill-row).
const FILL_SLOPE_EMA: f64 = 0.15;
/// Mild upper cap on outlier group times relative to the running EMA.
const OUTLIER_HI: f64 = 4.0;
/// Mild lower cap on outlier group times relative to the running EMA.
const OUTLIER_LO: f64 = 0.25;
/// Maximum allowed fill-cost slope (ms per unit `fill_frac * rows`).
const MAX_FILL_SLOPE_MS: f64 = 400.0;

#[derive(Debug, Clone)]
pub(super) struct CostModel {
    pub(super) kind: DrafterKind,
    pub(super) max_drafts: usize,
    pub(super) draws_per_row: f64,
    pub(super) fill_ema: f64,
    pub(super) fill_slope_ms: f64,
    pub(super) t_ema: [f64; MAX_CTRL_DRAFTS + 1],
    pub(super) t_draft_ema: [f64; MAX_CTRL_DRAFTS + 1],
    pub(super) t_fill_ema: [f64; MAX_CTRL_DRAFTS + 1],
    pub(super) t_count: [u32; MAX_CTRL_DRAFTS + 1],
    pub(super) t_trunk_ms: f64,
}

impl CostModel {
    pub(super) fn new(kind: DrafterKind, max_drafts: usize, draws_per_row: f64) -> Self {
        Self {
            kind,
            max_drafts,
            draws_per_row,
            fill_ema: -1.0,
            fill_slope_ms: 0.0,
            t_ema: [-1.0; MAX_CTRL_DRAFTS + 1],
            t_draft_ema: [-1.0; MAX_CTRL_DRAFTS + 1],
            t_fill_ema: [0.0; MAX_CTRL_DRAFTS + 1],
            t_count: [0; MAX_CTRL_DRAFTS + 1],
            t_trunk_ms: -1.0,
        }
    }

    pub(super) fn fill_ema(&self) -> f64 {
        self.fill_ema.max(0.0)
    }

    pub(super) fn measured_ms(&self, k: usize) -> Option<f64> {
        let &v = self.t_ema.get(k)?;
        (v > 0.0).then_some(v)
    }

    /// Estimated fixed block-trunk latency (ms), derived with zero extra syncs
    /// from explicit `trunk_ms` or from `t_draft_ema[1]` / `t_draft_ema[2]`.
    pub(super) fn trunk_estimate_ms(&self) -> f64 {
        if self.t_trunk_ms >= 0.0 {
            return self.t_trunk_ms;
        }
        if self.t_draft_ema[1] > 0.0 && self.t_draft_ema[2] > 0.0 {
            return (2.0 * self.t_draft_ema[1] - self.t_draft_ema[2])
                .clamp(0.0, self.t_draft_ema[1]);
        }
        if self.t_draft_ema[1] > 0.0 {
            return 0.80 * self.t_draft_ema[1];
        }
        for k in 2..=self.max_drafts {
            if self.t_draft_ema[k] > 0.0 {
                return 0.65 * self.t_draft_ema[k];
            }
        }
        0.0
    }

    /// Predict total group duration (ms) at depth `k` under current `fill_ema`.
    pub(super) fn predict_cost_ms(&self, k: usize) -> f64 {
        if k <= MAX_CTRL_DRAFTS && self.t_ema[k] > 0.0 {
            return self.predict_raw(k);
        }
        self.interpolate_cost_ms(k)
    }

    fn predict_raw(&self, k: usize) -> f64 {
        let rows = to_f64(k + 1);
        let adj = self.fill_slope_ms * rows * (self.fill_ema() - self.t_fill_ema[k]);
        (self.t_ema[k] + adj).max(0.5 * self.t_ema[k]).max(0.1)
    }

    fn interpolate_cost_ms(&self, k: usize) -> f64 {
        let min_search = usize::from(self.kind == DrafterKind::Block && k >= 1);
        let mut lower: Option<(usize, f64)> = None;
        let mut upper: Option<(usize, f64)> = None;
        for j in min_search..=self.max_drafts {
            if self.t_ema[j] <= 0.0 {
                continue;
            }
            let c = self.predict_raw(j);
            if j < k {
                lower = Some((j, c));
            } else if j > k && upper.is_none() {
                upper = Some((j, c));
            }
        }
        match (lower, upper) {
            (Some((l, cl)), Some((u, cu))) => {
                let t = to_f64(k - l) / to_f64(u - l);
                (cl + t * (cu - cl)).max(0.1)
            }
            (Some((l, cl)), None) => {
                let slope = self.avg_marginal_step_ms(cl);
                (cl + slope * to_f64(k - l)).max(0.1)
            }
            (None, Some((u, cu))) => {
                if self.kind == DrafterKind::Block && k == 0 {
                    (cu * 0.65).max(0.1)
                } else {
                    let slope = self.avg_marginal_step_ms(cu);
                    (cu - slope * to_f64(u - k)).max(0.5 * cu).max(0.1)
                }
            }
            (None, None) => 1.0 + 0.25 * to_f64(k),
        }
    }

    fn avg_marginal_step_ms(&self, ref_ms: f64) -> f64 {
        let start = usize::from(self.kind == DrafterKind::Block);
        let mut sum = 0.0;
        let mut count = 0.0;
        let mut prev: Option<(usize, f64)> = None;
        for j in start..=self.max_drafts {
            if self.t_ema[j] <= 0.0 {
                continue;
            }
            let c = self.predict_raw(j);
            if let Some((pj, pc)) = prev {
                let step = (c - pc) / to_f64(j - pj);
                if step > 0.0 && step < ref_ms {
                    sum += step;
                    count += 1.0;
                }
            }
            prev = Some((j, c));
        }
        if count > 0.0 {
            (sum / count).max(0.02 * ref_ms)
        } else {
            0.18 * ref_ms
        }
    }

    /// Marginal time cost (ms) of adding draft slot `k` (`k in 1..=max_drafts`).
    /// For [`DrafterKind::Block`], `k == 1` subtracts the already-paid fixed
    /// trunk cost `T_trunk` while keeping any exposed row-1 verify/fill cost.
    pub(super) fn marginal_step_cost_ms(&self, k: usize, cur: Endpoint, prev: Endpoint) -> f64 {
        let k = k.clamp(1, self.max_drafts.max(1));
        let t0 = self.predict_cost_ms(0);
        let avg_step = self.avg_marginal_step_ms(t0);
        // If either endpoint is stale (e.g. measured during cold SSD warmup),
        // avoid differencing a fresh warm depth against a stale cold sample.
        if cur == Endpoint::Stale || prev == Endpoint::Stale {
            return avg_step.max(0.02 * t0);
        }
        // Mild floor suppresses finite-sample jitter inversions (e.g. T[2] < T[1])
        // while preserving real nonlinear cliffs (e.g. NP4+NP1 split at k=4).
        let floor = (0.20 * avg_step).max(0.02 * t0);
        if self.kind == DrafterKind::Block && k == 1 {
            if self.t_ema[1] > 0.0 && self.t_ema[0] > 0.0 {
                let raw = self.predict_cost_ms(1) - t0 - self.trunk_estimate_ms();
                return raw.max(floor);
            }
            return avg_step.max(floor);
        }
        (self.predict_cost_ms(k) - self.predict_cost_ms(k - 1)).max(floor)
    }

    /// Update fill fraction, optional fixed trunk/draft latency, per-depth cost
    /// EMA, and online fill-cost slope. Returns the winsorized `total_ms` if valid.
    pub(super) fn update(
        &mut self,
        k: usize,
        fills: u64,
        total_ms: f64,
        draft_ms: Option<f64>,
        trunk_ms: Option<f64>,
        curve: CurveUpdate,
    ) -> Option<f64> {
        let rows = to_f64(k + 1);
        #[expect(clippy::cast_precision_loss, reason = "fill counters are small relative to 2^52")]
        let fills_f = fills as f64;
        let frac = if self.draws_per_row > 0.0 {
            (fills_f / (self.draws_per_row * rows)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if self.fill_ema < 0.0 {
            self.fill_ema = frac;
        } else {
            self.fill_ema = self.fill_ema * (1.0 - FILL_EMA) + frac * FILL_EMA;
        }
        if let Some(d_ms) = draft_ms.filter(|v| v.is_finite() && *v > 0.0) {
            self.t_draft_ema[k] = if self.t_draft_ema[k] < 0.0 {
                d_ms
            } else {
                self.t_draft_ema[k] * (1.0 - COST_EMA) + d_ms * COST_EMA
            };
        }
        if let Some(trunk) = trunk_ms.filter(|v| v.is_finite() && *v > 0.0) {
            self.t_trunk_ms = if self.t_trunk_ms < 0.0 {
                trunk
            } else {
                self.t_trunk_ms * (1.0 - COST_EMA) + trunk * COST_EMA
            };
        }
        if !(total_ms.is_finite() && total_ms > 0.0) {
            return None;
        }
        if matches!(curve, CurveUpdate::Skip) {
            return Some(total_ms);
        }
        let ms = if self.t_count[k] >= 2 && self.t_ema[k] > 0.0 {
            total_ms.clamp(self.t_ema[k] * OUTLIER_LO, self.t_ema[k] * OUTLIER_HI)
        } else {
            total_ms
        };
        if self.t_count[k] >= 2 && self.t_ema[k] > 0.0 {
            let d_fill_rows = rows * (frac - self.t_fill_ema[k]);
            if d_fill_rows.abs() >= 0.08 {
                let slope = ((ms - self.t_ema[k]) / d_fill_rows).clamp(0.0, MAX_FILL_SLOPE_MS);
                self.fill_slope_ms =
                    self.fill_slope_ms * (1.0 - FILL_SLOPE_EMA) + slope * FILL_SLOPE_EMA;
            }
        }
        if self.t_ema[k] < 0.0 {
            self.t_ema[k] = ms;
            self.t_fill_ema[k] = frac;
        } else {
            // Fast downward recovery when OS page cache warms up after a cold stall.
            let w = if ms < self.t_ema[k] * 0.75 { 0.50 } else { COST_EMA };
            self.t_ema[k] = self.t_ema[k] * (1.0 - w) + ms * w;
            self.t_fill_ema[k] = self.t_fill_ema[k] * (1.0 - w) + frac * w;
        }
        self.t_count[k] = self.t_count[k].saturating_add(1);
        Some(ms)
    }
}
