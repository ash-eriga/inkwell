//! Online per-depth group cost model with fill-pressure adjustment.

use super::{to_f64, CurveUpdate, DrafterKind, MAX_CTRL_DRAFTS};

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Endpoint { Fresh, Stale }

/// EWMA weight for per-depth wall-time measurements.
const COST_EMA: f64 = 0.25;
/// EWMA weight for the fill-fraction tracker.
const FILL_EMA: f64 = 0.25;
/// EWMA weight for the online fill-cost slope (ms per fill-row).
const FILL_SLOPE_EMA: f64 = 0.12;
/// Asymmetric Huber upper bound (fraction of predicted latency) so a single
/// heavy-tailed random SSD stall cannot blow up `t_ema[k]` relative to neighbors.
const HUBER_HI_FRAC: f64 = 0.35;
/// Asymmetric Huber lower bound (fraction of predicted latency), kept wide so
/// warm-cache recovery after cold SSD stalls remains fast.
const HUBER_LO_FRAC: f64 = 0.75;
/// Minimum Huber residual radius (ms) for fast depths.
const HUBER_MIN_MS: f64 = 8.0;
/// Maximum allowed fill-cost slope (ms per unit `fill_frac * rows`).
const MAX_FILL_SLOPE_MS: f64 = 200.0;
/// Minimum fill-row delta required before updating `fill_slope_ms`.
const MIN_FILL_DELTA_ROWS: f64 = 0.12;
/// Effective-sample-size cap for weighted PAVA (`N_eff ~= (2 - COST_EMA) / COST_EMA = 7`).
const MAX_EFF_WEIGHT: u32 = 8;
/// Precision discount applied to stale depths during PAVA pooling.
const STALE_WEIGHT_FACTOR: f64 = 0.25;

#[derive(Debug, Clone)]
pub(super) struct CostModel {
    pub(super) kind: DrafterKind,
    pub(super) max_drafts: usize,
    pub(super) draws_per_row: f64,
    pub(super) fill_ema: f64,
    /// Depth-normalized multiplicative fill anomaly (`1.0` in steady state),
    /// eliminating cross-depth expert-sharing bias between `k=0` and `k=4`.
    pub(super) fill_pressure_ema: f64,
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
            fill_pressure_ema: 1.0,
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

    #[cfg(test)]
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

    fn predict_raw(&self, k: usize) -> f64 {
        let rows = to_f64(k + 1);
        let d_frac = self.t_fill_ema[k] * (self.fill_pressure_ema - 1.0);
        let adj = (self.fill_slope_ms * rows * d_frac)
            .clamp(-0.25 * self.t_ema[k], 0.25 * self.t_ema[k]);
        (self.t_ema[k] + adj).max(0.1)
    }

    /// Pool Adjacent Violators Algorithm (weighted non-decreasing isotonic
    /// regression) over measured depths in `0..=cap`, then monotonically
    /// interpolate/extrapolate any unmeasured depths.
    ///
    /// Guarantees `proj[0] <= proj[1] <= ... <= proj[cap]` so random SSD noise
    /// can never invert `T(1) > T(3)` inside `plan_depth` or `decide_slot`.
    pub(super) fn projected_costs(
        &self,
        cap: usize,
        stale: [bool; MAX_CTRL_DRAFTS + 1],
    ) -> [f64; MAX_CTRL_DRAFTS + 1] {
        let cap = cap.min(self.max_drafts).min(MAX_CTRL_DRAFTS);
        let mut proj = [0.0_f64; MAX_CTRL_DRAFTS + 1];
        let mut measured = [false; MAX_CTRL_DRAFTS + 1];
        // Stack of pooled blocks: (start_k, end_k, weighted_sum, weight_sum).
        let mut blocks = [(0usize, 0usize, 0.0_f64, 0.0_f64); MAX_CTRL_DRAFTS + 1];
        let mut n_blocks = 0usize;

        for (k, slot_measured) in measured.iter_mut().enumerate().take(cap + 1) {
            if self.t_ema[k] <= 0.0 {
                continue;
            }
            *slot_measured = true;
            let y = self.predict_raw(k);
            let base_w = f64::from(self.t_count[k].clamp(1, MAX_EFF_WEIGHT));
            let w = if stale[k] { base_w * STALE_WEIGHT_FACTOR } else { base_w };
            blocks[n_blocks] = (k, k, y * w, w);
            n_blocks += 1;
            while n_blocks >= 2 {
                let prev = blocks[n_blocks - 2];
                let cur = blocks[n_blocks - 1];
                if prev.2 / prev.3 > cur.2 / cur.3 {
                    blocks[n_blocks - 2] = (prev.0, cur.1, prev.2 + cur.2, prev.3 + cur.3);
                    n_blocks -= 1;
                } else {
                    break;
                }
            }
        }

        if n_blocks == 0 {
            for (k, slot) in proj.iter_mut().enumerate().take(cap + 1) {
                *slot = 1.0 + 0.25 * to_f64(k);
            }
            return proj;
        }

        for &(lo, hi, wsum, w) in &blocks[..n_blocks] {
            let mean = (wsum / w).max(0.1);
            for k in lo..=hi {
                if measured[k] {
                    proj[k] = mean;
                }
            }
        }

        let avg_step = Self::avg_step_from_projected(&proj, measured, cap, self.kind);
        // Fill gaps between measured slots first (strictly monotone by construction).
        let first_m = (0..=cap).find(|&k| measured[k]).unwrap_or(0);
        let last_m = (0..=cap).rev().find(|&k| measured[k]).unwrap_or(cap);
        for k in first_m..=last_m {
            if measured[k] {
                continue;
            }
            let l = (0..k).rev().find(|&j| measured[j]).unwrap_or(first_m);
            let u = ((k + 1)..=cap).find(|&j| measured[j]).unwrap_or(last_m);
            let t = to_f64(k - l) / to_f64(u - l);
            proj[k] = (proj[l] + t * (proj[u] - proj[l])).clamp(proj[l], proj[u]);
        }
        // Extrapolate upward above last measured depth.
        for k in (last_m + 1)..=cap {
            proj[k] = (proj[last_m] + avg_step * to_f64(k - last_m)).max(proj[k - 1]);
        }
        // Extrapolate downward below first measured depth in descending order
        // so `proj[0] <= proj[1] <= ... <= proj[first_m]` holds identically.
        for k in (0..first_m).rev() {
            let est = if self.kind == DrafterKind::Block && k == 0 {
                proj[first_m] * 0.65
            } else {
                (proj[first_m] - avg_step * to_f64(first_m - k)).max(0.5 * proj[first_m])
            };
            proj[k] = est.max(0.1).min(proj[k + 1]);
        }
        proj
    }

    fn avg_step_from_projected(
        proj: &[f64; MAX_CTRL_DRAFTS + 1],
        measured: [bool; MAX_CTRL_DRAFTS + 1],
        cap: usize,
        kind: DrafterKind,
    ) -> f64 {
        let start = usize::from(kind == DrafterKind::Block);
        let mut sum = 0.0;
        let mut count = 0.0;
        let mut ref_ms = 0.0;
        let mut prev: Option<(usize, f64)> = None;
        for j in 0..=cap {
            if !measured[j] {
                continue;
            }
            if ref_ms <= 0.0 {
                ref_ms = proj[j];
            }
            if j < start {
                continue;
            }
            let c = proj[j];
            if let Some((pj, pc)) = prev {
                let step = (c - pc) / to_f64(j - pj);
                if step > 0.0 && step < ref_ms {
                    sum += step;
                    count += 1.0;
                }
            }
            prev = Some((j, c));
        }
        let ref_ms = ref_ms.max(0.1);
        if count > 0.0 {
            (sum / count).max(0.02 * ref_ms)
        } else {
            0.18 * ref_ms
        }
    }

    fn avg_step_ms(&self, proj: &[f64; MAX_CTRL_DRAFTS + 1], cap: usize) -> f64 {
        let mut measured = [false; MAX_CTRL_DRAFTS + 1];
        for (k, m) in measured.iter_mut().enumerate().take(cap.min(self.max_drafts) + 1) {
            *m = self.t_ema[k] > 0.0;
        }
        Self::avg_step_from_projected(proj, measured, cap.min(self.max_drafts), self.kind)
    }

    /// Marginal time cost (ms) of adding draft slot `k` (`k in 1..=max_drafts`)
    /// from the PAVA-projected monotone cost curve.
    /// For [`DrafterKind::Block`], `k == 1` subtracts the already-paid fixed
    /// trunk cost `T_trunk` while keeping any exposed row-1 verify/fill cost.
    #[cfg(test)]
    pub(super) fn marginal_step_cost_ms(
        &self,
        k: usize,
        proj: &[f64; MAX_CTRL_DRAFTS + 1],
        cur: Endpoint,
        prev: Endpoint,
        cap: usize,
    ) -> f64 {
        let k = k.clamp(1, self.max_drafts.max(1));
        let t0 = proj[0];
        let avg_step = self.avg_step_ms(proj, cap);
        // If either endpoint is stale (e.g. measured during cold SSD warmup),
        // avoid differencing a fresh warm depth against a stale cold sample.
        if cur == Endpoint::Stale || prev == Endpoint::Stale {
            return avg_step.max(0.02 * t0);
        }
        // Minimum marginal-step sanity floor suppresses flat pooled steps and
        // finite-sample jitter while preserving real nonlinear cliffs.
        let floor = (0.20 * avg_step).max(0.02 * t0);
        if self.kind == DrafterKind::Block && k == 1 {
            if self.t_ema[1] > 0.0 && self.t_ema[0] > 0.0 {
                let raw = proj[1] - t0 - self.trunk_estimate_ms();
                return raw.max(floor);
            }
            return avg_step.max(floor);
        }
        (proj[k] - proj[k - 1]).max(floor)
    }

    /// Telescoping multi-step cost `T_proj(to) - T_proj(from)` for Bellman
    /// lookahead, avoiding double-counting floors on flat pooled PAVA segments.
    pub(super) fn window_cost_ms(
        &self,
        from: usize,
        to: usize,
        proj: &[f64; MAX_CTRL_DRAFTS + 1],
        stale: [bool; MAX_CTRL_DRAFTS + 1],
        cap: usize,
    ) -> f64 {
        let span = to.saturating_sub(from);
        if span == 0 {
            return 0.0;
        }
        let t0 = proj[0];
        let avg_step = self.avg_step_ms(proj, cap);
        if stale[from] || stale[to] {
            return avg_step.max(0.02 * t0) * to_f64(span);
        }
        let floor = (0.20 * avg_step).max(0.02 * t0) * to_f64(span);
        let mut raw = proj[to] - proj[from];
        if self.kind == DrafterKind::Block && from == 0 && self.t_ema[to] > 0.0 && self.t_ema[0] > 0.0 {
            raw -= self.trunk_estimate_ms();
        }
        raw.max(floor)
    }

    /// Format raw and PAVA-projected cost curves for one-line telemetry.
    pub(super) fn format_curves(&self, stale: [bool; MAX_CTRL_DRAFTS + 1]) -> (String, String) {
        let raw: Vec<String> = (0..=self.max_drafts)
            .map(|k| if self.t_ema[k] > 0.0 { format!("{:.1}", self.t_ema[k]) } else { "-".to_owned() })
            .collect();
        let p = self.projected_costs(self.max_drafts, stale);
        let proj: Vec<String> = (0..=self.max_drafts)
            .map(|k| format!("{:.1}", p[k]))
            .collect();
        (raw.join(","), proj.join(","))
    }

    /// Update an auxiliary latency EMA with mild asymmetric Huber clamping so a
    /// single SSD stall cannot corrupt `t_draft_ema` or `t_trunk_ms`.
    fn update_aux_ema(slot: &mut f64, sample: f64) {
        if *slot < 0.0 {
            *slot = sample;
            return;
        }
        let delta_hi = (HUBER_HI_FRAC * *slot).max(HUBER_MIN_MS);
        let delta_lo = (HUBER_LO_FRAC * *slot).max(HUBER_MIN_MS);
        let clamped = (*slot + (sample - *slot).clamp(-delta_lo, delta_hi)).max(0.1);
        let w = if clamped < *slot * 0.75 { 0.50 } else { COST_EMA };
        *slot = *slot * (1.0 - w) + clamped * w;
    }

    /// Update fill fraction, optional fixed trunk/draft latency, per-depth cost
    /// EMA (with fill-adjusted Huber residual clamping), and online fill-cost
    /// slope. Returns the Huber-clamped `total_ms` if valid.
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
        // Track symmetric depth-normalized fill anomaly relative to depth `k`'s
        // own baseline so cross-row expert reuse (higher per-row fill at k=0
        // than k=4) and symmetric fill jitter stay zero-mean unbiased.
        if self.t_count[k] >= 1 && self.t_fill_ema[k] > 0.05 {
            let rel = ((frac - self.t_fill_ema[k]) / self.t_fill_ema[k]).clamp(-0.75, 0.75);
            self.fill_pressure_ema =
                self.fill_pressure_ema * (1.0 - FILL_EMA) + (1.0 + rel) * FILL_EMA;
        }
        if let Some(d_ms) = draft_ms.filter(|v| v.is_finite() && *v > 0.0) {
            Self::update_aux_ema(&mut self.t_draft_ema[k], d_ms);
        }
        if let Some(trunk) = trunk_ms.filter(|v| v.is_finite() && *v > 0.0) {
            Self::update_aux_ema(&mut self.t_trunk_ms, trunk);
        }
        if !(total_ms.is_finite() && total_ms > 0.0) {
            return None;
        }
        if matches!(curve, CurveUpdate::Skip) {
            return Some(total_ms);
        }
        let ms = if self.t_ema[k] > 0.0 {
            let d_fill_rows = rows * (frac - self.t_fill_ema[k]);
            let fill_pred = (self.t_ema[k] + self.fill_slope_ms * d_fill_rows)
                .clamp(0.5 * self.t_ema[k], 2.0 * self.t_ema[k]);
            let resid = total_ms - fill_pred;
            let delta_hi = (HUBER_HI_FRAC * fill_pred).max(HUBER_MIN_MS);
            let delta_lo = (HUBER_LO_FRAC * fill_pred).max(HUBER_MIN_MS);
            let robust = (fill_pred + resid.clamp(-delta_lo, delta_hi)).max(0.1);
            let is_stall_outlier = resid > delta_hi;
            if self.t_count[k] >= 2
                && d_fill_rows.abs() >= MIN_FILL_DELTA_ROWS
                && !(is_stall_outlier && d_fill_rows.abs() < 0.20)
            {
                let slope = ((robust - self.t_ema[k]) / d_fill_rows).clamp(0.0, MAX_FILL_SLOPE_MS);
                self.fill_slope_ms =
                    self.fill_slope_ms * (1.0 - FILL_SLOPE_EMA) + slope * FILL_SLOPE_EMA;
            }
            robust
        } else {
            total_ms
        };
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
