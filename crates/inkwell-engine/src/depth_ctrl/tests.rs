use super::*;

fn no_sigs() -> [SlotSignal; MAX_CTRL_DRAFTS] {
    [SlotSignal::default(); MAX_CTRL_DRAFTS]
}

fn obs(drafts: usize, accepted: usize, fills: u64, total_ms: f64) -> GroupObs {
    GroupObs {
        drafts,
        accepted,
        fills,
        total_ms,
        draft_ms: None,
        trunk_ms: None,
        skip_cost_curve: false,
        signals: no_sigs(),
    }
}

fn obs_block(
    drafts: usize,
    accepted: usize,
    fills: u64,
    total_ms: f64,
    trunk_ms: f64,
    signals: [SlotSignal; MAX_CTRL_DRAFTS],
) -> GroupObs {
    GroupObs {
        drafts,
        accepted,
        fills,
        total_ms,
        draft_ms: None,
        trunk_ms: Some(trunk_ms),
        skip_cost_curve: false,
        signals,
    }
}

#[test]
fn survival_math_and_expected_tokens_are_exact() {
    let mut ctrl = DepthController::new(DrafterKind::Sequential, 4, 320);
    for i in 0..40 {
        let accepted = match i % 10 {
            0..=3 => 2,
            4..=7 => 1,
            _ => 0,
        };
        ctrl.observe(&obs(4, accepted, 400, 100.0));
    }
    let e0 = ctrl.expected_tokens(0);
    let e1 = ctrl.expected_tokens(1);
    let e2 = ctrl.expected_tokens(2);
    let e3 = ctrl.expected_tokens(3);
    assert!((e0 - 1.0).abs() < 1e-12);
    assert!((e1 - 1.8).abs() < 0.08, "e1={e1}");
    assert!((e2 - 2.2).abs() < 0.12, "e2={e2}");
    assert!(e3 - e2 < 0.15, "e2={e2}, e3={e3}");
}

#[test]
fn censoring_does_not_count_unreached_slots_as_misses() {
    let mut ctrl = DepthController::new(DrafterKind::Sequential, 4, 320);
    for _ in 0..20 {
        ctrl.observe(&obs(4, 0, 400, 80.0));
    }
    assert!(ctrl.alpha_pos[0].attempts > 10.0);
    assert!(ctrl.alpha_pos[1].attempts < 1e-9);
    assert!(ctrl.alpha_pos[2].attempts < 1e-9);
    assert!(ctrl.alpha_pos[3].attempts < 1e-9);

    for _ in 0..10 {
        ctrl.observe(&obs(2, 2, 400, 60.0));
    }
    assert!(ctrl.alpha_pos[1].attempts > 5.0);
    assert!(ctrl.alpha_pos[2].attempts < 1e-9);
    assert!(ctrl.alpha_pos[3].attempts < 1e-9);
    assert!(ctrl.cond_alpha(1, SlotSignal::default()) > 0.85);
}

#[test]
fn drops_to_zero_under_severe_fill_pressure_and_recovers() {
    let mut ctrl = DepthController::new(DrafterKind::Sequential, 4, 320);
    for _ in 0..12 {
        ctrl.observe(&obs(0, 0, 200, 20.0));
        ctrl.observe(&obs(1, 0, 400, 45.0));
        ctrl.observe(&obs(2, 0, 600, 70.0));
        ctrl.observe(&obs(3, 0, 800, 95.0));
        ctrl.observe(&obs(4, 0, 1000, 120.0));
    }
    // Warmup already saw k=0..4; plan_depth must pick 0 (not probe).
    let ch = ctrl.plan_depth(4);
    assert_eq!(ch, DepthChoice { depth: 0, probe: false });

    let mut saw_probe = false;
    for _ in 0..REPROBE_FROM_ZERO + 2 {
        let choice = ctrl.plan_depth(4);
        if choice.probe && choice.depth > 0 {
            saw_probe = true;
            break;
        }
        ctrl.observe(&obs(0, 0, 200, 20.0));
    }
    assert!(saw_probe, "controller parked at k=0 must periodically reprobe");

    for _ in 0..30 {
        ctrl.observe(&obs(4, 4, 100, 32.0));
        ctrl.observe(&obs(3, 3, 90, 29.0));
        ctrl.observe(&obs(2, 2, 80, 26.0));
        ctrl.observe(&obs(1, 1, 70, 23.0));
        ctrl.observe(&obs(0, 0, 60, 20.0));
    }
    assert_eq!(ctrl.plan_depth(4).depth, 4);
}

#[test]
fn block_drafter_handles_non_convex_trunk_cost() {
    let mut ctrl = DepthController::new(DrafterKind::Block, 3, 320);
    let sig_hi = [SlotSignal { conf: Some(0.85), max_prob: Some(0.85), entropy: Some(0.3) }; MAX_CTRL_DRAFTS];
    for i in 0..24 {
        let accepted = match i % 10 {
            0..=2 => 3,
            3..=4 => 2,
            5..=6 => 1,
            _ => 0,
        };
        ctrl.observe(&obs_block(3, accepted, 400, 44.0, 15.0, sig_hi));
        ctrl.observe(&obs_block(2, accepted.min(2), 300, 41.0, 15.0, sig_hi));
        ctrl.observe(&obs_block(1, accepted.min(1), 200, 38.0, 15.0, sig_hi));
        ctrl.observe(&obs(0, 0, 100, 20.0));
    }
    assert_eq!(ctrl.plan_depth(3).depth, 3);
    let m1 = ctrl.marginal_step_cost_ms(1);
    assert!(m1 < 6.0, "expected sunk trunk excluded from marginal slot 1 cost, got {m1}");
}

#[test]
fn intra_block_slot_clipping_uses_confidence_and_probes_censored_bins() {
    let mut ctrl = DepthController::new(DrafterKind::Block, 3, 320);
    let low_sig = SlotSignal { conf: Some(0.05), max_prob: Some(0.10), entropy: Some(2.4) };
    let high_sig = SlotSignal { conf: Some(0.95), max_prob: Some(0.92), entropy: Some(0.2) };
    for _ in 0..20 {
        let mut sigs = no_sigs();
        sigs[0] = high_sig;
        sigs[1] = low_sig;
        ctrl.observe(&obs_block(2, 1, 300, 30.0, 3.0, sigs));
        ctrl.observe(&obs(0, 0, 100, 20.0));
        let mut sigs_hi = no_sigs();
        sigs_hi[0] = high_sig;
        sigs_hi[1] = high_sig;
        ctrl.observe(&obs_block(2, 2, 300, 30.0, 3.0, sigs_hi));
        ctrl.observe(&obs_block(1, 1, 200, 26.0, 3.0, [high_sig; MAX_CTRL_DRAFTS]));
    }

    let d0 = ctrl.decide_slot(0, 1.0, high_sig, 3);
    assert!(matches!(d0, SlotDecision::Extend { probe: false, .. }));
    let s1 = match d0 {
        SlotDecision::Extend { survival, .. } => survival,
        SlotDecision::Clip => 0.0,
    };
    let d1_hi = ctrl.decide_slot(1, s1, high_sig, 3);
    assert!(matches!(d1_hi, SlotDecision::Extend { probe: false, .. }));

    let mut clips = 0;
    let mut probes = 0;
    for _ in 0..SLOT_PROBE_EVERY {
        match ctrl.decide_slot(1, s1, low_sig, 3) {
            SlotDecision::Clip => clips += 1,
            SlotDecision::Extend { probe: true, .. } => probes += 1,
            SlotDecision::Extend { probe: false, .. } => panic!("low conf should clip"),
        }
    }
    assert_eq!(clips, SLOT_PROBE_EVERY - 1);
    assert_eq!(probes, 1);
}

#[test]
fn converges_to_oracle_depth_across_sequential_regimes() {
    let alphas = [0.80_f64, 0.70, 0.30, 0.20];
    let costs = [20.0_f64, 26.0, 33.0, 44.0, 58.0];
    let fills = [100_u64, 200, 340, 560, 820];

    let mut ctrl = DepthController::new(DrafterKind::Sequential, 4, 320);
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        f64::from(u32::try_from(seed >> 32).unwrap_or(0)) / f64::from(u32::MAX)
    };
    let mut steady_choices = [0usize; 5];
    for step in 0..400 {
        let choice = ctrl.plan_depth(4);
        let k = choice.depth;
        let mut accepted = 0usize;
        for &a in alphas.iter().take(k) {
            if next_u() < a {
                accepted += 1;
            } else {
                break;
            }
        }
        ctrl.observe(&obs(k, accepted, fills[k], costs[k]));
        if step >= 150 && !choice.probe {
            steady_choices[k] += 1;
        }
    }
    let dominant = steady_choices
        .iter()
        .enumerate()
        .max_by_key(|(_, &c)| c)
        .map_or(0, |(k, _)| k);
    assert_eq!(dominant, 2, "expected convergence to oracle k=2, got {steady_choices:?}");
}

#[test]
fn fill_slope_reacts_immediately_to_fill_spike() {
    let mut ctrl = DepthController::new(DrafterKind::Sequential, 4, 320);
    for _ in 0..10 {
        ctrl.observe(&obs(3, 2, 192, 30.0));
        ctrl.observe(&obs(3, 2, 512, 60.0));
        ctrl.observe(&obs(0, 0, 48, 20.0));
    }
    let base_pred = ctrl.predict_cost_ms(3);
    for _ in 0..6 {
        ctrl.observe(&obs(0, 0, 160, 28.0));
    }
    let spike_pred = ctrl.predict_cost_ms(3);
    assert!(spike_pred > base_pred + 5.0, "expected fill spike to raise k=3 prediction: {base_pred} -> {spike_pred}");
}

#[test]
fn confidence_score_prefers_exp_neg_entropy_over_conf_head() {
    let sig = SlotSignal { conf: Some(0.90), max_prob: Some(0.75), entropy: Some(1.0) };
    let score = sig.confidence_score().expect("score");
    assert!((score - (-1.0_f64).exp()).abs() < 1e-12, "got {score}");
    let greedy_sig = SlotSignal { conf: Some(0.42), max_prob: None, entropy: None };
    assert!((greedy_sig.confidence_score().expect("greedy conf") - 0.42).abs() < 1e-12);
}

#[test]
fn skip_cost_curve_protects_anchor_baseline_after_trunk_clip() {
    let mut ctrl = DepthController::new(DrafterKind::Block, 3, 320);
    ctrl.observe(&obs(0, 0, 100, 50.0));
    ctrl.observe(&GroupObs {
        drafts: 0,
        accepted: 0,
        fills: 100,
        total_ms: 99.0,
        draft_ms: Some(5.0),
        trunk_ms: None,
        skip_cost_curve: true,
        signals: no_sigs(),
    });
    assert!((ctrl.measured_ms(0).expect("t0") - 50.0).abs() < 1e-12);
}

#[test]
fn single_lucky_k0_sample_cannot_lock_in_clip_to_zero() {
    let mut ctrl = DepthController::new(DrafterKind::Block, 4, 320);
    // Single abnormally fast k=0 sample (35 ms) vs slow cold k=1 (95 ms)
    // would yield R_0 * ΔT_1 = (1/35) * 56 = 1.60 > 1.0 if clipping fired early!
    ctrl.observe(&obs(0, 0, 80, 35.0));
    ctrl.observe(&obs(1, 1, 200, 95.0));
    ctrl.observe(&obs(2, 1, 260, 100.0));
    ctrl.observe(&obs(3, 2, 300, 105.0));
    ctrl.observe(&obs(4, 2, 360, 130.0));
    let sig = SlotSignal { conf: Some(0.9), max_prob: Some(0.9), entropy: Some(0.1) };
    let dec = ctrl.decide_slot(0, 1.0, sig, 4);
    assert!(matches!(dec, SlotDecision::Extend { .. }), "must not clip slot 0 on sparse warmup samples: {dec:?}");
}

#[test]
fn cold_start_poisoned_tail_gets_probed_and_recovers() {
    let mut ctrl = DepthController::new(DrafterKind::Block, 4, 320);
    let sig_hi = SlotSignal { conf: Some(0.9), max_prob: Some(0.9), entropy: Some(0.1) };
    // Simulate poisoned cold-SSD warmup at k=2,3,4 vs warm k=1.
    for _ in 0..4 {
        ctrl.observe(&obs(0, 0, 100, 60.0));
        ctrl.observe(&obs_block(1, 1, 180, 75.0, 4.0, [sig_hi; MAX_CTRL_DRAFTS]));
        ctrl.observe(&obs_block(2, 1, 250, 220.0, 4.0, [sig_hi; MAX_CTRL_DRAFTS]));
        ctrl.observe(&obs_block(3, 2, 300, 350.0, 4.0, [sig_hi; MAX_CTRL_DRAFTS]));
        ctrl.observe(&obs_block(4, 2, 360, 380.0, 4.0, [sig_hi; MAX_CTRL_DRAFTS]));
    }
    // Age k=2,3,4 by running only k=1.
    for _ in 0..STALE_DEPTH_GROUPS {
        ctrl.observe(&obs_block(1, 1, 180, 70.0, 4.0, [sig_hi; MAX_CTRL_DRAFTS]));
    }
    let choice = ctrl.plan_depth(4);
    assert!(choice.probe && choice.depth >= 2, "stale tail must be probed: {choice:?}");
    // Scheduled probe must NOT be overruled by decide_slot clipping.
    let low_sig = SlotSignal { conf: Some(0.05), max_prob: Some(0.05), entropy: Some(3.0) };
    assert!(matches!(ctrl.decide_slot(1, 0.2, low_sig, 4), SlotDecision::Extend { probe: true, .. }));
    // When k=3 refreshes on warm cache, fast downward recovery drops it dramatically.
    ctrl.observe(&obs_block(3, 2, 260, 88.0, 4.0, [sig_hi; MAX_CTRL_DRAFTS]));
    assert!(ctrl.measured_ms(3).expect("t3") < 230.0);
}

#[test]
fn bellman_lookahead_extends_through_subadditive_step_to_cheap_tail() {
    // Reproduces measured qwen4_dfly2_code cost shape:
    // T = [57.7, 82.4, 100.2, 101.9, 120.3] -> ΔT = [20.7, 17.8, 1.7, 18.4]
    let mut ctrl = DepthController::new(DrafterKind::Block, 4, 320);
    let sig_hi = SlotSignal { conf: Some(0.9), max_prob: Some(0.9), entropy: Some(0.1) };
    let sig_mid = SlotSignal { conf: Some(0.55), max_prob: Some(0.55), entropy: Some(0.6) };
    for i in 0..24 {
        let acc = match i % 4 { 0 | 1 => 3, 2 => 2, _ => 1 };
        ctrl.observe(&obs(0, 0, 100, 57.7));
        ctrl.observe(&obs_block(1, acc.min(1), 180, 82.4, 4.0, [sig_hi; MAX_CTRL_DRAFTS]));
        ctrl.observe(&obs_block(2, acc.min(2), 260, 100.2, 4.0, [sig_hi; MAX_CTRL_DRAFTS]));
        ctrl.observe(&obs_block(3, acc.min(3), 300, 101.9, 4.0, [sig_hi; MAX_CTRL_DRAFTS]));
        ctrl.observe(&obs_block(4, acc.min(4), 360, 120.3, 4.0, [sig_hi; MAX_CTRL_DRAFTS]));
    }
    // Slot 1 survival ~0.46 would fail a 1-step check if R*ΔT_2 = 0.47, but
    // k=3 only adds 1.7 ms so the 2-step lookahead MUST extend!
    // At s_2 = 0.72 * 0.55 = 0.396: myopic 1-step clips (0.396 < R* * 17.8 = 0.568),
    // while 2-step Bellman lookahead extends (0.396 * 1.67 = 0.661 > R* * 19.5 = 0.622)!
    let dec = ctrl.decide_slot(1, 0.72, sig_mid, 4);
    assert!(matches!(dec, SlotDecision::Extend { probe: false, .. }), "lookahead must reach cheap k=3: {dec:?}");
}

#[test]
fn pava_projects_observed_pathological_native_code_curve_and_picks_k_ge_3() {
    // Replays the exact inverted Desktop SSD-paging telemetry from qwen4_native_code:
    // t_ms = [52.5, 91.7, 106.9, 88.7, 100.7], alpha = [0.80, 0.80, 0.80, 0.75].
    let mut ctrl = DepthController::new(DrafterKind::Sequential, 4, 320);
    let target_t = [52.5_f64, 91.7, 106.9, 88.7, 100.7];
    let alphas = [0.80_f64, 0.80, 0.80, 0.75];
    for step in 0..40 {
        for (k, &t_ms) in target_t.iter().enumerate() {
            // Exact per-slot hit pattern producing alpha=[0.80, 0.80, 0.80, 0.75].
            let accepted = if k == 0 {
                0
            } else {
                let mut a = 0;
                for (j, &p) in alphas.iter().enumerate().take(k) {
                    let hits = if (p - 0.80).abs() < 1e-6 {
                        ((step + j) % 5) != 0
                    } else {
                        ((step + j) % 4) != 0
                    };
                    if hits { a += 1; } else { break; }
                }
                a
            };
            ctrl.observe(&obs(k, accepted, 150 * (k as u64 + 1), t_ms));
        }
    }
    let proj = ctrl.cost.projected_costs(4, ctrl.stale_mask());
    for w in proj.windows(2) {
        assert!(w[0] <= w[1] + 1e-12, "PAVA must be monotone non-decreasing: {proj:?}");
    }
    assert!((proj[2] - 97.8).abs() < 1.0 && (proj[3] - 97.8).abs() < 1.0, "expected k=2/3 pooled near 97.8: {proj:?}");
    let ch = ctrl.plan_depth(4);
    assert!(ch.depth >= 3, "must pick k>=3 instead of parking at k=0/1 on inverted noise: {ch:?} proj={proj:?}");
    let sig_hi = SlotSignal { conf: Some(0.85), max_prob: Some(0.85), entropy: Some(0.2) };
    let dec0 = ctrl.decide_slot(0, 1.0, sig_hi, 4);
    assert!(matches!(dec0, SlotDecision::Extend { .. }), "must not clip slot 0 to k=0 when alpha_1=0.80: {dec0:?}");

    // Also verify the observed DFly2 code inversion [50.2, 106.2, 77.5, 127.5, 121.8].
    let mut dfly = DepthController::new(DrafterKind::Block, 4, 320);
    for (k, &t) in [50.2_f64, 106.2, 77.5, 127.5, 121.8].iter().enumerate() {
        for _ in 0..8 {
            dfly.observe(&obs_block(k, k.min(2), 160 * (k as u64 + 1), t, 5.3, no_sigs()));
        }
    }
    let dproj = dfly.cost.projected_costs(4, dfly.stale_mask());
    for w in dproj.windows(2) {
        assert!(w[0] <= w[1] + 1e-12, "DFly2 PAVA must be monotone: {dproj:?}");
    }
    assert!((dproj[1] - dproj[2]).abs() < 1e-9);
    assert!((dproj[3] - dproj[4]).abs() < 1e-9);
}

#[test]
fn huber_clamped_ema_absorbs_single_300ms_ssd_stall() {
    // Even on sample #1 (right after one warm sample), a 300ms stall must be damped.
    let mut early = DepthController::new(DrafterKind::Sequential, 4, 320);
    early.observe(&obs(1, 1, 200, 50.0));
    early.observe(&obs(1, 1, 200, 300.0));
    let t1_early = early.measured_ms(1).expect("t1");
    assert!(t1_early < 58.0, "single 300ms stall blew up early t_ema[1]: {t1_early}");

    // Steady-state clean curve hit by a single 300ms stall at k=1.
    let mut ctrl = DepthController::new(DrafterKind::Sequential, 4, 320);
    let clean = [45.0_f64, 55.0, 65.0, 75.0, 85.0];
    for _ in 0..12 {
        for (k, &t) in clean.iter().enumerate() {
            ctrl.observe(&obs(k, k.min(3), 160 * (k as u64 + 1), t));
        }
    }
    ctrl.observe(&obs(1, 1, 320, 300.0));
    let t1 = ctrl.measured_ms(1).expect("t1");
    assert!(t1 < 63.0, "Huber EMA should damp 300ms stall on k=1: {t1}");
    assert!(ctrl.cost.fill_slope_ms < 20.0, "SSD stall must not poison fill_slope_ms: {}", ctrl.cost.fill_slope_ms);
    let proj = ctrl.cost.projected_costs(4, ctrl.stale_mask());
    for w in proj.windows(2) {
        assert!(w[0] <= w[1] + 1e-12, "projected curve must stay monotone: {proj:?}");
    }
}

#[test]
fn pava_downweights_stale_cold_depth_against_fresh_warm_depth() {
    let mut ctrl = DepthController::new(DrafterKind::Block, 4, 320);
    for _ in 0..8 {
        ctrl.observe(&obs(0, 0, 120, 50.0));
        ctrl.observe(&obs_block(1, 1, 200, 105.0, 5.0, no_sigs()));
        ctrl.observe(&obs_block(2, 2, 260, 75.0, 5.0, no_sigs()));
        ctrl.observe(&obs_block(3, 2, 320, 95.0, 5.0, no_sigs()));
        ctrl.observe(&obs_block(4, 3, 380, 115.0, 5.0, no_sigs()));
    }
    // Age k=1 past STALE_DEPTH_GROUPS while keeping k=2 fresh.
    for _ in 0..=STALE_DEPTH_GROUPS {
        ctrl.observe(&obs_block(2, 2, 260, 75.0, 5.0, no_sigs()));
    }
    let proj = ctrl.cost.projected_costs(4, ctrl.stale_mask());
    assert!(proj[1] <= proj[2] + 1e-12, "proj must be monotone: {proj:?}");
    assert!(proj[1] < 85.0, "fresh k=2 must dominate stale k=1 in weighted PAVA: {proj:?}");
}

#[test]
fn high_alpha_k0_lockin_reprobes_quickly() {
    let mut ctrl = DepthController::new(DrafterKind::Sequential, 4, 320);
    for _ in 0..8 {
        ctrl.observe(&obs(0, 0, 120, 40.0));
        for k in 1..=4usize {
            let kf = f64::from(u32::try_from(k).expect("1..=4"));
            ctrl.observe(&obs(k, k, 200 * (k as u64 + 1), 160.0 + 20.0 * kf));
        }
    }
    // Confirm plan_depth initially prefers k=0 under extreme inflated draft costs.
    assert_eq!(ctrl.plan_depth(4), DepthChoice { depth: 0, probe: false });
    let mut probed_at = None;
    for i in 0..REPROBE_FROM_ZERO {
        let ch = ctrl.plan_depth(4);
        if ch.probe && ch.depth > 0 {
            probed_at = Some(i);
            break;
        }
        ctrl.observe(&obs(0, 0, 120, 40.0));
    }
    let step = probed_at.expect("high alpha_1 must reprobe quickly from k=0");
    assert!(step <= REPROBE_FROM_ZERO_HIGH_ALPHA, "took too long to reprobe: {step}");
}

#[test]
fn pava_unmeasured_interpolation_is_monotone() {
    let mut ctrl = DepthController::new(DrafterKind::Block, 4, 320);
    for _ in 0..4 {
        ctrl.observe(&obs_block(2, 2, 240, 100.0, 5.0, no_sigs()));
        ctrl.observe(&obs_block(4, 2, 360, 80.0, 5.0, no_sigs()));
    }
    let proj = ctrl.cost.projected_costs(4, ctrl.stale_mask());
    for w in proj.windows(2) {
        assert!(w[0] <= w[1] + 1e-12, "unmeasured interpolation must stay monotone: {proj:?}");
    }
}

#[test]
fn cross_row_expert_sharing_does_not_inflate_deep_projected_costs() {
    // Models real MoE cross-row reuse: per-row fill fraction is structurally
    // higher at k=0 (0.55) than at k=4 (0.25).
    let mut ctrl = DepthController::new(DrafterKind::Block, 4, 320);
    let per_row_frac = [0.55_f64, 0.42, 0.34, 0.28, 0.25];
    let costs = [50.0_f64, 70.0, 88.0, 104.0, 120.0];
    for _ in 0..20 {
        for k in 0..=4usize {
            let kf = f64::from(u32::try_from(k).expect("0..=4"));
            #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let fills = (per_row_frac[k] * 320.0 * (kf + 1.0)) as u64;
            ctrl.observe(&obs_block(k, k.min(2), fills, costs[k], 5.0, no_sigs()));
        }
    }
    let proj = ctrl.cost.projected_costs(4, ctrl.stale_mask());
    for (k, &t) in costs.iter().enumerate() {
        assert!(
            (proj[k] - t).abs() < 6.0,
            "cross-row expert sharing biased proj[{k}]={} away from t={t}",
            proj[k]
        );
    }
}

#[test]
fn warmup_bounds_unavailable_depths_under_repeated_short_proposals() {
    let mut ctrl = DepthController::new(DrafterKind::Sequential, 3, 320);
    let mut planned = Vec::new();
    let mut saw_zero = false;
    let mut saw_cost_based = false;
    for _ in 0..16 {
        let ch = ctrl.plan_depth(3);
        planned.push(ch);
        if ch.depth == 0 {
            saw_zero = true;
            ctrl.observe(&obs(0, 0, 120, 40.0));
        } else {
            // Simulate paged Inkling proposer stopping after 1 draft at cutoff.
            ctrl.observe(&obs(1, 1, 200, 48.0));
        }
        if !ch.probe {
            saw_cost_based = true;
            break;
        }
    }
    assert!(saw_zero, "warmup must reach serial k=0 probe: {planned:?}");
    assert!(saw_cost_based, "warmup must exit to cost-based selection: {planned:?}");
    let zero_idx = planned.iter().position(|c| c.depth == 0).expect("zero probe");
    let cost_idx = planned.iter().position(|c| !c.probe).expect("cost-based choice");
    assert_eq!(zero_idx, 1, "expected interleaved serial probe right after first anchor attempt: {planned:?}");
    assert_eq!(cost_idx, 7, "expected 3 anchor + 3 serial + 1 unseen(2) before cost-based selection: {planned:?}");
    assert_eq!(planned[6], DepthChoice { depth: 2, probe: true });
    assert_eq!(ctrl.cost.t_count[0], 3);
    assert_eq!(ctrl.cost.t_count[1], 5);
    assert_eq!(ctrl.cost.t_count[2], 0);
    assert_eq!(ctrl.cost.t_count[3], 0);

    // Also verify unseen loop is bounded when depth 0 is never observed either.
    let mut unobserved = DepthController::new(DrafterKind::Sequential, 3, 320);
    let mut exited = false;
    for i in 0..12 {
        let ch = unobserved.plan_depth(3);
        if i >= 7 && !ch.probe {
            exited = true;
            break;
        }
        unobserved.observe(&obs(1, 0, 200, 50.0));
    }
    assert!(exited, "warmup must terminate even if neither k=3 nor k=0 is observed");
}

#[test]
fn tail_reprobe_takes_priority_over_older_stale_depth() {
    let mut ctrl = DepthController::new(DrafterKind::Sequential, 4, 320);
    for _ in 0..8 {
        ctrl.observe(&obs(0, 0, 100, 50.0));
        ctrl.observe(&obs(1, 1, 150, 55.0));
        ctrl.observe(&obs(2, 0, 250, 120.0));
        ctrl.observe(&obs(3, 0, 350, 160.0));
        ctrl.observe(&obs(4, 0, 450, 200.0));
    }
    // Make k=4 strictly older than k=2 while keeping k=1 optimal (best_k = 1).
    ctrl.since_seen = [0, 0, REPROBE_TAIL, 0, REPROBE_TAIL + 6];
    ctrl.since_probed = ctrl.since_seen;
    assert_eq!(ctrl.plan_depth(4), DepthChoice { depth: 2, probe: true });

    // Once k=2 is refreshed, the stalest remaining depth (k=4) is probed next.
    ctrl.observe(&obs(2, 0, 250, 120.0));
    assert_eq!(ctrl.plan_depth(4), DepthChoice { depth: 4, probe: true });
}

#[test]
fn short_proposals_do_not_starve_normal_selection_or_serial_refresh() {
    let mut ctrl = DepthController::new(DrafterKind::Sequential, 3, 320);
    let mut choices = Vec::with_capacity(100);
    for _ in 0..100 {
        let ch = ctrl.plan_depth(3);
        choices.push(ch);
        if ch.depth == 0 {
            ctrl.observe(&obs(0, 0, 120, 40.0));
        } else {
            // Proposer stops at 1 draft regardless of requested depth (2 or 3).
            ctrl.observe(&obs(1, 1, 200, 48.0));
        }
    }
    let after_stale = &choices[STALE_DEPTH_GROUPS as usize..];
    let normal_count = after_stale.iter().filter(|c| !c.probe).count();
    let serial_refresh_count = after_stale
        .iter()
        .filter(|c| **c == DepthChoice { depth: 0, probe: true })
        .count();
    let depth3_probes = after_stale
        .iter()
        .filter(|c| **c == DepthChoice { depth: 3, probe: true })
        .count();
    assert!(normal_count > 50, "normal choices must resume after stale threshold: {normal_count} in {after_stale:?}");
    assert!(serial_refresh_count >= 1, "serial refresh (k=0) must not be starved: {after_stale:?}");
    assert!(depth3_probes <= 4, "unreachable depth 3 must back off between probes: {depth3_probes}");
}

#[test]
fn skip_cost_curve_keeps_acceptance_while_skipping_timing() {
    let mut ctrl = DepthController::new(DrafterKind::Sequential, 3, 320);
    ctrl.observe(&obs(1, 0, 180, 50.0));
    let before_t1 = ctrl.measured_ms(1).expect("t1");
    let before_hits = ctrl.alpha_pos[0].hits;
    ctrl.observe(&GroupObs {
        drafts: 1,
        accepted: 1,
        fills: 220,
        total_ms: 140.0,
        draft_ms: None,
        trunk_ms: None,
        skip_cost_curve: true,
        signals: no_sigs(),
    });
    assert!((ctrl.measured_ms(1).expect("t1") - before_t1).abs() < 1e-12);
    assert!(ctrl.alpha_pos[0].hits > before_hits);
}

#[test]
fn should_skip_cost_curve_excludes_partial_dfly2_and_native_clips() {
    assert!(!should_skip_cost_curve(DrafterKind::Sequential, 0, 0, 0));
    assert!(!should_skip_cost_curve(DrafterKind::Block, 0, 0, 0));
    assert!(!should_skip_cost_curve(DrafterKind::Sequential, 2, 2, 2));
    assert!(!should_skip_cost_curve(DrafterKind::Block, 2, 2, 0));
    assert!(!should_skip_cost_curve(DrafterKind::Sequential, 2, 1, 1));
    assert!(should_skip_cost_curve(DrafterKind::Block, 2, 0, 0));
    assert!(should_skip_cost_curve(DrafterKind::Block, 2, 1, 0));
    assert!(should_skip_cost_curve(DrafterKind::Sequential, 2, 0, 1));
    assert!(should_skip_cost_curve(DrafterKind::Sequential, 2, 1, 2));
}
