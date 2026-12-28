//! Host checks plus the GPU parity and acceptance test for `DFlash` 2.

use std::path::Path;

use inkwell_core::runtime_config::startup_var;
use inkwell_sampler::{apply_penalties, Penalties};

use super::super::mtp::SpecMode;
use super::super::InklingEngine;
use super::load::ring_cap;
use super::sample::{best_of, penalize};
use super::{TOP_K, WINDOW};

const N_GEN: usize = 64;
const MAX_K: usize = 7;
const PROMPTS: [(&str, &str); 4] = [
    ("code", "Write a concise Rust function that parses a CSV line with quoted fields."),
    ("math", "Solve step by step: A train leaves station A at 60 km/h. Two hours later, a second train leaves station A in the same direction at 90 km/h. How many hours after the second train departs will it catch up, and how far from station A?"),
    ("prose", "Explain in clear plain English why coastal cities have milder winters and cooler summers than inland cities at the same latitude."),
    ("json", "Return a JSON object describing 5 planets in the solar system with keys name, mass_earth, moons, and has_rings."),
];

#[test]
fn context_ring_covers_the_window_or_the_whole_context() {
    assert_eq!(ring_cap(4096), WINDOW + 16);
    assert_eq!(ring_cap(1024), 1032);
    assert_eq!(ring_cap(8), 64);
}

#[test]
fn best_candidate_prefers_the_first_tie() {
    let mut scores = [0f32; TOP_K];
    scores[3] = 2.0;
    scores[9] = 2.0;
    let (best, prob) = best_of(&scores);
    assert_eq!(best, 3);
    let want = 1.0 / (2.0 + 14.0 * (-2.0f32).exp());
    assert!((prob - want).abs() < 1e-6, "{prob} vs {want}");
}

#[test]
fn candidate_penalties_match_a_full_vocabulary_row() {
    let ids: Vec<u32> = (0..16).map(|i| i * 5 + 2).collect();
    // Token 2 leaves the window; 7 repeats inside it; 1 is not a candidate.
    let hist = [2u32, 7, 1, 7, 12];
    let pen = Penalties { repeat: 1.3, frequency: 0.2, presence: 0.4, last_n: 4 };
    let mut scores = [0f32; TOP_K];
    let mut full = vec![0f32; 100];
    for (i, &id) in (0u8..).zip(&ids) {
        let v = f32::from(i) - 4.5;
        scores[usize::from(i)] = v;
        full[id as usize] = v;
    }
    penalize(&mut scores, &ids, &hist, &pen);
    apply_penalties(&mut full[..], &hist, &pen);
    for (score, &id) in scores.iter().zip(&ids) {
        assert_eq!(score.to_bits(), full[id as usize].to_bits(), "token {id}");
    }
}

fn ratio(num: usize, den: usize) -> f64 {
    let f = |v: usize| f64::from(u32::try_from(v).expect("small count"));
    f(num) / f(den)
}

/// Fresh session with everything but the last prompt token prefilled.
fn restart(eng: &mut InklingEngine, prompt: &[u32]) -> u32 {
    let (seed, head) = prompt.split_last().expect("non-empty prompt");
    eng.reset();
    eng.prefill(head).expect("prefill");
    *seed
}

/// Acceptance curve + mean draft latency (ms) against the live greedy target.
fn emit_by_k(eng: &mut InklingEngine, prompt: &[u32], target: &[u32], k_req: usize) -> ([f64; MAX_K + 1], f64) {
    let positions = target.len() - MAX_K;
    let mut hist = [0usize; MAX_K + 1];
    let mut cur = restart(eng, prompt);
    let mut draft_ms = 0.0f64;
    for i in 0..positions {
        let drafter = eng.mtp.as_ref().expect("drafter loaded");
        assert_eq!(drafter.ctx_pos(), eng.pos as usize, "drafter context out of step at {i}");
        let t0 = std::time::Instant::now();
        let drafts = drafter
            .propose(
                cur, k_req, MAX_K + 1, [0.0; 3], &eng.ws.embed, eng.ws.embed_off,
                &eng.ws.tok_norm, &eng.ws.unembed, eng.cfg.softcap, &mut eng.up, &eng.stream,
            )
            .expect("propose");
        draft_ms += t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(drafts.len(), k_req, "ungated proposal must fill k_req");
        let matched = drafts.iter().zip(&target[i..]).take_while(|(d, t)| d == t).count();
        hist[matched] += 1;
        cur = eng.step_greedy(cur).expect("target step");
        assert_eq!(cur, target[i], "target stream changed at {i}");
    }
    let curve = std::array::from_fn(|k| {
        let kept: usize = hist.iter().enumerate().map(|(m, n)| m.min(k) * n).sum();
        1.0 + ratio(kept, positions)
    });
    (curve, draft_ms / ratio(positions, 1))
}

#[test]
#[ignore = "requires local inkling model + drafter safetensors + GPU"]
fn spec_dflash2_vs_mtp_parity_and_acceptance() {
    std::env::set_var("INKWELL_INK_MTP_NB", "8");
    let dir = startup_var("INKWELL_MODEL_DIR")
        .unwrap_or_else(|_| "/home/ash/models/inkling".to_owned());
    let mut eng = InklingEngine::load(Path::new(&dir), 4096).expect("load inkling");
    let active_mode = eng.spec_cfg.mode;
    let label = match active_mode {
        SpecMode::DFlash2 => "dflash2",
        SpecMode::Mtp => "mtp",
        other => panic!("run with INKWELL_INK_SPEC=dflash2 or mtp, got {other:?}"),
    };
    let vram = eng.mtp.as_ref().map_or(0, |m| m.vram_bytes());
    eprintln!("[{label}] VRAM MiB: {:.2}", ratio(vram >> 10, 1024));

    let mut mean_curve = [0.0f64; MAX_K + 1];
    let mut mean_ms_k7 = 0.0f64;
    let mut mean_ms_k3 = 0.0f64;

    for (idx, (cat, text)) in PROMPTS.iter().enumerate() {
        let prompt = eng.tokenizer().encode(text);
        assert!(prompt.len() >= 2);
        eng.configure_spec_for_test(SpecMode::Off, 1).expect("spec off");
        let mut cur = restart(&mut eng, &prompt);
        let mut target = Vec::with_capacity(N_GEN + MAX_K);
        for _ in 0..N_GEN + MAX_K {
            cur = eng.step_greedy(cur).expect("reference step");
            target.push(cur);
        }
        if idx == 0 {
            for k in 1..=3 {
                eng.configure_spec_for_test(active_mode, k).expect("configure k");
                let mut cur = restart(&mut eng, &prompt);
                let mut got = Vec::with_capacity(N_GEN);
                let mut rounds = 0usize;
                while got.len() < N_GEN {
                    let step = eng.step_speculative_greedy(cur, N_GEN - got.len()).expect("spec step");
                    cur = *step.last().expect("a step emits at least one token");
                    got.extend(step);
                    rounds += 1;
                }
                assert_eq!(got, target[..N_GEN], "{label} k={k} diverged from serial greedy");
                eprintln!("[{label}] PASS {cat} k={k}: 64/64 exact | emit/rnd={:.2}", ratio(N_GEN, rounds));
            }
        }
        eng.configure_spec_for_test(active_mode, 3).expect("configure active");
        let (curve, ms_k7) = emit_by_k(&mut eng, &prompt, &target, MAX_K);
        let (_, ms_k3) = emit_by_k(&mut eng, &prompt, &target, 3);
        mean_ms_k7 += ms_k7;
        mean_ms_k3 += ms_k3;
        for k in 1..=MAX_K {
            mean_curve[k] += curve[k];
        }
        eprintln!(
            "[{label}] {cat}: k1={:.3} k2={:.3} k3={:.3} k4={:.3} k5={:.3} k6={:.3} k7={:.3} | draft_ms(k3)={ms_k3:.2} draft_ms(k7)={ms_k7:.2}",
            curve[1], curve[2], curve[3], curve[4], curve[5], curve[6], curve[7]
        );
    }
    let n = PROMPTS.len() as f64;
    eprintln!(
        "[{label}] MEAN(4 domains): k1={:.3} k2={:.3} k3={:.3} k4={:.3} k5={:.3} k6={:.3} k7={:.3} | draft_ms(k3)={:.2} draft_ms(k7)={:.2}",
        mean_curve[1] / n, mean_curve[2] / n, mean_curve[3] / n, mean_curve[4] / n,
        mean_curve[5] / n, mean_curve[6] / n, mean_curve[7] / n,
        mean_ms_k3 / n, mean_ms_k7 / n
    );
}
