//! End-to-end GPU parity and timing tests for Inkling speculative decoding.

use std::path::Path;
use std::time::Instant;

use inkwell_core::runtime_config::startup_var;

use super::super::mtp::SpecMode;
use super::super::InklingEngine;

#[test]
#[ignore = "loads /home/ash/models/inkling on GPU; run explicitly with --ignored"]
fn spec_end_to_end_parity_and_timing() {
    const VOCAB: usize = 200_058;
    const N_GEN: usize = 16;
    const PROMPT: &str = "Write a concise Rust function that parses a CSV line with quoted fields.";

    let model_dir = startup_var("INKWELL_MODEL_DIR")
        .unwrap_or_else(|_| "/home/ash/models/inkling".to_owned());
    let mut eng = InklingEngine::load(Path::new(&model_dir), 4096).expect("load inkling");
    let prompt_ids = eng.tokenizer().encode(PROMPT);
    assert!(prompt_ids.len() >= 2, "prompt encoded too short: {}", prompt_ids.len());
    let prefill_ids = &prompt_ids[..prompt_ids.len() - 1];
    let seed_tok = prompt_ids[prompt_ids.len() - 1];

    let argmax = |logits: &[f32]| -> u32 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        u32::try_from(best_i).expect("vocab fits u32")
    };

    // 1. Serial B=1 ground truth (full FP32 logits + argmax tokens)
    eng.reset();
    eng.prefill(prefill_ids).expect("prefill b=1");
    let mut ref_logits: Vec<Vec<f32>> = Vec::with_capacity(N_GEN);
    let mut ref_toks: Vec<u32> = Vec::with_capacity(N_GEN);
    let mut cur = seed_tok;
    for _ in 0..N_GEN {
        let logits = eng.step_logits(cur).expect("step_logits");
        assert_eq!(logits.len(), VOCAB);
        let next = argmax(&logits);
        ref_toks.push(next);
        ref_logits.push(logits);
        cur = next;
    }

    // 2. Enable speculative verifier (max_b = 4) and report VRAM overhead
    eng.enable_spec(4).expect("enable_spec(4)");
    #[expect(clippy::cast_precision_loss, reason = "VRAM MiB display only")]
    let spec_mib = eng.spec_vram_bytes() as f64 / (1024.0 * 1024.0);
    eprintln!("[spec e2e] SpecState VRAM (max_b=4, ctx=4096): {spec_mib:.2} MiB");

    // 3. Bit-exact parity with deliberate wrong drafts forcing partial accepts + rollback
    for bsz in [2usize, 3, 4] {
        eng.reset();
        eng.prefill(prefill_ids).expect("re-prefill");
        let mut t = 0usize;
        let mut round = 0usize;
        while t < N_GEN {
            let rem = N_GEN - t;
            let cur_b = bsz.min(rem);
            let anchor = if t == 0 { seed_tok } else { ref_toks[t - 1] };
            let mut block = Vec::with_capacity(cur_b);
            block.push(anchor);

            // Force partial-accept rollbacks at different offsets across rounds.
            let inject_at = if cur_b >= 2 {
                match (bsz, round % 4) {
                    (2 | 3 | 4, 0) => Some(1),
                    (3 | 4, 1) => Some(2),
                    (4, 2) => Some(3),
                    _ => None,
                }
            } else {
                None
            };
            for j in 1..cur_b {
                let good = ref_toks[t + j - 1];
                let tok = if inject_at == Some(j) {
                    (good + 17) % u32::try_from(VOCAB).expect("vocab fits u32")
                } else {
                    good
                };
                block.push(tok);
            }
            let emit = inject_at.unwrap_or(cur_b);
            if cur_b == 1 {
                let got = eng.step_logits(anchor).expect("single tail step");
                if let Some(i) = (0..VOCAB).find(|&i| got[i].to_bits() != ref_logits[t][i].to_bits()) {
                    panic!(
                        "bsz={bsz} tail t={t} logit diff at [{i}]: got={} ({:#x}) want={} ({:#x})",
                        got[i], got[i].to_bits(), ref_logits[t][i], ref_logits[t][i].to_bits()
                    );
                }
                assert_eq!(argmax(&got), ref_toks[t], "bsz={bsz} tail token mismatch at t={t}");
                t += 1;
            } else {
                let got_all = eng.verify_block_logits(&block).expect("verify_block_logits");
                assert_eq!(got_all.len(), cur_b * VOCAB);
                for j in 0..emit {
                    let row = &got_all[j * VOCAB..(j + 1) * VOCAB];
                    let want = &ref_logits[t + j];
                    if let Some(i) = (0..VOCAB).find(|&i| row[i].to_bits() != want[i].to_bits()) {
                        if round == 0 && j == 0 {
                            let _ = eng.debug_bisect_verify_row0(prefill_ids, &block);
                        }
                        panic!(
                            "bsz={bsz} round={round} t={} row={j} (emit={emit}/{cur_b}) logit diff at [{i}]: got={} ({:#x}) want={} ({:#x})",
                            t + j, row[i], row[i].to_bits(), want[i], want[i].to_bits()
                        );
                    }
                    assert_eq!(
                        argmax(row),
                        ref_toks[t + j],
                        "bsz={bsz} round={round} t={} row={j} token mismatch",
                        t + j
                    );
                }
                eng.rollback_spec(emit).expect("rollback_spec");
                t += emit;
            }
            round += 1;
        }
        eprintln!("[spec e2e] PASS bsz={bsz}: 0 bit diffs across all {N_GEN} tokens ({round} rounds w/ rollbacks)");
    }

    // 4. Silicon verify(B) timing over 8 warm rounds (2 warmup rounds)
    let warm = 2usize;
    let meas = 8usize;
    let mut b1_ms = 0.0f64;
    for bsz in [1usize, 2, 3, 4] {
        eng.reset();
        eng.prefill(prefill_ids).expect("timing prefill");
        let (_, _, h0, m0, fb0) = eng.pool_stats();
        let mut t = 0usize;
        for _ in 0..warm {
            if bsz == 1 {
                let _ = eng.step_greedy(if t == 0 { seed_tok } else { ref_toks[t - 1] }).expect("warm b1");
                t += 1;
            } else {
                let mut blk = Vec::with_capacity(bsz);
                blk.push(if t == 0 { seed_tok } else { ref_toks[t - 1] });
                for j in 1..bsz {
                    blk.push(ref_toks[(t + j - 1) % N_GEN]);
                }
                let _ = eng.verify_block_greedy(&blk).expect("warm verify");
                t = (t + bsz).min(N_GEN - bsz);
            }
        }
        let t0 = Instant::now();
        let mut cur_t = 0usize;
        for _ in 0..meas {
            if bsz == 1 {
                let _ = eng.step_greedy(ref_toks[cur_t % N_GEN]).expect("meas b1");
                cur_t += 1;
            } else {
                let mut blk = Vec::with_capacity(bsz);
                for j in 0..bsz {
                    blk.push(ref_toks[(cur_t + j) % N_GEN]);
                }
                let _ = eng.verify_block_greedy(&blk).expect("meas verify");
                cur_t += bsz;
            }
        }
        #[expect(clippy::cast_precision_loss, reason = "small timing denominators")]
        let ms_round = t0.elapsed().as_secs_f64() * 1000.0 / meas as f64;
        #[expect(clippy::cast_precision_loss, reason = "bsz in 1..=4")]
        let ms_row = ms_round / bsz as f64;
        let (_, _, h1, m1, fb1) = eng.pool_stats();
        if bsz == 1 {
            b1_ms = ms_round;
        }
        let ideal_speedup = b1_ms / ms_row;
        #[expect(clippy::cast_precision_loss, reason = "fill byte MiB display only")]
        let fill_mib = (fb1 - fb0) as f64 / (1024.0 * 1024.0);
        eprintln!(
            "[spec timing] B={bsz}: {ms_round:.2} ms/round | {ms_row:.2} ms/row | max_speedup={ideal_speedup:.2}x | hits={} misses={} fill_MiB={fill_mib:.1}",
            h1 - h0,
            m1 - m0,
        );
    }
}

#[test]
#[ignore = "loads /home/ash/models/inkling + mtp.safetensors on GPU; run explicitly with --ignored"]
fn spec_mtp_and_ngram_bit_exact_parity() {
    const N_GEN: usize = 64;
    const PROMPT: &str = "Write a concise Rust function that parses a CSV line with quoted fields.";

    let model_dir = startup_var("INKWELL_MODEL_DIR")
        .unwrap_or_else(|_| "/home/ash/models/inkling".to_owned());
    let mut eng = InklingEngine::load(Path::new(&model_dir), 4096).expect("load inkling");
    let prompt_ids = eng.tokenizer().encode(PROMPT);
    assert!(prompt_ids.len() >= 2);
    let prefill_ids = &prompt_ids[..prompt_ids.len() - 1];
    let seed_tok = prompt_ids[prompt_ids.len() - 1];

    // 1. Serial B=1 reference (64 tokens)
    eng.configure_spec_for_test(SpecMode::Off, 1).expect("spec off");
    eng.reset();
    eng.prefill(prefill_ids).expect("prefill ref");
    let t0 = Instant::now();
    let mut ref_toks = Vec::with_capacity(N_GEN);
    let mut id = seed_tok;
    for _ in 0..N_GEN {
        let next = eng.step_greedy(id).expect("b1 step");
        ref_toks.push(next);
        id = next;
    }
    let b1_ms = t0.elapsed().as_secs_f64() * 1000.0;
    #[expect(clippy::cast_precision_loss, reason = "display only")]
    let b1_tps = N_GEN as f64 / (b1_ms / 1000.0);
    eprintln!("[spec e2e] Serial B=1: {N_GEN} toks in {b1_ms:.1} ms ({b1_tps:.2} tok/s)");

    // 2. Test N-gram (k=1,2,3) first (0 MiB extra VRAM), then reload with
    // `INKWELL_INK_SPEC=mtp` so `ExpertPool` sizes around MTP cleanly (no OOM).
    eng.enable_spec(4).expect("enable_spec(4)");
    let run_mode = |eng: &mut InklingEngine, label: &str, mode: SpecMode| {
        for k in [1usize, 2, 3] {
            eng.configure_spec_for_test(mode, k).expect("configure mode");
            eng.reset();
            eng.prefill(prefill_ids).expect("prefill spec");
            let mut got = Vec::with_capacity(N_GEN);
            let mut cur = seed_tok;
            let mut rounds = 0usize;
            let mut draft_ms = 0.0f64;
            let mut verify_ms = 0.0f64;
            let wall0 = Instant::now();
            while got.len() < N_GEN {
                let rem = N_GEN - got.len();
                let td0 = Instant::now();
                let drafts = eng.propose_drafts(cur, rem.saturating_sub(1)).expect("propose");
                draft_ms += td0.elapsed().as_secs_f64() * 1000.0;
                let tv0 = Instant::now();
                let emit_toks = if drafts.is_empty() {
                    vec![eng.step_greedy(cur).expect("miss b1")]
                } else {
                    let mut blk = Vec::with_capacity(1 + drafts.len());
                    blk.push(cur);
                    blk.extend_from_slice(&drafts);
                    let verdicts = eng.verify_block_greedy(&blk).expect("verify");
                    let mut acc = 0usize;
                    while acc < drafts.len() && verdicts[acc] == drafts[acc] {
                        acc += 1;
                    }
                    let em = acc + 1;
                    eng.rollback_spec(em).expect("rollback");
                    eng.ngram.extend(&blk[..em]);
                    if let Some(mut mtp) = eng.mtp.take() {
                        let tap = mtp.tap_buf();
                        let stride = mtp.max_b() * 2304;
                        let res = mtp.ctx_append(&tap, stride, em, &eng.stream);
                        eng.mtp = Some(mtp);
                        res.expect("ctx_append");
                    }
                    let mut step_out = Vec::with_capacity(em);
                    step_out.extend_from_slice(&drafts[..acc]);
                    step_out.push(verdicts[acc]);
                    step_out
                };
                verify_ms += tv0.elapsed().as_secs_f64() * 1000.0;
                rounds += 1;
                for tok in emit_toks {
                    got.push(tok);
                    cur = tok;
                    if got.len() == N_GEN {
                        break;
                    }
                }
            }
            let total_ms = wall0.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(got, ref_toks, "{label} k={k} diverged from serial B=1");
            #[expect(clippy::cast_precision_loss, reason = "display only")]
            let emit_avg = N_GEN as f64 / rounds as f64;
            #[expect(clippy::cast_precision_loss, reason = "display only")]
            let tps = N_GEN as f64 / (total_ms / 1000.0);
            eprintln!(
                "[spec e2e] PASS {label:5} k={k}: 64/64 exact | emit/rnd={emit_avg:.2} | draft={draft_ms:.1} ms | verify={verify_ms:.1} ms | total={total_ms:.1} ms ({tps:.2} tok/s)"
            );
        }
    };
    run_mode(&mut eng, "ngram", SpecMode::Ngram);
    drop(eng);

    std::env::set_var("INKWELL_INK_SPEC", "mtp");
    let mut eng_mtp = InklingEngine::load(Path::new(&model_dir), 4096).expect("reload inkling with mtp");
    eng_mtp.enable_spec(4).expect("enable_spec(4) mtp");
    eng_mtp.configure_spec_for_test(SpecMode::Mtp, 2).expect("load mtp");
    #[expect(clippy::cast_precision_loss, reason = "display only")]
    let mtp_mib = eng_mtp.mtp.as_ref().map_or(0, |m| m.vram_bytes()) as f64 / (1024.0 * 1024.0);
    eprintln!("[spec e2e] MTP VRAM (host markov_w1, shared scratch, F16 KV): {mtp_mib:.2} MiB");
    run_mode(&mut eng_mtp, "mtp", SpecMode::Mtp);
}

#[test]
#[ignore = "loads /home/ash/models/inkling on GPU; run explicitly with --ignored"]
fn spec_sampled_block_verify_ab() {
    use inkwell_sampler::{Penalties, Rng, Sampler, SamplerScratch};

    const N_GEN: usize = 128;
    const PROMPTS: &[&str] = &[
        "Write a concise Rust function that parses a CSV line with quoted fields and escaped quotes.",
        "Explain how TCP congestion control balances throughput and packet loss in modern networks.",
    ];
    const SEEDS: &[u64] = &[42, 137];

    let model_dir = startup_var("INKWELL_MODEL_DIR")
        .unwrap_or_else(|_| "/home/ash/models/inkling".to_owned());
    let mut eng = InklingEngine::load(Path::new(&model_dir), 4096).expect("load inkling");
    let mode = eng.spec_cfg.mode;
    eprintln!("[ink ab] spec mode={mode:?} max_k={}", eng.spec_cfg.max_k);
    let sampler = Sampler { top_k: 20, top_p: 0.95, min_p: 0.0, temperature: 0.8 };
    let penalties = Penalties { repeat: 1.0, frequency: 0.0, presence: 0.0, last_n: 0 };

    for block_verify in [false, true] {
        eng.block_verify = block_verify;
        let label = if block_verify { "block" } else { "tokenwise" };
        let mut tot_toks = 0usize;
        let mut tot_rounds = 0usize;
        let mut tot_accepted = 0usize;
        let mut tot_ms = 0.0f64;
        for &prompt in PROMPTS {
            let prompt_ids = eng.tokenizer().encode(prompt);
            let prefill_ids = &prompt_ids[..prompt_ids.len() - 1];
            let seed_tok = prompt_ids[prompt_ids.len() - 1];
            for &seed in SEEDS {
                eng.reset();
                eng.prefill(prefill_ids).expect("prefill");
                let mut rng = Rng::new(seed);
                let mut scratch = SamplerScratch::new(64);
                let mut recent = prompt_ids.clone();
                let mut cur = seed_tok;
                let mut gen = 0usize;
                let mut rounds = 0usize;
                let mut accepted = 0usize;
                let t0 = Instant::now();
                while gen < N_GEN {
                    let out = eng
                        .step_speculative_sampled(
                            cur, N_GEN - gen, &sampler, &penalties, &mut rng, &mut scratch, &recent,
                        )
                        .expect("step_speculative_sampled");
                    assert!(!out.is_empty());
                    rounds += 1;
                    accepted += out.len() - 1;
                    gen += out.len();
                    cur = *out.last().expect("non-empty");
                    recent.extend_from_slice(&out);
                }
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                tot_toks += gen;
                tot_rounds += rounds;
                tot_accepted += accepted;
                tot_ms += ms;
                #[expect(clippy::cast_precision_loss, reason = "benchmark display")]
                let tps = gen as f64 / (ms / 1000.0);
                #[expect(clippy::cast_precision_loss, reason = "benchmark display")]
                let acc_avg = accepted as f64 / rounds as f64;
                eprintln!("[ink ab] {label:9} seed={seed:3} gen={gen} rounds={rounds:3} acc/rnd={acc_avg:.3} emit/rnd={:.3} ms={ms:.1} tok/s={tps:.2}", gen as f64 / rounds as f64);
            }
        }
        #[expect(clippy::cast_precision_loss, reason = "benchmark display")]
        let tot_tps = tot_toks as f64 / (tot_ms / 1000.0);
        #[expect(clippy::cast_precision_loss, reason = "benchmark display")]
        let tot_acc = tot_accepted as f64 / tot_rounds as f64;
        #[expect(clippy::cast_precision_loss, reason = "benchmark display")]
        let tot_emit = tot_toks as f64 / tot_rounds as f64;
        eprintln!("[ink ab] SUMMARY {label:9}: toks={tot_toks} rounds={tot_rounds} acc/rnd={tot_acc:.4} emit/rnd={tot_emit:.4} total_ms={tot_ms:.1} tok/s={tot_tps:.2}");
    }
}

#[test]
#[ignore = "runs desktop paged bit-exact parity and throughput bench on GPU"]
fn desktop_arena_parity_and_bench() {
    let model_dir = startup_var("INKWELL_MODEL_DIR")
        .unwrap_or_else(|_| "/home/ash/models/inkling".to_owned());
    let mut eng = InklingEngine::load(Path::new(&model_dir), 4096).expect("load desktop inkling");
    assert!(eng.pool.is_paged(), "expected desktop paged mode");

    // 1. Bit-exact parity: speculative MTP vs serial B=1 (chunked prefill + decode + rollbacks).
    const PARITY_PROMPT: &str =
        "Write a concise Rust function that parses a CSV line with quoted fields.";
    const N_PARITY: usize = 32;
    let p_ids = eng.tokenizer().encode(PARITY_PROMPT);
    let prefill_ids = &p_ids[..p_ids.len() - 1];
    let seed = p_ids[p_ids.len() - 1];

    let saved_cfg = eng.spec_cfg;
    eng.configure_spec_for_test(SpecMode::Off, 1).expect("spec off");
    eng.reset();
    eng.prefill(prefill_ids).expect("prefill serial");
    let mut ref_toks = Vec::with_capacity(N_PARITY);
    let mut cur = seed;
    for _ in 0..N_PARITY {
        let nxt = eng.step_greedy(cur).expect("serial step");
        ref_toks.push(nxt);
        cur = nxt;
    }

    eng.spec_cfg = saved_cfg;
    eng.reset();
    eng.prefill(prefill_ids).expect("prefill spec");
    let mut got = Vec::with_capacity(N_PARITY);
    let mut cur = seed;
    let mut max_step = 0usize;
    while got.len() < N_PARITY {
        let step = eng.step_speculative_greedy(cur, (N_PARITY - got.len()).min(4)).expect("spec step");
        max_step = max_step.max(step.len());
        for tok in step {
            got.push(tok);
            cur = tok;
            if got.len() == N_PARITY { break; }
        }
    }
    assert!(max_step > 1, "expected multi-draft speculative round, max_step={max_step}");
    assert_eq!(got, ref_toks, "desktop arena speculative decode diverged from serial B=1");
    eprintln!("[bench] PASS parity: {N_PARITY}/{N_PARITY} exact vs serial B=1");

    // 2. Fair ABBA benchmark across the 4 diverse prompts (80 tok each) on the
    // exact same pool.cache bytes, GPU clocks, and SmartMemory state.
    let cache_bytes = eng.pool.cache.len();
    #[expect(clippy::cast_precision_loss, reason = "display only")]
    let cache_mib = cache_bytes as f64 / (1024.0 * 1024.0);
    eprintln!("[ab] pool.cache = {cache_mib:.1} MiB ({cache_bytes} bytes)");

    let prompts = [
        "Write a concise Rust function that parses a CSV line with quoted fields.",
        "Implement a Python function normalize_intervals(pairs) that merges overlapping integer intervals and returns sorted tuples.",
        "Explain briefly why LRU caches suffer from scan pollution and how two-queue or LFU admission prevents it.",
        "Fix the CSS bug in this HTML snippet so the navigation bar stays aligned horizontally on mobile screens:\n<nav style=\"display:block\"><a href=\"/\">Home</a><a href=\"/docs\">Docs</a></nav>",
    ];
    let n_gen = 80usize;
    let run_arm = |eng: &mut InklingEngine, label: &str, use_arena: bool| {
        if let super::super::residency::HostBacking::Paged(ph) = &mut eng.pool.host {
            let n_layers = ph.pager.nsl.len();
            ph.pager.map = vec![vec![None; 128]; n_layers];
            ph.pager.slot_expert = ph.pager.nsl.iter().map(|&n| vec![None; n]).collect();
            ph.pager.cnt.fill(0);
            ph.pager.arena = use_arena.then(|| crate::inkling_arena::GlobalArena::new(cache_bytes, n_layers));
            ph.pager.hits = 0;
            ph.pager.misses = 0;
            ph.pager.fill_bytes = 0;
            ph.pager.ssd_reads = 0;
        }
        if let Some(rows_bytes) = eng.pool.paged_desc_rows_bytes() {
            let _ = InklingEngine::h2d(&mut eng.up, &eng.stream, &[(eng.pool.desc_rows, rows_bytes)]);
            let _ = eng.stream.synchronize();
        }
        let avail0 = crate::smart_mem::available_bytes() / (1024 * 1024);
        let (mut tot_ms, mut tot_h, mut tot_m, mut tot_fb, mut tot_ssd) = (0.0f64, 0u64, 0u64, 0u64, 0u64);
        for (p_ix, prompt) in prompts.iter().enumerate() {
            eng.reset();
            let ids = eng.tokenizer().encode(prompt);
            let prefill_ids = &ids[..ids.len() - 1];
            let mut cur = ids[ids.len() - 1];
            eng.prefill(prefill_ids).expect("prefill");
            let mut gen = 0usize;
            let mut rounds = 0usize;
            let (_, _, h0, m0, fb0) = eng.pool_stats();
            let ssd0 = match &eng.pool.host {
                super::super::residency::HostBacking::Paged(ph) => ph.pager.ssd_reads,
                _ => 0,
            };
            let t0 = Instant::now();
            while gen < n_gen {
                let step = eng.step_speculative_greedy(cur, (n_gen - gen).min(4)).expect("spec step");
                rounds += 1;
                gen += step.len();
                cur = *step.last().expect("non-empty step");
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let (_, _, h1, m1, fb1) = eng.pool_stats();
            let ssd1 = match &eng.pool.host {
                super::super::residency::HostBacking::Paged(ph) => ph.pager.ssd_reads,
                _ => 0,
            };
            let (dh, dm, dfb, dssd) = (h1 - h0, m1 - m0, fb1 - fb0, ssd1 - ssd0);
            tot_ms += elapsed_ms;
            tot_h += dh;
            tot_m += dm;
            tot_fb += dfb;
            tot_ssd += dssd;
            #[expect(clippy::cast_precision_loss, reason = "display only")]
            let tps = gen as f64 / (elapsed_ms / 1000.0);
            #[expect(clippy::cast_precision_loss, reason = "display only")]
            let hr = dh as f64 / (dh + dm).max(1) as f64 * 100.0;
            #[expect(clippy::cast_precision_loss, reason = "display only")]
            let fb_mib = dfb as f64 / (1024.0 * 1024.0);
            eprintln!("[ab {label}] p={p_ix}: {gen} tok in {elapsed_ms:.1} ms ({tps:.2} tok/s), rnd={rounds}, hit={dh} miss={dm} ({hr:.1}%) fill_MiB={fb_mib:.1} ssd={dssd}");
        }
        let avail1 = crate::smart_mem::available_bytes() / (1024 * 1024);
        let smart_res = match &eng.pool.host {
            super::super::residency::HostBacking::Paged(ph) => ph.smart.as_ref().map_or(0, crate::smart_mem::SmartMemory::resident),
            _ => 0,
        };
        #[expect(clippy::cast_precision_loss, reason = "display only")]
        let avg_tps = (prompts.len() * n_gen) as f64 / (tot_ms / 1000.0);
        #[expect(clippy::cast_precision_loss, reason = "display only")]
        let avg_hr = tot_h as f64 / (tot_h + tot_m).max(1) as f64 * 100.0;
        #[expect(clippy::cast_precision_loss, reason = "display only")]
        let tot_mib = tot_fb as f64 / (1024.0 * 1024.0);
        eprintln!("[ab {label}] TOTAL: {} tok in {tot_ms:.1} ms ({avg_tps:.2} tok/s), hit={tot_h} miss={tot_m} ({avg_hr:.1}%), fill_MiB={tot_mib:.1}, ssd={tot_ssd}, smart={smart_res}, avail={avail0}->{avail1} MiB", prompts.len() * n_gen);
    };
    run_arm(&mut eng, "base_5_2", false);
    run_arm(&mut eng, "arena_v1", true);
    run_arm(&mut eng, "arena_v2", true);
    run_arm(&mut eng, "base_v2 ", false);
}
