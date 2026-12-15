//! Inkling-2-Mini end-to-end bench and golden-parity harness.
//!
//! `cargo run --release -p inkwell-engine --example inkling_bench -- <model_dir> [max_ctx] [gens]`
//!
//! Reproduces the TASK-1 baseline protocol: prompt `The capital of France is`
//! (no BOS), last prompt token seeds decode, 64 greedy tokens, then prints
//! timings, VRAM, and the generated text line (`generated text: "..."`).

use std::path::PathBuf;
use std::time::Instant;

use inkwell_engine::inkling::InklingEngine;

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "bench arithmetic; magnitudes exact in f32/f64 at these sizes"
)]
#[expect(clippy::too_many_lines, reason = "Keep benchmark warm and cold timing in the same entry point")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    eprintln!("note: engine micro-harness; official speed benchmarks MUST use scripts/official-bench.sh (shipping inkwell bench).");
    let mut greedy = false;
    let mut seed = 42;
    let mut input = std::env::args();
    let mut args = Vec::new();
    while let Some(arg) = input.next() {
        match arg.as_str() {
            "--greedy" => greedy = true,
            "--seed" => seed = input.next().ok_or("--seed requires a value")?.parse()?,
            _ => args.push(arg),
        }
    }
    if greedy { eprintln!("[GREEDY PARITY MODE — NOT AN OFFICIAL SPEED BENCHMARK]"); }
    if args.len() < 2 {
        eprintln!("usage: inkling_bench <model_dir> [max_ctx] [gens] [prompt]");
        std::process::exit(2);
    }
    let dir = PathBuf::from(&args[1]);
    let max_ctx: usize = args.get(2).map_or(512, |v| v.parse().unwrap_or(512));
    let gens: usize = args.get(3).map_or(64, |v| v.parse().unwrap_or(64));
    let prompt_text = args
        .get(4)
        .cloned()
        .unwrap_or_else(|| "The capital of France is".to_owned());

    let sampler = bench_sampler(&dir, greedy.then_some(inkwell_core::official_sampling::ParityGreedy));
    let t_load = Instant::now();
    let mut eng = InklingEngine::load(&dir, max_ctx)?;
    let load_s = t_load.elapsed().as_secs_f64();
    let tok = eng.tokenizer();
    let mut prompt: Vec<u32> = tok.encode(&prompt_text);
    if prompt.len() > max_ctx.saturating_sub(gens + 8) {
        prompt.truncate(max_ctx.saturating_sub(gens + 8));
        eprintln!("prompt truncated to {} tokens (max_ctx {max_ctx})", prompt.len());
    }
    eprintln!("prompt {prompt_text:?} -> {prompt:?}");
    let (slots, stride, _, _, _) = eng.pool_stats();
    eprintln!(
        "load {load_s:.1}s, vram {:.0} MiB, pinned {:.0} MiB, pool {slots} x {:.1} MiB",
        eng.vram_bytes as f64 / 1024.0 / 1024.0,
        eng.pinned_bytes as f64 / 1024.0 / 1024.0,
        stride as f64 / 1024.0 / 1024.0
    );

    let run = |eng: &mut InklingEngine, warm: bool| -> Result<Vec<u32>, Box<dyn std::error::Error>> {
        let t0 = Instant::now();
        eng.reset();
        let t_pf = Instant::now();
        // feed in slices so a mid-prefill failure reports the position range
        for chunk in prompt[..prompt.len() - 1].chunks(256) {
            eng.prefill(chunk)?;
            eprintln!("prefill pos {}", eng.pos());
        }
        let pf_s = t_pf.elapsed().as_secs_f64();
        let pf_n = (prompt.len() - 1).max(1);
        eprintln!(
            "{}prefill {pf_n} tok in {pf_s:.2}s = {:.1} tok/s ({:.2} ms/tok)",
            if warm { "[warm] " } else { "" },
            pf_n as f64 / pf_s,
            pf_s * 1000.0 / pf_n as f64
        );
        let mut id = prompt[prompt.len() - 1];
        let mut gen: Vec<u32> = Vec::with_capacity(gens);
        let mut rng = inkwell_sampler::Rng::new(seed);
        let mut scratch = inkwell_sampler::SamplerScratch::new(sampler.top_k);
        let mut step = |eng: &mut InklingEngine, id| {
            if greedy { eng.step_greedy(id) }
            else { Ok(sampler.sample_into(&eng.step_logits(id)?, &mut rng, &mut scratch)) }
        };
        let first = step(eng, id)?;
        gen.push(first);
        id = first;
        let startup_s = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        for _ in 1..gens {
            let next = step(eng, id)?;
            gen.push(next);
            id = next;
        }
        let dec_s = t1.elapsed().as_secs_f64() / (gens - 1).max(1) as f64;
        let text = eng.tokenizer().decode(&gen)?;
        let (_, _, hits, misses, staged) = eng.pool_stats();
        eprintln!(
            "{}startup (load->first token) {startup_s:.2}s",
            if warm { "[warm] " } else { "" }
        );
        eprintln!(
            "{}decode {gens} tok in {:.3}s = {:.1} tok/s ({:.1} ms/tok), pool hits {hits} misses {misses} staged {:.0} MiB",
            if warm { "[warm] " } else { "" },
            dec_s * f64::from(gens as u32),
            1.0 / dec_s,
            dec_s * 1000.0,
            staged as f64 / 1024.0 / 1024.0
        );
        println!(
            "{}generated text: {text:?}",
            if warm { "[warm] " } else { "" }
        );
        Ok(gen)
    };
    let gen = run(&mut eng, false)?;
    if gens >= 8 && prompt.len() <= 4096 {
        // the pool keeps its LFU state across reset(): a second identical
        // generation runs with a warm expert cache. Skipped for long prompts,
        // where a second full prefill dwarfs the decode it measures.
        let _ = run(&mut eng, true)?;
    }
    let _ = gen;
    inkwell_engine::inkling::InklingEngine::prof_report();

    if prompt_text == "The capital of France is" && gens >= 8 {
        let text = eng.tokenizer().decode(&gen)?;
        let ok = text.starts_with(" Paris. The capital of the United States is Washington, D.C.");
        eprintln!("golden gate: {}", if ok { "PASS" } else { "FAIL" });
    }
    Ok(())
}

fn bench_sampler(dir: &std::path::Path, parity: Option<inkwell_core::official_sampling::ParityGreedy>) -> inkwell_sampler::Sampler {
    let cfg: serde_json::Value = std::fs::read(dir.join("generation_config.json")).ok()
        .and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    let value = |name: &str, fallback: f32| {
        #[allow(clippy::cast_possible_truncation)]
        let v = cfg[name].as_f64().map_or(fallback, |n| n as f32);
        if v.is_finite() { v } else { fallback }
    };
    inkwell_sampler::Sampler {
        temperature: if parity.is_some() { 0.0 } else { let t = value("temperature", 0.7); if t > 0.0 { t } else { 0.7 } },
        top_k: cfg["top_k"].as_u64().and_then(|k| usize::try_from(k).ok()).unwrap_or(40),
        top_p: value("top_p", 0.95), min_p: value("min_p", 0.05),
    }
}
