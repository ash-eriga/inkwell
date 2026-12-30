//! Qwen4 engine bench: prefill + generate, M=1 vs MTP-M timing.
//!
//! ```text
//! INKWELL_MODEL=<dir> cargo run -p inkwell-engine --example qwen4_bench -- \
//!     --ids 760,6511 --n 32 --m 4
//! ```
//! Build with DEFAULT features: the device glue kernels are the only
//! supported configuration. `--features host-glue` swaps every glue call
//! for a slow host fallback (per-call D2H/H2D syncs + mmap re-reads) and is
//! a bring-up aid only — it measures the fallback, not the engine.
//! Token ids come from `tests/qwen4/tok.py` (or any tokenizer). `--probe`
//! prefills only and prints the next-token logits' top 8.

use inkwell_core::{Error, Qwen4Config, Result};
use inkwell_engine::ModelConfig;

fn arg(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn flag(name: &str) -> bool {
    std::env::args().any(|a| a == name)
}

#[expect(clippy::cast_precision_loss, reason = "display-only counts")]
fn cast_f64(n: usize) -> f64 {
    n as f64
}

fn bytes_to_mib(b: usize) -> usize {
    b / (1024 * 1024)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn top8(logits: &[f32]) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    idx.truncate(8);
    idx.into_iter().map(|i| (i, logits[i])).collect()
}

/// Prefill-only timing: `n` tokens cycled from a fixed spread of ids.
fn prefill_bench(engine: &mut inkwell_engine::qwen4::Engine, n: usize) -> Result<()> {
    let seeds: [u32; 8] = [760, 6511, 314, 9338, 279, 1919, 5515, 6924];
    let ids: Vec<u32> = (0..n).map(|i| seeds[i % seeds.len()]).collect();
    inkwell_engine::qwen4::profile::start();
    inkwell_engine::qwen4::profile::start_events(true)?;
    let t = std::time::Instant::now();
    engine.prefill(&ids)?;
    let dt = t.elapsed();
    inkwell_engine::qwen4::profile::dump_events()?;
    inkwell_engine::qwen4::profile::tokens(n as u64);
    inkwell_engine::qwen4::profile::dump();
    eprintln!(
        "prefill {n} in {:.3}s ({:.1} tok/s)",
        dt.as_secs_f64(),
        cast_f64(n) / dt.as_secs_f64(),
    );
    let (free, total) = inkwell_cuda::sys::mem_info()?;
    {
        eprintln!(
            "vram total {} MiB, in use {}",
            bytes_to_mib(total),
            bytes_to_mib(total - free)
        );
    }
    Ok(())
}

fn teacher_forced_nll(
    engine: &mut inkwell_engine::qwen4::Engine,
    prefix: &[u32],
    targets: &[u32],
) -> Result<()> {
    let mut logits = engine.prefill(prefix)?;
    let mut total = 0.0;
    for (i, &target) in targets.iter().enumerate() {
        let chosen = *logits.get(target as usize).ok_or_else(|| {
            inkwell_core::Error::Invalid(format!("target outside vocabulary: {target}"))
        })?;
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = logits.iter().map(|&x| (f64::from(x) - f64::from(max)).exp()).sum();
        let nll = sum.ln() + (f64::from(max) - f64::from(chosen));
        if !nll.is_finite() {
            return Err(inkwell_core::Error::Invalid(format!("non-finite NLL at target {i}")));
        }
        total += nll;
        eprintln!("quality_row {i} target={target} nll={nll:.17}");
        if i + 1 < targets.len() {
            logits = engine.prefill(&[target])?;
        }
    }
    let mean = total / cast_f64(targets.len());
    eprintln!("quality rows={} nll={mean:.17} ppl={:.17}", targets.len(), mean.exp());
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "one bench main: arg parsing, prefill, decode, and the io report"
)]
#[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
fn run() -> Result<()> {
    if let Some(path) = arg("--tokenize-file") {
        let model = std::env::var_os("INKWELL_MODEL").map(std::path::PathBuf::from).unwrap_or_default();
        let text = std::fs::read_to_string(&path).map_err(|e| inkwell_core::Error::Invalid(e.to_string()))?;
        let tokenizer = inkwell_tokenizer::Tokenizer::from_hf_json(&model.join("tokenizer.json"), Some("<|im_end|>"))
            .map_err(|e| inkwell_core::Error::Invalid(e.to_string()))?;
        let ids = tokenizer.encode(&text);
        let limit = arg("--limit").and_then(|s| s.parse::<usize>().ok()).unwrap_or(ids.len());
        let ids = &ids[..ids.len().min(limit)];
        println!("{}", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(","));
        return Ok(());
    }
    if let Some(prose) = arg("--tokenize-prose") {
        let model = std::env::var_os("INKWELL_MODEL").map(std::path::PathBuf::from).unwrap_or_default();
        let tokenizer = inkwell_tokenizer::Tokenizer::from_hf_json(&model.join("tokenizer.json"), Some("<|im_end|>"))
            .map_err(|e| inkwell_core::Error::Invalid(e.to_string()))?;
        println!("{}", tokenizer.encode(&prose).iter().map(u32::to_string).collect::<Vec<_>>().join(","));
        return Ok(());
    }
    eprintln!("note: engine micro-harness; diagnostic only, not an end-to-end reward.");
    let greedy = flag("--greedy");
    if greedy { eprintln!("[GREEDY PARITY MODE — NOT AN OFFICIAL SPEED BENCHMARK]"); }
    let dir = std::env::var_os("INKWELL_MODEL").map(std::path::PathBuf::from).unwrap_or_default();
    let sampler = bench_sampler(&dir, greedy.then_some(inkwell_core::official_sampling::ParityGreedy));
    let mut rng = inkwell_sampler::Rng::new(arg("--seed").and_then(|s| s.parse().ok()).unwrap_or(42));
    let mut scratch = inkwell_sampler::SamplerScratch::new(sampler.top_k);

    let cfg = Qwen4Config::qwen4_35b_a3b();
    let mut ids: Vec<u32> = if let Some(path) = arg("--ids-file") {
        std::fs::read_to_string(&path)
            .map_err(|e| inkwell_core::Error::Invalid(e.to_string()))?
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter_map(|s| s.trim().parse().ok())
            .collect()
    } else {
        arg("--ids")
            .unwrap_or_else(|| "760,6511,314,9338".to_owned())
            .split(',')
            .filter_map(|s| s.trim().parse().ok())
            .collect()
    };
    if let Some(len) = arg("--prompt-len") {
        let len = len.parse::<usize>().ok().filter(|&n| n != 0)
            .ok_or_else(|| inkwell_core::Error::Invalid("invalid --prompt-len".into()))?;
        if ids.is_empty() {
            return Err(inkwell_core::Error::Invalid("--prompt-len needs at least one seed ID".into()));
        }
        let seed = std::mem::take(&mut ids);
        ids = seed.into_iter().cycle().take(len).collect();
    }
    let n_gen: usize = arg("--n").and_then(|s| s.parse().ok()).unwrap_or(32);
    let m: usize = arg("--m").and_then(|s| s.parse().ok()).unwrap_or(4);
    if let Some(dv) = arg("--draft-vocab") {
        std::env::set_var("INKWELL_DRAFT_VOCAB", dv);
    }
    if flag("--force-reject") {
        std::env::set_var("INKWELL_FORCE_REJECT", "1");
    }
    // m = 0: pure M=1 greedy (no drafts). m in 1..=3: that many drafts.
    // m >= 4: the full M=4 verify group (MTP-3).
    std::env::set_var("INKWELL_MTP_DRAFTS", m.min(4).to_string());
    if let Some(ctx) = arg("--ctx") {
        std::env::set_var("INKWELL_QWEN4_CTX", ctx);
    }

    let t0 = std::time::Instant::now();
    let mut engine = inkwell_engine::qwen4::Engine::new(&ModelConfig::Qwen4(cfg))?;
    eprintln!(
        "engine up in {:.2?} (drafts {})",
        t0.elapsed(),
        m.min(4),
    );
    if std::env::var_os("INKWELL_Q4_MEMDBG").is_some() {
        let (free, total) = inkwell_cuda::sys::mem_info()?;
        eprintln!(
            "memdbg[post-open]: in use {} MiB",
            bytes_to_mib(total - free)
        );
    }

    if let Some(targets) = arg("--quality-targets") {
        let targets = targets.split(',').map(|s| s.trim().parse::<u32>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| inkwell_core::Error::Invalid("invalid --quality-targets IDs".into()))?;
        return teacher_forced_nll(&mut engine, &ids, &targets);
    }

    if let Some(n) = arg("--prefill").and_then(|s| s.parse::<usize>().ok()) {
        return prefill_bench(&mut engine, n);
    }

    if flag("--probe") {
        inkwell_engine::qwen4::profile::start_events(true)?;
        let t1 = std::time::Instant::now();
        engine.prefill(&ids)?;
        let dt = t1.elapsed();
        inkwell_engine::qwen4::profile::dump_events()?;
        eprintln!("prefill {} in {:.3}s ({:.1} tok/s)", ids.len(), dt.as_secs_f64(), cast_f64(ids.len()) / dt.as_secs_f64());
        let logits = engine.read_logits(0)?;
        let absmax = logits.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let sum: f32 = logits.iter().sum();
        eprintln!("logits: absmax {absmax:.4} sum {sum:.2}");
        for (i, v) in top8(&logits) {
            eprintln!("  top {i:>7} {v:+9.4}");
        }
        return Ok(());
    }

    let read_bytes = || std::fs::read_to_string("/proc/self/io").ok().and_then(|io| {
        io.lines().find_map(|line| line.strip_prefix("read_bytes:"))?.trim().parse::<u64>().ok()
    });
    if flag("--warm-prefill") {
        let _ = engine.prefill(&ids)?;
        engine.reset_sequence();
    }
    let before = read_bytes();
    let t1 = std::time::Instant::now();
    inkwell_engine::qwen4::profile::start_events(true)?;
    let logits = engine.prefill(&ids)?;
    let prefill_dt = t1.elapsed();
    if let Some(delta) = before.zip(read_bytes()).map(|(a, b)| b.saturating_sub(a)) {
        eprintln!("measured prefill disk read_bytes={delta}");
    }
    inkwell_engine::qwen4::profile::dump_events()?;
    eprintln!(
        "prefill {} in {:.3}s ({:.1} tok/s)",
        ids.len(),
        prefill_dt.as_secs_f64(),
        cast_f64(ids.len()) / prefill_dt.as_secs_f64(),
    );
    if std::env::var_os("INKWELL_Q4_MEMDBG").is_some() {
        let (f2, t2) = inkwell_cuda::sys::mem_info()?;
        eprintln!("memdbg[post-prefill]: in use {} MiB", bytes_to_mib(t2 - f2));
    }
    let warmup = arg("--decode-warmup").and_then(|n| n.parse::<usize>().ok()).unwrap_or(0);
    let mut logits = logits;
    for _ in 0..warmup {
        let mut warm_rng = inkwell_sampler::Rng::new(42);
        let mut next = sampler.sample_into(&logits, &mut warm_rng, &mut scratch);
        let mut generated = 0;
        while generated < n_gen {
            let group = inkwell_engine::qwen4::mtp::group_sampled(&mut engine, next, n_gen - generated, &sampler, &mut warm_rng, &mut scratch, &ids)?;
            generated += group.emitted.len();
            next = group.next;
        }
        engine.reset_sequence();
        logits = engine.prefill(&ids)?;
    }
    let mut next = sampler.sample_into(&logits, &mut rng, &mut scratch);
    let out_start = std::time::Instant::now();
    inkwell_engine::qwen4::profile::start();
    inkwell_engine::qwen4::profile::start_events(false)?;
    let mut out: Vec<u32> = Vec::with_capacity(n_gen);
    while out.len() < n_gen {
        let group = if greedy {
            inkwell_engine::qwen4::mtp::group(&mut engine, next)?
        } else {
            inkwell_engine::qwen4::mtp::group_sampled(&mut engine, next, n_gen - out.len(), &sampler, &mut rng, &mut scratch, &ids)?
        };
        out.extend_from_slice(&group.emitted);
        next = group.next;
    }
    out.truncate(n_gen);
    inkwell_engine::qwen4::profile::tokens(out.len() as u64);
    inkwell_engine::qwen4::profile::dump();
    let dt = out_start.elapsed();
    inkwell_engine::qwen4::profile::dump_events()?;
    let secs = dt.as_secs_f64();
    eprintln!(
        "decode {n_gen} in {secs:.3}s ({:.1} tok/s, {:.2} ms/tok)",
        f64::from(u32::try_from(n_gen).unwrap_or(0)) / secs,
        secs * 1000.0 / f64::from(u32::try_from(n_gen).unwrap_or(1)),
    );
    let (free, total) = inkwell_cuda::sys::mem_info()?;
    eprintln!(
        "vram: in use {} of {total} MiB (free {free})",
        total - free
    );
    if std::env::var_os("INKWELL_Q4_MEMDBG").is_some() {
        let (f2, t2) = inkwell_cuda::sys::mem_info()?;
        eprintln!("memdbg[post-decode]: in use {} MiB", bytes_to_mib(t2 - f2));
    }
    println!(
        "{}",
        out.iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",")
    );
    if let Some(bad) = out.iter().find(|t| **t > 400_000) {
        return Err(Error::Invalid(format!("token id out of range: {bad}")));
    }
    io_report();
    Ok(())
}

/// Print the process's storage-read and fault counters (bench diagnostics:
/// separates page-cache hits from disk reads in the expert fill path).
fn io_report() {
    let Ok(io) = std::fs::read_to_string("/proc/self/io") else {
        return;
    };
    let mut rchar = String::from("?");
    let mut read_bytes = String::from("?");
    for line in io.lines() {
        if let Some(v) = line.strip_prefix("rchar: ") {
            v.trim().clone_into(&mut rchar);
        }
        if let Some(v) = line.strip_prefix("read_bytes: ") {
            v.trim().clone_into(&mut read_bytes);
        }
    }
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let minflt = stat.split_whitespace().nth(9).unwrap_or("?").to_owned();
    let majflt = stat.split_whitespace().nth(11).unwrap_or("?").to_owned();
    eprintln!(
        "io: rchar {rchar} B, disk read_bytes {read_bytes} B, faults min {minflt} maj {majflt}"
    );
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
