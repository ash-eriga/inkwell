//! Qwen4 engine bench: prefill + generate, M=1 vs MTP-M timing.
//!
//! ```text
//! INKWELL_MODEL=<dir> cargo run -p inkwell-engine --features host-glue \
//!     --example qwen4_bench -- --ids 760,6511 --n 32 --m 4
//! ```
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

fn run() -> Result<()> {
    let cfg = Qwen4Config::qwen4_35b_a3b();
    let ids: Vec<u32> = arg("--ids")
        .unwrap_or_else(|| "760,6511,314,9338".to_owned())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let n_gen: usize = arg("--n").and_then(|s| s.parse().ok()).unwrap_or(32);
    let m: usize = arg("--m").and_then(|s| s.parse().ok()).unwrap_or(1);
    if let Some(dv) = arg("--draft-vocab") {
        std::env::set_var("INKWELL_DRAFT_VOCAB", dv);
    }
    if flag("--force-reject") {
        std::env::set_var("INKWELL_FORCE_REJECT", "1");
    }
    if m > 1 {
        std::env::set_var("INKWELL_MTP_DRAFTS", m.to_string());
    }
    if let Some(ctx) = arg("--ctx") {
        std::env::set_var("INKWELL_QWEN4_CTX", ctx);
    }

    let t0 = std::time::Instant::now();
    let mut engine = inkwell_engine::qwen4::Engine::new(&ModelConfig::Qwen4(cfg))?;
    eprintln!("engine up in {:.2?}", t0.elapsed());

    if flag("--probe") {
        let t1 = std::time::Instant::now();
        engine.prefill(&ids)?;
        eprintln!("prefill {} in {:.2?}", ids.len(), t1.elapsed());
        let logits = engine.read_logits(0)?;
        let absmax = logits.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let sum: f32 = logits.iter().sum();
        eprintln!("logits: absmax {absmax:.4} sum {sum:.2}");
        for (i, v) in top8(&logits) {
            eprintln!("  top {i:>7} {v:+9.4}");
        }
        return Ok(());
    }

    let t1 = std::time::Instant::now();
    let out = engine.generate(&ids, n_gen)?;
    let dt = t1.elapsed();
    let secs = dt.as_secs_f64();
    eprintln!(
        "{} prompt + {n_gen} generated in {secs:.3}s ({:.1} tok/s)",
        ids.len(),
        f64::from(u32::try_from(n_gen).unwrap_or(0)) / secs,
    );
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
    Ok(())
}
