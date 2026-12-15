//! Microbench: sampler throughput on a 248,320-token vocabulary.
//! Run: cargo run --release -p inkwell-sampler --example bench
//! `BENCH_ONLY=floor|greedy|topk|full|pen` limits the cases.

use inkwell_sampler::{Penalties, Rng, Sampler, SamplerScratch};

fn bench(name: &str, s: &Sampler, logits: &mut [f32], iters: u32) {
    let mut rng = Rng::new(42);
    let mut scratch = SamplerScratch::new(s.top_k.max(64));
    // Warm.
    let mut acc = 0u64;
    for i in 0..8 {
        acc += u64::from(s.sample_into(logits, &mut rng, &mut scratch));
        logits[i % 64] += 0.001; // defeat any caching of the result
    }
    let t0 = std::time::Instant::now();
    for i in 0..iters {
        acc += u64::from(s.sample_into(logits, &mut rng, &mut scratch));
        logits[(i % 64) as usize] += 0.001;
    }
    let per = t0.elapsed() / iters;
    println!("{name}: {per:?}/sample (acc {acc})");
}

fn run_floor(logits: &[f32]) {
    // The memory floor of one 1 MB pass (LLC/DRAM), measured as an integer
    // reduction the compiler vectorizes (8 lanes in flight).
    let iters = 500;
    let mut sink = 0u64;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        let (mut a0, mut a1, mut a2, mut a3) = (0u64, 0u64, 0u64, 0u64);
        let (mut a4, mut a5, mut a6, mut a7) = (0u64, 0u64, 0u64, 0u64);
        for c in logits.as_chunks::<8>().0 {
            a0 += u64::from(c[0].to_bits());
            a1 += u64::from(c[1].to_bits());
            a2 += u64::from(c[2].to_bits());
            a3 += u64::from(c[3].to_bits());
            a4 += u64::from(c[4].to_bits());
            a5 += u64::from(c[5].to_bits());
            a6 += u64::from(c[6].to_bits());
            a7 += u64::from(c[7].to_bits());
        }
        sink = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    }
    println!(
        "floor: 1MB f32 sum = {:?}/pass (sink {sink})",
        t0.elapsed() / iters
    );
}

#[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
fn main() {
    let n = std::env::var("BENCH_VOCAB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(248_320);
    let label = format!("{}k", n / 1000);
    let mut logits: Vec<f32> = (0..n)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "bench data")]
            {
                (i % 1000) as f32 * 0.01 - 5.0
            }
        })
        .collect();
    logits[7] = 20.0;
    logits[42] = 19.5;

    let only = std::env::var("BENCH_ONLY").unwrap_or_default();
    if only.is_empty() || only == "floor" {
        run_floor(&logits);
    }

    // Control: a scalar skip-loop with the same branch shape as the top-k
    // phase-2 scan (compare against a fixed threshold, mostly skipped).
    if only.is_empty() || only == "scan" {
        let worst = 4.6f32;
        let iters = 500;
        let mut acc = 0u32;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let mut hits = 0u32;
            for (i, &l) in logits.iter().enumerate() {
                if l < worst {
                    continue;
                }
                hits = hits.wrapping_add(u32::try_from(i).unwrap_or(0));
            }
            acc = acc.wrapping_add(hits);
        }
        println!(
            "scanref (scalar cmp+skip): {:?}/pass (acc {acc})",
            t0.elapsed() / iters
        );
    }

    let greedy = Sampler {
        temperature: 0.0,
        ..Sampler::default()
    };
    let full = Sampler {
        top_k: 40,
        top_p: 0.95,
        min_p: 0.05,
        temperature: 0.8,
    };
    let full_vocab = Sampler {
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        temperature: 1.0,
    };
    if only.is_empty() || only == "greedy" {
        bench(&format!("greedy {label}"), &greedy, &mut logits, 200);
    }
    if only.is_empty() || only == "topk" {
        bench(&format!("topk40+p {label}"), &full, &mut logits, 200);
    }
    if only.is_empty() || only == "full" {
        bench(&format!("full-vocab {label}"), &full_vocab, &mut logits, 50);
    }

    // With penalties, as the engine runs the chain.
    if only.is_empty() || only == "pen" {
        let recent: Vec<u32> = (0..64u32).map(|i| (i * 7) % u32::try_from(n).unwrap_or(1)).collect();
        let mut rng = Rng::new(42);
        let mut scratch = SamplerScratch::new(64);
        let t0 = std::time::Instant::now();
        let iters = 200u32;
        for i in 0..iters {
            inkwell_sampler::apply_penalties(&mut logits, &recent, &Penalties {
                repeat: 1.05,
                frequency: 0.1,
                presence: 0.1,
                last_n: 64,
            });
            logits[(i % 64) as usize] += 0.001;
            let _ = full.sample_into(&logits, &mut rng, &mut scratch);
        }
        println!("penalties+topk40+p {}: {:?}/sample", label, t0.elapsed() / iters);
    }
}
