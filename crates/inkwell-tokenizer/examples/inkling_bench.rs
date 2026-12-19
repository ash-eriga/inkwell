//! Microbench: tokenizer throughput on the Inkling-2-Mini 200,058-token
//! vocabulary, same protocol as `bench.rs` but loading GGUF-style tables.
//! Run: cargo run --release -p inkwell-tokenizer --example `inkling_bench` -- \
//!          <tokens.txt> <merges.txt>

use inkwell_tokenizer::{PreTok, Tokenizer};

#[expect(clippy::cast_precision_loss, reason = "bench math")]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: inkling_bench <tokens.txt> <merges.txt>");
        std::process::exit(2);
    }
    let read_lines = |p: &str| -> Vec<String> {
        std::fs::read(p)
            .expect("read table")
            .split(|&b| b == b'\n')
            .filter(|l| !l.is_empty())
            .map(|l| String::from_utf8_lossy(l).replace("\\n", "\n").replace("\\\\", "\\"))
            .collect()
    };
    let tokens = read_lines(&args[1]);
    let merges = read_lines(&args[2]);
    let tok_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let merge_refs: Vec<&str> = merges.iter().map(String::as_str).collect();
    let t0 = std::time::Instant::now();
    let tk = Tokenizer::from_tables(&tok_refs, &merge_refs, PreTok::Gpt4o, None)
        .expect("loads");
    println!("load: {t0:?} ({} tokens)", tk.vocab_size());

    let unit = "The quick brown fox jumps over the lazy dog. It's 1234 tokens, \
                function_call(arg1, arg2), café naïve résumé, 中文混排, and \
                user@example.com;\n";
    let corpus: String = unit.repeat(1024);
    println!("corpus: {} KiB", corpus.len() / 1024);

    let _ = tk.encode(&corpus);
    let iters = 8;
    let t0 = std::time::Instant::now();
    let mut ids = Vec::new();
    for _ in 0..iters {
        ids = tk.encode(&corpus);
    }
    let per = t0.elapsed() / iters;
    println!(
        "encode: {} KiB in {per:?} -> {:.1} MiB/s, {:.2} M tok/s ({} tokens)",
        corpus.len() / 1024,
        corpus.len() as f64 / per.as_secs_f64() / f64::from(1 << 20),
        ids.len() as f64 / per.as_secs_f64() / 1e6,
        ids.len()
    );

    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        std::hint::black_box(tk.decode(&ids).expect("decode"));
    }
    let per = t0.elapsed() / iters;
    println!(
        "decode: {} tokens in {per:?} -> {:.1} M tok/s",
        ids.len(),
        ids.len() as f64 / per.as_secs_f64() / 1e6
    );
}
