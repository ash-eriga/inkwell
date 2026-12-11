//! Microbench: tokenizer throughput on the real Qwen4 vocabulary.
//! Run: cargo run --release -p inkwell-tokenizer --example bench

use inkwell_tokenizer::Tokenizer;

#[expect(clippy::cast_precision_loss, reason = "bench math")]
fn main() {
    let path = std::path::Path::new("/home/ash/models/qwen4-35b-a3b-exl3-v2-12gb/tokenizer.json");
    if !path.exists() {
        eprintln!("qwen4 tokenizer.json not present; bench skipped");
        return;
    }
    let t0 = std::time::Instant::now();
    let tk = Tokenizer::from_hf_json(path, Some("<|im_end|>")).expect("loads");
    println!("load: {t0:?} ({} tokens)", tk.vocab_size());

    // ~1 KB of mixed natural text, repeated to a ~1 MB corpus.
    let unit = "The quick brown fox jumps over the lazy dog. It's 1234 tokens, \
                function_call(arg1, arg2), café naïve résumé, 中文混排, and \
                user@example.com;\n";
    let corpus: String = unit.repeat(1024);
    println!("corpus: {} KiB", corpus.len() / 1024);

    // Warm + measure encode (plain path).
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

    // Decode the same ids back to text.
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

    // Special-token scan path.
    let special_text: String = format!("<|im_start|>user\n{unit}<|im_end|>\n").repeat(1024);
    let _ = tk.encode_with_special(&special_text);
    let t0 = std::time::Instant::now();
    for _ in 0..4 {
        std::hint::black_box(tk.encode_with_special(&special_text));
    }
    let per = t0.elapsed() / 4;
    println!(
        "encode_with_special: {} KiB in {per:?} -> {:.1} MiB/s",
        special_text.len() / 1024,
        special_text.len() as f64 / per.as_secs_f64() / f64::from(1 << 20)
    );
}
