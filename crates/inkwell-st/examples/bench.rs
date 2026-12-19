//! Microbench: `safetensors` open + classify + Engram row decode.
//! Run: `cargo run --release -p inkwell-st --example bench -- [model_dir]`

use std::path::Path;
use std::time::Instant;

fn main() {
    let dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/home/ash/models/qwen4-35b-a3b-exl3-v2-12gb".to_owned());
    let dir = Path::new(&dir);
    // Warm the page cache once so the numbers measure parse, not disk.
    let _ = std::fs::read_dir(dir).map(std::fs::ReadDir::count);
    for run in 1..=3 {
        let t0 = Instant::now();
        let md = inkwell_st::ModelDir::open(dir).expect("opens");
        let dt = t0.elapsed();
        println!(
            "run {run}: open+classify {} tensors in {:.1?}",
            md.tensors().len(),
            dt
        );
        if run == 3 {
            let t1 = Instant::now();
            let lookup = md.tensor("model.language_model.embed_tokens.weight").is_some();
            println!(
                "first-lookup {:?} (found {lookup}), {} exl3 groups, {} experts",
                t1.elapsed(),
                md.exl3.len(),
                md.experts.len()
            );
        }
    }
    // Engram row decode: one row of the real ngram table, warm cache.
    if let Some(ng) = inkwell_st::ModelDir::open(dir).expect("opens").ngram.take() {
        let md = inkwell_st::ModelDir::open(dir).expect("opens");
        let trellis = &md.tensors()[ng.shards[0] as usize];
        let data = md.data(trellis).expect("trellis bytes");
        let row_bytes = trellis.shape[1] as usize * 2;
        let mut out = vec![0f32; ng.row_dim as usize];
        // One timed pass of 1,000 row decodes.
        let n = 10_000;
        let mut t_total = std::time::Duration::ZERO;
        for pass in 0..3 {
            let t2 = Instant::now();
            for i in 0..n {
                let at = (i * 33 * 2) % (data.len() - row_bytes);
                inkwell_st::decode_ngram_row(&data[at..at + row_bytes], ng.k, None, &mut out)
                    .expect("row decodes");
            }
            let per = t2.elapsed() / u32::try_from(n).expect("n fits u32");
            t_total = per;
            println!("ngram row decode pass {pass}: {per:?}/row");
        }
        let _ = t_total;
    }
}
