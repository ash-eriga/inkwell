//! Microbench: plan build, page alloc/rollback, QSA selection.
//! Run: cargo run --release -p inkwell-kv --example bench

use inkwell_core::{InklingConfig, KvFormat, Qwen4Config};
use inkwell_kv::{KvPlan, PageAlloc, QsaIndex, Share};
use std::time::Instant;

fn main() {
    let iters = 2000;

    // Plan build for both families.
    let cfg = InklingConfig::inkling2_mini();
    let t0 = Instant::now();
    let mut plan_bytes = 0usize;
    for _ in 0..iters {
        let plan = KvPlan::from_inkling(&cfg, 8192, KvFormat::F16, Share::PerPass);
        plan_bytes = plan.total_bytes();
    }
    println!(
        "inkling plan (48 visits, {plan_bytes} B): {:?}/build",
        t0.elapsed() / iters
    );

    let qcfg = Qwen4Config::qwen4_35b_a3b();
    let t0 = Instant::now();
    let mut qbytes = 0usize;
    for _ in 0..iters {
        let plan = KvPlan::from_qwen4(&qcfg, 32_768, KvFormat::F16);
        qbytes = plan.total_bytes();
    }
    println!(
        "qwen4 plan (40 arenas, {qbytes} B): {:?}/build",
        t0.elapsed() / iters
    );

    // Page alloc + O(1) rollback (MTP-3 draft path).
    let mut pages = PageAlloc::new(4096);
    let t0 = Instant::now();
    let mut live = 0u64;
    for _ in 0..iters {
        let mark = pages.mark();
        let mut taken = 0u64;
        for _ in 0..3 {
            if pages.alloc().is_some() {
                taken += 1;
            }
        }
        live = live.wrapping_add(std::hint::black_box(taken));
        pages.rollback(mark);
    }
    std::hint::black_box(&pages);
    println!(
        "page alloc x3 + rollback: {:?}/cycle ({live} draft pages taken)",
        t0.elapsed() / iters
    );

    // QSA top-k block selection (32k ctx / 64-token blocks = 512 blocks).
    let mut idx = QsaIndex::new(64, 512, 10);
    for layer in 0..10 {
        for pos in 0..32_768 {
            let _ = idx.append(layer, pos);
        }
        #[expect(clippy::cast_precision_loss, reason = "bench scores")]
        for b in 0..512u32 {
            idx.set_score(layer, b, ((b.wrapping_mul(2_654_435_761)) % 1000) as f32);
        }
    }
    let t0 = Instant::now();
    let mut n = 0usize;
    for layer in 0..10 {
        n += idx.top_k(layer, 32).len();
    }
    println!(
        "QSA top-32 of 512 blocks: {:?}/select ({n} blocks)",
        t0.elapsed() / 10
    );
}
