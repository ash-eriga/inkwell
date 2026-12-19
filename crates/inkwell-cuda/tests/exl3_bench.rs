//! M=1 vs M=4 batched-verify throughput microbench (DESIGN §7 P1 gate:
//! M=4 >= 1.7x tok/s over M=1 for 4 tokens/round).
//!
//! Full chain per round (had_in -> gemv -> had_out) on real model geometries:
//! Inkling dense 2304x2304 / expert 2304x6144, Qwen4 dense 2048x2048 / expert
//! 2048x512, at K in {2, 2.5, 4, 6}. L2 flushed between samples; median of 15
//! event-timed rounds.
#![allow(
    clippy::similar_names,
    reason = "suh/svh and the d_ device buffers are the format's own names"
)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    reason = "seed/size math is bounded by the test shapes; f64->f32 mirrors the kernel"
)]
#![allow(clippy::doc_markdown, reason = "model and kernel names read better unquoted")]
#![allow(clippy::min_ident_chars, reason = "math-loop names match the oracle")]
mod common;

use common::Ctx;
use inkwell_cuda::exl3::{self, Rate};


const SAMPLES: usize = 15;
const WARMUP: usize = 3;

fn xorshift_u16(seed: u64, n: usize) -> Vec<u16> {
    let mut st = seed | 1;
    (0..n)
        .map(|_| {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st as u16
        })
        .collect()
}

fn scales(seed: u64, n: usize) -> Vec<u16> {
    (0..n)
        .map(|i| refops::f64_to_f16(0.5 + ((seed as usize + i) % 13) as f64 * 0.03))
        .collect()
}

fn by(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn m4_verify_throughput_gate() {
    common::with_ctx(|c: &mut Ctx| {
        // L2 flush buffer: a 32 MiB write evicts GP106's 1.5 MiB L2.
        let flush = c.arena.alloc(32 * 1024 * 1024).expect("flush buf");

        let shapes = [
            ("inkling-dense-2304x2304", 144usize, 144usize),
            ("inkling-expert-2304x6144", 144, 384),
            ("qwen4-dense-2048x2048", 128, 128),
            ("qwen4-expert-2048x512", 128, 32),
        ];
        let rates = [
            Rate { ka: 2, halfk: false },
            Rate { ka: 2, halfk: true },
            Rate { ka: 4, halfk: false },
            Rate { ka: 6, halfk: false },
        ];
        let mut table = Vec::new();
        for &rate in &rates {
            for &(name, tk, tn) in &shapes {
                let (k, n) = (tk * 16, tn * 16);
                let trel =
                    xorshift_u16(0xBEEF + u64::from(rate.ka) * 31 + u64::from(rate.halfk), tk * tn * rate.words() * 2);
                let suh = scales(11, k);
                let svh = scales(13, n);
                let d_trel = c.upload_bytes(&by(&trel));
                let d_suh = c.upload_bytes(&by(&suh));
                let d_svh = c.upload_bytes(&by(&svh));
                // 4 rows of activations, shared by both paths
                let mut x4 = vec![0f32; 4 * k];
                for (r, row) in x4.chunks_mut(k).enumerate() {
                    row.copy_from_slice(&refops::lcg_f32(0x5EED + r as u64, k));
                }
                let d_x4 = c.upload_f32(&x4);
                let d_xh4 = c.arena.alloc(4 * k * 4).expect("xh4");
                let d_t4 = c.arena.alloc(4 * n * 4).expect("t4");
                let d_y4 = c.arena.alloc(4 * n * 4).expect("y4");
                let stream = &c.gpu.streams.compute;

                // M=4: one round of 4 tokens.
                let run_m4 = || -> inkwell_core::Result<()> {
                    exl3::had_in_b(&d_x4, &d_suh, &d_xh4, k, 4, stream)?;
                    exl3::gemv_batched(&d_trel, &d_xh4, &d_t4, 4, k, n, rate, 1, stream)?;
                    exl3::had_out_b(&d_t4, &d_svh, &d_y4, n, 1, 4 * n, 4, stream)
                };
                // M=1: four serial rounds (same weights re-streamed per token).
                let run_m1 = || -> inkwell_core::Result<()> {
                    for r in 0..4usize {
                        let xr = d_x4.range(r * k * 4, k * 4);
                        let xh = d_xh4.range(r * k * 4, k * 4);
                        exl3::had_in_b(&xr, &d_suh, &xh, k, 1, stream)?;
                        exl3::gemv_m1(&d_trel, &xh, &d_t4, k, n, rate, 1, stream)?;
                        exl3::had_out(&d_t4, &d_svh, &d_y4, n, 1, 1, stream)?;
                    }
                    Ok(())
                };

                let median = |mut f: Box<dyn FnMut() -> inkwell_core::Result<()>>| {
                    for _ in 0..WARMUP {
                        f().expect("warmup");
                    }
                    let mut ts = Vec::with_capacity(SAMPLES);
                    for _ in 0..SAMPLES {
                        // flush L2 so each sample re-reads the weight stream
                        inkwell_cuda::kernels::add_f32(
                            &flush,
                            &flush,
                            &flush,
                            flush.len() / 4,
                            stream,
                        )
                        .expect("flush");
                        stream.synchronize().expect("flush sync");
                        ts.push(inkwell_cuda::time_stream(stream, &mut f).expect("time"));
                    }
                    ts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    f64::from(ts[SAMPLES / 2])
                };

                let m4_ms = median(Box::new(run_m4));
                let m1_ms = median(Box::new(run_m1));
                let speedup = m1_ms / m4_ms;
                table.push((rate, name, m1_ms, m4_ms, speedup));
            }
        }
        println!("{:=<88}", "");
        println!(
            "{:<28}{:<8}{:>12}{:>12}{:>10}",
            "shape", "rate", "m1 ms/4tok", "m4 ms/4tok", "speedup"
        );
        for (rate, name, m1, m4, sp) in &table {
            let k = if rate.halfk {
                format!("{}.5", rate.ka)
            } else {
                format!("{}", rate.ka)
            };
            println!("{name:<28}K{k:<7}{m1:>12.3}{m4:>12.3}{sp:>9.2}x");
        }
        println!("{:=<88}", "");
        for (rate, name, m1, m4, sp) in &table {
            assert!(
                *sp >= 1.7,
                "{name} K={}: M=4 speedup {sp:.2}x below the 1.7x gate (m1 {m1:.3} ms/4tok, m4 {m4:.3} ms/4tok)",
                if rate.halfk { format!("{}.5", rate.ka) } else { format!("{}", rate.ka) }
            );
        }
    });
}

#[allow(dead_code)]
#[path = "../src/refops.rs"]
mod refops;
