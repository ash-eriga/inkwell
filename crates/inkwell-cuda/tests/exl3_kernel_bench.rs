//! Kernel-only EXL3 GEMV microbench: `gemv_m1` and the M=4 batched verify
//! kernel alone (no Hadamard chain), on the real model geometries at the
//! shipped rates. Median of 15 event-timed launches, L2 flushed between
//! samples; prints us/call and effective trellis GB/s per row.

#![allow(
    clippy::similar_names,
    reason = "suh/svh and the d_ device buffers are the format's own names"
)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    reason = "seed/size math is bounded by the test shapes"
)]
#![allow(clippy::doc_markdown, reason = "model and kernel names read better unquoted")]
mod common;

use common::Ctx;
use inkwell_cuda::exl3::{self, Rate};


const SAMPLES: usize = 15;
const WARMUP: usize = 3;

/// Median event time of `f` over `SAMPLES` launches, L2 flushed before each.
fn median<'a>(
    flush: &'a inkwell_cuda::DeviceSlice,
    stream: &'a inkwell_cuda::CudaStream,
    mut f: Box<dyn FnMut() -> inkwell_core::Result<()> + 'a>,
) -> f64 {
    for _ in 0..WARMUP {
        f().expect("warmup");
    }
    let mut ts = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        // flush L2 so each sample re-reads the weight stream
        inkwell_cuda::kernels::add_f32(flush, flush, flush, flush.len() / 4, stream)
            .expect("flush");
        stream.synchronize().expect("flush sync");
        ts.push(inkwell_cuda::time_stream(stream, &mut f).expect("time"));
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    f64::from(ts[SAMPLES / 2])
}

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

fn by(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
#[ignore = "throughput only; run this target with --ignored --nocapture"]
fn gemv_kernel_throughput_table() {
    common::with_ctx(|c: &mut Ctx| {
        let flush = c.arena.alloc(32 * 1024 * 1024).expect("flush buf");

        let shapes = [
            ("inkling-dense-2304x2304", 144usize, 144usize),
            ("inkling-expert-2304x1152", 144, 72),
            ("inkling-down-1152x2304", 72, 144),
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
                let trel = xorshift_u16(
                    0xBEEF + u64::from(rate.ka) * 31 + u64::from(rate.halfk),
                    tk * tn * rate.words() * 2,
                );
                let d_trel = c.upload_bytes(&by(&trel));
                let mut x4 = vec![0f32; 4 * k];
                for (r, row) in x4.chunks_mut(k).enumerate() {
                    row.copy_from_slice(&refops::lcg_f32(0x5EED + r as u64, k));
                }
                let d_x4 = c.upload_f32(&x4);
                let d_t = c.arena.alloc(4 * n * 4).expect("t");
                let stream = &c.gpu.streams.compute;

                let us_m1 = median(
                    &flush,
                    stream,
                    Box::new(|| exl3::gemv_m1(&d_trel, &d_x4, &d_t, k, n, rate, 1, stream)),
                );
                let us_m4 = median(
                    &flush,
                    stream,
                    Box::new(|| {
                        exl3::gemv_batched(&d_trel, &d_x4, &d_t, 4, k, n, rate, 1, stream)
                    }),
                );
                // trellis bytes streamed per call (x rows are smem-resident)
                let mb = (tk * tn * rate.words() * 4) as f64 / 1e6;
                table.push((rate, name, us_m1, us_m4, mb));
            }
        }

        println!("{:=<86}", "");
        println!(
            "{:<26}{:<6}{:>14}{:>12}{:>14}{:>12}",
            "shape", "rate", "m1 us", "m1 GB/s", "m4 us", "m4 GB/s"
        );
        for (rate, name, m1, m4, mb) in &table {
            let k = if rate.halfk {
                format!("{}.5", rate.ka)
            } else {
                format!("{}", rate.ka)
            };
            println!(
                "{name:<26}K{k:<5}{:>14.1}{:>12.1}{:>14.1}{:>12.1}",
                m1 * 1000.0,
                mb / m1,
                m4 * 1000.0,
                mb / m4,
            );
        }
        println!("{:=<86}", "");
    });
}

#[allow(dead_code)]
#[path = "../src/refops.rs"]
mod refops;
