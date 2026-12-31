//! EXL3 parity and gates (DESIGN §6, §7 P1):
//!   - gold f64 oracle for every rate K in {1.5, 2, 2.5, 3, 3.5, 4, 5, 6}
//!     (K = 6 is Qwen4 `lm_head`, `head_bits: 6`) on normal and tail shapes;
//!   - affine-exact maxdiff <= 5e-4 plus the cosine/SQNR/finiteness gates;
//!   - M=4 batched verify vs serial M=1: every row within 1e-5;
//!   - stage-level trellis tails, MoE epilogues, prefill GEMM.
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

use common::{Ctx, assert_parity, cosine_sqnr};
use inkwell_cuda::exl3::{self, Rate};


/// Every shipped rate: ka in 1..=6, halfk tail (K = ka + 0.5). K = 6 covers
/// the Qwen4 v2 `lm_head` tier.
const RATES: &[Rate] = &[
    Rate { ka: 1, halfk: true },
    Rate { ka: 2, halfk: false },
    Rate { ka: 2, halfk: true },
    Rate { ka: 3, halfk: false },
    Rate { ka: 3, halfk: true },
    Rate { ka: 4, halfk: false },
    Rate { ka: 5, halfk: false },
    Rate { ka: 6, halfk: false },
];

fn rate_name(r: Rate) -> String {
    if r.halfk { format!("K{}half", r.ka) } else { format!("K{}", r.ka) }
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

/// fp16 scale rows in the format's realistic range (like the gold oracle's).
fn scales(seed: u64, n: usize) -> Vec<u16> {
    (0..n)
        .map(|i| refops::f64_to_f16(0.5 + ((seed as usize + i) % 13) as f64 * 0.03))
        .collect()
}

fn trellis(seed: u64, tk: usize, tn: usize, rate: Rate) -> Vec<u16> {
    xorshift_u16(seed, tk * tn * rate.words() * 2)
}

fn maxdiff(want: &[f32], got: &[f32]) -> f64 {
    want.iter()
        .zip(got.iter())
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
        .fold(0.0, f64::max)
}

/// One full had_in -> gemv -> had_out chain for `nm` rows; returns `nm` rows
/// of y. Row activations are independent LCG draws (`nm > 1` ignores `x` and
/// draws `lcg(0x5EED + row)` per row, matching the serial-M1 comparison).
#[allow(clippy::too_many_arguments, reason = "chain mirrors the kernel launch sequence")]
fn run_chain(
    c: &mut Ctx,
    trel: &[u16],
    tk: usize,
    tn: usize,
    rate: Rate,
    x: &[f32],
    suh: &[u16],
    svh: &[u16],
    nm: usize,
) -> Vec<Vec<f32>> {
    let k = tk * 16;
    let n = tn * 16;
    let d_trel = c.upload_bytes(&by(trel));
    let d_suh = c.upload_bytes(&by(suh));
    let d_svh = c.upload_bytes(&by(svh));

    // [nm][k] activations
    let mut x4 = vec![0f32; nm * k];
    for (r, row) in x4.chunks_mut(k).enumerate() {
        let src = if nm == 1 { x } else { &refops::lcg_f32(0x5EED + r as u64, k) };
        row.copy_from_slice(src);
    }
    let d_x = c.upload_f32(&x4);
    let d_xh = c.arena.alloc(nm * k * 4).expect("xh");
    exl3::had_in_b(&d_x, &d_suh, &d_xh, k, nm, &c.gpu.streams.compute).expect("had_in_b");

    if nm == 1 {
        let d_t = c.arena.alloc(nky_of(tk) * n * 4).expect("t");
        exl3::gemv_m1(&d_trel, &d_xh, &d_t, k, n, rate, nky_of(tk), &c.gpu.streams.compute)
            .expect("gemv_m1");
        let d_y = c.arena.alloc(n * 4).expect("y");
        exl3::had_out(&d_t, &d_svh, &d_y, n, nky_of(tk), n, &c.gpu.streams.compute).expect("had_out");
        c.gpu.streams.compute.synchronize().expect("sync");
        vec![c.download_f32(d_y, n, &c.gpu.streams.compute)]
    } else {
        let d_t = c.arena.alloc(nm * n * 4).expect("t");
        exl3::gemv_batched(&d_trel, &d_xh, &d_t, nm, k, n, rate, 1, &c.gpu.streams.compute)
            .expect("gemv_mb");
        let d_y = c.arena.alloc(nm * n * 4).expect("y");
        exl3::had_out_b(&d_t, &d_svh, &d_y, n, 1, nm * n, nm, &c.gpu.streams.compute)
            .expect("had_out_b");
        c.gpu.streams.compute.synchronize().expect("sync");
        let got = c.download_f32(d_y, nm * n, &c.gpu.streams.compute);
        (0..nm).map(|r| got[r * n..(r + 1) * n].to_vec()).collect()
    }
}

fn by(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

// k-slice split (nky) exercised on the bigger dense shape, mirroring the
// engine's occupancy split for large tk.
fn nky_of(tk: usize) -> usize {
    if tk >= 128 { 2 } else { 1 }
}

#[test]
fn gold_parity_all_rates_normal_and_tail_shapes() {
    common::with_ctx(|c: &mut Ctx| {
        // (tk, tn) pairs: gold 128x128, a non-multiple tile tail (tn % 4 != 0),
        // an attn-sized 144x144, and the Qwen4 lm_head-adjacent 2048x512.
        let shapes: &[(usize, usize)] = &[(8, 8), (8, 5), (9, 9), (16, 24), (128, 32)];
        for &rate in RATES {
            for &(tk, tn) in shapes {
                let (k, n) = (tk * 16, tn * 16);
                let trel = trellis(0xAB00 + u64::from(rate.ka) * 7 + u64::from(rate.halfk), tk, tn, rate);
                let suh = scales(11, k);
                let svh = scales(13, n);
                let x: Vec<f32> = refops::lcg_f32(17 + (tk + tn) as u64, k)
                    .iter()
                    .map(|v| 0.5 * v)
                    .collect();
                let want_exact =
                    refops::exl3_mul1_reference(&trel, tk, tn, usize::from(rate.ka), rate.halfk, &x, &suh, &svh, true);
                let want_format =
                    refops::exl3_mul1_reference(&trel, tk, tn, usize::from(rate.ka), rate.halfk, &x, &suh, &svh, false);
                let got = run_chain(c, &trel, tk, tn, rate, &x, &suh, &svh, 1);
                let tag = format!("{} tk={tk} tn={tn}", rate_name(rate));
                // Affine-exact oracle: the kernel's algebra, f64 — maxdiff gate.
                let md = maxdiff(&want_exact, &got[0]);
                assert!(
                    md <= 5.0e-4,
                    "{tag}: affine-exact maxdiff {md:.3e} above 5e-4"
                );
                assert_parity(&want_exact, &got[0], &format!("{tag} exact"));
                // Format-faithful oracle (per-weight fp16 rounding): the
                // documented deviation gates (cosine/SQNR), reported maxdiff.
                let (cos, sqnr) = cosine_sqnr(&want_format, &got[0]);
                assert!(cos >= 0.999_99, "{tag}: format cosine {cos} below 0.99999");
                assert!(sqnr >= 60.0, "{tag}: format SQNR {sqnr:.1} dB below 60");
                println!("{tag}: exact maxdiff {md:.3e}, format maxdiff {:.3e} cos {cos:.8} sqnr {sqnr:.1} dB",
                    maxdiff(&want_format, &got[0]));
            }
        }
    });
}

#[test]
fn gold_parity_real_geometry_dense() {
    common::with_ctx(|c: &mut Ctx| {
        // Inkling dense geometry 2304x2304 at the low and high rate bounds.
        for &rate in &[Rate { ka: 2, halfk: false }, Rate { ka: 6, halfk: false }] {
            let (tk, tn) = (144usize, 144usize);
            let (k, n) = (tk * 16, tn * 16);
            let trel = trellis(0xC0DE + u64::from(rate.ka), tk, tn, rate);
            let suh = scales(11, k);
            let svh = scales(13, n);
            let x: Vec<f32> = refops::lcg_f32(23, k).iter().map(|v| 0.5 * v).collect();
            let want =
                refops::exl3_mul1_reference(&trel, tk, tn, usize::from(rate.ka), rate.halfk, &x, &suh, &svh, true);
            let got = run_chain(c, &trel, tk, tn, rate, &x, &suh, &svh, 1);
            let md = maxdiff(&want, &got[0]);
            let (cos, sqnr) = cosine_sqnr(&want, &got[0]);
            assert!(cos >= 0.999_99, "{}: cosine {cos}", rate_name(rate));
            assert!(sqnr >= 60.0, "{}: SQNR {sqnr:.1} dB", rate_name(rate));
            println!(
                "{} 2304x2304: exact maxdiff {md:.3e} cos {cos:.8} sqnr {sqnr:.1} dB (nky={})",
                rate_name(rate),
                nky_of(tk)
            );
        }
    });
}

#[test]
fn gold_parity_extreme_inputs_stay_finite() {
    common::with_ctx(|c: &mut Ctx| {
        // Mixed-magnitude activations: zeros, +-1e4 spikes, tiny values. The
        // absolute maxdiff gate is scale-dependent, so extremes are gated on
        // finiteness agreement + cosine/SQNR like DESIGN §6.
        for &rate in &[Rate { ka: 2, halfk: true }, Rate { ka: 6, halfk: false }] {
            let (tk, tn) = (8usize, 8usize);
            let (k, n) = (tk * 16, tn * 16);
            let trel = trellis(0x9999 + u64::from(rate.ka), tk, tn, rate);
            let suh = scales(11, k);
            let svh = scales(13, n);
            let mut x = refops::lcg_f32(31, k);
            for (i, v) in x.iter_mut().enumerate() {
                *v = match i % 8 {
                    0 => 0.0,
                    1 => 1.0e4 * (if i & 16 == 0 { 1.0 } else { -1.0 }),
                    2 => 1.0e-6 * *v,
                    _ => *v,
                };
            }
            let want = refops::exl3_mul1_reference(&trel, tk, tn, usize::from(rate.ka), rate.halfk, &x, &suh, &svh, true);
            let got = run_chain(c, &trel, tk, tn, rate, &x, &suh, &svh, 1);
            for (i, (&r, &t)) in want.iter().zip(got[0].iter()).enumerate() {
                assert_eq!(r.is_finite(), t.is_finite(), "{} extreme at {i}", rate_name(rate));
            }
            let (cos, sqnr) = cosine_sqnr(&want, &got[0]);
            assert!(cos >= 0.999_99, "{}: extreme cosine {cos}", rate_name(rate));
            assert!(sqnr >= 60.0, "{}: extreme SQNR {sqnr:.1} dB", rate_name(rate));
        }
    });
}

#[test]
fn gemv_stage_trellis_tail_matches_f64() {
    common::with_ctx(|c: &mut Ctx| {
        // The GEMV stage alone accepts any tk/tn (tile-level tails: tk % 8 != 0
        // exercises batch_tail, tn % 4 != 0 the live-tile guards).
        for &rate in &[Rate { ka: 3, halfk: true }, Rate { ka: 6, halfk: false }] {
            for &(tk, tn) in &[(17usize, 5usize), (1usize, 1usize), (11usize, 13usize)] {
                let (k, n) = (tk * 16, tn * 16);
                let trel = trellis(0x77 + u64::from(rate.ka), tk, tn, rate);
                let xh: Vec<f32> = refops::lcg_f32(41 + tk as u64, k);
                let xh64: Vec<f64> = xh.iter().map(|&v| f64::from(v)).collect();
                let want = refops::exl3_gemv_ref(&trel, tk, tn, usize::from(rate.ka), rate.halfk, &xh64, true);
                                let d_trel = c.upload_bytes(&by(&trel));
                let d_xh = c.upload_f32(&xh);
                let d_t = c.arena.alloc(n * 4).expect("t");
                exl3::gemv_m1(&d_trel, &d_xh, &d_t, k, n, rate, 1, &c.gpu.streams.compute).expect("gemv_m1");
                c.gpu.streams.compute.synchronize().expect("sync");
                let got = c.download_f32(d_t, n, &c.gpu.streams.compute);
                // f64 epilogue applied outside: got is KINV*acc + KOFF*sx in
                // f32; compare against the f64 oracle rounded once.
                let want32: Vec<f32> = want.iter().map(|&v| v as f32).collect();
                let md = maxdiff(&want32, &got);
                assert!(
                    md <= 5.0e-4,
                    "{} stage tk={tk} tn={tn}: maxdiff {md:.3e}",
                    rate_name(rate)
                );
                assert_parity(&want32, &got, &format!("{} stage tk={tk} tn={tn}", rate_name(rate)));
            }
        }
    });
}

#[test]
fn m4_batched_matches_m1_serial_all_rates() {
    common::with_ctx(|c: &mut Ctx| {
        for &rate in RATES {
            for &(tk, tn) in &[(8usize, 8usize), (8, 5), (16, 24)] {
                let (k, n) = (tk * 16, tn * 16);
                let trel = trellis(0xD00D + u64::from(rate.ka) * 3, tk, tn, rate);
                let suh = scales(11, k);
                let svh = scales(13, n);
                // serial M=1 rows use run_chain's per-row LCG draws; the
                // batched chain draws the same stream for its 4 rows.
                let mut serial = Vec::with_capacity(4);
                for r in 0..4usize {
                    let xr = refops::lcg_f32(0x5EED + r as u64, k);
                    let y = run_chain(c, &trel, tk, tn, rate, &xr, &suh, &svh, 1);
                    serial.push(y[0].clone());
                }
                let x0 = refops::lcg_f32(0x5EED, k);
                let batched = run_chain(c, &trel, tk, tn, rate, &x0, &suh, &svh, 4);
                for (r, (s, b)) in serial.iter().zip(batched.iter()).enumerate() {
                    let md = maxdiff(s, b);
                    assert!(
                        md <= 1.0e-5,
                        "{} tk={tk} tn={tn} row {r}: M=4 vs M=1 maxdiff {md:.3e} above 1e-5",
                        rate_name(rate)
                    );
                }
            }
        }
    });
}

#[test]
fn prefill_gemm_matches_f64_all_rates() {
    common::with_ctx(|c: &mut Ctx| {
        // M in 16..128 across both cores (BM=32 narrow, BM=64 wide) plus a
        // wide-core M tail; k, n are Hadamard-block multiples like the format.
        for &rate in RATES {
            for &(m, tk, tn) in &[(16usize, 8usize, 24usize), (33, 16, 8), (64, 8, 8), (100, 24, 8)] {
                let (k, n) = (tk * 16, tn * 16);
                let trel = trellis(0xF11E + u64::from(rate.ka) * 5, tk, tn, rate);
                let suh = scales(11, k);
                let svh = scales(13, n);
                                let d_trel = c.upload_bytes(&by(&trel));
                let d_suh = c.upload_bytes(&by(&suh));
                let d_svh = c.upload_bytes(&by(&svh));
                let mut x = vec![0f32; m * k];
                for (r, row) in x.chunks_mut(k).enumerate() {
                    row.copy_from_slice(&refops::lcg_f32(61 + r as u64, k));
                }
                let d_x = c.upload_f32(&x);
                let d_xh = c.arena.alloc(m * k * 4).expect("xh");
                exl3::had_in_pf(&d_x, &d_suh, &d_xh, m, k, &c.gpu.streams.compute).expect("had_in_pf");
                let d_t = c.arena.alloc(m * n * 4).expect("t");
                exl3::gemm_pf(&d_trel, &d_xh, &d_t, m, k, n, rate, &c.gpu.streams.compute).expect("gemm_pf");
                // With Q8 scratch behind the fp32 plane, the fused producer
                // must match the had_in_pf + gemm_pf quantizer path.
                let d_xq = c.arena.alloc(m * k * 5 + m * k / 4).expect("xq");
                let d_split = c.arena.alloc(m * n * 4).expect("split");
                let d_fused = c.arena.alloc(m * n * 4).expect("fused");
                let launched = exl3::try_pf_fused(
                    exl3::PfInput::Had(&d_x, &d_suh), &d_trel, &d_xq, &d_fused, None, m, k, n, rate,
                    &c.gpu.streams.compute,
                ).expect("try_pf_fused");
                let dp4a_enabled = exl3::pf_dp4a_enabled();
                let grouped_supported = exl3::grouped_supported();
                let expect_fused = dp4a_enabled && grouped_supported;
                assert_eq!(
                    launched,
                    expect_fused,
                    "fused prefill fast path launch mismatch (dp4a_enabled={dp4a_enabled}, grouped_supported={grouped_supported}) for {} m={m} tk={tk} tn={tn}",
                    rate_name(rate)
                );
                exl3::had_in_pf(&d_x, &d_suh, &d_xq, m, k, &c.gpu.streams.compute).expect("split had");
                exl3::gemm_pf(&d_trel, &d_xq, &d_split, m, k, n, rate, &c.gpu.streams.compute).expect("split gemm");
                exl3::had_in_gemm_pf(&d_x, &d_suh, &d_trel, &d_xq, &d_fused, None, m, k, n, rate,
                    &c.gpu.streams.compute).expect("had_in_gemm_pf");
                c.gpu.streams.compute.synchronize().expect("sync");
                let split = c.download_f32(d_split, m * n, &c.gpu.streams.compute);
                let fused = c.download_f32(d_fused, m * n, &c.gpu.streams.compute);
                let md = maxdiff(&split, &fused);
                assert!(md <= 1.0e-5, "fused prefill {} m={m} tk={tk} tn={tn}: maxdiff {md:.3e}", rate_name(rate));
                let d_y = c.arena.alloc(m * n * 4).expect("y");
                exl3::had_out_pf(&d_t, &d_svh, &d_y, m, n, &c.gpu.streams.compute).expect("had_out_pf");
                c.gpu.streams.compute.synchronize().expect("sync");
                let got = c.download_f32(d_y, m * n, &c.gpu.streams.compute);
                for r in 0..m {
                    let xr = &x[r * k..(r + 1) * k];
                    let want = refops::exl3_mul1_reference(
                        &trel, tk, tn, usize::from(rate.ka), rate.halfk, xr, &suh, &svh, true,
                    );
                    let yr = &got[r * n..(r + 1) * n];
                    let md = maxdiff(&want, yr);
                    assert!(
                        md <= 5.0e-4,
                        "prefill {} m={m} tk={tk} tn={tn} row {r}: maxdiff {md:.3e}",
                        rate_name(rate)
                    );
                    assert_parity(&want, yr, &format!("prefill {} m={m} tk={tk} tn={tn} row {r}", rate_name(rate)));
                }
            }
        }
    });
}

#[test]
fn had_in_gemm_pf_fallback_matches_f64() {
    common::with_ctx(|c: &mut Ctx| {
        let rate = Rate { ka: 4, halfk: false };
        // m < 16 rejects the fused path; the fp32-only scratch rejects it for a
        // supported m as well, exercising both fallback triggers.
        for &(m, tk, tn, with_q8) in &[
            (8usize, 8usize, 8usize, true),
            (16usize, 8usize, 8usize, false),
        ] {
            let (k, n) = (tk * 16, tn * 16);
            let trel = trellis(0xFA11 + m as u64, tk, tn, rate);
            let suh = scales(11, k);
            let svh = scales(13, n);
            let d_trel = c.upload_bytes(&by(&trel));
            let d_suh = c.upload_bytes(&by(&suh));
            let d_svh = c.upload_bytes(&by(&svh));
            let mut x = vec![0f32; m * k];
            for (r, row) in x.chunks_mut(k).enumerate() {
                row.copy_from_slice(&refops::lcg_f32(0xF00D + r as u64, k));
            }
            let d_x = c.upload_f32(&x);
            let scratch_bytes = if with_q8 { m * k * 5 + m * k / 4 } else { m * k * 4 };
            let d_xh = c.arena.alloc(scratch_bytes).expect("xh");
            let d_t = c.arena.alloc(m * n * 4).expect("t");
            let fused = exl3::try_pf_fused(
                exl3::PfInput::Had(&d_x, &d_suh), &d_trel, &d_xh, &d_t, None, m, k, n, rate,
                &c.gpu.streams.compute,
            ).expect("try_pf_fused");
            assert!(!fused, "fused path must reject fallback shape m={m} with_q8={with_q8}");
            exl3::had_in_gemm_pf(
                &d_x, &d_suh, &d_trel, &d_xh, &d_t, None, m, k, n, rate, &c.gpu.streams.compute,
            ).expect("had_in_gemm_pf fallback");
            let d_y = c.arena.alloc(m * n * 4).expect("y");
            exl3::had_out_pf(&d_t, &d_svh, &d_y, m, n, &c.gpu.streams.compute).expect("had_out_pf");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got = c.download_f32(d_y, m * n, &c.gpu.streams.compute);
            for r in 0..m {
                let xr = &x[r * k..(r + 1) * k];
                let want = refops::exl3_mul1_reference(
                    &trel, tk, tn, usize::from(rate.ka), rate.halfk, xr, &suh, &svh, true,
                );
                let yr = &got[r * n..(r + 1) * n];
                let md = maxdiff(&want, yr);
                assert!(
                    md <= 5.0e-4,
                    "fallback prefill m={m} with_q8={with_q8} row {r}: maxdiff {md:.3e}"
                );
                assert_parity(&want, yr, &format!("fallback prefill m={m} with_q8={with_q8} row {r}"));
            }
        }
    });
}

#[test]
fn moe_epilogues_match_f64() {
    common::with_ctx(|c: &mut Ctx| {
                for &(nslots, ncols) in &[(8usize, 2304usize), (5, 512), (1, 6144)] {
            let gu: Vec<f32> = refops::lcg_f32(71, nslots * 2 * ncols).iter().map(|v| 2.0 * v).collect();
            let sgu: Vec<f32> = refops::lcg_f32(73, nslots).iter().map(|v| 0.5 + 0.5 * v).collect();
            // swiglu
            let want = refops::swiglu_ref(&gu, nslots, ncols);
            let d_gu = c.upload_f32(&gu);
            let d_y = c.arena.alloc(nslots * ncols * 4).expect("y");
            exl3::swiglu_pair(&d_y, &d_gu, nslots, ncols, &c.gpu.streams.compute).expect("swiglu");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got = c.download_f32(d_y, nslots * ncols, &c.gpu.streams.compute);
            assert_parity(&want, &got, &format!("swiglu {nslots}x{ncols}"));
            // situ
            let want = refops::situ_ref(&gu, Some(&sgu), 1.2, 0.8, nslots, ncols);
            let d_sgu = c.upload_f32(&sgu);
            let d_h = c.arena.alloc(nslots * ncols * 4).expect("hid");
            exl3::situ_pair(&d_gu, Some(&d_sgu), &d_h, 1.2, 0.8, ncols, nslots, &c.gpu.streams.compute)
                .expect("situ");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got = c.download_f32(d_h, nslots * ncols, &c.gpu.streams.compute);
            assert_parity(&want, &got, &format!("situ {nslots}x{ncols}"));
            // weighted sum over 8 slots
            let dn: Vec<f32> = refops::lcg_f32(79, nslots * ncols);
            let w: Vec<f32> = refops::lcg_f32(83, nslots);
            let want = refops::expert_wsum_ref(&dn, &w, None, nslots, ncols);
            let d_dn = c.upload_f32(&dn);
            let d_w = c.upload_f32(&w);
            let d_o = c.arena.alloc(ncols * 4).expect("out");
            exl3::expert_wsum(&d_dn, &d_w, None, &d_o, ncols, nslots, &c.gpu.streams.compute).expect("wsum");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got = c.download_f32(d_o, ncols, &c.gpu.streams.compute);
            assert_parity(&want, &got, &format!("wsum {nslots}x{ncols}"));
        }
    });
}

#[test]
fn cache_resolve_lfu_semantics() {
    common::with_ctx(|c: &mut Ctx| {
        // 8 requests over 4 slots. Pass 1 marks every miss before pass 2
        // assigns slots, so repeats within one call each need their own copy;
        // hits appear on the NEXT call, once the tags persist.
        let nslots = 8usize;
        let k = 4usize;
        let key_base = 100i32;
        let cnt = vec![0i32; 2048];

        let d_tag = c.upload_bytes(&by_i32(&[-1i32; 4]));
        let resolve = |c: &mut Ctx, d_tag: &inkwell_cuda::DeviceSlice, ids: &[i32]| -> (Vec<i32>, Vec<i32>, Vec<i32>) {
            let d_ids = c.upload_bytes(&by_i32(ids));
            let d_map = c.arena.alloc(nslots * 4).expect("map");
            let d_miss = c.arena.alloc(nslots * 4).expect("miss");
            let d_cnt = c.upload_bytes(&by_i32(&cnt));
            exl3::cache_resolve(
                &d_ids, d_tag, &d_map, &d_miss, &d_cnt, nslots, k, None, None, None, None,
                key_base, false, None, &c.gpu.streams.compute,
            )
            .expect("cache_resolve");
            c.gpu.streams.compute.synchronize().expect("sync");
            (
                download_i32(c, d_map, ids.len(), &c.gpu.streams.compute),
                download_i32(c, d_miss, ids.len(), &c.gpu.streams.compute),
                download_i32(c, *d_tag, k, &c.gpu.streams.compute),
            )
        };

        // call 1 on a cold cache: every request misses; the first four
        // distinct experts take slots 0..3 in request order and the fifth
        // (e105) evicts the least-used resident (e109, tied with e111 at one
        // use each; the scan keeps the first).
        let ids = [7i32, 3, 7, 9, 3, 11, 7, 5];
        let (map, miss, tag) = resolve(c, &d_tag, &ids);
        // Cold cache: every request misses. Pass 2 assigns one slot per miss
        // in request order (repeats need their own copy); once the four slots
        // are claimed the rest go DIRECT (stream from host descriptors).
        assert!(miss.iter().all(|&m| m == 1), "cold cache: all miss, got {miss:?}");
        assert_eq!(map[0], 0, "e107");
        assert_eq!(map[1], 1, "e103");
        assert_eq!(map[2], 2, "e107 second copy takes the next free slot");
        assert_eq!(map[3], 3, "e109");
        let direct = 0x2000_0000i32;
        assert_eq!(map[5], direct, "e111: no slot left");
        assert_eq!(map[7], direct, "e105: no slot left");
        assert_eq!(tag, &[107, 103, 107, 109], "resident tags after pass 2");

        // call 2 on the now-warm cache: e107 and e103 hit their slots.
        let (map, miss, _tag) = resolve(c, &d_tag, &[7i32, 3]);
        assert_eq!(miss, &[0, 0], "warm requests hit");
        assert_eq!(map, &[0, 1], "hits resolve to their resident slots");
    });
}

fn by_i32(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn download_i32(c: &Ctx, d: inkwell_cuda::DeviceSlice, n: usize, stream: &inkwell_cuda::CudaStream) -> Vec<i32> {
    let f = c.download_f32(d, n, stream);
    f.into_iter()
        .map(|v| v.to_bits() as i32)
        .collect()
}

#[allow(dead_code)]
#[path = "../src/refops.rs"]
mod refops;
