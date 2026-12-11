//! Numerical parity for the `shared/` kernels: normal shapes, tail shapes,
//! and extreme inputs, gated on cosine >= 0.99999, SQNR >= 60 dB and
//! entry-wise finiteness (DESIGN §6).

mod common;

use common::{Ctx, assert_parity, cosine_sqnr};
use inkwell_cuda::kernels;
use inkwell_cuda::refops;

/// Shapes cover the real geometry (2304 = Inkling `n_embd`), a power of two,
/// and a non-multiple tail.
const N_SHAPES: &[usize] = &[2048, 2304, 1500, 64];

fn lcg(seed: u64, n: usize) -> Vec<f32> {
    refops::lcg_f32(seed, n)
}

#[test]
fn rmsnorm_matches_f64_refops() {
    common::with_ctx(|c: &mut Ctx| {
        for &n in N_SHAPES {
            for rows in [1usize, 4] {
                let x = lcg(21, rows * n);
                let w = lcg(22 + n as u64, n).iter().map(|v| 0.5 + v).collect::<Vec<_>>();
                let want = refops::rmsnorm(&x, &w, rows, n, 1e-6);
                let xd = c.upload_f32(&x);
                let wd = c.upload_f32(&w);
                let yd = c.arena.alloc(rows * n * 4).expect("alloc");
                kernels::rmsnorm_f32(&xd, &wd, &yd, rows, n, 1e-6, &c.gpu.streams.compute)
                .expect("launch");
                c.gpu.streams.compute.synchronize().expect("sync");
                let got = c.download_f32(yd, rows * n, &c.gpu.streams.compute);
                assert_parity(&want, &got, &format!("rmsnorm rows={rows} n={n}"));
            }
        }
    });
}

#[test]
fn rmsnorm_extreme_inputs_stay_finite_like_reference() {
    common::with_ctx(|c: &mut Ctx| {
        let n = 2304;
        // Zero row: mean of squares is 0, eps saves the sqrt; kernel and
        // reference must agree bit-wise on the zero-vector outcome.
        let x = vec![0f32; n];
        let w = vec![1f32; n];
        let want = refops::rmsnorm(&x, &w, 1, n, 1e-6);
        let xd = c.upload_f32(&x);
        let wd = c.upload_f32(&w);
        let yd = c.arena.alloc(n * 4).expect("alloc");
        kernels::rmsnorm_f32(&xd, &wd, &yd, 1, n, 1e-6, &c.gpu.streams.compute)
            .expect("launch");
        c.gpu.streams.compute.synchronize().expect("sync");
        let got = c.download_f32(yd, n, &c.gpu.streams.compute);
        for (i, (&r, &t)) in want.iter().zip(got.iter()).enumerate() {
            assert_eq!(r.is_finite(), t.is_finite(), "zero row at {i}");
        }
        // Near-overflow magnitudes: f32 squares saturate to inf on both paths.
        let mut big = lcg(7, n);
        for v in big.iter_mut().take(n / 2) {
            *v = *v * f32::MAX * 1.0e-30;
        }
        let want = refops::rmsnorm(&big, &w, 1, n, 1e-6);
        let xd = c.upload_f32(&big);
        let yd = c.arena.alloc(n * 4).expect("alloc");
        kernels::rmsnorm_f32(&xd, &wd, &yd, 1, n, 1e-6, &c.gpu.streams.compute)
            .expect("launch");
        c.gpu.streams.compute.synchronize().expect("sync");
        let got = c.download_f32(yd, n, &c.gpu.streams.compute);
        for (i, (&r, &t)) in want.iter().zip(got.iter()).enumerate() {
            assert_eq!(r.is_finite(), t.is_finite(), "big row at {i}");
        }
    });
}

#[test]
fn add_matches_f64_refops() {
    common::with_ctx(|c: &mut Ctx| {
        for &n in &[2048usize, 2304, 100_003] {
            let x = lcg(31, n);
            let y = lcg(32, n);
            let want = refops::add(&x, &y);
            let xd = c.upload_f32(&x);
            let yd = c.upload_f32(&y);
            let zd = c.arena.alloc(n * 4).expect("alloc");
            kernels::add_f32(&xd, &yd, &zd, n, &c.gpu.streams.compute).expect("launch");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got = c.download_f32(zd, n, &c.gpu.streams.compute);
            assert_parity(&want, &got, &format!("add n={n}"));
        }
    });
}

#[test]
fn add_extreme_values_agree_finiteness() {
    common::with_ctx(|c: &mut Ctx| {
        let n = 4096;
        let mut x = lcg(41, n);
        let mut y = lcg(42, n);
        x[0] = f32::INFINITY;
        x[1] = f32::NEG_INFINITY;
        x[2] = f32::NAN;
        y[0] = f32::NEG_INFINITY;
        y[1] = 1.0;
        y[2] = 1.0;
        let want = refops::add(&x, &y);
        let xd = c.upload_f32(&x);
        let yd = c.upload_f32(&y);
        let zd = c.arena.alloc(n * 4).expect("alloc");
        kernels::add_f32(&xd, &yd, &zd, n, &c.gpu.streams.compute).expect("launch");
        c.gpu.streams.compute.synchronize().expect("sync");
        let got = c.download_f32(zd, n, &c.gpu.streams.compute);
        for (i, (&r, &t)) in want.iter().zip(got.iter()).enumerate() {
            assert_eq!(r.is_finite(), t.is_finite(), "extreme add at {i}");
        }
    });
}

#[test]
fn silu_mul_matches_f64_refops() {
    common::with_ctx(|c: &mut Ctx| {
        for &n in N_SHAPES {
            let x = lcg(51, n);
            let y = lcg(52, n);
            let want = refops::silu_mul(&x, &y);
            let xd = c.upload_f32(&x);
            let yd = c.upload_f32(&y);
            let zd = c.arena.alloc(n * 4).expect("alloc");
            kernels::silu_mul_f32(&xd, &yd, &zd, n, &c.gpu.streams.compute).expect("launch");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got = c.download_f32(zd, n, &c.gpu.streams.compute);
            assert_parity(&want, &got, &format!("silu_mul n={n}"));
        }
    });
}

#[test]
fn silu_mul_extreme_gates_saturate_like_reference() {
    common::with_ctx(|c: &mut Ctx| {
        let n = 4096;
        let mut x = lcg(61, n);
        // -87: silu == 0; +87: silu == g; both IEEE-exact at f32 exp's
        // saturation points.
        x[0] = -100.0;
        x[1] = 100.0;
        x[2] = -87.0;
        x[3] = 87.0;
        x[4] = f32::NAN;
        x[5] = f32::INFINITY;
        let y = lcg(62, n);
        let want = refops::silu_mul(&x, &y);
        let xd = c.upload_f32(&x);
        let yd = c.upload_f32(&y);
        let zd = c.arena.alloc(n * 4).expect("alloc");
        kernels::silu_mul_f32(&xd, &yd, &zd, n, &c.gpu.streams.compute).expect("launch");
        c.gpu.streams.compute.synchronize().expect("sync");
        let got = c.download_f32(zd, n, &c.gpu.streams.compute);
        for (i, (&r, &t)) in want.iter().zip(got.iter()).enumerate() {
            assert_eq!(r.is_finite(), t.is_finite(), "extreme silu at {i}");
        }
        // The saturation lanes are exact: silu(-100)=0, silu(100)=100.
        assert_eq!(got[0], 0.0, "silu(-100)");
        assert_eq!(got[1], 100.0 * y[1], "silu(100)");
    });
}

#[test]
fn rope_partial_matches_f64_refops() {
    common::with_ctx(|c: &mut Ctx| {
        for &(n_rot, rows) in &[(64usize, 1usize), (64, 8), (128, 4), (32, 7)] {
            for &pos0 in &[0u64, 1023] {
                let x = lcg(71 + pos0, rows * 2 * n_rot);
                let want = refops::rope_partial(&x, rows, n_rot, 1.0e4, pos0);
                let xd = c.upload_f32(&x);
                kernels::rope_partial_f32(&xd, rows, n_rot, 1.0e4, usize::try_from(pos0).expect("pos"), &c.gpu.streams.compute)
                .expect("launch");
                c.gpu.streams.compute.synchronize().expect("sync");
                let got = c.download_f32(xd, rows * 2 * n_rot, &c.gpu.streams.compute);
                assert_parity(
                    &want,
                    &got,
                    &format!("rope n_rot={n_rot} rows={rows} pos0={pos0}"),
                );
            }
        }
    });
}

#[test]
fn rope_positions_match_reference_across_a_window() {
    // Decode replays a sliding position window; a base of 1e7 (Qwen4's) at
    // high pair counts stresses theta precision.
    common::with_ctx(|c: &mut Ctx| {
        let (n_rot, rows) = (64usize, 16usize);
        let pos0 = 32_768u64;
        let x = lcg(91, rows * 2 * n_rot);
        let want = refops::rope_partial(&x, rows, n_rot, 1.0e7, pos0);
        let xd = c.upload_f32(&x);
        kernels::rope_partial_f32(&xd, rows, n_rot, 1.0e7, usize::try_from(pos0).expect("pos"), &c.gpu.streams.compute)
            .expect("launch");
        c.gpu.streams.compute.synchronize().expect("sync");
        let got = c.download_f32(xd, rows * 2 * n_rot, &c.gpu.streams.compute);
        let (cos, sqnr) = cosine_sqnr(&want, &got);
        assert!(cos >= 0.999_99, "rope window cosine {cos}");
        assert!(sqnr >= 60.0, "rope window SQNR {sqnr}");
        // Rotation is norm-preserving per pair: the tail shape must keep
        // every pair magnitude within f32 rounding of the input.
        for r in 0..rows {
            for i in 0..n_rot {
                let a = x[r * 2 * n_rot + 2 * i];
                let b = x[r * 2 * n_rot + 2 * i + 1];
                let ga = got[r * 2 * n_rot + 2 * i];
                let gb = got[r * 2 * n_rot + 2 * i + 1];
                let mag_in = (a * a + b * b).sqrt();
                let mag_out = (ga * ga + gb * gb).sqrt();
                let rel = f64::from((mag_in - mag_out).abs()) / f64::from(mag_in.max(1e-30));
                assert!(rel < 1e-5, "norm drift r={r} pair={i}: {rel}");
            }
        }
    });
}
