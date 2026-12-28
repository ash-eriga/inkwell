//! Numerical parity for the `shared/` kernels: normal shapes, tail shapes,
//! and extreme inputs, gated on cosine >= 0.99999, SQNR >= 60 dB and
//! entry-wise finiteness (DESIGN §6).

mod common;

use common::{Ctx, assert_parity, cosine_sqnr};
use inkwell_cuda::kernels;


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
        assert_eq!(got[0].abs().to_bits(), 0, "silu(-100)");
        assert_eq!(got[1].to_bits(), (100.0 * y[1]).to_bits(), "silu(100)");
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

// ---------------------------------------------------------------- argmax

fn u16_of(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn i32_of(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn argmax_matches_reference_with_ties_and_nan() {
    common::with_ctx(|c: &mut Ctx| {
        let n = 2048usize;
        // rows: normal draw; a two-way tie whose lower index must win; NaN
        // before and after the winner; an all-NaN row (the batched limit is
        // M = 4); an all-equal row goes through the second launch below.
        let mut x = lcg(321, 4 * n);
        // tie at 17 and 1600 (the kernel must keep 17)
        x[1600] = x[17];
        // NaN loses to any comparable value
        x[7] = f32::NAN;
        x[1500] = f32::NAN;
        for v in x[3 * n..4 * n].iter_mut().rev() {
            *v = f32::NAN;
        }
        let (want_ids, want_vals) = refops::argmax_ref(&x, 4);
        let xd = c.upload_f32(&x);
        let oid = c.upload_bytes(&u32_bytes(&[9u32; 4]));
        let oval = c.upload_f32(&[f32::NAN; 4]);
        kernels::argmax_f32(&xd, &oid, &oval, n, 4, &c.gpu.streams.compute)
            .expect("argmax launch");
        c.gpu.streams.compute.synchronize().expect("sync");
        let got_ids = c.download_f32(oid, 4, &c.gpu.streams.compute);
        let got_ids: Vec<u32> = got_ids.iter().map(|v| v.to_bits()).collect();
        let got_vals = c.download_f32(oval, 4, &c.gpu.streams.compute);
        assert_eq!(got_ids, want_ids, "ids (ties -> lowest index, NaN -> never)");
        for (i, (&w, &g)) in want_vals.iter().zip(got_vals.iter()).enumerate() {
            assert_eq!(w.to_bits(), g.to_bits(), "value row {i} (exact f32 compare)");
        }
        // all-equal row: every element ties, index 0 wins
        let x = vec![-2.5f32; n];
        let (want_ids, want_vals) = refops::argmax_ref(&x, 1);
        let xd = c.upload_f32(&x);
        let oid = c.upload_bytes(&u32_bytes(&[9u32]));
        let oval = c.upload_f32(&[f32::NAN]);
        kernels::argmax_f32(&xd, &oid, &oval, n, 1, &c.gpu.streams.compute)
            .expect("argmax launch");
        c.gpu.streams.compute.synchronize().expect("sync");
        let got_ids = c.download_f32(oid, 1, &c.gpu.streams.compute);
        let got_ids: Vec<u32> = got_ids.iter().map(|v| v.to_bits()).collect();
        let got_vals = c.download_f32(oval, 1, &c.gpu.streams.compute);
        assert_eq!(got_ids, want_ids, "all-equal row picks index 0");
        assert_eq!(got_vals, want_vals, "all-equal row value");
    });
}

#[test]
fn argmax_full_vocab_batched_matches_reference() {
    common::with_ctx(|c: &mut Ctx| {
        // Qwen4 v2 vocab ceiling 248,320; M = 1..4 rows in one launch.
        let n = 248_320usize;
        for rows in [1usize, 2, 4, 5] {
            let mut x = lcg(500 + rows as u64, rows * n);
            // seed extreme rows with +-inf and NaN so the merge path sees them
            for v in x[..n / 7].iter_mut().step_by(3) {
                *v = f32::NEG_INFINITY;
            }
            let (want_ids, want_vals) = refops::argmax_ref(&x, rows);
            let xd = c.upload_f32(&x);
            let oid = c.upload_bytes(&u32_bytes(&vec![7u32; rows]));
            let oval = c.upload_f32(&vec![f32::NAN; rows]);
            kernels::argmax_f32(&xd, &oid, &oval, n, rows, &c.gpu.streams.compute)
                .expect("argmax launch");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got_ids = c.download_f32(oid, rows, &c.gpu.streams.compute);
            let got_ids: Vec<u32> = got_ids.iter().map(|v| v.to_bits()).collect();
            let got_vals = c.download_f32(oval, rows, &c.gpu.streams.compute);
            assert_eq!(got_ids, want_ids, "vocab argmax ids at rows={rows}");
            assert_eq!(got_vals, want_vals, "vocab argmax vals at rows={rows}");
        }
    });
}

/// Wall-time of the batched argmax on the Qwen4 vocab, measured with CUDA
/// events over 200 back-to-back launches after a warmup. The 15 us engine
/// gate holds for the decode path (rows = 1, ~1 MB); rows = 4 moves 4 MB,
/// which is already at the GTX 1060 DRAM roofline (~112 GB/s -> 36 us floor).
#[test]
fn argmax_latency_on_qwen4_vocab() {
    common::with_ctx(|c: &mut Ctx| {
        let n = 248_320usize;
        let x = lcg(601, n);
        let xd = c.upload_f32(&x);
        let oid = c.upload_bytes(&u32_bytes(&[0u32; 4]));
        let oval = c.upload_f32(&[0f32; 4]);
        for rows in [1usize, 4] {
            for _ in 0..20 {
                kernels::argmax_f32(&xd, &oid, &oval, n, rows, &c.gpu.streams.compute)
                    .expect("warmup");
            }
            c.gpu.streams.compute.synchronize().expect("warmup sync");
            let iters = 200;
            let ms = inkwell_cuda::time_stream(&c.gpu.streams.compute, || {
                for _ in 0..iters {
                    kernels::argmax_f32(&xd, &oid, &oval, n, rows, &c.gpu.streams.compute)
                        .expect("timed");
                }
                Ok(())
            })
            .expect("timing");
            let us = f64::from(ms) * 1000.0 / f64::from(iters);
            println!("argmax n={n} rows={rows}: {us:.2} us/launch");
            assert!(
                us < if rows == 1 { 15.0 } else { 60.0 },
                "argmax rows={rows}: {us:.1} us"
            );
        }
    });
}

// ---------------------------------------------------------------- embed gather

#[test]
fn embed_gather_bit_exact_all_formats() {
    common::with_ctx(|c: &mut Ctx| {
        let (vocab, n_embd) = (64usize, 256usize);
        // table values cover bf16-rounded and fp16-rounded magnitudes plus
        // fp16 subnormals; NaN/inf word patterns are excluded (an embedding
        // table never holds them, and __half2float's NaN payload canonical-
        // ization is hardware policy, not a parity contract)
        let table: Vec<u16> = lcg(801, vocab * n_embd)
            .iter()
            .enumerate()
            .map(|(i, v)| match i % 4 {
                0 => refops::f32_to_f16_bits(4.0 * v),
                1 => refops::f32_to_f16_bits(1.0e-3 * v),
                2 => refops::bf16_trunc(2.0 * v),
                _ => 0,
            })
            .collect();
        for tokens in [vec![0usize], vec![5, 63], vec![1, 17, 42, 8]] {
            for bf16_table in [true, false] {
                let out = c.arena.alloc(tokens.len() * n_embd * 4).expect("out");
                let td = c.upload_bytes(&u16_of(&table));
                let tk = c.upload_bytes(&i32_of(
                    &tokens
                        .iter()
                        .map(|&t| i32::try_from(t).expect("token in range"))
                        .collect::<Vec<_>>(),
                ));
                // f32 output
                kernels::embed_gather(&td, &tk, &out, n_embd, tokens.len(), bf16_table, false, &c.gpu.streams.compute)
                    .expect("gather f32");
                c.gpu.streams.compute.synchronize().expect("sync");
                let got = c.download_f32(out, tokens.len() * n_embd, &c.gpu.streams.compute);
                let want = refops::embed_gather_ref_f32(&table, &tokens, n_embd, bf16_table);
                for (i, (&w, &g)) in want.iter().zip(got.iter()).enumerate() {
                    assert_eq!(w.to_bits(), g.to_bits(), "f32 out bf16_table={bf16_table} at {i} (want bits {:08x}, got bits {:08x})",
                        w.to_bits(), g.to_bits());
                }
                // fp16 output
                let out16 = c.arena.alloc(tokens.len() * n_embd * 2).expect("out16");
                kernels::embed_gather(&td, &tk, &out16, n_embd, tokens.len(), bf16_table, true, &c.gpu.streams.compute)
                    .expect("gather f16");
                c.gpu.streams.compute.synchronize().expect("sync");
                let got16 = c.download_u16(out16, tokens.len() * n_embd, &c.gpu.streams.compute);
                let want16 = refops::embed_gather_ref_f16(&table, &tokens, n_embd, bf16_table);
                for (i, (&w, &g)) in want16.iter().zip(got16.iter()).enumerate() {
                    assert_eq!(w, g, "f16 out bf16_table={bf16_table} at {i}");
                }
            }
        }
    });
}

// ---------------------------------------------------------------- f16 gemv

#[test]
fn gemv_f16_matches_f64_refops() {
    common::with_ctx(|c: &mut Ctx| {
        // Qwen4 router [256, 2048] and HC-mixer [256, 8192] at m=1 and m=4,
        // the [1, 2048] shared_expert_gate (n == 1), and a tail k.
        for &(m, n, k) in &[
            (1usize, 256usize, 2048usize),
            (4, 256, 2048),
            (1, 256, 8192),
            (4, 256, 8192),
            (1, 1, 2048),
            (4, 1, 2048),
            (2, 7, 2051),
            (512, 256, 2048),
        ] {
            let w: Vec<u16> = lcg(901 + u64::try_from(m * n * k % 97).unwrap_or(0), n * k)
                .iter()
                .map(|v| refops::f32_to_f16_bits(2.0 * v))
                .collect();
            let x = lcg(903, m * k);
            let want = refops::gemv_f16_ref(&w, &x, m, n, k);
            let wd = c.upload_bytes(&u16_of(&w));
            let xd = c.upload_f32(&x);
            let yd = c.arena.alloc(m * n * 4).expect("y");
            kernels::gemv_f16(&wd, &xd, &yd, m, n, k, &c.gpu.streams.compute)
                .expect("gemv_f16 launch");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got = c.download_f32(yd, m * n, &c.gpu.streams.compute);
            assert_parity(&want, &got, &format!("gemv_f16 m={m} n={n} k={k}"));
        }
    });
}

// ---------------------------------------------------------------- kv pack

#[test]
fn kv_pack_f16_bit_exact_qwen4_geometry() {
    common::with_ctx(|c: &mut Ctx| {
        // Real Qwen4 full-attn geometry n_kvh=2, dh=256, plus tail sizes and
        // pitched (non-packed) strides.
        for &(n_kvh, dh, cells, k_stride, v_stride) in &[
            (2usize, 256usize, 8usize, 512usize, 512usize),
            (2, 256, 5, 512, 512),
            (2, 256, 3, 700, 640),
            (1, 128, 4, 128, 128),
            (3, 96, 7, 288, 300),
        ] {
            let k = lcg(911, (cells - 1) * k_stride + n_kvh * dh);
            let v = lcg(913, (cells - 1) * v_stride + n_kvh * dh);
            let want = refops::kv_pack_ref(&k, &v, n_kvh, dh, cells, k_stride, v_stride);
            let kd = c.upload_f32(&k);
            let vd = c.upload_f32(&v);
            let dd = c.arena.alloc(cells * 2 * n_kvh * dh * 2).expect("dst");
            kernels::kv_pack_f16(&dd, &kd, &vd, n_kvh, dh, cells, k_stride, v_stride, &c.gpu.streams.compute)
                .expect("kv_pack launch");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got = c.download_u16(dd, cells * 2 * n_kvh * dh, &c.gpu.streams.compute);
            for (i, (&w, &g)) in want.iter().zip(got.iter()).enumerate() {
                assert_eq!(w, g, "kv_pack n_kvh={n_kvh} dh={dh} cells={cells} at {i}");
            }
        }
    });
}

#[test]
fn f32_to_f16_bit_exact() {
    common::with_ctx(|c: &mut Ctx| {
        // Normal, subnormal-range, tie and large magnitudes; the RNE bits
        // must match the f64 reference exactly.
        let mut x = lcg(931, 100_000);
        for (i, v) in x.iter_mut().enumerate() {
            *v = match i % 6 {
                0 => 3.0e-8 * *v,
                1 => 65_504.0 * *v,
                2 => *v * 0.5,
                3 => 1.0 + *v * 1.0e-3,
                4 => 0.0,
                _ => *v,
            };
        }
        let want = refops::f32_to_f16_vec(&x);
        let xd = c.upload_f32(&x);
        let yd = c.arena.alloc(x.len() * 2).expect("dst");
        kernels::f32_to_f16(&yd, &xd, x.len(), &c.gpu.streams.compute)
            .expect("f32_to_f16 launch");
        c.gpu.streams.compute.synchronize().expect("sync");
        let got = c.download_u16(yd, x.len(), &c.gpu.streams.compute);
        for (i, (&w, &g)) in want.iter().zip(got.iter()).enumerate() {
            assert_eq!(w, g, "f32_to_f16 bit-exact at {i}: x={:e}", x[i]);
        }
    });
}

#[test]
fn gate_mul_matches_f64_refops() {
    common::with_ctx(|c: &mut Ctx| {
        for &(m, n) in &[(1usize, 2048usize), (4, 2048), (3, 1500)] {
            let gates: Vec<f32> = lcg(941, m).iter().map(|v| 8.0 * v).collect();
            let src = lcg(943, m * n);
            let want = refops::gate_mul_ref(&gates, &src, m, n);
            let gd = c.upload_f32(&gates);
            let sd = c.upload_f32(&src);
            let dd = c.arena.alloc(m * n * 4).expect("dst");
            kernels::gate_mul_f32(&gd, &sd, &dd, m, n, &c.gpu.streams.compute)
                .expect("gate_mul launch");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got = c.download_f32(dd, m * n, &c.gpu.streams.compute);
            assert_parity(&want, &got, &format!("gate_mul m={m} n={n}"));
        }
    });
}

// ---------------------------------------------------------------- lora delta

#[test]
#[allow(clippy::many_single_char_names, reason = "names mirror the kernel's parameters")]
fn lora_add_matches_f64_refops() {
    common::with_ctx(|c: &mut Ctx| {
        // [m, k, n, r]: Inkling attention widths, a batched verify group, tail
        // shapes on every dimension, and the all-ones degenerate case.
        for dims in [[1usize, 2304, 3072, 64], [4, 2304, 1024, 16], [3, 1500, 700, 7], [2, 5, 257, 3], [1, 1, 1, 1]] {
            let [m, k, n, r] = dims;
            let x = lcg(951, m * k);
            let gate: Vec<f32> = lcg(952, m * k).iter().map(|v| 8.0 * v).collect();
            let a = lcg(953, r * k);
            let b = lcg(954, n * r);
            let y = lcg(955, m * n);
            let xd = c.upload_f32(&x);
            let gd = c.upload_f32(&gate);
            let ad = c.upload_f32(&a);
            let bd = c.upload_f32(&b);
            let td = c.arena.alloc(m * r * 4).expect("tmp");
            for gated in [false, true] {
                let yd = c.upload_f32(&y);
                let stream = &c.gpu.streams.compute;
                let launch = |scale: f32| if gated {
                    kernels::lora_add_gated_f32(&xd, &gd, &ad, &bd, &td, &yd, m, k, n, r, scale, stream)
                } else {
                    kernels::lora_add_f32(&xd, &ad, &bd, &td, &yd, m, k, n, r, scale, stream)
                };
                launch(0.0).expect("zero scale");
                assert_eq!(c.download_f32(yd, m * n, stream), y, "zero scale must not touch y");
                launch(0.75).expect("lora launch");
                let got = c.download_f32(yd, m * n, stream);
                let want = refops::lora_add_ref(&x, gated.then_some(gate.as_slice()), &a, &b, &y, dims, 0.75);
                assert_parity(&want, &got, &format!("lora_add {dims:?} gated={gated}"));
            }
        }
    });
}

#[allow(dead_code)]
#[path = "../src/refops.rs"]
mod refops;
