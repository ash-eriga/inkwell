//! f64 host reference implementations for the parity suite. Every device
//! kernel gets one; the suite gates cosine >= 0.99999, SQNR >= 60 dB and
//! entry-wise finiteness agreement on real geometry, tail shapes, and extreme
//! inputs (DESIGN §6). Deterministic LCG inputs keep runs reproducible.

// Reference math deliberately narrows f64 accumulations to f32 outputs and
// converts raw u32 state to floats: the rounding under test is the kernel's,
// and the asserts are the documented contract of every function here.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_lossless,
    clippy::must_use_candidate,
    clippy::missing_panics_doc
)]

/// LCG-based deterministic data so tests and benchmarks are reproducible.
/// Values lie in `[-1, 1)`.
#[must_use]
pub fn lcg_f32(seed: u64, n: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(14_426_950_408_888_963_407);
        let u = ((state >> 33) as u32) as f32 / (u32::MAX as f32 / 2.0);
        out.push(u - 1.0);
    }
    out
}

/// f64 rmsnorm: `x / sqrt(mean(x^2) + eps) * w`, accumulation in ascending
/// index order in f64, scaled product rounded once to f32.
pub fn rmsnorm(x: &[f32], w: &[f32], rows: usize, n: usize, eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), rows * n);
    assert_eq!(w.len(), n);
    let mut y = vec![0f32; rows * n];
    for r in 0..rows {
        let xr = &x[r * n..(r + 1) * n];
        let mut acc = 0f64;
        for v in xr {
            acc += f64::from(*v) * f64::from(*v);
        }
        let inv = 1.0 / (acc / n as f64 + f64::from(eps)).sqrt();
        for (i, o) in y[r * n..(r + 1) * n].iter_mut().enumerate() {
            *o = ((f64::from(xr[i]) * inv) as f32) * w[i];
        }
    }
    y
}

/// f64 reference for `z = x + y`, computed in f64 and rounded once.
pub fn add(x: &[f32], y: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), y.len());
    x.iter()
        .zip(y.iter())
        .map(|(&a, &b)| (f64::from(a) + f64::from(b)) as f32)
        .collect()
}

/// f64 reference for `z = silu(x) * y` with `silu(v) = v / (1 + exp(-v))`.
/// The exp runs in f64: the kernel's f32 `expf` is the rounding under test,
/// not the reference's.
pub fn silu_mul(x: &[f32], y: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), y.len());
    x.iter()
        .zip(y.iter())
        .map(|(&g, &u)| {
            let g = f64::from(g);
            let s = g / (1.0 + (-g).exp());
            (s as f32) * u
        })
        .collect()
}

/// f64 reference for partial `RoPE`: pairs `(a, b)` at position `p` rotate by
/// `theta = p * base^(-2*i/n_rot)`; trig in f64, rounded once to f32.
/// `dim` is `2 * n_rot` here (the kernel's passthrough tail is a copy).
pub fn rope_partial(x: &[f32], rows: usize, n_rot: usize, base: f32, pos_offset: u64) -> Vec<f32> {
    let dim = 2 * n_rot;
    assert_eq!(x.len(), rows * dim);
    let mut out = x.to_vec();
    for r in 0..rows {
        let pos = pos_offset + r as u64;
        for i in 0..n_rot {
            let inv_freq = (base as f64).powf(-(2.0 * i as f64) / n_rot as f64);
            let theta = pos as f64 * inv_freq;
            let (cos_t, sin_t) = (theta.cos(), theta.sin());
            let re = f64::from(x[r * dim + 2 * i]);
            let im = f64::from(x[r * dim + 2 * i + 1]);
            out[r * dim + 2 * i] = (re * cos_t - im * sin_t) as f32;
            out[r * dim + 2 * i + 1] = (re * sin_t + im * cos_t) as f32;
        }
    }
    out
}

#[path = "refops/exl3.rs"]
mod exl3;
#[allow(unused_imports, reason = "Parity binaries use different subsets of the reference API")]
pub use exl3::{f16_to_f64, f64_to_f16, exl3_dec_mul1, exl3_step_widths, exl3_tile_perm, exl3_unpack_tile, exl3_words_of, exl3_had_in_ref, exl3_gemv_ref, bytesum_ref, exl3_had_out_ref, exl3_mul1_reference};

#[path = "refops/shared.rs"]
mod shared;
#[allow(unused_imports, reason = "Parity binaries use different subsets of the reference API")]
pub use shared::{swiglu_ref, situ_ref, expert_wsum_ref, argmax_ref, f32_to_f16_bits, embed_gather_ref_f32, embed_gather_ref_f16, gemv_f16_ref, kv_pack_ref, f32_to_f16_vec, bf16_trunc, gate_mul_ref, lora_add_ref};

#[path = "refops/inkling.rs"]
pub mod inkling;
#[path = "refops/qwen4.rs"]
pub mod qwen4;
