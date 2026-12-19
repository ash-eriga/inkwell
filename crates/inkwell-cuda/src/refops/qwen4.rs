//! f64 refops for the ported Qwen4 kernels: hyper-connections, `DeltaNet`
//! step/multi/rollback, gated `RMSNorm`, QSA top-k, exact GQA decode/prefill
//! attention, PLE finish, and the `MoE` route/combine. Same rounding contract
//! as the parent module: f64 accumulation, one rounding to f32, and fp16 values
//! reached through [`super::f16_to_f64`].

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::must_use_candidate,
    clippy::missing_panics_doc,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use super::f16_to_f64;
use inkwell_cuda::qwen4::{NormGate, RouterGate};

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

// ---- hyper-connections ----

/// `mixed[r][e] = inv_hc * sum_s xn[r][s][e] * sigmoid(gate[r][s][e])`.
pub fn hc_pre(xn: &[f32], gate: &[f32], rows: usize, n: usize, hc: usize, inv_hc: f32) -> Vec<f32> {
    assert!(xn.len() >= rows * hc * n && gate.len() >= rows * hc * n);
    let mut out = vec![0f32; rows * n];
    for r in 0..rows {
        for e in 0..n {
            let mut acc = 0f64;
            for s in 0..hc {
                let i = (r * hc + s) * n + e;
                acc += f64::from(xn[i]) * sigmoid(f64::from(gate[i]));
            }
            out[r * n + e] = (acc * f64::from(inv_hc)) as f32;
        }
    }
    out
}

/// In-place `x[r][i] = silu(x[r][i] * inv_hc)` over the low-rank rows only.
pub fn hc_pre_act(x: &mut [f32], rows: usize, stride: usize, n: usize, inv_hc: f32) {
    for r in 0..rows {
        for i in 0..n {
            let p = &mut x[r * stride + i];
            *p = silu(f64::from(*p) * f64::from(inv_hc)) as f32;
        }
    }
}

/// `res[r][s][i] += block[r][i] * 2*sigmoid(inject[r][s] * inv_hc)`, in place.
pub fn hc_post(
    res: &mut [f32],
    block: &[f32],
    inject: &[f32],
    rows: usize,
    n: usize,
    hc: usize,
    inv_hc: f32,
) {
    for r in 0..rows {
        for i in 0..n {
            let b = f64::from(block[r * n + i]);
            for s in 0..hc {
                let w = 2.0 * sigmoid(f64::from(inject[r * hc + s]) * f64::from(inv_hc));
                let p = &mut res[(r * hc + s) * n + i];
                *p = (f64::from(*p) + b * w) as f32;
            }
        }
    }
}

/// The same add with the per-stream weights already formed.
pub fn hc_post_w(res: &mut [f32], block: &[f32], w: &[f32], rows: usize, n: usize, hc: usize) {
    for r in 0..rows {
        for i in 0..n {
            let b = f64::from(block[r * n + i]);
            for s in 0..hc {
                let p = &mut res[(r * hc + s) * n + i];
                *p = (f64::from(*p) + b * f64::from(w[r * hc + s])) as f32;
            }
        }
    }
}

/// Grouped `RMSNorm`: `y = (((x as f64) * inv) as f32) * w[r % streams]` with
/// `inv = 1 / sqrt(sum(x^2) / n + eps)` from one ordered f64 chain (the device's
/// serial arm; the parallel arm rounds inside the same tolerance).
pub fn grouped_norm(
    x: &[f32],
    w: &[f32],
    rows: usize,
    streams: usize,
    n: usize,
    eps: f32,
) -> Vec<f32> {
    assert!(x.len() >= rows * n);
    let mut y = vec![0f32; rows * n];
    for r in 0..rows {
        let xr = &x[r * n..(r + 1) * n];
        let mut acc = 0f64;
        for v in xr {
            acc += f64::from(*v) * f64::from(*v);
        }
        let inv = 1.0 / (acc / n as f64 + f64::from(eps)).sqrt();
        let wr = &w[(r % streams) * n..(r % streams) * n + n];
        for i in 0..n {
            let t = (f64::from(xr[i]) * inv) as f32;
            y[r * n + i] = t * wr[i];
        }
    }
    y
}

#[path = "qwen4/delta.rs"]
mod delta;
#[allow(unused_imports, reason = "Parity binaries use different subsets of the reference API")]
pub use delta::{conv1d_ring, conv1d_rows, deltanet_gate, gated_rmsnorm, DnStep, deltanet_step, deltanet_steps, deltanet_fold};

#[path = "qwen4/attention.rs"]
mod attention;
#[allow(unused_imports, reason = "Parity binaries use different subsets of the reference API")]
pub use attention::{QkPlanes, qk_prep, KvDtype, KvCache, attn_decode, RowCells, attn_online_rows};

#[path = "qwen4/routing.rs"]
mod routing;
#[allow(unused_imports, reason = "Parity binaries use different subsets of the reference API")]
pub use routing::{qsa_score_q8, qsa_topk, ple_norm_gate, ple_normed, ple_conv, ple_res_add, moe_route, moe_gather, moe_combine};
