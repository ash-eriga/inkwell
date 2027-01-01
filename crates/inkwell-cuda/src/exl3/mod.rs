//! Launch table for the `exl3/` kernel group: one static `extern "C"` symbol
//! per kernel, wrapped in typed launchers. No dynamic symbol lookup on the hot
//! path (DESIGN §5).
//!
//! EXL3 geometry: weights are `tk * tn` tiles of 16x16, each tile
//! `words_of(ka, halfk)` u32 words; `k = tk * 16`, `n = tn * 16`. Rates are
//! `K = ka + (halfk ? 0.5 : 0.0)` with ka in 1..=6 (K = 6 is Qwen4 `lm_head`).

use crate::q4cubin;
use inkwell_core::{Error, Result};

use crate::arena::DeviceSlice;
use crate::stream::CudaStream;



/// Trellis rate: `K = ka + 0.5 * halfk` bits per weight, ka in 1..=6.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rate {
    /// integer part of the bit rate
    pub ka: u8,
    /// half-bit tail (K = ka + 0.5)
    pub halfk: bool,
}

impl Rate {
    /// Ring words per 16x16 trellis tile.
    #[must_use]
    pub fn words(self) -> usize {
        let base = 256 * self.ka as usize;
        let bits = if self.halfk { base + 128 } else { base };
        bits / 32
    }

    /// `k`/`n` elements: 16 per tile row/column.
    #[must_use]
    pub fn valid(self) -> bool {
        matches!((self.ka, self.halfk), (1..=3, true) | (2..=6, false))
    }
}

fn dim(context: &'static str, name: &str, v: usize) -> Result<i32> {
    i32::try_from(v).map_err(|_| Error::Invalid(format!("{context}: {name} {v} exceeds i32 launch limits")))
}

/// Validated EXL3 weight shape: `k = tk*16` inputs, `n = tn*16` outputs.
#[derive(Debug, Clone, Copy)]
struct Shape {
    tk: i32,
    tn: i32,
}

/// Tile dims `(tk, tn)` of a weight shape, for callers that lay out
/// fused-launch scratch from Rust (rate-independent).
///
/// # Errors
/// [`Error::Invalid`] when the shape is unsupported.
pub fn proj_shape(k: usize, n: usize) -> Result<(i32, i32)> {
    const CTX: &str = "exl3_proj_shape";
    if k == 0 || n == 0 || !k.is_multiple_of(16) || !n.is_multiple_of(16) {
        return Err(Error::Invalid(format!(
            "{CTX}: k={k} n={n} must be positive multiples of 16"
        )));
    }
    Ok((dim(CTX, "tk", k / 16)?, dim(CTX, "tn", n / 16)?))
}

fn shape(context: &'static str, k: usize, n: usize, rate: Rate) -> Result<Shape> {
    if !rate.valid() {
        return Err(Error::Invalid(format!(
            "{context}: unsupported rate ka={} halfk={}",
            rate.ka, rate.halfk
        )));
    }
    if k == 0 || n == 0 || !k.is_multiple_of(16) || !n.is_multiple_of(16) {
        return Err(Error::Invalid(format!(
            "{context}: k={k} n={n} must be positive multiples of 16"
        )));
    }
    Ok(Shape {
        tk: dim(context, "tk", k / 16)?,
        tn: dim(context, "tn", n / 16)?,
    })
}

mod ffi;
use ffi::{inkwell_exl3_gemv_m1, inkwell_exl3_gemv_mb, inkwell_exl3_gemv_had, inkwell_exl3_had_in_b, inkwell_exl3_had_in_gated, inkwell_exl3_had_out_b, inkwell_exl3_moe_stage, inkwell_exl3_cache_resolve, inkwell_exl3_kslot_resolve, inkwell_exl3_moe_ccopy, inkwell_exl3_situ_pair, inkwell_exl3_swiglu_pair, inkwell_exl3_swiglu_split, inkwell_exl3_expert_wsum, inkwell_exl3_had_in_pf, inkwell_exl3_had_out_pf, inkwell_exl3_pf_swiglu, inkwell_exl3_try_pf_fused, inkwell_exl3_try_gemm_pf_dp4a, inkwell_exl3_gemm_pf, inkwell_dense_had_in_n, inkwell_dense_gemv_sf_ch2, inkwell_dense_gemv_sf_ch2_dual_ka4, inkwell_dense_gemv_batchf, inkwell_dense_sgemv_tgt, inkwell_dense_sf_ch2_launch, inkwell_dense_batchf_launch, inkwell_exl3_grouped_supported, inkwell_exl3_grouped};

mod decode;
pub use decode::{gemv_m1, gemv_batched, gemv_fused_had, DenseGemvProj, DenseGemvBatchArgs, dense_had_in_n, dense_gemv_sf_ch2, dense_gemv_sf_ch2_dual_ka4, dense_gemv_batchf};

mod hadamard;
pub use hadamard::{had_in_b, had_in, had_in_gated, had_out_b, had_out};

mod expert_cache;
pub use expert_cache::{moe_stage, ExpertBlobBytes, cache_resolve, kslot_resolve, moe_ccopy, situ_pair, swiglu_pair, swiglu_split, expert_wsum};

mod prefill;
pub use prefill::{had_in_pf, pf_swiglu, had_out_pf, gemm_pf, gemm_pf_q8, had_in_gemm_pf, pf_q8_planes, pf_q8_ready, pf_dp4a_enabled, pf_dp4a_mode, PfInput, try_pf_fused};

mod grouped;
pub use grouped::{GroupedProj, GroupedGeom, grouped_supported, grouped};

#[cfg(test)]
mod tests;
