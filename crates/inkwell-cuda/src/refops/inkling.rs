//! f64 refops for the ported Inkling kernels: GQA3 exact decode attention,
//! exact f32-softmax prefill attention, the FP16/E4M3 KV append formats, the
//! SWA ring mapping, and the loop glue. Same rounding contract as the parent
//! module: f64 accumulation, one rounding to f32 at the end, deterministic
//! inputs from [`super::lcg_f32`].
//!
//! KV payloads are passed as raw format bits (`u16` halves, `u8` E4M3), not as
//! f32: the format rounding is the caller's input, so the reference measures
//! the kernel's arithmetic and not the quantizer twice.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::must_use_candidate,
    clippy::missing_panics_doc,
    clippy::too_many_arguments,
    clippy::needless_range_loop
)]

use super::{f16_to_f64, f64_to_f16};
use inkwell_cuda::inkling::KvRing;

// ---------------------------------------------------------------- formats

/// Round an f32 through fp16 and back, the value a kernel sees after storing
/// into an FP16 KV row.
pub fn f16_round(v: f32) -> f32 {
    f16_to_f64(f64_to_f16(f64::from(v))) as f32
}

/// E4M3 (`e4m3fn`) encode, round-to-nearest-even, saturating at 448: the
/// exact semantics of `ink::e4m3_encode` in `inkling_common.cuh`. NaN and
/// anything past the format maximum saturate to `0x7e`/`0xfe`.
pub fn e4m3_encode(x: f32) -> u8 {
    let xb = x.to_bits();
    let sign = ((xb >> 24) & 0x80) as u8;
    let ax = x.abs();
    if ax.is_nan() || ax >= 448.0 {
        return sign | 0x7e;
    }
    if ax < 0.000_976_562_5 {
        return sign;
    }
    if ax < 0.015_625 {
        let q = (ax * 512.0).round_ties_even();
        return sign | (q.min(15.0) as u8);
    }
    let ib = ax.to_bits();
    let mut e = i32::from(((ib >> 23) & 0xff) as u8) - 127 + 7;
    let mut mant = i32::from(((ib >> 20) & 7) as u8);
    let rem = ib & 0xf_ffff;
    mant += i32::from(rem > 0x8_0000 || (rem == 0x8_0000 && mant & 1 != 0));
    if mant == 8 {
        mant = 0;
        e += 1;
    }
    if e > 15 || (e == 15 && mant >= 7) {
        return sign | 0x7e;
    }
    sign | ((e as u8) << 3) | (mant as u8)
}

/// E4M3 decode to f64. Exact: every E4M3 value is an f64 exactly.
pub fn e4m3_decode(b: u8) -> f64 {
    if b & 0x7f == 0x7f {
        return f64::NAN;
    }
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((b >> 3) & 15);
    let m = f64::from(b & 7);
    if e == 0 {
        return sign * m * 0.001_953_125;
    }
    sign * (1.0 + m / 8.0) * 2f64.powi(e - 7)
}

/// bf16 (the top 16 bits of an f32) to f64, exact.
pub fn bf16_to_f64(b: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(b) << 16))
}

// ---------------------------------------------------------------- ring

/// Row a token occupies: `pos % cap` in a wrapping ([`KvRing::Wrap`])
/// sliding-window ring, `pos` in a compact cache. Mirrors `ink::ring_row`.
pub fn kv_ring_row(pos: usize, cap: usize, ring: KvRing) -> usize {
    match ring {
        KvRing::Wrap => pos % cap,
        KvRing::Compact => pos,
    }
}

#[path = "inkling/attention.rs"]
mod attention;
#[allow(unused_imports, reason = "Parity binaries use different subsets of the reference API")]
pub use attention::{attn_decode_f16, attn_decode_e4m3, flash_prefill_f16};

#[path = "inkling/mix.rs"]
mod mix;
#[allow(unused_imports, reason = "Parity binaries use different subsets of the reference API")]
pub use mix::{softcap, clip, clip_l2, kv_sconv, mix_ref, qkvr_prep_ref};

#[path = "inkling/control.rs"]
mod control;
#[allow(unused_imports, reason = "Parity binaries use different subsets of the reference API")]
pub use control::{ctrl_ref, gf_ref, gf_ref_bf16, gate_router_ref};

#[path = "inkling/k8v4.rs"]
mod k8v4;
#[allow(unused_imports, reason = "Parity binaries use different subsets of the reference API")]
pub use k8v4::{
    H128_SCALE, PKV_MAX_PAT, PKV_NO_PAT, had128, pkv_mine_patterns, pkv_select_pattern,
    k8v4_quant_k, k8v4_quant_k_opts, k8v4_quant_v, k8v4_quant_v_opts,
    k8v4_dequant_k, k8v4_dequant_v, k8v4_dequant_v_opts,
    attn_decode_k8v4, attn_decode_k8v4_opts,
};
