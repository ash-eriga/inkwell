//! Typed launchers for the bit-exact speculative verification kernels
//! (`B = 2..=4`) and DSpark MTP draft kernels in `inkling_spec.cu`,
//! `exl3_aux_cubin.cu`, and `exl3_spec_cubin.cu`.

use super::{dim, invalid, spec_ffi as ffi, Result};

mod attn;
mod dense;
mod dflash;
mod moe;
mod mtp;
mod ops;

pub use attn::{
    attn_decode_exact_causal_b, attn_decode_exact_causal_b2, attn_decode_split_causal_b,
    attn_decode_split_causal_b2, attn_decode_split_causal_k8v4_b2, attn_qkvr_prep_causal_b,
    SinkGatherB,
};
pub use dense::{
    dense_gemv_batchf_b, dense_gemv_batchf_b_strided, dense_gemv_sf_ch2_b,
    dense_gemv_sf_ch2_dual_ka4_b, mix_ptrs_b, mix_ptrs_b_dev,
};
pub use dflash::{
    dflash_conv_quant_g128, dflash_dyn_conv, dflash_f16_gemm, dflash_gqa_attn_f16,
    dflash_pack_taps, dflash_q4_g128_gate_up, dflash_q4_g128_gemm, dflash_quant_x_g128,
    dflash_topk16_rows, DflashQ4, DFLASH_MAX_ROWS, DFLASH_TOPK_PARTS,
};
pub use moe::{
    moe_ragged_build, moe_ragged_build_bucketed, moe_ragged_epilogue_gu_had_in,
    moe_ragged_epilogue_gu_had_in_range, moe_ragged_gemv_s, moe_ragged_gemv_s_bucketed,
    moe_ragged_gemv_s_bucketed_range, moe_ragged_had_in, moe_ragged_had_in_range,
    moe_ragged_had_out_wsum, MoeRaggedBuckets, MoeRaggedMeta, MoeRaggedPager, MoeRaggedSplit,
    MoeResidency,
};
pub use mtp::{
    mtp_add_bias_res, mtp_add_rmsnorm, mtp_argmax_prob, mtp_dflare_mix_norm, mtp_gqa3_attn_f16,
    mtp_kv_append_f16, mtp_markov_gru, mtp_markov_pack, mtp_qk_norm_rope, mtp_silu_mul,
};
pub use ops::{
    conv_post_b, ctrl_one_b, ctrl_triad_b, gate_router_fused_b, had_in_gated_b, kv_sconv_b,
    loopcd_b, pack_route_ids, rmsnorm_mul_b, scatter_desc_rows, SpecDescUpdate,
};

/// Largest batch size supported by the specialized speculative verify kernels.
pub const SPEC_MAX_B: usize = 4;

/// Eagerly load the dedicated NVCC `exl3_spec_cubin` module (`sm_61`,
/// fail-closed). Must be called before CUDA graph capture. Returns `true`
/// when the NVCC cubin is active; callers fall back to clang `inkling_spec.cu`
/// otherwise.
#[must_use]
pub fn spec_cubin_init() -> bool {
    // SAFETY: idempotent driver module loaders; safe to call once or repeatedly.
    unsafe {
        let _ = ffi::inkwell_spec_attn_b2_init();
        ffi::inkwell_spec_cubin_init() == 1
    }
}

pub(super) fn check_b(ctx: &'static str, bsz: usize) -> Result<i32> {
    if !(1..=SPEC_MAX_B).contains(&bsz) {
        return Err(invalid(ctx, "batch size must be in 1..=4"));
    }
    dim(ctx, "bsz", bsz)
}
