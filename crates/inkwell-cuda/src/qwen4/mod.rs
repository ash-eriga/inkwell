//! Launch table for the `qwen4/` kernel group: static `extern "C"`
//! symbols wrapped in typed launchers, no dynamic lookup on the hot path
//! (DESIGN §5).
//!
//! Geometry is the Qwen4-35B-A3B one. Per layer: 30 of 40 layers are `DeltaNet`
//! (`d_state` 128, 16 key and 32 value heads, a 4-tap depthwise conv over 8192
//! channels), the other 10 are full attention (16 q heads of 256 dims over 2 kv
//! heads, a 4-of-4 lightning indexer at 128 dims). Every block is wrapped in 4
//! hyper-connection streams of 2048, and 26 layers route to 8 of 256 experts.

// The launchers carry the C signature's own parameter names (`q`, `k`, `v`,
// `n_kh`, `n_kv`) so a reader can check the call against the declaration line by
// line; renaming them for clippy would cost that mapping.
// Arena sub-allocations are 256-byte aligned (`arena::ARENA_ALIGN`), so the
// u8 -> i32/f64 views below are aligned in fact; clippy can only see the cast.
#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::cast_ptr_alignment
)]

use crate::sys::check_launch as check;
use core::ffi::c_void;
use crate::q4cubin;

use inkwell_core::{Error, Result};

fn norm_f32() -> Result<bool> {
    Ok(inkwell_core::runtime_config::RuntimeConfig::global()?.qwen4().norm_f32)
}

use crate::arena::DeviceSlice;
use crate::stream::CudaStream;
use crate::sys::cudaStream_t;

/// `n_embd`: the model width, and the width of one hyper-connection stream.
pub const N_EMBD: usize = 2048;
/// Hyper-connection stream count.
pub const HC_MULT: usize = 4;
/// Hyper-connection low-rank width (`W_down_inject` rows before the inject rows).
pub const HC_RANK: usize = 256;
/// Query heads of a full-attention layer.
pub const N_HEAD: usize = 16;
/// KV heads of a full-attention layer (`GQA` 16:2).
pub const N_HEAD_KV: usize = 2;
/// Full-attention head dim.
pub const HEAD_DIM: usize = 256;
/// Rotated dims of the partial `RoPE`.
pub const N_ROT: usize = 64;
/// `1 / sqrt(head_dim)`: the attention score scale.
pub const ATTN_SCALE: f32 = 0.062_5;
/// `DeltaNet` state dim, and the l2-normalised q/k head dim.
pub const SSM_D_STATE: usize = 128;
/// `DeltaNet` key heads.
pub const SSM_N_K_HEAD: usize = 16;
/// `DeltaNet` value heads (the state is `[SSM_N_V_HEAD][SSM_D_STATE]^2` f32).
pub const SSM_N_V_HEAD: usize = 32;
/// Depthwise conv taps on the `DeltaNet` `qkvz` stream.
pub const SSM_CONV_K: usize = 4;
/// Conv channels: `q | k | v` of the `DeltaNet` block.
pub const SSM_CONV_CHANNELS: usize = 8192;
/// Lightning-indexer heads.
pub const IDX_N_HEAD: usize = 4;
/// Lightning-indexer head dim.
pub const IDX_DIM: usize = 128;
/// Indexer score scale: `1 / sqrt(IDX_DIM)`.
pub const IDX_SCORE_SCALE: f32 = 0.088_388_346;
/// Experts per routed `MoE` layer.
pub const N_EXPERT: usize = 256;
/// Experts active per token.
pub const N_EXPERT_USE: usize = 8;

/// Elements of one `DeltaNet` `pending` slot:
/// `decay[n_vh] | delta[n_vh][dv] | ks[n_kh][dk]`.
pub const DELTANET_PENDING: usize =
    SSM_N_V_HEAD + SSM_N_V_HEAD * SSM_D_STATE + SSM_N_K_HEAD * SSM_D_STATE;

/// Which nonlinearity the gated `RMSNorm` applies to its `z` input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormGate {
    /// `silu(z)`: the ggml `DeltaNet` convention.
    Silu,
    /// `sigmoid(z)`: the attention-block and SSM block norm this model uses.
    Sigmoid,
}

impl NormGate {
    const fn flag(self) -> i32 {
        match self {
            Self::Silu => 1,
            Self::Sigmoid => 0,
        }
    }
}

/// How [`grouped_norm`] reduces the sum of squares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormReduce {
    /// One ordered f64 chain by thread 0: the host's `rmsnorm_into` bits.
    Serial,
    /// Strided f64 partials combined in ascending order: faster, one bit off the
    /// serial chain, and only for planes outside the residual stream.
    Parallel,
    /// Warp-shuffle f32 reduction (`float4` vectorized, avoids 1/32-rate f64 on sm_61).
    ParallelF32,
}

impl NormReduce {
    const fn flag(self) -> i32 {
        match self {
            Self::Serial => 0,
            Self::Parallel => 1,
            Self::ParallelF32 => 3,
        }
    }
}

/// Which gate the `MoE` router applies before selecting the top-k experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouterGate {
    /// `softmax(logits)` over all `n_experts`.
    Softmax,
    /// `sigmoid(logit)` per expert.
    Sigmoid,
}

impl RouterGate {
    const fn flag(self) -> i32 {
        match self {
            Self::Softmax => 0,
            Self::Sigmoid => 1,
        }
    }
}



/// Narrow a dimension to `i32` for the C launch ABI, rejecting out-of-range
/// shapes instead of truncating.
fn dim(context: &'static str, name: &str, v: usize) -> Result<i32> {
    i32::try_from(v)
        .map_err(|_| Error::Invalid(format!("{context}: {name} {v} exceeds i32 launch limits")))
}

/// Narrow an element pitch to the ABI's `long long`.
fn pitch(context: &'static str, name: &str, v: usize) -> Result<i64> {
    i64::try_from(v)
        .map_err(|_| Error::Invalid(format!("{context}: {name} {v} exceeds i64 pitch limits")))
}

mod ffi;
use ffi::{inkwell_qwen4_conv1d_ring, inkwell_qwen4_conv1d_rows, inkwell_qwen4_conv_copy, inkwell_qwen4_deltanet_gate, inkwell_qwen4_gated_rmsnorm, inkwell_qwen4_deltanet_step, inkwell_qwen4_deltanet_step_pending, inkwell_qwen4_deltanet_step_multi, inkwell_qwen4_deltanet_step_multi_folded, inkwell_qwen4_deltanet_step_multi5_folded, inkwell_qwen4_deltanet_chunk, inkwell_qwen4_deltanet_fold, inkwell_qwen4_deltanet_fold_layers, inkwell_qwen4_attn_qk_prep, inkwell_qwen4_attn_qk_prep_rows, inkwell_qwen4_kv_pack_nvfp4, inkwell_qwen4_kv_scatter_nvfp4, inkwell_qwen4_nvfp4_scale_parity, inkwell_qwen4_attn_nvfp4_rows, inkwell_qwen4_attn_online_nvfp4_rows, inkwell_qwen4_attn_online_nvfp4_rows_dense, inkwell_qwen4_attn_dp4a_nvfp4_rows, inkwell_qwen4_attn_dp4a_fp16_rows, inkwell_qwen4_attn_online_fp16_rows, inkwell_qwen4_attn_fp16_rows, inkwell_qwen4_attn_fp16, inkwell_qwen4_attn_paged_q8, inkwell_qwen4_attn_online_rows, inkwell_qwen4_qsa_rows, inkwell_qwen4_qsa_indexer_prep, inkwell_qwen4_qsa_indexer_prep_snaps, inkwell_qwen4_qsa_rows_metadata, inkwell_qwen4_qsa_expand_rows, inkwell_qwen4_qsa_score_q8, inkwell_qwen4_qsa_topk, inkwell_qwen4_qsa_scatter, inkwell_qwen4_hc_pre, inkwell_qwen4_hc_pre_act, inkwell_qwen4_hc_post, inkwell_qwen4_hc_post_w, inkwell_qwen4_grouped_norm, inkwell_qwen4_ple_norm_gate, inkwell_qwen4_ple_normed, inkwell_qwen4_ple_conv, inkwell_qwen4_ple_res_add, inkwell_qwen4_moe_route, inkwell_qwen4_moe_scatter};

mod ffi1;
use ffi1::{inkwell_qwen4_moe_gather, inkwell_qwen4_moe_combine, inkwell_q4_moe_gate_up, inkwell_q4_moe_down, inkwell_q4_mtp_route};

mod delta;
pub use delta::{deltanet_gate, gated_rmsnorm, deltanet_step, deltanet_step_pending, DeltaRows, deltanet_step_multi, deltanet_step_multi_folded, deltanet_step_multi5_folded, deltanet_chunk, deltanet_fold, deltanet_fold_layers};
mod conv;
pub use conv::conv_verify;
pub use conv::{conv1d_ring, conv1d_rows, conv_copy};

mod attention;
pub use attention::{attn_qk_prep, QkPitches, attn_qk_prep_rows, attn_fp16, KV_NVFP4_CELL_BYTES};

mod attn_v8;
pub(crate) use attn_v8::release_attn_v8_stream;
pub use attn_v8::{attn_dp4a_fp16_rows, attn_dp4a_fp16_rows_clang, attn_dp4a_nvfp4_rows, attn_dp4a_nvfp4_rows_clang, attn_v8_dense_fp16, attn_v8_dense_nvfp4, attn_v8_init};

mod paged_attention;
pub use paged_attention::{kv_pack_nvfp4, kv_scatter_nvfp4, nvfp4_scale_parity, attn_nvfp4_rows, attn_nvfp4_rows_fp32, attn_online_nvfp4_rows, attn_online_nvfp4_rows_dense, attn_online_fp16_rows, attn_fp16_rows, attn_paged_q8, CellList, attn_online_rows};

mod qsa;
pub use qsa::{qsa_score_q8, qsa_topk, qsa_scatter};

mod hc_ple;
pub use hc_ple::{hc_pre, hc_pre_act, hc_post, hc_post_w, grouped_norm, ple_norm_gate, ple_normed, ple_conv, ple_res_add};
pub use hc_ple::hc_up_pre_fused;

mod moe;
pub use moe::{moe_route, moe_gather, moe_scatter, moe_combine, moe_gate_up, moe_down, mtp_route};

mod qsa_rows;
pub use qsa_rows::{qsa_rows, qsa_indexer_prep, qsa_indexer_prep_snaps, qsa_rows_metadata, qsa_expand_rows};

mod dfly2;
pub use dfly2::{
    add3 as dfly2_add3, add_inplace as dfly2_add_inplace, attn_batch as dfly2_attn_batch,
    attn_combine as dfly2_attn_combine, capture_fp16 as dfly2_capture_fp16,
    capture_nvfp4 as dfly2_capture_nvfp4, conf_sigmoid as dfly2_conf_sigmoid,
    dequant_nvfp4_compact as dfly2_dequant_nvfp4_compact, gather_nvfp4 as dfly2_gather_nvfp4,
    cat2 as dfly2_cat2, mtp_slot0 as dfly2_mtp_slot0, norm_rope as dfly2_norm_rope,
    rmsnorm_f16g as dfly2_rmsnorm_f16g, sigmoid_inplace as dfly2_sigmoid,
    split_qgate as dfly2_split_qgate, ATTN_PARTIAL_FLOATS,
};
