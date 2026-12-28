//! Typed launchers for the DSpark MTP draft kernels in `inkling_spec.cu`.

use super::super::{check, dim, invalid, opt_f32, spec_ffi as ffi, CudaStream, DeviceSlice, Result};

/// DSpark MTP tap mix + optional RMSNorm (`[4][rows][dim]` -> `[n_rows][dim]`).
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn mtp_dflare_mix_norm(
    feats: &DeviceSlice,
    feat_stride: usize,
    row_stride: usize,
    alpha4: &DeviceSlice,
    w: Option<&DeviceSlice>,
    out: &DeviceSlice,
    n_rows: usize,
    dim_n: usize,
    eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "mtp_dflare_mix_norm";
    // SAFETY: caller sizes `feats` for 4 taps of `feat_stride` f32 and `out` for `n_rows * dim_n`.
    unsafe {
        ffi::inkwell_mtp_dflare_mix_norm(
            feats.as_f32(), dim(ctx, "feat_stride", feat_stride)?,
            dim(ctx, "row_stride", row_stride)?, alpha4.as_f32(), opt_f32(w), out.as_f32(),
            dim(ctx, "n_rows", n_rows)?, dim(ctx, "dim", dim_n)?, eps, stream.raw(),
        );
    }
    check(ctx)
}

/// DSpark MTP residual add + RMSNorm (optional `res` and `res_out`).
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn mtp_add_rmsnorm(
    x: &DeviceSlice,
    res: Option<&DeviceSlice>,
    w: &DeviceSlice,
    out: &DeviceSlice,
    res_out: Option<&DeviceSlice>,
    n_rows: usize,
    dim_n: usize,
    eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "mtp_add_rmsnorm";
    // SAFETY: caller sizes buffers for `n_rows * dim_n` f32.
    unsafe {
        ffi::inkwell_mtp_add_rmsnorm(
            x.as_f32(), opt_f32(res), w.as_f32(), out.as_f32(),
            res_out.map_or(std::ptr::null_mut(), DeviceSlice::as_f32),
            dim(ctx, "n_rows", n_rows)?, dim(ctx, "dim", dim_n)?, eps, stream.raw(),
        );
    }
    check(ctx)
}

/// DSpark MTP per-head RMSNorm + Neox RoPE (`hd == 128`).
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn mtp_qk_norm_rope(
    x: &DeviceSlice,
    w: &DeviceSlice,
    pos0: usize,
    nb: usize,
    nh: usize,
    hd: usize,
    theta: f32,
    eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "mtp_qk_norm_rope";
    if hd != 128 {
        return Err(invalid(ctx, "hd must be 128"));
    }
    // SAFETY: caller sizes `x` for `nb * nh * hd` f32 and `w` for `hd` f32.
    unsafe {
        ffi::inkwell_mtp_qk_norm_rope(
            x.as_f32(), w.as_f32(), dim(ctx, "pos0", pos0)?, dim(ctx, "nb", nb)?,
            dim(ctx, "nh", nh)?, dim(ctx, "hd", hd)?, theta, eps, stream.raw(),
        );
    }
    check(ctx)
}

/// Append FP32 MTP context K/V rows into the FP16 ring buffer `[cap][nkv][hd]`.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn mtp_kv_append_f16(
    src: &DeviceSlice,
    dst_f16: &DeviceSlice,
    pos0: usize,
    n_rows: usize,
    cap: usize,
    nkv: usize,
    hd: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "mtp_kv_append_f16";
    // SAFETY: caller sizes `src` for `n_rows * nkv * hd` f32 and `dst_f16` for `cap * nkv * hd` u16.
    unsafe {
        ffi::inkwell_mtp_kv_append_f16(
            src.as_f32(), dst_f16.as_ptr().cast(), dim(ctx, "pos0", pos0)?,
            dim(ctx, "n_rows", n_rows)?, dim(ctx, "cap", cap)?, dim(ctx, "nkv", nkv)?,
            dim(ctx, "hd", hd)?, stream.raw(),
        );
    }
    check(ctx)
}

/// DSpark MTP GQA-3 attention over FP16 ring cache + FP32 current block.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn mtp_gqa3_attn_f16(
    q: &DeviceSlice,
    kc_f16: &DeviceSlice,
    vc_f16: &DeviceSlice,
    kb: &DeviceSlice,
    vb: &DeviceSlice,
    out: &DeviceSlice,
    c: usize,
    win_lo: usize,
    cap: usize,
    nb: usize,
    nkv: usize,
    g: usize,
    hd: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "mtp_gqa3_attn_f16";
    // SAFETY: caller sizes all query/key/value/output buffers per documented dims.
    unsafe {
        ffi::inkwell_mtp_gqa3_attn_f16(
            q.as_f32(), kc_f16.as_const_ptr().cast(), vc_f16.as_const_ptr().cast(),
            kb.as_f32(), vb.as_f32(), out.as_f32(), dim(ctx, "c", c)?, dim(ctx, "win_lo", win_lo)?,
            dim(ctx, "cap", cap)?, dim(ctx, "nb", nb)?, dim(ctx, "nkv", nkv)?,
            dim(ctx, "g", g)?, dim(ctx, "hd", hd)?, stream.raw(),
        );
    }
    check(ctx)
}

/// Elementwise `silu(g) * u` for the DSpark MTP FFN.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
pub fn mtp_silu_mul(
    g: &DeviceSlice,
    u: &DeviceSlice,
    out: &DeviceSlice,
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "mtp_silu_mul";
    // SAFETY: caller sizes `g`, `u`, `out` for `n` f32.
    unsafe {
        ffi::inkwell_mtp_silu_mul(g.as_f32(), u.as_f32(), out.as_f32(), dim(ctx, "n", n)?, stream.raw());
    }
    check(ctx)
}

/// Pack `[state | w1_row | hid_i | f2]` into `rnn_in`.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn mtp_markov_pack(
    state: &DeviceSlice,
    w1_row: &DeviceSlice,
    hid_i: &DeviceSlice,
    f2: &DeviceSlice,
    rnn_in: &DeviceSlice,
    rank: usize,
    h: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "mtp_markov_pack";
    // SAFETY: caller sizes `rnn_in` for `2 * rank + 2 * h` f32.
    unsafe {
        ffi::inkwell_mtp_markov_pack(
            state.as_f32(), w1_row.as_f32(), hid_i.as_f32(), f2.as_f32(),
            rnn_in.as_f32(), dim(ctx, "rank", rank)?, dim(ctx, "h", h)?, stream.raw(),
        );
    }
    check(ctx)
}

/// Markov GRU state update + latent projection (`raw[3 * rank]`).
///
/// # Errors
/// Invalid shape or CUDA launch failure.
pub fn mtp_markov_gru(
    raw: &DeviceSlice,
    rnn_bias: &DeviceSlice,
    state: &DeviceSlice,
    latent: &DeviceSlice,
    rank: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "mtp_markov_gru";
    // SAFETY: caller sizes `raw`/`rnn_bias` for `3 * rank`, `state`/`latent` for `rank`.
    unsafe {
        ffi::inkwell_mtp_markov_gru(
            raw.as_f32(), rnn_bias.as_f32(), state.as_f32(), latent.as_f32(),
            dim(ctx, "rank", rank)?, stream.raw(),
        );
    }
    check(ctx)
}

/// `out[i] = ho[i] + bias[i] + res[i]`.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
pub fn mtp_add_bias_res(
    ho: &DeviceSlice,
    bias: &DeviceSlice,
    res: &DeviceSlice,
    out: &DeviceSlice,
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "mtp_add_bias_res";
    // SAFETY: caller sizes all four slices for `n` f32.
    unsafe {
        ffi::inkwell_mtp_add_bias_res(
            ho.as_f32(), bias.as_f32(), res.as_f32(), out.as_f32(), dim(ctx, "n", n)?, stream.raw(),
        );
    }
    check(ctx)
}

/// Device argmax + exact softmax probability of the winning token.
///
/// When `parts` (`(part_val, part_idx, part_sum)`, each `>= 64` elements) is
/// provided, uses a 64-block `float4` 1-pass online-softmax kernel across all
/// SMs (~22x faster than single-block fallback).
///
/// `softcap > 0` applies `softcap * tanh(v / softcap)` to each logit as it is
/// read; `logits` itself is left unchanged.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn mtp_argmax_prob(
    logits: &DeviceSlice,
    n: usize,
    softcap: f32,
    parts: Option<(&DeviceSlice, &DeviceSlice, &DeviceSlice)>,
    out_id: &DeviceSlice,
    out_prob: &DeviceSlice,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "mtp_argmax_prob";
    let (pv, pi, ps) = match parts {
        Some((v, i, s)) => (v.as_f32(), i.as_ptr().cast(), s.as_f32()),
        None => (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()),
    };
    // SAFETY: caller sizes `logits` for `n` f32, optional `parts` for 64 elements,
    // and scalar outputs for 1 element each.
    unsafe {
        ffi::inkwell_mtp_argmax_prob(
            logits.as_f32(), dim(ctx, "n", n)?, softcap, pv, pi, ps,
            out_id.as_ptr().cast(), out_prob.as_f32(), stream.raw(),
        );
    }
    check(ctx)
}
