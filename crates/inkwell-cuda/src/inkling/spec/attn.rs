//! Causal batched attention prep, exact GQA3 decode, and split-K decode launchers.

use super::super::{
    check, dim, invalid, opt_f32, ptr, ptr_mut, spec_ffi as ffi, split_partials_len, AttnStrides,
    CudaStream, DeviceSlice, Error, K8v4Quality, Result, EXACT_MAX_NKV, MAX_SPLIT,
};
use super::check_b;

/// Optional sink-projection + relative-bias gather configuration for
/// [`attn_qkvr_prep_causal_b`].
#[derive(Debug, Clone, Copy)]
pub struct SinkGatherB<'a> {
    /// BF16 sink projection weights `[nh][2 * ncols2]`.
    pub w: &'a DeviceSlice,
    /// Input hidden rows `[bsz][inp_bstride]`.
    pub inp: &'a DeviceSlice,
    /// Row stride in floats between consecutive tokens in `inp`.
    pub inp_bstride: usize,
    /// BF16 relative-bias projection table `[rel_extent + 1][16]`.
    pub rel_bias: &'a DeviceSlice,
    /// Device scalar holding the absolute position of token 0.
    pub pos0: &'a DeviceSlice,
    /// Optional device scalar holding `n_kv` for token 0.
    pub nkv0: Option<&'a DeviceSlice>,
    /// Float offset of the gathered bias plane inside each token's output row.
    pub bias_off: usize,
    /// Float stride between query heads in the gathered bias plane.
    pub ystride: usize,
    /// Static `n_kv` fallback when `nkv0` is `None`.
    pub nkv_static: usize,
    /// Number of BF16 pairs per row of `w`.
    pub ncols2: usize,
    /// Relative-distance mapping mode (`0`: full, `1`: SWA wrap, `2`: SWA reverse).
    pub mode: i32,
    /// Sliding-window width (`0` for full-attention layers).
    pub swa: i32,
    /// Maximum clamped relative distance in `rel_bias`.
    pub rel_extent: usize,
}

/// Causal batched `attn_qkvr_prep` with per-position `conv_snap` writes.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn attn_qkvr_prep_causal_b(
    proj: &DeviceSlice,
    proj_bstride: usize,
    nmax: usize,
    dynkv: Option<&DeviceSlice>,
    dynkv_bstride: usize,
    kw: &DeviceSlice,
    vw: &DeviceSlice,
    qw: Option<&DeviceSlice>,
    rw: Option<&DeviceSlice>,
    tau_b: Option<&DeviceSlice>,
    state: &DeviceSlice,
    conv_snap: Option<&DeviceSlice>,
    k_region_off: usize,
    v_region_off: usize,
    out: &DeviceSlice,
    out_bstride: usize,
    kvpos0: &DeviceSlice,
    kdst: Option<&DeviceSlice>,
    vdst: Option<&DeviceSlice>,
    mdst: Option<&DeviceSlice>,
    kvcap: usize,
    hd: usize,
    nh: usize,
    hkv: usize,
    nrel: usize,
    conv_scale: f32,
    qk_thr: f32,
    rel_thr: f32,
    k8v4: Option<K8v4Quality<'_>>,
    sink: Option<SinkGatherB<'_>>,
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_attn_qkvr_prep_causal_b";
    let b_i = check_b(ctx, bsz)?;
    // SAFETY: caller provides live device buffers sized per documented strides.
    unsafe {
        ffi::inkwell_spec_attn_qkvr_prep_causal_b(
            proj.as_f32(), dim(ctx, "proj_bstride", proj_bstride)?, dim(ctx, "nmax", nmax)?,
            opt_f32(dynkv), dim(ctx, "dynkv_bstride", dynkv_bstride)?, kw.as_f32(), vw.as_f32(),
            opt_f32(qw), opt_f32(rw), opt_f32(tau_b), state.as_f32(),
            conv_snap.map_or(std::ptr::null_mut(), DeviceSlice::as_f32),
            dim(ctx, "k_region_off", k_region_off)?, dim(ctx, "v_region_off", v_region_off)?,
            out.as_f32(), dim(ctx, "out_bstride", out_bstride)?, ptr::<i32>(kvpos0),
            kdst.map_or(std::ptr::null_mut(), ptr_mut::<u8>),
            vdst.map_or(std::ptr::null_mut(), ptr_mut::<u8>),
            mdst.map_or(std::ptr::null_mut(), ptr_mut::<u8>),
            dim(ctx, "kvcap", kvcap)?, dim(ctx, "hd", hd)?, dim(ctx, "nh", nh)?,
            dim(ctx, "hkv", hkv)?, dim(ctx, "nrel", nrel)?, conv_scale, qk_thr, rel_thr,
            k8v4.map_or(0, |q| i32::from(q.hk_rot)),
            k8v4.map_or(0, |q| i32::from(q.hv_rot)),
            opt_f32(k8v4.and_then(|q| q.pkv_pat)),
            k8v4.and_then(|q| q.pkv_idx).map_or(std::ptr::null_mut(), ptr_mut::<u8>),
            k8v4.and_then(|q| q.pkv_npat).map_or(std::ptr::null(), ptr::<i32>),
            sink.map_or(std::ptr::null(), |s| ptr::<u8>(s.w)),
            sink.map_or(std::ptr::null(), |s| s.inp.as_f32()),
            sink.map_or(0, |s| i32::try_from(s.inp_bstride).unwrap_or(0)),
            sink.map_or(std::ptr::null(), |s| ptr::<u8>(s.rel_bias)),
            sink.map_or(std::ptr::null(), |s| ptr::<i32>(s.pos0)),
            sink.and_then(|s| s.nkv0).map_or(std::ptr::null(), ptr::<i32>),
            sink.map_or(0, |s| i32::try_from(s.bias_off).unwrap_or(0)),
            sink.map_or(0, |s| i32::try_from(s.ystride).unwrap_or(0)),
            sink.map_or(0, |s| i32::try_from(s.nkv_static).unwrap_or(0)),
            sink.map_or(0, |s| i32::try_from(s.ncols2).unwrap_or(0)),
            sink.map_or(0, |s| s.mode), sink.map_or(0, |s| s.swa),
            sink.map_or(0, |s| i32::try_from(s.rel_extent).unwrap_or(0)),
            b_i, stream.raw(),
        );
    }
    check(ctx)
}

/// Causal batched exact GQA3 decode attention (`max_nkv_smem <= EXACT_MAX_NKV`).
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn attn_decode_exact_causal_b(
    k: &DeviceSlice,
    v: &DeviceSlice,
    q: &DeviceSlice,
    q_bstride: usize,
    bias: &DeviceSlice,
    b_bstride: usize,
    mask: &DeviceSlice,
    out: &DeviceSlice,
    o_bstride: usize,
    n_kv_head: usize,
    n_kv_base: usize,
    d_nkv0: Option<&DeviceSlice>,
    d_swa_row0: Option<&DeviceSlice>,
    swa_win: usize,
    st: AttnStrides,
    scale: f32,
    max_nkv_smem: usize,
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_attn_decode_exact_causal_b";
    let b_i = check_b(ctx, bsz)?;
    if max_nkv_smem == 0 || max_nkv_smem > EXACT_MAX_NKV {
        return Err(invalid(ctx, "max_nkv_smem outside 1..=EXACT_MAX_NKV"));
    }
    // SAFETY: caller sizes KV, Q, bias, mask and out for `bsz` causal queries.
    unsafe {
        ffi::inkwell_spec_attn_decode_gqa3_exact_causal_b(
            k.as_const_ptr(), v.as_const_ptr(), q.as_f32(), dim(ctx, "q_bstride", q_bstride)?,
            bias.as_f32(), dim(ctx, "b_bstride", b_bstride)?, mask.as_f32(), out.as_f32(),
            dim(ctx, "o_bstride", o_bstride)?, dim(ctx, "n_kv_head", n_kv_head)?,
            dim(ctx, "n_kv_base", n_kv_base)?, d_nkv0.map_or(std::ptr::null(), ptr::<i32>),
            d_swa_row0.map_or(std::ptr::null(), ptr::<i32>), dim(ctx, "swa_win", swa_win)?,
            dim(ctx, "k_s1", st.k_s1)?, dim(ctx, "k_s2", st.k_s2)?, dim(ctx, "v_s1", st.v_s1)?,
            dim(ctx, "v_s2", st.v_s2)?, dim(ctx, "q_s2", st.q_s2)?, dim(ctx, "b_s2", st.b_s2)?,
            scale, dim(ctx, "max_nkv_smem", max_nkv_smem)?, b_i, stream.raw(),
        );
    }
    check(ctx)
}

/// Dual-row (`B2`) causal exact GQA3 decode attention sharing KV tile reads
/// across pairs `(r0, r0 + 1)` (`max_nkv_smem <= EXACT_MAX_NKV`).
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn attn_decode_exact_causal_b2(
    k: &DeviceSlice,
    v: &DeviceSlice,
    q: &DeviceSlice,
    q_bstride: usize,
    bias: &DeviceSlice,
    b_bstride: usize,
    mask: &DeviceSlice,
    out: &DeviceSlice,
    o_bstride: usize,
    n_kv_head: usize,
    n_kv_base: usize,
    d_nkv0: Option<&DeviceSlice>,
    d_swa_row0: Option<&DeviceSlice>,
    swa_win: usize,
    st: AttnStrides,
    scale: f32,
    max_nkv_smem: usize,
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_attn_decode_exact_causal_b2";
    let b_i = check_b(ctx, bsz)?;
    if max_nkv_smem == 0 || max_nkv_smem > EXACT_MAX_NKV {
        return Err(invalid(ctx, "max_nkv_smem outside 1..=EXACT_MAX_NKV"));
    }
    // SAFETY: caller sizes KV, Q, bias, mask and out for `bsz` causal queries.
    unsafe {
        ffi::inkwell_spec_attn_decode_gqa3_exact_causal_b2(
            k.as_const_ptr(), v.as_const_ptr(), q.as_f32(), dim(ctx, "q_bstride", q_bstride)?,
            bias.as_f32(), dim(ctx, "b_bstride", b_bstride)?, mask.as_f32(), out.as_f32(),
            dim(ctx, "o_bstride", o_bstride)?, dim(ctx, "n_kv_head", n_kv_head)?,
            dim(ctx, "n_kv_base", n_kv_base)?, d_nkv0.map_or(std::ptr::null(), ptr::<i32>),
            d_swa_row0.map_or(std::ptr::null(), ptr::<i32>), dim(ctx, "swa_win", swa_win)?,
            dim(ctx, "k_s1", st.k_s1)?, dim(ctx, "k_s2", st.k_s2)?, dim(ctx, "v_s1", st.v_s1)?,
            dim(ctx, "v_s2", st.v_s2)?, dim(ctx, "q_s2", st.q_s2)?, dim(ctx, "b_s2", st.b_s2)?,
            scale, dim(ctx, "max_nkv_smem", max_nkv_smem)?, b_i, stream.raw(),
        );
    }
    check(ctx)
}

/// Dual-row (`B2`) causal split-K attention + reduce sharing historical KV
/// reads across pairs `(r0, r0 + 1)` (`B=3` handles row 2 in pair `(2, 3)`).
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn attn_decode_split_causal_b2(
    k: &DeviceSlice,
    v: &DeviceSlice,
    q: &DeviceSlice,
    q_bstride: usize,
    bias: &DeviceSlice,
    b_bstride: usize,
    mask: &DeviceSlice,
    part: &DeviceSlice,
    out: &DeviceSlice,
    o_bstride: usize,
    nh: usize,
    n_kv_head: usize,
    n_kv_cap: usize,
    d_nkv0: Option<&DeviceSlice>,
    d_swa_row0: Option<&DeviceSlice>,
    swa_win: usize,
    st: AttnStrides,
    chunk_len: usize,
    scale: f32,
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_attn_decode_split_causal_b2";
    let b_i = check_b(ctx, bsz)?;
    if n_kv_cap == 0 || chunk_len == 0 {
        return Err(invalid(ctx, "n_kv_cap and chunk_len must be positive"));
    }
    let nchunks = n_kv_cap.div_ceil(chunk_len);
    if nchunks > MAX_SPLIT {
        return Err(Error::Invalid(format!("{ctx}: nchunks {nchunks} past MAX_SPLIT")));
    }
    let part_bstride = split_partials_len(nh, nchunks);
    if part.len() < bsz * part_bstride * 4 {
        return Err(invalid(ctx, "partials buffer too small for batch"));
    }
    if !(q.as_const_ptr() as usize).is_multiple_of(16)
        || !q_bstride.is_multiple_of(4)
        || !st.q_s2.is_multiple_of(4)
    {
        return Err(invalid(ctx, "Q pointer and strides must be 16-byte (float4) aligned"));
    }
    // SAFETY: caller sizes KV, Q, bias, mask, part and out for `bsz`.
    unsafe {
        ffi::inkwell_spec_attn_decode_split_causal_b2(
            k.as_const_ptr(), v.as_const_ptr(), q.as_f32(), dim(ctx, "q_bstride", q_bstride)?,
            bias.as_f32(), dim(ctx, "b_bstride", b_bstride)?, mask.as_f32(), part.as_f32(),
            part_bstride, out.as_f32(), dim(ctx, "o_bstride", o_bstride)?, dim(ctx, "nh", nh)?,
            dim(ctx, "n_kv_head", n_kv_head)?, dim(ctx, "n_kv_cap", n_kv_cap)?,
            d_nkv0.map_or(std::ptr::null(), ptr::<i32>),
            d_swa_row0.map_or(std::ptr::null(), ptr::<i32>), dim(ctx, "swa_win", swa_win)?,
            dim(ctx, "k_s1", st.k_s1)?, dim(ctx, "k_s2", st.k_s2)?, dim(ctx, "v_s1", st.v_s1)?,
            dim(ctx, "v_s2", st.v_s2)?, dim(ctx, "q_s2", st.q_s2)?, dim(ctx, "b_s2", st.b_s2)?,
            scale, dim(ctx, "chunk_len", chunk_len)?, b_i, stream.raw(),
        );
    }
    check(ctx)
}

/// Dual-row (`B2`) causal split-K attention + reduce for `K8V4` (`nw = 2`,
/// matching `B = 1` `ink_attn_splitw<INK_KV_K8V4>` bit-for-bit when
/// `chunk_len = 512`).
///
/// # Errors
/// Invalid shape, misaligned `Q`, or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn attn_decode_split_causal_k8v4_b2(
    k: &DeviceSlice,
    v: &DeviceSlice,
    meta: &DeviceSlice,
    q: &DeviceSlice,
    q_bstride: usize,
    bias: &DeviceSlice,
    b_bstride: usize,
    mask: &DeviceSlice,
    part: &DeviceSlice,
    out: &DeviceSlice,
    o_bstride: usize,
    nh: usize,
    n_kv_head: usize,
    n_kv_cap: usize,
    d_nkv0: Option<&DeviceSlice>,
    d_swa_row0: Option<&DeviceSlice>,
    swa_win: usize,
    st: AttnStrides,
    k8v4: K8v4Quality<'_>,
    chunk_len: usize,
    scale: f32,
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_attn_decode_split_causal_k8v4_b2";
    let b_i = check_b(ctx, bsz)?;
    if n_kv_cap == 0 || chunk_len == 0 || nh != n_kv_head * 3 {
        return Err(invalid(ctx, "require nh == 3 * n_kv_head and positive n_kv_cap/chunk_len"));
    }
    let nchunks = n_kv_cap.div_ceil(chunk_len);
    if nchunks > MAX_SPLIT {
        return Err(Error::Invalid(format!("{ctx}: nchunks {nchunks} past MAX_SPLIT")));
    }
    let part_bstride = split_partials_len(nh, nchunks);
    if part.len() < bsz * part_bstride * 4 {
        return Err(invalid(ctx, "partials buffer too small for batch"));
    }
    if !(q.as_const_ptr() as usize).is_multiple_of(16)
        || !q_bstride.is_multiple_of(4)
        || !st.q_s2.is_multiple_of(4)
    {
        return Err(invalid(ctx, "Q pointer and strides must be 16-byte (float4) aligned"));
    }
    // SAFETY: caller sizes K8V4 KV/meta, Q, bias, mask, part and out for `bsz`.
    unsafe {
        ffi::inkwell_spec_attn_decode_split_causal_k8v4_b2(
            k.as_const_ptr(), v.as_const_ptr(), meta.as_const_ptr(),
            q.as_f32(), dim(ctx, "q_bstride", q_bstride)?,
            bias.as_f32(), dim(ctx, "b_bstride", b_bstride)?,
            mask.as_f32(), part.as_f32(), part_bstride,
            out.as_f32(), dim(ctx, "o_bstride", o_bstride)?,
            dim(ctx, "nh", nh)?, dim(ctx, "n_kv_head", n_kv_head)?,
            dim(ctx, "n_kv_cap", n_kv_cap)?,
            d_nkv0.map_or(std::ptr::null(), ptr::<i32>),
            d_swa_row0.map_or(std::ptr::null(), ptr::<i32>),
            dim(ctx, "swa_win", swa_win)?,
            dim(ctx, "k_s1", st.k_s1)?, dim(ctx, "k_s2", st.k_s2)?,
            dim(ctx, "v_s1", st.v_s1)?, dim(ctx, "v_s2", st.v_s2)?,
            dim(ctx, "m_s1", st.m_s1)?, dim(ctx, "m_s2", st.m_s2)?,
            dim(ctx, "q_s2", st.q_s2)?, dim(ctx, "b_s2", st.b_s2)?,
            scale, dim(ctx, "chunk_len", chunk_len)?,
            i32::from(k8v4.hk_rot), i32::from(k8v4.hv_rot),
            opt_f32(k8v4.pkv_pat),
            k8v4.pkv_idx.map_or(std::ptr::null(), ptr::<u8>),
            b_i, stream.raw(),
        );
    }
    check(ctx)
}

/// Causal batched split-K attention + reduce for 4K/16K full-attn layers.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn attn_decode_split_causal_b(
    k: &DeviceSlice,
    v: &DeviceSlice,
    q: &DeviceSlice,
    q_bstride: usize,
    bias: &DeviceSlice,
    b_bstride: usize,
    mask: &DeviceSlice,
    part: &DeviceSlice,
    out: &DeviceSlice,
    o_bstride: usize,
    nh: usize,
    n_kv_head: usize,
    n_kv_cap: usize,
    d_nkv0: Option<&DeviceSlice>,
    d_swa_row0: Option<&DeviceSlice>,
    swa_win: usize,
    st: AttnStrides,
    chunk_len: usize,
    scale: f32,
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_attn_decode_split_causal_b";
    let b_i = check_b(ctx, bsz)?;
    if n_kv_cap == 0 || chunk_len == 0 {
        return Err(invalid(ctx, "n_kv_cap and chunk_len must be positive"));
    }
    let nchunks = n_kv_cap.div_ceil(chunk_len);
    if nchunks > MAX_SPLIT {
        return Err(Error::Invalid(format!("{ctx}: nchunks {nchunks} past MAX_SPLIT")));
    }
    let part_bstride = split_partials_len(nh, nchunks);
    if part.len() < bsz * part_bstride * 4 {
        return Err(invalid(ctx, "partials buffer too small for batch"));
    }
    // SAFETY: caller sizes KV, Q, bias, mask, part and out for `bsz`.
    unsafe {
        ffi::inkwell_spec_attn_decode_split_causal_b(
            k.as_const_ptr(), v.as_const_ptr(), q.as_f32(), dim(ctx, "q_bstride", q_bstride)?,
            bias.as_f32(), dim(ctx, "b_bstride", b_bstride)?, mask.as_f32(), part.as_f32(),
            part_bstride, out.as_f32(), dim(ctx, "o_bstride", o_bstride)?, dim(ctx, "nh", nh)?,
            dim(ctx, "n_kv_head", n_kv_head)?, dim(ctx, "n_kv_cap", n_kv_cap)?,
            d_nkv0.map_or(std::ptr::null(), ptr::<i32>),
            d_swa_row0.map_or(std::ptr::null(), ptr::<i32>), dim(ctx, "swa_win", swa_win)?,
            dim(ctx, "k_s1", st.k_s1)?, dim(ctx, "k_s2", st.k_s2)?, dim(ctx, "v_s1", st.v_s1)?,
            dim(ctx, "v_s2", st.v_s2)?, dim(ctx, "q_s2", st.q_s2)?, dim(ctx, "b_s2", st.b_s2)?,
            scale, dim(ctx, "chunk_len", chunk_len)?, b_i, stream.raw(),
        );
    }
    check(ctx)
}
