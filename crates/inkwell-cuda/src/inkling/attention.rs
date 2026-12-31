use super::{AttnStrides, CudaStream, DeviceSlice, EXACT_MAX_NKV, K8v4Quality, KvFormat, MAX_SPLIT, Result, SPLIT_MIN_NKV, check, dim, inkwell_attn_decode_gqa3_exact, inkwell_attn_decode_reduce, inkwell_attn_decode_splitw, inkwell_attn_v8_init, inkwell_attn_v8_launch_ex, inkwell_attn_v8_release_stream, inkwell_flash_prefill_gqa3, inkwell_prefill_attn_wide, inkwell_prefill_attn_wide_fp32, invalid, ptr, split_partials_len};

/// Exact single-block GQA3 decode: one CTA per KV head scores the whole window
/// in f32 and softmaxes it exactly, then applies it to V.
///
/// `k`/`v` are FP16 (`head_dim` 128) views described by `st`;
/// `bias` is `[n_kv][b_s2]` per query head, `mask` holds `n_kv` additive
/// entries plus the zero-logit sink at `mask[n_kv]`. `out` is
/// `[n_kv_head * 3][HEAD_DIM]`. `d_nkv`, when given, is a device `i32` that
/// overrides `n_kv` at execution time (fixed-grid graph capture).
///
/// The path is structurally GQA3: the caller must supply exactly
/// `3 * n_kv_head` query heads, since the C wrapper derives the head count
/// from the KV head count. [`attn_decode`] enforces that before dispatching
/// here.
///
/// # Errors
/// [`Error::Invalid`] on an empty shape or `n_kv > `[`EXACT_MAX_NKV`],
/// [`Error::Cuda`] when the launch fails.
#[allow(
    clippy::too_many_arguments,
    reason = "launch ABI mirrors the C signature"
)]
pub fn attn_decode_exact(
    k: &DeviceSlice,
    v: &DeviceSlice,
    q: &DeviceSlice,
    bias: &DeviceSlice,
    mask: &DeviceSlice,
    out: &DeviceSlice,
    n_kv_head: usize,
    n_kv: usize,
    d_nkv: Option<&DeviceSlice>,
    d_row0: Option<&DeviceSlice>,
    st: AttnStrides,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "attn_decode_exact";
    if n_kv == 0 || n_kv_head == 0 {
        return Err(invalid(ctx, "n_kv and n_kv_head must be positive"));
    }
    // The dynamic shared memory is sized from the *host* `n_kv` even when a
    // device scalar supplies the live length, so the capacity itself must fit
    // the block limit.
    if n_kv > EXACT_MAX_NKV {
        return Err(invalid(
            ctx,
            "n_kv past the single-block shared-memory limit",
        ));
    }
    let (n_kv_head, n_kv) = (dim(ctx, "n_kv_head", n_kv_head)?, dim(ctx, "n_kv", n_kv)?);
    let (k_s1, k_s2) = (dim(ctx, "k_s1", st.k_s1)?, dim(ctx, "k_s2", st.k_s2)?);
    let (v_s1, v_s2) = (dim(ctx, "v_s1", st.v_s1)?, dim(ctx, "v_s2", st.v_s2)?);
    let (q_s2, b_s2) = (dim(ctx, "q_s2", st.q_s2)?, dim(ctx, "b_s2", st.b_s2)?);
    // SAFETY: every slice is a live device buffer sized by the caller for the
    // stride/length combination above; the optional length/row0 scalars are i32.
    unsafe {
        inkwell_attn_decode_gqa3_exact(
            k.as_const_ptr(),
            v.as_const_ptr(),
            q.as_f32(),
            bias.as_f32(),
            mask.as_f32(),
            out.as_f32(),
            n_kv_head,
            n_kv,
            d_nkv.map_or(std::ptr::null(), ptr::<i32>),
            d_row0.map_or(std::ptr::null(), ptr::<i32>),
            k_s1,
            k_s2,
            v_s1,
            v_s2,
            q_s2,
            b_s2,
            scale,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Split-K decode attention plus its merge: one pass over `chunk_len`-sized
/// KV chunks in `part`, then the reduce that folds them with the sink.
///
/// `n_kv` is the grid capacity (the widest length the caller will ever pass
/// through `d_nkv`); `part` must hold [`split_partials_len`]`(nh, nchunks)`
/// floats where `nchunks = ceil(n_kv / chunk_len)`, and `out` is
/// `[nh][HEAD_DIM]`. `fmt` selects the K/V row format; both use `st`'s byte
/// strides.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape or a `part` buffer that is too small,
/// [`Error::Cuda`] when a launch fails.
#[allow(
    clippy::too_many_arguments,
    reason = "launch ABI mirrors the C signature"
)]
pub fn attn_decode_split(
    k: &DeviceSlice,
    v: &DeviceSlice,
    meta: Option<&DeviceSlice>,
    q: &DeviceSlice,
    bias: &DeviceSlice,
    mask: &DeviceSlice,
    part: &DeviceSlice,
    out: &DeviceSlice,
    nh: usize,
    n_kv_head: usize,
    n_kv: usize,
    d_nkv: Option<&DeviceSlice>,
    d_row0: Option<&DeviceSlice>,
    st: AttnStrides,
    fmt: KvFormat,
    k8v4: Option<K8v4Quality<'_>>,
    chunk_len: usize,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "attn_decode_split";
    if n_kv == 0 || n_kv_head == 0 || nh == 0 || chunk_len == 0 {
        return Err(invalid(
            ctx,
            "n_kv, n_kv_head, nh and chunk_len must be positive",
        ));
    }
    if fmt == KvFormat::K8V4 && meta.is_none() {
        return Err(invalid(ctx, "K8V4 format requires metadata buffer"));
    }
    if !nh.is_multiple_of(n_kv_head) {
        return Err(invalid(ctx, "nh must be a multiple of n_kv_head"));
    }
    let nchunks = n_kv.div_ceil(chunk_len);
    if nchunks > MAX_SPLIT {
        return Err(invalid(ctx, "split grid past MAX_SPLIT; raise chunk_len"));
    }
    if part.len() < split_partials_len(nh, nchunks) * 4 {
        return Err(invalid(
            ctx,
            "partials buffer smaller than nh * nchunks * 130 f32",
        ));
    }
    let nsub = (nh / n_kv_head).div_ceil(3);
    if n_kv_head * nsub > 65_535 {
        return Err(invalid(ctx, "grid y dimension past 65535"));
    }
    let (nh_i, hkv_i) = (dim(ctx, "nh", nh)?, dim(ctx, "n_kv_head", n_kv_head)?);
    let (n_kv_i, nchunks_i) = (dim(ctx, "n_kv", n_kv)?, dim(ctx, "nchunks", nchunks)?);
    let (chunk_i, fmt_i) = (dim(ctx, "chunk_len", chunk_len)?, fmt.id());
    let (k_s1, k_s2) = (dim(ctx, "k_s1", st.k_s1)?, dim(ctx, "k_s2", st.k_s2)?);
    let (v_s1, v_s2) = (dim(ctx, "v_s1", st.v_s1)?, dim(ctx, "v_s2", st.v_s2)?);
    let (m_s1, m_s2) = (dim(ctx, "m_s1", st.m_s1)?, dim(ctx, "m_s2", st.m_s2)?);
    let (q_s2, b_s2) = (dim(ctx, "q_s2", st.q_s2)?, dim(ctx, "b_s2", st.b_s2)?);
    let d_ptr = d_nkv.map_or(std::ptr::null(), ptr::<i32>);
    let row0_ptr = d_row0.map_or(std::ptr::null(), ptr::<i32>);
    let meta_ptr = meta.map_or(std::ptr::null(), DeviceSlice::as_const_ptr);
    let (hk_rot, hv_rot, pkv_pat_ptr, pkv_idx_ptr) = if fmt == KvFormat::K8V4 {
        let opts = k8v4.unwrap_or_default();
        (
            i32::from(opts.hk_rot),
            i32::from(opts.hv_rot),
            opts.pkv_pat.map_or(std::ptr::null(), ptr::<f32>),
            opts.pkv_idx.map_or(std::ptr::null(), DeviceSlice::as_const_ptr),
        )
    } else {
        (0, 0, std::ptr::null(), std::ptr::null())
    };
    // SAFETY: every slice is a live device buffer sized by the caller for the
    // shape validated above.
    unsafe {
        inkwell_attn_decode_splitw(
            k.as_const_ptr(),
            v.as_const_ptr(),
            q.as_f32(),
            bias.as_f32(),
            mask.as_f32(),
            part.as_f32(),
            nh_i,
            hkv_i,
            n_kv_i,
            d_ptr,
            row0_ptr,
            k_s1,
            k_s2,
            v_s1,
            v_s2,
            meta_ptr,
            m_s1,
            m_s2,
            q_s2,
            b_s2,
            scale,
            chunk_i,
            fmt_i,
            hk_rot,
            pkv_pat_ptr,
            pkv_idx_ptr,
            stream.raw(),
        );
    }
    check(ctx)?;
    // SAFETY: same buffers; `part` was written by the launch above on the same
    // stream, so read-after-write is ordered.
    unsafe {
        inkwell_attn_decode_reduce(
            part.as_f32(),
            mask.as_f32(),
            out.as_f32(),
            nh_i,
            n_kv_i,
            d_ptr,
            nchunks_i,
            chunk_i,
            hv_rot,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Decode attention with the path chosen from the shape: the single-block
/// exact kernel for the GQA3 grouping below [`SPLIT_MIN_NKV`], the split kernel
/// otherwise.
///
/// # Errors
/// As [`attn_decode_exact`] and [`attn_decode_split`].
#[allow(
    clippy::too_many_arguments,
    reason = "launch ABI mirrors the C signature"
)]
pub fn attn_decode(
    k: &DeviceSlice,
    v: &DeviceSlice,
    meta: Option<&DeviceSlice>,
    q: &DeviceSlice,
    bias: &DeviceSlice,
    mask: &DeviceSlice,
    part: &DeviceSlice,
    out: &DeviceSlice,
    nh: usize,
    n_kv_head: usize,
    n_kv: usize,
    d_nkv: Option<&DeviceSlice>,
    d_row0: Option<&DeviceSlice>,
    st: AttnStrides,
    fmt: KvFormat,
    k8v4: Option<K8v4Quality<'_>>,
    chunk_len: usize,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    if fmt == KvFormat::F16 && nh == 3 * n_kv_head && n_kv < SPLIT_MIN_NKV {
        return attn_decode_exact(
            k, v, q, bias, mask, out, n_kv_head, n_kv, d_nkv, d_row0, st, scale, stream,
        );
    }
    attn_decode_split(
        k, v, meta, q, bias, mask, part, out, nh, n_kv_head, n_kv, d_nkv, d_row0, st, fmt, k8v4,
        chunk_len, scale, stream,
    )
}

/// Exact f32-softmax prefill attention (causal + sliding window) over an FP16
/// ring: one CTA per (KV head, 32-query block), K/V tiles reused by the three
/// GQA query heads.
///
/// `q`/`out` are `[count][nh][HEAD_DIM]` with `nh == 3 * n_kv_head`, `k`/`v`
/// are `[n_kv_head][kv_cap][HEAD_DIM]` halves and row `p` holds position
/// `p % kv_cap` when `swa_win` is non-zero (0 = no window). Query row `c`
/// sits at absolute position `pos0 + c`.
///
/// # Errors
/// [`Error::Invalid`] on a zero extent or a dimension past `i32`,
/// [`Error::Cuda`] when the launch fails.
#[allow(
    clippy::too_many_arguments,
    reason = "launch ABI mirrors the C signature"
)]
pub fn flash_prefill_gqa3(
    k: &DeviceSlice,
    v: &DeviceSlice,
    q: &DeviceSlice,
    out: &DeviceSlice,
    count: usize,
    pos0: usize,
    nh: usize,
    n_kv_head: usize,
    kv_cap: usize,
    swa_win: usize,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "flash_prefill_gqa3";
    if count == 0 || nh == 0 || n_kv_head == 0 || kv_cap == 0 {
        return Err(invalid(
            ctx,
            "count, nh, n_kv_head and kv_cap must be positive",
        ));
    }
    if nh != 3 * n_kv_head {
        return Err(invalid(ctx, "prefill path needs nh == 3 * n_kv_head"));
    }
    if swa_win != 0 && swa_win > kv_cap {
        return Err(invalid(ctx, "swa_win cannot exceed kv_cap"));
    }
    let (count_i, pos0_i) = (dim(ctx, "count", count)?, dim(ctx, "pos0", pos0)?);
    let (nh_i, hkv_i) = (dim(ctx, "nh", nh)?, dim(ctx, "n_kv_head", n_kv_head)?);
    let (cap_i, swa_i) = (dim(ctx, "kv_cap", kv_cap)?, dim(ctx, "swa_win", swa_win)?);
    // SAFETY: slices are live device buffers of the documented shape.
    unsafe {
        inkwell_flash_prefill_gqa3(
            k.as_const_ptr(),
            v.as_const_ptr(),
            q.as_f32(),
            out.as_f32(),
            count_i,
            pos0_i,
            nh_i,
            hkv_i,
            cap_i,
            swa_i,
            scale,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Eagerly load the PascalAttention v8 `__dp4a` cubin (fail-closed).
/// Returns `true` when loaded and enabled.
#[must_use]
pub fn attn_v8_init() -> bool {
    // SAFETY: only loads the embedded cubin and resolves function handles.
    unsafe { inkwell_attn_v8_init() == 1 }
}

/// Release or retire any PascalAttention v8 packing workspace owned by `stream`.
pub(crate) fn release_attn_v8_stream(stream: crate::sys::cudaStream_t) {
    // SAFETY: safe for any CUDA stream handle about to be destroyed; never
    // frees in-flight scratch before its recorded completion event signals.
    unsafe { inkwell_attn_v8_release_stream(stream) };
}

/// Exact FP32 64x64-tiled prefill attention baseline (`pf_attn_wide_kernel`).
///
/// # Errors
/// [`Error::Invalid`] on bad shapes, [`Error::Cuda`] on launch failure.
#[allow(
    clippy::too_many_arguments,
    reason = "launch ABI mirrors the C signature"
)]
pub fn prefill_attn_wide_fp32(
    k: &DeviceSlice,
    v: &DeviceSlice,
    q: &DeviceSlice,
    bias: Option<&DeviceSlice>,
    out: &DeviceSlice,
    count: usize,
    pos0: usize,
    nh: usize,
    kv_cap: usize,
    swa_win: usize,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "prefill_attn_wide_fp32";
    if count == 0 || nh == 0 || kv_cap == 0 {
        return Err(invalid(ctx, "count, nh and kv_cap must be positive"));
    }
    let (c_i, pos0_i) = (dim(ctx, "count", count)?, dim(ctx, "pos0", pos0)?);
    let (nh_i, cap_i) = (dim(ctx, "nh", nh)?, dim(ctx, "kv_cap", kv_cap)?);
    let swa_i = dim(ctx, "swa_win", swa_win)?;
    let b_ptr = bias.map_or(std::ptr::null(), ptr::<f32>);
    // SAFETY: slices are live device buffers sized for the documented layout.
    unsafe {
        inkwell_prefill_attn_wide_fp32(
            k.as_const_ptr(),
            v.as_const_ptr(),
            q.as_f32(),
            b_ptr,
            out.as_f32(),
            c_i,
            pos0_i,
            nh_i,
            cap_i,
            swa_i,
            scale,
            stream.raw(),
        );
    }
    check(ctx)
}

/// PascalAttention v8 `__dp4a` + `P_lo` residual prefill attention, ignoring
/// `INKWELL_INK_ATTN_DP4A` so A/B tests and benchmarks can compare both paths.
/// Returns `Ok(false)` when unavailable or unsupported.
///
/// # Errors
/// [`Error::Invalid`] on bad shapes, [`Error::Cuda`] on launch failure.
#[allow(
    clippy::too_many_arguments,
    reason = "launch ABI mirrors the C signature"
)]
pub fn prefill_attn_wide_v8(
    k: &DeviceSlice,
    v: &DeviceSlice,
    q: &DeviceSlice,
    bias: Option<&DeviceSlice>,
    out: &DeviceSlice,
    count: usize,
    pos0: usize,
    nh: usize,
    kv_cap: usize,
    swa_win: usize,
    scale: f32,
    stream: &CudaStream,
) -> Result<bool> {
    let ctx = "prefill_attn_wide_v8";
    if count == 0 || nh == 0 || kv_cap == 0 {
        return Err(invalid(ctx, "count, nh and kv_cap must be positive"));
    }
    let (c_i, pos0_i) = (dim(ctx, "count", count)?, dim(ctx, "pos0", pos0)?);
    let (nh_i, cap_i) = (dim(ctx, "nh", nh)?, dim(ctx, "kv_cap", kv_cap)?);
    let swa_i = dim(ctx, "swa_win", swa_win)?;
    let b_ptr = bias.map_or(std::ptr::null(), ptr::<f32>);
    // SAFETY: slices are live device buffers sized for the documented layout.
    let ok = unsafe {
        inkwell_attn_v8_launch_ex(
            k.as_const_ptr(),
            v.as_const_ptr(),
            q.as_f32(),
            b_ptr,
            out.as_f32(),
            c_i,
            pos0_i,
            nh_i,
            cap_i,
            swa_i,
            scale,
            1,
            stream.raw(),
        ) != 0
    };
    check(ctx)?;
    Ok(ok)
}

/// Wide prefill attention (`C > 32`): dispatches PascalAttention v8 when
/// enabled, falling back cleanly to exact FP32 `pf_attn_wide_kernel`.
///
/// # Errors
/// [`Error::Invalid`] on bad shapes, [`Error::Cuda`] on launch failure.
#[allow(
    clippy::too_many_arguments,
    reason = "launch ABI mirrors the C signature"
)]
pub fn prefill_attn_wide(
    k: &DeviceSlice,
    v: &DeviceSlice,
    q: &DeviceSlice,
    bias: Option<&DeviceSlice>,
    out: &DeviceSlice,
    count: usize,
    pos0: usize,
    nh: usize,
    kv_cap: usize,
    swa_win: usize,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "prefill_attn_wide";
    if count == 0 || nh == 0 || kv_cap == 0 {
        return Err(invalid(ctx, "count, nh and kv_cap must be positive"));
    }
    let (c_i, pos0_i) = (dim(ctx, "count", count)?, dim(ctx, "pos0", pos0)?);
    let (nh_i, cap_i) = (dim(ctx, "nh", nh)?, dim(ctx, "kv_cap", kv_cap)?);
    let swa_i = dim(ctx, "swa_win", swa_win)?;
    let b_ptr = bias.map_or(std::ptr::null(), ptr::<f32>);
    // SAFETY: slices are live device buffers sized for the documented layout.
    unsafe {
        inkwell_prefill_attn_wide(
            k.as_const_ptr(),
            v.as_const_ptr(),
            q.as_f32(),
            b_ptr,
            out.as_f32(),
            c_i,
            pos0_i,
            nh_i,
            cap_i,
            swa_i,
            scale,
            stream.raw(),
        );
    }
    check(ctx)
}
