use super::{CudaStream, DeviceSlice, Error, Result, check, dim, inkwell_qwen4_attn_fp16, inkwell_qwen4_attn_qk_prep, inkwell_qwen4_attn_qk_prep_rows, pitch};

/// Fused q/k preparation for one token: per-head f64-sum rmsnorm, the output
/// gate sigmoid, and partial `RoPE` over `n_rot` of `dh` dims.
///
/// `qfull` is the q projection's `[n_qh][2 * dh]` (q, gate per head) plane,
/// `kraw` the k projection's `[n_kvh][dh]`; `freq` holds `n_rot / 2` f64
/// inverse frequencies. Writes `q`, `k` and `sigmoid(gate)`.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn attn_qk_prep(
    qfull: &DeviceSlice,
    qn: &DeviceSlice,
    kraw: &DeviceSlice,
    kn: &DeviceSlice,
    q: &DeviceSlice,
    k: &DeviceSlice,
    gate_sig: &DeviceSlice,
    freq: &DeviceSlice,
    pos: usize,
    n_qh: usize,
    n_kvh: usize,
    dh: usize,
    n_rot: usize,
    eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_attn_qk_prep";
    let nh = dim(ctx, "n_qh", n_qh)?;
    let nkv = dim(ctx, "n_kvh", n_kvh)?;
    let d = dim(ctx, "dh", dh)?;
    let nr = dim(ctx, "n_rot", n_rot)?;
    let p = pitch(ctx, "pos", pos)?;
    // SAFETY: live device buffers for the validated shape.
    unsafe {
        inkwell_qwen4_attn_qk_prep(
            qfull.as_f32(),
            qn.as_f32(),
            kraw.as_f32(),
            kn.as_f32(),
            q.as_f32(),
            k.as_f32(),
            gate_sig.as_f32(),
            freq.as_const_ptr().cast(),
            p,
            nh,
            nkv,
            d,
            nr,
            eps,
            i32::from(super::norm_f32()?),
            stream.raw(),
        );
    }
    check(ctx)
}

/// The f32-element pitches of the q/k preparation planes for a chunk of rows.
#[derive(Debug, Clone, Copy)]
pub struct QkPitches {
    /// Row pitch of the `q` projection output (`[n_qh][2 * dh]` per row).
    pub q_full: usize,
    /// Row pitch of the `k` projection output.
    pub k_raw: usize,
    /// Row pitch of the rotated q output.
    pub q: usize,
    /// Row pitch of the rotated k output.
    pub k: usize,
    /// Row pitch of the gate-sigmoid plane.
    pub gate_sig: usize,
}

/// [`attn_qk_prep`] for `rows` chunk rows at positions `pos0 + row`, pitched
/// planes.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn attn_qk_prep_rows(
    qfull: &DeviceSlice,
    qn: &DeviceSlice,
    kraw: &DeviceSlice,
    kn: &DeviceSlice,
    q: &DeviceSlice,
    k: &DeviceSlice,
    gate_sig: &DeviceSlice,
    freq: &DeviceSlice,
    pos0: usize,
    rows: usize,
    n_qh: usize,
    n_kvh: usize,
    dh: usize,
    n_rot: usize,
    eps: f32,
    pitches: QkPitches,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_attn_qk_prep_rows";
    let nh = dim(ctx, "n_qh", n_qh)?;
    let nkv = dim(ctx, "n_kvh", n_kvh)?;
    let d = dim(ctx, "dh", dh)?;
    let nr = dim(ctx, "n_rot", n_rot)?;
    let p0 = pitch(ctx, "pos0", pos0)?;
    let r = dim(ctx, "rows", rows)?;
    let qf = pitch(ctx, "q_full", pitches.q_full)?;
    let kr = pitch(ctx, "k_raw", pitches.k_raw)?;
    let qp = pitch(ctx, "q", pitches.q)?;
    let kp = pitch(ctx, "k", pitches.k)?;
    let gp = pitch(ctx, "gate_sig", pitches.gate_sig)?;
    // SAFETY: live device buffers sized by the caller for `rows` pitched planes.
    unsafe {
        inkwell_qwen4_attn_qk_prep_rows(
            qfull.as_f32(),
            qn.as_f32(),
            kraw.as_f32(),
            kn.as_f32(),
            q.as_f32(),
            k.as_f32(),
            gate_sig.as_f32(),
            freq.as_const_ptr().cast(),
            p0,
            r,
            nh,
            nkv,
            d,
            nr,
            eps,
            qf,
            kr,
            qp,
            kp,
            gp,
            i32::from(super::norm_f32()?),
            stream.raw(),
        );
    }
    check(ctx)
}

/// `GQA` decode attention over an fp16 KV cache (the exact default):
/// `gate * softmax(q k^T * scale) v` per q head.
///
/// `kv` is the paged fp16 cache (`2 * n_kvh * dh` values per cell: every kv
/// head's K, then every kv head's V), `block_table` maps page index to page,
/// and `ids` lists the `n_ids` cells to attend to (logical positions, each in
/// `[0, n_kv)`). `scratch` holds `n_qh * n_splits * (dh + 2)` f32 for the
/// flash-decoding partials.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape or a short scratch, [`Error::Cuda`] on
/// launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn attn_fp16(
    kv: &DeviceSlice,
    block_table: &DeviceSlice,
    page_tokens: usize,
    ids: &DeviceSlice,
    n_ids: usize,
    n_kv: usize,
    q: &DeviceSlice,
    gate: &DeviceSlice,
    out: &DeviceSlice,
    n_qh: usize,
    n_kvh: usize,
    dh: usize,
    scale: f32,
    scratch: &DeviceSlice,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_attn_fp16";
    let page = dim(ctx, "page_tokens", page_tokens)?;
    let ni = dim(ctx, "n_ids", n_ids)?;
    let nkv = dim(ctx, "n_kv", n_kv)?;
    let nh = dim(ctx, "n_qh", n_qh)?;
    let nkvh = dim(ctx, "n_kvh", n_kvh)?;
    let d = dim(ctx, "dh", dh)?;
    let sb = pitch(ctx, "scratch_bytes", scratch.len())?;
    // SAFETY: live device buffers; `scratch` is at least the size the wrapper
    // validates against the split count.
    unsafe {
        inkwell_qwen4_attn_fp16(
            kv.as_const_ptr().cast(),
            block_table.as_const_ptr().cast(),
            page,
            ids.as_const_ptr().cast(),
            ni,
            nkv,
            q.as_f32(),
            gate.as_f32(),
            out.as_f32(),
            nh,
            nkvh,
            d,
            scale,
            scratch.as_f32(),
            sb,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Bytes per trunk full-attention KV cell in NVFP4 block-16 format (512 code B + 64 scale B).
pub const KV_NVFP4_CELL_BYTES: usize = 576;

pub(super) fn nvfp4_extent(slice: &DeviceSlice, bytes: usize, alignment: usize) -> bool {
    slice.len() >= bytes && (slice.as_const_ptr() as usize).is_multiple_of(alignment)
}

pub(super) fn nvfp4_capacity(slab: &DeviceSlice) -> Result<i32> {
    if !nvfp4_extent(slab, KV_NVFP4_CELL_BYTES, 16)
        || !slab.len().is_multiple_of(KV_NVFP4_CELL_BYTES)
    {
        return Err(Error::Invalid("invalid NVFP4 slab extent or alignment".into()));
    }
    dim("nvfp4", "slab slots", slab.len() / KV_NVFP4_CELL_BYTES)
}
