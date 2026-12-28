//! Typed launchers for the `DFlash` 2 draft kernels in `inkling_spec.cu`.

use super::super::{check, dim, invalid, spec_ffi as ffi, CudaStream, DeviceSlice, Result};

/// Most rows one `DFlash` 2 launch accepts.
pub const DFLASH_MAX_ROWS: usize = 8;
const GROUP: usize = 128;
const TOP_K: usize = 16;
/// Most vocabulary slices the top-16 kernel sorts, and so its scratch rows.
pub const DFLASH_TOPK_PARTS: usize = 256;
/// Logits per slice: 256 threads holding four each.
const TOPK_SPAN: usize = 1024;
/// Most Q4 matrices one [`dflash_q4_g128_gemm`] launch accepts.
const MAX_PROJS: usize = 3;

/// A borrowed Q4 group-128 matrix `[n][k]`.
#[derive(Clone, Copy, Debug)]
pub struct DflashQ4<'a> {
    /// `[n][k / 2]` bytes, two `q + 8` nibbles each.
    pub qdata: &'a DeviceSlice,
    /// FP16 `[n][k / 128]` group scales.
    pub scales: &'a DeviceSlice,
    /// Input columns.
    pub k: usize,
    /// Output columns.
    pub n: usize,
}

impl DflashQ4<'_> {
    /// Check the buffers and that `n` fills whole blocks of `cols` columns.
    fn check(&self, ctx: &'static str, k: usize, cols: usize) -> Result<()> {
        if k == 0 || k % GROUP != 0 || self.k != k {
            return Err(invalid(ctx, "k must be one shared positive multiple of 128"));
        }
        if self.n == 0 || self.n % cols != 0 {
            return Err(invalid(ctx, "n must fill whole blocks"));
        }
        need_vec4(ctx, self.qdata, self.n * (k / 2), 1)?;
        need(ctx, self.scales, self.n * (k / GROUP), 2)
    }
}

/// `s` must hold at least `elems` elements of `width` bytes.
fn need(ctx: &'static str, s: &DeviceSlice, elems: usize, width: usize) -> Result<()> {
    if s.len() < elems * width {
        return Err(invalid(ctx, "device buffer too small"));
    }
    Ok(())
}

/// [`need`] for a buffer the kernel accesses in 16-byte vectors.
fn need_vec4(ctx: &'static str, s: &DeviceSlice, elems: usize, width: usize) -> Result<()> {
    if s.as_const_ptr() as usize % 16 != 0 {
        return Err(invalid(ctx, "device buffer must be 16-byte aligned"));
    }
    need(ctx, s, elems, width)
}

fn check_rows(ctx: &'static str, rows: usize) -> Result<i32> {
    if !(1..=DFLASH_MAX_ROWS).contains(&rows) {
        return Err(invalid(ctx, "rows must be in 1..=8"));
    }
    dim(ctx, "rows", rows)
}

/// Concatenate four target taps per row (`[4][rows][dim]` -> `[rows][4 * dim]`).
///
/// # Errors
/// Invalid shape or CUDA launch failure.
pub fn dflash_pack_taps(
    feats: &DeviceSlice,
    feat_stride: usize,
    row_stride: usize,
    out: &DeviceSlice,
    n_rows: usize,
    dim_n: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "dflash_pack_taps";
    let rows = check_rows(ctx, n_rows)?;
    need(ctx, feats, 3 * feat_stride + (n_rows - 1) * row_stride + dim_n, 4)?;
    need(ctx, out, n_rows * 4 * dim_n, 4)?;
    // SAFETY: both buffers were bounds-checked above.
    unsafe {
        ffi::inkwell_dflash_pack_taps(
            feats.as_f32(), dim(ctx, "feat_stride", feat_stride)?,
            dim(ctx, "row_stride", row_stride)?, out.as_f32(), rows,
            dim(ctx, "dim", dim_n)?, stream.raw(),
        );
    }
    check(ctx)
}

/// Quantize `[rows][k]` f32 to int8 with one scale per 128 values.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
pub fn dflash_quant_x_g128(
    x: &DeviceSlice,
    xq: &DeviceSlice,
    xs: &DeviceSlice,
    rows: usize,
    k: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "dflash_quant_x_g128";
    let rows_i = check_rows(ctx, rows)?;
    if k == 0 || k % GROUP != 0 {
        return Err(invalid(ctx, "k must be a positive multiple of 128"));
    }
    need(ctx, x, rows * k, 4)?;
    need(ctx, xq, rows * k, 1)?;
    need(ctx, xs, rows * (k / GROUP), 4)?;
    // SAFETY: every buffer was bounds-checked above.
    unsafe {
        ffi::inkwell_dflash_quant_x_g128(
            x.as_f32(), xq.as_ptr().cast(), xs.as_f32(),
            rows_i, dim(ctx, "k", k)?, stream.raw(),
        );
    }
    check(ctx)
}

/// The start conv of [`dflash_dyn_conv`] followed by [`dflash_quant_x_g128`]
/// of its output, in one launch.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn dflash_conv_quant_g128(
    x: &DeviceSlice,
    base: &DeviceSlice,
    cf: &DeviceSlice,
    xq: &DeviceSlice,
    xs: &DeviceSlice,
    nb: usize,
    h: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "dflash_conv_quant_g128";
    let nb_i = check_rows(ctx, nb)?;
    if h == 0 || h % GROUP != 0 {
        return Err(invalid(ctx, "h must be a positive multiple of 128"));
    }
    need(ctx, x, nb * h, 4)?;
    need(ctx, base, 4 * h, 4)?;
    need(ctx, cf, nb * 4 * (h / 16), 4)?;
    need(ctx, xq, nb * h, 1)?;
    need(ctx, xs, nb * (h / GROUP), 4)?;
    // SAFETY: every buffer was bounds-checked above.
    unsafe {
        ffi::inkwell_dflash_conv_quant_g128(
            x.as_f32(), base.as_f32(), cf.as_f32(), xq.as_ptr().cast(), xs.as_f32(),
            nb_i, dim(ctx, "h", h)?, stream.raw(),
        );
    }
    check(ctx)
}

/// `y[rows][n] = x[rows][k] * W^T` for one to three Q4 matrices sharing the
/// input quantized by [`dflash_quant_x_g128`], in one launch.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
pub fn dflash_q4_g128_gemm(
    projs: &[(DflashQ4<'_>, &DeviceSlice)],
    xq: &DeviceSlice,
    xs: &DeviceSlice,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "dflash_q4_g128_gemm";
    let rows_i = check_rows(ctx, rows)?;
    if !(1..=MAX_PROJS).contains(&projs.len()) {
        return Err(invalid(ctx, "one launch takes 1..=3 matrices"));
    }
    let k = projs[0].0.k;
    let mut qdata = [std::ptr::null::<u8>(); MAX_PROJS];
    let mut scales = [std::ptr::null::<u16>(); MAX_PROJS];
    let mut out = [std::ptr::null_mut::<f32>(); MAX_PROJS];
    let mut cols = [0i32; MAX_PROJS];
    for (i, (w, y)) in projs.iter().enumerate() {
        w.check(ctx, k, 16)?;
        need(ctx, y, rows * w.n, 4)?;
        qdata[i] = w.qdata.as_const_ptr();
        scales[i] = w.scales.as_const_ptr().cast();
        out[i] = y.as_f32();
        cols[i] = dim(ctx, "n", w.n)?;
    }
    need_vec4(ctx, xq, rows * k, 1)?;
    need(ctx, xs, rows * (k / GROUP), 4)?;
    // SAFETY: every device buffer was bounds-checked above, and the host
    // arrays hold the three entries the launcher reads before it returns.
    unsafe {
        ffi::inkwell_dflash_q4_g128_gemm(
            qdata.as_ptr(), scales.as_ptr(), out.as_ptr(), cols.as_ptr(),
            xq.as_const_ptr().cast(), xs.as_f32(),
            rows_i, dim(ctx, "k", k)?, stream.raw(),
        );
    }
    check(ctx)
}

/// `act[rows][n] = silu(gate * x) * (up * x)` for two Q4 matrices of the same
/// shape and an input quantized by [`dflash_quant_x_g128`].
///
/// # Errors
/// Invalid shape or CUDA launch failure.
pub fn dflash_q4_g128_gate_up(
    gate: DflashQ4<'_>,
    up: DflashQ4<'_>,
    xq: &DeviceSlice,
    xs: &DeviceSlice,
    act: &DeviceSlice,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "dflash_q4_g128_gate_up";
    let rows_i = check_rows(ctx, rows)?;
    let (k, n) = (gate.k, gate.n);
    if up.n != n {
        return Err(invalid(ctx, "gate and up must have the same shape"));
    }
    gate.check(ctx, k, 8)?;
    up.check(ctx, k, 8)?;
    need_vec4(ctx, xq, rows * k, 1)?;
    need(ctx, xs, rows * (k / GROUP), 4)?;
    need(ctx, act, rows * n, 4)?;
    // SAFETY: every buffer was bounds-checked above.
    unsafe {
        ffi::inkwell_dflash_q4_g128_gate_up(
            gate.qdata.as_const_ptr(), gate.scales.as_const_ptr().cast(),
            up.qdata.as_const_ptr(), up.scales.as_const_ptr().cast(),
            xq.as_const_ptr().cast(), xs.as_f32(), act.as_f32(),
            rows_i, dim(ctx, "k", k)?, dim(ctx, "n", n)?, stream.raw(),
        );
    }
    check(ctx)
}

/// `y[rows][n] = x[rows][k] * W^T` for an FP16 `W[n][k]`, with `k` a multiple
/// of 256 and `n` of 16.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
pub fn dflash_f16_gemm(
    w_f16: &DeviceSlice,
    x: &DeviceSlice,
    y: &DeviceSlice,
    rows: usize,
    k: usize,
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "dflash_f16_gemm";
    let rows_i = check_rows(ctx, rows)?;
    if k == 0 || k % 256 != 0 || n == 0 || n % 16 != 0 {
        return Err(invalid(ctx, "k must be a multiple of 256 and n of 16"));
    }
    need_vec4(ctx, w_f16, n * k, 2)?;
    need_vec4(ctx, x, rows * k, 4)?;
    need(ctx, y, rows * n, 4)?;
    // SAFETY: every buffer was bounds-checked above.
    unsafe {
        ffi::inkwell_dflash_f16_gemm(
            w_f16.as_const_ptr().cast(), x.as_f32(), y.as_f32(),
            rows_i, dim(ctx, "k", k)?, dim(ctx, "n", n)?, stream.raw(),
        );
    }
    check(ctx)
}

/// Two-tap block conv with static `base` (`[2][2][h]`) and per-row dynamic
/// `cf` (`[nb][2][2][h / 16]`) kernels. `out` must not alias `x`.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn dflash_dyn_conv(
    x: &DeviceSlice,
    base: &DeviceSlice,
    cf: &DeviceSlice,
    out: &DeviceSlice,
    nb: usize,
    h: usize,
    is_finish: bool,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "dflash_dyn_conv";
    let nb_i = check_rows(ctx, nb)?;
    if h == 0 || h % 16 != 0 {
        return Err(invalid(ctx, "h must be a positive multiple of 16"));
    }
    if x.as_const_ptr() == out.as_const_ptr() {
        return Err(invalid(ctx, "out must not alias x"));
    }
    need(ctx, x, nb * h, 4)?;
    need(ctx, base, 4 * h, 4)?;
    need(ctx, cf, nb * 4 * (h / 16), 4)?;
    need(ctx, out, nb * h, 4)?;
    // SAFETY: every buffer was bounds-checked above.
    unsafe {
        ffi::inkwell_dflash_dyn_conv(
            x.as_f32(), base.as_f32(), cf.as_f32(), out.as_f32(),
            nb_i, dim(ctx, "h", h)?, i32::from(is_finish), stream.raw(),
        );
    }
    check(ctx)
}

/// Non-causal block attention over the FP16 context ring (`c` rows appended
/// so far) and the FP32 block, limited to `|key_pos - query_pos| < window`.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn dflash_gqa_attn_f16(
    q: &DeviceSlice,
    kc_f16: &DeviceSlice,
    vc_f16: &DeviceSlice,
    kb: &DeviceSlice,
    vb: &DeviceSlice,
    out: &DeviceSlice,
    c: usize,
    cap: usize,
    nb: usize,
    nkv: usize,
    g: usize,
    hd: usize,
    window: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "dflash_gqa_attn_f16";
    let nb_i = check_rows(ctx, nb)?;
    if g != 4 || hd != 128 {
        return Err(invalid(ctx, "g must be 4 and hd must be 128"));
    }
    if window == 0 || cap < c.min(window - 1) {
        return Err(invalid(ctx, "ring is smaller than the attention window"));
    }
    need_vec4(ctx, q, nb * nkv * g * hd, 4)?;
    need_vec4(ctx, kc_f16, cap * nkv * hd, 2)?;
    need_vec4(ctx, vc_f16, cap * nkv * hd, 2)?;
    need_vec4(ctx, kb, nb * nkv * hd, 4)?;
    need_vec4(ctx, vb, nb * nkv * hd, 4)?;
    need_vec4(ctx, out, nb * nkv * g * hd, 4)?;
    // SAFETY: every buffer was bounds-checked above.
    unsafe {
        ffi::inkwell_dflash_gqa_attn_f16(
            q.as_f32(), kc_f16.as_const_ptr().cast(), vc_f16.as_const_ptr().cast(),
            kb.as_f32(), vb.as_f32(), out.as_f32(), dim(ctx, "c", c)?, dim(ctx, "cap", cap)?,
            nb_i, dim(ctx, "nkv", nkv)?, dim(ctx, "g", g)?, dim(ctx, "hd", hd)?,
            dim(ctx, "window", window)?, stream.raw(),
        );
    }
    check(ctx)
}

/// Exact descending top-16 of the first `vocab` logits of each row. `parts`
/// is `(ids, vals)` scratch of `rows * DFLASH_TOPK_PARTS * 16` words each; the
/// outputs hold `rows * 16` words each. `row_stride` is a multiple of 4.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn dflash_topk16_rows(
    logits: &DeviceSlice,
    rows: usize,
    vocab: usize,
    row_stride: usize,
    parts: (&DeviceSlice, &DeviceSlice),
    out_ids: &DeviceSlice,
    out_vals: &DeviceSlice,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "dflash_topk16_rows";
    let rows_i = check_rows(ctx, rows)?;
    if !(TOP_K..=DFLASH_TOPK_PARTS * TOPK_SPAN).contains(&vocab) {
        return Err(invalid(ctx, "vocab outside the kernel's exact range"));
    }
    if row_stride < vocab || row_stride % 4 != 0 {
        return Err(invalid(ctx, "row_stride must be a multiple of 4 covering vocab"));
    }
    // The last four-logit load of a row may extend past `vocab`.
    need_vec4(ctx, logits, (rows - 1) * row_stride + vocab.next_multiple_of(4), 4)?;
    need(ctx, parts.0, rows * DFLASH_TOPK_PARTS * TOP_K, 4)?;
    need(ctx, parts.1, rows * DFLASH_TOPK_PARTS * TOP_K, 4)?;
    need(ctx, out_ids, rows * TOP_K, 4)?;
    need(ctx, out_vals, rows * TOP_K, 4)?;
    // SAFETY: every buffer was bounds-checked above.
    unsafe {
        ffi::inkwell_dflash_topk16_rows(
            logits.as_f32(), rows_i, dim(ctx, "vocab", vocab)?,
            dim(ctx, "row_stride", row_stride)?,
            parts.0.as_ptr().cast(), parts.1.as_f32(),
            out_ids.as_ptr().cast(), out_vals.as_f32(), stream.raw(),
        );
    }
    check(ctx)
}
