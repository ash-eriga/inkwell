//! DFly2-QSA drafter primitive launchers (`dfly2_qsa.cu`).

use super::{check, dim, Error, Result, DeviceSlice, CudaStream};
use super::ffi1::{
    inkwell_dfly2_add3, inkwell_dfly2_add_inplace, inkwell_dfly2_attn_batch,
    inkwell_dfly2_attn_combine, inkwell_dfly2_capture_fp16, inkwell_dfly2_capture_nvfp4,
    inkwell_dfly2_cat2, inkwell_dfly2_conf_sigmoid, inkwell_dfly2_dequant_nvfp4_compact,
    inkwell_dfly2_gather_nvfp4, inkwell_dfly2_mtp_slot0, inkwell_dfly2_norm_rope,
    inkwell_dfly2_rmsnorm_f16g, inkwell_dfly2_sigmoid, inkwell_dfly2_split_qgate,
};

/// Splits used by the batched drafter attention kernel.
pub const ATTN_SPLITS: usize = 4;
/// Partial-buffer floats for one 8-row batched drafter attention call.
pub const ATTN_PARTIAL_FLOATS: usize = 2 * ATTN_SPLITS * 64 * (256 + 2);

fn need(ctx: &'static str, what: &str, slice: &DeviceSlice, bytes: usize) -> Result<()> {
    if slice.len() < bytes {
        return Err(Error::Invalid(format!(
            "{ctx}: {what} needs {bytes} bytes, has {}",
            slice.len()
        )));
    }
    Ok(())
}

/// `y[r][i] = x[r][i] / sqrt(mean(x^2) + eps) * gamma[i]`, gamma already
/// folded to `1 + w` in f32.
pub fn rmsnorm_f16g(
    x: &DeviceSlice,
    gamma: &DeviceSlice,
    y: &DeviceSlice,
    rows: usize,
    n: usize,
    eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_dfly2_rmsnorm";
    if rows == 0 || n == 0 {
        return Err(Error::Invalid(format!("{ctx}: empty shape")));
    }
    need(ctx, "x", x, rows * n * 4)?;
    need(ctx, "gamma", gamma, n * 4)?;
    need(ctx, "y", y, rows * n * 4)?;
    let (r, nn) = (dim(ctx, "rows", rows)?, dim(ctx, "n", n)?);
    // SAFETY: buffers were bounds-checked above.
    unsafe {
        inkwell_dfly2_rmsnorm_f16g(
            x.as_f32(), gamma.as_f32(), y.as_f32(), r, nn, eps, stream.raw(),
        );
    }
    check(ctx)
}

/// In-place `dst += src` over `n` f32 elements.
pub fn add_inplace(dst: &DeviceSlice, src: &DeviceSlice, n: usize, stream: &CudaStream) -> Result<()> {
    let ctx = "qwen4_dfly2_add_inplace";
    need(ctx, "dst", dst, n * 4)?;
    need(ctx, "src", src, n * 4)?;
    let nn = dim(ctx, "n", n)?;
    // SAFETY: buffers were bounds-checked above.
    unsafe {
        inkwell_dfly2_add_inplace(dst.as_f32(), src.as_f32(), nn, stream.raw());
    }
    check(ctx)
}

/// `out = a + b + c` over `n` f32 elements.
pub fn add3(
    out: &DeviceSlice, a: &DeviceSlice, b: &DeviceSlice, c: &DeviceSlice,
    n: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_dfly2_add3";
    for (name, s) in [("out", out), ("a", a), ("b", b), ("c", c)] {
        need(ctx, name, s, n * 4)?;
    }
    let nn = dim(ctx, "n", n)?;
    // SAFETY: buffers were bounds-checked above.
    unsafe {
        inkwell_dfly2_add3(
            out.as_f32(), a.as_f32(), b.as_f32(), c.as_f32(), nn, stream.raw(),
        );
    }
    check(ctx)
}

/// Slot-0 MTP fusion (`emb + gate * fused`, linear gate) and mask rows.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn mtp_slot0(
    emb: &DeviceSlice, fused: &DeviceSlice, gate: &DeviceSlice, mask: &DeviceSlice,
    x: &DeviceSlice, n: usize, slots: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_dfly2_mtp_slot0";
    for (name, s) in [("emb", emb), ("fused", fused), ("gate", gate), ("mask", mask)] {
        need(ctx, name, s, n * 4)?;
    }
    need(ctx, "x", x, slots * n * 4)?;
    let (nn, ss) = (dim(ctx, "n", n)?, dim(ctx, "slots", slots)?);
    // SAFETY: buffers were bounds-checked above.
    unsafe {
        inkwell_dfly2_mtp_slot0(
            emb.as_f32(), fused.as_f32(), gate.as_f32(), mask.as_f32(), x.as_f32(),
            nn, ss, stream.raw(),
        );
    }
    check(ctx)
}

/// Per-head RMSNorm (folded f32 gamma) + half-split partial RoPE.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn norm_rope(
    x: &DeviceSlice, gamma: &DeviceSlice, freq: &DeviceSlice, y: &DeviceSlice,
    rows: usize, heads: usize, dh: usize, n_rot: usize, pos0: usize, eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_dfly2_norm_rope";
    if dh != 256 || n_rot != 64 || !n_rot.is_multiple_of(2) {
        return Err(Error::Invalid(format!("{ctx}: unsupported dh={dh} n_rot={n_rot}")));
    }
    let elems = rows * heads * dh;
    need(ctx, "x", x, elems * 4)?;
    need(ctx, "gamma", gamma, dh * 4)?;
    need(ctx, "freq", freq, (n_rot / 2) * 8)?;
    need(ctx, "y", y, elems * 4)?;
    let p = i64::try_from(pos0).map_err(|_| Error::Invalid(format!("{ctx}: pos exceeds i64")))?;
    let (r, h, d, nr) = (
        dim(ctx, "rows", rows)?, dim(ctx, "heads", heads)?,
        dim(ctx, "dh", dh)?, dim(ctx, "n_rot", n_rot)?,
    );
    // SAFETY: buffers were bounds-checked above.
    unsafe {
        inkwell_dfly2_norm_rope(
            x.as_f32(), gamma.as_f32(), freq.as_const_ptr().cast(),
            y.as_f32(), r, h, d, nr, p, eps, stream.raw(),
        );
    }
    check(ctx)
}

/// `out_prob[0] = sigmoid(dot(x, w) + b[0])`.
pub fn conf_sigmoid(
    x: &DeviceSlice, w: &DeviceSlice, b: &DeviceSlice, n: usize, out_prob: &DeviceSlice,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_dfly2_conf";
    need(ctx, "x", x, n * 4)?;
    need(ctx, "w", w, n * 4)?;
    need(ctx, "b", b, 4)?;
    need(ctx, "out", out_prob, 4)?;
    let nn = dim(ctx, "n", n)?;
    // SAFETY: buffers were bounds-checked above.
    unsafe {
        inkwell_dfly2_conf_sigmoid(
            x.as_f32(), w.as_f32(), b.as_f32(), nn, out_prob.as_f32(), stream.raw(),
        );
    }
    check(ctx)
}

/// Gather selected fp16 target KV cells into a compact fp16 tap buffer.
pub fn capture_fp16(
    src: &DeviceSlice, ids: &DeviceSlice, dst: &DeviceSlice, n_ids: usize, src_cells: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_dfly2_capture_fp16";
    need(ctx, "src", src, src_cells * 2048)?;
    need(ctx, "ids", ids, n_ids * 4)?;
    need(ctx, "dst", dst, n_ids * 2048)?;
    let (nn, sc) = (dim(ctx, "n_ids", n_ids)?, dim(ctx, "src_cells", src_cells)?);
    // SAFETY: buffers were bounds-checked above.
    unsafe {
        inkwell_dfly2_capture_fp16(
            src.as_const_ptr().cast::<core::ffi::c_void>(), ids.as_const_ptr().cast(), dst.as_ptr().cast(),
            nn, sc, stream.raw(),
        );
    }
    check(ctx)
}

/// Dequantize selected NVFP4 target KV cells into a compact fp16 tap buffer.
pub fn capture_nvfp4(
    src: &DeviceSlice, ids: &DeviceSlice, dst: &DeviceSlice, n_ids: usize, src_cells: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_dfly2_capture_nvfp4";
    need(ctx, "src", src, src_cells * 576)?;
    need(ctx, "ids", ids, n_ids * 4)?;
    need(ctx, "dst", dst, n_ids * 2048)?;
    let (nn, sc) = (dim(ctx, "n_ids", n_ids)?, dim(ctx, "src_cells", src_cells)?);
    // SAFETY: buffers were bounds-checked above.
    unsafe {
        inkwell_dfly2_capture_nvfp4(
            src.as_const_ptr().cast::<core::ffi::c_void>(), ids.as_const_ptr().cast(), dst.as_ptr().cast(),
            nn, sc, stream.raw(),
        );
    }
    check(ctx)
}

/// Copy selected NVFP4 target KV cells by resolved physical slot id into a
/// contiguous compact immutable NVFP4 tap buffer (`576 B/cell`).
pub fn gather_nvfp4(
    src: &DeviceSlice, ids: &DeviceSlice, dst: &DeviceSlice, n_ids: usize, src_slots: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_dfly2_gather_nvfp4";
    need(ctx, "src", src, src_slots * 576)?;
    need(ctx, "ids", ids, n_ids * 4)?;
    need(ctx, "dst", dst, n_ids * 576)?;
    let (nn, ss) = (dim(ctx, "n_ids", n_ids)?, dim(ctx, "src_slots", src_slots)?);
    // SAFETY: buffers were bounds-checked above.
    unsafe {
        inkwell_dfly2_gather_nvfp4(
            src.as_const_ptr().cast::<core::ffi::c_void>(), ids.as_const_ptr().cast(), dst.as_ptr().cast(),
            nn, ss, stream.raw(),
        );
    }
    check(ctx)
}

/// Dequantize a contiguous compact NVFP4 tap buffer (`576 B/cell`) into the
/// drafter's fp16 tap buffer (`2048 B/cell`).
pub fn dequant_nvfp4_compact(
    src: &DeviceSlice, dst: &DeviceSlice, n_ids: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_dfly2_dequant_nvfp4_compact";
    need(ctx, "src", src, n_ids * 576)?;
    need(ctx, "dst", dst, n_ids * 2048)?;
    let nn = dim(ctx, "n_ids", n_ids)?;
    // SAFETY: buffers were bounds-checked above.
    unsafe {
        inkwell_dfly2_dequant_nvfp4_compact(
            src.as_const_ptr().cast::<core::ffi::c_void>(), dst.as_ptr().cast(),
            nn, stream.raw(),
        );
    }
    check(ctx)
}

/// Split interleaved `[rows][heads][2][dh]` q projection into `q` and `gate`
/// planes of `[rows][heads][dh]`.
pub fn split_qgate(
    qraw: &DeviceSlice, q: &DeviceSlice, gate: &DeviceSlice,
    rows: usize, heads: usize, dh: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_dfly2_split_qgate";
    let elems = rows * heads * dh;
    need(ctx, "qraw", qraw, elems * 2 * 4)?;
    need(ctx, "q", q, elems * 4)?;
    need(ctx, "gate", gate, elems * 4)?;
    let (r, h, d) = (
        dim(ctx, "rows", rows)?, dim(ctx, "heads", heads)?, dim(ctx, "dh", dh)?,
    );
    // SAFETY: buffers were bounds-checked above.
    unsafe {
        inkwell_dfly2_split_qgate(
            qraw.as_f32(), q.as_f32(), gate.as_f32(), r, h, d, stream.raw(),
        );
    }
    check(ctx)
}

/// In-place `x[i] = sigmoid(x[i])` over `n` f32 values.
pub fn sigmoid_inplace(x: &DeviceSlice, n: usize, stream: &CudaStream) -> Result<()> {
    let ctx = "qwen4_dfly2_sigmoid";
    need(ctx, "x", x, n * 4)?;
    let nn = dim(ctx, "n", n)?;
    // SAFETY: buffer was bounds-checked above.
    unsafe {
        inkwell_dfly2_sigmoid(x.as_f32(), nn, stream.raw());
    }
    check(ctx)
}

/// `out = [a | b]` for two f32 rows of `n` values.
pub fn cat2(
    out: &DeviceSlice, a: &DeviceSlice, b: &DeviceSlice, n: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_dfly2_cat2";
    need(ctx, "out", out, 2 * n * 4)?;
    need(ctx, "a", a, n * 4)?;
    need(ctx, "b", b, n * 4)?;
    let nn = dim(ctx, "n", n)?;
    // SAFETY: buffers were bounds-checked above.
    unsafe {
        inkwell_dfly2_cat2(out.as_f32(), a.as_f32(), b.as_f32(), nn, stream.raw());
    }
    check(ctx)
}

/// Batched 8-row GQA attention over `total` fp16 tap cells. `q` and `gate`
/// are `[8][16][256]` f32; `partial` is scratch of `ATTN_PARTIAL_FLOATS`.
pub fn attn_batch(
    kv: &DeviceSlice, q: &DeviceSlice, total: usize, partial: &DeviceSlice, stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_dfly2_attn_batch";
    if total == 0 {
        return Err(Error::Invalid(format!("{ctx}: empty kv")));
    }
    need(ctx, "kv", kv, total * 2048)?;
    need(ctx, "q", q, 8 * 16 * 256 * 4)?;
    need(ctx, "partial", partial, ATTN_PARTIAL_FLOATS * 4)?;
    let t = dim(ctx, "total", total)?;
    // SAFETY: buffers were bounds-checked above.
    unsafe {
        inkwell_dfly2_attn_batch(
            kv.as_const_ptr().cast::<core::ffi::c_void>(),
            q.as_f32(),
            t,
            partial.as_f32(),
            stream.raw(),
        );
    }
    check(ctx)
}

/// Combine split partials from [`attn_batch`] and apply the sigmoid gate,
/// producing `[8][16][256]` f32.
pub fn attn_combine(
    partial: &DeviceSlice, gate: &DeviceSlice, out: &DeviceSlice, stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_dfly2_attn_combine";
    need(ctx, "partial", partial, ATTN_PARTIAL_FLOATS * 4)?;
    need(ctx, "gate", gate, 8 * 16 * 256 * 4)?;
    need(ctx, "out", out, 8 * 16 * 256 * 4)?;
    // SAFETY: buffers were bounds-checked above.
    unsafe {
        inkwell_dfly2_attn_combine(
            partial.as_f32(), gate.as_f32(), out.as_f32(), 8, stream.raw(),
        );
    }
    check(ctx)
}
