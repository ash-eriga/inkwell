//! Launch table for the `shared/` kernel group: one static `extern "C"`
//! symbol per kernel, wrapped in typed launchers. No dynamic symbol lookup on
//! the hot path (DESIGN §5).

use inkwell_core::{Error, Result};

use crate::arena::DeviceSlice;
use crate::stream::CudaStream;

unsafe extern "C" {
    fn inkwell_rmsnorm_f32(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        eps: f32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_add_f32(
        x: *const f32,
        y: *const f32,
        z: *mut f32,
        n: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_silu_mul_f32(
        x: *const f32,
        y: *const f32,
        z: *mut f32,
        n: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_rope_partial_f32(
        x: *mut f32,
        rows: i32,
        n_rot: i32,
        base: f32,
        pos_offset: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_argmax_f32(
        x: *const f32,
        out_id: *mut u32,
        out_val: *mut f32,
        n: i32,
        rows: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_embed_gather_bf16(
        table: *const u8,
        tokens: *const i32,
        out: *mut u8,
        n_embd: i32,
        rows: i32,
        out_f16: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_embed_gather_f16(
        table: *const u8,
        tokens: *const i32,
        out: *mut u8,
        n_embd: i32,
        rows: i32,
        out_f16: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_gemv_f16(
        w: *const u8,
        x: *const f32,
        y: *mut f32,
        n: i32,
        k: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_gemv_f16_b(
        w: *const u8,
        x: *const f32,
        y: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_kv_pack_f16(
        dst: *mut u8,
        k: *const f32,
        v: *const f32,
        n_kvh: i32,
        dh: i32,
        cells: i32,
        k_stride: i32,
        v_stride: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_f32_to_f16(
        dst: *mut u8,
        src: *const f32,
        n: i64,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_gate_mul_f32(
        gates: *const f32,
        src: *const f32,
        dst: *mut f32,
        m: i32,
        n: i32,
        stream: crate::sys::cudaStream_t,
    );
}

/// Narrow a dimension to `i32` for the C launch ABI, rejecting out-of-range
/// shapes instead of truncating.
fn dim(context: &'static str, name: &str, v: usize) -> Result<i32> {
    i32::try_from(v)
        .map_err(|_| Error::Invalid(format!("{context}: {name} {v} exceeds i32 launch limits")))
}

fn launch_failed(context: &'static str) -> Error {
    // Kernel launchers return void; `cudaPeekAtLastError` is the only failure
    // surface, read immediately after the launch.
    let code = unsafe { cuda_peek_last_error() };
    Error::Cuda {
        code,
        context,
        message: crate::sys::error_string(code),
    }
}

unsafe extern "C" {
    #[link_name = "cudaPeekAtLastError"]
    fn cuda_peek_last_error() -> i32;
}

/// `y[r] = rmsnorm(x[r]) * w`, one block per row. `x`/`y` hold `rows * n`
/// elements; `w` holds `n`.
///
/// # Errors
/// [`Error::Cuda`] when the launch fails (including capture-mode rejection).
pub fn rmsnorm_f32(
    x: &DeviceSlice,
    w: &DeviceSlice,
    y: &DeviceSlice,
    rows: usize,
    n: usize,
    eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0 || n == 0 {
        return Ok(());
    }
    let rows = dim("rmsnorm_f32", "rows", rows)?;
    let n = dim("rmsnorm_f32", "n", n)?;
    // SAFETY: the slices are live device buffers of the sizes checked above.
    unsafe {
        inkwell_rmsnorm_f32(x.as_f32(), w.as_f32(), y.as_f32(), rows, n, eps, stream.raw());
    }
    if unsafe { cuda_peek_last_error() } != 0 {
        return Err(launch_failed("rmsnorm_f32"));
    }
    Ok(())
}

/// `z = x + y` over `n` elements.
///
/// # Errors
/// [`Error::Cuda`] when the launch fails.
pub fn add_f32(
    x: &DeviceSlice,
    y: &DeviceSlice,
    z: &DeviceSlice,
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let n = dim("add_f32", "n", n)?;
    // SAFETY: the slices are live device buffers of n elements each.
    unsafe {
        inkwell_add_f32(x.as_f32(), y.as_f32(), z.as_f32(), n, stream.raw());
    }
    if unsafe { cuda_peek_last_error() } != 0 {
        return Err(launch_failed("add_f32"));
    }
    Ok(())
}

/// `z = silu(x) * y` over `n` elements.
///
/// # Errors
/// [`Error::Cuda`] when the launch fails.
pub fn silu_mul_f32(
    x: &DeviceSlice,
    y: &DeviceSlice,
    z: &DeviceSlice,
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let n = dim("silu_mul_f32", "n", n)?;
    // SAFETY: the slices are live device buffers of n elements each.
    unsafe {
        inkwell_silu_mul_f32(x.as_f32(), y.as_f32(), z.as_f32(), n, stream.raw());
    }
    if unsafe { cuda_peek_last_error() } != 0 {
        return Err(launch_failed("silu_mul_f32"));
    }
    Ok(())
}

/// Partial `RoPE` over `rows` rows of `2 * n_rot` interleaved values; row
/// `r` gets position `pos_offset + r`.
///
/// # Errors
/// [`Error::Cuda`] when the launch fails.
pub fn rope_partial_f32(
    x: &DeviceSlice,
    rows: usize,
    n_rot: usize,
    base: f32,
    pos_offset: usize,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0 || n_rot == 0 {
        return Ok(());
    }
    let rows = dim("rope_partial_f32", "rows", rows)?;
    let n_rot = dim("rope_partial_f32", "n_rot", n_rot)?;
    let pos_offset = dim("rope_partial_f32", "pos_offset", pos_offset)?;
    // SAFETY: the slice is a live device buffer of rows * 2 * n_rot elements.
    unsafe {
        inkwell_rope_partial_f32(
            x.as_f32(),
            rows,
            n_rot,
            base,
            pos_offset,
            stream.raw(),
        );
    }
    if unsafe { cuda_peek_last_error() } != 0 {
        return Err(launch_failed("rope_partial_f32"));
    }
    Ok(())
}

/// Vocab argmax over `rows` (M = 1..4) rows of `n` logits. `out_id`/`out_val`
/// hold `rows` entries each.
///
/// Contract: the strictly greatest element wins, ties go to the lowest index,
/// NaN never wins (any comparable value beats it, like `f32::max`), and a row
/// with no comparable element yields `u32::MAX` and `-inf`.
///
/// # Errors
/// [`Error::Cuda`] when the launch fails.
pub fn argmax_f32(
    x: &DeviceSlice,
    out_id: &DeviceSlice,
    out_val: &DeviceSlice,
    n: usize,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    if n == 0 || rows == 0 {
        return Err(Error::Invalid("argmax_f32: n and rows must be positive".into()));
    }
    if rows > 4 {
        return Err(Error::Invalid(format!(
            "argmax_f32: rows {rows} exceeds the batched limit of 4"
        )));
    }
    let (n_i, rows_i) = (
        dim("argmax_f32", "n", n)?,
        dim("argmax_f32", "rows", rows)?,
    );
    // SAFETY: `x` holds rows * n f32; the outputs hold rows entries each.
    // All arena allocations are 256-byte aligned, so the u32/f32 views are
    // always aligned.
    #[allow(clippy::cast_ptr_alignment, reason = "arena allocations are 256-byte aligned")]
    unsafe {
        inkwell_argmax_f32(
            x.as_f32(),
            out_id.as_ptr().cast::<u32>(),
            out_val.as_f32(),
            n_i,
            rows_i,
            stream.raw(),
        );
    }
    if unsafe { cuda_peek_last_error() } != 0 {
        return Err(launch_failed("argmax_f32"));
    }
    Ok(())
}

/// Gather rows `tokens[r]` of a `[vocab][n_embd]` embedding table into
/// `out`, `rows` up to 4. `bf16_table` selects the table format; `out_f16`
/// selects the output format (f32 when false). Removes the host round-trip
/// when the table is VRAM-resident.
///
/// # Errors
/// [`Error::Cuda`] when the launch fails.
#[allow(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    reason = "launch signature mirrors the C kernel entry points"
)]
pub fn embed_gather(
    table: &DeviceSlice,
    tokens: &DeviceSlice,
    out: &DeviceSlice,
    n_embd: usize,
    rows: usize,
    bf16_table: bool,
    out_f16: bool,
    stream: &CudaStream,
) -> Result<()> {
    if n_embd == 0 || rows == 0 {
        return Err(Error::Invalid(
            "embed_gather: n_embd and rows must be positive".into(),
        ));
    }
    let (n_i, rows_i) = (
        dim("embed_gather", "n_embd", n_embd)?,
        dim("embed_gather", "rows", rows)?,
    );
    // SAFETY: `table` holds vocab * n_embd 16-bit values, `tokens` rows i32,
    // `out` rows * n_embd values of the selected output format. Arena
    // allocations are 256-byte aligned, so the i32 view of `tokens` is
    // always aligned.
    #[allow(clippy::cast_ptr_alignment, reason = "arena allocations are 256-byte aligned")]
    unsafe {
        if bf16_table {
            inkwell_embed_gather_bf16(
                table.as_const_ptr(),
                tokens.as_const_ptr().cast::<i32>(),
                out.as_ptr(),
                n_i,
                rows_i,
                i32::from(out_f16),
                stream.raw(),
            );
        } else {
            inkwell_embed_gather_f16(
                table.as_const_ptr(),
                tokens.as_const_ptr().cast::<i32>(),
                out.as_ptr(),
                n_i,
                rows_i,
                i32::from(out_f16),
                stream.raw(),
            );
        }
    }
    if unsafe { cuda_peek_last_error() } != 0 {
        return Err(launch_failed("embed_gather"));
    }
    Ok(())
}

/// Batched fp16-weight / f32-accumulate GEMV: `y[m][n] = w[n][k] @ x[m][k]`,
/// `w` row-major IEEE fp16. `m` covers decode (1..4) through prefill (512);
/// `n == 1` and non-multiple `k` tails are supported.
///
/// # Errors
/// [`Error::Cuda`] when the launch fails.
#[allow(
    clippy::many_single_char_names,
    reason = "w/x/y and m/n/k mirror the kernel's parameter names"
)]
pub fn gemv_f16(
    w: &DeviceSlice,
    x: &DeviceSlice,
    y: &DeviceSlice,
    m: usize,
    n: usize,
    k: usize,
    stream: &CudaStream,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Err(Error::Invalid("gemv_f16: m, n and k must be positive".into()));
    }
    let (m_i, n_i, k_i) = (
        dim("gemv_f16", "m", m)?,
        dim("gemv_f16", "n", n)?,
        dim("gemv_f16", "k", k)?,
    );
    // SAFETY: `w` holds n * k halves, `x` m * k f32, `y` m * n f32.
    unsafe {
        if m_i == 1 {
            inkwell_gemv_f16(w.as_const_ptr(), x.as_f32(), y.as_f32(), n_i, k_i, stream.raw());
        } else {
            inkwell_gemv_f16_b(
                w.as_const_ptr(),
                x.as_f32(),
                y.as_f32(),
                m_i,
                n_i,
                k_i,
                stream.raw(),
            );
        }
    }
    if unsafe { cuda_peek_last_error() } != 0 {
        return Err(launch_failed("gemv_f16"));
    }
    Ok(())
}

/// Pack `cells` consecutive KV cells from pitched f32 K/V planes into the
/// fp16 cell layout: cell `c` at `dst + c * (2 * n_kvh * dh)` halves, all K
/// heads then all V heads. `k_stride`/`v_stride` are f32 per cell; the packed
/// layout is `stride == n_kvh * dh`.
///
/// # Errors
/// [`Error::Cuda`] when the launch fails.
#[allow(
    clippy::too_many_arguments,
    reason = "launch signature mirrors the C kernel entry point"
)]
pub fn kv_pack_f16(
    dst: &DeviceSlice,
    k: &DeviceSlice,
    v: &DeviceSlice,
    n_kvh: usize,
    dh: usize,
    cells: usize,
    k_stride: usize,
    v_stride: usize,
    stream: &CudaStream,
) -> Result<()> {
    if n_kvh == 0 || dh == 0 || cells == 0 {
        return Err(Error::Invalid(
            "kv_pack_f16: n_kvh, dh and cells must be positive".into(),
        ));
    }
    let (heads, dh_i, cells_i) = (
        dim("kv_pack_f16", "n_kvh", n_kvh)?,
        dim("kv_pack_f16", "dh", dh)?,
        dim("kv_pack_f16", "cells", cells)?,
    );
    let (ks, vs) = (
        dim("kv_pack_f16", "k_stride", k_stride)?,
        dim("kv_pack_f16", "v_stride", v_stride)?,
    );
    // SAFETY: `dst` holds cells * 2 * n_kvh * dh halves; the planes hold
    // cells * stride f32 each.
    unsafe {
        inkwell_kv_pack_f16(
            dst.as_ptr(),
            k.as_f32(),
            v.as_f32(),
            heads,
            dh_i,
            cells_i,
            ks,
            vs,
            stream.raw(),
        );
    }
    if unsafe { cuda_peek_last_error() } != 0 {
        return Err(launch_failed("kv_pack_f16"));
    }
    Ok(())
}

/// `out = fp16(src)` elementwise over `n` elements.
///
/// # Errors
/// [`Error::Cuda`] when the launch fails.
pub fn f32_to_f16(
    dst: &DeviceSlice,
    src: &DeviceSlice,
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let n = i64::try_from(n)
        .map_err(|_| Error::Invalid("f32_to_f16: n exceeds i64".into()))?;
    // SAFETY: both slices hold at least n elements in their formats.
    unsafe {
        inkwell_f32_to_f16(dst.as_ptr(), src.as_f32(), n, stream.raw());
    }
    if unsafe { cuda_peek_last_error() } != 0 {
        return Err(launch_failed("f32_to_f16"));
    }
    Ok(())
}

/// Shared-expert sigmoid gate:
/// `dst[r][c] = src[r][c] * sigmoid(gates[r])` for `r < m`, `c < n`.
///
/// # Errors
/// [`Error::Cuda`] when the launch fails.
pub fn gate_mul_f32(
    gates: &DeviceSlice,
    src: &DeviceSlice,
    dst: &DeviceSlice,
    m: usize,
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    let (m_i, n_i) = (dim("gate_mul_f32", "m", m)?, dim("gate_mul_f32", "n", n)?);
    // SAFETY: `gates` holds m f32; `src`/`dst` hold m * n f32 each.
    unsafe {
        inkwell_gate_mul_f32(gates.as_f32(), src.as_f32(), dst.as_f32(), m_i, n_i, stream.raw());
    }
    if unsafe { cuda_peek_last_error() } != 0 {
        return Err(launch_failed("gate_mul_f32"));
    }
    Ok(())
}
