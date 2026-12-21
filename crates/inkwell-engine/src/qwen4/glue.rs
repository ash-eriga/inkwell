//! Fused-glue call sites: the small device helpers the P2-Glue kernel pass
//! owns (`gemv_f16`, `kv_pack_f16`, `f32_to_f16`, `gate_mul_f32`,
//! `argmax_rows`).
//!
//! The device path (default features) is the only supported configuration:
//! the kernels live in `kernels/shared/elementwise.cu` and run entirely in
//! VRAM. The `host-glue` feature swaps every call site for a slow host
//! implementation (D2H the input, compute on the CPU from the checkpoint's
//! own mmap, H2D the result — two stream syncs per call). It exists so the
//! engine compiles and can be correctness-brought-up before the kernels
//! land; do not benchmark or ship it.

use inkwell_core::{Error, Result};
use inkwell_cuda::arena::{DeviceSlice, PinnedRing};
use inkwell_cuda::stream::CudaStream;
#[cfg(feature = "host-glue")]
use inkwell_cuda::sys;
use inkwell_st::ModelDir;

#[cfg(feature = "host-glue")]
use inkwell_st::{StDType, TensorEntry};

#[cfg(feature = "host-glue")]
use super::weights::f16_to_f32;
#[cfg(not(feature = "host-glue"))]
use super::weights::n32;

#[cfg(not(feature = "host-glue"))]
mod dev {
    use core::ffi::c_void;

    use inkwell_cuda::sys::cudaStream_t;

    unsafe extern "C" {
        pub fn inkwell_qwen4_hc_down_m5(
            w: *const c_void, x: *const f32, y: *mut f32, stream: cudaStream_t,
        );
        pub fn inkwell_try_gemm_f16_dp4a(
            w: *const c_void, x: *const f32, y: *mut f32, scratch: *mut c_void,
            scratch_bytes: usize, m: i32, n: i32, k: i32, stream: cudaStream_t,
        ) -> i32;
        pub fn inkwell_gemv_f16(
            w: *const c_void,
            x: *const f32,
            y: *mut f32,
            n: i32,
            k: i32,
            stream: cudaStream_t,
        );
        pub fn inkwell_gemv_f16_b(
            w: *const c_void,
            x: *const f32,
            y: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: cudaStream_t,
        );
        pub fn inkwell_kv_pack_f16(
            dst: *mut c_void,
            k: *const f32,
            v: *const f32,
            n_kvh: i32,
            dh: i32,
            cells: i32,
            k_stride: i32,
            v_stride: i32,
            stream: cudaStream_t,
        );
        pub fn inkwell_f32_to_f16(
            dst: *mut c_void,
            src: *const f32,
            n: i64,
            stream: cudaStream_t,
        );
        pub fn inkwell_gate_mul_f32(
            gates: *const f32,
            src: *const f32,
            dst: *mut f32,
            m: i32,
            n: i32,
            stream: cudaStream_t,
        );
        pub fn inkwell_argmax_f32(
            logits: *const f32,
            out_id: *mut i32,
            out_val: *mut f32,
            vocab: i32,
            rows: i32,
            stream: cudaStream_t,
        );
        pub fn inkwell_topk_f32(
            logits: *const f32,
            out_id: *mut u32,
            out_val: *mut f32,
            vocab: i32,
            rows: i32,
            k: i32,
            stream: cudaStream_t,
        );
    }
}

#[cfg(not(feature = "host-glue"))]
unsafe extern "C" {
    #[link_name = "cudaPeekAtLastError"]
    fn cuda_peek_last_error() -> i32;
}

/// The launch error surface (zero under the host fallback).
#[cfg_attr(
    feature = "host-glue",
    expect(dead_code, reason = "the host fallback never launches a kernel")
)]
fn last_error() -> i32 {
    #[cfg(not(feature = "host-glue"))]
    {
        // SAFETY: the runtime call only reads the thread's last-error slot.
        unsafe { cuda_peek_last_error() }
    }
    #[cfg(feature = "host-glue")]
    {
        0
    }
}

#[cfg_attr(
    feature = "host-glue",
    expect(dead_code, reason = "the host fallback never launches a kernel")
)]
fn check(context: &'static str, code: i32) -> Result<()> {
    if code != 0 {
        return Err(Error::Cuda {
            code,
            context,
            message: inkwell_cuda::sys::error_string(code),
        });
    }
    Ok(())
}

/// `y[m][n] = W[n][k] @ x[m][k]`, `W` f16 row-major, accumulate f32.
///
/// # Errors
/// [`Error::Cuda`] on launch failure; [`Error::Invalid`] on a bad shape.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the kernel's operand order"
)]
#[expect(
    clippy::many_single_char_names,
    reason = "m/n/k and x/y are the GEMM's own names"
)]
pub fn gemv_f16(
    md: &ModelDir,
    wf: &super::weights::F16W,
    x: &DeviceSlice,
    y: &DeviceSlice,
    m: usize,
    n: usize,
    k: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    debug_assert_eq!(wf.n, n, "gemv_f16 n mismatch");
    debug_assert_eq!(wf.k, k, "gemv_f16 k mismatch");
    #[cfg(not(feature = "host-glue"))]
    let _ = (&md, &wf.src, &ring);
    #[cfg(not(feature = "host-glue"))]
    {
        let ctx = "glue_gemv_f16";
        // SAFETY: live device buffers sized m*k, n*k*2, m*n. The nvcc module
        // copy is tried first (fail-closed).
        unsafe {
            if inkwell_cuda::q4cubin::gemv_f16_b(
                wf.w.as_const_ptr().cast(),
                x.as_f32(),
                y.as_f32(),
                n32(m),
                n32(n),
                n32(k),
                stream,
            ) {
                return Ok(());
            }
            if m == 1 {
                dev::inkwell_gemv_f16(
                    wf.w.as_const_ptr().cast(),
                    x.as_f32(),
                    y.as_f32(),
                    n32(n),
                    n32(k),
                    stream.raw(),
                );
            } else {
                dev::inkwell_gemv_f16_b(
                    wf.w.as_const_ptr().cast(),
                    x.as_f32(),
                    y.as_f32(),
                    n32(m),
                    n32(n),
                    n32(k),
                    stream.raw(),
                );
            }
        }
        check(ctx, last_error())
    }
    #[cfg(feature = "host-glue")]
    {
        let bytes: std::borrow::Cow<'_, [u8]> = match &wf.concat {
            Some(c) => std::borrow::Cow::Borrowed(c),
            None => std::borrow::Cow::Owned(md.data(&wf.src)?.to_vec()),
        };
        host_gemv(&bytes, x, y, m, n, k, ring, stream)
    }
}

pub(super) fn try_hc_down_m5(
    down: &super::weights::F16W, x: &DeviceSlice, y: &DeviceSlice, rows: usize,
    stream: &CudaStream,
) -> Result<bool> {
    #[cfg(feature = "host-glue")]
    let _ = (down, x, y, rows, stream);
    #[cfg(not(feature = "host-glue"))]
    if rows == 5 && (down.n, down.k) == (256, 8192)
        && down.w.len() >= 256 * 8192 * 2 && x.len() >= 5 * 8192 * 4
        && y.len() >= 5 * 256 * 4
        && (down.w.as_const_ptr() as usize | x.as_const_ptr() as usize).trailing_zeros() >= 4
    {
        // SAFETY: extents and vector load alignment match the original GEMV path.
        unsafe {
            dev::inkwell_qwen4_hc_down_m5(
                down.w.as_const_ptr().cast(), x.as_f32(), y.as_f32(), stream.raw(),
            );
        }
        check("qwen4_hc_down_m5", last_error())?;
        return Ok(true);
    }
    Ok(false)
}

pub(super) fn hc_f16_dp4a_enabled() -> bool {
    !cfg!(feature = "host-glue") && {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| inkwell_core::runtime_config::startup_var_os("INKWELL_Q4_HC_F16_DP4A").is_none_or(|v| v == "1"))
    }
}

#[cfg(test)]
mod parity;
#[allow(clippy::too_many_arguments, reason = "matches the existing operand order")]
pub(super) fn gemv_f16_pf(
    scratch: Option<&DeviceSlice>, md: &ModelDir, wf: &super::weights::F16W,
    input: &DeviceSlice, output: &DeviceSlice, rows: usize, n: usize, k: usize,
    ring: &mut PinnedRing, stream: &CudaStream,
) -> Result<()> {
    #[cfg(feature = "host-glue")]
    let _ = scratch;
    #[cfg(not(feature = "host-glue"))]
    if let Some(s) = scratch.filter(|_| rows >= 16 && hc_f16_dp4a_enabled()) {
        if wf.n != n || wf.k != k || wf.w.len() < n * k * 2
            || input.len() < rows * k * 4 || output.len() < rows * n * 4 {
            return Err(Error::Invalid("F16 DP4A projection shape mismatch".into()));
        }
        // SAFETY: operand lengths are checked and the disjoint scratch is stream-ordered.
        let launched = unsafe {
            dev::inkwell_try_gemm_f16_dp4a(wf.w.as_const_ptr().cast(), input.as_f32(), output.as_f32(),
                s.as_ptr().cast(), s.len(), n32(rows), n32(n), n32(k), stream.raw())
        };
        if launched != 0 {
            return check("glue_gemm_f16_dp4a", last_error());
        }
    }
    gemv_f16(md, wf, input, output, rows, n, k, ring, stream)
}

/// `dst` gets `cells` fp16 cells, each `[n_kvh][dh]` of K then `[n_kvh][dh]`
/// of V, from the f32 planes `k`/`v` (`cells * n_kvh * dh` each).
///
/// # Errors
/// [`Error::Cuda`] on launch failure.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the kernel's operand order"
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
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    let _ = (k_stride, v_stride);
    if cells == 0 {
        return Ok(());
    }
    #[cfg(not(feature = "host-glue"))]
    let _ = ring;
    #[cfg(not(feature = "host-glue"))]
    {
        let ctx = "glue_kv_pack_f16";
        // SAFETY: live device buffers sized by the caller for `cells` cells.
        unsafe {
            dev::inkwell_kv_pack_f16(
                dst.as_ptr().cast(),
                k.as_f32(),
                v.as_f32(),
                n32(n_kvh),
                n32(dh),
                n32(cells),
                n32(k_stride),
                n32(v_stride),
                stream.raw(),
            );
        }
        check(ctx, last_error())
    }
    #[cfg(feature = "host-glue")]
    {
        host_pack(dst, k, v, n_kvh, dh, cells, ring, stream)
    }
}

/// `dst[i] = f16(src[i])` over `n` elements.
///
/// # Errors
/// [`Error::Cuda`] on launch failure.
pub fn f32_to_f16(
    dst: &DeviceSlice,
    src: &DeviceSlice,
    n: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    #[cfg(not(feature = "host-glue"))]
    let _ = ring;
    #[cfg(not(feature = "host-glue"))]
    {
        let ctx = "glue_f32_to_f16";
        // SAFETY: live device buffers of n elements / n halfs.
        unsafe {
            dev::inkwell_f32_to_f16(dst.as_ptr().cast(), src.as_f32(), i64::try_from(n).unwrap_or(i64::MAX), stream.raw());
        }
        check(ctx, last_error())
    }
    #[cfg(feature = "host-glue")]
    {
        host_cvt(dst, src, n, ring, stream)
    }
}

/// `dst[i] = src[i] * sigmoid(gates[i])` over `m` rows of `n`.
///
/// # Errors
/// [`Error::Cuda`] on launch failure.
pub fn gate_mul_f32(
    gates: &DeviceSlice,
    src: &DeviceSlice,
    dst: &DeviceSlice,
    m: usize,
    n: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    #[cfg(not(feature = "host-glue"))]
    let _ = ring;
    #[cfg(not(feature = "host-glue"))]
    {
        let ctx = "glue_gate_mul_f32";
        // SAFETY: live device buffers of m*n and m elements.
        unsafe {
            dev::inkwell_gate_mul_f32(
                gates.as_f32(),
                src.as_f32(),
                dst.as_f32(),
                n32(m),
                n32(n),
                stream.raw(),
            );
        }
        check(ctx, last_error())
    }
    #[cfg(feature = "host-glue")]
    {
        host_gate_mul(gates, src, dst, m, n, ring, stream)
    }
}

/// Per-row argmax over `rows` rows of `vocab` logits, first index on ties.
/// The row ids land in `out_id` (u32 each), the values in `out_val`.
///
/// # Errors
/// [`Error::Cuda`] on launch failure.
pub fn argmax_rows(
    logits: &DeviceSlice,
    out_id: &DeviceSlice,
    out_val: &DeviceSlice,
    vocab: usize,
    rows: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    let _ = out_val;
    if rows > 5 {
        return Err(Error::Invalid(format!("argmax_rows: rows {rows} exceeds the batched limit of 5")));
    }
    if rows == 0 {
        return Ok(());
    }
    #[cfg(not(feature = "host-glue"))]
    let _ = ring;
    #[cfg(not(feature = "host-glue"))]
    {
        let ctx = "glue_argmax_rows";
        // SAFETY: live device buffers of rows * vocab logits and rows ids.
        unsafe {
            dev::inkwell_argmax_f32(
                logits.as_f32(),
                out_id.as_ptr().cast(),
                out_val.as_f32(),
                n32(vocab),
                n32(rows),
                stream.raw(),
            );
        }
        check(ctx, last_error())
    }
    #[cfg(feature = "host-glue")]
    {
        host_argmax(logits, out_id, vocab, rows, ring, stream)
    }
}

/// Number of per-row candidate blocks emitted by [`topk_rows`].
#[must_use]
pub fn topk_blocks(vocab: usize) -> usize {
    vocab.div_ceil(2048).clamp(1, 32)
}

/// Per-block radix top-k over `rows` rows of `vocab` logits (`1 <= k <= 64`).
/// Writes `rows * topk_blocks(vocab) * k` `(u32, f32)` entries into `out_id` and `out_val`.
///
/// # Errors
/// [`Error::Cuda`] on launch failure or [`Error::Invalid`] on out-of-range dimensions.
pub fn topk_rows(
    logits: &DeviceSlice,
    out_id: &DeviceSlice,
    out_val: &DeviceSlice,
    vocab: usize,
    rows: usize,
    k: usize,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0 || rows > 5 || k == 0 || k > 64 {
        return Err(Error::Invalid(format!("topk_rows: unsupported shape rows={rows} k={k}")));
    }
    #[cfg(not(feature = "host-glue"))]
    {
        // SAFETY: live device buffers sized for rows * topk_blocks(vocab) * k.
        unsafe {
            dev::inkwell_topk_f32(
                logits.as_f32(),
                out_id.as_ptr().cast(),
                out_val.as_f32(),
                n32(vocab),
                n32(rows),
                n32(k),
                stream.raw(),
            );
        }
        check("glue_topk_rows", last_error())
    }
    #[cfg(feature = "host-glue")]
    {
        let _ = (logits, out_id, out_val, vocab, stream);
        Err(Error::Unsupported("topk_rows requires device glue".into()))
    }
}

// -- host fallbacks (feature `host-glue`) ------------------------------------

mod host;
pub use host::{pack_f16_one};
#[cfg(feature = "host-glue")]
use host::*;
