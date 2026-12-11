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
