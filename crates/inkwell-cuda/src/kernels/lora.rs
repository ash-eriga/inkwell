//! Launchers for the unmerged `LoRA` delta kernels (`shared/lora.cu`).
use inkwell_core::{Error, Result};
use super::dim;
use crate::arena::DeviceSlice;
use crate::stream::CudaStream;

unsafe extern "C" {
    fn inkwell_lora_add_f32(
        x: *const f32,
        gate: *const f32,
        a: *const f32,
        b: *const f32,
        tmp: *mut f32,
        y: *mut f32,
        m: i32,
        k: i32,
        n: i32,
        r: i32,
        scale: f32,
        stream: crate::sys::cudaStream_t,
    );
}

/// Rows map to the launch grid's y extent, which CUDA caps at 65535.
const MAX_ROWS: usize = 65_535;

/// The device buffers of one launch.
struct Buffers<'a> {
    x: &'a DeviceSlice,
    gate: Option<&'a DeviceSlice>,
    a: &'a DeviceSlice,
    b: &'a DeviceSlice,
    tmp: &'a DeviceSlice,
    y: &'a DeviceSlice,
}

/// Check that `slice` is an aligned f32 buffer of at least `rows * cols`.
fn check_extent(
    context: &'static str,
    name: &str,
    slice: &DeviceSlice,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let need = rows
        .checked_mul(cols)
        .and_then(|len| len.checked_mul(4))
        .ok_or_else(|| Error::Invalid(format!("{context}: {name} size {rows} * {cols} overflows")))?;
    if slice.len() < need {
        return Err(Error::Invalid(format!(
            "{context}: {name} holds {} bytes, needs {need}",
            slice.len()
        )));
    }
    if !slice.as_f32().is_aligned() {
        return Err(Error::Invalid(format!("{context}: {name} is not f32-aligned")));
    }
    Ok(())
}

/// Validate one launch and narrow `[m, k, n, r]` to the C ABI.
fn validate(
    context: &'static str,
    buffers: &Buffers<'_>,
    dims: [usize; 4],
    scale: f32,
) -> Result<[i32; 4]> {
    let [m, k, n, r] = dims;
    if dims.contains(&0) {
        return Err(Error::Invalid(format!(
            "{context}: m {m}, k {k}, n {n} and r {r} must be positive"
        )));
    }
    if m > MAX_ROWS {
        return Err(Error::Invalid(format!("{context}: m {m} exceeds {MAX_ROWS} rows")));
    }
    if !scale.is_finite() {
        return Err(Error::Invalid(format!("{context}: scale {scale} must be finite")));
    }
    let narrowed = [
        dim(context, "m", m)?,
        dim(context, "k", k)?,
        dim(context, "n", n)?,
        dim(context, "r", r)?,
    ];
    check_extent(context, "x", buffers.x, m, k)?;
    if let Some(gate) = buffers.gate {
        check_extent(context, "gate", gate, m, k)?;
    }
    check_extent(context, "a", buffers.a, r, k)?;
    check_extent(context, "b", buffers.b, n, r)?;
    check_extent(context, "tmp", buffers.tmp, m, r)?;
    check_extent(context, "y", buffers.y, m, n)?;
    Ok(narrowed)
}

fn launch(
    context: &'static str,
    buffers: &Buffers<'_>,
    dims: [usize; 4],
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let [m, k, n, r] = validate(context, buffers, dims, scale)?;
    let gate = buffers.gate.map_or(std::ptr::null(), |gate| gate.as_f32().cast_const());
    // SAFETY: `validate` checked every buffer's extent and alignment against
    // the dimensions passed here; a null gate selects the ungated kernel.
    unsafe {
        inkwell_lora_add_f32(
            buffers.x.as_f32(),
            gate,
            buffers.a.as_f32(),
            buffers.b.as_f32(),
            buffers.tmp.as_f32(),
            buffers.y.as_f32(),
            m,
            k,
            n,
            r,
            scale,
            stream.raw(),
        );
    }
    crate::sys::check_launch(context)
}

/// Unmerged `LoRA` delta: `y[m][n] += scale * b[n][r] @ (a[r][k] @ x[m][k])`,
/// all f32 row-major. `tmp` is `m * r` f32 of scratch, overwritten by the
/// launch. A zero `scale` leaves `y` and `tmp` untouched.
///
/// # Errors
/// [`Error::Invalid`] for a zero or oversized dimension, a non-finite scale,
/// or an undersized or misaligned buffer; [`Error::Cuda`] when the launch
/// fails.
#[allow(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "launch signature mirrors the C kernel entry point"
)]
pub fn lora_add_f32(
    x: &DeviceSlice,
    a: &DeviceSlice,
    b: &DeviceSlice,
    tmp: &DeviceSlice,
    y: &DeviceSlice,
    m: usize,
    k: usize,
    n: usize,
    r: usize,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let buffers = Buffers { x, gate: None, a, b, tmp, y };
    launch("lora_add_f32", &buffers, [m, k, n, r], scale, stream)
}

/// [`lora_add_f32`] on the gated input `x[m][k] * sigmoid(gate[m][k])`,
/// matching the input of [`crate::exl3::had_in_gated`].
///
/// # Errors
/// As [`lora_add_f32`]; `gate` is validated like `x`.
#[allow(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "launch signature mirrors the C kernel entry point"
)]
pub fn lora_add_gated_f32(
    x: &DeviceSlice,
    gate: &DeviceSlice,
    a: &DeviceSlice,
    b: &DeviceSlice,
    tmp: &DeviceSlice,
    y: &DeviceSlice,
    m: usize,
    k: usize,
    n: usize,
    r: usize,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let buffers = Buffers { x, gate: Some(gate), a, b, tmp, y };
    launch("lora_add_gated_f32", &buffers, [m, k, n, r], scale, stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIMS: [usize; 4] = [2, 8, 6, 3];

    fn slice(address: usize, bytes: usize) -> DeviceSlice {
        // SAFETY: validation only reads the address and length; nothing here
        // dereferences the pointer or launches a kernel.
        unsafe { DeviceSlice::from_raw(std::ptr::without_provenance_mut(address), bytes) }
    }

    /// Exactly sized buffers for `DIMS`: `x, gate, a, b, tmp, y`.
    fn exact() -> [DeviceSlice; 6] {
        [2 * 8, 2 * 8, 3 * 8, 6 * 3, 2 * 3, 2 * 6].map(|len| slice(256, len * 4))
    }

    fn check(slices: &[DeviceSlice; 6], dims: [usize; 4], scale: f32) -> Result<[i32; 4]> {
        let [x, gate, a, b, tmp, y] = slices;
        validate("test", &Buffers { x, gate: Some(gate), a, b, tmp, y }, dims, scale)
    }

    #[test]
    fn exact_buffers_pass_and_each_short_or_misaligned_buffer_is_named() {
        assert_eq!(check(&exact(), DIMS, 1.0).expect("exact extents"), [2, 8, 6, 3]);
        for (i, name) in ["x", "gate", "a", "b", "tmp", "y"].into_iter().enumerate() {
            let mut short = exact();
            short[i] = slice(256, short[i].len() - 1);
            let error = check(&short, DIMS, 1.0).expect_err("short buffer").to_string();
            assert!(error.contains(&format!("{name} holds")), "{error}");
            let mut misaligned = exact();
            misaligned[i] = slice(257, misaligned[i].len());
            let error = check(&misaligned, DIMS, 1.0).expect_err("misaligned buffer").to_string();
            assert!(error.contains(&format!("{name} is not")), "{error}");
        }
    }

    #[test]
    fn bad_dimensions_and_scales_are_rejected() {
        for i in 0..DIMS.len() {
            let mut dims = DIMS;
            dims[i] = 0;
            assert!(check(&exact(), dims, 1.0).is_err(), "zero dim {i}");
            dims[i] = usize::MAX;
            assert!(check(&exact(), dims, 1.0).is_err(), "oversized dim {i}");
        }
        for scale in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(check(&exact(), DIMS, scale).is_err(), "scale {scale}");
        }
        let huge = [slice(256, usize::MAX); 6];
        assert!(check(&huge, [MAX_ROWS, 1, 1, 1], 1.0).is_ok());
        assert!(check(&huge, [MAX_ROWS + 1, 1, 1, 1], 1.0).is_err());
    }
}
