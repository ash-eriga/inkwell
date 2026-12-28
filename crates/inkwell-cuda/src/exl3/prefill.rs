use super::{CudaStream, DeviceSlice, Error, Rate, Result, dim, inkwell_exl3_gemm_pf, inkwell_exl3_had_in_pf, inkwell_exl3_had_out_pf, inkwell_exl3_pf_swiglu, inkwell_exl3_try_gemm_pf_dp4a, inkwell_exl3_try_pf_fused, shape};

/// Prefill input Hadamard over `m` rows (k multiple of 128).
///
/// # Errors
/// [`Error::Invalid`] on bad shapes, [`Error::Cuda`] on launch failure.
pub fn had_in_pf(
    x: &DeviceSlice,
    suh: &DeviceSlice,
    xh: &DeviceSlice,
    m: usize,
    k: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_had_in_pf";
    if k == 0 || !k.is_multiple_of(128) {
        return Err(Error::Invalid(format!("{ctx}: k {k} must be a positive multiple of 128")));
    }
    let (k, m) = (dim(ctx, "k", k)?, dim(ctx, "m", m)?);
    // SAFETY: slices are live device buffers of m*k / k elements. The nvcc
    // module copy is tried first (fail-closed).
    unsafe {
        if super::q4cubin::had_in_pf(
            x.as_f32(),
            suh.as_const_ptr().cast(),
            xh.as_f32(),
            m,
            k,
            stream,
        ) {
            return Ok(());
        }
        inkwell_exl3_had_in_pf(x.as_f32(), suh.as_const_ptr().cast(), xh.as_f32(), m, k, stream.raw());
    }
    crate::sys::check_launch(ctx)
}

/// Transform gate/up, apply `SwiGLU`, and transform the 512-wide down input.
///
/// # Errors
/// Invalid plane size or CUDA launch failure.
pub fn pf_swiglu(
    gt: &DeviceSlice, ut: &DeviceSlice, scales: [&DeviceSlice; 3], xh: &DeviceSlice,
    rows: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_pf_swiglu";
    if !(1..=256).contains(&rows)
        || [gt, ut, xh].iter().any(|s| s.len() < rows * 512 * 4)
        || scales.iter().any(|s| s.len() < 512 * 2)
    {
        return Err(Error::Invalid(format!("{ctx}: invalid planes")));
    }
    // SAFETY: all inputs and outputs cover the checked fixed-width rows.
    unsafe {
        inkwell_exl3_pf_swiglu(gt.as_f32(), ut.as_f32(), scales[0].as_const_ptr().cast(),
            scales[1].as_const_ptr().cast(), scales[2].as_const_ptr().cast(),
            xh.as_f32(), dim(ctx, "rows", rows)?, stream.raw());
    }
    crate::sys::check_launch(ctx)
}

/// Prefill output Hadamard over `m` rows (n multiple of 128).
///
/// # Errors
/// [`Error::Invalid`] on bad shapes, [`Error::Cuda`] on launch failure.
pub fn had_out_pf(
    t: &DeviceSlice,
    svh: &DeviceSlice,
    y: &DeviceSlice,
    m: usize,
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_had_out_pf";
    if n == 0 || !n.is_multiple_of(128) {
        return Err(Error::Invalid(format!("{ctx}: n {n} must be a positive multiple of 128")));
    }
    let (n, m) = (dim(ctx, "n", n)?, dim(ctx, "m", m)?);
    // SAFETY: slices are live device buffers of m*n elements. The nvcc
    // module copy is tried first (fail-closed).
    unsafe {
        if super::q4cubin::had_out_pf(
            t.as_f32(),
            svh.as_const_ptr().cast(),
            y.as_f32(),
            m,
            n,
            stream,
        ) {
            return Ok(());
        }
        inkwell_exl3_had_out_pf(
            t.as_f32(),
            svh.as_const_ptr().cast(),
            y.as_f32(),
            m,
            n,
            stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// Prefill GEMM stage: `t = xh @ dec(W)` with the affine epilogue; M <= 32
/// takes the BM=32 core, larger M the BM=64 core.
///
/// # Errors
/// [`Error::Invalid`] on bad shapes, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
#[allow(clippy::many_single_char_names, reason = "t/m/k/n are the GEMM's own dimension names")]
pub fn gemm_pf(
    trel: &DeviceSlice,
    xh: &DeviceSlice,
    t: &DeviceSlice,
    m: usize,
    k: usize,
    n: usize,
    rate: Rate,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_gemm_pf";
    let s = shape(ctx, k, n, rate)?;
    let words_bytes = m * k;
    let scales_bytes = words_bytes / 4;
    let input_bytes = words_bytes * 4;
    if pf_dp4a_enabled() && m >= 16 && k.is_multiple_of(32) && n.is_multiple_of(64)
        && xh.len() >= input_bytes + words_bytes + scales_bytes
    {
        let q = xh.range(input_bytes, words_bytes);
        let scales = xh.range(input_bytes + words_bytes, scales_bytes);
        // SAFETY: the optional tail is disjoint from input and output.
        let launched = unsafe {
            inkwell_exl3_try_gemm_pf_dp4a(trel.as_const_ptr().cast(), xh.as_f32(), t.as_f32(),
                q.as_ptr().cast(), scales.as_f32(), dim(ctx, "m", m)?, s.tk, s.tn,
                i32::from(rate.ka), i32::from(rate.halfk), stream.raw())
        };
        if launched != 0 {
            return crate::sys::check_launch(ctx);
        }
    }
    let m = dim(ctx, "m", m)?;
    // SAFETY: slices are live device buffers sized for the validated shape.
    // The nvcc module copy is tried first (fail-closed).
    unsafe {
        if super::q4cubin::gemm_pf(
            trel.as_const_ptr().cast(),
            xh.as_f32(),
            t.as_f32(),
            m,
            s.tk,
            s.tn,
            i32::from(rate.ka),
            i32::from(rate.halfk),
            stream,
        ) {
            return Ok(());
        }
        inkwell_exl3_gemm_pf(
            trel.as_const_ptr().cast(),
            xh.as_f32(),
            t.as_f32(),
            m,
            s.tk,
            s.tn,
            i32::from(rate.ka),
            i32::from(rate.halfk),
            stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// Whether a prefill GEMM of this shape can take Q8 input written straight into
/// the [`pf_q8_planes`] of `scratch`.
#[must_use]
pub fn pf_q8_ready(scratch: &DeviceSlice, m: usize, k: usize, n: usize) -> bool {
    pf_dp4a_enabled() && m >= 16 && k.is_multiple_of(128) && n.is_multiple_of(64)
        && scratch.len() >= m * k + m * k / 4 && super::grouped_supported()
}

/// Row-major Q8 words and `{scale, scale * sum}` pairs of `m` rows at the start
/// of `scratch`.
///
/// # Panics
/// When `scratch` is too small; check [`pf_q8_ready`] first.
#[must_use]
pub fn pf_q8_planes(scratch: &DeviceSlice, m: usize, k: usize) -> (DeviceSlice, DeviceSlice) {
    (scratch.range(0, m * k), scratch.range(m * k, m * k / 4))
}

/// [`gemm_pf`] over the [`pf_q8_planes`] a fused producer wrote into `scratch`.
///
/// # Errors
/// [`Error::Invalid`] unless [`pf_q8_ready`], [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
#[allow(clippy::many_single_char_names, reason = "t/m/k/n are the GEMM's own dimension names")]
pub fn gemm_pf_q8(
    trel: &DeviceSlice, scratch: &DeviceSlice, t: &DeviceSlice,
    m: usize, k: usize, n: usize, rate: Rate, stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_gemm_pf_q8";
    let s = shape(ctx, k, n, rate)?;
    if !pf_q8_ready(scratch, m, k, n) {
        return Err(Error::Invalid(format!("{ctx}: Q8 prefill is unavailable for {m}x{k}x{n}")));
    }
    let (q, scales) = pf_q8_planes(scratch, m, k);
    // SAFETY: the planes cover m*k words and pairs, disjoint from the output.
    let launched = unsafe {
        super::ffi::inkwell_exl3_try_gemm_pf_q8(trel.as_const_ptr().cast(), q.as_const_ptr().cast(),
            scales.as_f32(), t.as_f32(), dim(ctx, "m", m)?, s.tk, s.tn,
            i32::from(rate.ka), i32::from(rate.halfk), stream.raw())
    };
    if launched == 0 {
        return Err(Error::Invalid(format!("{ctx}: device lacks dp4a")));
    }
    crate::sys::check_launch(ctx)
}

/// [`had_in_pf`] then [`gemm_pf`], with the transformed input written directly
/// as Q8 when [`pf_q8_ready`]. The output bits are the same either way.
/// `scratch` holds at least `m * k` f32s and is disjoint from `x` and `t`.
///
/// # Errors
/// [`Error::Invalid`] on bad shapes, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
#[allow(clippy::many_single_char_names, reason = "x/t/m/k/n are the GEMM's own dimension names")]
pub fn had_in_gemm_pf(
    x: &DeviceSlice, suh: &DeviceSlice, trel: &DeviceSlice, scratch: &DeviceSlice, t: &DeviceSlice,
    m: usize, k: usize, n: usize, rate: Rate, stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_had_in_gemm_pf";
    if pf_q8_ready(scratch, m, k, n) {
        let s = shape(ctx, k, n, rate)?;
        let (q, scales) = pf_q8_planes(scratch, m, k);
        // SAFETY: the planes cover m*k words and pairs, disjoint from input and
        // output; both launches share one stream.
        let launched = unsafe {
            super::ffi::inkwell_exl3_try_had_in_gemm_pf_dp4a(trel.as_const_ptr().cast(), x.as_f32(),
                suh.as_const_ptr().cast(), t.as_f32(), q.as_ptr().cast(), scales.as_f32(),
                dim(ctx, "m", m)?, s.tk, s.tn, i32::from(rate.ka), i32::from(rate.halfk), stream.raw())
        };
        if launched != 0 {
            return crate::sys::check_launch(ctx);
        }
    }
    had_in_pf(x, suh, &scratch.range(0, m * k * 4), m, k, stream)?;
    gemm_pf(trel, scratch, t, m, k, n, rate, stream)
}

/// Whether the optional Q8 workspace should be reserved for prefill.
#[must_use]
pub fn pf_dp4a_enabled() -> bool {
    pf_dp4a_mode() != 0
}

/// Prefill DP4A mode: disabled, fused trellis, or hybrid staged Q8.
pub fn pf_dp4a_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match inkwell_core::runtime_config::startup_var("INKWELL_EXL3_PF_DP4A").as_deref() {
        Ok("1") => 1,
        Ok("2") | Err(_) => 2,
        _ => 0,
    })
}

/// Producer feeding a prefill GEMM.
#[derive(Debug, Clone, Copy)]
pub enum PfInput<'a> {
    /// Raw activation and input Hadamard scales.
    Had(&'a DeviceSlice, &'a DeviceSlice),
    /// Gate/up GEMM outputs and the two output scales plus down input scale.
    SwiGlu(&'a DeviceSlice, &'a DeviceSlice, [&'a DeviceSlice; 3]),
}

/// Try a fused producer and DP4A GEMM. A false result enqueues nothing.
///
/// # Errors
/// Invalid shape or a CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn try_pf_fused(
    src: PfInput<'_>, trel: &DeviceSlice, scratch: &DeviceSlice, output: &DeviceSlice,
    w_q8: Option<&DeviceSlice>,
    m: usize, k: usize, n: usize, rate: Rate, stream: &CudaStream,
) -> Result<bool> {
    static STAGED_MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    if !pf_dp4a_enabled() || m < 16 || !k.is_multiple_of(128) || !n.is_multiple_of(64) {
        return Ok(false);
    }
    let bytes = m * k;
    if scratch.len() < bytes * 5 + bytes / 4 {
        return Ok(false);
    }
    let ctx = "exl3_try_pf_fused";
    let shape = shape(ctx, k, n, rate)?;
    let quantized = scratch.range(bytes * 4, bytes);
    let scales = scratch.range(bytes * 5, bytes / 4);
    let (input, up, s0, s1, s2) = match src {
        PfInput::Had(input, suh) if input.len() >= bytes * 4 && suh.len() >= k * 2 =>
            (input.as_f32(), core::ptr::null(), suh.as_const_ptr().cast(),
              core::ptr::null(), core::ptr::null()),
        PfInput::SwiGlu(gate_row, up_row, [gs, us, ds]) if k == 512 && gate_row.len() >= bytes * 4
            && up_row.len() >= bytes * 4 && [gs, us, ds].iter().all(|s| s.len() >= k * 2) =>
            (gate_row.as_f32(), up_row.as_f32().cast_const(), gs.as_const_ptr().cast(),
             us.as_const_ptr().cast(), ds.as_const_ptr().cast()),
        _ => return Ok(false),
    };
    let staged = w_q8.filter(|staged| pf_dp4a_mode() == 2 && m >= *STAGED_MIN.get_or_init(|| {
        inkwell_core::runtime_config::startup_var("INKWELL_EXL3_PF_DP4A_STAGED_MIN").ok()
            .and_then(|v| v.parse().ok()).filter(|v| (16..=129).contains(v)).unwrap_or(129)
    })
        && k.checked_mul(n).is_some_and(|bytes| bytes <= staged.len())
        && (staged.as_ptr() as usize).is_multiple_of(16))
        .map_or(core::ptr::null_mut(), |staged| staged.as_ptr().cast());
    // SAFETY: checked producer planes and disjoint Q8 scratch; GEMM uses the
    // same trellis/output contract as gemm_pf. Both launches share a stream.
    let launched = unsafe {
        inkwell_exl3_try_pf_fused(trel.as_const_ptr().cast(), input, up, s0, s1, s2,
            quantized.as_ptr().cast(), scales.as_f32(), output.as_f32(), dim(ctx, "m", m)?,
            shape.tk, shape.tn, i32::from(rate.ka), i32::from(rate.halfk), staged, stream.raw())
    };
    if launched != 0 { crate::sys::check_launch(ctx)?; }
    Ok(launched != 0)
}
