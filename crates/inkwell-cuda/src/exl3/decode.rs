use super::{CudaStream, DeviceSlice, Error, Rate, Result, Shape, dim, inkwell_dense_batchf_launch, inkwell_dense_gemv_batchf, inkwell_dense_gemv_sf_ch2, inkwell_dense_gemv_sf_ch2_dual_ka4, inkwell_dense_had_in_n, inkwell_dense_sf_ch2_launch, inkwell_dense_sgemv_tgt, inkwell_exl3_gemv_had, inkwell_exl3_gemv_m1, inkwell_exl3_gemv_mb, shape};

/// Dense GEMV kernels stage one input row in a fixed 3,072-float shared
/// array; must match `SGEMV_DENSE_MAXK` in `exl3_dense_fuse.cu`.
const DENSE_MAXK: usize = 3072;

fn dense_shape(context: &'static str, k_in: usize, n_out: usize, rate: Rate) -> Result<Shape> {
    let shp = shape(context, k_in, n_out, rate)?;
    if k_in > DENSE_MAXK {
        return Err(Error::Invalid(format!(
            "{context}: k={k_in} exceeds dense GEMV shared-memory width limit {DENSE_MAXK}"
        )));
    }
    Ok(shp)
}

fn validate_dense_batch(args: &DenseGemvBatchArgs) -> Result<usize> {
    const CTX: &str = "exl3_dense_gemv_batchf";
    let total = usize::try_from(args.total).unwrap_or(0);
    if total == 0 || total > args.map.len() {
        return Err(Error::Invalid(format!("{CTX}: total {}", args.total)));
    }
    let np = usize::try_from(args.np).unwrap_or(0);
    if np == 0 || np > args.p.len() {
        return Err(Error::Invalid(format!("{CTX}: np {}", args.np)));
    }
    for pr in &args.p[..np] {
        let tk_ok = pr.tk > 0 && usize::try_from(pr.tk).is_ok_and(|tk| tk * 16 <= DENSE_MAXK);
        if !tk_ok {
            return Err(Error::Invalid(format!(
                "{CTX}: member tk {} exceeds dense GEMV shared-memory width limit {DENSE_MAXK} ({} tiles)",
                pr.tk,
                DENSE_MAXK / 16
            )));
        }
    }
    Ok(total)
}

/// M=1 decode GEMV: `t[z][n] = affine(xh @ dec(W))` over `nky` k-slices.
///
/// # Errors
/// [`Error::Invalid`] on unsupported shapes, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn gemv_m1(
    trel: &DeviceSlice, xh: &DeviceSlice, t: &DeviceSlice,
    k: usize, n: usize, rate: Rate, nky: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_gemv_m1";
    let s = shape(ctx, k, n, rate)?;
    let nky = dim(ctx, "nky", nky)?;
    // SAFETY: slices are live device buffers sized by the caller for the
    // validated shape. The nvcc module copy is tried first (fail-closed).
    unsafe {
        if super::q4cubin::gemv_m1(
            trel.as_const_ptr().cast(), xh.as_f32(), t.as_f32(),
            s.tk, s.tn, i32::from(rate.ka), i32::from(rate.halfk), nky, stream,
        ) {
            return Ok(());
        }
        inkwell_exl3_gemv_m1(
            trel.as_const_ptr().cast(), xh.as_f32(), t.as_f32(),
            s.tk, s.tn, i32::from(rate.ka), i32::from(rate.halfk), nky, stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// Batched verify GEMV for `nm` in 2..=5 rows: `t[z][row][n]`.
///
/// # Errors
/// [`Error::Invalid`] on unsupported shapes, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn gemv_batched(
    trel: &DeviceSlice, xh: &DeviceSlice, t: &DeviceSlice,
    nm: usize, k: usize, n: usize, rate: Rate, nky: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_gemv_mb";
    if !(2..=5).contains(&nm) {
        return Err(Error::Invalid(format!("{ctx}: nm {nm} outside 2..=5")));
    }
    let s = shape(ctx, k, n, rate)?;
    let (nm, nky) = (dim(ctx, "nm", nm)?, dim(ctx, "nky", nky)?);
    // SAFETY: slices are live device buffers sized by the caller for the
    // validated shape. The nvcc module copy is tried first (fail-closed).
    unsafe {
        if super::q4cubin::gemv_mb(
            trel.as_const_ptr().cast(), xh.as_f32(), t.as_f32(),
            nm, s.tk, s.tn, i32::from(rate.ka), i32::from(rate.halfk), nky, stream,
        ) {
            return Ok(());
        }
        inkwell_exl3_gemv_mb(
            trel.as_const_ptr().cast(), xh.as_f32(), t.as_f32(),
            nm, s.tk, s.tn, i32::from(rate.ka), i32::from(rate.halfk), nky, stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// Fused decode GEMV + 128-point output Hadamard + `svh` scale for `nky == 1`
/// and `nm` in `1..=5`. Returns `Ok(true)` if launched or `Ok(false)` when the
/// rate/shape is unsupported (caller falls back to `gemv` + `had_out`).
///
/// # Errors
/// [`Error::Invalid`] on unsupported shapes, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn gemv_fused_had(
    trel: &DeviceSlice, xh: &DeviceSlice, svh: &DeviceSlice, y: &DeviceSlice,
    nm: usize, k: usize, n: usize, rate: Rate, stream: &CudaStream,
) -> Result<bool> {
    let ctx = "exl3_gemv_had";
    if !(1..=5).contains(&nm) || rate.halfk || !(4..=6).contains(&rate.ka) {
        return Ok(false);
    }
    let s = shape(ctx, k, n, rate)?;
    if s.tn < 32 {
        return Ok(false);
    }
    let nm = dim(ctx, "nm", nm)?;
    // SAFETY: slices are live device buffers sized by the caller for the
    // validated shape. The nvcc module copy is tried first (fail-closed).
    let launched = unsafe {
        super::q4cubin::gemv_had(
            trel.as_const_ptr().cast(), xh.as_f32(), svh.as_const_ptr().cast(), y.as_f32(),
            nm, s.tk, s.tn, i32::from(rate.ka), i32::from(rate.halfk), stream,
        ) || inkwell_exl3_gemv_had(
            trel.as_const_ptr().cast(), xh.as_f32(), svh.as_const_ptr().cast(), y.as_f32(),
            nm, s.tk, s.tn, i32::from(rate.ka), i32::from(rate.halfk), stream.raw(),
        ) == 1
    };
    if !launched {
        return Ok(false);
    }
    crate::sys::check_launch(ctx)?;
    Ok(true)
}

/// One member projection of a fused dense GEMV batch (mirrors master's
/// `GemvSfBatchProj`; pointers are device addresses).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DenseGemvProj {
    /// expert trellis words, `[tk][tn][nw]`
    pub trel: *const u32,
    /// had-transformed input, `[k]`
    pub xh: *const f32,
    /// output scale bits, `[n]` f16
    pub svh: *const u16,
    /// scaled output, `[n]`
    pub y: *mut f32,
    /// split-K partial planes, `[nky][n]`
    pub t: *mut f32,
    /// split-K arrival counters, `[nb]`
    pub ctr: *mut i32,
    /// input rows (k = tk * 16)
    pub tk: i32,
    /// output tiles (n = tn * 16)
    pub tn: i32,
    /// trellis K high bits
    pub ka: i32,
    /// trellis K half bit
    pub halfk: i32,
    /// split-K planes
    pub nky: i32,
    /// launch blocks for this projection
    pub nb: i32,
}

/// Launch block of the fused dense batch (mirrors master's `GemvSfBatchArgs`):
/// `map[b] = proj<<20 | ky<<16 | local_bx`.
#[repr(C)]
#[derive(Debug)]
pub struct DenseGemvBatchArgs {
    /// member projections (up to [`GEMV_SF_BATCH_MAXP`])
    pub p: [DenseGemvProj; 8],
    /// block map: projection id, k slice, local block
    pub map: [u32; 512],
    /// member projection count
    pub np: i32,
    /// total launch blocks across all projections and k slices
    pub total: i32,
}

impl Default for DenseGemvBatchArgs {
    fn default() -> Self {
        Self {
            p: [DenseGemvProj {
                trel: std::ptr::null(),
                xh: std::ptr::null(),
                svh: std::ptr::null(),
                y: std::ptr::null_mut(),
                t: std::ptr::null_mut(),
                ctr: std::ptr::null_mut(),
                tk: 0,
                tn: 0,
                ka: 0,
                halfk: 0,
                nky: 0,
                nb: 0,
            }; 8],
            map: [0u32; 512],
            np: 0,
            total: 0,
        }
    }
}

impl DenseGemvBatchArgs {
    /// Split-K target the launcher tuned the members against (master's
    /// `ink_sgemv_dense_tgt`).
    #[must_use]
    pub fn split_k_target() -> i32 {
        // SAFETY: plain attribute query with a static-lifetime cached result.
        unsafe { inkwell_dense_sgemv_tgt() }
    }

    /// Cap per-projection `nky` (halving the largest `nky` first) so the batch
    /// fits within the 512-block ABI limit. Leaves all `nky` untouched when the
    /// batch already fits, and returns `None` when even `nky = 1` exceeds 512.
    fn fit_split_k(projs: &mut [DenseGemvProj]) -> Option<()> {
        const MAX_BLOCKS: usize = 512;
        let mut total = 0usize;
        let mut min_blocks = 0usize;
        for pr in projs.iter() {
            let nb = usize::try_from(pr.nb).ok()?;
            let nky = usize::try_from(pr.nky).ok()?;
            if nky > 8 {
                return None;
            }
            total = total.checked_add(nb.checked_mul(nky)?)?;
            min_blocks = min_blocks.checked_add(nb.checked_mul(usize::from(nky > 0))?)?;
        }
        if min_blocks > MAX_BLOCKS {
            return None;
        }
        while total > MAX_BLOCKS {
            let overshoot = total - MAX_BLOCKS;
            let max_nky = projs.iter().map(|pr| pr.nky).filter(|&k| k > 1).max()?;
            // Prefer the smallest `nb` at `max_nky` that clears the overshoot
            // in one step; otherwise take the largest saver so we converge fast.
            let idx = projs
                .iter()
                .enumerate()
                .filter(|(_, pr)| pr.nky == max_nky && pr.nb > 0)
                .filter_map(|(i, pr)| {
                    let next = (pr.nky / 2).max(1);
                    let saved = usize::try_from(pr.nb).ok()? * usize::try_from(pr.nky - next).ok()?;
                    (saved > 0).then_some((i, saved))
                })
                .min_by_key(|&(_, saved)| {
                    if saved >= overshoot {
                        (0, saved)
                    } else {
                        (1, usize::MAX - saved)
                    }
                })
                .map(|(i, _)| i)?;
            let pr = &mut projs[idx];
            let next = (pr.nky / 2).max(1);
            total -= usize::try_from(pr.nb).ok()? * usize::try_from(pr.nky - next).ok()?;
            pr.nky = next;
        }
        Some(())
    }

    /// Pack `projs` (each with its `nb` block count) into the interleaved
    /// ky-major launch map, mirroring master's `exl3_mz` builder.
    ///
    /// When the requested split-K factors exceed the `512`-block ABI bound
    /// (for example on higher-SM GPUs), per-projection `nky` values are halved
    /// deterministically until the batch fits. Existing batches that already
    /// fit in `<= 512` blocks are unchanged. Returns `None` when even `nky = 1`
    /// exceeds `512` blocks or on invalid projection counts/shapes.
    #[must_use]
    pub fn build(projs: &[DenseGemvProj]) -> Option<Self> {
        if projs.is_empty() || projs.len() > 8 {
            return None;
        }
        let np = projs.len();
        let mut args = Self::default();
        let mut maxnb = 0i32;
        for (z, pr) in projs.iter().enumerate() {
            args.p[z] = *pr;
            maxnb = maxnb.max(pr.nb);
        }
        Self::fit_split_k(&mut args.p[..np])?;
        let mut total = 0usize;
        'outer: for ky in 0..8i32 {
            let mut any = false;
            for bx in 0..maxnb {
                for (z, pr) in args.p[..np].iter().enumerate() {
                    if bx < pr.nb && ky < pr.nky {
                        if total >= 512 {
                            return None;
                        }
                        #[expect(
                            clippy::cast_possible_truncation,
                            clippy::cast_sign_loss,
                            reason = "projection id, k slice and block are small non-negative ints"
                        )]
                        let map = ((z as u32) << 20) | ((ky as u32) << 16) | (bx as u32);
                        args.map[total] = map;
                        total += 1;
                        any = true;
                    }
                }
            }
            if !any {
                break 'outer;
            }
        }
        args.np = i32::try_from(np).unwrap_or(0);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "total is bounded by the 512-block ABI"
        )]
        let total_i32 = total as i32;
        args.total = total_i32;
        Some(args)
    }
}

/// Merged multi-member `had_in`: `xh[z] = H128 * (suh[z] .* x[z]) / sqrt(128)`
/// for up to `8` members in one launch.
///
/// # Errors
/// [`Error::Invalid`] on bad shapes, [`Error::Cuda`] on launch failure.
pub fn dense_had_in_n(
    x: &[&DeviceSlice],
    suh: &[&DeviceSlice],
    xh: &[&DeviceSlice],
    k: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_dense_had_in_n";
    let n = x.len();
    if n == 0 || n > 8 || suh.len() != n || xh.len() != n || k == 0 || !k.is_multiple_of(128) {
        return Err(Error::Invalid(format!(
            "{ctx}: members {n} (suh {}, xh {}) k {k} must match, be 1..=8 and a multiple of 128",
            suh.len(),
            xh.len()
        )));
    }
    let mut xp = [std::ptr::null::<f32>(); 8];
    let mut sp = [std::ptr::null::<u16>(); 8];
    let mut hp = [std::ptr::null_mut::<f32>(); 8];
    for z in 0..n {
        xp[z] = x[z].as_f32();
        sp[z] = suh[z].as_const_ptr().cast();
        hp[z] = xh[z].as_f32();
    }
    // SAFETY: each slice is a live device buffer of at least k elements and
    // the pointers arrays live across the launch call.
    unsafe {
        inkwell_dense_had_in_n(
            xp.as_ptr(),
            sp.as_ptr(),
            hp.as_ptr().cast(),
            dim(ctx, "n", n)?,
            dim(ctx, "k", k)?,
            stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// Dense fused GEMV + `had_out` for one projection (master's `gemv_sf_ch2`):
/// `y = svh .* (H128 * affine(xh @ dec(W)))`, split-K partials in `t`, strip
/// counters in `ctr` (pre-zeroed once; the kernel self-resets them).
///
/// # Errors
/// [`Error::Invalid`] on unsupported shapes, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn dense_gemv_sf_ch2(
    trel: &DeviceSlice,
    xh: &DeviceSlice,
    svh: &DeviceSlice,
    y_out: &DeviceSlice,
    t_part: &DeviceSlice,
    ctr: &DeviceSlice,
    k_in: usize,
    n_out: usize,
    rate: Rate,
    nky: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_dense_gemv_sf_ch2";
    let shp = dense_shape(ctx, k_in, n_out, rate)?;
    let nky = dim(ctx, "nky", nky)?;
    // SAFETY: slices are live device buffers sized by the caller for the
    // validated shape; t holds nky*n floats and ctr at least tn/8 ints.
    // The patched nopless nvcc module copy is tried first (fail-closed).
    unsafe {
        let (tr, xh, sv, y, t, ct) = (trel.as_const_ptr().cast(), xh.as_f32(), svh.as_const_ptr().cast(), y_out.as_f32(), t_part.as_f32(), ctr.as_ptr().cast());
        let (ka, hk) = (i32::from(rate.ka), i32::from(rate.halfk));
        if inkwell_dense_sf_ch2_launch(tr, xh, sv, y, t, ct, shp.tk, shp.tn, ka, hk, nky, stream.raw()) == 0 {
            inkwell_dense_gemv_sf_ch2(tr, xh, sv, y, t, ct, shp.tk, shp.tn, ka, hk, nky, stream.raw());
        }
    }
    crate::sys::check_launch(ctx)
}

/// Dual-row KA=4 dense fused GEMV + `had_out` (`LoopCD` unembed pair). Each
/// output row is bit-identical to a separate [`dense_gemv_sf_ch2`] launch.
///
/// # Errors
/// [`Error::Invalid`] on a malformed rate/shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn dense_gemv_sf_ch2_dual_ka4(
    trel: &DeviceSlice,
    xh0: &DeviceSlice,
    xh1: &DeviceSlice,
    svh: &DeviceSlice,
    y0_out: &DeviceSlice,
    y1_out: &DeviceSlice,
    k_in: usize,
    n_out: usize,
    rate: Rate,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_dense_gemv_sf_ch2_dual_ka4";
    if rate.ka != 4 || rate.halfk {
        return Err(Error::Invalid(format!("{ctx}: requires KA=4 halfk=0")));
    }
    let shp = dense_shape(ctx, k_in, n_out, rate)?;
    // SAFETY: slices are live device buffers sized by the caller for the
    // validated shape; the dual kernel is nky=1 and writes n outputs per row.
    unsafe {
        inkwell_dense_gemv_sf_ch2_dual_ka4(
            trel.as_const_ptr().cast(), xh0.as_f32(), xh1.as_f32(),
            svh.as_const_ptr().cast(), y0_out.as_f32(), y1_out.as_f32(),
            shp.tk, shp.tn, stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// Fused multi-projection dense GEMV batch (master's `gemv_batchf`): one
/// launch over every (projection, k-slice, tile) block; each output is
/// bit-identical to a separate [`dense_gemv_sf_ch2`] launch.
///
/// # Errors
/// [`Error::Invalid`] on a malformed batch, [`Error::Cuda`] on launch failure.
pub fn dense_gemv_batchf(args: &DenseGemvBatchArgs, stream: &CudaStream) -> Result<()> {
    let ctx = "exl3_dense_gemv_batchf";
    validate_dense_batch(args)?;
    // SAFETY: args' pointers are live device buffers sized by the caller;
    // the struct is copied into the launch's parameter buffer. The module
    // (nvcc-compiled) kernel is tried first; 0 falls back to the
    // runtime-linked kernel.
    unsafe {
        if inkwell_dense_batchf_launch(
            std::ptr::from_ref(args).cast(),
            u32::try_from(args.total).unwrap_or(0),
            stream.raw(),
        ) == 0
        {
            inkwell_dense_gemv_batchf(std::ptr::from_ref(args).cast(), stream.raw());
        }
    }
    crate::sys::check_launch(ctx)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: Rate = Rate { ka: 4, halfk: false };

    #[test]
    fn dense_gemv_rejects_widths_above_shared_arrays() {
        assert!(dense_shape("test", DENSE_MAXK, 16, RATE).is_ok());
        let err = dense_shape("test", DENSE_MAXK + 16, 16, RATE).unwrap_err();
        assert!(err.to_string().contains("3072"), "{err}");
        assert!(dense_shape("test", 4096, 16, RATE).is_err());
    }

    #[test]
    fn dense_batch_rejects_member_above_shared_array() {
        let mut args = DenseGemvBatchArgs::default();
        args.np = 1;
        args.total = 1;
        args.p[0].tk = 2;
        assert!(validate_dense_batch(&args).is_ok());
        args.p[0].tk = i32::try_from(DENSE_MAXK / 16 + 1).unwrap();
        let err = validate_dense_batch(&args).unwrap_err();
        assert!(err.to_string().contains("3072"), "{err}");
    }
}
