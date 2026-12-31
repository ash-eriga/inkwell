//! Batched exact residual mix and dense EXL3 GEMV launchers (`B = 2..=4`).

use super::super::{check, dim, invalid, spec_ffi as ffi, CudaStream, DeviceSlice, Result, MIX_MAX_ROWS};
use super::{check_b, SPEC_MAX_B};
use crate::exl3::{DenseGemvBatchArgs, Rate};

/// Batched exact residual-stack softmax mix (`B = 1..=4`), matching
/// `mix_ptrs` bit-for-bit via the NVCC `exl3_aux_cubin` kernel.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn mix_ptrs_b(
    rowptr: &[*const f32],
    q: &DeviceSlice,
    out: &DeviceSlice,
    embd: usize,
    rows: usize,
    qcols: usize,
    bsz: usize,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_mix_ptrs_b";
    let b_i = check_b(ctx, bsz)?;
    if embd != 2304 || rows == 0 || rows > MIX_MAX_ROWS || qcols == 0 || qcols > 8 {
        return Err(invalid(ctx, "requires embd=2304, rows in 1..=9, qcols in 1..=8"));
    }
    let mut tbl = [std::ptr::null::<f32>(); MIX_MAX_ROWS + 1];
    for (i, &p) in rowptr.iter().enumerate() {
        tbl[i] = p;
    }
    // SAFETY: caller provides live device column pointers of `bsz * embd` f32.
    let ok = unsafe {
        ffi::inkwell_mix_b_launch(
            tbl.as_ptr(),
            q.as_f32(),
            out.as_f32(),
            dim(ctx, "embd", embd)?,
            dim(ctx, "rows", rows)?,
            dim(ctx, "qcols", qcols)?,
            b_i,
            scale,
            stream.raw(),
        )
    };
    if ok == 0 {
        return Err(invalid(ctx, "aux cubin mix_b kernel unavailable"));
    }
    check(ctx)
}

/// Graph-safe batched exact residual-stack softmax mix (`B = 1..=4`) reading
/// row pointers and live row count from device memory.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn mix_ptrs_b_dev(
    rows_dev: &DeviceSlice,
    nrows_dev: &DeviceSlice,
    q: &DeviceSlice,
    out: &DeviceSlice,
    embd: usize,
    qcols: usize,
    bsz: usize,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_mix_ptrs_b_dev";
    let b_i = check_b(ctx, bsz)?;
    if embd != 2304 || qcols == 0 || qcols > 8 {
        return Err(invalid(ctx, "requires embd=2304, qcols in 1..=8"));
    }
    if rows_dev.len() < MIX_MAX_ROWS * 8 || nrows_dev.len() < 4 {
        return Err(invalid(ctx, "row table or count buffer too small"));
    }
    let e_i = dim(ctx, "embd", embd)?;
    let qc_i = dim(ctx, "qcols", qcols)?;
    // SAFETY: live device buffers sized for `bsz * qcols * embd`.
    unsafe {
        let aux_on = inkwell_core::runtime_config::RuntimeConfig::global()
            .is_ok_and(|cfg| cfg.inkling().aux_policy.aux_mix && cfg.inkling().aux_policy.aux_mixdev);
        let launched = aux_on
            && ffi::inkwell_mix_b_dev_launch(
                rows_dev.as_const_ptr().cast(),
                nrows_dev.as_const_ptr().cast(),
                q.as_f32(),
                out.as_f32(),
                e_i,
                qc_i,
                b_i,
                scale,
                stream.raw(),
            ) != 0;
        if !launched {
            ffi::inkwell_spec_mix_ptrs_b_dev_fallback(
                rows_dev.as_const_ptr().cast(),
                nrows_dev.as_const_ptr().cast(),
                q.as_f32(),
                out.as_f32(),
                e_i,
                qc_i,
                b_i,
                scale,
                stream.raw(),
            );
        }
    }
    check(ctx)
}

/// Bit-exact batched dense EXL3 fused GEMV + `had_out` (`B = 2..=4`).
/// Keeps exact per-projection `nky` split-K order (NO `atomicAdd`).
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn dense_gemv_sf_ch2_b(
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
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_dense_gemv_sf_ch2_b";
    let b_i = check_b(ctx, bsz)?;
    if !(2..=SPEC_MAX_B).contains(&bsz) {
        return Err(invalid(ctx, "requires bsz in 2..=4"));
    }
    let (tk, tn) = crate::exl3::proj_shape(k_in, n_out)?;
    let nky_i = dim(ctx, "nky", nky)?;
    // SAFETY: caller provides live device buffers sized for `bsz` rows.
    // Try NVCC `exl3_spec_cubin` first; fall back to clang when unavailable.
    unsafe {
        let ok = ffi::inkwell_spec_cubin_dense_sf_ch2_b(
            trel.as_const_ptr().cast(),
            xh.as_f32(),
            svh.as_const_ptr().cast(),
            y_out.as_f32(),
            t_part.as_f32(),
            ctr.as_ptr().cast(),
            tk,
            tn,
            i32::from(rate.ka),
            i32::from(rate.halfk),
            nky_i,
            b_i,
            stream.raw(),
        );
        if ok == 0 {
            ffi::inkwell_spec_dense_gemv_sf_ch2_b(
                trel.as_const_ptr().cast(),
                xh.as_f32(),
                svh.as_const_ptr().cast(),
                y_out.as_f32(),
                t_part.as_f32(),
                ctr.as_ptr().cast(),
                tk,
                tn,
                i32::from(rate.ka),
                i32::from(rate.halfk),
                nky_i,
                b_i,
                stream.raw(),
            );
        }
    }
    check(ctx)
}

/// Bit-exact batched multi-projection dense EXL3 GEMV (`B = 2..=4`).
///
/// # Errors
/// Invalid batch or CUDA launch failure.
pub fn dense_gemv_batchf_b(
    args: &DenseGemvBatchArgs,
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_dense_gemv_batchf_b";
    let b_i = check_b(ctx, bsz)?;
    if !(2..=SPEC_MAX_B).contains(&bsz) {
        return Err(invalid(ctx, "requires bsz in 2..=4"));
    }
    if args.total <= 0 || usize::try_from(args.total).unwrap_or(usize::MAX) > args.map.len() {
        return Err(invalid(ctx, "invalid total block count"));
    }
    // SAFETY: `DenseGemvBatchArgs` is `#[repr(C)]` and layout-identical to
    // `SpecCubinBatchArgs` / `SpecDenseBatchArgs`.
    unsafe {
        let ok = ffi::inkwell_spec_cubin_dense_batchf_b(
            std::ptr::from_ref(args).cast(),
            std::ptr::null(),
            b_i,
            stream.raw(),
        );
        if ok == 0 {
            ffi::inkwell_spec_dense_gemv_batchf_b(
                std::ptr::from_ref(args).cast(),
                b_i,
                stream.raw(),
            );
        }
    }
    check(ctx)
}

/// Bit-exact batched multi-projection dense EXL3 GEMV with explicit per-proj
/// output row strides (0 = packed `n`). Returns `Ok(true)` if the NVCC strided
/// cubin launched directly, or `Ok(false)` when unavailable (caller should
/// fall back to [`dense_gemv_batchf_b`] + D2D scatter).
///
/// # Errors
/// Invalid batch or CUDA launch failure.
pub fn dense_gemv_batchf_b_strided(
    args: &DenseGemvBatchArgs,
    y_bstrides: &[i32; 8],
    bsz: usize,
    stream: &CudaStream,
) -> Result<bool> {
    let ctx = "spec_dense_gemv_batchf_b_strided";
    let b_i = check_b(ctx, bsz)?;
    if !(2..=SPEC_MAX_B).contains(&bsz) {
        return Err(invalid(ctx, "requires bsz in 2..=4"));
    }
    if args.total <= 0 || usize::try_from(args.total).unwrap_or(usize::MAX) > args.map.len() {
        return Err(invalid(ctx, "invalid total block count"));
    }
    // SAFETY: `DenseGemvBatchArgs` matches `SpecCubinBatchArgs` and
    // `y_bstrides` has 8 elements.
    let ok = unsafe {
        ffi::inkwell_spec_cubin_dense_batchf_b(
            std::ptr::from_ref(args).cast(),
            y_bstrides.as_ptr(),
            b_i,
            stream.raw(),
        )
    };
    check(ctx)?;
    Ok(ok != 0)
}

/// Bit-exact batched dual-row KA=4 unembed (`LoopCD` final + reference pairs)
/// across `B = 2..=4` tokens sharing one trellis pass.
///
/// # Errors
/// Invalid shape/rate or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn dense_gemv_sf_ch2_dual_ka4_b(
    trel: &DeviceSlice,
    xh_fin: &DeviceSlice,
    xh_ref: &DeviceSlice,
    svh: &DeviceSlice,
    y_fin: &DeviceSlice,
    y_ref: &DeviceSlice,
    k_in: usize,
    n_out: usize,
    rate: Rate,
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_dense_gemv_sf_ch2_dual_ka4_b";
    let b_i = check_b(ctx, bsz)?;
    if !(2..=SPEC_MAX_B).contains(&bsz) || rate.ka != 4 || rate.halfk {
        return Err(invalid(ctx, "requires bsz in 2..=4 and KA=4 halfk=0"));
    }
    let (tk, tn) = crate::exl3::proj_shape(k_in, n_out)?;
    // SAFETY: caller sizes xh/y for `bsz` rows of k_in/n_out.
    unsafe {
        let ok = ffi::inkwell_spec_cubin_dense_dual_ka4_b(
            trel.as_const_ptr().cast(),
            xh_fin.as_f32(),
            xh_ref.as_f32(),
            svh.as_const_ptr().cast(),
            y_fin.as_f32(),
            y_ref.as_f32(),
            tk,
            tn,
            b_i,
            stream.raw(),
        );
        if ok == 0 {
            ffi::inkwell_spec_dense_gemv_sf_ch2_dual_ka4_b(
                trel.as_const_ptr().cast(),
                xh_fin.as_f32(),
                xh_ref.as_f32(),
                svh.as_const_ptr().cast(),
                y_fin.as_f32(),
                y_ref.as_f32(),
                tk,
                tn,
                b_i,
                stream.raw(),
            );
        }
    }
    check(ctx)
}
