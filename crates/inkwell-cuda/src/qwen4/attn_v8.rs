//! PascalAttention v8 `nvcc` `sm_61` cubin wrappers and `dp4a` prefill launchers.
//!
//! Every v8 launcher is fail-closed: it returns `false` when the module is
//! unavailable, disabled (`INKWELL_NO_Q4_ATTN_V8=1`), or unable to allocate its
//! prepack workspace, so callers fall back to TASK-96 `clang++` kernels or exact
//! FP32 attention.

use std::sync::OnceLock;

use super::attention::{nvfp4_capacity, nvfp4_extent};
use super::{
    CudaStream, DeviceSlice, Error, HEAD_DIM, KV_NVFP4_CELL_BYTES, N_HEAD, N_HEAD_KV, Result,
    c_void, check, cudaStream_t, dim, inkwell_qwen4_attn_dp4a_fp16_rows,
    inkwell_qwen4_attn_dp4a_nvfp4_rows,
};

unsafe extern "C" {
    fn inkwell_q4_attn_v8_init() -> i32;
    fn inkwell_q4_attn_v8_release_stream(stream: cudaStream_t);
    fn inkwell_q4_attn_v8_dense_fp16(
        kv: *const c_void,
        q: *const f32,
        gate: *const f32,
        out: *mut f32,
        pos0: i32,
        dense: i32,
        slots: i32,
        stream: cudaStream_t,
    ) -> i32;
    fn inkwell_q4_attn_v8_dense_nvfp4(
        slab: *const c_void,
        q: *const f32,
        gate: *const f32,
        out: *mut f32,
        pos0: i32,
        dense: i32,
        slots: i32,
        stream: cudaStream_t,
    ) -> i32;
    fn inkwell_q4_attn_v8_decode_nvfp4(
        slab: *const c_void,
        slot_ids: *const i32,
        counts: *const i32,
        q: *const f32,
        gate: *const f32,
        out: *mut f32,
        partial: *mut f32,
        slots: i32,
        rows: i32,
        split_cap: i32,
        stream: cudaStream_t,
    ) -> i32;
    fn inkwell_q4_attn_v8_sparse_pm_nvfp4(
        slab: *const c_void,
        slot_ids: *const i32,
        counts: *const i32,
        q: *const f32,
        gate: *const f32,
        out: *mut f32,
        rows: i32,
        slots: i32,
        stream: cudaStream_t,
    ) -> i32;
}

/// Initialize the PascalAttention v8 cubin module once (idempotent).
#[must_use]
pub fn attn_v8_init() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        if inkwell_core::runtime_config::startup_var("INKWELL_NO_Q4_ATTN_V8")
            .is_ok_and(|v| !v.is_empty() && v != "0")
        {
            return false;
        }
        // SAFETY: loads the embedded cubin and resolves function handles.
        unsafe { inkwell_q4_attn_v8_init() == 1 }
    })
}

/// Release or retire any PascalAttention v8 prepack workspace owned by `stream`.
pub(crate) fn release_attn_v8_stream(stream: cudaStream_t) {
    // SAFETY: safe for any CUDA stream handle about to be destroyed; never
    // frees in-flight scratch before its recorded completion event signals.
    unsafe { inkwell_q4_attn_v8_release_stream(stream) };
}

/// Shared gate and dispatch for PascalAttention v8 dense Ring kernels.
///
/// # Safety
/// Caller must validate extents and 16-byte vector-load alignment for all buffers.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
unsafe fn try_launch_ring(
    nvfp4: bool,
    kv: *const c_void,
    q: *const f32,
    gate: *const f32,
    out: *mut f32,
    pos0: usize,
    dense: usize,
    p0: i32,
    dn: i32,
    slots: i32,
    stream: cudaStream_t,
) -> bool {
    if dense < 8 || pos0.saturating_add(dense) < 64 || !attn_v8_init() {
        return false;
    }
    // SAFETY: extents and vector-load alignment were validated by caller.
    unsafe {
        if nvfp4 {
            inkwell_q4_attn_v8_dense_nvfp4(kv, q, gate, out, p0, dn, slots, stream) == 1
        } else {
            inkwell_q4_attn_v8_dense_fp16(kv, q, gate, out, p0, dn, slots, stream) == 1
        }
    }
}

/// Launch the PascalAttention v8 dense NVFP4 Ring kernel directly without
/// falling back to the `clang++` kernel. Returns `Ok(true)` iff Ring launched.
///
/// # Errors
/// Invalid geometry, extents, alignment, or a CUDA launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn attn_v8_dense_nvfp4(
    slab: &DeviceSlice,
    slot_ids: &DeviceSlice,
    counts: &DeviceSlice,
    q: &DeviceSlice,
    gate: &DeviceSlice,
    out: &DeviceSlice,
    pos0: usize,
    rows: usize,
    stream: &CudaStream,
) -> Result<bool> {
    let ctx = "attn_v8_dense_nvfp4";
    let capacity = nvfp4_capacity(slab)?;
    dp4a_extents(slot_ids, counts, [q, gate, out], pos0, rows, rows, slab.len() / KV_NVFP4_CELL_BYTES)?;
    let (p0, dn) = (dim(ctx, "position", pos0)?, dim(ctx, "rows", rows)?);
    // SAFETY: extents and vector-load alignment were validated above.
    let launched = unsafe {
        try_launch_ring(
            true, slab.as_const_ptr().cast(), q.as_f32(), gate.as_f32(), out.as_f32(),
            pos0, rows, p0, dn, capacity, stream.raw(),
        )
    };
    check(ctx)?;
    Ok(launched)
}

/// Launch the PascalAttention v8 dense FP16 Ring kernel directly without
/// falling back to the `clang++` kernel. Returns `Ok(true)` iff Ring launched.
///
/// # Errors
/// Invalid geometry, extents, alignment, or a CUDA launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn attn_v8_dense_fp16(
    kv: &DeviceSlice,
    ids: &DeviceSlice,
    counts: &DeviceSlice,
    q: &DeviceSlice,
    gate: &DeviceSlice,
    out: &DeviceSlice,
    pos0: usize,
    rows: usize,
    stream: &CudaStream,
) -> Result<bool> {
    let ctx = "attn_v8_dense_fp16";
    let slots = kv.len() / (4 * N_HEAD_KV * HEAD_DIM);
    if !(kv.as_const_ptr() as usize).is_multiple_of(16) {
        return Err(Error::Invalid("misaligned FP16 KV cache".into()));
    }
    dp4a_extents(ids, counts, [q, gate, out], pos0, rows, rows, slots)?;
    let (p0, dn, sl) = (dim(ctx, "position", pos0)?, dim(ctx, "rows", rows)?, dim(ctx, "slots", slots)?);
    // SAFETY: extents and vector-load alignment were validated above.
    let launched = unsafe {
        try_launch_ring(
            false, kv.as_const_ptr().cast(), q.as_f32(), gate.as_f32(), out.as_f32(),
            pos0, rows, p0, dn, sl, stream.raw(),
        )
    };
    check(ctx)?;
    Ok(launched)
}

/// Shared gate and dispatch for PascalAttention v8 pool-major sparse NVFP4.
///
/// # Safety
/// Caller must validate extents and 16-byte vector-load alignment for all buffers.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
unsafe fn try_launch_sparse_pm(
    slab: *const c_void,
    slot_ids: *const i32,
    counts: *const i32,
    q: *const f32,
    gate: *const f32,
    out: *mut f32,
    rows: usize,
    nr: i32,
    slots: i32,
    stream: cudaStream_t,
) -> bool {
    if rows < 48 || !attn_v8_init() {
        return false;
    }
    // SAFETY: extents and vector-load alignment were validated by caller.
    unsafe {
        inkwell_q4_attn_v8_sparse_pm_nvfp4(
            slab, slot_ids, counts, q, gate, out, nr, slots, stream,
        ) == 1
    }
}

/// Launch the PascalAttention v8 pool-major sparse NVFP4 kernel directly
/// without falling back to the `clang++` kernel. Returns `Ok(true)` iff it launched.
///
/// # Errors
/// Invalid geometry, extents, alignment, or a CUDA launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn attn_v8_sparse_pm_nvfp4(
    slab: &DeviceSlice, slot_ids: &DeviceSlice, counts: &DeviceSlice,
    q: &DeviceSlice, gate: &DeviceSlice, out: &DeviceSlice,
    pos0: usize, rows: usize, stream: &CudaStream,
) -> Result<bool> {
    let ctx = "attn_v8_sparse_pm_nvfp4";
    let capacity = nvfp4_capacity(slab)?;
    dp4a_extents(slot_ids, counts, [q, gate, out], pos0, 0, rows, slab.len() / KV_NVFP4_CELL_BYTES)?;
    let nr = dim(ctx, "rows", rows)?;
    // SAFETY: extents and vector-load alignment were validated above.
    let ok = unsafe {
        try_launch_sparse_pm(
            slab.as_const_ptr().cast(), slot_ids.as_const_ptr().cast(),
            counts.as_const_ptr().cast(), q.as_f32(), gate.as_f32(),
            out.as_f32(), rows, nr, capacity, stream.raw(),
        )
    };
    check(ctx)?;
    Ok(ok)
}

/// Whether `INKWELL_Q4_ATTN_DP4A` is enabled (default `true`; `0` reverts to exact FP32).
pub(super) fn dp4a_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        inkwell_core::runtime_config::RuntimeConfig::global()
            .ok()
            .is_none_or(|cfg| cfg.qwen4().attn_dp4a)
    })
}

/// Whether `INKWELL_Q4_ATTN_SPARSE_PM=1` is enabled (default `false` until validated).
fn sparse_pm_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        inkwell_core::runtime_config::RuntimeConfig::global()
            .ok()
            .is_some_and(|cfg| cfg.qwen4().attn_sparse_pm)
    })
}

/// Launch the v8 2x2 Q+D Quad-Split NVFP4 decode/verify kernel + combine.
///
/// # Safety
/// Caller must validate extents and alignment for all buffers.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn decode_nvfp4(
    slab: *const c_void,
    slot_ids: *const i32,
    counts: *const i32,
    q: *const f32,
    gate: *const f32,
    out: *mut f32,
    partial: *mut f32,
    slots: i32,
    rows: i32,
    split_cap: i32,
    stream: &CudaStream,
) -> bool {
    if !attn_v8_init() {
        return false;
    }
    // SAFETY: validated by caller.
    unsafe {
        inkwell_q4_attn_v8_decode_nvfp4(
            slab, slot_ids, counts, q, gate, out, partial, slots, rows, split_cap, stream.raw(),
        ) == 1
    }
}

/// Row, position and plane checks shared by both int8 attention formats. The
/// kernels load ids, queries and gates (and store outputs) 16 bytes at a time.
fn dp4a_extents(
    ids: &DeviceSlice,
    counts: &DeviceSlice,
    planes: [&DeviceSlice; 3],
    pos0: usize,
    dense: usize,
    rows: usize,
    slots: usize,
) -> Result<()> {
    if !(1..=256).contains(&rows)
        || dense > rows
        || slots == 0
        || (dense > 0 && pos0.saturating_add(dense) > slots)
        || i32::try_from(pos0.saturating_add(rows)).is_err()
    {
        return Err(Error::Invalid("invalid int8 attention geometry".into()));
    }
    if !nvfp4_extent(ids, rows * 2056 * 4, 16)
        || !nvfp4_extent(counts, rows * 4, 4)
        || !planes
            .iter()
            .all(|x| nvfp4_extent(x, rows * N_HEAD * HEAD_DIM * 4, 16))
    {
        return Err(Error::Invalid(
            "invalid int8 attention extents or alignment".into(),
        ));
    }
    Ok(())
}

/// Int8 `dp4a` prefill attention over an NVFP4 slab, approximating
/// [`super::attn_online_nvfp4_rows`].
///
/// Rows `0..dense` with `dense >= 8 && pos0 + dense >= 64` use the PascalAttention
/// v8 2-slot KV Ring cubin (falling back to TASK-96 `clang++`); remaining sparse
/// rows use the `clang++` sparse kernel. Gate is already sigmoided.
///
/// # Errors
/// Invalid geometry, extents, alignment, or a CUDA launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn attn_dp4a_nvfp4_rows(
    slab: &DeviceSlice,
    slot_ids: &DeviceSlice,
    counts: &DeviceSlice,
    q: &DeviceSlice,
    gate: &DeviceSlice,
    out: &DeviceSlice,
    pos0: usize,
    dense: usize,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "attn_dp4a_nvfp4_rows";
    let capacity = nvfp4_capacity(slab)?;
    dp4a_extents(slot_ids, counts, [q, gate, out], pos0, dense, rows, slab.len() / KV_NVFP4_CELL_BYTES)?;
    let (p0, dn, nr) = (dim(ctx, "position", pos0)?, dim(ctx, "dense", dense)?, dim(ctx, "rows", rows)?);
    // SAFETY: extents and vector-load alignment were validated above.
    unsafe {
        if try_launch_ring(
            true, slab.as_const_ptr().cast(), q.as_f32(), gate.as_f32(), out.as_f32(),
            pos0, dense, p0, dn, capacity, stream.raw(),
        ) {
            if dense < rows {
                let (skip, id_skip) = (dense * N_HEAD * HEAD_DIM * 4, dense * 2056 * 4);
                let tail = rows - dense;
                let (tail_ids, tail_cnt) = (slot_ids.as_const_ptr().cast::<u8>().add(id_skip).cast(), counts.as_const_ptr().cast::<u8>().add(dense * 4).cast());
                let (tail_q, tail_g, tail_o) = (q.as_f32().cast::<u8>().add(skip).cast(), gate.as_f32().cast::<u8>().add(skip).cast(), out.as_f32().cast::<u8>().add(skip).cast());
                let tail_nr = dim(ctx, "tail rows", tail)?;
                if sparse_pm_enabled() && try_launch_sparse_pm(
                    slab.as_const_ptr().cast(), tail_ids, tail_cnt, tail_q, tail_g, tail_o, tail, tail_nr, capacity, stream.raw(),
                ) { return check(ctx); }
                inkwell_qwen4_attn_dp4a_nvfp4_rows(
                    slab.as_const_ptr().cast(), tail_ids, tail_cnt, tail_q, tail_g, tail_o,
                    dim(ctx, "tail position", pos0 + dense)?, 0, tail_nr, capacity, stream.raw(),
                );
            }
            return check(ctx);
        }
        if dense == 0 && sparse_pm_enabled() && try_launch_sparse_pm(
            slab.as_const_ptr().cast(), slot_ids.as_const_ptr().cast(), counts.as_const_ptr().cast(),
            q.as_f32(), gate.as_f32(), out.as_f32(), rows, nr, capacity, stream.raw(),
        ) { return check(ctx); }
        inkwell_qwen4_attn_dp4a_nvfp4_rows(
            slab.as_const_ptr().cast(), slot_ids.as_const_ptr().cast(), counts.as_const_ptr().cast(),
            q.as_f32(), gate.as_f32(), out.as_f32(), p0, dn, nr, capacity, stream.raw(),
        );
    }
    check(ctx)
}

/// TASK-96 `clang++` NVFP4 dp4a attention (bypasses the PascalAttention v8 Ring cubin).
///
/// # Errors
/// Invalid geometry, extents, alignment, or a CUDA launch failure.
#[doc(hidden)]
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn attn_dp4a_nvfp4_rows_clang(
    slab: &DeviceSlice, slot_ids: &DeviceSlice, counts: &DeviceSlice,
    q: &DeviceSlice, gate: &DeviceSlice, out: &DeviceSlice,
    pos0: usize, dense: usize, rows: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "attn_dp4a_nvfp4_rows_clang";
    let capacity = nvfp4_capacity(slab)?;
    dp4a_extents(slot_ids, counts, [q, gate, out], pos0, dense, rows, slab.len() / KV_NVFP4_CELL_BYTES)?;
    // SAFETY: extents and alignment were validated above.
    unsafe {
        inkwell_qwen4_attn_dp4a_nvfp4_rows(
            slab.as_const_ptr().cast(), slot_ids.as_const_ptr().cast(), counts.as_const_ptr().cast(),
            q.as_f32(), gate.as_f32(), out.as_f32(),
            dim(ctx, "position", pos0)?, dim(ctx, "dense", dense)?, dim(ctx, "rows", rows)?, capacity, stream.raw(),
        );
    }
    check(ctx)
}

/// Int8 `dp4a` prefill attention over the flat FP16 cache, approximating
/// [`super::attn_online_fp16_rows`].
///
/// Rows `0..dense` with `dense >= 8 && pos0 + dense >= 64` use the PascalAttention
/// v8 2-slot KV Ring cubin (falling back to TASK-96 `clang++`); remaining sparse
/// rows use the `clang++` sparse kernel. Gate is already sigmoided.
///
/// # Errors
/// Invalid geometry, extents, alignment, or a CUDA launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn attn_dp4a_fp16_rows(
    kv: &DeviceSlice, ids: &DeviceSlice, counts: &DeviceSlice,
    q: &DeviceSlice, gate: &DeviceSlice, out: &DeviceSlice,
    pos0: usize, dense: usize, rows: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "attn_dp4a_fp16_rows";
    let slots = kv.len() / (4 * N_HEAD_KV * HEAD_DIM);
    if !(kv.as_const_ptr() as usize).is_multiple_of(16) {
        return Err(Error::Invalid("misaligned FP16 KV cache".into()));
    }
    dp4a_extents(ids, counts, [q, gate, out], pos0, dense, rows, slots)?;
    let (p0, dn, nr, sl) = (dim(ctx, "position", pos0)?, dim(ctx, "dense", dense)?, dim(ctx, "rows", rows)?, dim(ctx, "slots", slots)?);
    // SAFETY: extents and vector-load alignment were validated above.
    unsafe {
        if try_launch_ring(
            false, kv.as_const_ptr().cast(), q.as_f32(), gate.as_f32(), out.as_f32(),
            pos0, dense, p0, dn, sl, stream.raw(),
        ) {
            if dense < rows {
                let (skip, id_skip) = (dense * N_HEAD * HEAD_DIM * 4, dense * 2056 * 4);
                inkwell_qwen4_attn_dp4a_fp16_rows(
                    kv.as_const_ptr().cast(), ids.as_const_ptr().cast::<u8>().add(id_skip).cast(),
                    counts.as_const_ptr().cast::<u8>().add(dense * 4).cast(), q.as_f32().cast::<u8>().add(skip).cast(),
                    gate.as_f32().cast::<u8>().add(skip).cast(), out.as_f32().cast::<u8>().add(skip).cast(),
                    dim(ctx, "tail position", pos0 + dense)?, 0, dim(ctx, "tail rows", rows - dense)?, sl, stream.raw(),
                );
            }
            return check(ctx);
        }
        inkwell_qwen4_attn_dp4a_fp16_rows(
            kv.as_const_ptr().cast(), ids.as_const_ptr().cast(), counts.as_const_ptr().cast(),
            q.as_f32(), gate.as_f32(), out.as_f32(), p0, dn, nr, sl, stream.raw(),
        );
    }
    check(ctx)
}

/// TASK-96 `clang++` FP16 dp4a attention (bypasses the PascalAttention v8 Ring cubin).
///
/// # Errors
/// Invalid geometry, extents, alignment, or a CUDA launch failure.
#[doc(hidden)]
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn attn_dp4a_fp16_rows_clang(
    kv: &DeviceSlice, ids: &DeviceSlice, counts: &DeviceSlice,
    q: &DeviceSlice, gate: &DeviceSlice, out: &DeviceSlice,
    pos0: usize, dense: usize, rows: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "attn_dp4a_fp16_rows_clang";
    let slots = kv.len() / (4 * N_HEAD_KV * HEAD_DIM);
    if !(kv.as_const_ptr() as usize).is_multiple_of(16) {
        return Err(Error::Invalid("misaligned FP16 KV cache".into()));
    }
    dp4a_extents(ids, counts, [q, gate, out], pos0, dense, rows, slots)?;
    // SAFETY: extents and alignment were validated above.
    unsafe {
        inkwell_qwen4_attn_dp4a_fp16_rows(
            kv.as_const_ptr().cast(), ids.as_const_ptr().cast(), counts.as_const_ptr().cast(),
            q.as_f32(), gate.as_f32(), out.as_f32(),
            dim(ctx, "position", pos0)?, dim(ctx, "dense", dense)?, dim(ctx, "rows", rows)?, dim(ctx, "slots", slots)?, stream.raw(),
        );
    }
    check(ctx)
}
