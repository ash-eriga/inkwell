//! Launch table for the Qwen4 nvcc module (`cubin/exl3_q4_cubin.cu`): the
//! hot decode/prefill kernels compiled by nvcc, loaded through the driver
//! API. Same fail-closed contract as the Inkling aux module — every
//! launcher returns `false` when the module is unavailable and the caller
//! falls back to the runtime-linked clang kernel. The module copies share
//! one source with the clang TUs (the `kernels/exl3/*_k.cuh` headers) and
//! are built without `--use_fast_math`, so the exact-arithmetic contract
//! holds on both paths.

use crate::stream::CudaStream;

unsafe extern "C" {
    fn inkwell_q4c_init() -> i32;
    fn inkwell_q4c_gemv_m1(
        trel: *const u32,
        xh: *const f32,
        t: *mut f32,
        tk: i32,
        tn: i32,
        ka: i32,
        halfk: i32,
        nky: i32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    fn inkwell_q4c_gemv_mb(
        trel: *const u32,
        xh: *const f32,
        t: *mut f32,
        nm: i32,
        tk: i32,
        tn: i32,
        ka: i32,
        halfk: i32,
        nky: i32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    fn inkwell_q4c_gemv_had(
        trel: *const u32,
        xh: *const f32,
        svh: *const u16,
        y: *mut f32,
        nm: i32,
        tk: i32,
        tn: i32,
        ka: i32,
        halfk: i32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn inkwell_q4c_moe_gu(
        bank: *const u8,
        slot_bytes: i64,
        item_slot: *const i32,
        item_pairs: *const i32,
        item_np: *const i32,
        seg: *const i32,
        np: i32,
        x: *const f32,
        gu: *mut f32,
        xh: *mut f32,
        n_items: i32,
        rows: i32,
        n_use: i32,
        k: i32,
        n: i32,
        ka: i32,
        halfk: i32,
        ogt: i64,
        ogs: i64,
        ogv: i64,
        out: i64,
        ous: i64,
        ouv: i64,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn inkwell_q4c_moe_dn(
        bank: *const u8,
        slot_bytes: i64,
        item_slot: *const i32,
        item_pairs: *const i32,
        item_np: *const i32,
        seg: *const i32,
        np: i32,
        act: *const f32,
        dn: *mut f32,
        n_items: i32,
        rows: i32,
        n_use: i32,
        k: i32,
        n: i32,
        ka: i32,
        halfk: i32,
        ot: i64,
        os: i64,
        ov: i64,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    fn inkwell_q4c_hc_down_m(
        w: *const u16,
        x: *const f32,
        y: *mut f32,
        m: i32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    fn inkwell_q4c_hc_up_pre_m(
        w: *const u16,
        lo: *const f32,
        xn: *const f32,
        mixed: *mut f32,
        m: i32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    fn inkwell_q4c_gemv_f16_b(
        w: *const u16,
        x: *const f32,
        y: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    fn inkwell_q4c_had_in_pf(
        x: *const f32,
        suh: *const u16,
        xh: *mut f32,
        m: i32,
        k: i32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    fn inkwell_q4c_had_out_pf(
        t: *const f32,
        svh: *const u16,
        y: *mut f32,
        m: i32,
        n: i32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    fn inkwell_q4c_gemm_pf(
        trel: *const u32,
        xh: *const f32,
        t: *mut f32,
        m: i32,
        tk: i32,
        tn: i32,
        ka: i32,
        halfk: i32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
}

/// Load the module (once, after the CUDA context exists; the engine calls
/// this at construction). Idempotent; returns whether it is enabled.
#[must_use]
pub fn init() -> bool {
    // SAFETY: the entry point only loads the embedded module and reads
    // function handles; no Rust state is touched.
    unsafe { inkwell_q4c_init() == 1 }
}

/// M=1 decode GEMV through the module.
///
/// # Safety
/// All pointers must be live device buffers sized for the caller-validated
/// shape (`tk`/`tn`/`nky`), as [`crate::exl3::gemv_m1`] checks.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub unsafe fn gemv_m1(
    trel: *const u32,
    xh: *const f32,
    t: *mut f32,
    tk: i32,
    tn: i32,
    ka: i32,
    halfk: i32,
    nky: i32,
    stream: &CudaStream,
) -> bool {
    // SAFETY: live device buffers sized by the caller's validated shape.
    unsafe {
        inkwell_q4c_gemv_m1(trel, xh, t, tk, tn, ka, halfk, nky, stream.raw()) == 1
    }
}

/// Batched verify GEMV (`nm` in 2..=4) through the module.
///
/// # Safety
/// All pointers must be live device buffers sized for the caller-validated
/// shape, as [`crate::exl3::gemv_batched`] checks.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemv_mb(
    trel: *const u32,
    xh: *const f32,
    t: *mut f32,
    nm: i32,
    tk: i32,
    tn: i32,
    ka: i32,
    halfk: i32,
    nky: i32,
    stream: &CudaStream,
) -> bool {
    // SAFETY: live device buffers sized by the caller's validated shape.
    unsafe {
        inkwell_q4c_gemv_mb(trel, xh, t, nm, tk, tn, ka, halfk, nky, stream.raw()) == 1
    }
}

/// Fused decode GEMV + 128-point output Hadamard (`nky == 1`, `nm` in `1..=5`)
/// through the module.
///
/// # Safety
/// All pointers must be live device buffers sized for the caller-validated
/// shape (`trel`, `xh`, `svh`, `y`), as [`crate::exl3::gemv_fused_had`] checks.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub unsafe fn gemv_had(
    trel: *const u32,
    xh: *const f32,
    svh: *const u16,
    y: *mut f32,
    nm: i32,
    tk: i32,
    tn: i32,
    ka: i32,
    halfk: i32,
    stream: &CudaStream,
) -> bool {
    // SAFETY: live device buffers sized by the caller's validated shape.
    unsafe {
        inkwell_q4c_gemv_had(trel, xh, svh, y, nm, tk, tn, ka, halfk, stream.raw()) == 1
    }
}

/// Fused routed-expert gate/up chain through the module.
///
/// # Safety
/// All pointers must be live device buffers laid out per the pager slot
/// contract, as [`crate::qwen4::moe_gate_up`] checks.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub unsafe fn moe_gu(
    bank: *const u8,
    slot_bytes: i64,
    item_slot: *const i32,
    item_pairs: *const i32,
    item_np: *const i32,
    seg: *const i32,
    np: i32,
    x: *const f32,
    gu: *mut f32,
    xh: *mut f32,
    n_items: i32,
    rows: i32,
    n_use: i32,
    k: i32,
    n: i32,
    ka: i32,
    halfk: i32,
    offs: [i64; 6],
    stream: &CudaStream,
) -> bool {
    // SAFETY: live device buffers laid out per the pager slot contract.
    unsafe {
        inkwell_q4c_moe_gu(
            bank, slot_bytes, item_slot, item_pairs, item_np, seg, np, x, gu, xh,
            n_items, rows, n_use, k, n, ka, halfk, offs[0], offs[1], offs[2],
            offs[3], offs[4], offs[5], stream.raw(),
        ) == 1
    }
}

/// Fused routed-expert down chain through the module.
///
/// # Safety
/// All pointers must be live device buffers laid out per the pager slot
/// contract, as [`crate::qwen4::moe_down`] checks.
#[allow(clippy::too_many_arguments)]
pub unsafe fn moe_dn(
    bank: *const u8,
    slot_bytes: i64,
    item_slot: *const i32,
    item_pairs: *const i32,
    item_np: *const i32,
    seg: *const i32,
    np: i32,
    act: *const f32,
    dn: *mut f32,
    n_items: i32,
    rows: i32,
    n_use: i32,
    k: i32,
    n: i32,
    ka: i32,
    halfk: i32,
    offs: [i64; 3],
    stream: &CudaStream,
) -> bool {
    // SAFETY: live device buffers laid out per the pager slot contract.
    unsafe {
        inkwell_q4c_moe_dn(
            bank, slot_bytes, item_slot, item_pairs, item_np, seg, np, act, dn,
            n_items, rows, n_use, k, n, ka, halfk, offs[0], offs[1], offs[2],
            stream.raw(),
        ) == 1
    }
}

/// Fused HC down projection + SiLU(`x * 0.25`) for `m` in `1..=5`.
///
/// # Safety
/// `w`/`x`/`y` must be live, 16-byte-aligned device buffers of `256*8192*2`,
/// `m*8192*4`, and `m*256*4` bytes.
pub unsafe fn hc_down_m(
    w: *const u16,
    x: *const f32,
    y: *mut f32,
    m: i32,
    stream: &CudaStream,
) -> bool {
    // SAFETY: caller validates extents and alignment.
    unsafe { inkwell_q4c_hc_down_m(w, x, y, m, stream.raw()) == 1 }
}

/// Fused HC up projection + gate + mix for `m` in `1..=5`.
///
/// # Safety
/// `w`/`lo`/`xn`/`mixed` must be live, aligned device buffers sized for
/// `[8192, 256]`, `[m, 256]`, `[m, 8192]`, and `[m, 2048]`.
pub unsafe fn hc_up_pre_m(
    w: *const u16,
    lo: *const f32,
    xn: *const f32,
    mixed: *mut f32,
    m: i32,
    stream: &CudaStream,
) -> bool {
    // SAFETY: caller validates extents and alignment.
    unsafe { inkwell_q4c_hc_up_pre_m(w, lo, xn, mixed, m, stream.raw()) == 1 }
}

/// Batched hc f16 GEMV through the module.
///
/// # Safety
/// `w`/`x`/`y` must be live device buffers of n*k*2 / m*k / m*n elements.
#[allow(clippy::many_single_char_names, reason = "m/n/k are the GEMV's own dimension names")]
pub unsafe fn gemv_f16_b(
    w: *const u16,
    x: *const f32,
    y: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    stream: &CudaStream,
) -> bool {
    // SAFETY: live device buffers sized m*k / n*k*2 / m*n by the caller.
    static TILED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if m >= 16
        && ((k == 32 && n >= 16)
            || (n >= 128 && k >= 64)
            || matches!((n, k), (64 | 1, 2048) | (4, 8192)))
        && *TILED.get_or_init(|| inkwell_core::runtime_config::startup_var_os("INKWELL_Q4_HC_F16_GEMM").is_none_or(|v| v != "0"))
    {
        return false;
    }
    unsafe { inkwell_q4c_gemv_f16_b(w, x, y, m, n, k, stream.raw()) == 1 }
}

/// Prefill input Hadamard through the module.
///
/// # Safety
/// `x`/`suh`/`xh` must be live device buffers of m*k / k / m*k elements.
pub unsafe fn had_in_pf(
    x: *const f32,
    suh: *const u16,
    xh: *mut f32,
    m: i32,
    k: i32,
    stream: &CudaStream,
) -> bool {
    // SAFETY: live device buffers of m*k / k elements.
    unsafe { inkwell_q4c_had_in_pf(x, suh, xh, m, k, stream.raw()) == 1 }
}

/// Prefill output Hadamard through the module.
///
/// # Safety
/// `t`/`svh`/`y` must be live device buffers of m*n / n / m*n elements.
pub unsafe fn had_out_pf(
    t: *const f32,
    svh: *const u16,
    y: *mut f32,
    m: i32,
    n: i32,
    stream: &CudaStream,
) -> bool {
    // SAFETY: live device buffers of m*n elements.
    unsafe { inkwell_q4c_had_out_pf(t, svh, y, m, n, stream.raw()) == 1 }
}

/// Prefill tiled GEMM through the module.
///
/// # Safety
/// All pointers must be live device buffers sized for the caller-validated
/// shape, as [`crate::exl3::gemm_pf`] checks.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
#[allow(clippy::many_single_char_names, reason = "t/m/k/n are the GEMM's own dimension names")]
pub unsafe fn gemm_pf(
    trel: *const u32,
    xh: *const f32,
    t: *mut f32,
    m: i32,
    tk: i32,
    tn: i32,
    ka: i32,
    halfk: i32,
    stream: &CudaStream,
) -> bool {
    // SAFETY: live device buffers sized for the validated shape.
    unsafe { inkwell_q4c_gemm_pf(trel, xh, t, m, tk, tn, ka, halfk, stream.raw()) == 1 }
}
