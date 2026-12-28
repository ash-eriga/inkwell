//! Row-table `MoE` prefill kernels (`inkling_prefill_rows.cu`).

use inkwell_cuda::sys;

unsafe extern "C" {
    pub(super) fn inkwell_prefill_rows_had_in_q8(
        x_rows: *const u64,
        suh_rows: *const u64,
        q: *mut i32,
        scales: *mut f32,
        rows: i32,
        k: i32,
        stream: sys::cudaStream_t,
    );
    pub(super) fn inkwell_prefill_tiles_q8(
        descs: *const u8,
        count: i32,
        tk: i32,
        tn: i32,
        bm: i32,
        ka: i32,
        stream: sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
    pub(super) fn inkwell_prefill_rows_epilogue_q8(
        tg: *const f32,
        tu: *const f32,
        svhg_rows: *const u64,
        svhu_rows: *const u64,
        suhd_rows: *const u64,
        q: *mut i32,
        scales: *mut f32,
        rows: i32,
        n: i32,
        beta: f32,
        lin_beta: f32,
        stream: sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
    pub(super) fn inkwell_prefill_rows_had_out_wsum(
        t: *const f32,
        svh_rows: *const u64,
        spans: *const u8,
        rows: *const i32,
        weights: *const f32,
        n_spans: i32,
        n: i32,
        stream: sys::cudaStream_t,
    );
}
