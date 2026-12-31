use super::{DenseGemvBatchArgs, GroupedGeom};

unsafe extern "C" {
    pub(super) fn inkwell_exl3_gemv_m1(
        trel: *const u32,
        xh: *const f32,
        t: *mut f32,
        tk: i32,
        tn: i32,
        ka: i32,
        halfk: i32,
        nky: i32,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_exl3_gemv_mb(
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
    );
    pub(super) fn inkwell_exl3_gemv_had(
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
    pub(super) fn inkwell_exl3_had_in_b(
        x: *const f32,
        suh: *const u16,
        xh: *mut f32,
        k: i32,
        m: i32,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_exl3_had_in_gated(
        a: *const f32,
        gate: *const f32,
        suh: *const u16,
        xh: *mut f32,
        k: i32,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_exl3_had_out_b(
        t: *const f32,
        svh: *const u16,
        y: *mut f32,
        n: i32,
        nky: i32,
        tstride: i32,
        m: i32,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_exl3_moe_stage(
        descs_g: *const u64,
        descs_u: *const u64,
        descs_d: *const u64,
        ids: *const i32,
        staging: *mut u8,
        sdescs_g: *mut u64,
        sdescs_u: *mut u64,
        sdescs_d: *mut u64,
        trel_tiles: i64,
        suh_b_gu: i32,
        svh_b_gu: i32,
        suh_b_d: i32,
        svh_b_d: i32,
        stage_proj: i64,
        nslots: i32,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_exl3_cache_resolve(
        ids: *const i32,
        tag: *mut i32,
        map: *mut i32,
        miss: *mut i32,
        cnt: *mut i32,
        nslots: i32,
        k: i32,
        ptag: *const i32,
        pready: *const i32,
        pf_hit: *mut i32,
        pnexp: *const i32,
        key_base: i32,
        force_direct: i32,
        hm: *mut i32,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_exl3_kslot_resolve(
        ids: *const i32,
        soff: *mut u64,
        tag: *mut i32,
        map: *mut i32,
        miss: *mut i32,
        cnt: *mut i32,
        nslots: i32,
        kmax: i32,
        gexp: *const i32,
        fl: *mut i32,
        ptag: *const i32,
        pready: *const i32,
        pf_hit: *mut i32,
        pnexp: *const i32,
        key_base: i32,
        force_direct: i32,
        hm: *mut i32,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_exl3_moe_ccopy(
        descs_g: *const u64,
        descs_u: *const u64,
        descs_d: *const u64,
        ids: *const i32,
        cache: *mut u8,
        map: *const i32,
        miss: *const i32,
        bank: *mut u8,
        slot_proj: i64,
        sdescs_g: *mut u64,
        sdescs_u: *mut u64,
        sdescs_d: *mut u64,
        mode: i32,
        pnexp: *const i32,
        soff: *const u64,
        trel_tiles: i64,
        suh_b_gu: i32,
        svh_b_gu: i32,
        suh_b_d: i32,
        svh_b_d: i32,
        blocks: i32,
        nparts: i32,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_exl3_situ_pair(
        gu: *const f32,
        sgu: *const f32,
        hid: *mut f32,
        situ_beta: f32,
        situ_lin_beta: f32,
        ncols: i64,
        nslots: i64,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_exl3_swiglu_pair(
        y: *mut f32,
        gu: *const f32,
        nslots: i64,
        ncols: i64,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_exl3_swiglu_split(
        y: *mut f32,
        gu: *const f32,
        un: i64,
        nslots: i64,
        ncols: i64,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_exl3_expert_wsum(
        dn: *const f32,
        w: *const f32,
        sd: *const f32,
        out: *mut f32,
        ncols: i64,
        nslots: i64,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_exl3_had_in_pf(
        x: *const f32,
        suh: *const u16,
        xh: *mut f32,
        m: i32,
        k: i32,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_exl3_had_out_pf(
        t: *const f32,
        svh: *const u16,
        y: *mut f32,
        m: i32,
        n: i32,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_exl3_pf_swiglu(
        gt: *const f32, ut: *const f32, gs: *const u16, us: *const u16, ds: *const u16,
        xh: *mut f32, rows: i32, stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_exl3_try_pf_fused(
        trel: *const u32, x: *const f32, up: *const f32, s0: *const u16,
        s1: *const u16, s2: *const u16, q: *mut i32, scales: *mut f32,
        t: *mut f32, m: i32, tk: i32, tn: i32, ka: i32, hk: i32,
        w: *mut u32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    pub(super) fn inkwell_exl3_try_gemm_pf_dp4a(
        trel: *const u32, x: *const f32, t: *mut f32, q: *mut i32, scales: *mut f32,
        m: i32, tk: i32, tn: i32, ka: i32, hk: i32, stream: crate::sys::cudaStream_t,
    ) -> i32;
    pub(super) fn inkwell_exl3_try_gemm_pf_q8(
        trel: *const u32, q: *const i32, scales: *const f32, t: *mut f32,
        m: i32, tk: i32, tn: i32, ka: i32, hk: i32, stream: crate::sys::cudaStream_t,
    ) -> i32;
    pub(super) fn inkwell_exl3_try_had_in_gemm_pf_dp4a(
        trel: *const u32, x: *const f32, suh: *const u16, t: *mut f32, q: *mut i32,
        scales: *mut f32, m: i32, tk: i32, tn: i32, ka: i32, hk: i32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    pub(super) fn inkwell_exl3_gemm_pf(
        trel: *const u32,
        xh: *const f32,
        t: *mut f32,
        m: i32,
        tk: i32,
        tn: i32,
        ka: i32,
        halfk: i32,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_dense_had_in_n(
        x: *const *const f32,
        suh: *const *const u16,
        xh: *const *mut f32,
        n: i32,
        k: i32,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_dense_gemv_sf_ch2(
        trel: *const u32,
        xh: *const f32,
        svh: *const u16,
        y: *mut f32,
        t: *mut f32,
        ctr: *mut i32,
        tk: i32,
        tn: i32,
        ka: i32,
        halfk: i32,
        nky: i32,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_dense_gemv_sf_ch2_dual_ka4(
        trel: *const u32,
        xh0: *const f32,
        xh1: *const f32,
        svh: *const u16,
        y0: *mut f32,
        y1: *mut f32,
        tk: i32,
        tn: i32,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_dense_gemv_batchf(args: *const DenseGemvBatchArgs, stream: crate::sys::cudaStream_t);
    pub(super) fn inkwell_dense_sgemv_tgt() -> i32;
    pub(super) fn inkwell_dense_sf_ch2_launch(
        trel: *const u32, xh: *const f32, svh: *const u16, y: *mut f32, t: *mut f32,
        ctr: *mut i32, tk: i32, tn: i32, ka: i32, halfk: i32, nky: i32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    pub(super) fn inkwell_dense_batchf_launch(args: *const DenseGemvBatchArgs, total: u32, stream: crate::sys::cudaStream_t) -> i32;
    pub(super) fn inkwell_exl3_grouped_supported() -> i32;
    pub(super) fn inkwell_exl3_grouped(x: *const f32, bank: *const u8, desc: *const i32,
        xh: *mut u8, gu: *mut f32, raw: *mut f32, dn: *mut f32,
        geom: *const GroupedGeom, tiles: i32, n_use: i32, rows: i32, stream: *mut core::ffi::c_void);
}
