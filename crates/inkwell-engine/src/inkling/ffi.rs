use inkwell_cuda::sys;

unsafe extern "C" {
    pub(super) fn inkwell_rms2cat(
        rows: *const *const f32,
        pack: *mut f32,
        npairs2: i32,
        n: i32,
        stream: sys::cudaStream_t,
    );
    pub(super) fn inkwell_conv_post(
        x_in: *const f32,
        state: *mut f32,
        w: *const f32,
        res: *const f32,
        scale: f32,
        out: *mut f32,
        n: i32,
        stream: sys::cudaStream_t,
    );
    pub(super) fn inkwell_moe_gather2(
        ids: *const i32,
        rows_tab: *const u64,
        rows: *mut u64,
        rates_tab: *const u8,
        rates: *mut u8,
        mdescs: *mut u64,
        stream: sys::cudaStream_t,
    );
    pub(super) fn inkwell_exl3_dp_resolve(
        ids: *const i32,
        tag: *mut i32,
        cnt: *mut i32,
        map: *mut i32,
        miss: *mut i32,
        nslots: i32,
        slot_base: i32,
        key_base: i32,
        ring: i32,
        pctl: *mut i32,
        hm: *mut u64,
        stream: sys::cudaStream_t,
    );
    pub(super) fn inkwell_exl3_dp_fill(
        rtab: *const u64,
        ids: *const i32,
        mm: *const i32,
        tag: *mut i32,
        pctl: *mut i32,
        cache: *mut u8,
        region_off: u64,
        slot_stride: u64,
        bytes_tab: *const u64,
        fill_bytes: *mut u64,
        key_base: i32,
        slot_base: i32,
        parts: i32,
        ring: i32,
        stream: sys::cudaStream_t,
    );
    pub(super) fn inkwell_exl3_dp_stage(
        rtab: *const u64,
        ids: *const i32,
        mm: *const i32,
        rows: *mut u64,
        mdescs: *mut u64,
        cache: *mut u8,
        region_off: u64,
        slot_stride: u64,
        slot_base: i32,
        ring: i32,
        stream: sys::cudaStream_t,
    );
    pub(super) fn inkwell_inkling_moe_had_in(
        x: *const f32,
        xrstride: i64,
        suh_rows: *const u64,
        xh: *mut f32,
        k: i32,
        n_rows: i32,
        stream: sys::cudaStream_t,
    );
    pub(super) fn inkwell_inkling_moe_had_out(
        t: *const f32,
        svh_rows: *const u64,
        y: *mut f32,
        yrstride: i64,
        n: i32,
        nky: i32,
        n_rows: i32,
        stream: sys::cudaStream_t,
    );
    pub(super) fn inkwell_inkling_moe_had_out_zs(
        t: *const f32,
        svh_rows: *const u64,
        y: *mut f32,
        yrstride: i64,
        n: i32,
        nky: i32,
        zrows: i32,
        n_rows: i32,
        stream: sys::cudaStream_t,
    );
    pub(super) fn inkwell_inkling_moe_gemv_ch2_gu(
        mdescs: *const u64,
        ids: *const i32,
        xh: *const f32,
        gu: *mut f32,
        stream: sys::cudaStream_t,
    ) -> i32;
    pub(super) fn inkwell_inkling_moe_gemv_ch2_dn(
        mdescs: *const u64,
        ids: *const i32,
        hid: *const f32,
        dn: *mut f32,
        stream: sys::cudaStream_t,
    ) -> i32;
    pub(super) fn inkwell_moe_ch2_init() -> i32;
    pub(super) fn inkwell_aux_init() -> i32;
    pub(super) fn inkwell_inkling_moe_gemv(
        trel_rows: *const u64,
        xh: *const f32,
        t: *mut f32,
        tk: i32,
        tn: i32,
        rates: *const u8,
        nky: i32,
        n_rows: i32,
        np: i32,
        stream: sys::cudaStream_t,
    );
    pub(super) fn inkwell_inkling_moe_gemv_s(
        trel_rows: *const u64,
        xh: *const f32,
        t: *mut f32,
        tk: i32,
        tn: i32,
        rates: *const u8,
        nky: i32,
        n_rows: i32,
        stream: sys::cudaStream_t,
    );
}
