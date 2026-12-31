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
    #[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
    pub(super) fn inkwell_exl3_dp_resolve_stage(
        ids: *const i32, rtab: *const u64, ttab: *const u8,
        rows: *mut u64, rates: *mut u8, mdescs: *mut u64,
        tag: *mut i32, cnt: *mut i32, mm: *mut i32, cache: *mut u8,
        region_off: u64, small_stride: u64, slot_stride: u64,
        n_small: i32, nslots: i32, slot_base: i32,
        key_base: i32, ring: i32, pctl: *mut i32, hm: *mut u64,
        bytes_tab: *const u64, stream: sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
    pub(super) fn inkwell_exl3_dp_fill(
        rtab: *const u64,
        ids: *const i32,
        mm: *const i32,
        tag: *mut i32,
        pctl: *mut i32,
        cache: *mut u8,
        region_off: u64,
        small_stride: u64,
        slot_stride: u64,
        n_small: i32,
        bytes_tab: *const u64,
        fill_bytes: *mut u64,
        key_base: i32,
        slot_base: i32,
        parts: i32,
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
    #[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
    pub(super) fn inkwell_inkling_moe_epilogue_gu_had_in(
        t: *const f32, svhg_rows: *const u64, svhu_rows: *const u64,
        suhd_rows: *const u64, xh: *mut f32, n: i32, nky: i32, zrows: i32,
        n_rows: i32, beta: f32, lin_beta: f32, stream: sys::cudaStream_t,
    );
    pub(super) fn inkwell_inkling_moe_had_out_wsum(
        t: *const f32, svh_rows: *const u64, w8: *const f32, out: *mut f32,
        n: i32, nky: i32, stream: sys::cudaStream_t,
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
    pub(super) fn inkwell_attn_v8_init() -> i32;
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
    #[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
    pub(super) fn inkwell_prefill_mix(
        bank: *const f32,
        cur: *const f32,
        bout: *const f32,
        slots: *const i32,
        nslots: i32,
        extra_kind: i32,
        q: *const f32,
        qcols: i32,
        out0: *mut f32,
        out1: *mut f32,
        out2: *mut f32,
        out3: *mut f32,
        out_tstride: i32,
        c: i32,
        embd: i32,
        scale: f32,
        stream: sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
    pub(super) fn inkwell_prefill_rmsnorm_mul(
        x0: *const f32,
        x1: *const f32,
        x2: *const f32,
        w0: *const f32,
        w1: *const f32,
        w2: *const f32,
        o0: *mut f32,
        o1: *mut f32,
        o2: *mut f32,
        rows_per_token: i32,
        c: i32,
        n: i32,
        eps: f32,
        stream: sys::cudaStream_t,
    );
    pub(super) fn inkwell_prefill_kv_sconv(
        wk: *const u8,
        wv: *const u8,
        xk: *const f32,
        xv: *const f32,
        dynkv: *mut f32,
        c: i32,
        nrows: i32,
        ncols2: i32,
        stream: sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
    pub(super) fn inkwell_pf_k8v4_pkv_mine(
        vproj: *const f32,
        dynkv: *const f32,
        vw: *const f32,
        state: *const f32,
        pkv_pat: *mut f32,
        pkv_npat: *mut i32,
        c: i32,
        conv_scale: f32,
        hd: i32,
        hkv: i32,
        stream: sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
    pub(super) fn inkwell_prefill_kv_conv(
        kproj: *const f32,
        vproj: *const f32,
        dynkv: *const f32,
        kw: *const f32,
        vw: *const f32,
        state: *mut f32,
        kdst: *mut u8,
        vdst: *mut u8,
        mdst: *mut std::ffi::c_void,
        cap: i32,
        pos0: i32,
        c: i32,
        wrap: i32,
        conv_scale: f32,
        qk_thr: f32,
        hd: i32,
        hkv: i32,
        hk_rot: i32,
        hv_rot: i32,
        pkv_pat: *const f32,
        pkv_idx: *mut u8,
        pkv_npat: *const i32,
        stream: sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
    pub(super) fn inkwell_prefill_qrbias(
        qproj: *mut f32,
        rproj: *const f32,
        in0: *const f32,
        q_clip: *const f32,
        r_clip: *const f32,
        sink_w: *const u8,
        rel_bias: *const u8,
        tau: *const f32,
        full: i32,
        bias: *mut f32,
        qk_thr: f32,
        rel_thr: f32,
        c: i32,
        stream: sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
    pub(super) fn inkwell_prefill_attn(
        k: *const u8,
        v: *const u8,
        meta: *const std::ffi::c_void,
        q: *const f32,
        bias: *const f32,
        out: *mut f32,
        c: i32,
        pos0: i32,
        nh: i32,
        n_kv_head: i32,
        kv_cap: i32,
        swa_win: i32,
        scale: f32,
        hk_rot: i32,
        hv_rot: i32,
        pkv_pat: *const f32,
        pkv_idx: *const u8,
        stream: sys::cudaStream_t,
    );
    pub(super) fn inkwell_prefill_had_in_gated(
        a: *const f32, gate: *const f32, suh: *const u8, xh: *mut f32,
        m: i32, k: i32, stream: sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
    pub(super) fn inkwell_prefill_had_in_gated_q8(
        a: *const f32, gate: *const f32, suh: *const u8, q: *mut i32, scales: *mut f32,
        m: i32, k: i32, stream: sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
    pub(super) fn inkwell_prefill_conv_post(
        x_in: *const f32,
        state: *mut f32,
        w: *const f32,
        res: *const f32,
        scale: f32,
        out: *mut f32,
        c: i32,
        n: i32,
        stream: sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
    pub(super) fn inkwell_prefill_ctrl_down(
        x0a: *const u8,
        x1a: *const u8,
        wa: *const u8,
        ga: *mut u8,
        x0b: *const u8,
        x1b: *const u8,
        wb: *const u8,
        gb: *mut u8,
        x0c: *const u8,
        x1c: *const u8,
        wc: *const u8,
        gc: *mut u8,
        x0_ts: i32,
        x1_ts: i32,
        gate_ts: i32,
        b: i32,
        c: i32,
        n: i32,
        eps: f32,
        stream: sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
    pub(super) fn inkwell_prefill_ctrl_gf(
        wga: *const u8,
        wfa: *const u8,
        ya: *const f32,
        cura: *const f32,
        msga: *const f32,
        dsta: *mut f32,
        wgb: *const u8,
        wfb: *const u8,
        yb: *const f32,
        curb: *const f32,
        msgb: *const f32,
        dstb: *mut f32,
        wgc: *const u8,
        wfc: *const u8,
        yc: *const f32,
        curc: *const f32,
        msgc: *const f32,
        dstc: *mut f32,
        cur_ts: i32,
        msg_ts: i32,
        y_ts: i32,
        dst_ts: i32,
        b: i32,
        c: i32,
        n: i32,
        stream: sys::cudaStream_t,
    );
    pub(super) fn inkwell_prefill_router_logits(
        w: *const u8,
        x: *const f32,
        logits: *mut f32,
        c: i32,
        nrows: i32,
        ncols2: i32,
        stream: sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
    pub(super) fn inkwell_prefill_router_topk(
        logits: *const f32,
        bias: *const f32,
        out: *mut f32,
        c: i32,
        nrows: i32,
        k: i32,
        wscale: f32,
        wfloor: f32,
        stream: sys::cudaStream_t,
    );
    pub(super) fn inkwell_prefill_gather(
        src: *const f32,
        pair_map: *const i32,
        dst: *mut f32,
        rows: i32,
        n: i32,
        stream: sys::cudaStream_t,
    );
    pub(super) fn inkwell_prefill_gather_u32(
        src_planes: *const u64,
        packed_idx: *const u32,
        dst: *mut f32,
        rows: i32,
        n: i32,
        stream: sys::cudaStream_t,
    );
    pub(super) fn inkwell_prefill_wsum(
        dn: *const f32,
        route: *const f32,
        out: *mut f32,
        c: i32,
        ncols: i32,
        stream: sys::cudaStream_t,
    );
    pub(super) fn inkwell_prefill_wsum_pairs(
        dn: *const f32,
        route: *const f32,
        pair_mask: *const u8,
        out: *mut f32,
        c: i32,
        ncols: i32,
        stream: sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
    pub(super) fn inkwell_prefill_scatter_wadd_slabs(
        dn: *const f32,
        slabs: *const u64,
        chunk_idx: *const i32,
        tok_idx: *const i32,
        weights: *const f32,
        m: i32,
        ncols: i32,
        stream: sys::cudaStream_t,
    );

    pub(super) fn inkwell_prefill_had_in_rows(
        x: *const f32,
        xh: *mut f32,
        suh_rows: *const u64,
        rows: i32,
        k: i32,
        stream: sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
    pub(super) fn inkwell_prefill_group_gemv(
        groups: *const u8,
        n_groups: i32,
        tk: i32,
        tn: i32,
        nc: i32,
        kk: i32,
        stream: sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
    pub(super) fn inkwell_prefill_epilogue_gu_had_in(
        tg: *const f32, tu: *const f32, xh: *mut f32,
        svhg_rows: *const u64, svhu_rows: *const u64, suhd_rows: *const u64,
        rows: i32, n: i32, beta: f32, lin_beta: f32, stream: sys::cudaStream_t,
    );
    pub(super) fn inkwell_prefill_had_out_scatter_rows(
        t: *const f32,
        svh_rows: *const u64,
        pair_map: *const i32,
        y: *mut f32,
        rows: i32,
        n: i32,
        stream: sys::cudaStream_t,
    );
}
