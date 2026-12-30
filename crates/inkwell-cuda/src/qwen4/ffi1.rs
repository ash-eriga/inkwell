use super::{c_void, cudaStream_t};

unsafe extern "C" {
    pub(super) fn inkwell_qwen4_moe_gather(
        dst: *mut f32,
        src: *const f32,
        ids: *const i32,
        n_rows: i32,
        ncols: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_moe_combine(
        dn: *const f32,
        w: *const f32,
        shared: *const f32,
        out: *mut f32,
        ncols: i32,
        n_slots: i32,
        rows: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_q4_moe_gate_up(
        bank: *const c_void,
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
        off_gt: i64,
        off_gs: i64,
        off_gv: i64,
        off_ut: i64,
        off_us: i64,
        off_uv: i64,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_q4_moe_down(
        bank: *const c_void,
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
        off_t: i64,
        off_suh: i64,
        off_svh: i64,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_q4_dp_route(
        ids: *const i32,
        tag: *const i32,
        cnt: *const i32,
        pctl: *const i32,
        islot: *const i32,
        ipairs: *const i32,
        inp: *const i32,
        iexp: *const i32,
        imiss: *const i32,
        seg: *const i32,
        d: i32,
        n_use: i32,
        nslots: i32,
        slot_base: i32,
        key_base: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_q4_dp_fill(
        blob_tab: *const u64,
        iexp: *const i32,
        imiss: *const i32,
        inp: *const i32,
        islot: *const i32,
        tag: *const i32,
        pctl: *const i32,
        bank: *const c_void,
        slot_bytes: i64,
        key_base: i32,
        parts: i32,
        d: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_q4_mtp_route(
        ids: *const i32,
        islot: *mut i32,
        ipairs: *mut i32,
        inp: *mut i32,
        seg: *mut i32,
        n_use: i32,
        pair_stride: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_dfly2_rmsnorm_f16g(
        x: *const f32,
        gamma: *const f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        eps: f32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_dfly2_add_inplace(
        dst: *mut f32,
        src: *const f32,
        n: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_dfly2_add3(
        out: *mut f32,
        a: *const f32,
        b: *const f32,
        c: *const f32,
        n: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_dfly2_mtp_slot0(
        emb: *const f32,
        fused: *const f32,
        gate: *const f32,
        mask: *const f32,
        x: *mut f32,
        n: i32,
        slots: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_dfly2_norm_rope(
        x: *const f32,
        gamma: *const f32,
        freq: *const f64,
        y: *mut f32,
        rows: i32,
        heads: i32,
        dh: i32,
        n_rot: i32,
        pos0: i64,
        eps: f32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_dfly2_conf_sigmoid(
        x: *const f32,
        w: *const f32,
        b: *const f32,
        n: i32,
        out_prob: *mut f32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_dfly2_capture_fp16(
        src: *const core::ffi::c_void,
        ids: *const i32,
        dst: *mut core::ffi::c_void,
        n_ids: i32,
        src_cells: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_dfly2_capture_nvfp4(
        src: *const core::ffi::c_void,
        ids: *const i32,
        dst: *mut core::ffi::c_void,
        n_ids: i32,
        src_cells: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_dfly2_gather_nvfp4(
        src: *const core::ffi::c_void,
        ids: *const i32,
        dst: *mut core::ffi::c_void,
        n_ids: i32,
        src_slots: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_dfly2_dequant_nvfp4_compact(
        src: *const core::ffi::c_void,
        dst: *mut core::ffi::c_void,
        n_ids: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_dfly2_split_qgate(
        qraw: *const f32,
        q: *mut f32,
        gate: *mut f32,
        rows: i32,
        heads: i32,
        dh: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_dfly2_sigmoid(x: *mut f32, n: i32, stream: cudaStream_t);
    pub(super) fn inkwell_dfly2_cat2(
        out: *mut f32,
        a: *const f32,
        b: *const f32,
        n: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_dfly2_attn_batch(
        kv: *const core::ffi::c_void,
        q: *const f32,
        total: i32,
        partial: *mut f32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_dfly2_attn_combine(
        partial: *const f32,
        gate: *const f32,
        out: *mut f32,
        rows: i32,
        stream: cudaStream_t,
    );
}
