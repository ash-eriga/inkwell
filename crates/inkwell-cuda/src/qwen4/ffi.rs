use super::{c_void, cudaStream_t};

unsafe extern "C" {
    pub(super) fn inkwell_qwen4_conv1d_ring(
        state: *mut f32,
        x: *const f32,
        w: *const f32,
        out: *mut f32,
        channels: i32,
        k: i32,
        pos: u32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_conv1d_rows(
        state: *mut f32,
        x: *const f32,
        w: *const f32,
        out: *mut f32,
        channels: i32,
        k: i32,
        pos0: u32,
        rows: i32,
        x_pitch: i64,
        o_pitch: i64,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_conv_copy(dst: *mut f32, src: *const f32, n: i32, stream: cudaStream_t);
    pub(super) fn inkwell_qwen4_deltanet_gate(
        ba: *const f32,
        dt_bias: *const f32,
        a: *const f32,
        beta: *mut f32,
        gate: *mut f32,
        n: i32,
        rows: i32,
        ba_pitch: i64,
        g_pitch: i64,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_gated_rmsnorm(
        x: *const f32,
        z: *const f32,
        w: *const f32,
        out: *mut f32,
        n_heads: i32,
        dh: i32,
        rows: i32,
        eps: f32,
        z_off: i32,
        use_silu: i32,
        x_pitch: i64,
        z_pitch: i64,
        o_pitch: i64,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_deltanet_step(
        state: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        gate: *const f32,
        beta: *const f32,
        out: *mut f32,
        n_kh: i32,
        n_vh: i32,
        dk: i32,
        dv: i32,
        l2_eps: f32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_deltanet_step_pending(
        state: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        gate: *const f32,
        beta: *const f32,
        out: *mut f32,
        pending: *mut f32,
        n_kh: i32,
        n_vh: i32,
        dk: i32,
        dv: i32,
        l2_eps: f32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_deltanet_step_multi(
        state: *mut f32,
        ptrs: *const *const c_void,
        pending: *mut f32,
        pending_stride: i32,
        rows: i32,
        n_kh: i32,
        n_vh: i32,
        dk: i32,
        dv: i32,
        l2_eps: f32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_deltanet_step_multi_folded(
        state: *mut f32,
        ptrs: *const *const c_void,
        pending: *mut f32,
        pending_stride: i32,
        prev_pending: *const f32,
        prev_slots: i32,
        rows: i32,
        n_kh: i32,
        n_vh: i32,
        dk: i32,
        dv: i32,
        l2_eps: f32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_deltanet_step_multi5_folded(
        state: *mut f32,
        ptrs: *const *const c_void,
        pending: *mut f32,
        pending_stride: i32,
        prev_pending: *const f32,
        prev_slots: i32,
        n_kh: i32,
        n_vh: i32,
        dk: i32,
        dv: i32,
        l2_eps: f32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_deltanet_chunk(
        state: *mut f32, qkv: *const f32, bg: *const f32, out: *mut f32,
        rows: i32, n_kh: i32, n_vh: i32, eps: f32, stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_deltanet_fold(
        state: *mut f32,
        pending: *const f32,
        n_kh: i32,
        n_vh: i32,
        dk: i32,
        dv: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_deltanet_fold_layers(
        layers: *const super::delta::DnFoldLayer,
        n_layers: i32,
        pending_stride: i32,
        n_slots: i32,
        n_kh: i32,
        n_vh: i32,
        dk: i32,
        dv: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_attn_qk_prep(
        qfull: *const f32,
        qn: *const f32,
        kraw: *const f32,
        kn: *const f32,
        q: *mut f32,
        k: *mut f32,
        gate_sig: *mut f32,
        freq: *const f64,
        pos: i64,
        n_qh: i32,
        n_kvh: i32,
        dh: i32,
        n_rot: i32,
        eps: f32,
        fp32: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_attn_qk_prep_rows(
        qfull: *const f32,
        qn: *const f32,
        kraw: *const f32,
        kn: *const f32,
        q: *mut f32,
        k: *mut f32,
        gate_sig: *mut f32,
        freq: *const f64,
        pos0: i64,
        rows: i32,
        n_qh: i32,
        n_kvh: i32,
        dh: i32,
        n_rot: i32,
        eps: f32,
        q_full_pitch: i64,
        k_raw_pitch: i64,
        q_pitch: i64,
        k_pitch: i64,
        g_pitch: i64,
        fp32: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_kv_pack_nvfp4(k: *const f32, v: *const f32, dst: *mut u8, rows: i32, stream: *mut core::ffi::c_void);
    pub(super) fn inkwell_qwen4_nvfp4_scale_parity(mismatches: *mut f32, stream: *mut core::ffi::c_void);
    pub(super) fn inkwell_qwen4_kv_scatter_nvfp4(src: *const u8, slots: *const i32, slab: *mut u8, entrants: i32, capacity: i32, stream: *mut core::ffi::c_void);
    pub(super) fn inkwell_qwen4_attn_nvfp4_rows(slab: *const u8, ids: *const i32, counts: *const i32, q: *const f32, gate: *const f32, out: *mut f32, partial: *mut f32, slots: i32, rows: i32, split_cap: i32, stream: *mut core::ffi::c_void);
    pub(super) fn inkwell_qwen4_attn_online_nvfp4_rows(slab: *const u8, ids: *const i32, counts: *const i32, q: *const f32, gate: *const f32, out: *mut f32, slots: i32, rows: i32, stream: *mut core::ffi::c_void);
    pub(super) fn inkwell_qwen4_attn_online_nvfp4_rows_dense(slab: *const u8, ids: *const i32, counts: *const i32, q: *const f32, gate: *const f32, out: *mut f32, slots: i32, rows: i32, stream: *mut core::ffi::c_void);
    pub(super) fn inkwell_qwen4_attn_dp4a_nvfp4_rows(
        slab: *const c_void, ids: *const i32, counts: *const i32, q: *const f32,
        gate: *const f32, out: *mut f32, pos0: i32, dense: i32, rows: i32,
        slots: i32, stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_attn_dp4a_fp16_rows(
        kv: *const c_void, ids: *const i32, counts: *const i32, q: *const f32,
        gate: *const f32, out: *mut f32, pos0: i32, dense: i32, rows: i32,
        slots: i32, stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_attn_online_fp16_rows(
        kv: *const c_void, ids: *const i32, counts: *const i32, q: *const f32,
        gate: *const f32, out: *mut f32, pos0: i32, rows: i32,
        heads: i32, kv_heads: i32, scale: f32, pingpong: i32, stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_attn_fp16_rows(
        kv: *const std::ffi::c_void, ids: *const i32, counts: *const i32, q: *const f32,
        gate: *const f32, out: *mut f32, partial: *mut f32, pos0: i32, rows: i32,
        heads: i32, kv_heads: i32, split_cap: i32, scale: f32, stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_attn_fp16(
        kv: *const c_void,
        block_table: *const i32,
        page_tokens: i32,
        ids: *const i32,
        n_ids: i32,
        n_kv: i32,
        q: *const f32,
        gate: *const f32,
        out: *mut f32,
        n_qh: i32,
        n_kvh: i32,
        dh: i32,
        scale: f32,
        scratch: *mut f32,
        scratch_bytes: i64,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_attn_paged_q8(
        kv: *const c_void,
        block_table: *const i32,
        page_tokens: i32,
        ids: *const i32,
        n_ids: i32,
        n_kv: i32,
        q: *const f32,
        gate: *const f32,
        out: *mut f32,
        n_qh: i32,
        n_kvh: i32,
        dh: i32,
        scale: f32,
        scratch: *mut f32,
        scratch_bytes: i64,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_attn_online_rows(
        q: *const f32,
        kc: *const f32,
        vc: *const f32,
        gate: *const f32,
        out: *mut f32,
        ids: *const i32,
        ids_stride: i32,
        n_ids_per_row: *const i32,
        rows: i32,
        pos0: i32,
        n_kv: i32,
        n_kh: i32,
        n_qh: i32,
        dh: i32,
        scale: f32,
        q_pitch: i64,
        kv_pitch: i64,
        g_pitch: i64,
        o_pitch: i64,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_qsa_rows(
        idx: *const std::ffi::c_void, q: *const f32, pools: *const i32,
        scores: *mut f32, top: *mut i32, rows: i32, stride: i32,
        scale: f32, stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_qsa_indexer_prep(
        idx: *mut f32, qn: *const f32, kn: *const f32, q: *mut f32,
        acc: *mut f32, qsa: *mut c_void, rows: i32, carry: i32, fp32: i32, stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_qsa_indexer_prep_snaps(
        idx: *mut f32, qn: *const f32, kn: *const f32, q: *mut f32,
        acc: *mut f32, qsa: *mut c_void, snap_ptrs: *const *mut f32,
        rows: i32, carry: i32, fp32: i32, stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_qsa_rows_metadata(
        pools: *mut i32, ends: *mut i32, end0: i32, rows: i32, stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_qsa_expand_rows(
        top: *const i32, pools: *const i32, ends: *const i32, ids: *mut i32,
        counts: *mut i32, rows: i32, stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_qsa_score_q8(
        idx: *const c_void,
        q: *const f32,
        score: *mut f32,
        n_pool: i32,
        scale: f32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_qsa_topk(
        scores: *const f32,
        n_pool: i32,
        n_top: i32,
        out: *mut i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_qsa_scatter(
        dst: *mut c_void,
        src: *const c_void,
        slots: *const i32,
        n: i32,
        cell_bytes: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_hc_pre(
        xn: *const f32,
        gate: *const f32,
        mixed: *mut f32,
        rows: i32,
        n: i32,
        hc: i32,
        inv_hc: f32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_hc_pre_act(
        x: *mut f32,
        rows: i32,
        stride: i32,
        n: i32,
        inv_hc: f32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_hc_post(
        res: *mut f32,
        block: *const f32,
        inject: *const f32,
        rows: i32,
        n: i32,
        hc: i32,
        inv_hc: f32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_hc_post_w(
        res: *mut f32,
        block: *const f32,
        w: *const f32,
        rows: i32,
        n: i32,
        hc: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_grouped_norm(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        rows: i32,
        streams: i32,
        n: i32,
        eps: f32,
        par: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_ple_norm_gate(
        res: *const f32,
        key: *const f32,
        val: *const f32,
        gk: *const f32,
        gq: *const f32,
        gated: *mut f32,
        qnorm: *mut f32,
        eps: f32,
        scale: f32,
        rows: i32,
        n: i32,
        hc: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_ple_normed(
        gated: *const f32,
        gc: *const f32,
        normed: *mut f32,
        eps: f32,
        rows: i32,
        n: i32,
        hc: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_ple_conv(
        normed: *const f32,
        convw: *const f32,
        hist0: *const f32,
        conv_out: *mut f32,
        hist_out: *mut f32,
        rows: i32,
        channels: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_ple_res_add(
        gated: *const f32,
        conv_out: *const f32,
        res: *mut f32,
        total: i32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_moe_route(
        logits: *const f32,
        ids: *mut i32,
        weights: *mut f32,
        n_experts: i32,
        n_use: i32,
        rows: i32,
        sigmoid_gate: i32,
        prob_out: *mut f32,
        stream: cudaStream_t,
    );
    pub(super) fn inkwell_qwen4_moe_scatter(
        dst: *mut f32, src: *const f32, pairs: *const i32, rows: i32, ncols: i32,
        stream: cudaStream_t,
    );
}
