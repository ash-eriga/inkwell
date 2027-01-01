//! Raw C FFI declarations for the speculative verifier and DSpark MTP
//! kernels (`inkling_spec.cu`, `exl3_aux_cubin.cu`, `exl3_spec_cubin.cu`).

unsafe extern "C" {
    pub(super) fn inkwell_mix_b_launch(
        rowptr: *const *const f32, q: *const f32, out: *mut f32,
        embd: i32, rows: i32, qcols: i32, bsz: i32, scale: f32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    pub(super) fn inkwell_mix_b_dev_launch(
        rows_dev: *const *const f32, nrows_dev: *const i32,
        q: *const f32, out: *mut f32,
        embd: i32, qcols: i32, bsz: i32, scale: f32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    pub(super) fn inkwell_spec_mix_ptrs_b_dev_fallback(
        rows_dev: *const *const f32, nrows_dev: *const i32,
        q: *const f32, out: *mut f32,
        embd: i32, qcols: i32, bsz: i32, scale: f32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_dense_gemv_sf_ch2_b(
        trel: *const u32, xh: *const f32, svh: *const u16,
        y: *mut f32, t: *mut f32, ctr: *mut i32,
        tk: i32, tn: i32, ka: i32, halfk: i32, nky: i32, bsz: i32,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_spec_dense_gemv_batchf_b(
        args: *const core::ffi::c_void, bsz: i32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_dense_gemv_sf_ch2_dual_ka4_b(
        trel: *const u32, xh_fin: *const f32, xh_ref: *const f32,
        svh: *const u16, y_fin: *mut f32, y_ref: *mut f32,
        tk: i32, tn: i32, bsz: i32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_moe_ragged_build(
        ids: *const i32, bsz: i32,
        rtab: *const u64, ttab: *const u8,
        d_n_union: *mut i32, u_ids: *mut i32, u_off: *mut i32,
        u_tok: *mut i32, u_slot: *mut i32, u_of_c: *mut i32,
        bs_to_c: *mut i32, bs_to_u: *mut i32,
        d_m_cnt: *mut i32, u_m_list: *mut i32,
        u_rows: *mut u64, u_rates: *mut u8,
        tag: *mut i32, cnt: *mut i32, mm_u: *mut i32, cache: *mut u8,
        region_off: u64, small_stride: u64, slot_stride: u64,
        n_small: i32, nslots: i32, slot_base: i32, key_base: i32, ring: i32,
        max_u: i32, pctl: *mut i32, hm: *mut u64, bytes_tab: *const u64,
        miss_lo: u64, miss_hi: u64,
        d_hit_cnt: *mut i32, u_hit_list: *mut i32,
        d_miss_cnt: *mut i32, u_miss_list: *mut i32, u_is_miss: *mut u8,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_moe_ragged_dp_fill(
        rtab: *const u64, d_n_union: *const i32,
        u_ids: *const i32, mm_u: *const i32,
        tag: *mut i32, pctl: *mut i32, cache: *mut u8,
        region_off: u64, small_stride: u64, slot_stride: u64, n_small: i32,
        bytes_tab: *const u64, fill_bytes: *mut u64,
        key_base: i32, slot_base: i32, parts: i32, ring: i32, max_u: i32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_moe_ragged_had_in(
        fcur_n: *const f32, u_tok: *const i32, u_of_c: *const i32,
        u_rows: *const u64, xh_g: *mut f32, xh_u: *mut f32,
        k: i32, bsz: i32, stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_moe_ragged_had_in_range(
        fcur_n: *const f32, u_tok: *const i32, u_of_c: *const i32, u_off: *const i32,
        u_rows: *const u64, xh_g: *mut f32, xh_u: *mut f32,
        k: i32, bsz: i32, m_lo: i32, m_hi: i32,
        u_is_miss: *const u8, filter: i32, stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_moe_ragged_gemv_s(
        d_n_union: *const i32, u_off: *const i32,
        u_rows: *const u64, u_rates: *const u8,
        xh_a: *const f32, xh_b: *const f32,
        t_a: *mut f32, t_b: *mut f32,
        tk: i32, tn: i32, is_gu: i32, max_u: i32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_moe_ragged_epilogue_gu_had_in(
        t_g: *const f32, t_u: *const f32, u_of_c: *const i32,
        u_rows: *const u64, xh_d: *mut f32,
        n: i32, bsz: i32, beta: f32, lin_beta: f32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_moe_ragged_epilogue_gu_had_in_range(
        t_g: *const f32, t_u: *const f32, u_of_c: *const i32, u_off: *const i32,
        u_rows: *const u64, xh_d: *mut f32,
        n: i32, bsz: i32, beta: f32, lin_beta: f32,
        m_lo: i32, m_hi: i32, u_is_miss: *const u8, filter: i32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_moe_ragged_had_out_wsum(
        t_d: *const f32, bs_to_c: *const i32, bs_to_u: *const i32,
        u_rows: *const u64, route_out: *const f32,
        out: *mut f32, n: i32, bsz: i32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_attn_qkvr_prep_causal_b(
        proj: *const f32, proj_bstride: i32, nmax: i32,
        dynkv: *const f32, dynkv_bstride: i32,
        kw: *const f32, vw: *const f32, qw: *const f32, rw: *const f32,
        tau_b: *const f32, state: *mut f32, conv_snap: *mut f32,
        k_region_off: i32, v_region_off: i32,
        out: *mut f32, out_bstride: i32,
        kvpos0: *const i32, kdst: *mut u8, vdst: *mut u8, mdst: *mut u8,
        kvcap: i32, hd: i32, nh: i32, hkv: i32, nrel: i32,
        conv_scale: f32, qk_thr: f32, rel_thr: f32,
        hk_rot: i32, hv_rot: i32,
        pkv_pat: *const f32, pkv_idx: *mut u8, pkv_npat: *const i32,
        sink_w: *const u8, sink_inp: *const f32, sink_inp_bstride: i32,
        sink_rel_bias: *const u8, sink_pos0: *const i32, sink_nkv0: *const i32,
        sink_bias_off: i32, sink_ystride: i32, sink_nkv_static: i32, sink_ncols2: i32,
        sink_mode: i32, sink_swa: i32, sink_rel_extent: i32,
        bsz: i32, stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_attn_decode_gqa3_exact_causal_b(
        k: *const u8, v: *const u8,
        q: *const f32, q_bstride: i32,
        bias: *const f32, b_bstride: i32,
        mask: *const f32, out: *mut f32, o_bstride: i32,
        n_kv_head: i32, n_kv_base: i32, d_nkv0: *const i32,
        d_swa_row0: *const i32, swa_win: i32,
        k_s1: i32, k_s2: i32, v_s1: i32, v_s2: i32, q_s2: i32, b_s2: i32,
        scale: f32, max_nkv_smem: i32, bsz: i32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_attn_decode_gqa3_exact_causal_b2(
        k: *const u8, v: *const u8,
        q: *const f32, q_bstride: i32,
        bias: *const f32, b_bstride: i32,
        mask: *const f32, out: *mut f32, o_bstride: i32,
        n_kv_head: i32, n_kv_base: i32, d_nkv0: *const i32,
        d_swa_row0: *const i32, swa_win: i32,
        k_s1: i32, k_s2: i32, v_s1: i32, v_s2: i32, q_s2: i32, b_s2: i32,
        scale: f32, max_nkv_smem: i32, bsz: i32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_attn_decode_split_causal_k8v4_b2(
        k: *const u8, v: *const u8, meta: *const u8,
        q: *const f32, q_bstride: i32,
        bias: *const f32, b_bstride: i32,
        mask: *const f32, part: *mut f32, part_bstride: usize,
        out: *mut f32, o_bstride: i32,
        nh: i32, n_kv_head: i32, n_kv_cap: i32, d_nkv0: *const i32,
        d_swa_row0: *const i32, swa_win: i32,
        k_s1: i32, k_s2: i32, v_s1: i32, v_s2: i32, m_s1: i32, m_s2: i32,
        q_s2: i32, b_s2: i32, scale: f32, chunk_len: i32,
        hk_rot: i32, hv_rot: i32,
        pkv_pat: *const f32, pkv_idx: *const u8,
        bsz: i32, stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_attn_decode_split_causal_b(
        k: *const u8, v: *const u8,
        q: *const f32, q_bstride: i32,
        bias: *const f32, b_bstride: i32,
        mask: *const f32, part: *mut f32, part_bstride: usize,
        out: *mut f32, o_bstride: i32,
        nh: i32, n_kv_head: i32, n_kv_cap: i32, d_nkv0: *const i32,
        d_swa_row0: *const i32, swa_win: i32,
        k_s1: i32, k_s2: i32, v_s1: i32, v_s2: i32, q_s2: i32, b_s2: i32,
        scale: f32, chunk_len: i32, bsz: i32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_attn_decode_split_causal_b2(
        k: *const u8, v: *const u8,
        q: *const f32, q_bstride: i32,
        bias: *const f32, b_bstride: i32,
        mask: *const f32, part: *mut f32, part_bstride: usize,
        out: *mut f32, o_bstride: i32,
        nh: i32, n_kv_head: i32, n_kv_cap: i32, d_nkv0: *const i32,
        d_swa_row0: *const i32, swa_win: i32,
        k_s1: i32, k_s2: i32, v_s1: i32, v_s2: i32, q_s2: i32, b_s2: i32,
        scale: f32, chunk_len: i32, bsz: i32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_conv_post_b(
        x_in: *const f32, state: *mut f32, snap: *mut f32,
        w: *const f32, res: *const f32, scale: f32,
        out: *mut f32, n: i32, bsz: i32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_kv_sconv_b(
        wk: *const u8, wv: *const u8,
        xk: *const f32, xk_bstride: i32,
        xv: *const f32, xv_bstride: i32,
        dk: *mut f32, dk_bstride: i32,
        dv: *mut f32, dv_bstride: i32,
        nrows: i32, ncols2: i32, bsz: i32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_ctrl_triad_b(
        x0: *const *const f32, x1: *const *const f32,
        down: *const *const u8, gates: *const *mut f32,
        wg: *const *const u8, wf: *const *const u8,
        cur: *const *const f32, msg: *const *const f32,
        dst: *const *mut f32, n: i32, cur_bs: i32, msg_bs: i32, gate_bs: i32,
        eps: f32, bsz: i32, stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_ctrl_one_b(
        x0: *const f32, x1: *const f32,
        down: *const u8, gate: *mut f32,
        wg: *const u8, wf: *const u8,
        cur: *const f32, msg: *const f32,
        dst: *mut f32, n: i32, cur_bs: i32, msg_bs: i32, gate_bs: i32,
        eps: f32, bsz: i32, stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_gate_router_fused_b(
        w: *const u8, x: *const f32, x_bstride: i32,
        bias: *const f32, out: *mut f32, out_bstride: i32,
        nrows: i32, ncols2: i32, k: i32, wscale: f32, wfloor: f32,
        bsz: i32, stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_loopcd_b(
        z: *mut f32, reference: *const f32, mask: *const u32,
        weight: *mut f32, n: i32, bstride: i32, omega: f32, hidden: i32,
        bsz: i32, stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_rmsnorm_mul_b_launch(
        xs: *const *const f32, ws: *const *const f32, outs: *const *mut f32,
        rows_per_tok: i32, n: i32, x_bs: i32, o_bs: i32, eps: f32, bsz: i32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_rmsnorm_mul_b(
        xs: *const *const f32, ws: *const *const f32, outs: *const *mut f32,
        rows_per_tok: i32, n: i32, x_bs: i32, o_bs: i32, eps: f32, bsz: i32,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_spec_pack_route_ids(
        route_out: *const f32, ids_out: *mut i32, bsz: i32,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_spec_cubin_init() -> i32;
    pub(super) fn inkwell_spec_attn_b2_init() -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_cubin_dense_sf_ch2_b(
        trel: *const u32, xh: *const f32, svh: *const u16,
        y: *mut f32, t: *mut f32, ctr: *mut i32,
        tk: i32, tn: i32, ka: i32, halfk: i32, nky: i32, bsz: i32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    pub(super) fn inkwell_spec_cubin_dense_batchf_b(
        args: *const core::ffi::c_void, y_bstrides: *const i32, bsz: i32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_cubin_dense_dual_ka4_b(
        trel: *const u32, xh_fin: *const f32, xh_ref: *const f32,
        svh: *const u16, y_fin: *mut f32, y_ref: *mut f32,
        tk: i32, tn: i32, bsz: i32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_cubin_moe_ragged_gemv_s_range(
        d_n_union: *const i32, u_off: *const i32,
        u_rows: *const u64, u_rates: *const u8,
        xh_a: *const f32, xh_b: *const f32,
        t_a: *mut f32, t_b: *mut f32,
        d_m_cnt: *const i32, u_m_list: *const i32, h_m_cnt: *const i32,
        tk: i32, tn: i32, is_gu: i32, max_u: i32, m_lo: i32, m_hi: i32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_mtp_dflare_mix_norm(
        feats: *const f32, feat_stride: i32, row_stride: i32,
        alpha4: *const f32, w: *const f32, out: *mut f32,
        n_rows: i32, dim: i32, eps: f32, stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_mtp_add_rmsnorm(
        x: *const f32, res: *const f32, w: *const f32,
        out: *mut f32, res_out: *mut f32,
        n_rows: i32, dim: i32, eps: f32, stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_mtp_qk_norm_rope(
        x: *mut f32, w: *const f32, pos0: i32, nb: i32, nh: i32, hd: i32,
        theta: f32, eps: f32, stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_mtp_kv_append_f16(
        src: *const f32, dst: *mut core::ffi::c_void,
        pos0: i32, n_rows: i32, cap: i32, nkv: i32, hd: i32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_mtp_gqa3_attn_f16(
        q: *const f32, kc: *const core::ffi::c_void, vc: *const core::ffi::c_void,
        kb: *const f32, vb: *const f32, out: *mut f32,
        c: i32, win_lo: i32, cap: i32, nb: i32, nkv: i32, g: i32, hd: i32,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_mtp_silu_mul(
        g: *const f32, u: *const f32, out: *mut f32, n: i32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_mtp_markov_pack(
        state: *const f32, w1_row: *const f32, hid_i: *const f32, f2: *const f32,
        rnn_in: *mut f32, rank: i32, h: i32, stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_mtp_markov_gru(
        raw: *const f32, rnn_bias: *const f32, state: *mut f32, latent: *mut f32,
        rank: i32, stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_mtp_add_bias_res(
        ho: *const f32, bias: *const f32, res: *const f32, out: *mut f32,
        n: i32, stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_mtp_argmax_prob(
        logits: *const f32, n: i32, softcap: f32,
        part_val: *mut f32, part_idx: *mut i32, part_sum: *mut f32,
        out_id: *mut i32, out_prob: *mut f32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_dflash_pack_taps(
        feats: *const f32, feat_stride: i32, row_stride: i32,
        out: *mut f32, n_rows: i32, dim: i32,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_dflash_quant_x_g128(
        x: *const f32, xq: *mut i8, xs: *mut f32,
        rows: i32, k: i32, stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_dflash_conv_quant_g128(
        x: *const f32, base: *const f32, cf: *const f32, xq: *mut i8, xs: *mut f32,
        nb: i32, h: i32, stream: crate::sys::cudaStream_t,
    );
    /// `qdata`, `scales`, `y`, and `n` are host arrays of three entries.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_dflash_q4_g128_gemm(
        qdata: *const *const u8, scales: *const *const u16,
        y: *const *mut f32, n: *const i32,
        xq: *const i8, xs: *const f32,
        rows: i32, k: i32, stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_dflash_q4_g128_gate_up(
        gate: *const u8, gate_scales: *const u16, up: *const u8, up_scales: *const u16,
        xq: *const i8, xs: *const f32, act: *mut f32,
        rows: i32, k: i32, n: i32, stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_dflash_f16_gemm(
        w: *const u16, x: *const f32, y: *mut f32,
        rows: i32, k: i32, n: i32, stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_dflash_dyn_conv(
        x: *const f32, base: *const f32, cf: *const f32, out: *mut f32,
        nb: i32, h: i32, is_finish: i32, stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_dflash_gqa_attn_f16(
        q: *const f32, kc: *const core::ffi::c_void, vc: *const core::ffi::c_void,
        kb: *const f32, vb: *const f32, out: *mut f32,
        c: i32, cap: i32, nb: i32, nkv: i32, g: i32, hd: i32, window: i32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_dflash_topk16_rows(
        logits: *const f32, rows: i32, vocab: i32, row_stride: i32,
        part_ids: *mut i32, part_vals: *mut f32,
        out_ids: *mut i32, out_vals: *mut f32,
        stream: crate::sys::cudaStream_t,
    );
    pub(super) fn inkwell_spec_scatter_desc_rows(
        updates: *const core::ffi::c_void, desc_rows: *mut u64, n: i32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inkwell_spec_had_in_gated_b(
        a: *const f32, gate: *const f32, suh: *const u16, xh: *mut f32,
        k: i32, bsz: i32, stream: crate::sys::cudaStream_t,
    );
}