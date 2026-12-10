//! `NT`-token block (speculative verification) forward pass and the custom-op callbacks.

use super::*;
use super::dumps::{dump_enabled, prof_enabled};
use super::kv::VisitPlan;

pub(super) const NT: usize = 8;

/// per-token step inputs for the block path
pub(super) struct StepBlk {
    pub(super) kv_idx_full: [Ptr; NT],
    pub(super) kv_idx_swa: [Ptr; NT],
    pub(super) rel_pos_full: [Ptr; NT],
    pub(super) rel_pos_swa: [Ptr; NT],
    pub(super) mask_full: [Ptr; NT],
    pub(super) mask_swa: [Ptr; NT],
    pub(super) tau8: Ptr, // [8] f32
    pub(super) n_kv_full_pad: i64,
    pub(super) n_kv_swa_pad: i64,
    pub(super) swa_wrap_hazard: bool,
}


impl Runner {
    /// slice token `j` out of a contiguous tensor whose last dim is `NT`
    /// (`n` = per-token element count: product of the leading dims).
    pub(super) fn tokslice(&self, c: Ptr, x: Ptr, n: i64, j: i64) -> Ptr {
        t::view1(c, x, n, j * n * 4)
    }

    pub(super) fn cat8(&self, c: Ptr, xs: &[Ptr]) -> Ptr {
        let mut acc = t::reshape3(c, xs[0], t::ne(xs[0], 0), 1, 1);
        for x in &xs[1..] {
            acc = t::concat(c, acc, t::reshape3(c, *x, t::ne(*x, 0), 1, 1), 1);
        }
        t::reshape2(c, acc, t::ne(acc, 0), NT as i64)
    }

    /// GEMV dispatch for `[k, NT]` inputs → `[n, NT]` (batched EXL3 or mmq).
    pub(super) fn proj8(&self, c: Ptr, l: &L, key: &'static str, w: Option<Ptr>, x: Ptr) -> Ptr {
        match l.exl3.get(key) {
            Some(&i) => {
                let e = &*self.exl3_blk[i];
                e.ensure_scratch();
                custom(c, [e.n as i64, NT as i64, 1, 1], &[x],
                    exl3_ntok_cb_addr(), (e as *const Exl3Blk).cast_mut().cast())
            }
            None => t::mmq(c, w.expect(key), x),
        }
    }

    /// `mix` over `[n, NT]` residual checkpoints → `[n, rows, NT]`
    pub(super) fn mix8(&self, blocks: &[Ptr], cur: Ptr, query: Ptr) -> Ptr {
        let c = self.cur_ctx;
        let n_embd = self.cfg.n_embd as i64;
        let mut states = if blocks.is_empty() {
            t::reshape3(c, cur, n_embd, 1, NT as i64)
        } else {
            let mut p = t::reshape3(c, blocks[0], n_embd, 1, NT as i64);
            for b in &blocks[1..] {
                p = t::concat(c, p, t::reshape3(c, *b, n_embd, 1, NT as i64), 1);
            }
            t::concat(c, p, t::reshape3(c, cur, n_embd, 1, NT as i64), 1)
        };
        states = t::rms_norm(c, states, 1e-6);
        let n_rows = t::ne(query, 1);
        let queries = t::repeat(c, query, t::new(c, F32, &[n_embd, n_rows, NT as i64]));
        let scores = t::soft_max(c, t::mmq(c, states, queries), Ptr(std::ptr::null_mut()), 1.0 / (n_embd as f32).sqrt(), 0.0);
        t::mmq(c, t::cont(c, t::transpose(c, states)), scores)
    }

    /// block forward of one layer-visit: `cur`/`blocks`/`messages` are `[n, NT]` tensors;
    /// stateful ops (conv state, KV write, attention, MoE) run per token on slices.
    #[expect(clippy::too_many_arguments)]
    pub(super) fn layer_blk(&self, il: usize, ip: usize, slot: usize, pass: usize, cur: Ptr, blocks: &mut Vec<Ptr>,
             messages: Option<Ptr>, l: &L, step: &StepBlk) -> Ptr {
        let c = self.cur_ctx;
        let is_swa = self.is_swa_layer(il);
        let (n_embd, hd, nh, hkv, n_rel) =
            (self.cfg.n_embd as i64, i64::from(self.cfg.head_dim),
             i64::from(self.cfg.n_head), i64::from(self.cfg.n_head_kv), self.cfg.n_rel as i64);
        let gqa = (hd * hkv) as i64;
        let inp_sa = cur;

        let mut inputs = [cur, cur, cur];
        if let Some(rq) = l.attn_res_query {
            let mixed = self.mix8(blocks, cur, rq); // [n, 3, NT]
            for (j, inp) in inputs.iter_mut().enumerate() {
                let (a, n, rs, off) = (mixed, n_embd, t::nb(mixed, 2), (if is_swa { 0 } else { j as i64 }) * t::nb(mixed, 1));
                if env_flag!(VDBG_BLK_A, "INKWELL_VDBG") { eprintln!("vdbg il={il} p{pass} mixed[{},{},{}] nb[{},{},{}] n0={n} rs={rs} off={off}", t::ne(a,0),t::ne(a,1),t::ne(a,2),t::nb(a,0),t::nb(a,1),t::nb(a,2)); }
                *inp = t::cont(c, t::view2(c, a, n, NT as i64, rs, off));
            }
        }
        if let Some(msgs) = messages {
            for (j, inp) in inputs.iter_mut().enumerate() {
                let (a, n, rs, off) = (msgs, n_embd, t::nb(msgs, 2), j as i64 * t::nb(msgs, 1));
                if env_flag!(VDBG_BLK_B, "INKWELL_VDBG") { eprintln!("vdbg il={il} p{pass} msgs[{},{},{}] nb[{},{},{}] n0={n} rs={rs} off={off}", t::ne(a,0),t::ne(a,1),t::ne(a,2),t::nb(a,0),t::nb(a,1),t::nb(a,2)); }
                let m = t::cont(c, t::view2(c, a, n, NT as i64, rs, off));
                *inp = self.control(*inp, m, l, j);
            }
        }
        if is_swa && messages.is_some() {
            for inp in inputs.iter_mut() { *inp = self.norm(*inp, l.attn_norm.expect("attn_norm")); }
        } else if is_swa {
            inputs[0] = self.norm(inputs[0], l.attn_norm.expect("attn_norm"));
            inputs[1] = inputs[0];
            inputs[2] = inputs[0];
        } else {
            inputs[0] = self.norm(inputs[0], l.attn_q_inp_norm.expect("q_inp"));
            inputs[1] = self.norm(inputs[1], l.attn_k_inp_norm.expect("k_inp"));
            inputs[2] = self.norm(inputs[2], l.attn_v_inp_norm.expect("v_inp"));
        }

        if il == 0 {
            self.dump("b_cur_in", cur);
            self.dump("b_inputs0", inputs[0]);
            self.dump("b_inputs1", inputs[1]);
        }
        // projections on [k, NT]
        let (q8, gate8, r8) = if let Some(cat) = l.proj0_cat {
            let out = t::mmq(c, cat, inputs[0]); // [n_cat, NT]
            let slice = |off: i64, n: i64, key: &'static str, w: Option<Ptr>| {
                if off >= 0 {
                    if env_flag!(VDBG_BLK_C, "INKWELL_VDBG") { eprintln!("vdbg il={il} p{pass} catout[{},{},{}] nb[{},{},{}] n0={n} rs={} off={}", t::ne(out,0),t::ne(out,1),t::ne(out,2),t::nb(out,0),t::nb(out,1),t::nb(out,2), t::nb(out,1), off*4); }
                    t::view2(c, out, n, NT as i64, t::nb(out, 1), off * 4)
                } else { self.proj8(c, l, key, w, inputs[0]) }
            };
            (
                slice(l.proj0_off[0], 3072, "wq", l.wq),
                slice(l.proj0_off[1], 3072, "gate", l.wqkv_gate),
                slice(l.proj0_off[2], 384, "rel", l.attn_rel),
            )
        } else {
            (
                self.proj8(c, l, "wq", l.wq, inputs[0]),
                self.proj8(c, l, "gate", l.wqkv_gate, inputs[0]),
                self.proj8(c, l, "rel", l.attn_rel, inputs[0]),
            )
        };
        let k_dyn8 = if is_swa { None } else { Some(t::mmq(c, l.attn_k_conv_proj.expect("kcp"), inputs[1])) };
        let v_dyn8 = if is_swa { None } else { Some(t::mmq(c, l.attn_v_conv_proj.expect("vcp"), inputs[2])) };
        // batched exl3 GEMV, then per-token conv state updates
        let wk8 = self.proj8(c, l, "wk", l.wk, inputs[1]);
        let wv8 = self.proj8(c, l, "wv", l.wv, inputs[2]);
        let mut ks: Vec<Ptr> = Vec::with_capacity(NT);
        let mut vs: Vec<Ptr> = Vec::with_capacity(NT);
        for j in 0..NT {
            let kd = k_dyn8.map(|d| t::cont(c, self.tokslice(c, d, t::ne(d, 0), j as i64)));
            let vd = v_dyn8.map(|d| t::cont(c, self.tokslice(c, d, t::ne(d, 0), j as i64)));
            ks.push(self.convolve(t::cont(c, self.tokslice(c, wk8, t::ne(wk8, 0), j as i64)), l.attn_k_conv.expect("kconv"), kd, slot, 0, self.snap_ptr(slot, j)));
            vs.push(self.convolve(t::cont(c, self.tokslice(c, wv8, t::ne(wv8, 0), j as i64)), l.attn_v_conv.expect("vconv"), vd, slot, gqa, self.snap_ptr(slot, j)));
        }
        let k8 = self.cat8(c, &ks);
        let v8 = self.cat8(c, &vs);
        if il == 0 {
            self.dump("b_q8", q8); self.dump("b_k8", k8);
            self.dump("b_v8", v8); self.dump("b_r8", r8);
        }

        let q8 = self.clip(t::reshape3(c, q8, hd, nh, NT as i64), l.attn_q_clip, self.cfg.qk_clip);
        let k8 = self.clip(t::reshape3(c, k8, hd, hkv, NT as i64), None, self.cfg.qk_clip);
        let v8 = t::rms_norm(c, t::reshape3(c, v8, hd, hkv, NT as i64), 1e-6);
        let r8 = self.clip(t::reshape3(c, r8, n_rel, nh, NT as i64), l.attn_rel_clip, self.cfg.rel_clip);

        let n_kv = if is_swa { step.n_kv_swa_pad } else { step.n_kv_full_pad };
        let mut k_cur = self.k_arena[slot];
        let mut v_cur = self.v_arena[slot];
        let mut outs: Vec<Ptr> = Vec::with_capacity(NT);
        for j in 0..NT {
            let k_j = t::reshape3(c, self.tokslice(c, k8, hd * hkv, j as i64), hd, hkv, 1);
            let v_j = t::reshape3(c, self.tokslice(c, v8, hd * hkv, j as i64), hd, hkv, 1);
            let mut k_rows = t::permute(c, k_j, 0, 2, 1, 3);
            let mut v_rows = t::permute(c, v_j, 0, 2, 1, 3);
            if is_swa && step.swa_wrap_hazard && j > 0 {
                // A wrap overwrite must not pass the attention that still reads the old row.
                let one = t::scale_bias(c, t::view1(c, outs[j - 1], 1, 0), 0.0, 1.0);
                k_rows = t::mul(c, k_rows, one);
                v_rows = t::mul(c, v_rows, one);
            }
            let kv_idx = if is_swa { step.kv_idx_swa[j] } else { step.kv_idx_full[j] };
            k_cur = t::set_rows(c, k_cur, k_rows, kv_idx);
            v_cur = t::set_rows(c, v_cur, v_rows, kv_idx);

            let mut q_j = t::reshape3(c, self.tokslice(c, q8, hd * nh, j as i64), hd, nh, 1);
            let mut r_j = t::reshape3(c, self.tokslice(c, r8, n_rel * nh, j as i64), n_rel, nh, 1);
            if !is_swa {
                let tau_j = t::view1(c, step.tau8, 1, (j * 4) as i64);
                q_j = t::mul(c, q_j, t::reshape3(c, tau_j, 1, 1, 1));
                r_j = t::mul(c, r_j, t::reshape3(c, tau_j, 1, 1, 1));
            }
            let inputs0_j = self.tokslice(c, inputs[0], n_embd, j as i64);
            let sinks = t::mmq(c, l.attn_sink_proj.expect("sink"), inputs0_j);
            let table = t::mmq(c, l.attn_rel_bias_pad.expect("relbias"), r_j);
            let table = t::sub(c, table, t::reshape3(c, sinks, 1, nh, 1));
            let table = t::cont(c, t::permute(c, table, 1, 0, 2, 3));
            let rel_pos = if is_swa { step.rel_pos_swa[j] } else { step.rel_pos_full[j] };
            let kq_b = t::get_rows(c, table, rel_pos);
            let kq_b = t::cont(c, t::permute(c, t::reshape4(c, kq_b, nh, n_kv, 1, 1), 2, 0, 1, 3));
            let k_view = t::view3(c, k_cur, hd, n_kv, hkv, t::nb(k_cur, 1), t::nb(k_cur, 2), 0);
            let q3 = t::permute(c, q_j, 0, 2, 1, 3);
            let kq_mask = if is_swa { step.mask_swa[j] } else { step.mask_full[j] };
            let v_view = t::view3(c, v_cur, hd, n_kv, hkv, t::nb(v_cur, 1), t::nb(v_cur, 2), 0);
            if il == 0 && j == 0 {
                self.dump("b_qj0", q_j); self.dump("b_rj0", r_j);
                self.dump("b_table0", table); self.dump("b_kqb0", kq_b);
            }
            let out = t::attn_fused(c, k_view, v_view, q3, kq_b, kq_mask, hd, nh);
            if il == 0 && j == 0 { self.dump("b_attnout0", out); }
            outs.push(t::mul(c, out, t::sigmoid(c, self.tokslice(c, gate8, t::ne(gate8, 0), j as i64))));
        }
        let mut cur = self.cat8(c, &outs);
        cur = self.proj8(c, l, "wo", l.wo, cur);
        // post conv per token
        let mut pcs: Vec<Ptr> = Vec::with_capacity(NT);
        for j in 0..NT {
            pcs.push(self.convolve(t::cont(c, self.tokslice(c, cur, n_embd, j as i64)), l.attn_post_conv.expect("postconv"), None, slot, 2 * gqa, self.snap_ptr(slot, j)));
        }
        cur = self.cat8(c, &pcs);

        if ip % (self.cfg.attn_res_block_size as usize) == 0 {
            blocks.push(inp_sa);
        } else {
            cur = t::add(c, inp_sa, cur);
        }
        let ffn_inp = cur;

        let mut fcur = t::reshape2(c, self.mix8(blocks, cur, l.ffn_res_query.expect("ffn_res")), n_embd, NT as i64);
        if let Some(msgs) = messages {
            let m = t::cont(c, t::view2(c, msgs, n_embd, NT as i64, t::nb(msgs, 2), 3 * t::nb(msgs, 1)));
            fcur = self.control(fcur, m, l, 3);
        }
        fcur = self.norm(fcur, l.ffn_norm.expect("ffn_norm"));

        // MoE: batched router for 8 tokens + union-batched expert chain
        let logits8 = t::mmq(c, l.ffn_gate_inp.expect("g"), fcur); // [128, 8]
        let probs8 = t::sigmoid(c, logits8);
        let sel8 = t::add(c, probs8, l.ffn_exp_probs_b.expect("pb"));
        let ids8v = t::argsort_top_k(c, sel8, 8); // view — make contiguous
        let ids8 = t::cont(c, ids8v); // [8, 8] — linear dst[t*8+j]
        if dump_enabled() { self.dump(&format!("b_ids{il}"), ids8); }
        let probs3 = t::reshape3(c, probs8, 1, 128, 8);
        let ids3 = t::reshape3(c, ids8, 8, 8, 1); // get_rows: dst[1,8,8] = probs3[0, ids[j,t], t]
        let weights = t::get_rows(c, probs3, ids3); // [1, 8, 8]
        let weights2 = t::reshape2(c, weights, 8, 8);
        let wsum = t::clamp(c, t::sum_rows(c, weights2), 6.103515625e-5, f32::INFINITY);
        let w8 = t::scale(c, t::div(c, weights2, wsum), self.cfg.expert_weights_scale); // [8, 8]
        let mi = l.moe_exl3.expect("moe_exl3");
        let m = &self.moe_args_exl3[mi];
        let ffn8 = custom(c, [n_embd, NT as i64, 1, 1], &[fcur, ids8, w8],
            crate::moe::moe_cb_exl3_ntok_addr(), (&**m as *const crate::moe::MoeArgsExl3).cast_mut().cast());
        let mut fouts: Vec<Ptr> = Vec::with_capacity(NT);
        for j in 0..NT {
            let fj = self.tokslice(c, ffn8, n_embd, j as i64);
            fouts.push(self.convolve(fj, l.ffn_post_conv.expect("fpc"), None, slot, 2 * gqa + n_embd, self.snap_ptr(slot, j)));
        }
        let fcur = self.cat8(c, &fouts);
        let out = t::add(c, ffn_inp, fcur);
        if dump_enabled() { self.dump(&format!("b_lout{il}"), out); }
        out
    }
}

impl Runner {
    /// Verify forward: run `ids[NT]` at positions `pos..pos+NT` through the full
    /// model in one graph. Returns logits `[NT][vocab_unpadded]` (row j = token j).
    /// KV writes for all 8 tokens land in the arenas; conv state ends at pos+7
    /// (caller snapshots/restores on partial acceptance).
    ///
    /// # Panics
    /// On graph/alloc/compute failure.
    pub fn step_block(&mut self, ids: &[u32; NT], pos: i64) -> Vec<f32> {
        self.check_ctx_span(pos, NT as i64, "speculative decode");
        // The block path resets the context and the scheduler below, so an
        // enqueued-but-unwaited decode step must never be treated as replayable.
        self.set_queued(i64::MIN);
        self.set_marshaled(i64::MIN);
        assert!(self.kvq.is_none(), "quantized KV formats do not yet support step_block/speculative verification");
        assert!(self.output_exl3.is_some() && !self.exl3_blk.is_empty(),
            "step_block (speculative verification) needs an EXL3 checkpoint with \
             `model.llm.unembed`; this runner was loaded from GGUF, which has no EXL3 head");
        if self.block_feats.is_none() {
            self.block_feats =
                Some(inkwell_cuda::DevBuf::new_bytes(4 * NT * self.cfg.n_embd as usize * 4));
        }
        self.feat_ud.borrow_mut().clear();
        self.feat_ops.borrow_mut().clear();
        if self.conv_snap.len() < self.conv_state.len() {
            for s in &self.conv_state {
                let n = (t::ne(*s, 0) * t::ne(*s, 1)) as usize;
                self.conv_snap.push(inkwell_cuda::DevBuf::new_bytes(n * NT * 4));
            }
        }
        // invalidates any cached step graph: ctx_reset frees its tensors
        self.step_gcache = None;
        unsafe { inkwell_ggml::ink_sched_reset(self.sched.0) };
        if self.cur_ctx.0.is_null() {
            self.cur_ctx = Ptr(unsafe { inkwell_ggml::ink_ctx_new() });
        } else {
            unsafe { inkwell_ggml::ink_ctx_reset(self.cur_ctx.0) };
        }
        unsafe { *self.mix_prefix.get() = None };
        self.conv_arg_idx.set(0);
        // the single-token graph cache was just dropped; free its userdata
        self.userdata.clear();
        // This path writes real (non-zero) masks into `in_buf`, so any
        // direct-relbias zeroing of the single-token path is stale.
        self.relbias_zeroed.set((0, 0, 0, 0));
        let c = self.cur_ctx;
        let n_embd = self.cfg.n_embd as i64;

        let n_kv_full_raw = pos + NT as i64;
        let n_kv_swa_raw = self.swa_positions(n_kv_full_raw);
        let n_kv_full = kv_bucket(n_kv_full_raw, self.max_ctx);
        let n_kv_swa = kv_bucket(n_kv_swa_raw, self.swa_capacity());

        let mut step = StepBlk {
            kv_idx_full: [Ptr(std::ptr::null_mut()); NT],
            kv_idx_swa: [Ptr(std::ptr::null_mut()); NT],
            rel_pos_full: [Ptr(std::ptr::null_mut()); NT],
            rel_pos_swa: [Ptr(std::ptr::null_mut()); NT],
            mask_full: [Ptr(std::ptr::null_mut()); NT],
            mask_swa: [Ptr(std::ptr::null_mut()); NT],
            tau8: t::new(c, F32, &[NT as i64]),
            n_kv_full_pad: n_kv_full,
            n_kv_swa_pad: n_kv_swa,
            swa_wrap_hazard: self.swa_wrap_hazard(pos, NT as i64),
        };
        let embd8 = t::new(c, F32, &[n_embd, NT as i64]);
        unsafe { inkwell_ggml::ink_set_input(embd8.0) };
        unsafe { inkwell_ggml::ink_set_input(step.tau8.0) };
        // Per-token input tensors in creation order, with the coordinates the
        // rel-pos/mask fills need; the payloads are written from `HostScratch`
        // once every input is buffer-assigned (no per-tensor `Vec`).
        let mut small: Vec<Ptr> = Vec::with_capacity(2 + 6 * NT);
        small.push(embd8);
        small.push(step.tau8);
        let mut fill_plan: Vec<(Ptr, Ptr, bool, i64, i64)> = Vec::with_capacity(2 * NT);
        for j in 0..NT {
            let ppos = pos + j as i64;
            step.kv_idx_full[j] = t::new(c, I32, &[1]);
            step.kv_idx_swa[j] = t::new(c, I32, &[1]);
            unsafe {
                inkwell_ggml::ink_set_input(step.kv_idx_full[j].0);
                inkwell_ggml::ink_set_input(step.kv_idx_swa[j].0);
            }
            small.push(step.kv_idx_full[j]);
            small.push(step.kv_idx_swa[j]);
            for is_swa in [true, false] {
                let (nk, raw) = if is_swa { (n_kv_swa, self.swa_positions(ppos + 1)) }
                                else { (n_kv_full, ppos + 1) };
                let t_rp = t::new(c, I32, &[nk, 1]);
                let t_mk = t::new(c, F32, &[nk + 1, 1, 1, 1]);
                unsafe {
                    inkwell_ggml::ink_set_input(t_rp.0);
                    inkwell_ggml::ink_set_input(t_mk.0);
                }
                if is_swa { step.rel_pos_swa[j] = t_rp; step.mask_swa[j] = t_mk; }
                else { step.rel_pos_full[j] = t_rp; step.mask_full[j] = t_mk; }
                small.push(t_rp);
                small.push(t_mk);
                fill_plan.push((t_rp, t_mk, is_swa, ppos, raw));
            }
        }
        // assign all inputs into the device in_buf
        let (buf, buf_bytes) = self.ensure_in_buf();
        let mut o = 0usize;
        for x in &small {
            let off = (o + 255) & !255;
            buf.assign(*x, off);
            o = off + t::nbytes(*x);
        }
        assert!(o <= buf_bytes, "step_block inputs {o} B exceed the {buf_bytes} B in_buf");
        let _ = buf;
        // now that every input is buffer-assigned, upload values
        {
            let mut scratch = self.host_scratch.borrow_mut();
            for j in 0..NT {
                let ppos = pos + j as i64;
                for (x, v) in [(step.kv_idx_full[j], ppos),
                               (step.kv_idx_swa[j], self.swa_kv_idx(ppos))] {
                    let v = [i32::try_from(v).expect("kv index fits i32")];
                    unsafe { t::set(x, v.as_ptr().cast(), 0, 4) };
                }
            }
            for &(t_rp, t_mk, is_swa, ppos, raw) in &fill_plan {
                let n = usize::try_from(t::ne(t_rp, 0)).expect("n_kv fits usize");
                let rp = slice_mut(&mut scratch.rel_pos, n);
                self.fill_rel_pos(rp, is_swa, ppos, raw);
                unsafe { t::set(t_rp, rp.as_ptr().cast(), 0, n * 4) };
                let mk = slice_mut(&mut scratch.mask, n + 1);
                self.fill_mask(mk, is_swa, ppos, raw);
                unsafe { t::set(t_mk, mk.as_ptr().cast(), 0, (n + 1) * 4) };
            }
            // tau values + embd rows, from the same reused buffers
            for (j, slot) in slice_mut(&mut scratch.tau, NT).iter_mut().enumerate() {
                let p = (pos + j as i64 + 1) as f32;
                // serial: scale_bias(ln, alpha, 1) = alpha*ln + 1
                *slot = self.cfg.log_scale_alpha * (p / self.cfg.log_scale_floor as f32).max(1.0).ln() + 1.0;
            }
            unsafe { t::set(step.tau8, scratch.tau.as_ptr().cast(), 0, NT * 4) };
            let ne = usize::try_from(n_embd).expect("n_embd fits usize");
            let rows = slice_mut(&mut scratch.embd_rows, ne * NT);
            for (j, id) in ids.iter().enumerate() {
                unsafe {
                    dequant_embd_row(self.embd_src, self.embd_rows, *id,
                        rows[j * ne..].as_mut_ptr(), ne);
                }
            }
            unsafe { t::set(embd8, rows.as_ptr().cast(), 0, rows.len() * 4) };
        }
        let mut cur = self.norm(embd8, self.tok_norm);

        // driver: same config visit plan as the single-token path
        let plan = VisitPlan::new(&self.cfg);
        debug_assert_eq!(plan.len(), self.visits.len(), "visit plan and KV slots agree");
        let (start, end, np) = (plan.start, plan.end, plan.passes);
        let mut blocks: Vec<Ptr> = Vec::new();
        let mut vi = 0usize;
        for il in 0..start {
            self.feat_tap(&c, vi, cur);
            cur = self.layer_blk(il, il, self.visits[vi].1, 0, cur, &mut blocks, None, &self.layers[il], &step);
            vi += 1;
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        for pass in 0..np {
            let mut bank: Vec<Ptr> = Vec::new();
            let mut bank_out = Ptr(std::ptr::null_mut());
            if pass > 0 {
                bank = blocks[prelude_blocks.len() + 1..].to_vec();
                bank_out = cur;
                cur = prelude;
                blocks = prelude_blocks.clone();
            }
            for ip in start..end {
                let (_il_v, slot) = self.visits[vi];
                self.feat_tap(&c, vi, cur);
                if pass == 0 {
                    cur = self.layer_blk(ip, ip, slot, pass, cur, &mut blocks, None, &self.layers[ip], &step);
                } else {
                    let l = &self.layers[ip];
                    let msgs = self.mix8(&bank, bank_out, l.msg_query.expect("msg_query"));
                    cur = self.layer_blk(ip, ip, slot, pass, cur, &mut blocks, Some(msgs), l, &step);
                }
                vi += 1;
            }
        }
        for il in end..plan.n_layer {
            let (_il_v, slot) = self.visits[vi];
            self.feat_tap(&c, vi, cur);
            cur = self.layer_blk(il, il, slot, 0, cur, &mut blocks, None, &self.layers[il], &step);
            vi += 1;
        }
        debug_assert_eq!(vi, self.visits.len());

        cur = t::reshape2(c, self.mix8(&blocks, cur, self.output_res_query), n_embd, NT as i64);
        cur = self.norm(cur, self.output_norm);
        self.feat_tap(&c, 48, cur);
        let oi = self.output_exl3.expect("step_block precondition: EXL3 unembed is loaded");
        let e = &*self.exl3_blk[oi];
        e.ensure_scratch();
        let logits_t = custom(c, [e.n as i64, NT as i64, 1, 1], &[cur],
            exl3_ntok_cb_addr(), (e as *const Exl3Blk).cast_mut().cast());
        let logits_t = t::cont(c, logits_t);
        if self.cfg.softcap != 0.0 {
            let cap = self.cfg.softcap;
            cur = t::scale(c, t::tanh(c, t::scale(c, logits_t, 1.0 / cap)), cap);
        } else {
            cur = logits_t;
        }
        t::output(cur);

        let g = Ptr(unsafe { inkwell_ggml::ink_graph_new(c.0, 32768) });
        t::build_forward(g, cur);
        for op in self.feat_ops.borrow().iter() { t::build_forward(g, *op); }
        let prof = prof_enabled();
        let t0 = std::time::Instant::now();
        unsafe {
            assert_eq!(inkwell_ggml::ink_sched_compute(self.sched.0, g.0), 0, "sched compute");
            self.dump_all();
        }
        if prof { eprintln!("PROF blk_compute={:.1}ms", t0.elapsed().as_secs_f64() * 1e3); }
        // logits tensor is [n_vocab_padded, NT]; read per token prefix
        let nv = t::ne(logits_t, 0) as usize;
        assert!(nv >= self.cfg.vocab_unpadded as usize,
            "block logits tensor has {nv} rows, fewer than vocab_unpadded {}",
            self.cfg.vocab_unpadded);
        let mut logits = vec![0f32; self.cfg.vocab_unpadded as usize * NT];
        for j in 0..NT {
            unsafe {
                t::get(logits_t, logits[j * self.cfg.vocab_unpadded as usize..].as_mut_ptr().cast(),
                    j * nv * 4, self.cfg.vocab_unpadded as usize * 4);
            }
        }
        unsafe { inkwell_ggml::ink_sched_reset(self.sched.0) };
        logits
    }
}

pub(super) struct KvQAttnArgs {
    pub(super) desc: *const inkwell_cuda::KvQSlot,
    pub(super) chunk_len: i32,
    pub(super) mask_zero: i32,
    pub(super) key_cap: i32,
    pub(super) bias_mode: i32,
    pub(super) swa: i32,
    pub(super) rel_extent: i32,
}

pub(super) unsafe extern "C" fn kvq_append_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    unsafe {
        inkwell_cuda::set_stream(inkwell_ggml::cuda_stream());
        let k_t = inkwell_ggml::ink_tensor_src(dst, 0);
        let v_t = inkwell_ggml::ink_tensor_src(dst, 1);
        let pos_t = inkwell_ggml::ink_tensor_src(dst, 2);
        inkwell_cuda::kvq_append_async(
            inkwell_ggml::ink_tensor_data(k_t).cast(),
            inkwell_ggml::ink_tensor_data(v_t).cast(),
            inkwell_ggml::ink_tensor_data(pos_t).cast(),
            ud.cast(),
            inkwell_ggml::ink_tensor_data(dst).cast(),
        );
    }
}

pub(super) unsafe extern "C" fn kvq_attn_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    unsafe {
        inkwell_cuda::set_stream(inkwell_ggml::cuda_stream());
        let a = &*ud.cast::<KvQAttnArgs>();
        let q_t = inkwell_ggml::ink_tensor_src(dst, 0);
        let b_t = inkwell_ggml::ink_tensor_src(dst, 1);
        let m_t = inkwell_ggml::ink_tensor_src(dst, 2);
        let pos_t = inkwell_ggml::ink_tensor_src(dst, 3);
        let nkv_t = inkwell_ggml::ink_tensor_src(dst, 4);
        let nh = inkwell_ggml::ink_tensor_ne(q_t, 2);
        let _cap = inkwell_ggml::ink_tensor_ne(b_t, 0);
        let rc = inkwell_cuda::attn_kvq_dyn_async(
            a.desc,
            inkwell_ggml::ink_tensor_data(pos_t).cast(),
            inkwell_ggml::ink_tensor_data(nkv_t).cast(),
            inkwell_ggml::ink_tensor_data(q_t).cast_const(),
            inkwell_ggml::ink_tensor_data(b_t).cast_const(),
            inkwell_ggml::ink_tensor_data(m_t).cast_const(),
            inkwell_ggml::ink_tensor_data(dst).cast(),
            nh, i64::from(a.key_cap),
            inkwell_ggml::ink_tensor_nb(q_t, 2) / 4,
            inkwell_ggml::ink_tensor_nb(b_t, 2) / 4,
            1.0 / 128f32.sqrt(),
            a.chunk_len,
            a.mask_zero,
            a.bias_mode,
            a.swa,
            a.rel_extent,
        );
        if rc == 0 {
            // Never panic across the FFI boundary: a rejected launch would abort
            // the process. Zero the attention output (the `moe.rs` convention)
            // so the step degrades to a no-op instead of unwinding into C.
            eprintln!("inkwell-kvq: quantized KV attention launch failed; writing a zero output");
            // dst is [hd * nh, 1, 1, 1] f32.
            let out_bytes = inkwell_ggml::ink_tensor_ne(dst, 0) as usize * 4;
            inkwell_cuda::memset_dev_async(inkwell_ggml::ink_tensor_data(dst), 0, out_bytes);
        }
    }
}

/// `ggml_custom_op_t` for fused decode attention: src[0]=K view, src[1]=V view,
/// src[2]=q3 [hd,1,nh], src[3]=bias [n_kv,1,nh], src[4]=mask [n_kv+1]; dst=[hd*nh].
pub fn attn_cb_addr() -> usize { attn_cb as *const () as usize }

pub(super) unsafe extern "C" fn attn_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, _ud: *mut std::ffi::c_void) {
    unsafe {
        inkwell_cuda::set_stream(inkwell_ggml::cuda_stream());
        let k_t = inkwell_ggml::ink_tensor_src(dst, 0);
        let v_t = inkwell_ggml::ink_tensor_src(dst, 1);
        let q_t = inkwell_ggml::ink_tensor_src(dst, 2);
        let b_t = inkwell_ggml::ink_tensor_src(dst, 3);
        let m_t = inkwell_ggml::ink_tensor_src(dst, 4);
        let hd = inkwell_ggml::ink_tensor_ne(k_t, 0);
        let n_kv = inkwell_ggml::ink_tensor_ne(k_t, 1);
        let hkv = inkwell_ggml::ink_tensor_ne(k_t, 2);
        let nh = inkwell_ggml::ink_tensor_ne(q_t, 2);
        // k/v strides in BYTES (kernel picks elem size by kv16); q/b stay f32 elems
        let kv16 = inkwell_ggml::ink_tensor_type(k_t) == 1;
        inkwell_cuda::attn_decode_async(
            inkwell_ggml::ink_tensor_data(k_t).cast_const(),
            inkwell_ggml::ink_tensor_data(v_t).cast_const(),
            inkwell_ggml::ink_tensor_data(q_t).cast_const(),
            inkwell_ggml::ink_tensor_data(b_t).cast_const(),
            inkwell_ggml::ink_tensor_data(m_t).cast_const(),
            inkwell_ggml::ink_tensor_data(dst).cast::<f32>(),
            nh, hkv, n_kv, hd,
            inkwell_ggml::ink_tensor_nb(k_t, 1), inkwell_ggml::ink_tensor_nb(k_t, 2),
            inkwell_ggml::ink_tensor_nb(v_t, 1), inkwell_ggml::ink_tensor_nb(v_t, 2),
            inkwell_ggml::ink_tensor_nb(q_t, 2) / 4, inkwell_ggml::ink_tensor_nb(b_t, 2) / 4,
            1.0 / (hd as f32).sqrt(),
            kv16,
        );
    }
}

pub(super) struct AttnDynArgs {
    pub(super) use_split: i32,
    pub(super) allow_gqa: i32,
    pub(super) chunk_len: i32,
    pub(super) split_min: i64,
}

/// `ggml_custom_op_t` for shape-invariant fused decode attention.
/// src[0..4] mirror `attn_cb`; src[5] is the device exact-n_kv scalar.
pub fn attn_dyn_cb_addr() -> usize { attn_dyn_cb as *const () as usize }

pub(super) unsafe extern "C" fn attn_dyn_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    let a = unsafe { &*ud.cast::<AttnDynArgs>() };
    unsafe {
        inkwell_cuda::set_stream(inkwell_ggml::cuda_stream());
        let k_t = inkwell_ggml::ink_tensor_src(dst, 0);
        let v_t = inkwell_ggml::ink_tensor_src(dst, 1);
        let q_t = inkwell_ggml::ink_tensor_src(dst, 2);
        let b_t = inkwell_ggml::ink_tensor_src(dst, 3);
        let m_t = inkwell_ggml::ink_tensor_src(dst, 4);
        let nkv_t = inkwell_ggml::ink_tensor_src(dst, 5);
        let hd = inkwell_ggml::ink_tensor_ne(k_t, 0);
        let cap = inkwell_ggml::ink_tensor_ne(k_t, 1);
        let hkv = inkwell_ggml::ink_tensor_ne(k_t, 2);
        let nh = inkwell_ggml::ink_tensor_ne(q_t, 2);
        let kv16 = inkwell_ggml::ink_tensor_type(k_t) == 1;
        inkwell_cuda::attn_decode_dyn_async(
            inkwell_ggml::ink_tensor_data(k_t).cast_const(),
            inkwell_ggml::ink_tensor_data(v_t).cast_const(),
            inkwell_ggml::ink_tensor_data(q_t).cast_const(),
            inkwell_ggml::ink_tensor_data(b_t).cast_const(),
            inkwell_ggml::ink_tensor_data(m_t).cast_const(),
            inkwell_ggml::ink_tensor_data(dst).cast::<f32>(),
            nh, hkv, inkwell_ggml::ink_tensor_data(nkv_t).cast_const().cast(), hd, cap,
            inkwell_ggml::ink_tensor_nb(k_t, 1), inkwell_ggml::ink_tensor_nb(k_t, 2),
            inkwell_ggml::ink_tensor_nb(v_t, 1), inkwell_ggml::ink_tensor_nb(v_t, 2),
            inkwell_ggml::ink_tensor_nb(q_t, 2) / 4, inkwell_ggml::ink_tensor_nb(b_t, 2) / 4,
            1.0 / (hd as f32).sqrt(), kv16,
            a.use_split != 0, a.allow_gqa != 0, a.chunk_len, a.split_min,
        );
    }
}

/// Callback address for the dense quantized GEMV custom op.
#[must_use]
pub fn dense_cb_addr() -> usize { dense_cb as *const () as usize }

/// `ggml_custom_op_t` for dense quantized GEMVs (Q8_0 → dp4a i8 path).
/// src[0] = weight (quantized, device), src[1] = x (f32, device), dst = y.
pub(super) unsafe extern "C" fn dense_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, _ud: *mut std::ffi::c_void) {
    unsafe {
        inkwell_cuda::set_stream(inkwell_ggml::cuda_stream());
        let w_t = inkwell_ggml::ink_tensor_src(dst, 0);
        let x_t = inkwell_ggml::ink_tensor_src(dst, 1);
        let w = inkwell_ggml::ink_tensor_data(w_t);
        let x = inkwell_ggml::ink_tensor_data(x_t);
        let y = inkwell_ggml::ink_tensor_data(dst).cast::<f32>();
        let ncols = inkwell_ggml::ink_tensor_ne(w_t, 0) as usize;
        let nrows = inkwell_ggml::ink_tensor_ne(w_t, 1) as usize;
        match inkwell_ggml::ink_tensor_type(w_t) {
            13 => inkwell_cuda::mmvq_q5_k_i8_async(w.cast_const(), x.cast_const(), y, nrows, ncols),
            14 => inkwell_cuda::mmvq_q6_k_i8_async(w.cast_const(), x.cast_const(), y, nrows, ncols),
            _ => inkwell_cuda::mmvq_q8_0_i8_async(w.cast_const(), x.cast_const(), y, nrows, ncols),
        }
    }
}

#[cfg(test)]
mod block_input_tests {
    use super::load::clamp_pin_copy_threads;
    use super::{
        kv::{fill_mask_into, fill_rel_pos_into, plan_visits, RelGeo, VisitPlan},
        stepprof::{stepprof_push, StepProfRow, STEP_PROF_MAX_ROWS, STEP_PROF_ROWS},
        slice_mut, HostScratch, NT,
    };
    use inkwell_core::InklingConfig;
    use std::hint::black_box;

    /// The shipped ring (`swa = 1024`) is too wide to eyeball in a test, so the
    /// same geometry runs with an 8-slot ring.
    pub(super) fn geo() -> RelGeo {
        RelGeo { swa: 8, rel_extent: 1024, swa_oracle: false, swa_legacy_min: false }
    }

    /// Full attention: the distance back from the query, `0` past the written
    /// rows, clamped to `rel_extent`.
    #[test]
    pub(super) fn rel_pos_full_attention_counts_back_from_the_query() {
        let g = geo();
        for pos in [0i64, 7, 8, 13] {
            let mut v = vec![0i32; (pos + 1) as usize];
            fill_rel_pos_into(&mut v, g, false, pos, pos + 1);
            let want: Vec<i32> = (0..=pos)
                .map(|j| i32::try_from(pos - j).expect("fits i32"))
                .collect();
            assert_eq!(v, want, "pos={pos}");
        }
        // padding past `raw` is harmlessly 0 (its mask column is -inf)
        let mut v = vec![-1i32; 6];
        fill_rel_pos_into(&mut v, g, false, 2, 3);
        assert_eq!(v, [2, 1, 0, 0, 0, 0]);
        // clamped to rel_extent: distances 9, 8, 7 all cap at 1
        let mut v = vec![0i32; 3];
        fill_rel_pos_into(&mut v, RelGeo { rel_extent: 1, ..g }, false, 9, 10);
        assert_eq!(v, [1, 1, 1]);
    }

    /// Sliding window: the distance wraps with the ring. `swa - 1` is the last
    /// position with no wrap, `swa` the first with one, `swa + 5` five later.
    #[test]
    pub(super) fn rel_pos_sliding_window_follows_the_ring() {
        let g = geo();
        let mut v = vec![0i32; 8];
        fill_rel_pos_into(&mut v, g, true, 3, 4);
        assert_eq!(v, [3, 2, 1, 0, 0, 0, 0, 0], "ring still filling");

        let mut v = vec![0i32; 8];
        fill_rel_pos_into(&mut v, g, true, 7, 8);
        assert_eq!(v, [7, 6, 5, 4, 3, 2, 1, 0], "exactly full at swa - 1");

        let mut v = vec![0i32; 8];
        fill_rel_pos_into(&mut v, g, true, 8, 8);
        assert_eq!(v, [0, 7, 6, 5, 4, 3, 2, 1], "slot 0 wrapped at swa");

        let mut v = vec![0i32; 8];
        fill_rel_pos_into(&mut v, g, true, 13, 8);
        assert_eq!(v, [5, 4, 3, 2, 1, 0, 7, 6], "still wrapped at swa + 5");

        // oracle mode is not a ring: the position itself, and `swa` slots of it
        let o = RelGeo { swa_oracle: true, ..g };
        let mut v = vec![0i32; 4];
        fill_rel_pos_into(&mut v, o, true, 13, 14);
        assert_eq!(v, [13, 12, 11, 10]);
    }

    /// Full-attention mask: `-inf` on unwritten rows, `0` on the sink column.
    #[test]
    pub(super) fn mask_full_attention_hides_padding_and_keeps_the_sink_column() {
        let g = geo();
        let mut m = vec![0f32; 6];
        fill_mask_into(&mut m, g, false, 2, 3);
        assert_eq!(m, [0.0, 0.0, 0.0, f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0]);

        // dynamic n_kv: the vector is exactly as wide as the written rows
        let mut m = vec![f32::NEG_INFINITY; 4];
        fill_mask_into(&mut m, g, false, 2, 3);
        assert_eq!(m, [0.0, 0.0, 0.0, 0.0]);

        // position 0 sees only its own row
        let mut m = vec![0f32; 3];
        fill_mask_into(&mut m, g, false, 0, 1);
        assert_eq!(m, [0.0, f32::NEG_INFINITY, 0.0]);
    }

    /// Sliding-window mask: unfilled slots are `-inf` until the ring is full,
    /// and the sink column is always `0`.
    #[test]
    pub(super) fn mask_sliding_window_hides_unfilled_slots() {
        let g = geo();
        let mut m = vec![0f32; 9];
        fill_mask_into(&mut m, g, true, 3, 4);
        assert_eq!(m, [0.0, 0.0, 0.0, 0.0,
                       f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY,
                       0.0], "only the 4 written rows are visible");

        for pos in [7i64, 8, 13] {
            let mut m = vec![f32::NEG_INFINITY; 9];
            fill_mask_into(&mut m, g, true, pos, 8);
            assert!(m.iter().all(|&x| x == 0.0), "full ring at pos={pos}: {m:?}");
        }
    }

    /// `step_block` fills eight tiles' worth of payload per block. Every buffer
    /// must keep its allocation across blocks, or the reuse buys nothing.
    #[test]
    pub(super) fn host_scratch_buffers_are_reused_across_blocks() {
        let g = geo();
        let (n_full, n_swa) = (4096usize, 8usize);
        let mut s = HostScratch::default();
        let mut caps: Option<[usize; 5]> = None;
        for round in 0..8i64 {
            for _ in 0..NT {
                let rp = slice_mut(&mut s.rel_pos, n_full);
                fill_rel_pos_into(rp, g, false, round, round + 1);
                let mk = slice_mut(&mut s.mask, n_full + 1);
                fill_mask_into(mk, g, false, round, round + 1);
                // the narrow ring-sized vector of the same token must reuse the
                // wide allocation instead of re-zeroing it
                let rp = slice_mut(&mut s.rel_pos, n_swa);
                fill_rel_pos_into(rp, g, true, round, 8);
                let mk = slice_mut(&mut s.mask, n_swa + 1);
                fill_mask_into(mk, g, true, round, 8);
            }
            slice_mut(&mut s.tau, NT).fill(0.0);
            slice_mut(&mut s.embd_rows, 2304 * NT).fill(0.0);
            s.row(2304).fill(0.0);
            let now = [s.rel_pos.capacity(), s.mask.capacity(), s.tau.capacity(),
                       s.embd_rows.capacity(), s.host_row.capacity()];
            match caps {
                None => caps = Some(now),
                Some(first) => assert_eq!(first, now, "reallocation in round {round}"),
            }
        }
        // high-water mark: a narrow fill after a wide one must not shrink
        assert_eq!(s.rel_pos.len(), n_full, "the buffer keeps its widest fill");
        assert_eq!(s.mask.len(), n_full + 1);
    }

    /// `INKWELL_PIN_COPY_THREADS` spawns that many loader threads, so it has to
    /// be clamped: the default is 1 and a typo cannot become a thread bomb.
    #[test]
    pub(super) fn pin_copy_threads_are_clamped() {
        assert_eq!(clamp_pin_copy_threads(None, 8), 1, "unset means one thread");
        assert_eq!(clamp_pin_copy_threads(Some(1), 8), 1);
        assert_eq!(clamp_pin_copy_threads(Some(4), 8), 4);
        assert_eq!(clamp_pin_copy_threads(Some(8), 8), 8);
        assert_eq!(clamp_pin_copy_threads(Some(100_000), 8), 8);
        assert_eq!(clamp_pin_copy_threads(Some(0), 8), 1, "0 workers would copy nothing");
        assert_eq!(clamp_pin_copy_threads(Some(3), 0), 1, "degenerate ceiling");
    }

    /// `INKWELL_STEPPROF` collects a row per token; a long run must not grow the
    /// table without bound.
    #[test]
    pub(super) fn stepprof_rows_are_capped() {
        for i in 0..STEP_PROF_MAX_ROWS + 16 {
            stepprof_push(StepProfRow { marshal: i as u64, ..StepProfRow::default() });
        }
        let n = STEP_PROF_ROWS.lock().expect("stepprof mutex").len();
        assert_eq!(n, STEP_PROF_MAX_ROWS, "the table stopped at the cap");
    }

    /// The visit plan drives the graph build, `step_block` and prefill: it has
    /// to reproduce `plan_visits` for any layer/loop layout, not just 24/6/18/3.
    #[test]
    pub(super) fn visit_plan_matches_plan_visits_for_any_layout() {
        let base = InklingConfig::rexl3();
        for (n_layer, start, end, n_loop) in
            [(24u32, 6u32, 18u32, 3u32), (12, 4, 8, 2), (16, 2, 14, 1), (10, 0, 10, 4)]
        {
            let mut cfg = base.clone();
            cfg.n_layer = n_layer;
            cfg.loop_start = start;
            cfg.loop_end = end;
            cfg.n_loop = n_loop;
            cfg.validate().expect("test config is valid");

            let plan = VisitPlan::new(&cfg);
            let visits = plan_visits(&cfg);
            assert_eq!(plan.len(), visits.len(), "{n_layer}/{start}/{end}/{n_loop}");
            assert_eq!(plan.len(), cfg.n_visits() as usize);
            assert_eq!(plan.layers().collect::<Vec<_>>(),
                visits.iter().map(|&(il, _)| il).collect::<Vec<_>>(),
                "layer order");
            let mut slots: Vec<usize> = visits.iter().map(|&(_, s)| s).collect();
            slots.sort_unstable();
            assert_eq!(slots, (0..plan.len()).collect::<Vec<_>>(), "one KV slot per visit");
        }
    }

    /// `#[ignore]` microbenchmark: the per-block payload `step_block` used to
    /// heap-allocate (one `Vec` per input tensor, for every one of the NT tiles)
    /// against filling the reused [`HostScratch`].
    ///
    /// `cargo test --release -p inkwell-run --lib -- --ignored --nocapture`
    #[test]
    #[ignore = "microbenchmark: run with --release --ignored --nocapture"]
    pub(super) fn bench_block_staging_allocating_vs_reused() {
        const CTX: usize = 4096;
        const ROUNDS: usize = 2_000;
        const REPS: usize = 3;
        let g = RelGeo { swa: 1024, rel_extent: 1024, swa_oracle: false, swa_legacy_min: false };
        let ctx = CTX as i64;

        // Per tile: [swa rel_pos, swa mask, full rel_pos, full mask, embd row].
        let widths = [1024usize, 1025, CTX, CTX + 1, 2304];
        let bytes: usize = widths.iter().sum::<usize>() * 4 * NT;

        let mut alloc_best = f64::MAX;
        let mut reuse_best = f64::MAX;
        for _ in 0..REPS {
            // Old shape: a fresh Vec per tile per input.
            let mut sink = 0usize;
            let t = std::time::Instant::now();
            for round in 0..ROUNDS {
                let pos = 1000 + round as i64;
                for j in 0..NT {
                    let ppos = pos + j as i64;
                    for (nk, is_swa, raw) in
                        [(1024usize, true, g.swa_positions(ppos + 1)), (CTX, false, ppos + 1)]
                    {
                        let mut rp = vec![0i32; nk];
                        fill_rel_pos_into(&mut rp, g, is_swa, ppos, raw);
                        let mut mk = vec![0f32; nk + 1];
                        fill_mask_into(&mut mk, g, is_swa, ppos, raw);
                        black_box(&rp);
                        black_box(&mk);
                        sink = sink.wrapping_add(rp[0] as usize ^ rp[nk - 1] as usize)
                            .wrapping_add(mk[0].to_bits() as usize ^ mk[nk].to_bits() as usize);
                    }
                    let mut row = vec![0f32; 2304];
                    row[0] = ppos as f32;
                    black_box(&row);
                    sink = sink.wrapping_add(row[0].to_bits() as usize);
                }
                let tau: Vec<f32> = (0..NT).map(|j| (pos + j as i64) as f32).collect();
                sink = sink.wrapping_add(tau[NT - 1].to_bits() as usize);
            }
            alloc_best = alloc_best.min(t.elapsed().as_secs_f64());
            black_box(sink);

            // New shape: the same fills into buffers reused by every tile.
            let mut scratch = HostScratch::default();
            let mut sink = 0usize;
            let t = std::time::Instant::now();
            for round in 0..ROUNDS {
                let pos = 1000 + round as i64;
                for j in 0..NT {
                    let ppos = pos + j as i64;
                    for (nk, is_swa, raw) in
                        [(1024usize, true, g.swa_positions(ppos + 1)), (CTX, false, ppos + 1)]
                    {
                        let rp = slice_mut(&mut scratch.rel_pos, nk);
                        fill_rel_pos_into(rp, g, is_swa, ppos, raw);
                        let mk = slice_mut(&mut scratch.mask, nk + 1);
                        fill_mask_into(mk, g, is_swa, ppos, raw);
                        black_box(&rp);
                        black_box(&mk);
                        sink = sink.wrapping_add(rp[0] as usize ^ rp[nk - 1] as usize)
                            .wrapping_add(mk[0].to_bits() as usize ^ mk[nk].to_bits() as usize);
                    }
                    let row = scratch.row(2304);
                    row[0] = ppos as f32;
                    black_box(&row);
                    sink = sink.wrapping_add(row[0].to_bits() as usize);
                }
                let tau = slice_mut(&mut scratch.tau, NT);
                for (j, slot) in tau.iter_mut().enumerate() { *slot = (pos + j as i64) as f32; }
                sink = sink.wrapping_add(tau[NT - 1].to_bits() as usize);
            }
            reuse_best = reuse_best.min(t.elapsed().as_secs_f64());
            black_box(sink);
        }

        eprintln!(
            "BENCH block staging: {ROUNDS} blocks x {NT} tiles x ctx {ctx} ({bytes} B/block), best of {REPS}: \
             allocating {:.1}ms | HostScratch {:.1}ms | per block {:.2}us vs {:.2}us | speedup {:.2}x",
            alloc_best * 1e3, reuse_best * 1e3,
            alloc_best * 1e6 / ROUNDS as f64, reuse_best * 1e6 / ROUNDS as f64,
            alloc_best / reuse_best.max(f64::MIN_POSITIVE));
        assert!(reuse_best < alloc_best, "reusing the buffers must beat allocating per tile");
    }
}
