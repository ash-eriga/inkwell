//! Forward passes for DSpark MTP: `ctx_append` and autoregressive `propose`.

use inkwell_core::{Error, Result};
use inkwell_cuda::inkling::spec as sk;
use inkwell_cuda::{exl3, sys, CudaStream, DeviceSlice};

use super::super::chunk::dp4a_xh_elems;
use super::super::helpers::rms_ng;
use super::super::weights::{erng, Exl3W, Up};
use super::load::MtpDrafter;
use super::{EPS, FF, H, HD, LOGITS_PAD, NKV, N_LAYERS, NH, RANK, THETA, VOCAB, WINDOW};

/// Rows per launch of the prefill context append, and the fewest it takes.
const CTX_PF_ROWS: usize = 64;
const CTX_PF_MIN_ROWS: usize = 16;
/// Its layout inside `t_part`, in f32s: `[u | xh | t | k | v]`.
const CTX_PF_KV: usize = CTX_PF_ROWS * NKV * HD;
const CTX_PF_XH: usize = CTX_PF_ROWS * H;
const CTX_PF_T: usize = CTX_PF_XH + dp4a_xh_elems(CTX_PF_ROWS, H);
const CTX_PF_K: usize = CTX_PF_T + CTX_PF_KV;
const CTX_PF_V: usize = CTX_PF_K + CTX_PF_KV;
const _: () = assert!(CTX_PF_V + CTX_PF_KV <= 4 * LOGITS_PAD, "context prefill overruns t_part");

impl MtpDrafter {
    pub(in crate::inkling) fn reset(&mut self) {
        self.ctx_pos = 0;
    }

    /// Run one EXL3 weight over `rows` consecutive input rows using the single
    /// shared scratch buffer and the NVCC `exl3_spec_cubin` / `ch2nopless` kernels.
    fn exl3_forward(
        &self,
        w: &Exl3W,
        x: &DeviceSlice,
        y: &DeviceSlice,
        rows: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        exl3_rows(w, x, y, rows, [&self.xh, &self.t_part, &self.ctr], stream)
    }
}

/// Run one EXL3 weight over `rows` consecutive input rows, at most four per
/// launch, with caller-owned `[xh, t_part, ctr]` scratch. Output rows are
/// `w.n` apart. Shared by both model drafters.
pub(in crate::inkling) fn exl3_rows(
    w: &Exl3W,
    x: &DeviceSlice,
    y: &DeviceSlice,
    rows: usize,
    [xh, t_part, ctr]: [&DeviceSlice; 3],
    stream: &CudaStream,
) -> Result<()> {
    let kk = i32::from(w.rate.ka) * 2 + i32::from(w.rate.halfk);
    let sf_ok = (3..=8).contains(&kk) || kk == 10;
    let mut done = 0usize;
    while done < rows {
        let rem = rows - done;
        let ch = rem.min(4);
        let xs = erng(x, done * w.k, ch * w.k);
        let ys = erng(y, done * w.n, ch * w.n);
        if sf_ok && ch >= 2 {
            let xh_s = erng(xh, 0, ch * w.k);
            exl3::had_in_b(&xs, &w.suh, &xh_s, w.k, ch, stream)?;
            let nky = if w.n >= 32_768 { 1 } else { w.nky.min(4) };
            let t_s = erng(t_part, 0, ch * nky * w.n);
            sk::dense_gemv_sf_ch2_b(
                &w.trel, &xh_s, &w.svh, &ys, &t_s, ctr,
                w.k, w.n, w.rate, nky, ch, stream,
            )?;
        } else if sf_ok && w.k <= 3072 {
            let xh_s = erng(xh, 0, w.k);
            exl3::had_in(&xs, &w.suh, &xh_s, w.k, stream)?;
            let nky = if w.n >= 32_768 { 1 } else { w.nky };
            let t_s = erng(t_part, 0, nky * w.n);
            exl3::dense_gemv_sf_ch2(
                &w.trel, &xh_s, &w.svh, &ys, &t_s, ctr,
                w.k, w.n, w.rate, nky, stream,
            )?;
        } else {
            for r in 0..ch {
                let xr = erng(&xs, r * w.k, w.k);
                let yr = erng(&ys, r * w.n, w.n);
                w.forward(&xr, xh, t_part, &yr, stream)?;
            }
        }
        done += ch;
    }
    Ok(())
}

impl MtpDrafter {
    /// Fused multi-projection EXL3 forward (`q/k/v`, `gate/up`, `kctx/vctx`)
    /// sharing the same input matrix `x` via `sk::dense_gemv_batchf_b` when
    /// `rows >= 2`. Falls back cleanly to serial `exl3_forward` otherwise.
    fn exl3_forward_batch(
        &self,
        projs: &[(&Exl3W, &DeviceSlice)],
        x: &DeviceSlice,
        rows: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let mut done = 0usize;
        while done < rows {
            let ch = (rows - done).min(4);
            let can_fuse = ch >= 2
                && projs.len() <= 3
                && projs.iter().all(|(w, _)| {
                    let kk = i32::from(w.rate.ka) * 2 + i32::from(w.rate.halfk);
                    ((3..=8).contains(&kk) || kk == 10) && w.k <= 3072 && w.n < 32_768
                });
            if can_fuse {
                let mut xh_off = 0usize;
                let mut t_off = 0usize;
                let mut bprojs = Vec::with_capacity(projs.len());
                for (z, &(w, y)) in projs.iter().enumerate() {
                    let xs = erng(x, done * w.k, ch * w.k);
                    let ys = erng(y, done * w.n, ch * w.n);
                    let xh_s = erng(&self.xh, xh_off, ch * w.k);
                    exl3::had_in_b(&xs, &w.suh, &xh_s, w.k, ch, stream)?;
                    let nky = w.nky.min(4);
                    let t_s = erng(&self.t_part, t_off, ch * nky * w.n);
                    let ctr_s = erng(&self.ctr, z * 512, 512);
                    let (tk, tn) = exl3::proj_shape(w.k, w.n)?;
                    bprojs.push(exl3::DenseGemvProj {
                        trel: w.trel.as_const_ptr().cast(),
                        xh: xh_s.as_f32(),
                        svh: w.svh.as_const_ptr().cast(),
                        y: ys.as_f32(),
                        t: t_s.as_f32(),
                        ctr: ctr_s.as_ptr().cast(),
                        tk,
                        tn,
                        ka: i32::from(w.rate.ka),
                        halfk: i32::from(w.rate.halfk),
                        nky: i32::try_from(nky).unwrap_or(1),
                        nb: (tn + 7) / 8,
                    });
                    xh_off += ch * w.k;
                    t_off += ch * nky * w.n;
                }
                if let Some(args) = exl3::DenseGemvBatchArgs::build(&bprojs) {
                    sk::dense_gemv_batchf_b(&args, ch, stream)?;
                    done += ch;
                    continue;
                }
            }
            for &(w, y) in projs {
                let xs = erng(x, done * w.k, ch * w.k);
                let ys = erng(y, done * w.n, ch * w.n);
                self.exl3_forward(w, &xs, &ys, ch, stream)?;
            }
            done += ch;
        }
        Ok(())
    }

    /// Context K/V for `rows` (`16..=64`) feature rows through the prefill
    /// GEMM, using `t_part` as scratch. Its Q8 inputs round differently from
    /// the GEMV path; that can only change drafts, which the target verifies.
    fn ctx_append_prefill(
        &self,
        f_sub: &DeviceSlice,
        feat_stride: usize,
        rows: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        const N: usize = NKV * HD;
        let pos0 = self.ctx_pos;
        let u = erng(&self.t_part, 0, rows * H);
        let xh = erng(&self.t_part, CTX_PF_XH, dp4a_xh_elems(rows, H));
        let t = erng(&self.t_part, CTX_PF_T, rows * N);
        let k_out = erng(&self.t_part, CTX_PF_K, rows * N);
        let v_out = erng(&self.t_part, CTX_PF_V, rows * N);
        for ly in &self.layers {
            sk::mtp_dflare_mix_norm(
                f_sub, feat_stride, H, &ly.alpha4, ly.dflare_norm.as_ref(),
                &u, rows, H, EPS, stream,
            )?;
            for (w, out) in [(&ly.kctx, &k_out), (&ly.vctx, &v_out)] {
                exl3::had_in_gemm_pf(&u, &w.suh, &w.trel, &xh, &t, rows, H, N, w.rate, stream)?;
                exl3::had_out_pf(&t, &w.svh, out, rows, N, stream)?;
            }
            sk::mtp_qk_norm_rope(&k_out, &ly.k_norm_ctx, pos0, rows, NKV, HD, THETA, EPS, stream)?;
            sk::mtp_kv_append_f16(&k_out, &ly.kc, pos0, rows, ly.cap, NKV, HD, stream)?;
            sk::mtp_kv_append_f16(&v_out, &ly.vc, pos0, rows, ly.cap, NKV, HD, stream)?;
        }
        Ok(())
    }

    /// Append `n_rows` committed target feature rows (`[4][feat_stride]`,
    /// row stride `H`) into the MTP FP16 KV caches and update `tap_last`.
    pub(in crate::inkling) fn ctx_append(
        &mut self,
        feats: &DeviceSlice,
        feat_stride: usize,
        n_rows: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if n_rows == 0 {
            return Ok(());
        }
        let mut off = 0usize;
        while off < n_rows {
            let rem = n_rows - off;
            let f_sub = erng(feats, off * H, feats.len() / 4 - off * H);
            if rem >= CTX_PF_MIN_ROWS && exl3::pf_dp4a_enabled() {
                let rows = rem.min(CTX_PF_ROWS);
                self.ctx_append_prefill(&f_sub, feat_stride, rows, stream)?;
                self.ctx_pos += rows;
                off += rows;
                continue;
            }
            let chunk = rem.min(4);
            let pos0 = self.ctx_pos;
            for l in 0..N_LAYERS {
                let ly = &self.layers[l];
                sk::mtp_dflare_mix_norm(
                    &f_sub, feat_stride, H, &ly.alpha4, ly.dflare_norm.as_ref(),
                    &self.ctx_u, chunk, H, EPS, stream,
                )?;
                self.exl3_forward_batch(
                    &[(&ly.kctx, &self.ctx_k), (&ly.vctx, &self.ctx_v)],
                    &self.ctx_u,
                    chunk,
                    stream,
                )?;
                sk::mtp_qk_norm_rope(&self.ctx_k, &ly.k_norm_ctx, pos0, chunk, NKV, HD, THETA, EPS, stream)?;
                sk::mtp_kv_append_f16(&self.ctx_k, &ly.kc, pos0, chunk, ly.cap, NKV, HD, stream)?;
                sk::mtp_kv_append_f16(&self.ctx_v, &ly.vc, pos0, chunk, ly.cap, NKV, HD, stream)?;
            }
            self.ctx_pos += chunk;
            off += chunk;
        }
        // Snapshot the last appended row into `tap_last` for the next propose.
        let last = n_rows - 1;
        for t in 0..4 {
            let src = erng(feats, t * feat_stride + last * H, H);
            let dst = erng(&self.tap_last, t * H, H);
            sys::memcpy_async(
                dst.as_ptr().cast(),
                src.as_const_ptr().cast(),
                H * 4,
                sys::MEMCPY_D2D,
                stream.raw(),
            )?;
        }
        Ok(())
    }

    /// Run the 3-layer DSpark transformer body for `anchor` + `nb - 1` mask
    /// positions and reset the Markov GRU state before step 1.
    #[expect(clippy::too_many_arguments, reason = "borrows target embeddings without copying")]
    pub(super) fn run_body(
        &self,
        anchor: u32,
        nb: usize,
        target_embed: &[u8],
        target_embed_off: usize,
        target_tok_norm: &[f32],
        up: &mut Up,
        stream: &CudaStream,
    ) -> Result<()> {
        let eoff = target_embed_off + anchor as usize * 4608;
        let erow = target_embed
            .get(eoff..eoff + 4608)
            .ok_or_else(|| Error::Invalid(format!("mtp anchor embed {anchor} OOB")))?;
        let mut raw_emb = [0f32; H];
        widen_bf16(erow, &mut raw_emb);
        let mut normed = [0f32; H];
        rms_ng(&raw_emb, &mut normed);
        for (v, w) in normed.iter_mut().zip(target_tok_norm) {
            *v *= w;
        }
        let mut x_rows = [self.mask_embed.as_slice(); 8];
        x_rows[0] = &normed;
        upload_rows(up, stream, &self.x_buf, &x_rows[..nb])?;

        let c = self.ctx_pos;
        for l in 0..N_LAYERS {
            let ly = &self.layers[l];
            let res_in = (l > 0).then_some(&self.res_buf);
            sk::mtp_add_rmsnorm(
                &self.x_buf, res_in, &ly.in_ln, &self.h_buf,
                Some(&self.res_buf), nb, H, EPS, stream,
            )?;
            self.exl3_forward_batch(
                &[(&ly.q, &self.q_buf), (&ly.k, &self.k_buf), (&ly.v, &self.v_buf)],
                &self.h_buf,
                nb,
                stream,
            )?;
            sk::mtp_qk_norm_rope(&self.q_buf, &ly.q_norm, c, nb, NH, HD, THETA, EPS, stream)?;
            sk::mtp_qk_norm_rope(&self.k_buf, &ly.k_norm, c, nb, NKV, HD, THETA, EPS, stream)?;
            let lo_all = c.saturating_sub(ly.cap);
            let win_lo = if l == 1 { lo_all } else { c.saturating_sub(WINDOW).max(lo_all) };
            sk::mtp_gqa3_attn_f16(
                &self.q_buf, &ly.kc, &ly.vc, &self.k_buf, &self.v_buf, &self.att_buf,
                c, win_lo, ly.cap, nb, NKV, NH / NKV, HD, stream,
            )?;
            self.exl3_forward(&ly.o, &self.att_buf, &self.o_buf, nb, stream)?;
            sk::mtp_add_rmsnorm(
                &self.o_buf, Some(&self.res_buf), &ly.post_ln, &self.h_buf,
                Some(&self.res_buf), nb, H, EPS, stream,
            )?;
            self.exl3_forward_batch(
                &[(&ly.gate, &self.g_buf), (&ly.up, &self.u_buf)],
                &self.h_buf,
                nb,
                stream,
            )?;
            sk::mtp_silu_mul(&self.g_buf, &self.u_buf, &self.act_buf, nb * FF, stream)?;
            self.exl3_forward(&ly.down, &self.act_buf, &self.x_buf, nb, stream)?;
        }
        sk::mtp_add_rmsnorm(
            &self.x_buf, Some(&self.res_buf), &self.final_norm, &self.hid_buf,
            None, nb, H, EPS, stream,
        )?;
        sk::mtp_dflare_mix_norm(
            &self.tap_last, H, H, &self.alpha4_f, self.dflare_norm_f.as_ref(),
            &self.f_buf, 1, H, EPS, stream,
        )?;
        sys::memset_async(self.m_state.as_ptr().cast(), 0, RANK * 4, stream.raw())
    }

    /// Run one autoregressive Markov GRU step and project into `self.m_logits`
    /// (pre-softcap).
    pub(super) fn step_markov_logits(
        &self,
        prev: u32,
        step_i: usize,
        target_unembed: &Exl3W,
        up: &mut Up,
        stream: &CudaStream,
    ) -> Result<()> {
        let row = (prev as usize).min(self.markov_w1_rows - 1);
        let off = self.markov_w1_off + row * RANK * 2;
        let raw_w1 = self
            .st_mmap
            .get(off..off + RANK * 2)
            .ok_or_else(|| Error::Invalid("mtp markov_w1 row OOB".into()))?;
        let mut w1_f32 = [0f32; RANK];
        widen_bf16(raw_w1, &mut w1_f32);
        upload_rows(up, stream, &self.m_w1, &[&w1_f32])?;
        let hid_i = erng(&self.hid_buf, step_i * H, H);
        sk::mtp_markov_pack(&self.m_state, &self.m_w1, &hid_i, &self.f_buf, &self.m_rnn_in, RANK, H, stream)?;
        self.exl3_forward(&self.rnn_proj, &self.m_rnn_in, &self.m_raw, 1, stream)?;
        sk::mtp_markov_gru(&self.m_raw, &self.rnn_bias, &self.m_state, &self.m_lat, RANK, stream)?;
        self.exl3_forward(&self.hidden_out, &self.m_lat, &self.m_ho, 1, stream)?;
        sk::mtp_add_bias_res(&self.m_ho, &self.ho_bias, &hid_i, &self.m_u2, H, stream)?;
        self.exl3_forward(target_unembed, &self.m_u2, &self.m_logits, 1, stream)
    }

    /// Draft up to `max_k` greedy tokens from `anchor` using `tap_last` and
    /// target's already-resident `unembed` + `embed` mmap.
    #[expect(clippy::too_many_arguments, reason = "borrows target embeddings and unembed without copying")]
    pub(in crate::inkling) fn propose(
        &self,
        anchor: u32,
        max_k: usize,
        nb_override: usize,
        conf_ths: [f32; 3],
        target_embed: &[u8],
        target_embed_off: usize,
        target_tok_norm: &[f32],
        target_unembed: &Exl3W,
        softcap: f32,
        up: &mut Up,
        stream: &CudaStream,
    ) -> Result<Vec<u32>> {
        let k = max_k.min(self.max_nb - 1);
        if k == 0 {
            return Ok(Vec::new());
        }
        let nb = nb_override.clamp(k + 1, self.max_nb);
        self.run_body(anchor, nb, target_embed, target_embed_off, target_tok_norm, up, stream)?;

        let mut prev = anchor;
        let mut drafts = Vec::with_capacity(k);
        for i in 1..=k {
            self.step_markov_logits(prev, i, target_unembed, up, stream)?;
            sk::mtp_argmax_prob(
                &self.m_logits,
                VOCAB,
                softcap,
                Some((&self.m_part_val, &self.m_part_idx, &self.m_part_sum)),
                &self.m_arg_id,
                &self.m_arg_prob,
                stream,
            )?;
            let pin_ptr = self.arg_pin.as_ptr();
            sys::memcpy_async(
                pin_ptr.cast(),
                self.m_arg_id.as_const_ptr().cast(),
                4,
                sys::MEMCPY_D2H,
                stream.raw(),
            )?;
            // SAFETY: `arg_pin` is an 8-byte pinned allocation; second u32 holds prob.
            let prob_dst = unsafe { pin_ptr.add(4) };
            sys::memcpy_async(
                prob_dst.cast(),
                self.m_arg_prob.as_const_ptr().cast(),
                4,
                sys::MEMCPY_D2H,
                stream.raw(),
            )?;
            self.arg_ev.record(stream)?;
            self.arg_ev.synchronize()?;
            // SAFETY: `arg_ev` completed above and `arg_pin` covers 8 bytes.
            let out_bytes = unsafe { std::slice::from_raw_parts(pin_ptr, 8) };
            prev = u32::from_le_bytes([out_bytes[0], out_bytes[1], out_bytes[2], out_bytes[3]]);
            let prob = f32::from_le_bytes([out_bytes[4], out_bytes[5], out_bytes[6], out_bytes[7]]);
            let step_th = conf_ths[(i - 1).min(2)];
            if step_th > 0.0 && prob < step_th {
                break;
            }
            drafts.push(prev);
        }
        up.ring.reset();
        Ok(drafts)
    }
}

fn widen_bf16(src: &[u8], dst: &mut [f32]) {
    for (out, c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
        *out = f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16);
    }
}

/// Write `rows` back to back into the pinned ring and queue their upload.
fn upload_rows(up: &mut Up, stream: &CudaStream, dst: &DeviceSlice, rows: &[&[f32]]) -> Result<()> {
    let n = rows.iter().map(|r| r.len() * 4).sum::<usize>();
    let mut pin = up.ring.alloc(n)?;
    let words = pin.as_mut_slice()[..n].as_chunks_mut::<4>().0;
    for (out, v) in words.iter_mut().zip(rows.iter().copied().flatten()) {
        *out = v.to_le_bytes();
    }
    sys::memcpy_async(dst.as_ptr().cast(), pin.ptr().cast(), n, sys::MEMCPY_H2D, stream.raw())?;
    Ok(())
}
