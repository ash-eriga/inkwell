use inkwell_core::Result;
use inkwell_cuda::{exl3, inkling as ink, sys, DeviceSlice};
use inkwell_cuda::kernels::lora_add_gated_f32;
use super::InklingEngine;
use super::ffi::inkwell_conv_post;
use super::weights::erng;
use super::staging::{ST_TAU, ST_NKV, ST_KVOFF};
use super::helpers::ATTN_SCALE;

/// Run the fused dense attention batch when it fits the 512-block ABI, or
/// fall back to the bit-identical per-projection path when it cannot.
fn run_dense_batch_or_fallback<F, G>(
    projs: &[exl3::DenseGemvProj],
    run_fused: F,
    run_fallback: G,
) -> Result<()>
where
    F: FnOnce(&exl3::DenseGemvBatchArgs) -> Result<()>,
    G: FnOnce() -> Result<()>,
{
    if let Some(args) = exl3::DenseGemvBatchArgs::build(projs) {
        run_fused(&args)
    } else {
        run_fallback()
    }
}

impl InklingEngine {
    /// Context limit across full-attention visits (excluding wrapped SWA rings).
    pub(super) fn context_cap(&self) -> usize {
        self.visits
            .iter()
            .zip(&self.kv_cap)
            .filter(|((layer, _), _)| self.cfg.is_full_attn(*layer))
            .map(|(_, &c)| c)
            .fold(self.max_ctx, usize::min)
    }

    /// Attention segment: staged inputs (+tau) -> five projections -> dynamic
    /// taps -> fused prep -> split attention (live `n_kv` through `nkv_dev`,
    /// ring start `row0` through `kvoff_dev` for SWA) -> wo projection ->
    /// post-conv into the device residual.
    ///
    /// `use_dnk` selects the graph-stable form (capacity grid and live `n_kv`
    /// through `nkv_dev`). SWA always uses the full ring buffer with `d_row0`
    /// through split attention.
    #[allow(
        clippy::too_many_lines,
        clippy::fn_params_excessive_bools,
        clippy::too_many_arguments
    )]
    #[expect(clippy::too_many_lines, reason = "one linear attention pipeline; splitting it would hide the data flow")]
    pub(super) fn seg_attn_build(
        &mut self,
        v: usize,
        layer_ix: usize,
        is_swa: bool,
        shared_swa: bool,
        cap: usize,
        bstride: usize,
        nkv_live: usize,
        use_dnk: bool,
    ) -> Result<()> {
        let stream = &self.stream;
        let kin = if shared_swa { &self.sc.in0 } else { &self.sc.in1 };
        let vin = if shared_swa { &self.sc.in0 } else { &self.sc.in2 };
        // token mode: the scalars live in this visit's slice of the
        // once-per-token `tok_dev` upload; the kernels dereference the
        // slice, so no per-visit H2D nodes ride the graph. The shared
        // single-value buffers belong to the per-visit graphs, which the
        // host rewrites between launches.
        let tok_tau = erng(&self.tok_dev, v * 4, 1);
        let tok_nkv = erng(&self.tok_dev, v * 4 + 1, 1);
        let tok_kvoff = erng(&self.tok_dev, v * 4 + 2, 1);
        let tau_ref = if self.token_mode { &tok_tau } else { &self.sc.tau_dev };
        let nkv_ref = if self.token_mode { &tok_nkv } else { &self.nkv_dev };
        let kvoff_ref = if self.token_mode { &tok_kvoff } else { &self.kvoff_dev };
        if !self.token_mode {
            if is_swa {
                sys::memcpy_async(
                    self.kvoff_dev.as_ptr().cast(),
                    self.stage.src(ST_KVOFF).cast(),
                    4,
                    sys::MEMCPY_H2D,
                    stream.raw(),
                )?;
            } else {
                sys::memcpy_async(
                    self.sc.tau_dev.as_ptr().cast(),
                    self.stage.src(ST_TAU).cast(),
                    4,
                    sys::MEMCPY_H2D,
                    stream.raw(),
                )?;
            }
            if use_dnk {
                sys::memcpy_async(
                    self.nkv_dev.as_ptr().cast(),
                    self.stage.src(ST_NKV).cast(),
                    4,
                    sys::MEMCPY_H2D,
                    stream.raw(),
                )?;
            }
        }
        let g = &self.ws.glue[layer_ix];
        let wq = &self.ws.exl3[layer_ix][0];
        let wk = &self.ws.exl3[layer_ix][1];
        let wv = &self.ws.exl3[layer_ix][2];
        let wr = &self.ws.exl3[layer_ix][3];
        let wg = &self.ws.exl3[layer_ix][5];
        // fused dense path (origin/master's batchf): one merged had_in and one
        // batched gemv+had_out launch for the five same-K projections; every
        // output stays bit-identical to the per-projection chain below.
        // The CH2/stream cores cover kk = ka*2+halfk in 3..=8 and 10 only.
        let dense_kk_ok = [wq, wk, wv, wr, wg].iter().all(|w| {
            let kk = i32::from(w.rate.ka) * 2 + i32::from(w.rate.halfk);
            (3..=8).contains(&kk) || kk == 10
        });
        if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().projection_policy.dense_fuse) && dense_kk_ok {
            const WQ: usize = 0;
            const WK: usize = 27_392;
            const WV: usize = 38_400;
            const WR: usize = 49_408;
            const WG: usize = 55_296;
            let weights = [wq, wk, wv, wr, wg];
            let inputs = [&self.sc.in0, kin, vin, &self.sc.in0, &self.sc.in0];
            let outs = [
                erng(&self.sc.qkvr_proj, 0, 3072),
                erng(&self.sc.qkvr_proj, 3 * 3072, 1024),
                erng(&self.sc.qkvr_proj, 4 * 3072, 1024),
                erng(&self.sc.qkvr_proj, 2 * 3072, 384),
                self.sc.gate_lin.range(0, self.sc.gate_lin.len()),
            ];
            let offs = [WQ, WK, WV, WR, WG];
            let xs: Vec<&DeviceSlice> = inputs.to_vec();
            let suhs: Vec<&DeviceSlice> = weights.iter().map(|w| &w.suh).collect();
            let xhs: Vec<DeviceSlice> = offs
                .iter()
                .map(|&off| erng(&self.sc.dense_ws, off, 2304))
                .collect();
            let xhs_ref: Vec<&DeviceSlice> = xhs.iter().collect();
            let tgt = i64::from(exl3::DenseGemvBatchArgs::split_k_target());
            let mut projs: Vec<exl3::DenseGemvProj> = Vec::with_capacity(5);
            for (z, w) in weights.iter().enumerate() {
                let (tk, tn) = exl3::proj_shape(w.k, w.n)?;
                let nb = (tn + 7) / 8;
                let mut nky = 1i32;
                while i64::from(nb) * i64::from(nky) < tgt && nky < 8 && nky * 2 <= tk {
                    nky *= 2;
                }
                let base = self.sc.dense_ws.as_f32();
                projs.push(exl3::DenseGemvProj {
                    trel: w.trel.as_const_ptr().cast(),
                    xh: unsafe { base.add(offs[z]) },
                    svh: w.svh.as_const_ptr().cast(),
                    y: outs[z].as_f32(),
                    t: unsafe { base.add(offs[z] + 2304) },
                    ctr: unsafe { base.add(offs[z] + 2304 + 8 * w.n).cast::<i32>() },
                    tk,
                    tn,
                    ka: i32::from(w.rate.ka),
                    halfk: i32::from(w.rate.halfk),
                    nky,
                    nb,
                });
            }
            run_dense_batch_or_fallback(
                &projs,
                |args| {
                    exl3::dense_had_in_n(&xs, &suhs, &xhs_ref, 2304, stream)?;
                    exl3::dense_gemv_batchf(args, stream)
                },
                || {
                    wq.forward(&self.sc.in0, &self.sc.xh, &self.sc.t, &erng(&self.sc.qkvr_proj, 0, 3072), stream)?;
                    wk.forward(kin, &self.sc.xh, &self.sc.t, &erng(&self.sc.qkvr_proj, 3 * 3072, 1024), stream)?;
                    wv.forward(vin, &self.sc.xh, &self.sc.t, &erng(&self.sc.qkvr_proj, 4 * 3072, 1024), stream)?;
                    wr.forward(&self.sc.in0, &self.sc.xh, &self.sc.t, &erng(&self.sc.qkvr_proj, 2 * 3072, 384), stream)?;
                    wg.forward(&self.sc.in0, &self.sc.xh, &self.sc.t, &self.sc.gate_lin, stream)
                },
            )?;
        } else {
            wq.forward(&self.sc.in0, &self.sc.xh, &self.sc.t, &erng(&self.sc.qkvr_proj, 0, 3072), stream)?;
            wk.forward(kin, &self.sc.xh, &self.sc.t, &erng(&self.sc.qkvr_proj, 3 * 3072, 1024), stream)?;
            wv.forward(vin, &self.sc.xh, &self.sc.t, &erng(&self.sc.qkvr_proj, 4 * 3072, 1024), stream)?;
            wr.forward(&self.sc.in0, &self.sc.xh, &self.sc.t, &erng(&self.sc.qkvr_proj, 2 * 3072, 384), stream)?;
            wg.forward(&self.sc.in0, &self.sc.xh, &self.sc.t, &self.sc.gate_lin, stream)?;
        }
        // adapter deltas, once for both arms; `xh` is dead until `wo`
        for (w, inp, out) in [
            (wq, &self.sc.in0, erng(&self.sc.qkvr_proj, 0, 3072)),
            (wk, kin, erng(&self.sc.qkvr_proj, 3 * 3072, 1024)),
            (wv, vin, erng(&self.sc.qkvr_proj, 4 * 3072, 1024)),
            (wr, &self.sc.in0, erng(&self.sc.qkvr_proj, 2 * 3072, 384)),
            (wg, &self.sc.in0, self.sc.gate_lin),
        ] {
            if let Some(lora) = &w.lora {
                lora.apply(inp, &self.sc.xh, &out, 1, stream)?;
            }
        }
        if let (Some(kp), Some(vp)) = (&self.ws.kconv_proj[layer_ix], &self.ws.vconv_proj[layer_ix]) {
            ink::kv_sconv(&kp.dev, &vp.dev, kin, vin, &erng(&self.sc.dynkv, 0, 32), &erng(&self.sc.dynkv, 32, 32), 32, 1152, stream)?;
        }
        let kv_scale = if is_swa { 1.0 / 5.0f32.sqrt() } else { 1.0 / 3.0 };
        // mode 2 recomputes the ring distance as `nkv-1-j`, the true distance
        // of window row `j` under the compact offset view; identical to the
        // linear clamp while the window has not wrapped.
        let sink = ink::SinkGather {
            w: Some(&g.sink_bf16),
            inp: Some(&self.sc.in0),
            rel_bias: Some(&g.rel_bf16),
            pos: Some(&self.sc.pos_dev),
            dnkv: if use_dnk { Some(nkv_ref) } else { None },
            bias_off: 5504,
            ystride: bstride,
            nkv_static: if use_dnk { bstride } else { nkv_live },
            ncols2: 1152,
            mode: if is_swa { 2 } else { 0 },
            swa: i32::try_from(self.cfg.swa).unwrap_or(0),
            rel_extent: usize::try_from(self.cfg.rel_extent).unwrap_or(0),
        };
        let is_k8v4 = self.kv_fmt == ink::KvFormat::K8V4;
        let meta_opt = is_k8v4.then(|| &self.kv_m[v]);
        let k8v4_opt = is_k8v4.then(|| ink::K8v4Quality {
            hk_rot: self.kv_hk_rot,
            hv_rot: self.kv_hv_rot,
            pkv_pat: self.kv_pkv.then(|| &self.kv_pkv_pat[v]),
            pkv_idx: self.kv_pkv.then(|| &self.kv_pkv_idx[v]),
            pkv_npat: self.kv_pkv.then(|| &self.kv_pkv_npat[v]),
        });
        ink::attn_qkvr_prep(
            &self.sc.qkvr_proj,
            3072,
            if is_swa { None } else { Some(&self.sc.dynkv) },
            Some(&g.k_conv_dev),
            Some(&g.v_conv_dev),
            Some(&g.q_clip_dev),
            Some(&g.rel_clip_dev),
            if is_swa { None } else { Some(tau_ref) },
            &self.kv_conv[v],
            0,
            1024,
            &self.sc.qkvr_out,
            &self.sc.pos_dev,
            Some(&self.kv_k[v]),
            Some(&self.kv_v[v]),
            meta_opt,
            cap,
            128,
            24,
            8,
            16,
            kv_scale,
            self.cfg.qk_clip,
            self.cfg.rel_clip,
            Some(sink),
            k8v4_opt,
            stream,
        )?;
        let q_dev = erng(&self.sc.qkvr_out, 0, 3072);
        let bias = erng(&self.sc.qkvr_out, 5504, 24 * bstride);
        let st = if is_k8v4 {
            ink::AttnStrides {
                k_s1: 128,
                k_s2: cap * 128,
                v_s1: 64,
                v_s2: cap * 64,
                m_s1: 12,
                m_s2: cap * 12,
                q_s2: 128,
                b_s2: bstride,
            }
        } else {
            ink::AttnStrides {
                k_s1: 256,
                k_s2: cap * 256,
                v_s1: 256,
                v_s2: cap * 256,
                m_s1: 0,
                m_s2: 0,
                q_s2: 128,
                b_s2: bstride,
            }
        };
        // SWA always uses the full wrapped ring via split attention with the
        // live ring start in `d_row0` (never slice `kv_k`/`kv_v` or dispatch
        // `attn_decode_exact`, which cannot wrap modulo `cap`). K8V4 also
        // requires the split path (for K8V4 decode + inverse H128 reduce).
        let nkv_arg = if use_dnk {
            if is_swa {
                (self.cfg.swa as usize).min(self.max_ctx)
            } else {
                cap
            }
        } else {
            nkv_live
        };
        if is_k8v4
            || is_swa
            || inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().attention_policy.attn_split)
            || nkv_arg > ink::EXACT_MAX_NKV
        {
            ink::attn_decode_split(
                &self.kv_k[v],
                &self.kv_v[v],
                meta_opt,
                &q_dev,
                &bias,
                &self.sc.zeros,
                &self.sc.part,
                &self.sc.attn_out,
                24,
                8,
                nkv_arg,
                if use_dnk { Some(nkv_ref) } else { None },
                if is_swa { Some(kvoff_ref) } else { None },
                st,
                self.kv_fmt,
                k8v4_opt,
                512,
                ATTN_SCALE,
                stream,
            )?;
        } else {
            ink::attn_decode_exact(
                &self.kv_k[v],
                &self.kv_v[v],
                &q_dev,
                &bias,
                &self.sc.zeros,
                &self.sc.attn_out,
                8,
                nkv_arg,
                if use_dnk { Some(nkv_ref) } else { None },
                if is_swa { Some(kvoff_ref) } else { None },
                st,
                ATTN_SCALE,
                stream,
            )?;
        }
        let wo = &self.ws.exl3[layer_ix][4];
        exl3::had_in_gated(&self.sc.attn_out, &self.sc.gate_lin, &wo.suh, &self.sc.xh, 3072, stream)?;
        // fused gemv + had_out (master's gemv_sf_ch2); the ctr region is the
        // wo slot of `dense_ws` (pre-zeroed once, kernel self-resets)
        let wo_kk = i32::from(wo.rate.ka) * 2 + i32::from(wo.rate.halfk);
        if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().projection_policy.dense_fuse)
            && ((3..=8).contains(&wo_kk) || wo_kk == 10)
        {
            let (tk, tn) = exl3::proj_shape(wo.k, wo.n)?;
            let nb = (tn + 7) / 8;
            let tgt = i64::from(exl3::DenseGemvBatchArgs::split_k_target());
            #[expect(
                clippy::cast_sign_loss,
                reason = "proj shapes are positive kernel dims"
            )]
            let tk_us = tk as usize;
            let mut nky = 1usize;
            while i64::from(nb) * i64::try_from(nky).unwrap_or(i64::MAX) < tgt
                && nky < 8
                && nky * 2 <= tk_us
            {
                nky *= 2;
            }
            exl3::dense_gemv_sf_ch2(
                &wo.trel,
                &self.sc.xh,
                &wo.svh,
                &self.sc.wo_out,
                &erng(&self.sc.dense_ws, 82_688 + 3072, 8 * wo.n),
                &erng(&self.sc.dense_ws, 82_688 + 3072 + 8 * wo.n, 512),
                wo.k,
                wo.n,
                wo.rate,
                nky,
                stream,
            )?;
        } else {
            exl3::gemv_m1(&wo.trel, &self.sc.xh, &self.sc.t, wo.k, wo.n, wo.rate, wo.nky, stream)?;
            exl3::had_out(&self.sc.t, &wo.svh, &self.sc.wo_out, wo.n, wo.nky, wo.n, stream)?;
        }
        // the delta sees the same gated input as `had_in_gated` above
        if let Some(lora) = &wo.lora {
            lora_add_gated_f32(
                &self.sc.attn_out, &self.sc.gate_lin, &lora.a, &lora.b, &self.sc.xh, &self.sc.wo_out,
                1, lora.k, lora.n, lora.rank, lora.scale, stream,
            )?;
        }
        // post-conv straight into the device residual; boundary layers take
        // no residual (their block push already captured the pre-attention
        // value). Each visit captures its own graph, so the branch bakes in.
        let (ap_off, ap_len) = self.ws.g_attn_post(layer_ix);
        let boundary = layer_ix.is_multiple_of(self.cfg.attn_res_block_size as usize);
        unsafe {
            inkwell_conv_post(
                self.sc.wo_out.as_f32(),
                self.conv_a[v].as_f32(),
                erng(&self.ws.glue_dev, ap_off, ap_len).as_f32(),
                if boundary { std::ptr::null() } else { self.sc.cur.as_f32() },
                1.0 / 5.0f32.sqrt(),
                self.sc.cur.as_f32(),
                2304,
                stream.raw(),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_proj(nb: i32, nky: i32) -> exl3::DenseGemvProj {
        exl3::DenseGemvProj {
            trel: std::ptr::null(),
            xh: std::ptr::null(),
            svh: std::ptr::null(),
            y: std::ptr::null_mut(),
            t: std::ptr::null_mut(),
            ctr: std::ptr::null_mut(),
            tk: 144,
            tn: nb * 8,
            ka: 4,
            halfk: 0,
            nky,
            nb,
        }
    }

    #[test]
    fn huge_dense_batch_triggers_fallback_instead_of_error() {
        // 5 projections with nb=120 => 600 base blocks even at nky=1 (> 512 ABI limit).
        let projs: Vec<exl3::DenseGemvProj> = (0..5).map(|_| dummy_proj(120, 1)).collect();
        let mut fused_called = false;
        let mut fallback_called = false;
        let res = run_dense_batch_or_fallback(
            &projs,
            |_| {
                fused_called = true;
                Ok(())
            },
            || {
                fallback_called = true;
                Ok(())
            },
        );
        assert!(res.is_ok());
        assert!(!fused_called);
        assert!(fallback_called);
    }

    #[test]
    fn sm75_inkling_batch_uses_fused_path_within_512_blocks() {
        // Inkling-2-Mini projections at sm_75 target (raw 536 blocks).
        let projs = [24, 8, 8, 3, 24].map(|nb| dummy_proj(nb, 8));
        let mut fused_total = None;
        let mut fallback_called = false;
        let res = run_dense_batch_or_fallback(
            &projs,
            |args| {
                fused_total = Some(args.total);
                Ok(())
            },
            || {
                fallback_called = true;
                Ok(())
            },
        );
        assert!(res.is_ok());
        assert!(!fallback_called);
        assert!(fused_total.is_some_and(|t| t > 0 && t <= 512));
    }
}
