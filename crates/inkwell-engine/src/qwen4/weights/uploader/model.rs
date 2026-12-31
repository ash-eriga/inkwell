use super::{Uploader, Result, F16W, F32W, ExpertGeom, Error, rate_of, LayerW, lname, GlobalW, nlen, Exl3W, Rate, PleW, f16_to_f32, MtpW};

impl Uploader<'_> {
    /// The three hyper-connection mixer tensors of one half: down, up, norm.
    pub(in crate::qwen4::weights) fn hc(&mut self, prefix: &str) -> Result<(F16W, F16W, F32W)> {
        Ok((
            self.f16(&format!("{prefix}.input_mix_weight_down.weight"), 256, 8192)?,
            self.f16(&format!("{prefix}.input_mix_weight_up.weight"), 8192, 256)?,
            self.norm_folded(&format!("{prefix}.hc_norm.weight"), 8192)?,
        ))
    }

    /// One routed-expert geometry from the checkpoint's stored shapes.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "`mtp` selects the node's own expert prefix, one call site each"
    )]
    pub(in crate::qwen4::weights) fn expert_geom(&mut self, layer: u32, mtp: bool) -> Result<ExpertGeom> {
        let desc = self
            .md
            .experts
            .iter()
            .find(|d| d.layer == layer && d.gate.base.starts_with(if mtp { "mtp." } else { "model." }))
            .ok_or_else(|| {
                Error::Format(format!("no routed experts for layer {layer} (mtp {mtp})"))
            })?;
        let (g, u) = (&desc.gate, &desc.up);
        // All experts of a layer share one rate; take it from the gate.
        let rate = rate_of(g.k);
        debug_assert!(g.rows == u.rows && g.cols == u.cols, "gate/up disagree");
        Ok(ExpertGeom::build(g.rows as usize, g.cols as usize, rate))
    }

    /// One trunk layer.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "`recurrent` picks the linear-attention branch over self-attention"
    )]
    #[expect(
        clippy::many_single_char_names,
        reason = "`l`/`p` are the layer id and its tensor-name prefix"
    )]
    #[expect(
        clippy::similar_names,
        reason = "the names are the checkpoint's q/k/v/o projection names"
    )]
    #[expect(clippy::too_many_lines, reason = "one flat list of one layer's tensors")]
    pub(in crate::qwen4::weights) fn load_layer(&mut self, l: u32, recurrent: bool) -> Result<LayerW> {
        let p = |rest: &str| lname(l, rest);
        let (a_down, a_up, a_norm) = self.hc(&p("attn_hyper_connection"))?;
        let (m_down, m_up, m_norm) = self.hc(&p("mlp_hyper_connection"))?;
        let inject_a =
            self.f16(&p("attn_hyper_connection.block_inject_weight.weight"), 4, 8192)?;
        let inject_m =
            self.f16(&p("mlp_hyper_connection.block_inject_weight.weight"), 4, 8192)?;
        let router = self.f16(&p("mlp.gate.weight"), 256, 2048)?;
        let shexp_gate = self.f16(&p("mlp.shared_expert_gate.weight"), 1, 2048)?;
        let sh_g = self.exl3(&self.exl3_by_name(&p("mlp.shared_expert.gate_proj"))?)?;
        let sh_u = self.exl3(&self.exl3_by_name(&p("mlp.shared_expert.up_proj"))?)?;
        let sh_d = self.exl3(&self.exl3_by_name(&p("mlp.shared_expert.down_proj"))?)?;

        let (in_qkv, in_z, in_ab, a_vec, dt_bias, conv_w, ssm_norm, out_proj);
        let (q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, idx_qk, idx_q_norm, idx_k_norm);
        let (idx_qn_host, idx_kn_host);
        if recurrent {
            let pre = "linear_attn";
            in_qkv = Some(self.exl3(&self.exl3_by_name(&p(&format!("{pre}.in_proj_qkv")))? )?);
            in_z = Some(self.exl3(&self.exl3_by_name(&p(&format!("{pre}.in_proj_z")))? )?);
            // beta rows first, then alpha rows: the ba plane's layout
            let b = self.tensor(&p(&format!("{pre}.in_proj_b.weight")))?;
            let a = self.tensor(&p(&format!("{pre}.in_proj_a.weight")))?;
            let md = self.md;
            let mut ab = md.data(&b)?.to_vec();
            ab.extend_from_slice(md.data(&a)?);
            in_ab = Some(F16W {
                w: {
                    let w = self.arena.alloc(ab.len())?;
                    self.upload(&ab, &w)?;
                    w
                },
                n: 64,
                k: 2048,
                src: b.clone(),
                concat: Some(ab),
            });
            // gate = softplus(alpha + dt_bias) * a, with a = -exp(A_log).
            let alog = self.norm_host(&p(&format!("{pre}.A_log")), 32)?;
            a_vec = Some(self.f32_up(&alog.iter().map(|v| -v.exp()).collect::<Vec<_>>())?);
            dt_bias = Some(self.norm(&p(&format!("{pre}.dt_bias")), 32)?);
            conv_w = Some(self.norm(&p(&format!("{pre}.conv1d.weight")), 8192 * 4)?);
            ssm_norm = Some(self.norm(&p(&format!("{pre}.norm.weight")), 128)?);
            out_proj = Some(self.exl3(&self.exl3_by_name(&p(&format!("{pre}.out_proj")))? )?);
            q_proj = None;
            k_proj = None;
            v_proj = None;
            o_proj = None;
            q_norm = None;
            k_norm = None;
            idx_qk = None;
            idx_q_norm = None;
            idx_k_norm = None;
            idx_qn_host = None;
            idx_kn_host = None;
        } else {
            let pre = "self_attn";
            in_qkv = None;
            in_z = None;
            in_ab = None;
            a_vec = None;
            dt_bias = None;
            conv_w = None;
            ssm_norm = None;
            out_proj = None;
            q_proj = Some(self.exl3(&self.exl3_by_name(&p(&format!("{pre}.q_proj")))? )?);
            k_proj = Some(self.exl3(&self.exl3_by_name(&p(&format!("{pre}.k_proj")))? )?);
            v_proj = Some(self.exl3(&self.exl3_by_name(&p(&format!("{pre}.v_proj")))? )?);
            o_proj = Some(self.exl3(&self.exl3_by_name(&p(&format!("{pre}.o_proj")))? )?);
            q_norm = Some(self.norm_folded(&p(&format!("{pre}.q_norm.weight")), 256)?);
            k_norm = Some(self.norm_folded(&p(&format!("{pre}.k_norm.weight")), 256)?);
            // The indexer projection is K6 in this checkpoint: outside the
            // classified rate set, so the group lookup misses and the raw
            // name path loads it.
            let idx_base = p("self_attn.indexer.index_qk_proj");
            idx_qk = Some(match self.exl3_by_name(&idx_base) {
                Ok(t) => self.exl3(&t)?,
                Err(_) => self.exl3_raw(&idx_base)?,
            });
            idx_q_norm = Some(self.norm_folded(&p("self_attn.indexer.q_layernorm.weight"), 128)?);
            idx_k_norm = Some(self.norm_folded(&p("self_attn.indexer.k_layernorm.weight"), 128)?);
            idx_qn_host = Some(self.norm_host_folded(&p("self_attn.indexer.q_layernorm.weight"), 128)?);
            idx_kn_host = Some(self.norm_host_folded(&p("self_attn.indexer.k_layernorm.weight"), 128)?);
        }
        Ok(LayerW {
            hc_down: [a_down, m_down],
            hc_up: [a_up, m_up],
            hc_norm: [a_norm, m_norm],
            inject: [inject_a, inject_m],
            in_qkv,
            in_z,
            in_ab,
            a_vec,
            dt_bias,
            conv_w,
            ssm_norm,
            out_proj,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            idx_qk,
            idx_q_norm,
            idx_k_norm,
            idx_qn_host,
            idx_kn_host,
            router,
            shexp_gate,
            sh_g,
            sh_u,
            sh_d,
        })
    }

    /// Global weights: head mixer, K6 `lm_head`, host embedding, PLE.
    pub(in crate::qwen4::weights) fn load_global(&mut self) -> Result<GlobalW> {
        let g = "model.language_model.hyper_connection_mixer";
        let head_down = self.f16(&format!("{g}.input_mix_weight_down.weight"), 256, 8192)?;
        let head_up = self.f16(&format!("{g}.input_mix_weight_up.weight"), 8192, 256)?;
        let head_norm = self.norm_folded(&format!("{g}.hc_norm.weight"), 8192)?;
        // `lm_head` is K6: `exl3_k(96)` is outside the classified rate set, so
        // the group must be assembled by name.
        let md = self.md;
        let ltrel = self.tensor("lm_head.trellis")?;
        let trel = self.arena.alloc(nlen(ltrel.len))?;
        self.upload(md.data(&ltrel)?, &trel)?;
        let suh = {
            let e = self.tensor("lm_head.suh")?;
            let s = self.arena.alloc(nlen(e.len))?;
            self.upload(md.data(&e)?, &s)?;
            s
        };
        let svh = {
            let e = self.tensor("lm_head.svh")?;
            let s = self.arena.alloc(nlen(e.len))?;
            self.upload(md.data(&e)?, &s)?;
            s
        };
        let lm_head = Exl3W {
            trel,
            suh,
            svh,
            rate: Rate {
                ka: 6,
                halfk: false,
            },
            k: 2048,
            n: svh.len() / 2,
            lora: self.attach_lora("lm_head", 2048, svh.len() / 2)?,
        };
        let embed = self.tensor("model.language_model.embed_tokens.weight")?.clone();
        let ple = self.load_ple()?;
        Ok(GlobalW {
            embed,
            head_down,
            head_up,
            head_norm,
            lm_head,
            ple,
        })
    }

    /// The Engram layer (`layers.1.ple.*`), when present.
    pub(in crate::qwen4::weights) fn load_ple(&mut self) -> Result<Option<PleW>> {
        let base = "model.language_model.layers.1.ple";
        if self.md.tensor(&format!("{base}.key_proj.weight")).is_none() {
            return Ok(None);
        }
        let ng = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
        let bias_bits = self.f16_bits(&format!("{ng}.head_bias"), 16 * 128)?;
        let eos = inkwell_core::runtime_config::startup_var("INKWELL_QWEN4_PLE_EOS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(248_044); // <|endoftext|>; matches GGUF metadata qwen4exp.ple.eos_token_id
        Ok(Some(PleW {
            key: self.f16(&format!("{base}.key_proj.weight"), 8192, 2048)?,
            value: self.f16(&format!("{base}.value_proj.weight"), 2048, 2048)?,
            conv: self.norm(&format!("{base}.conv1d.weight"), 8192 * 4)?,
            norm_key: self.norm_folded(&format!("{base}.norm_key.weight"), 8192)?,
            norm_query: self.norm_folded(&format!("{base}.norm_query.weight"), 8192)?,
            norm_conv: self.norm_folded(&format!("{base}.norm_conv.weight"), 8192)?,
            head_bias: bias_bits.iter().map(|b| f16_to_f32(*b)).collect(),
            head_offsets: self.i64s(&format!("{ng}.head_offsets"), 16)?,
            head_vocab_sizes: self.i64s(&format!("{ng}.head_vocab_sizes"), 16)?,
            layer_multipliers: self.i64s(&format!("{ng}.layer_multipliers"), 3)?,
            eos,
        }))
    }

    /// The MTP node.
    #[expect(
        clippy::similar_names,
        reason = "the names are the checkpoint's q/k projection names"
    )]
    pub(in crate::qwen4::weights) fn load_mtp(&mut self) -> Result<MtpW> {
        let l = "mtp.layers.0";
        let (a_down, a_up, a_norm) = self.hc(&format!("{l}.attn_hyper_connection"))?;
        let (m_down, m_up, m_norm) = self.hc(&format!("{l}.mlp_hyper_connection"))?;
        let inject_a = self.f16(&format!("{l}.attn_hyper_connection.block_inject_weight.weight"), 4, 8192)?;
        let inject_m = self.f16(&format!("{l}.mlp_hyper_connection.block_inject_weight.weight"), 4, 8192)?;
        let router = self.f16(&format!("{l}.mlp.gate.weight"), 256, 2048)?;
        let shexp_gate = self.f16(&format!("{l}.mlp.shared_expert_gate.weight"), 1, 2048)?;
        let sh_g = self.exl3(&self.exl3_by_name(&format!("{l}.mlp.shared_expert.gate_proj"))?)?;
        let sh_u = self.exl3(&self.exl3_by_name(&format!("{l}.mlp.shared_expert.up_proj"))?)?;
        let sh_d = self.exl3(&self.exl3_by_name(&format!("{l}.mlp.shared_expert.down_proj"))?)?;
        let pre = format!("{l}.self_attn");
        let q_proj = self.exl3(&self.exl3_by_name(&format!("{pre}.q_proj"))?)?;
        let k_proj = self.exl3(&self.exl3_by_name(&format!("{pre}.k_proj"))?)?;
        let v_proj = self.exl3(&self.exl3_by_name(&format!("{pre}.v_proj"))?)?;
        let o_proj = self.exl3(&self.exl3_by_name(&format!("{pre}.o_proj"))?)?;
        let q_norm = self.norm_folded(&format!("{pre}.q_norm.weight"), 256)?;
        let k_norm = self.norm_folded(&format!("{pre}.k_norm.weight"), 256)?;
        let idx_qk = self.exl3(&self.exl3_by_name(&format!("{pre}.indexer.index_qk_proj"))?)?;
        let idx_q_norm = self.norm_folded(&format!("{pre}.indexer.q_layernorm.weight"), 128)?;
        let idx_k_norm = self.norm_folded(&format!("{pre}.indexer.k_layernorm.weight"), 128)?;
        let idx_qn_host = self.norm_host_folded(&format!("{pre}.indexer.q_layernorm.weight"), 128)?;
        let idx_kn_host = self.norm_host_folded(&format!("{pre}.indexer.k_layernorm.weight"), 128)?;
        let layer = LayerW {
            hc_down: [a_down, m_down],
            hc_up: [a_up, m_up],
            hc_norm: [a_norm, m_norm],
            inject: [inject_a, inject_m],
            in_qkv: None,
            in_z: None,
            in_ab: None,
            a_vec: None,
            dt_bias: None,
            conv_w: None,
            ssm_norm: None,
            out_proj: None,
            q_proj: Some(q_proj),
            k_proj: Some(k_proj),
            v_proj: Some(v_proj),
            o_proj: Some(o_proj),
            q_norm: Some(q_norm),
            k_norm: Some(k_norm),
            idx_qk: Some(idx_qk),
            idx_q_norm: Some(idx_q_norm),
            idx_k_norm: Some(idx_k_norm),
            idx_qn_host: Some(idx_qn_host),
            idx_kn_host: Some(idx_kn_host),
            router,
            shexp_gate,
            sh_g,
            sh_u,
            sh_d,
        };
        Ok(MtpW {
            layer,
            fc_hidden: self.exl3(&self.exl3_by_name("mtp.fc_hidden")?)?,
            fc_embedding: self.exl3(&self.exl3_by_name("mtp.fc_embedding")?)?,
            norm_hidden: self.norm_folded("mtp.pre_fc_norm_hidden.weight", 8192)?,
            norm_embed: self.norm_folded("mtp.pre_fc_norm_embedding.weight", 2048)?,
            head_norm: self.norm_folded("mtp.hyper_connection_mixer.hc_norm.weight", 8192)?,
            head_down: self.f16(
                "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
                256,
                8192,
            )?,
            head_up: self.f16(
                "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
                8192,
                256,
            )?,
        })
    }
}
