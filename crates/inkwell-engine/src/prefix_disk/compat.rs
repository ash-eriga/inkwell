//! Prefill/hidden-state policy identity strings for persistent prefix checkpoints.

use inkwell_core::runtime_config::{InklingConfigPolicy, LoopCdMode, Qwen4ConfigPolicy};

/// Resolved Inkling prefill and hidden-state policy affecting cached KV/conv state.
#[expect(clippy::struct_excessive_bools, reason = "Independent resolved prefill policy switches")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct InklingCompat {
    pub(crate) swa: u32,
    pub(crate) wrap_swa: bool,
    pub(crate) prefill_chunk: usize,
    pub(crate) loopcd_mode: LoopCdMode,
    pub(crate) loopcd_ref: u32,
    pub(crate) loopcd_omega_bits: u32,
    pub(crate) rms_mul3: bool,
    pub(crate) fused_moe: bool,
    pub(crate) fused_ring: bool,
    pub(crate) ch2_moe: bool,
    pub(crate) ch2_nodn: bool,
    pub(crate) ch2_nogu: bool,
    pub(crate) dense_fuse: bool,
    pub(crate) ctrl_fuse: bool,
    pub(crate) attn_split: bool,
    pub(crate) swa_dnk: bool,
}

impl InklingCompat {
    #[expect(
        clippy::too_many_arguments,
        clippy::fn_params_excessive_bools,
        reason = "Captures every resolved Inkling prefill knob affecting state"
    )]
    pub(crate) fn from_policy(
        swa: u32,
        max_ctx: usize,
        prefill_chunk: usize,
        loopcd_mode: LoopCdMode,
        loopcd_ref: u32,
        loopcd_omega: f32,
        ink: &InklingConfigPolicy,
        ch2_moe: bool,
    ) -> Self {
        let omega = if loopcd_omega == 0.0 { 0.0f32 } else { loopcd_omega };
        Self {
            swa,
            wrap_swa: max_ctx > swa as usize,
            prefill_chunk,
            loopcd_mode,
            loopcd_ref,
            loopcd_omega_bits: omega.to_bits(),
            rms_mul3: ink.rms_mul3,
            fused_moe: ink.expert_policy.fused,
            fused_ring: ink.expert_policy.fused_ring,
            ch2_moe,
            ch2_nodn: ink.ch2_policy.ch2_nodn,
            ch2_nogu: ink.ch2_policy.ch2_nogu,
            dense_fuse: ink.projection_policy.dense_fuse,
            ctrl_fuse: ink.projection_policy.ctrl_fuse,
            attn_split: ink.attention_policy.attn_split,
            swa_dnk: ink.attention_policy.swa_dnk,
        }
    }

    pub(crate) fn tag(&self) -> String {
        let mode = match self.loopcd_mode {
            LoopCdMode::Default => "def",
            LoopCdMode::Off => "off",
            LoopCdMode::Hidden => "hid",
            LoopCdMode::Logits => "log",
            LoopCdMode::Adaptive => "adp",
        };
        format!(
            "f16_swa{}_c{}_pc{}_lm{mode}_lr{}_lo{:08x}_rm{}_fm{}_fr{}_ch{}{}{}_df{}_cf{}_as{}_sd{}",
            self.swa,
            if self.wrap_swa { "w" } else { "n" },
            self.prefill_chunk,
            self.loopcd_ref,
            self.loopcd_omega_bits,
            u8::from(self.rms_mul3),
            u8::from(self.fused_moe),
            u8::from(self.fused_ring),
            u8::from(self.ch2_moe),
            u8::from(self.ch2_nodn),
            u8::from(self.ch2_nogu),
            u8::from(self.dense_fuse),
            u8::from(self.ctrl_fuse),
            u8::from(self.attn_split),
            u8::from(self.swa_dnk),
        )
    }
}

/// Resolved Qwen4 prefill policy affecting cached KV, `DeltaNet`, PLE, or MTP state.
#[expect(clippy::struct_excessive_bools, reason = "Independent resolved prefill policy switches")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Qwen4Compat {
    pub(crate) nvfp4: bool,
    pub(crate) reclaim_mtp: bool,
    pub(crate) wrap_mtp: bool,
    pub(crate) prefill_rows: usize,
    pub(crate) norm_f32: bool,
    pub(crate) hc_norm_f32: bool,
    pub(crate) hc_f16_dp4a: bool,
    pub(crate) hc_f16_gemm: bool,
    pub(crate) exl3_pf_dp4a: u8,
    pub(crate) exl3_pf_dp4a_staged_min: usize,
    pub(crate) attn_online_pf: bool,
    pub(crate) attn_pf_splits: usize,
    pub(crate) q4_cubin: bool,
    pub(crate) moe_fused: bool,
    pub(crate) moe_narrow_dp4a: bool,
    pub(crate) moe_wide_grouped: bool,
    pub(crate) moe_panel_min: usize,
    pub(crate) moe_panel_fuse: bool,
    pub(crate) ple_eos: Option<u32>,
}

impl Qwen4Compat {
    #[expect(
        clippy::too_many_arguments,
        clippy::fn_params_excessive_bools,
        reason = "Captures every resolved Qwen4 prefill knob affecting state"
    )]
    pub(crate) fn from_policy(
        nvfp4: bool,
        reclaim_mtp: bool,
        wrap_mtp: bool,
        prefill_rows: usize,
        q4: &Qwen4ConfigPolicy,
        hc_f16_dp4a: bool,
        hc_f16_gemm: bool,
        exl3_pf_dp4a: u8,
        exl3_pf_dp4a_staged_min: usize,
        attn_online_pf: bool,
        attn_pf_splits: usize,
        q4_cubin: bool,
        ple_eos: Option<u32>,
    ) -> Self {
        Self {
            nvfp4,
            reclaim_mtp,
            wrap_mtp,
            prefill_rows,
            norm_f32: q4.norm_f32,
            hc_norm_f32: q4.hc_norm_f32,
            hc_f16_dp4a,
            hc_f16_gemm,
            exl3_pf_dp4a,
            exl3_pf_dp4a_staged_min,
            attn_online_pf,
            attn_pf_splits,
            q4_cubin,
            moe_fused: !q4.moe_policy.no_fused,
            moe_narrow_dp4a: q4.moe_policy.narrow_dp4a,
            moe_wide_grouped: q4.moe_policy.wide_grouped,
            moe_panel_min: q4.moe_policy.panel_min.unwrap_or(0),
            moe_panel_fuse: q4.moe_policy.panel_fuse,
            ple_eos,
        }
    }

    pub(crate) fn tag(&self) -> String {
        let ple = self.ple_eos.map_or_else(|| "x".to_owned(), |v| v.to_string());
        format!(
            "{}_rm{}_c{}_r{}_n{}_hn{}_hd{}_hg{}_ed{}_es{}_ao{}_as{}_qc{}_mf{}_mn{}_mw{}_mp{}_mpf{}_pe{ple}",
            if self.nvfp4 { "nvfp4" } else { "fp16" },
            u8::from(self.reclaim_mtp),
            if self.wrap_mtp { "w" } else { "n" },
            self.prefill_rows,
            u8::from(self.norm_f32),
            u8::from(self.hc_norm_f32),
            u8::from(self.hc_f16_dp4a),
            u8::from(self.hc_f16_gemm),
            self.exl3_pf_dp4a,
            self.exl3_pf_dp4a_staged_min,
            u8::from(self.attn_online_pf),
            self.attn_pf_splits,
            u8::from(self.q4_cubin),
            u8::from(self.moe_fused),
            u8::from(self.moe_narrow_dp4a),
            u8::from(self.moe_wide_grouped),
            self.moe_panel_min,
            u8::from(self.moe_panel_fuse),
        )
    }
}
