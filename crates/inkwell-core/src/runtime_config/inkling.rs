use super::{Inputs, Result};

/// Graph switches.
#[derive(Debug, Clone, Copy, Default)]
pub struct InklingGraphPolicy {
    /// Enabled unless `INKWELL_NO_GRAPHS` is set.
    pub graphs: bool,
    /// Enabled unless `INKWELL_NO_TOKEN_GRAPH` is set.
    pub token_graph: bool,
    /// Enabled unless `INKWELL_NO_VISIT_GRAPH` is set.
    pub visit_graph: bool,
}

/// Profiler switches.
#[derive(Debug, Clone, Copy, Default)]
pub struct InklingProfilerPolicy {
    /// Enabled when `INKWELL_GPU_PROF` is set.
    pub gpu_prof: bool,
    /// Enabled when `INKWELL_HOST_PROF` is set.
    pub host_prof: bool,
}

/// Aux switches.
#[derive(Debug, Clone, Copy, Default)]
pub struct InklingAuxPolicy {
    /// Enabled unless `INKWELL_NO_AUX_MIX` is set.
    pub aux_mix: bool,
    /// Enabled unless `INKWELL_NO_AUX_MIXDEV` is set.
    pub aux_mixdev: bool,
    /// Enabled unless `INKWELL_NO_AUX_RMS3` is set.
    pub aux_rms3: bool,
}

/// Ch2 switches.
#[derive(Debug, Clone, Copy, Default)]
pub struct InklingCh2Policy {
    /// Enabled when `INKWELL_CH2_NODN` is set.
    pub ch2_nodn: bool,
    /// Enabled when `INKWELL_CH2_NOGU` is set.
    pub ch2_nogu: bool,
}

/// Attention switches.
#[derive(Debug, Clone, Copy, Default)]
#[expect(clippy::struct_excessive_bools, reason = "attention policy flags map directly to runtime env toggles")]
pub struct InklingAttentionPolicy {
    /// Enabled when `INKWELL_ATTN_SPLIT` is set.
    pub attn_split: bool,
    /// Enabled when `INKWELL_SWA_DNK` is set.
    pub swa_dnk: bool,
    /// Bounded sliding-window KV, enabled by default (`INKWELL_INK_SWA_BOUNDED=0` opts out).
    pub swa_bounded: bool,
    /// `PascalAttention` v8 `__dp4a` prefill attention (`INKWELL_INK_ATTN_DP4A=0` opts out).
    pub attn_dp4a: bool,
}

/// Expert switches.
#[derive(Debug, Clone, Copy, Default)]
pub struct InklingExpertPolicy {
    /// Enabled unless `INKWELL_NO_DEV_PAGER` is set.
    pub dev_pager: bool,
    /// Enabled unless `INKWELL_NO_FUSED` is set.
    pub fused: bool,
    /// Enabled when `INKWELL_FUSED_RING` is set.
    pub fused_ring: bool,
    /// Direct-pinned `SmartMemory` cap in MiB for Inkling paged mode (`INKWELL_INK_SMART_PINNED_MB`).
    /// `None` pins 768 MiB and page-locks hot slab experts in place when RAM above the reserve
    /// exceeds 4 GiB; `Some(n)` pins exactly up to `n` with no in-place tier; `Some(0)` disables both.
    pub smart_pinned_mib: Option<usize>,
}

/// Projection switches.
#[derive(Debug, Clone, Copy, Default)]
pub struct InklingProjectionPolicy {
    /// Enabled unless `INKWELL_NO_CTRL_FUSE` is set.
    pub ctrl_fuse: bool,
    /// Enabled unless `INKWELL_NO_DENSE_FUSE` is set.
    pub dense_fuse: bool,
    /// Enabled unless `INKWELL_NO_HEAD_SF2` is set.
    pub head_sf2: bool,
}

/// Startup switches for Inkling.
#[derive(Debug, Clone, Copy, Default)]
pub struct InklingConfigPolicy {
    /// Projection switches.
    pub projection_policy: InklingProjectionPolicy,
    /// Expert switches.
    pub expert_policy: InklingExpertPolicy,
    /// Attention switches.
    pub attention_policy: InklingAttentionPolicy,
    /// Ch2 switches.
    pub ch2_policy: InklingCh2Policy,
    /// Aux switches.
    pub aux_policy: InklingAuxPolicy,
    /// Profiler switches.
    pub profiler_policy: InklingProfilerPolicy,
    /// Graph switches.
    pub graph_policy: InklingGraphPolicy,
    /// Enabled unless `INKWELL_NO_RMS_MUL3` is set.
    pub rms_mul3: bool,
    /// Chunked Inkling prefill size in tokens; 0 disables the chunked path.
    pub prefill_chunk: usize,
    /// Layer-major multi-chunk prefill macro-block cap in chunks; 1 disables macro-blocking.
    pub prefill_macro: usize,
    /// Use pooled cross-chunk `dp4a` INT8 `MoE` GEMMs in macro-block prefill (`INKWELL_INK_PF_MOE_DP4A`).
    pub pf_moe_dp4a: bool,
    /// Keep macro-block `fcur_n`/`cur` activations resident in VRAM (`INKWELL_INK_MACRO_VRAM_ACT`).
    pub macro_vram_act: bool,
}

pub(super) fn parse(input: &Inputs) -> Result<InklingConfigPolicy> {
    let present = |key| input.present(key);
    let prefill_chunk = input.bounded("INKWELL_INK_PREFILL_CHUNK", 0..=256)?.unwrap_or(256);
    let prefill_macro = input.bounded("INKWELL_INK_PREFILL_MACRO", 1..=64)?.unwrap_or(16);
    let pf_moe_dp4a = input.switch_default_on("INKWELL_INK_PF_MOE_DP4A")?;
    let macro_vram_act = input.switch_default_on("INKWELL_INK_MACRO_VRAM_ACT")?;
    Ok(InklingConfigPolicy {
                projection_policy: InklingProjectionPolicy {
                    ctrl_fuse: !present("INKWELL_NO_CTRL_FUSE"),
                    dense_fuse: !present("INKWELL_NO_DENSE_FUSE"),
                    head_sf2: !present("INKWELL_NO_HEAD_SF2"),
                },
                expert_policy: InklingExpertPolicy {
                    dev_pager: !present("INKWELL_NO_DEV_PAGER"),
                    fused: !present("INKWELL_NO_FUSED"),
                    fused_ring: present("INKWELL_FUSED_RING"),
                    smart_pinned_mib: input.bounded("INKWELL_INK_SMART_PINNED_MB", 0..=usize::MAX)?,
                },
                attention_policy: InklingAttentionPolicy {
                    attn_split: present("INKWELL_ATTN_SPLIT"),
                    swa_dnk: present("INKWELL_SWA_DNK"),
                    swa_bounded: input.switch_default_on("INKWELL_INK_SWA_BOUNDED")?,
                    attn_dp4a: input.switch_default_on("INKWELL_INK_ATTN_DP4A")?,
                },
                ch2_policy: InklingCh2Policy {
                    ch2_nodn: present("INKWELL_CH2_NODN"),
                    ch2_nogu: present("INKWELL_CH2_NOGU"),
                },
                aux_policy: InklingAuxPolicy {
                    aux_mix: !present("INKWELL_NO_AUX_MIX"),
                    aux_mixdev: !present("INKWELL_NO_AUX_MIXDEV"),
                    aux_rms3: !present("INKWELL_NO_AUX_RMS3"),
                },
                profiler_policy: InklingProfilerPolicy {
                    gpu_prof: present("INKWELL_GPU_PROF"),
                    host_prof: present("INKWELL_HOST_PROF"),
                },
                graph_policy: InklingGraphPolicy {
                    graphs: !present("INKWELL_NO_GRAPHS"),
                    token_graph: !present("INKWELL_NO_TOKEN_GRAPH"),
                    visit_graph: !present("INKWELL_NO_VISIT_GRAPH"),
                },
                rms_mul3: !present("INKWELL_NO_RMS_MUL3"),
                prefill_chunk,
                prefill_macro,
                pf_moe_dp4a,
                macro_vram_act,
            })
}
