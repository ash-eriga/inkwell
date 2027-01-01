use std::ffi::OsStr;
use crate::{ConfigError, Error};
use super::{Inputs, Result};

/// KV cache storage mode for Inkling (`INKWELL_KV`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum InklingKvMode {
    /// Choose FP16 when free VRAM fits with headroom, else fall back to K8V4.
    #[default]
    Auto,
    /// Force FP16 KV cache.
    F16,
    /// Force K8V4 + H128-V4 quantized KV cache.
    K8V4,
}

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
    /// `PascalAttention` v8 `__dp4a` prefill attention (`INKWELL_INK_ATTN_DP4A=1` opts in; default exact FP32).
    pub attn_dp4a: bool,
    /// Dual-row (`B2`) verifier KV sharing (`INKWELL_INK_SPEC_KV_PAIR=0` opts out).
    pub spec_kv_pair: bool,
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

/// K8V4 KV-cache quality switches (`INKWELL_KVQ_HK`, `INKWELL_KVQ_HV`, `INKWELL_KVQ_PKV`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InklingKvQualityPolicy {
    /// Dual Hadamard `H128` rotation on keys and queries (default `true`).
    pub kv_hk_rot: bool,
    /// Online `PatternKV-V4` mining and residual quantization on values, opt-in via
    /// `INKWELL_KVQ_PKV=1` (default `false`).
    pub kv_pkv: bool,
    /// `H128` rotation on values and attention output. Defaults to `true` unless
    /// `INKWELL_KVQ_HV=0` or `kv_pkv` is `true` (always `false` when `kv_pkv` is `true`).
    pub kv_hv_rot: bool,
}

impl Default for InklingKvQualityPolicy {
    fn default() -> Self {
        Self {
            kv_hk_rot: true,
            kv_pkv: false,
            kv_hv_rot: true,
        }
    }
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
    /// KV cache mode from `INKWELL_KV` (`auto`, `fp16`/`f16`, or `k8v4`).
    pub kv_mode: InklingKvMode,
    /// K8V4 rotation and `PatternKV-V4` quality switches.
    pub kv_quality_policy: InklingKvQualityPolicy,
    /// Layer-major multi-chunk prefill macro-block cap in chunks; 1 disables macro-blocking.
    pub prefill_macro: usize,
    /// Use pooled cross-chunk `dp4a` INT8 `MoE` GEMMs in macro-block prefill (`INKWELL_INK_PF_MOE_DP4A=1` opts in; default exact FP32).
    pub pf_moe_dp4a: bool,
    /// Keep macro-block `fcur_n`/`cur` activations resident in VRAM (`INKWELL_INK_MACRO_VRAM_ACT`).
    pub macro_vram_act: bool,
}

pub(super) fn parse(input: &Inputs) -> Result<InklingConfigPolicy> {
    let present = |key| input.present(key);
    let prefill_chunk = input.bounded("INKWELL_INK_PREFILL_CHUNK", 0..=256)?.unwrap_or(256);
    let prefill_macro = input.bounded("INKWELL_INK_PREFILL_MACRO", 1..=64)?.unwrap_or(16);
    let pf_moe_dp4a = input.switch("INKWELL_INK_PF_MOE_DP4A")?;
    let kv_key = "INKWELL_KV";
    let kv_mode = match input.0.get(OsStr::new(kv_key)).map(|raw| raw.to_str()) {
        None | Some(Some("" | "auto")) => InklingKvMode::Auto,
        Some(Some("f16" | "fp16")) => InklingKvMode::F16,
        Some(Some("k8v4")) => InklingKvMode::K8V4,
        _ => {
            return Err(Error::Config(ConfigError::Invalid(format!(
                "{kv_key}={:?}: expected auto, fp16, f16, or k8v4",
                input.0.get(OsStr::new(kv_key))
            ))));
        }
    };
    let kv_opt_out = |key: &str| -> Result<bool> {
        match input.0.get(OsStr::new(key)).map(|raw| raw.to_str()) {
            None | Some(Some("1")) => Ok(true),
            Some(Some("0")) => Ok(false),
            _ => Err(Error::Config(ConfigError::Invalid(format!(
                "{key}={:?}: expected 0 or 1",
                input.0.get(OsStr::new(key))
            )))),
        }
    };
    let kv_opt_in = |key: &str| -> Result<bool> {
        match input.0.get(OsStr::new(key)).map(|raw| raw.to_str()) {
            None | Some(Some("0")) => Ok(false),
            Some(Some("1")) => Ok(true),
            _ => Err(Error::Config(ConfigError::Invalid(format!(
                "{key}={:?}: expected 0 or 1",
                input.0.get(OsStr::new(key))
            )))),
        }
    };
    let key_hadamard = kv_opt_out("INKWELL_KVQ_HK")?;
    let kv_pkv = kv_opt_in("INKWELL_KVQ_PKV")?;
    let val_hadamard_raw = kv_opt_out("INKWELL_KVQ_HV")?;
    let val_hadamard = !kv_pkv && val_hadamard_raw;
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
                    attn_dp4a: input.switch("INKWELL_INK_ATTN_DP4A")?,
                    spec_kv_pair: input.switch_default_on("INKWELL_INK_SPEC_KV_PAIR")?,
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
                kv_mode,
                kv_quality_policy: InklingKvQualityPolicy {
                    kv_hk_rot: key_hadamard,
                    kv_pkv,
                    kv_hv_rot: val_hadamard,
                },
                prefill_macro,
                pf_moe_dp4a,
                macro_vram_act,
            })
}
