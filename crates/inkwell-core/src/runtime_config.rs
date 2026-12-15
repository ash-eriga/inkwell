//! Immutable startup environment shared by the CUDA and engine crates.

use std::{collections::BTreeMap, ffi::{OsStr, OsString}, sync::OnceLock};
use crate::{Error, Result};

/// Recognized Inkwell environment variables.
pub const KNOWN_ENV_VARS: &[&str] = &[
    "INKWELL_ATTNSPLIT_CHUNK",
    "INKWELL_ATTN_MAX_QG",
    "INKWELL_ATTN_MAX_SPLIT",
    "INKWELL_ATTN_SPLIT",
    "INKWELL_CH2NOPLESS",
    "INKWELL_CH2_NODN",
    "INKWELL_CH2_NOGU",
    "INKWELL_CUDA_ARCH",
    "INKWELL_CUDA_CACHE_DIR",
    "INKWELL_CUDA_CC",
    "INKWELL_CUDA_HOME",
    "INKWELL_DEBUG_",
    "INKWELL_DEBUG_DECODE_DUMP",
    "INKWELL_DEBUG_EXACT_ATTN",
    "INKWELL_DEBUG_GRAPHDUMP",
    "INKWELL_DEBUG_KV_EXACT",
    "INKWELL_DEBUG_LOADPROF",
    "INKWELL_DEBUG_MTP_ORACLE",
    "INKWELL_DEBUG_OPCNT",
    "INKWELL_DEBUG_PAGER",
    "INKWELL_DEBUG_POOL",
    "INKWELL_DEBUG_STEPPROF",
    "INKWELL_DEV_PAGER",
    "INKWELL_DRAFT_VOCAB",
    "INKWELL_EXL3_PF_DP4A",
    "INKWELL_EXL3_PF_DP4A_STAGED_MIN",
    "INKWELL_FORCE_REJECT",
    "INKWELL_FUSED_HOST",
    "INKWELL_FUSED_RING",
    "INKWELL_GEMV_NKY_TGT",
    "INKWELL_GPU_PROF",
    "INKWELL_HOST_PROF",
    "INKWELL_LOOPCD_MODE",
    "INKWELL_LOOPCD_OMEGA",
    "INKWELL_LOOPCD_PROTECT_CTRL",
    "INKWELL_LOOPCD_REF",
    "INKWELL_MODEL",
    "INKWELL_MODELS_DIR",
    "INKWELL_MTP_",
    "INKWELL_MTP_DRAFTS",
    "INKWELL_NO_AUX_CUBIN",
    "INKWELL_NO_AUX_MIX",
    "INKWELL_NO_AUX_MIXDEV",
    "INKWELL_NO_AUX_RMS3",
    "INKWELL_NO_CH2NOPLESS",
    "INKWELL_NO_CH3B",
    "INKWELL_NO_CTRL_FUSE",
    "INKWELL_NO_DENSE_FUSE",
    "INKWELL_NO_DEV_PAGER",
    "INKWELL_NO_FUSED",
    "INKWELL_NO_GRAPHS",
    "INKWELL_NO_HEAD_SF2",
    "INKWELL_NO_PW16",
    "INKWELL_NO_Q4_CUBIN",
    "INKWELL_NO_RMS_MUL3",
    "INKWELL_NO_TOKEN_GRAPH",
    "INKWELL_NO_VISIT_GRAPH",
    "INKWELL_PF_INT8",
    "INKWELL_POOL_",
    "INKWELL_POOL_MB",
    "INKWELL_POOL_RESERVE_MB",
    "INKWELL_PREFILL_CHUNK",
    "INKWELL_PW16",
    "INKWELL_Q4_",
    "INKWELL_Q4_ATTN_ONLINE_PF",
    "INKWELL_Q4_ATTN_ONLINE_PP",
    "INKWELL_Q4_ATTN_PF_SPLITS",
    "INKWELL_Q4_DECODE_DP4A",
    "INKWELL_Q4_DN_RESIDENT",
    "INKWELL_Q4_DRAFTS",
    "INKWELL_Q4_GRAPHS",
    "INKWELL_Q4_HC_F16_DP4A",
    "INKWELL_Q4_HC_F16_GEMM",
    "INKWELL_Q4_HC_NORM_F32",
    "INKWELL_Q4_HOST_RAM_MB",
    "INKWELL_Q4_HOST_RAM_PRELOAD",
    "INKWELL_Q4_HOST_RAM_RESERVE_MB",
    "INKWELL_Q4_KEEP_RESIDENCY",
    "INKWELL_Q4_KV_CACHE",
    "INKWELL_Q4_KV_MODE",
    "INKWELL_Q4_MEMDBG",
    "INKWELL_Q4_MOE_NARROW_DP4A",
    "INKWELL_Q4_MOE_NARROW_MAX",
    "INKWELL_Q4_MOE_NARROW_MIN",
    "INKWELL_Q4_MOE_PANEL_MIN",
    "INKWELL_Q4_MOE_WIDE_GROUPED",
    "INKWELL_Q4_MOE_WIDE_GROUPED_MAX",
    "INKWELL_Q4_NOFUSED",
    "INKWELL_Q4_NO_DP",
    "INKWELL_Q4_PANEL_FUSE",
    "INKWELL_Q4_PF_ROWS",
    "INKWELL_Q4_PROFILE",
    "INKWELL_Q4_RECLAIM_MTP",
    "INKWELL_Q4_VRAM_CAP_MB",
    "INKWELL_Q4_VRAM_RESERVE_MB",
    "INKWELL_QWEN4_CTX",
    "INKWELL_QWEN4_PLE_EOS",
    "INKWELL_SGEMV_DENSE_TGT",
    "INKWELL_SWA_DNK",
    "INKWELL_TEST_ENV_PRECEDENCE_CHILD",
];

/// Return the unknown Inkwell names in a supplied environment.
pub fn unknown_env_warnings_from<'a>(names: impl IntoIterator<Item = &'a str>) -> Vec<&'a str> {
    names.into_iter().filter(|name| name.starts_with("INKWELL_") && !KNOWN_ENV_VARS.contains(name)).collect()
}

/// Host expert-cache policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostRam {
    /// Adapt to live available memory.
    Auto,
    /// Use all memory above the reserve, up to the model size.
    All,
    /// Disable host expert preload.
    Off,
    /// Cap preload to this many MiB.
    Megabytes(usize),
}

/// KV storage format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvMode {
    /// NVFP4 cache in host RAM.
    Nvfp4Ram,
    /// FP16 cache in GPU memory.
    Fp16Vram,
}

/// Shared resource limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceConfig {
    /// Absolute VRAM ceiling in MiB, if set.
    pub vram_cap_mib: Option<usize>,
    /// Relative VRAM reserve in MiB, if set.
    pub vram_reserve_mib: Option<usize>,
    /// Absolute Inkling VRAM pool override in MiB.
    pub pool_mb: Option<usize>,
    /// Relative Inkling VRAM reserve override in MiB.
    pub pool_reserve_mib: Option<usize>,
    /// KV storage format.
    pub kv_mode: KvMode,
    /// Requested host expert-cache budget.
    pub host_ram_mb: HostRam,
    /// Memory to leave available for other processes, in MiB.
    pub host_ram_reserve_mib: usize,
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
pub struct InklingAttentionPolicy {
    /// Enabled when `INKWELL_ATTN_SPLIT` is set.
    pub attn_split: bool,
    /// Enabled when `INKWELL_SWA_DNK` is set.
    pub swa_dnk: bool,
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
}

/// Mtp switches.
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4MtpPolicy {
    /// Enabled when `INKWELL_Q4_RECLAIM_MTP` is set.
    pub reclaim_mtp: bool,
    /// Enabled when `INKWELL_FORCE_REJECT` is set.
    pub force_reject: bool,
}

/// Residency switches.
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4ResidencyPolicy {
    /// Enabled when `INKWELL_Q4_NO_DP` is set.
    pub no_dp: bool,
    /// Enabled when `INKWELL_Q4_KEEP_RESIDENCY` is set.
    pub keep_residency: bool,
}

/// Telemetry switches.
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4TelemetryPolicy {
    /// Enabled when `INKWELL_Q4_PROFILE` is set.
    pub profile: bool,
    /// Enabled when `INKWELL_Q4_MEMDBG` is set.
    pub memdbg: bool,
}

/// Moe switches.
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4MoePolicy {
    /// Enabled when `INKWELL_Q4_PANEL_FUSE` is set.
    pub panel_fuse: bool,
    /// Enabled when `INKWELL_Q4_NOFUSED` is set.
    pub no_fused: bool,
}

/// Startup switches for Qwen4.
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4ConfigPolicy {
    /// Moe switches.
    pub moe_policy: Qwen4MoePolicy,
    /// Telemetry switches.
    pub telemetry_policy: Qwen4TelemetryPolicy,
    /// Residency switches.
    pub residency_policy: Qwen4ResidencyPolicy,
    /// Mtp switches.
    pub mtp_policy: Qwen4MtpPolicy,
    /// Validated `INKWELL_MTP_DRAFTS` value.
    pub mtp_drafts: usize,
    /// Validated `INKWELL_Q4_PF_ROWS` value.
    pub prefill_rows: usize,
    /// Validated `INKWELL_DRAFT_VOCAB` value.
    pub draft_vocab: usize,
    /// Enabled when `INKWELL_Q4_GRAPHS` is set.
    pub graphs: bool,
}

/// Requested `LoopCD` correction mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopCdMode {
    /// Model-dependent default.
    Default,
    /// Disable correction.
    Off,
    /// Correct hidden state.
    Hidden,
    /// Correct logits.
    Logits,
    /// Adaptive correction.
    Adaptive,
}

/// Startup `LoopCD` settings before resolving model-specific defaults.
#[derive(Debug, Clone, Copy)]
pub struct LoopCdPolicy {
    /// Requested correction mode.
    pub mode: LoopCdMode,
    /// Optional finite correction weight.
    pub omega: Option<f32>,
    /// Optional reference pass.
    pub ref_mode: Option<u32>,
    /// Protect controller activations.
    pub protect_ctrl: bool,
}

/// Read-only process startup configuration.
#[derive(Debug)]
pub struct RuntimeConfig {
    resources: ResourceConfig,
    loopcd: LoopCdPolicy,
    inkling: InklingConfigPolicy,
    qwen4: Qwen4ConfigPolicy,
    values: BTreeMap<OsString, OsString>,
}

fn invalid_setting(values: &BTreeMap<OsString, OsString>, name: &str, options: &str) -> Error {
    Error::Invalid(format!("{name}={:?}: expected {options}", values.get(OsStr::new(name))))
}

fn parse_loopcd(values: &BTreeMap<OsString, OsString>) -> Result<LoopCdPolicy> {
    let key = "INKWELL_LOOPCD_MODE";
    let mode = match values.get(OsStr::new(key)) {
        None => LoopCdMode::Default,
        Some(raw) => match raw.to_str().map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("off" | "0" | "false" | "none") => LoopCdMode::Off,
            Some("hidden") => LoopCdMode::Hidden,
            Some("logits") => LoopCdMode::Logits,
            Some("" | "adaptive" | "on" | "1" | "true") => LoopCdMode::Adaptive,
            _ => return Err(invalid_setting(values, key, "off, hidden, logits or adaptive")),
        },
    };
    let key = "INKWELL_LOOPCD_OMEGA";
    let omega = values.get(OsStr::new(key)).map(|raw| raw.to_str()
        .and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite())
        .ok_or_else(|| invalid_setting(values, key, "a finite float"))).transpose()?;
    let key = "INKWELL_LOOPCD_REF";
    let ref_mode = values.get(OsStr::new(key)).map(|raw| raw.to_str()
        .and_then(|v| v.parse::<u32>().ok())
        .ok_or_else(|| invalid_setting(values, key, "an integer from 0 to 4294967295"))).transpose()?;
    Ok(LoopCdPolicy { mode, omega, ref_mode, protect_ctrl: values.get(OsStr::new("INKWELL_LOOPCD_PROTECT_CTRL")).is_none_or(|v| v != "0") })
}

static GLOBAL: OnceLock<std::result::Result<RuntimeConfig, String>> = OnceLock::new();

impl RuntimeConfig {
    /// Parse the process environment.
    ///
    /// # Errors
    /// A recognized setting contains an invalid value.
    pub fn from_env() -> Result<Self> {
        Self::from_pairs(std::env::vars_os())
    }

    /// Parse an environment without changing the process environment.
    ///
    /// # Errors
    /// A recognized setting contains an invalid value.
    pub fn from_pairs<K: Into<OsString>, V: Into<OsString>>(pairs: impl IntoIterator<Item = (K, V)>) -> Result<Self> {
        let values: BTreeMap<OsString, OsString> = pairs.into_iter().map(|(k, v)| (k.into(), v.into())).filter(|(k, _)| k.to_str().is_some_and(|name| KNOWN_ENV_VARS.contains(&name) || name == "CUDA_MODULE_LOADING")).collect();
        let invalid = |name: &str, options: &str| invalid_setting(&values, name, options);
        let key = "INKWELL_Q4_HOST_RAM_MB";
        let host_ram_mb = match values.get(OsStr::new(key)) {
            None => HostRam::Auto,
            Some(value) => match value.to_str() {
                Some("auto" | "smart") => HostRam::Auto,
                Some("all") => HostRam::All,
                Some("0" | "off") => HostRam::Off,
                Some(text) => HostRam::Megabytes(text.parse().map_err(|_| invalid(key, "auto, all, off or a MiB count"))?),
                None => return Err(invalid(key, "auto, all, off or a MiB count")),
            },
        };
        let key = "INKWELL_Q4_HOST_RAM_RESERVE_MB";
        let host_ram_reserve_mib = values.get(OsStr::new(key)).map(|v| v.to_str().and_then(|s| s.parse().ok()).ok_or_else(|| invalid(key, "a nonnegative MiB count"))).transpose()?.unwrap_or(3072);
        let bounded = |key, range: std::ops::RangeInclusive<usize>, fallback| {
            values.get(OsStr::new(key)).map_or(Ok(fallback), |raw| {
                raw.to_str().and_then(|s| s.parse::<usize>().ok())
                    .filter(|v| range.contains(v))
                    .ok_or_else(|| invalid(key, &format!("an integer in {range:?}")))
            })
        };
        let optional_mib = |key| {
            values.get(OsStr::new(key)).map(|_| bounded(key, 0..=(usize::MAX >> 20), 0)).transpose()
        };
        let key = "INKWELL_Q4_KV_MODE";
        let kv_mode = match values.get(OsStr::new(key)).map(|v| v.to_str()) {
            None | Some(Some("" | "nvfp4_ram")) => KvMode::Nvfp4Ram,
            Some(Some("fp16_vram")) => KvMode::Fp16Vram,
            _ => return Err(invalid(key, "nvfp4_ram or fp16_vram")),
        };
        let present = |key: &str| values.contains_key(OsStr::new(key));
        Ok(Self {
            loopcd: parse_loopcd(&values)?,
            resources: ResourceConfig {
                host_ram_mb, host_ram_reserve_mib, kv_mode,
                vram_cap_mib: optional_mib("INKWELL_Q4_VRAM_CAP_MB")?,
                vram_reserve_mib: optional_mib("INKWELL_Q4_VRAM_RESERVE_MB")?,
                pool_mb: optional_mib("INKWELL_POOL_MB")?,
                pool_reserve_mib: optional_mib("INKWELL_POOL_RESERVE_MB")?,
            },
            inkling: InklingConfigPolicy {
                projection_policy: InklingProjectionPolicy {
                    ctrl_fuse: !present("INKWELL_NO_CTRL_FUSE"),
                    dense_fuse: !present("INKWELL_NO_DENSE_FUSE"),
                    head_sf2: !present("INKWELL_NO_HEAD_SF2"),
                },
                expert_policy: InklingExpertPolicy {
                    dev_pager: !present("INKWELL_NO_DEV_PAGER"),
                    fused: !present("INKWELL_NO_FUSED"),
                    fused_ring: present("INKWELL_FUSED_RING"),
                },
                attention_policy: InklingAttentionPolicy {
                    attn_split: present("INKWELL_ATTN_SPLIT"),
                    swa_dnk: present("INKWELL_SWA_DNK"),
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
            },
            qwen4: Qwen4ConfigPolicy {
                moe_policy: Qwen4MoePolicy {
                    panel_fuse: present("INKWELL_Q4_PANEL_FUSE"),
                    no_fused: present("INKWELL_Q4_NOFUSED"),
                },
                telemetry_policy: Qwen4TelemetryPolicy {
                    profile: present("INKWELL_Q4_PROFILE"),
                    memdbg: present("INKWELL_Q4_MEMDBG"),
                },
                residency_policy: Qwen4ResidencyPolicy {
                    no_dp: present("INKWELL_Q4_NO_DP"),
                    keep_residency: present("INKWELL_Q4_KEEP_RESIDENCY"),
                },
                mtp_policy: Qwen4MtpPolicy {
                    reclaim_mtp: present("INKWELL_Q4_RECLAIM_MTP"),
                    force_reject: present("INKWELL_FORCE_REJECT"),
                },
                mtp_drafts: bounded("INKWELL_MTP_DRAFTS", 0..=4, 4)?,
                prefill_rows: bounded("INKWELL_Q4_PF_ROWS", 1..=256, 64)?,
                draft_vocab: bounded("INKWELL_DRAFT_VOCAB", 0..=usize::MAX, 32_768)?,
                graphs: present("INKWELL_Q4_GRAPHS"),
            },
            values,
        })
    }

    /// Obtain the startup configuration, parsing it once.
    ///
    /// # Errors
    /// A recognized setting contains an invalid value.
    pub fn global() -> Result<&'static Self> {
        GLOBAL.get_or_init(|| Self::from_env().map_err(|e| e.to_string())).as_ref().map_err(|e| Error::Invalid(e.clone()))
    }

    /// Startup switches for Inkling.
    #[must_use]
    pub const fn inkling(&self) -> &InklingConfigPolicy {
        &self.inkling
    }

    /// Startup switches for Qwen4.
    #[must_use]
    pub const fn qwen4(&self) -> &Qwen4ConfigPolicy {
        &self.qwen4
    }

    /// Startup `LoopCD` policy.
    #[must_use]
    pub const fn loopcd(&self) -> &LoopCdPolicy {
        &self.loopcd
    }

    /// Shared resource policy.
    #[must_use]
    pub const fn resources(&self) -> &ResourceConfig {
        &self.resources
    }
}

/// Read a compatibility setting from the immutable startup snapshot.
///
/// # Errors
/// The value is absent or not Unicode.
pub fn startup_var(key: &str) -> std::result::Result<String, std::env::VarError> {
    let raw = startup_var_os(key).ok_or(std::env::VarError::NotPresent)?;
    raw.into_string().map_err(std::env::VarError::NotUnicode)
}

/// Read a compatibility setting without requiring Unicode.
#[must_use]
pub fn startup_var_os(key: &str) -> Option<OsString> {
    RuntimeConfig::global().ok()?.values.get(OsStr::new(key)).cloned()
}

#[test]
fn explicit_pairs_validate_reserve_and_parse_switches() {
    let config = RuntimeConfig::from_pairs([("INKWELL_Q4_HOST_RAM_MB", "all"), ("INKWELL_NO_GRAPHS", "1")]).expect("valid example");
    assert_eq!(config.resources().host_ram_mb, HostRam::All);
    assert_eq!(config.resources().host_ram_reserve_mib, 3072);
    assert!(!config.inkling().graph_policy.graphs);
    assert!(RuntimeConfig::from_pairs([("INKWELL_Q4_HOST_RAM_RESERVE_MB", "-1")]).is_err());
    assert_eq!(unknown_env_warnings_from(["INKWELL_NO_GRAPHS", "INKWELL_MISSPELLED"]), ["INKWELL_MISSPELLED"]);
}

#[test]
fn numeric_and_enum_settings_reject_invalid_explicit_values() {
    let defaults = RuntimeConfig::from_pairs(std::iter::empty::<(&str, &str)>()).expect("defaults");
    assert_eq!(defaults.resources().kv_mode, KvMode::Nvfp4Ram);
    assert_eq!(defaults.loopcd().mode, LoopCdMode::Default);
    for (name, bad) in [
        ("INKWELL_POOL_MB", ""),
        ("INKWELL_POOL_RESERVE_MB", "not a number"),
        ("INKWELL_Q4_VRAM_CAP_MB", "18446744073709551616"),
        ("INKWELL_Q4_PF_ROWS", "257"),
        ("INKWELL_MTP_DRAFTS", "5"),
        ("INKWELL_LOOPCD_OMEGA", "inf"),
        ("INKWELL_LOOPCD_REF", "4294967296"),
        ("INKWELL_LOOPCD_MODE", "unknown"),
        ("INKWELL_Q4_KV_MODE", "unknown"),
    ] {
        let error = RuntimeConfig::from_pairs([(name, bad)]).expect_err("invalid setting").to_string();
        assert!(error.contains(name));
        assert!(error.contains(bad));
    }
    let config = RuntimeConfig::from_pairs([
        ("INKWELL_Q4_KV_MODE", ""),
        ("INKWELL_LOOPCD_MODE", "Hidden"),
        ("INKWELL_LOOPCD_OMEGA", "0.5"),
        ("INKWELL_POOL_MB", "128"),
    ]).expect("valid settings");
    assert_eq!(config.resources().kv_mode, KvMode::Nvfp4Ram);
    assert_eq!(config.resources().pool_mb, Some(128));
    assert_eq!(config.loopcd().mode, LoopCdMode::Hidden);
    assert_eq!(config.loopcd().omega.map(f32::to_bits), Some(0.5_f32.to_bits()));
}
