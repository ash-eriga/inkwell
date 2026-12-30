use super::{invalid_setting, Inputs, OsStr, Result};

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
    /// Enable exact block verification (Sun et al., Algorithm 2) for sampled
    /// speculative decoding; defaults on (`INKWELL_BLOCK_VERIFY=0` selects
    /// tokenwise rejection sampling).
    pub block_verify: bool,
}

pub(super) fn parse(input: &Inputs) -> Result<ResourceConfig> {
    let values = &input.0;
        let invalid = |name: &str, options: &str| invalid_setting(values, name, options);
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
        let optional_mib = |key| input.bounded(key, 0..=(usize::MAX >> 20));
        let key = "INKWELL_Q4_KV_MODE";
        let kv_mode = match values.get(OsStr::new(key)).map(|v| v.to_str()) {
            None | Some(Some("" | "nvfp4_ram")) => KvMode::Nvfp4Ram,
            Some(Some("fp16_vram")) => KvMode::Fp16Vram,
            _ => return Err(invalid(key, "nvfp4_ram or fp16_vram")),
        };
    Ok(ResourceConfig {
                host_ram_mb, host_ram_reserve_mib, kv_mode,
                vram_cap_mib: optional_mib("INKWELL_Q4_VRAM_CAP_MB")?,
                vram_reserve_mib: optional_mib("INKWELL_Q4_VRAM_RESERVE_MB")?,
                pool_mb: optional_mib("INKWELL_POOL_MB")?,
                pool_reserve_mib: optional_mib("INKWELL_POOL_RESERVE_MB")?,
                block_verify: input.switch_default_on("INKWELL_BLOCK_VERIFY")?,
            })
}
