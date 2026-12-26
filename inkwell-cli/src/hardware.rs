use crate::config::MachineProfile;

pub(crate) struct Hardware {
    pub(crate) desktop: bool,
    pub(crate) ram_total: u64,
    pub(crate) ram_available: u64,
    pub(crate) gpu: Option<(u64, u64)>,
    gpu_name: Option<String>,
}

fn meminfo(text: &str, key: &str) -> u64 {
    text.lines().find_map(|line| line.strip_prefix(key))
        .and_then(|line| line.split_whitespace().next())
        .and_then(|n| n.parse::<u64>().ok()).unwrap_or(0) / 1024
}

pub(crate) fn assess_fit(hw: &Hardware, kind: inkwell_core::ModelKind, size_gib: f64, policy: &crate::config::ResourcePolicy) -> &'static str {
    let Some((free, total)) = hw.gpu else { return "GPU probe skipped (CPU build or unavailable)"; };
    let reserve = policy.vram_reserve_mib as u64;
    let ceiling = policy.vram_cap_mib.map_or_else(|| total.saturating_sub(reserve), |v| total.min(v as u64));
    let gpu = ceiling.saturating_sub(total.saturating_sub(free)).min(free);
    let ram = hw.ram_available.saturating_sub(policy.host_ram_reserve_mib as u64);
    let floor = match kind {
        inkwell_core::ModelKind::Qwen4_35BA3B => 3300,
        inkwell_core::ModelKind::Inkling2Mini => 2600,
    };
    let size = size_gib * 1024.0;
    #[allow(clippy::cast_precision_loss)]
    if size <= gpu as f64 { "✓ Full VRAM" }
    else if gpu < floor { "× Low VRAM" }
    else if size <= gpu.saturating_add(ram) as f64 { "✓ VRAM + RAM" }
    else if gpu < floor + 400 { "! Tight fit (paged MoE)" }
    else { "✓ Fits (paged MoE)" }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SessionKind {
    Desktop,
    Headless,
}

#[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
pub(crate) fn session_kind() -> SessionKind {
    if ["WAYLAND_DISPLAY", "DISPLAY", "XDG_CURRENT_DESKTOP"].iter()
        .any(|key| std::env::var_os(key).is_some_and(|v| !v.is_empty()))
    {
        SessionKind::Desktop
    } else {
        SessionKind::Headless
    }
}

impl Hardware {
    pub(crate) fn probe() -> Self {
        let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        #[cfg(feature = "cuda")]
        let device = inkwell_cuda::sys::device_info(0).ok();
        #[cfg(feature = "cuda")]
        let gpu = device.as_ref().map(|d|
            ((d.free_mem / 1_048_576) as u64, (d.total_mem / 1_048_576) as u64));
        #[cfg(not(feature = "cuda"))]
        let gpu = None;
        Self {
            desktop: session_kind() == SessionKind::Desktop,
            ram_total: meminfo(&text, "MemTotal:"),
            ram_available: meminfo(&text, "MemAvailable:"),
            gpu,
            #[cfg(feature = "cuda")]
            gpu_name: device.map(|d| d.name),
            #[cfg(not(feature = "cuda"))]
            gpu_name: None,
        }
    }

    pub(crate) fn recommended(&self) -> MachineProfile {
        if self.desktop { MachineProfile::MainDesktop } else { MachineProfile::Dedicated }
    }

    pub(crate) fn summary(&self) -> String {
        let gpu = self.gpu.map_or_else(|| "GPU memory unavailable".into(),
            |(free, total)| format!("{} · VRAM {free}/{total} MiB free", self.gpu_name.as_deref().unwrap_or("GPU")));
        format!("{gpu} · RAM {}/{} MiB available · {}", self.ram_available, self.ram_total,
            if self.desktop { "Desktop session" } else { "Headless session" })
    }
}

#[test]
fn parses_available_memory_in_mib() {
    assert_eq!(meminfo("MemTotal: 8192 kB\nMemAvailable: 4096 kB", "MemAvailable:"), 4);
}

#[test]
fn paged_moe_fit_respects_resident_floor() {
    use inkwell_core::ModelKind::{Inkling2Mini, Qwen4_35BA3B};
    let mut hw = Hardware { desktop: true, ram_total: 16384, ram_available: 7100,
        gpu: Some((5100, 6057)), gpu_name: None };
    let policy = MachineProfile::MainDesktop.resources();
    assert_eq!(assess_fit(&hw, Qwen4_35BA3B, 12.0, &policy), "✓ Fits (paged MoE)");
    assert!(assess_fit(&hw, Inkling2Mini, 8.3, &policy).starts_with('✓'));
    hw.gpu = Some((2000, 2048));
    assert_eq!(assess_fit(&hw, Qwen4_35BA3B, 12.0, &policy), "× Low VRAM");
}
