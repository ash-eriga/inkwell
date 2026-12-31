use crate::config::MachineProfile;

/// Minimum total host RAM (28 GiB) before suggesting `--profile dedicated`,
/// keeping 16 GiB desktops well clear of swap risk.
const DEDICATED_HINT_MIN_TOTAL_MIB: u64 = 28 * 1024;
/// Minimum currently available host RAM (16 GiB) before suggesting
/// `--profile dedicated`: room for ~10-12 GiB of Qwen4 experts plus headroom.
const DEDICATED_HINT_MIN_AVAILABLE_MIB: u64 = 16 * 1024;

/// Whether the active machine profile came from an explicit `--profile` flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProfileSelection {
    Auto,
    Explicit,
}

/// Read host RAM figures (`(total_mib, available_mib)`) from `/proc/meminfo`
/// without probing CUDA.
pub(crate) fn host_ram_mib() -> (u64, u64) {
    let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    (meminfo(&text, "MemTotal:"), meminfo(&text, "MemAvailable:"))
}

/// Return a one-line stderr hint suggesting `--profile dedicated` when the
/// user did not pass `--profile`, the active profile is `MainDesktop`, and host
/// RAM comfortably fits expert preloading.
pub(crate) fn dedicated_profile_hint(
    ram_total_mib: u64,
    ram_available_mib: u64,
    profile: MachineProfile,
    selection: ProfileSelection,
) -> Option<String> {
    if selection != ProfileSelection::Auto || profile != MachineProfile::MainDesktop {
        return None;
    }
    if ram_total_mib < DEDICATED_HINT_MIN_TOTAL_MIB
        || ram_available_mib < DEDICATED_HINT_MIN_AVAILABLE_MIB
    {
        return None;
    }
    let avail_gib = ram_available_mib / 1024;
    let total_gib = ram_total_mib / 1024;
    Some(format!(
        "inkwell: hint: {avail_gib}/{total_gib} GiB RAM available; pass --profile dedicated to preload experts into RAM (desktop stays the default)"
    ))
}

/// Print [`dedicated_profile_hint`] to stderr if applicable.
pub(crate) fn print_dedicated_profile_hint(profile: MachineProfile, selection: ProfileSelection) {
    let (total_mib, available_mib) = host_ram_mib();
    if let Some(hint) = dedicated_profile_hint(total_mib, available_mib, profile, selection) {
        eprintln!("{hint}");
    }
}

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
        let (ram_total, ram_available) = host_ram_mib();
        #[cfg(feature = "cuda")]
        let device = inkwell_cuda::sys::device_info(0).ok();
        #[cfg(feature = "cuda")]
        let gpu = device.as_ref().map(|d|
            ((d.free_mem / 1_048_576) as u64, (d.total_mem / 1_048_576) as u64));
        #[cfg(not(feature = "cuda"))]
        let gpu = None;
        Self {
            desktop: session_kind() == SessionKind::Desktop,
            ram_total,
            ram_available,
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

#[test]
fn dedicated_profile_hint_respects_ram_and_selection() {
    // 16 GiB desktop: never emit the hint, even if fully free.
    assert!(dedicated_profile_hint(
        16 * 1024,
        16 * 1024,
        MachineProfile::MainDesktop,
        ProfileSelection::Auto,
    )
    .is_none());

    // 32 GiB host with tight available RAM: do not emit the hint.
    assert!(dedicated_profile_hint(
        32 * 1024,
        12 * 1024,
        MachineProfile::MainDesktop,
        ProfileSelection::Auto,
    )
    .is_none());

    // 32 GiB host with plentiful available RAM and auto-desktop: emit hint.
    let hint = dedicated_profile_hint(
        32 * 1024,
        24 * 1024,
        MachineProfile::MainDesktop,
        ProfileSelection::Auto,
    )
    .expect("expected dedicated profile hint");
    assert!(hint.contains("--profile dedicated"), "{hint}");
    assert!(hint.contains("24/32 GiB"), "{hint}");

    // 64 GiB host with plentiful available RAM and auto-desktop: emit hint.
    assert!(dedicated_profile_hint(
        64 * 1024,
        48 * 1024,
        MachineProfile::MainDesktop,
        ProfileSelection::Auto,
    )
    .is_some());

    // Explicit --profile desktop: stay silent.
    assert!(dedicated_profile_hint(
        32 * 1024,
        24 * 1024,
        MachineProfile::MainDesktop,
        ProfileSelection::Explicit,
    )
    .is_none());

    // Already dedicated (or custom): stay silent.
    assert!(dedicated_profile_hint(
        32 * 1024,
        24 * 1024,
        MachineProfile::Dedicated,
        ProfileSelection::Auto,
    )
    .is_none());
    assert!(dedicated_profile_hint(
        32 * 1024,
        24 * 1024,
        MachineProfile::Custom,
        ProfileSelection::Auto,
    )
    .is_none());
}
