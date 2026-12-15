

/// Greedy decode attention scale: 1/sqrt(128).
pub(super) const ATTN_SCALE: f32 = 0.088_388_35;

// Fused multi-expert MoE decode kernels (kernels/inkling/inkling_moe.cu).
// Linked from the kernel static lib; declared here so the engine can launch
// them without touching the shared launcher crates. `INKWELL_NO_FUSED=1`
// falls back to the per-expert chain.
/// Device-side expert pager, on by default: the resolve+stage kernels own
/// slot placement on the compute stream inside the visit graph, replacing
/// the host pump (whose compute-stream descriptor updates raced the side
/// stream's fills). `INKWELL_NO_DEV_PAGER=1` falls back to the legacy host
/// pump. The pending-fill pipeline is described at `pump_experts`.
pub(super) static DEV_PAGER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

pub(super) fn dev_pager() -> bool {
    *DEV_PAGER.get_or_init(|| inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().expert_policy.dev_pager))
}

/// True when the fused device-pager path owns the pool: per-layer regions,
/// in-stream fill kernels, no host pump. The legacy chain (`INKWELL_NO_FUSED`
/// =1) keeps the uniform global pool and the host pump, which address slots
/// globally with the uniform stride.
pub(super) fn fused_dev_pager() -> bool {
    dev_pager() && FUSED_MOE.load(std::sync::atomic::Ordering::Relaxed)
}

pub(super) static FUSED_MOE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
/// Whether the CH2 cubin module is loaded and self-tested.
pub(super) static CH2_MOE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) fn shared_swa_input(eligible: Option<[usize; 3]>) -> bool {
    let Some(weights) = eligible else { return false };
     weights[0] == weights[1] && weights[0] == weights[2]
}

/// Decode a little-endian f32 slice.
pub(super) fn f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>().0.iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// rms norm without gamma: `x * rsqrt(mean(x^2) + eps)`.
#[expect(clippy::cast_precision_loss, reason = "vector lengths stay below 2^24, exact in f32")]
pub(super) fn rms_ng(x: &[f32], out: &mut [f32]) {
    let n = x.len();
    let sum: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (sum / n as f32 + 1e-6).sqrt();
    for (o, v) in out.iter_mut().zip(x.iter()) {
        *o = v * inv;
    }
}
