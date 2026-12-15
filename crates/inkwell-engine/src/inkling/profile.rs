use std::time::Instant;

pub(super) static PROF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(super) static T_MIX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static T_CTRL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static T_ATTN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static T_WO: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static T_FFN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static T_ROUTE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static T_MOE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static T_HEAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// GPU-timeline counters (INKWELL_GPU_PROF=1): event-elapsed microseconds per
// segment, including stream-idle gaps, accumulated since process start.
pub(super) static PROF_GPU: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) static G_CTRL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static G_ATTN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static G_ROUTE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static G_MOE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static G_MOE_GU: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static G_MOE_DN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static G_MOE_WS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static G_FUSED_VISITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static G_CHAIN_VISITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// GPU-event milliseconds to accumulated microseconds, saturating.
#[expect(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "CUDA elapsed times are finite, non-negative, and far below 2^53"
)]
pub(super) fn ms_us(ms: f32) -> u64 {
    (ms.max(0.0) * 1000.0) as u64
}

pub(super) fn acc(c: &std::sync::atomic::AtomicU64, start: Instant) {
    if PROF.load(std::sync::atomic::Ordering::Relaxed) {
        let us = u64::try_from(start.elapsed().as_nanos() / 1_000).unwrap_or(u64::MAX);
        c.fetch_add(us, std::sync::atomic::Ordering::Relaxed);
    }
}
