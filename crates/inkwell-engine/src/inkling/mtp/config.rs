//! Runtime speculative decoding configuration for Inkling-2-Mini.

use inkwell_core::runtime_config::startup_var;
use inkwell_cuda::inkling::spec as sk;

/// Speculative decoding mode selected by `INKWELL_INK_SPEC`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::inkling) enum SpecMode {
    Off,
    Ngram,
    Mtp,
    Hybrid,
}

/// Parsed runtime speculative configuration for Inkling-2-Mini.
#[derive(Debug, Clone, Copy)]
pub(in crate::inkling) struct InkSpecConfig {
    pub(in crate::inkling) mode: SpecMode,
    pub(in crate::inkling) max_k: usize,
    pub(in crate::inkling) mtp_nb: usize,
    pub(in crate::inkling) mtp_th: f32,
}

impl InkSpecConfig {
    #[must_use]
    pub(in crate::inkling) fn from_env() -> Self {
        let mode = match startup_var("INKWELL_INK_SPEC")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "ngram" => SpecMode::Ngram,
            "mtp" => SpecMode::Mtp,
            "hybrid" => SpecMode::Hybrid,
            _ => SpecMode::Off,
        };
        let max_k = startup_var("INKWELL_INK_SPEC_K")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(1, sk::SPEC_MAX_B - 1);
        let mtp_nb = startup_var("INKWELL_INK_MTP_NB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(max_k + 1)
            .clamp(max_k + 1, 8);
        let mtp_th = startup_var("INKWELL_INK_MTP_TH")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        Self { mode, max_k, mtp_nb, mtp_th }
    }
}
