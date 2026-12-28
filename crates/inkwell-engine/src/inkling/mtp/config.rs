//! Runtime speculative decoding configuration for Inkling-2-Mini.

use std::path::Path;

use inkwell_core::runtime_config::startup_var;
use inkwell_cuda::inkling::spec as sk;

/// Speculative decoding mode selected by `INKWELL_INK_SPEC`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::inkling) enum SpecMode {
    Off,
    Ngram,
    Mtp,
    Hybrid,
    /// `DFlash` 2 block drafter (`dflash2.safetensors`); opt-in only.
    DFlash2,
}

/// Parsed runtime speculative configuration for Inkling-2-Mini.
#[derive(Debug, Clone, Copy)]
pub(in crate::inkling) struct InkSpecConfig {
    pub(in crate::inkling) mode: SpecMode,
    /// `mode` is a default rather than a user choice, so the loader may fall
    /// back to [`SpecMode::Off`] instead of failing.
    pub(in crate::inkling) auto: bool,
    /// `true` when `INKWELL_INK_SPEC_K` explicitly pinned the draft depth.
    pub(in crate::inkling) k_explicit: bool,
    pub(in crate::inkling) max_k: usize,
    pub(in crate::inkling) mtp_nb: usize,
    pub(in crate::inkling) mtp_th: Option<f32>,
}

/// Mode for an `INKWELL_INK_SPEC` value, and whether it was defaulted. An
/// empty setting enables MTP exactly when the checkpoint ships a drafter.
fn select_mode(setting: &str, has_mtp: bool) -> (SpecMode, bool) {
    match setting.trim().to_ascii_lowercase().as_str() {
        "" if has_mtp => (SpecMode::Mtp, true),
        "ngram" => (SpecMode::Ngram, false),
        "mtp" => (SpecMode::Mtp, false),
        "hybrid" => (SpecMode::Hybrid, false),
        "dflash2" | "dflash" => (SpecMode::DFlash2, false),
        _ => (SpecMode::Off, false),
    }
}

impl InkSpecConfig {
    /// Configuration for the checkpoint at `dir`: `INKWELL_INK_SPEC*` when
    /// set, else MTP if `mtp.safetensors` is present.
    #[must_use]
    pub(in crate::inkling) fn from_env_for_dir(dir: &Path) -> Self {
        let setting = startup_var("INKWELL_INK_SPEC").unwrap_or_default();
        let (mode, auto) = select_mode(&setting, dir.join("mtp.safetensors").is_file());
        let parsed_k = startup_var("INKWELL_INK_SPEC_K")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok());
        let k_explicit = parsed_k.is_some();
        let max_k = parsed_k
            .unwrap_or(sk::SPEC_MAX_B - 1)
            .clamp(1, sk::SPEC_MAX_B - 1);
        let default_nb = if mode == SpecMode::DFlash2 { 8 } else { max_k + 1 };
        let mtp_nb = startup_var("INKWELL_INK_MTP_NB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(default_nb)
            .clamp(max_k + 1, 8);
        let mtp_th = startup_var("INKWELL_INK_MTP_TH")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .map(|v| v.clamp(0.0, 1.0));
        Self { mode, auto, k_explicit, max_k, mtp_nb, mtp_th }
    }
}

#[cfg(test)]
mod tests {
    use super::{select_mode, SpecMode};

    #[test]
    fn unset_mode_follows_the_checkpoint() {
        assert_eq!(select_mode("", true), (SpecMode::Mtp, true));
        assert_eq!(select_mode("  ", true), (SpecMode::Mtp, true));
        assert_eq!(select_mode("", false), (SpecMode::Off, false));
    }

    #[test]
    fn explicit_mode_ignores_the_checkpoint() {
        for has_mtp in [false, true] {
            for off in ["off", "0", "false", "OFF"] {
                assert_eq!(select_mode(off, has_mtp), (SpecMode::Off, false));
            }
            assert_eq!(select_mode("ngram", has_mtp), (SpecMode::Ngram, false));
            assert_eq!(select_mode(" MTP ", has_mtp), (SpecMode::Mtp, false));
            assert_eq!(select_mode("hybrid", has_mtp), (SpecMode::Hybrid, false));
        }
    }

    #[test]
    fn dflash2_is_explicit_and_never_the_default() {
        for has_mtp in [false, true] {
            for name in ["dflash2", "dflash", " DFlash2 "] {
                assert_eq!(select_mode(name, has_mtp), (SpecMode::DFlash2, false));
            }
            assert_ne!(select_mode("", has_mtp).0, SpecMode::DFlash2);
        }
    }
}
