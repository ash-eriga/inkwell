use std::{collections::BTreeMap, ffi::OsStr, path::PathBuf};

use super::{invalid_setting, Inputs, Result};

/// A validated supplementary startup setting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RuntimeSetting {
    /// A switch, interpreted according to the setting's legacy semantics.
    Switch(bool),
    /// A bounded nonnegative integer.
    Count(usize),
    /// A filesystem path, which need not be Unicode.
    Path(PathBuf),
}

const COUNTS: &[(&str, usize, usize)] = &[
    ("INKWELL_QWEN4_CTX", 1, usize::MAX),
    ("INKWELL_QWEN4_PLE_EOS", 0, u32::MAX as usize),
    ("INKWELL_Q4_MOE_NARROW_MIN", 0, usize::MAX),
    ("INKWELL_Q4_MOE_NARROW_MAX", 0, usize::MAX),
    ("INKWELL_Q4_MOE_PANEL_MIN", 0, usize::MAX),
    ("INKWELL_Q4_MOE_WIDE_GROUPED_MAX", 0, usize::MAX),
    ("INKWELL_EXL3_PF_DP4A", 0, 2),
    ("INKWELL_EXL3_PF_DP4A_STAGED_MIN", 16, 129),
    ("INKWELL_PREFILL_CHUNK", 1, usize::MAX),
    ("INKWELL_PREFIX_CACHE_MIN_HITS", 1, 5),
    ("INKWELL_DEBUG_POOL", 0, usize::MAX >> 20),
];
const OPT_IN: &[&str] = &[
    "INKWELL_PREFIX_DISK_CACHE",
    "INKWELL_Q4_ATTN_ONLINE_PF", "INKWELL_Q4_ATTN_ONLINE_PP",
    "INKWELL_Q4_BATCH_DRAFTER",
    "INKWELL_Q4_HC_F16_DP4A", "INKWELL_Q4_HC_F16_GEMM",
    "INKWELL_Q4_MOE_NARROW_DP4A", "INKWELL_Q4_MOE_WIDE_GROUPED",
    "INKWELL_Q4_HOST_RAM_PRELOAD",
    "INKWELL_Q4_DECODE_DP4A", "INKWELL_Q4_DN_RESIDENT",
    "INKWELL_Q4_HC_NORM_F32", "INKWELL_CH2NOPLESS",
];
const OPT_OUT: &[&str] = &[
    "INKWELL_Q4_KV_CACHE",
    "INKWELL_FUSED_HOST",
    "INKWELL_LOOPCD_PROTECT_CTRL",
];

pub(super) fn parse(input: &Inputs) -> Result<BTreeMap<&'static str, RuntimeSetting>> {
    let mut result = BTreeMap::new();
    for &(key, min, max) in COUNTS {
        if let Some(value) = input.bounded(key, min..=max)? {
            result.insert(key, RuntimeSetting::Count(value));
        }
    }
    let key = "INKWELL_Q4_ATTN_PF_SPLITS";
    if let Some(value) = input.bounded(key, 4..=32)? {
        if !matches!(value, 4 | 8 | 32) {
            return Err(invalid_setting(&input.0, key, "4, 8 or 32"));
        }
        result.insert(key, RuntimeSetting::Count(value));
    }
    for &key in OPT_IN.iter().chain(OPT_OUT) {
        if let Some(raw) = input.0.get(OsStr::new(key)) {
            if !matches!(raw.to_str(), Some("0" | "1")) {
                return Err(invalid_setting(&input.0, key, "0 or 1"));
            }
            let enabled = if OPT_IN.contains(&key) { raw == "1" } else { raw != "0" };
            result.insert(key, RuntimeSetting::Switch(enabled));
        }
    }
    for key in ["INKWELL_MODEL", "INKWELL_MODELS_DIR", "INKWELL_PREFIX_CACHE_DIR"] {
        if let Some(raw) = input.0.get(OsStr::new(key)) {
            result.insert(key, RuntimeSetting::Path(PathBuf::from(raw)));
        }
    }
    Ok(result)
}
