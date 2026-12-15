use super::{invalid_setting, Inputs, OsStr, Result};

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

pub(super) fn parse(input: &Inputs) -> Result<LoopCdPolicy> {
    let values = &input.0;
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
