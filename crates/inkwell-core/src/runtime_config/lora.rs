use std::path::PathBuf;

use super::{invalid_setting, Inputs, OsStr, Result};

/// Startup `LoRA` adapter settings.
#[derive(Debug, Clone)]
pub struct LoraPolicy {
    /// Adapter directory or `.safetensors` file; `None` runs the base model.
    pub path: Option<PathBuf>,
    /// Finite user multiplier on the adapter's own scale.
    pub scale: f32,
}

pub(super) fn parse(input: &Inputs) -> Result<LoraPolicy> {
    let values = &input.0;
    let key = "INKWELL_LORA";
    let path = values.get(OsStr::new(key)).map(|raw| {
        if raw.to_str().is_some_and(|v| v.trim().is_empty()) {
            Err(invalid_setting(values, key, "a non-empty path"))
        } else {
            Ok(PathBuf::from(raw))
        }
    }).transpose()?;
    let key = "INKWELL_LORA_SCALE";
    let scale = values.get(OsStr::new(key)).map_or(Ok(1.0), |raw| raw.to_str()
        .and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite())
        .ok_or_else(|| invalid_setting(values, key, "a finite float")))?;
    Ok(LoraPolicy { path, scale })
}
