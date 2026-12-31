//! Immutable startup environment shared by the CUDA and engine crates.

use std::{collections::BTreeMap, ffi::{OsStr, OsString}, sync::OnceLock};
use crate::{Error, Result};

mod inkling;
mod loopcd;
mod lora;
mod names;
mod qwen4;
mod resources;
mod settings;
#[cfg(test)]
mod tests;

pub use inkling::{InklingAttentionPolicy, InklingAuxPolicy, InklingCh2Policy, InklingConfigPolicy, InklingExpertPolicy, InklingGraphPolicy, InklingKvMode, InklingKvQualityPolicy, InklingProfilerPolicy, InklingProjectionPolicy};
pub use loopcd::{LoopCdMode, LoopCdPolicy};
pub use lora::LoraPolicy;
pub use names::{env_var_suggestion, unknown_env_warnings_from, KNOWN_ENV_VARS};
pub use qwen4::{Qwen4ConfigPolicy, Qwen4MoePolicy, Qwen4MtpPolicy, Qwen4ResidencyPolicy, Qwen4TelemetryPolicy};
pub use resources::{HostRam, KvMode, ResourceConfig};
pub use settings::RuntimeSetting;

/// Read-only process startup configuration.
#[derive(Debug)]
pub struct RuntimeConfig {
    resources: ResourceConfig,
    loopcd: LoopCdPolicy,
    lora: LoraPolicy,
    inkling: InklingConfigPolicy,
    qwen4: Qwen4ConfigPolicy,
    settings: BTreeMap<&'static str, RuntimeSetting>,
    values: BTreeMap<OsString, OsString>,
}

fn invalid_setting(values: &BTreeMap<OsString, OsString>, name: &str, options: &str) -> Error {
    Error::Invalid(format!("{name}={:?}: expected {options}", values.get(OsStr::new(name))))
}

struct Inputs(BTreeMap<OsString, OsString>);

impl Inputs {
    fn switch_opt(&self, key: &str) -> Result<Option<bool>> {
        match self.0.get(OsStr::new(key)).map(|raw| raw.to_str()) {
            None => Ok(None),
            Some(Some("0")) => Ok(Some(false)),
            Some(Some("1")) => Ok(Some(true)),
            _ => Err(invalid_setting(&self.0, key, "0 or 1")),
        }
    }

    fn switch(&self, key: &str) -> Result<bool> {
        Ok(self.switch_opt(key)?.unwrap_or(false))
    }

    fn switch_default_on(&self, key: &str) -> Result<bool> {
        Ok(self.switch_opt(key)?.unwrap_or(true))
    }

    fn present(&self, key: &str) -> bool {
        self.0.contains_key(OsStr::new(key))
    }

    fn probability(&self, key: &str) -> Result<f64> {
        self.0.get(OsStr::new(key)).map_or(Ok(0.0), |raw| {
            raw.to_str().and_then(|s| s.parse::<f64>().ok())
                .filter(|value| (0.0..=1.0).contains(value))
                .ok_or_else(|| invalid_setting(&self.0, key, "a finite probability in 0..=1"))
        })
    }

    fn bounded(&self, key: &str, range: std::ops::RangeInclusive<usize>) -> Result<Option<usize>> {
        self.0.get(OsStr::new(key)).map(|raw| {
            raw.to_str().and_then(|s| s.parse::<usize>().ok()).filter(|value| range.contains(value))
                .ok_or_else(|| invalid_setting(&self.0, key, &format!("an integer in {range:?}")))
        }).transpose()
    }
}

static GLOBAL: OnceLock<std::result::Result<RuntimeConfig, String>> = OnceLock::new();

impl RuntimeConfig {
    /// Parse the process environment.
    ///
    /// # Errors
    /// A recognized setting contains an invalid value.
    pub fn from_env() -> Result<Self> {
        Self::from_pairs(std::env::vars_os())
    }

    /// Parse an environment without changing the process environment.
    ///
    /// # Errors
    /// A recognized setting contains an invalid value.
    pub fn from_pairs<K: Into<OsString>, V: Into<OsString>>(pairs: impl IntoIterator<Item = (K, V)>) -> Result<Self> {
        let values: BTreeMap<OsString, OsString> = pairs.into_iter().map(|(k, v)| (k.into(), v.into())).filter(|(k, _)| k.to_str().is_some_and(|name| KNOWN_ENV_VARS.contains(&name) || name == "CUDA_MODULE_LOADING")).collect();
        let input = Inputs(values);
        Ok(Self {
            resources: resources::parse(&input)?,
            qwen4: qwen4::parse(&input)?,
            inkling: inkling::parse(&input)?,
            loopcd: loopcd::parse(&input)?,
            lora: lora::parse(&input)?,
            settings: settings::parse(&input)?,
            values: input.0,
        })
    }

    /// Return a validated additional startup setting by name, if supplied.
    #[must_use]
    pub fn setting(&self, name: &str) -> Option<&RuntimeSetting> {
        self.settings.get(name)
    }

    /// Render the active policy without exposing path or environment values.
    #[must_use]
    pub fn effective_report(&self) -> String {
        let overrides: BTreeMap<_, _> = self.settings.iter().filter(|(_, value)| {
            !matches!(value, RuntimeSetting::Path(_))
        }).collect();
        format!(
            "resources: {:?}\nqwen4: {:?}\ninkling: {:?}\nloopcd: {:?}\nlora: configured={} scale={}\noverrides: {overrides:?}",
            self.resources, self.qwen4, self.inkling, self.loopcd,
            self.lora.path.is_some(), self.lora.scale,
        )
    }

    /// A recognized setting contains an invalid value.
    /// Obtain the once-parsed startup policy.
    ///
    /// # Errors
    /// A recognized setting contains an invalid value.
    pub fn global() -> Result<&'static Self> {
        GLOBAL.get_or_init(|| Self::from_env().map_err(|e| e.to_string())).as_ref().map_err(|e| Error::Invalid(e.clone()))
    }

    /// Startup switches for Inkling.
    #[must_use]
    pub const fn inkling(&self) -> &InklingConfigPolicy {
        &self.inkling
    }

    /// Startup switches for Qwen4.
    #[must_use]
    pub const fn qwen4(&self) -> &Qwen4ConfigPolicy {
        &self.qwen4
    }

    /// Startup `LoopCD` policy.
    #[must_use]
    pub const fn loopcd(&self) -> &LoopCdPolicy {
        &self.loopcd
    }

    /// Startup `LoRA` adapter policy.
    #[must_use]
    pub const fn lora(&self) -> &LoraPolicy {
        &self.lora
    }

    /// Shared resource policy.
    #[must_use]
    pub const fn resources(&self) -> &ResourceConfig {
        &self.resources
    }
}

/// Read a compatibility setting from the immutable startup snapshot.
///
/// # Errors
/// The value is absent or not Unicode.
pub fn startup_var(key: &str) -> std::result::Result<String, std::env::VarError> {
    let raw = startup_var_os(key).ok_or(std::env::VarError::NotPresent)?;
    raw.into_string().map_err(std::env::VarError::NotUnicode)
}

/// Read a compatibility setting without requiring Unicode.
#[must_use]
pub fn startup_var_os(key: &str) -> Option<OsString> {
    RuntimeConfig::global().ok()?.values.get(OsStr::new(key)).cloned()
}
