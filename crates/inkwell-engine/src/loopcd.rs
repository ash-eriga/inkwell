use inkwell_core::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Hidden,
    Logits,
    Adaptive,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Config {
    pub mode: Mode,
    pub omega: f32,
    pub reference: u32,
    pub protect: bool,
}

impl Config {
    pub fn from_env(supported: bool, passes: u32) -> Result<Self> {
        Self::resolve(
            supported,
            passes,
            std::env::var("INKWELL_LOOPCD_MODE").ok().as_deref(),
            std::env::var("INKWELL_LOOPCD_OMEGA").ok().as_deref(),
            std::env::var("INKWELL_LOOPCD_REF").ok().as_deref(),
            std::env::var("INKWELL_LOOPCD_PROTECT_CTRL").as_deref() != Ok("0"),
        )
    }

    fn resolve(
        supported: bool,
        passes: u32,
        mode: Option<&str>,
        omega: Option<&str>,
        reference: Option<&str>,
        protect: bool,
    ) -> Result<Self> {
        let mut mode = match mode.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None if !supported => Mode::Off,
            Some("off" | "0" | "false" | "none") => Mode::Off,
            Some("hidden") => Mode::Hidden,
            Some("logits") => Mode::Logits,
            None | Some("" | "adaptive" | "on" | "1" | "true") => Mode::Adaptive,
            _ => return Err(Error::Invalid("invalid LoopCD mode".into())),
        };
        if !supported && mode != Mode::Off {
            return Err(Error::Invalid("LoopCD requires a looped Inkling model".into()));
        }
        let (default_omega, default_reference) = match mode {
            Mode::Off => (0.0, 0),
            Mode::Hidden => (0.4, 1u32),
            Mode::Logits | Mode::Adaptive => (0.5, 0),
        };
        let omega = omega.map_or(Ok(default_omega), str::parse::<f32>)
            .ok().filter(|v| v.is_finite())
            .ok_or_else(|| Error::Invalid("invalid LoopCD omega".into()))?;
        let reference = reference.map_or(Ok(default_reference), str::parse::<u32>)
            .map_err(|_| Error::Invalid("invalid LoopCD reference pass".into()))?
            .min(passes.saturating_sub(1));
        if omega == 0.0 {
            mode = Mode::Off;
        }
        Ok(Self { mode, omega, reference, protect })
    }
}

#[test]
fn mode_defaults_and_capabilities() {
    assert_eq!(Config::resolve(false, 0, None, None, None, true).unwrap().mode, Mode::Off);
    assert!(Config::resolve(false, 0, Some("hidden"), None, None, true).is_err());
    let cfg = Config::resolve(true, 3, None, None, Some("8"), true).unwrap();
    assert_eq!((cfg.mode, cfg.omega, cfg.reference), (Mode::Adaptive, 0.5, 2));
    assert_eq!(Config::resolve(true, 3, Some("logits"), Some("0"), None, true).unwrap().mode, Mode::Off);
}

#[cfg(test)]
fn oracle(final_logits: &[f32], reference: &[f32], mask: u32, omega: f32,
    adaptive: bool, cap: f32) -> Vec<f32> {
    let mut sorted = final_logits.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let weight = if adaptive {
        let sum: f32 = sorted.iter().map(|&x| (x - sorted[0]).exp()).sum();
        let margin = (1.0 - (sorted[1] - sorted[0]).exp()) / sum;
        omega * (1.0 - margin.clamp(0.0, 1.0))
    } else {
        omega
    };
    final_logits.iter().zip(reference).enumerate().map(|(i, (&z, &r))| {
        let z = if weight == 0.0 || mask & (1 << i) != 0 {
            z
        } else {
            z + weight * (z - r)
        };
        if cap == 0.0 { z } else { cap * (z / cap).tanh() }
    }).collect()
}

#[test]
fn oracle_covers_ties_dominance_mask_softcap_and_zero() {
    assert_eq!(oracle(&[2.0, 2.0], &[0.0, 0.0], 1, 0.5, true, 0.0), [2.0, 3.0]);
    assert_eq!(oracle(&[100.0, 1.0], &[0.0, 0.0], 0, 0.5, true, 0.0), [100.0, 1.0]);
    assert_eq!(oracle(&[2.0, 2.0], &[f32::NAN, 0.0], 0, 0.0, false, 0.0), [2.0, 2.0]);
    assert_eq!(oracle(&[2.0, 2.0], &[0.0, 0.0], 1, 0.5, false, 2.0),
        [2.0 * 1.0f32.tanh(), 2.0 * 1.5f32.tanh()]);
}
