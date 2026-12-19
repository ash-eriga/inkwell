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
    pub fn from_env(passes: u32) -> Result<Self> {
        Self::resolve(passes, inkwell_core::runtime_config::RuntimeConfig::global()?.loopcd())
    }

    fn resolve(passes: u32, policy: &inkwell_core::runtime_config::LoopCdPolicy) -> Result<Self> {
        use inkwell_core::runtime_config::LoopCdMode;
        let mut mode = match policy.mode {
            LoopCdMode::Default if passes == 0 => Mode::Off,
            LoopCdMode::Off => Mode::Off,
            LoopCdMode::Hidden => Mode::Hidden,
            LoopCdMode::Logits => Mode::Logits,
            LoopCdMode::Default | LoopCdMode::Adaptive => Mode::Adaptive,
        };
        if passes == 0 && mode != Mode::Off {
            return Err(Error::Invalid("LoopCD requires a looped Inkling model".into()));
        }
        let (default_omega, default_reference) = match mode {
            Mode::Off => (0.0, 0),
            Mode::Hidden => (0.4, 1u32),
            Mode::Logits | Mode::Adaptive => (0.5, 0),
        };
        let omega = policy.omega.unwrap_or(default_omega);
        let reference = policy.ref_mode.unwrap_or(default_reference).min(passes.saturating_sub(1));
        if omega == 0.0 {
            mode = Mode::Off;
        }
        Ok(Self { mode, omega, reference, protect: policy.protect_ctrl })
    }
}

#[test]
fn mode_defaults_and_capabilities() {
    use inkwell_core::runtime_config::{LoopCdMode, LoopCdPolicy};
    let mut policy = LoopCdPolicy { mode: LoopCdMode::Default, omega: None, ref_mode: None, protect_ctrl: true };
    assert_eq!(Config::resolve(0, &policy).unwrap().mode, Mode::Off);
    policy.mode = LoopCdMode::Hidden;
    assert!(Config::resolve(0, &policy).is_err());
    policy.mode = LoopCdMode::Default;
    policy.ref_mode = Some(8);
    let cfg = Config::resolve(3, &policy).unwrap();
    assert_eq!((cfg.mode, cfg.omega.to_bits(), cfg.reference), (Mode::Adaptive, 0.5_f32.to_bits(), 2));
    policy.mode = LoopCdMode::Logits;
    policy.omega = Some(0.0);
    assert_eq!(Config::resolve(3, &policy).unwrap().mode, Mode::Off);
}

#[cfg(test)]
fn oracle(final_logits: &[f32], reference: &[f32], mask: u32, omega: f32,
    mode: Mode, cap: f32) -> Vec<f32> {
    let mut sorted = final_logits.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let weight = if mode == Mode::Adaptive {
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
    assert_eq!(oracle(&[2.0, 2.0], &[0.0, 0.0], 1, 0.5, Mode::Adaptive, 0.0), [2.0, 3.0]);
    assert_eq!(oracle(&[100.0, 1.0], &[0.0, 0.0], 0, 0.5, Mode::Adaptive, 0.0), [100.0, 1.0]);
    assert_eq!(oracle(&[2.0, 2.0], &[f32::NAN, 0.0], 0, 0.0, Mode::Logits, 0.0), [2.0, 2.0]);
    assert_eq!(oracle(&[2.0, 2.0], &[0.0, 0.0], 1, 0.5, Mode::Logits, 2.0),
        [2.0 * 1.0f32.tanh(), 2.0 * 1.5f32.tanh()]);
}

#[test]
#[ignore = "native CUDA parity; run on the GPU validation queue"]
fn loopcd_device_matches_oracle() {
    use inkwell_cuda::inkling;
    let mut c = crate::test_device::TestDevice::open();
    for (logits, reference, mask, omega, mode, cap) in [
        ([2.0, 2.0], [0.0, 0.0], 1u32, 0.5, Mode::Adaptive, 0.0),
        ([100.0, 1.0], [f32::NAN, 0.0], 0, 0.5, Mode::Adaptive, 0.0),
        ([2.0, 2.0], [f32::NAN, 0.0], 0, 0.0, Mode::Logits, 0.0),
        ([2.0, 2.0], [0.0, 0.0], 1, 0.5, Mode::Logits, 2.0),
        ([1.0, 3.0], [2.0, 4.0], 0, 0.4, Mode::Hidden, 0.0),
    ] {
        let z = c.upload_f32(&logits);
        let r = c.upload_f32(&reference);
        let bits = c.upload(&mask.to_le_bytes());
        let weight = c.arena.alloc(4).unwrap();
        let stream = &c.gpu.streams.compute;
        inkling::loopcd(&z, &r, (mask != 0).then_some(&bits),
            (mode == Mode::Adaptive).then_some(&weight), logits.len(), omega, mode == Mode::Hidden, stream).unwrap();
        if cap != 0.0 {
            inkling::softcap(&z, logits.len(), cap, stream).unwrap();
        }
        let expected = oracle(&logits, &reference, mask, omega, mode, cap);
        for (actual, expected) in c.read_f32(z).into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6, "{mode:?}: {actual} != {expected}");
        }
    }
}
