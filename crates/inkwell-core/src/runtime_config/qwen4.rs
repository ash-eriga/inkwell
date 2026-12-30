use super::{Inputs, Result};

/// Mtp switches.
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4MtpPolicy {
    /// Enabled when `INKWELL_Q4_RECLAIM_MTP` is set.
    pub reclaim_mtp: bool,
    /// Enabled when `INKWELL_FORCE_REJECT` is set.
    pub force_reject: bool,
    /// Stop sampled drafting after a proposal below this probability; zero disables it.
    pub min_draft_prob: f64,
}

#[test]
fn adaptive_mtp_is_default_and_explicit_counts_disable_it() {
    use super::RuntimeConfig;
    let defaults = RuntimeConfig::from_pairs([] as [(&str, &str); 0]).unwrap();
    let default = defaults.qwen4();
    assert_eq!((default.mtp_drafts, default.adaptive_mtp), (4, true));
    for (key, raw, expected) in [
        ("INKWELL_MTP_DRAFTS", "0", 0),
        ("INKWELL_MTP_DRAFTS", "1", 1),
        ("INKWELL_Q4_MTP_DRAFTS", "2", 2),
    ] {
        let runtime = RuntimeConfig::from_pairs([(key, raw)]).unwrap();
        let cfg = runtime.qwen4();
        assert_eq!((cfg.mtp_drafts, cfg.adaptive_mtp), (expected, false));
    }
    let err = RuntimeConfig::from_pairs([("INKWELL_Q4_MTP_DRAFTS", "5")])
        .expect_err("out-of-range draft count").to_string();
    assert!(err.contains("INKWELL_Q4_MTP_DRAFTS"));
}

#[test]
fn rolling_residency_is_kept_by_default_and_can_be_disabled() {
    use super::RuntimeConfig;
    let defaults = RuntimeConfig::from_pairs([] as [(&str, &str); 0]).unwrap();
    assert!(defaults.qwen4().residency_policy.keep_residency);
    let disabled = RuntimeConfig::from_pairs([("INKWELL_Q4_KEEP_RESIDENCY", "0")]).unwrap();
    assert!(!disabled.qwen4().residency_policy.keep_residency);
    let enabled = RuntimeConfig::from_pairs([("INKWELL_Q4_KEEP_RESIDENCY", "1")]).unwrap();
    assert!(enabled.qwen4().residency_policy.keep_residency);
}

#[test]
fn session_stash_is_opt_in_and_strictly_boolean() {
    use super::RuntimeConfig;
    let key = "INKWELL_Q4_SESSION_STASH";
    let defaults = RuntimeConfig::from_pairs([] as [(&str, &str); 0]).unwrap();
    assert!(!defaults.qwen4().residency_policy.session_stash);
    for (raw, expected) in [("0", false), ("1", true)] {
        let runtime = RuntimeConfig::from_pairs([(key, raw)]).unwrap();
        assert_eq!(runtime.qwen4().residency_policy.session_stash, expected);
    }
    let err = RuntimeConfig::from_pairs([(key, "yes")]).expect_err("malformed switch").to_string();
    assert!(err.contains(key));
}

#[test]
fn dp4a_attention_is_on_by_default_and_can_be_disabled() {
    use super::RuntimeConfig;
    let key = "INKWELL_Q4_ATTN_DP4A";
    let defaults = RuntimeConfig::from_pairs([] as [(&str, &str); 0]).unwrap();
    assert!(defaults.qwen4().attn_dp4a);
    let disabled = RuntimeConfig::from_pairs([(key, "0")]).unwrap();
    assert!(!disabled.qwen4().attn_dp4a);
    let enabled = RuntimeConfig::from_pairs([(key, "1")]).unwrap();
    assert!(enabled.qwen4().attn_dp4a);
    let err = RuntimeConfig::from_pairs([(key, "off")]).expect_err("malformed switch").to_string();
    assert!(err.contains(key));
}

#[test]
fn prefix_slots_default_to_one_and_are_bounded() {
    use super::RuntimeConfig;
    let key = "INKWELL_Q4_PREFIX_SLOTS";
    let defaults = RuntimeConfig::from_pairs([] as [(&str, &str); 0]).unwrap();
    assert_eq!(defaults.qwen4().residency_policy.prefix_slots, 1);
    for (raw, expected) in [("1", 1), ("4", 4), ("8", 8)] {
        let runtime = RuntimeConfig::from_pairs([(key, raw)]).unwrap();
        assert_eq!(runtime.qwen4().residency_policy.prefix_slots, expected);
    }
    for raw in ["0", "9", "-1", "", "four"] {
        let err = RuntimeConfig::from_pairs([(key, raw)]).expect_err("invalid slot count").to_string();
        assert!(err.contains(key), "{err}");
    }
}

#[test]
fn rotating_kv_slab_is_on_by_default_and_can_be_disabled() {
    use super::RuntimeConfig;
    let key = "INKWELL_Q4_KV_ROTATE_SLAB";
    let defaults = RuntimeConfig::from_pairs([] as [(&str, &str); 0]).unwrap();
    assert!(defaults.qwen4().kv_rotate_slab);
    let disabled = RuntimeConfig::from_pairs([(key, "0")]).unwrap();
    assert!(!disabled.qwen4().kv_rotate_slab);
    let enabled = RuntimeConfig::from_pairs([(key, "1")]).unwrap();
    assert!(enabled.qwen4().kv_rotate_slab);
    let err = RuntimeConfig::from_pairs([(key, "off")]).expect_err("malformed switch").to_string();
    assert!(err.contains(key));
}

#[test]
fn draft_probability_bounds() {
    use super::RuntimeConfig;
    let key = "INKWELL_Q4_MTP_MIN_PROB";
    assert!((RuntimeConfig::from_pairs([] as [(&str, &str); 0]).unwrap().qwen4().mtp_policy.min_draft_prob - 0.25).abs() < f64::EPSILON);
    for raw in ["0", "0.5", "1"] {
        let value = RuntimeConfig::from_pairs([(key, raw)]).unwrap().qwen4().mtp_policy.min_draft_prob;
        assert!((value - raw.parse::<f64>().unwrap()).abs() < f64::EPSILON);
    }
    for raw in ["NaN", "inf", "-inf", "-0.1", "1.1", "", "bad"] {
        assert!(RuntimeConfig::from_pairs([(key, raw)]).is_err());
    }
}

/// Residency switches.
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4ResidencyPolicy {
    /// Keep rolling bank residency across sequences (default on; set
    /// `INKWELL_Q4_KEEP_RESIDENCY=0` to clear rolling slots on reset).
    pub keep_residency: bool,
    /// Keep a host copy of a long session while an unrelated request runs
    /// (default off; set `INKWELL_Q4_SESSION_STASH=1` to enable).
    pub session_stash: bool,
    /// Prefix checkpoints kept at different depths of one session, `1..=8`
    /// (`INKWELL_Q4_PREFIX_SLOTS`, default 1). More than one also keeps the
    /// progress of a cancelled prefill.
    pub prefix_slots: usize,
}

/// Telemetry switches.
#[expect(clippy::struct_excessive_bools, reason = "Independent diagnostics")]
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4TelemetryPolicy {
    /// Enabled when `INKWELL_Q4_PROFILE` is set.
    pub profile: bool,
    /// Enabled when `INKWELL_Q4_MEMDBG` is set.
    pub memdbg: bool,
    /// Record timed CUDA events around prefill stages.
    pub prefill_events: bool,
    /// Record timed CUDA events around decode stages.
    pub decode_events: bool,
}

/// Moe switches.
#[expect(clippy::struct_excessive_bools, reason = "Independent kernel opt-ins combine without creating mutually exclusive states")]
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4MoePolicy {
    /// Maximum CPU threads for resident expert fills.
    pub fill_threads: usize,
    /// Pinned `SmartMemory` backing cap in MiB; none uses the automatic cap.
    pub smart_pinned_mib: Option<usize>,
    /// Minimum rows for the panel path, if enabled.
    pub panel_min: Option<usize>,
    /// Enable narrow DP4A groups.
    pub narrow_dp4a: bool,
    /// Inclusive narrow group size bounds.
    pub narrow_range: (usize, usize),
    /// Enable wide grouped kernels.
    pub wide_grouped: bool,
    /// Maximum wide group size.
    pub wide_max: usize,
    /// Enabled when `INKWELL_Q4_PANEL_FUSE` is set.
    pub panel_fuse: bool,
    /// Enabled when `INKWELL_Q4_NOFUSED` is set.
    pub no_fused: bool,
}

/// Startup switches for Qwen4.
#[expect(clippy::struct_excessive_bools, reason = "Independent startup policy flags")]
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4ConfigPolicy {
    /// Moe switches.
    pub moe_policy: Qwen4MoePolicy,
    /// Telemetry switches.
    pub telemetry_policy: Qwen4TelemetryPolicy,
    /// Residency switches.
    pub residency_policy: Qwen4ResidencyPolicy,
    /// Mtp switches.
    pub mtp_policy: Qwen4MtpPolicy,
    /// Validated `INKWELL_MTP_DRAFTS` value.
    pub mtp_drafts: usize,
    /// Whether no draft count was fixed by the user (adaptive depth is on).
    pub adaptive_mtp: bool,
    /// Validated `INKWELL_Q4_PF_ROWS` value.
    pub prefill_rows: usize,
    /// Pool routed `MoE` computation across tiled prefill chunks (`INKWELL_Q4_PF_CROSS_TILE_MOE`).
    /// Enabled by default; set `INKWELL_Q4_PF_CROSS_TILE_MOE=0` to opt out.
    pub cross_tile_moe: bool,
    /// Maximum GPU seats per RAM-backed KV layer.
    pub kv_seats: usize,
    /// Validated `INKWELL_DRAFT_VOCAB` value.
    pub draft_vocab: usize,
    /// Enabled when `INKWELL_Q4_GRAPHS` is set.
    pub graphs: bool,
    /// Opt into reduced-precision normalization with `INKWELL_Q4_NORM_F32`.
    /// The default (`false`) preserves exact FP64 normalization.
    pub norm_f32: bool,
    /// Legacy prefill-only HC normalization opt-in.
    pub hc_norm_f32: bool,
    /// Int8 DP4A kernels for online prefill attention (default on; set
    /// `INKWELL_Q4_ATTN_DP4A=0` to use the FP32 online kernels).
    pub attn_dp4a: bool,
    /// Rotate one full NVFP4 KV layer through dead FFN scratch during tiled
    /// prefill once seats overflow (default on; set `INKWELL_Q4_KV_ROTATE_SLAB=0`
    /// to force wave-by-wave seat paging).
    pub kv_rotate_slab: bool,
}

pub(super) fn parse(input: &Inputs) -> Result<Qwen4ConfigPolicy> {
    let present = |key| input.present(key);
    let bounded = |key, range, default| input.bounded(key, range).map(|value| value.unwrap_or(default));
    let count = |key| input.bounded(key, 0..=usize::MAX);
    let narrow_min = count("INKWELL_Q4_MOE_NARROW_MIN")?.unwrap_or(2).clamp(1, 15);
    let narrow_max = count("INKWELL_Q4_MOE_NARROW_MAX")?.unwrap_or(15).clamp(narrow_min, 63);
    Ok(Qwen4ConfigPolicy {
                moe_policy: Qwen4MoePolicy {
                    fill_threads: bounded("INKWELL_Q4_FILL_THREADS", 1..=4, 4)?.min(std::thread::available_parallelism().map_or(1, std::num::NonZero::get)),
                    smart_pinned_mib: count("INKWELL_Q4_SMART_PINNED_MB")?,
                    panel_min: Some(count("INKWELL_Q4_MOE_PANEL_MIN")?.unwrap_or(16)).filter(|&value| value >= 16),
                    narrow_dp4a: input.switch("INKWELL_Q4_MOE_NARROW_DP4A")? || !present("INKWELL_Q4_MOE_NARROW_DP4A"),
                    narrow_range: (narrow_min, narrow_max),
                    wide_grouped: input.switch("INKWELL_Q4_MOE_WIDE_GROUPED")? || !present("INKWELL_Q4_MOE_WIDE_GROUPED"),
                    wide_max: count("INKWELL_Q4_MOE_WIDE_GROUPED_MAX")?.unwrap_or(128).clamp(32, 128),
                    panel_fuse: {
                        input.switch("INKWELL_Q4_PANEL_FUSE")?;
                        present("INKWELL_Q4_PANEL_FUSE")
                    },
                    no_fused: present("INKWELL_Q4_NOFUSED"),
                },
                telemetry_policy: Qwen4TelemetryPolicy {
                    profile: present("INKWELL_Q4_PROFILE"),
                    memdbg: present("INKWELL_Q4_MEMDBG"),
                    prefill_events: input.switch("INKWELL_Q4_PF_EVENTS")?,
                    decode_events: input.switch("INKWELL_Q4_DEC_EVENTS")?,
                },
                residency_policy: Qwen4ResidencyPolicy {
                    keep_residency: !present("INKWELL_Q4_KEEP_RESIDENCY")
                        || input.switch("INKWELL_Q4_KEEP_RESIDENCY")?,
                    session_stash: input.switch("INKWELL_Q4_SESSION_STASH")?,
                    prefix_slots: bounded("INKWELL_Q4_PREFIX_SLOTS", 1..=8, 1)?,
                },
                mtp_policy: Qwen4MtpPolicy {
                    reclaim_mtp: present("INKWELL_Q4_RECLAIM_MTP"),
                    force_reject: present("INKWELL_FORCE_REJECT"),
                    min_draft_prob: if present("INKWELL_Q4_MTP_MIN_PROB") { input.probability("INKWELL_Q4_MTP_MIN_PROB")? } else { 0.25 },
                },
                mtp_drafts: input.bounded("INKWELL_MTP_DRAFTS", 0..=4)?
                    .or(input.bounded("INKWELL_Q4_MTP_DRAFTS", 0..=4)?)
                    .unwrap_or(4),
                adaptive_mtp: !present("INKWELL_MTP_DRAFTS") && !present("INKWELL_Q4_MTP_DRAFTS"),
                kv_seats: bounded("INKWELL_Q4_KV_SEATS", 256..=32_768, 18_432)?,
                prefill_rows: bounded("INKWELL_Q4_PF_ROWS", 1..=256, 256)?,
                cross_tile_moe: !present("INKWELL_Q4_PF_CROSS_TILE_MOE")
                    || input.switch("INKWELL_Q4_PF_CROSS_TILE_MOE")?,
                draft_vocab: bounded("INKWELL_DRAFT_VOCAB", 0..=usize::MAX, 32_768)?,
                graphs: input.switch("INKWELL_Q4_GRAPHS")?,
                norm_f32: input.switch("INKWELL_Q4_NORM_F32")?,
                hc_norm_f32: input.switch("INKWELL_Q4_HC_NORM_F32")?,
                attn_dp4a: !present("INKWELL_Q4_ATTN_DP4A")
                    || input.switch("INKWELL_Q4_ATTN_DP4A")?,
                kv_rotate_slab: !present("INKWELL_Q4_KV_ROTATE_SLAB")
                    || input.switch("INKWELL_Q4_KV_ROTATE_SLAB")?,
            })
}
