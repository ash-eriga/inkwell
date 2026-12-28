use super::*;

#[test]
fn moe_settings_preserve_defaults_and_clamp_order() {
    let defaults = RuntimeConfig::from_pairs(std::iter::empty::<(&str, &str)>()).expect("defaults");
    let moe = defaults.qwen4().moe_policy;
    assert_eq!((moe.panel_min, moe.narrow_range, moe.wide_max), (Some(16), (2, 15), 128));
    assert!(!moe.panel_fuse && moe.narrow_dp4a && moe.wide_grouped);
    let keys = [
        "INKWELL_Q4_MOE_PANEL_MIN", "INKWELL_Q4_MOE_NARROW_DP4A",
        "INKWELL_Q4_MOE_NARROW_MIN", "INKWELL_Q4_MOE_NARROW_MAX",
        "INKWELL_Q4_MOE_WIDE_GROUPED", "INKWELL_Q4_MOE_WIDE_GROUPED_MAX",
        "INKWELL_Q4_PANEL_FUSE",
    ];
    let cfg = RuntimeConfig::from_pairs(keys.into_iter().zip(["15", "1", "200", "1", "1", "0", "0"]))
        .expect("numeric clamps and presence switch");
    let moe = cfg.qwen4().moe_policy;
    assert_eq!((moe.panel_min, moe.narrow_range, moe.wide_max), (None, (15, 15), 32));
    assert!(moe.panel_fuse && moe.narrow_dp4a && moe.wide_grouped);
    let cfg = RuntimeConfig::from_pairs(keys.into_iter().zip(["16", "0", "0", "1000", "0", "1000", "1"]))
        .expect("valid overrides");
    let moe = cfg.qwen4().moe_policy;
    assert_eq!((moe.panel_min, moe.narrow_range, moe.wide_max), (Some(16), (1, 63), 128));
    assert!(moe.panel_fuse && !moe.narrow_dp4a && !moe.wide_grouped);
    for key in keys {
        let error = RuntimeConfig::from_pairs([(key, "bad")]).expect_err("malformed control");
        assert!(error.to_string().contains(key));
    }
}

#[test]
fn report_is_deterministic_and_typo_is_not_recognized() {
    let pairs = [("INKWELL_MODEL", "/private/model"), ("INKWELL_Q4_ATTN_ONLINE_PF", "1")];
    let a = RuntimeConfig::from_pairs(pairs).expect("valid settings");
    let b = RuntimeConfig::from_pairs(pairs.into_iter().rev()).expect("valid settings");
    assert_eq!(a.effective_report(), b.effective_report());
    assert!(!a.effective_report().contains("/private/model"));
    assert_eq!(a.setting("INKWELL_Q4_ATTN_ONLINE_PF"), Some(&RuntimeSetting::Switch(true)));
    assert_eq!(unknown_env_warnings_from(["INKWELL_Q4_DRAFTS"]), ["INKWELL_Q4_DRAFTS"]);
    assert_eq!(env_var_suggestion("INKWELL_Q4_DRAFTS"), Some("INKWELL_MTP_DRAFTS"));
}

#[test]
fn lora_settings_default_parse_and_reject_bad_values() {
    let defaults = RuntimeConfig::from_pairs(std::iter::empty::<(&str, &str)>()).expect("defaults");
    assert!(defaults.lora().path.is_none());
    assert_eq!(defaults.lora().scale.to_bits(), 1.0_f32.to_bits());
    assert!(defaults.effective_report().contains("lora: configured=false scale=1\n"));
    let config = RuntimeConfig::from_pairs([("INKWELL_LORA", "/private/adapter"), ("INKWELL_LORA_SCALE", "-0.5")])
        .expect("valid adapter settings");
    assert_eq!(config.lora().path.as_deref(), Some(std::path::Path::new("/private/adapter")));
    assert_eq!(config.lora().scale.to_bits(), (-0.5_f32).to_bits());
    let report = config.effective_report();
    assert!(report.contains("lora: configured=true scale=-0.5\n"));
    assert!(!report.contains("private") && !report.contains("adapter"));
    for (key, bad) in [
        ("INKWELL_LORA", ""), ("INKWELL_LORA", " \t"),
        ("INKWELL_LORA_SCALE", ""), ("INKWELL_LORA_SCALE", "strong"),
        ("INKWELL_LORA_SCALE", "NaN"), ("INKWELL_LORA_SCALE", "inf"),
    ] {
        let error = RuntimeConfig::from_pairs([(key, bad)]).expect_err("invalid adapter setting").to_string();
        assert!(error.contains(&format!("{key}=")), "{error}");
    }
    assert_eq!(unknown_env_warnings_from(["INKWELL_LORA", "INKWELL_LORA_SCALE"]), Vec::<String>::new());
}

#[test]
fn supplementary_settings_reject_bad_values() {
    for (key, invalid) in [
        ("INKWELL_Q4_ATTN_ONLINE_PF", ""),
        ("INKWELL_Q4_ATTN_ONLINE_PP", "true"),
        ("INKWELL_QWEN4_CTX", "-1"),
        ("INKWELL_Q4_ATTN_PF_SPLITS", "16"),
        ("INKWELL_QWEN4_PLE_EOS", "4294967296"),
    ] {
        assert!(RuntimeConfig::from_pairs([(key, invalid)]).expect_err("bad input").to_string().contains(key));
    }
}

#[test]
fn explicit_pairs_validate_reserve_and_parse_switches() {
    let config = RuntimeConfig::from_pairs([("INKWELL_Q4_HOST_RAM_MB", "all"), ("INKWELL_NO_GRAPHS", "1")]).expect("valid example");
    assert_eq!(config.resources().host_ram_mb, HostRam::All);
    assert_eq!(config.resources().host_ram_reserve_mib, 3072);
    assert!(!config.inkling().graph_policy.graphs);
    assert!(RuntimeConfig::from_pairs([("INKWELL_Q4_HOST_RAM_RESERVE_MB", "-1")]).is_err());
    assert_eq!(unknown_env_warnings_from(["INKWELL_NO_GRAPHS", "INKWELL_MISSPELLED"]), ["INKWELL_MISSPELLED"]);
}

#[test]
fn numeric_and_enum_settings_reject_invalid_explicit_values() {
    let defaults = RuntimeConfig::from_pairs(std::iter::empty::<(&str, &str)>()).expect("defaults");
    assert_eq!(defaults.resources().kv_mode, KvMode::Nvfp4Ram);
    assert_eq!(defaults.loopcd().mode, LoopCdMode::Default);
    for (name, bad) in [
        ("INKWELL_POOL_MB", ""),
        ("INKWELL_POOL_RESERVE_MB", "not a number"),
        ("INKWELL_Q4_VRAM_CAP_MB", "18446744073709551616"),
        ("INKWELL_Q4_PF_ROWS", "257"),
        ("INKWELL_MTP_DRAFTS", "5"),
        ("INKWELL_LOOPCD_OMEGA", "inf"),
        ("INKWELL_LOOPCD_REF", "4294967296"),
        ("INKWELL_LOOPCD_MODE", "unknown"),
        ("INKWELL_Q4_KV_MODE", "unknown"),
    ] {
        let error = RuntimeConfig::from_pairs([(name, bad)]).expect_err("invalid setting").to_string();
        assert!(error.contains(name));
        assert!(error.contains(bad));
    }
    let config = RuntimeConfig::from_pairs([
        ("INKWELL_Q4_KV_MODE", ""),
        ("INKWELL_LOOPCD_MODE", "Hidden"),
        ("INKWELL_LOOPCD_OMEGA", "0.5"),
        ("INKWELL_POOL_MB", "128"),
    ]).expect("valid settings");
    assert_eq!(config.resources().kv_mode, KvMode::Nvfp4Ram);
    assert_eq!(config.resources().pool_mb, Some(128));
    assert_eq!(config.loopcd().mode, LoopCdMode::Hidden);
    assert_eq!(config.loopcd().omega.map(f32::to_bits), Some(0.5_f32.to_bits()));
}
