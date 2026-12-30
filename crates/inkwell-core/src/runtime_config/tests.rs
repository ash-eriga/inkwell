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

#[test]
fn inkling_prefill_chunk_is_bounded() {
    let defaults = RuntimeConfig::from_pairs(std::iter::empty::<(&str, &str)>()).expect("defaults");
    assert_eq!(defaults.inkling().prefill_chunk, 256);
    let off = RuntimeConfig::from_pairs([("INKWELL_INK_PREFILL_CHUNK", "0")]).expect("off");
    assert_eq!(off.inkling().prefill_chunk, 0);
    let max = RuntimeConfig::from_pairs([("INKWELL_INK_PREFILL_CHUNK", "256")]).expect("max");
    assert_eq!(max.inkling().prefill_chunk, 256);
    let err = RuntimeConfig::from_pairs([("INKWELL_INK_PREFILL_CHUNK", "257")]).expect_err("over max");
    assert!(err.to_string().contains("INKWELL_INK_PREFILL_CHUNK"));
}

#[test]
fn inkling_prefill_macro_is_bounded() {
    let key = "INKWELL_INK_PREFILL_MACRO";
    let defaults = RuntimeConfig::from_pairs(std::iter::empty::<(&str, &str)>()).expect("defaults");
    assert_eq!(defaults.inkling().prefill_macro, 16);
    let off = RuntimeConfig::from_pairs([(key, "1")]).expect("off");
    assert_eq!(off.inkling().prefill_macro, 1);
    let max = RuntimeConfig::from_pairs([(key, "64")]).expect("max");
    assert_eq!(max.inkling().prefill_macro, 64);
    assert!(RuntimeConfig::from_pairs([(key, "0")]).expect_err("below min").to_string().contains(key));
    assert!(RuntimeConfig::from_pairs([(key, "65")]).expect_err("over max").to_string().contains(key));
    assert_eq!(unknown_env_warnings_from([key]), Vec::<&str>::new());
}

#[test]
fn inkling_bounded_swa_defaults_on_and_allows_opt_out() {
    let key = "INKWELL_INK_SWA_BOUNDED";
    let defaults = RuntimeConfig::from_pairs(std::iter::empty::<(&str, &str)>()).expect("defaults");
    assert!(defaults.inkling().attention_policy.swa_bounded);
    for (value, enabled) in [("0", false), ("1", true)] {
        let cfg = RuntimeConfig::from_pairs([(key, value)]).expect("valid switch");
        assert_eq!(cfg.inkling().attention_policy.swa_bounded, enabled);
    }
    let err = RuntimeConfig::from_pairs([(key, "yes")]).expect_err("not a switch value");
    assert!(err.to_string().contains(key));
    assert_eq!(unknown_env_warnings_from([key]), Vec::<&str>::new());
}

#[test]
fn inkling_pf_moe_dp4a_defaults_on_and_allows_opt_out() {
    let key = "INKWELL_INK_PF_MOE_DP4A";
    let defaults = RuntimeConfig::from_pairs(std::iter::empty::<(&str, &str)>()).expect("defaults");
    assert!(defaults.inkling().pf_moe_dp4a);
    for (value, enabled) in [("0", false), ("1", true)] {
        let cfg = RuntimeConfig::from_pairs([(key, value)]).expect("valid switch");
        assert_eq!(cfg.inkling().pf_moe_dp4a, enabled);
    }
    assert!(RuntimeConfig::from_pairs([(key, "yes")]).expect_err("not a switch").to_string().contains(key));
    assert_eq!(unknown_env_warnings_from([key]), Vec::<&str>::new());
}

#[test]
fn inkling_attn_dp4a_defaults_on_and_allows_opt_out() {
    let key = "INKWELL_INK_ATTN_DP4A";
    let defaults = RuntimeConfig::from_pairs(std::iter::empty::<(&str, &str)>()).expect("defaults");
    assert!(defaults.inkling().attention_policy.attn_dp4a);
    for (value, enabled) in [("0", false), ("1", true)] {
        let cfg = RuntimeConfig::from_pairs([(key, value)]).expect("valid switch");
        assert_eq!(cfg.inkling().attention_policy.attn_dp4a, enabled);
    }
    assert!(RuntimeConfig::from_pairs([(key, "yes")]).expect_err("not a switch").to_string().contains(key));
    assert_eq!(unknown_env_warnings_from([key]), Vec::<&str>::new());
}

#[test]
fn inkling_spec_kv_pair_defaults_on_and_allows_opt_out() {
    let key = "INKWELL_INK_SPEC_KV_PAIR";
    let defaults = RuntimeConfig::from_pairs(std::iter::empty::<(&str, &str)>()).expect("defaults");
    assert!(defaults.inkling().attention_policy.spec_kv_pair);
    for (value, enabled) in [("0", false), ("1", true)] {
        let cfg = RuntimeConfig::from_pairs([(key, value)]).expect("valid switch");
        assert_eq!(cfg.inkling().attention_policy.spec_kv_pair, enabled);
    }
    assert!(RuntimeConfig::from_pairs([(key, "yes")]).expect_err("not a switch").to_string().contains(key));
    assert_eq!(unknown_env_warnings_from([key]), Vec::<&str>::new());
}
