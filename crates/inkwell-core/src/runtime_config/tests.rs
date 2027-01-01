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
fn deprecated_no_dp_switch_is_accepted_as_noop() {
    let cfg = RuntimeConfig::from_pairs([("INKWELL_Q4_NO_DP", "1")]).expect("deprecated switch accepted");
    assert!(cfg.qwen4().residency_policy.keep_residency);
    assert_eq!(unknown_env_warnings_from(["INKWELL_Q4_NO_DP"]), Vec::<&str>::new());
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
fn inkling_kv_mode_parses_and_rejects_unknown_values() {
    let defaults = RuntimeConfig::from_pairs(std::iter::empty::<(&str, &str)>()).expect("defaults");
    assert_eq!(defaults.inkling().kv_mode, InklingKvMode::Auto);
    for (raw, want) in [
        ("", InklingKvMode::Auto),
        ("auto", InklingKvMode::Auto),
        ("f16", InklingKvMode::F16),
        ("fp16", InklingKvMode::F16),
        ("k8v4", InklingKvMode::K8V4),
    ] {
        let cfg = RuntimeConfig::from_pairs([("INKWELL_KV", raw)]).expect("valid INKWELL_KV");
        assert_eq!(cfg.inkling().kv_mode, want, "raw={raw:?}");
    }
    let err = RuntimeConfig::from_pairs([("INKWELL_KV", "int8")]).expect_err("bad INKWELL_KV");
    assert!(matches!(err, Error::Config(_)), "expected Error::Config, got {err:?}");
    assert!(err.to_string().contains("INKWELL_KV"));
    assert!(err.to_string().contains("int8"));
    assert_eq!(unknown_env_warnings_from(["INKWELL_KV"]), Vec::<&str>::new());
}

#[test]
fn inkling_kv_quality_policy_defaults_and_interactions() {
    let defaults = RuntimeConfig::from_pairs(std::iter::empty::<(&str, &str)>()).expect("defaults");
    assert_eq!(
        defaults.inkling().kv_quality_policy,
        InklingKvQualityPolicy {
            kv_hk_rot: true,
            kv_pkv: false,
            kv_hv_rot: true,
        }
    );
    // Explicit INKWELL_KVQ_HV=0 turns off H128-V4 while keeping H128-K8 enabled.
    let without_val_rot = RuntimeConfig::from_pairs([("INKWELL_KVQ_HV", "0")]).expect("no hv");
    assert_eq!(
        without_val_rot.inkling().kv_quality_policy,
        InklingKvQualityPolicy {
            kv_hk_rot: true,
            kv_pkv: false,
            kv_hv_rot: false,
        }
    );
    // Opt-in PatternKV-V4 forces kv_hv_rot=false.
    let pkv = RuntimeConfig::from_pairs([("INKWELL_KVQ_PKV", "1")]).expect("pkv");
    assert_eq!(
        pkv.inkling().kv_quality_policy,
        InklingKvQualityPolicy {
            kv_hk_rot: true,
            kv_pkv: true,
            kv_hv_rot: false,
        }
    );
    // When PatternKV-V4 is enabled, hv_rot stays false even if INKWELL_KVQ_HV=1.
    let pkv_forces_hv_off = RuntimeConfig::from_pairs([
        ("INKWELL_KVQ_PKV", "1"),
        ("INKWELL_KVQ_HV", "1"),
    ])
    .expect("pkv forces hv off");
    assert_eq!(
        pkv_forces_hv_off.inkling().kv_quality_policy,
        InklingKvQualityPolicy {
            kv_hk_rot: true,
            kv_pkv: true,
            kv_hv_rot: false,
        }
    );
    // Explicit INKWELL_KVQ_PKV=0 keeps the default Dual Hadamard configuration.
    let no_pkv = RuntimeConfig::from_pairs([("INKWELL_KVQ_PKV", "0")]).expect("no pkv");
    assert_eq!(
        no_pkv.inkling().kv_quality_policy,
        InklingKvQualityPolicy {
            kv_hk_rot: true,
            kv_pkv: false,
            kv_hv_rot: true,
        }
    );
    // INKWELL_KVQ_HK=0 disables dual Hadamard on K/Q orthogonally.
    let without_key_rot = RuntimeConfig::from_pairs([("INKWELL_KVQ_HK", "0")]).expect("no hk");
    assert_eq!(
        without_key_rot.inkling().kv_quality_policy,
        InklingKvQualityPolicy {
            kv_hk_rot: false,
            kv_pkv: false,
            kv_hv_rot: true,
        }
    );
    // Disabling both INKWELL_KVQ_HK and INKWELL_KVQ_HV selects naive K8V4.
    let naive = RuntimeConfig::from_pairs([
        ("INKWELL_KVQ_HK", "0"),
        ("INKWELL_KVQ_HV", "0"),
    ])
    .expect("naive k8v4");
    assert_eq!(
        naive.inkling().kv_quality_policy,
        InklingKvQualityPolicy {
            kv_hk_rot: false,
            kv_pkv: false,
            kv_hv_rot: false,
        }
    );
    for key in ["INKWELL_KVQ_HK", "INKWELL_KVQ_HV", "INKWELL_KVQ_PKV"] {
        let err = RuntimeConfig::from_pairs([(key, "bad")]).expect_err("invalid kvq");
        assert!(matches!(err, Error::Config(_)), "expected Error::Config, got {err:?}");
        assert!(err.to_string().contains(key));
        assert_eq!(unknown_env_warnings_from([key]), Vec::<&str>::new());
    }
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
fn inkling_pf_moe_dp4a_defaults_off_and_allows_opt_in() {
    let key = "INKWELL_INK_PF_MOE_DP4A";
    let defaults = RuntimeConfig::from_pairs(std::iter::empty::<(&str, &str)>()).expect("defaults");
    assert!(!defaults.inkling().pf_moe_dp4a);
    for (value, enabled) in [("0", false), ("1", true)] {
        let cfg = RuntimeConfig::from_pairs([(key, value)]).expect("valid switch");
        assert_eq!(cfg.inkling().pf_moe_dp4a, enabled);
    }
    assert!(RuntimeConfig::from_pairs([(key, "yes")]).expect_err("not a switch").to_string().contains(key));
    assert_eq!(unknown_env_warnings_from([key]), Vec::<&str>::new());
}

#[test]
fn inkling_attn_dp4a_defaults_off_and_allows_opt_in() {
    let key = "INKWELL_INK_ATTN_DP4A";
    let defaults = RuntimeConfig::from_pairs(std::iter::empty::<(&str, &str)>()).expect("defaults");
    assert!(!defaults.inkling().attention_policy.attn_dp4a);
    for (value, enabled) in [("0", false), ("1", true)] {
        let cfg = RuntimeConfig::from_pairs([(key, value)]).expect("valid switch");
        assert_eq!(cfg.inkling().attention_policy.attn_dp4a, enabled);
    }
    assert!(RuntimeConfig::from_pairs([(key, "yes")]).expect_err("not a switch").to_string().contains(key));
    assert_eq!(unknown_env_warnings_from([key]), Vec::<&str>::new());
}

#[test]
fn block_verify_defaults_on_and_allows_opt_out() {
    let key = "INKWELL_BLOCK_VERIFY";
    let defaults = RuntimeConfig::from_pairs(std::iter::empty::<(&str, &str)>()).expect("defaults");
    assert!(defaults.resources().block_verify);
    for (value, enabled) in [("0", false), ("1", true)] {
        let cfg = RuntimeConfig::from_pairs([(key, value)]).expect("valid switch");
        assert_eq!(cfg.resources().block_verify, enabled);
    }
    assert!(RuntimeConfig::from_pairs([(key, "yes")]).expect_err("not a switch").to_string().contains(key));
    assert_eq!(unknown_env_warnings_from([key]), Vec::<&str>::new());
}

#[test]
fn inkling_macro_vram_act_defaults_on_and_allows_opt_out() {
    let key = "INKWELL_INK_MACRO_VRAM_ACT";
    let defaults = RuntimeConfig::from_pairs(std::iter::empty::<(&str, &str)>()).expect("defaults");
    assert!(defaults.inkling().macro_vram_act);
    for (value, enabled) in [("0", false), ("1", true)] {
        let cfg = RuntimeConfig::from_pairs([(key, value)]).expect("valid switch");
        assert_eq!(cfg.inkling().macro_vram_act, enabled);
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

#[test]
fn cross_tile_moe_is_default_on_with_opt_out_and_validated() {
    let defaults = RuntimeConfig::from_pairs(std::iter::empty::<(&str, &str)>()).expect("defaults");
    assert!(defaults.qwen4().cross_tile_moe);
    let off = RuntimeConfig::from_pairs([("INKWELL_Q4_PF_CROSS_TILE_MOE", "0")]).expect("off");
    assert!(!off.qwen4().cross_tile_moe);
    let on = RuntimeConfig::from_pairs([("INKWELL_Q4_PF_CROSS_TILE_MOE", "1")]).expect("on");
    assert!(on.qwen4().cross_tile_moe);
    assert_eq!(unknown_env_warnings_from(["INKWELL_Q4_PF_CROSS_TILE_MOE"]), [] as [&str; 0]);
    for bad in ["", "true", "2", "yes"] {
        let err = RuntimeConfig::from_pairs([("INKWELL_Q4_PF_CROSS_TILE_MOE", bad)])
            .expect_err("invalid switch")
            .to_string();
        assert!(err.contains("INKWELL_Q4_PF_CROSS_TILE_MOE"));
    }
}
