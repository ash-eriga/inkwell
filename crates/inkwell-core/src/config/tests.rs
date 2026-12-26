use super::*;

#[test]
fn inkling2_mini_visits_and_full_attn() {
    let cfg = InklingConfig::inkling2_mini();
    cfg.validate().expect("shipped checkpoint config is valid");
    assert_eq!(cfg.n_visits(), 48);
    assert_eq!(cfg.visits().count(), 48);
    // Pass-major loop schedule: pre-loop once, then the 6..18 region once
    // per pass 1..=3, then post-loop once.
    assert_eq!(cfg.visits().nth(5), Some((5, 0)));
    assert_eq!(cfg.visits().nth(6), Some((6, 1)));
    assert_eq!(cfg.visits().nth(17), Some((17, 1)));
    assert_eq!(cfg.visits().nth(18), Some((6, 2)));
    assert_eq!(cfg.visits().nth(41), Some((17, 3)));
    assert_eq!(cfg.visits().nth(42), Some((18, 0)));
    assert_eq!(cfg.visits().nth(47), Some((23, 0)));
    for layer in [5, 11, 17, 23] {
        assert!(cfg.is_full_attn(layer), "layer {layer}");
    }
    assert!(!cfg.is_full_attn(4));
}

#[test]
fn inkling_kv_bytes_uses_f16_and_swa_ring() {
    let cfg = InklingConfig::inkling2_mini();
    assert_eq!(inkling_swa_cap(&cfg, 32_768, 128), 1152);
    assert_eq!(inkling_swa_cap(&cfg, 512, 128), 512);
    assert_eq!(inkling_swa_cap(&cfg, 32_768, 0), 1025);
    let bytes_32k = inkling_kv_bytes(&cfg, 32_768, 128);
    assert_eq!(bytes_32k, 40 * (1152 * 4096 + 512) + 8 * (32_768 * 4096 + 512));
    assert_eq!(bytes_32k / 1_048_576, 1204);
}

#[test]
fn inkling_kv_bytes_k8v4_scales_with_context() {
    let cfg = InklingConfig::inkling2_mini();
    let b32 = inkling_kv_bytes_k8v4(&cfg, 32_768, 128);
    let b64 = inkling_kv_bytes_k8v4(&cfg, 65_536, 128);
    let b128 = inkling_kv_bytes_k8v4(&cfg, 131_072, 128);
    let per_visit = |cap: usize| cap * 1640 + 65_996;
    assert_eq!(b32, 40 * per_visit(1152) + 8 * per_visit(32_768));
    assert_eq!(b64, 40 * per_visit(1152) + 8 * per_visit(65_536));
    assert_eq!(b128, 40 * per_visit(1152) + 8 * per_visit(131_072));
    assert_eq!(b32.div_ceil(1_048_576), 486);
    assert_eq!(b64.div_ceil(1_048_576), 896);
    assert_eq!(b128.div_ceil(1_048_576), 1716);
}

#[test]
fn inkling2_mini_rejects_bad_loop_and_experts() {
    let mut cfg = InklingConfig::inkling2_mini();
    cfg.n_loop = 0;
    assert!(cfg.validate().is_err());
    cfg = InklingConfig::inkling2_mini();
    cfg.n_expert_used = cfg.n_expert + 1;
    assert!(cfg.validate().is_err());
    cfg = InklingConfig::inkling2_mini();
    cfg.log_scale_alpha = 4.0;
    assert!(cfg.validate().is_err());
}

#[test]
fn qwen4_35b_a3b_layout() {
    let cfg = Qwen4Config::qwen4_35b_a3b();
    cfg.validate().expect("shipped checkpoint config is valid");
    assert_eq!(cfg.ssm_state_len(), 32 * 128 * 128);
    assert!(cfg.is_recurrent(0));
    assert!(!cfg.is_recurrent(3), "every 4th layer is full attention");
    assert!(!cfg.is_recurrent(39));
}

#[test]
fn qwen4_rejects_zero_layers() {
    let mut cfg = Qwen4Config::qwen4_35b_a3b();
    cfg.n_layer = 0;
    assert!(cfg.validate().is_err());
}
