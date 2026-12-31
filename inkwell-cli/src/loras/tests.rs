//! Unit and end-to-end tests for the family-isolated `LoRA` Library.

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use inkwell_core::ModelKind;
use serde_json::{json, Map, Value};

use crate::cmd::args::{LoraMode, LoraSelection};
use crate::cmd::run::apply_lora_for_model;
use crate::config::{ActiveLora, UserConfig};

use super::install::{
    custom_hf_download_args, install_from_local, preset_hf_download_args, LORA_PRESETS,
};
use super::{
    cmd_loras, detect_adapter_family, discover_for_family, family_dir, remove_for_family,
    resolve_for_model, validate_adapter_for_family, validate_slug, LoraManifest, MANIFEST_FILE,
};

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "inkwell-lora-test-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Build a valid `.safetensors` binary with exact zero-filled tensor data.
fn build_safetensors(tensors: &[(&str, &str, &[usize])]) -> Vec<u8> {
    let mut header = Map::new();
    let mut offset = 0usize;
    for &(name, dtype, shape) in tensors {
        let elem_bytes = match dtype {
            "F32" | "I32" => 4usize,
            "BF16" | "F16" => 2usize,
            _ => 1usize,
        };
        let count: usize = shape.iter().copied().product();
        let byte_len = count * elem_bytes;
        let end = offset + byte_len;
        header.insert(
            name.to_owned(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
    out.extend_from_slice(&u64::try_from(header_bytes.len()).unwrap().to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.resize(out.len() + offset, 0u8);
    out
}

fn write_qwen4_adapter(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let bytes = build_safetensors(&[
        (
            "base_model.model.model.layers.22.mlp.shared_expert.down_proj.lora_A.weight",
            "BF16",
            &[4, 512],
        ),
        (
            "base_model.model.model.layers.22.mlp.shared_expert.down_proj.lora_B.weight",
            "BF16",
            &[2048, 4],
        ),
    ]);
    fs::write(dir.join("adapter_model.safetensors"), bytes).unwrap();
    fs::write(
        dir.join("adapter_config.json"),
        serde_json::to_vec(&json!({
            "peft_type": "LORA",
            "r": 4,
            "lora_alpha": 8,
            "base_model_name_or_path": "Qwen/Qwen4-35B-A3B",
        }))
        .unwrap(),
    )
    .unwrap();
}

fn write_inkling_adapter(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let bytes = build_safetensors(&[
        ("model.layers.0.attn.wq_du.lora_A", "F16", &[4, 2304]),
        ("model.layers.0.attn.wq_du.lora_B", "F16", &[3072, 4]),
    ]);
    fs::write(dir.join("thinkingless_lora.safetensors"), bytes).unwrap();
    fs::write(
        dir.join("meta.json"),
        serde_json::to_vec(&json!({"rank": 4, "alpha": 4.0})).unwrap(),
    )
    .unwrap();
}

#[test]
fn valid_qwen4_and_inkling_install_are_strictly_family_isolated() {
    let scratch = Scratch::new("isolated");
    let models_dir = scratch.0.join("models");
    let qwen_src = scratch.0.join("src-qwen");
    let inkling_src = scratch.0.join("src-inkling");
    write_qwen4_adapter(&qwen_src);
    write_inkling_adapter(&inkling_src);

    let q = install_from_local(
        &models_dir,
        ModelKind::Qwen4_35BA3B,
        &qwen_src,
        Some("thinkingless"),
        Some("Thinkingless"),
    )
    .unwrap();
    assert_eq!(q.kind, ModelKind::Qwen4_35BA3B);
    assert_eq!(q.manifest.pair_count, 1);
    assert_eq!(q.manifest.max_rank, 4);

    let q_list = discover_for_family(&models_dir, ModelKind::Qwen4_35BA3B);
    assert_eq!(q_list.len(), 1);
    assert_eq!(q_list[0].manifest.slug, "thinkingless");
    assert!(discover_for_family(&models_dir, ModelKind::Inkling2Mini).is_empty());

    let i = install_from_local(
        &models_dir,
        ModelKind::Inkling2Mini,
        &inkling_src,
        Some("ink-custom"),
        None,
    )
    .unwrap();
    assert_eq!(i.kind, ModelKind::Inkling2Mini);
    let i_list = discover_for_family(&models_dir, ModelKind::Inkling2Mini);
    assert_eq!(i_list.len(), 1);
    assert_eq!(i_list[0].manifest.slug, "ink-custom");
    assert_eq!(
        discover_for_family(&models_dir, ModelKind::Qwen4_35BA3B)
            .iter()
            .map(|l| l.manifest.slug.as_str())
            .collect::<Vec<_>>(),
        vec!["thinkingless"]
    );
}

#[test]
fn cross_family_local_install_is_rejected_before_saving() {
    let scratch = Scratch::new("cross-install");
    let models_dir = scratch.0.join("models");
    let qwen_src = scratch.0.join("src-qwen");
    let inkling_src = scratch.0.join("src-inkling");
    write_qwen4_adapter(&qwen_src);
    write_inkling_adapter(&inkling_src);

    assert_eq!(detect_adapter_family(&qwen_src), Some(ModelKind::Qwen4_35BA3B));
    assert_eq!(
        detect_adapter_family(&inkling_src),
        Some(ModelKind::Inkling2Mini)
    );

    let err_q_to_i = install_from_local(
        &models_dir,
        ModelKind::Inkling2Mini,
        &qwen_src,
        Some("bad-qwen"),
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err_q_to_i.contains("Qwen4-35B-A3B") && err_q_to_i.contains("Inkling-2-Mini"),
        "{err_q_to_i}"
    );
    assert!(
        !family_dir(&models_dir, ModelKind::Inkling2Mini).exists(),
        "inkling dir must remain untouched on rejected install"
    );

    let err_i_to_q = install_from_local(
        &models_dir,
        ModelKind::Qwen4_35BA3B,
        &inkling_src,
        Some("bad-inkling"),
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err_i_to_q.contains("Inkling-2-Mini") && err_i_to_q.contains("Qwen4-35B-A3B"),
        "{err_i_to_q}"
    );
    assert!(
        !family_dir(&models_dir, ModelKind::Qwen4_35BA3B).exists(),
        "qwen4 dir must remain untouched on rejected install"
    );
}

#[test]
fn validator_rejects_bad_shapes_layers_and_attn_mismatch() {
    let scratch = Scratch::new("validate-shapes");

    // 1. Bad shapes on valid Qwen4 module
    let bad_shape = scratch.0.join("bad_shape.safetensors");
    fs::write(
        &bad_shape,
        build_safetensors(&[
            ("layers.0.mlp.shared_expert.down_proj.lora_A.weight", "BF16", &[4, 999]),
            ("layers.0.mlp.shared_expert.down_proj.lora_B.weight", "BF16", &[2048, 4]),
        ]),
    )
    .unwrap();
    assert!(validate_adapter_for_family(&bad_shape, ModelKind::Qwen4_35BA3B)
        .unwrap_err()
        .contains("shape mismatch"));

    // 2. Out-of-range layer index (layer 40 for Qwen4, layer 24 for Inkling)
    let bad_q_layer = scratch.0.join("bad_q_layer.safetensors");
    fs::write(
        &bad_q_layer,
        build_safetensors(&[
            ("layers.40.mlp.shared_expert.down_proj.lora_A.weight", "BF16", &[4, 512]),
            ("layers.40.mlp.shared_expert.down_proj.lora_B.weight", "BF16", &[2048, 4]),
        ]),
    )
    .unwrap();
    assert!(validate_adapter_for_family(&bad_q_layer, ModelKind::Qwen4_35BA3B).is_err());

    let bad_inkling_layer = scratch.0.join("bad_inkling_layer.safetensors");
    fs::write(
        &bad_inkling_layer,
        build_safetensors(&[
            ("layers.24.attn.wq_du.lora_A", "F16", &[4, 2304]),
            ("layers.24.attn.wq_du.lora_B", "F16", &[3072, 4]),
        ]),
    )
    .unwrap();
    assert!(validate_adapter_for_family(&bad_inkling_layer, ModelKind::Inkling2Mini).is_err());

    // 3. Recurrent vs full-attention mismatch on Qwen4:
    //    layer 3 is full-attn (3 % 4 == 3), so linear_attn must be rejected;
    //    layer 2 is recurrent (2 % 4 != 3), so self_attn must be rejected.
    let bad_rec_on_full = scratch.0.join("rec_on_full.safetensors");
    fs::write(
        &bad_rec_on_full,
        build_safetensors(&[
            ("layers.3.linear_attn.in_proj_z.lora_A.weight", "BF16", &[4, 2048]),
            ("layers.3.linear_attn.in_proj_z.lora_B.weight", "BF16", &[4096, 4]),
        ]),
    )
    .unwrap();
    assert!(validate_adapter_for_family(&bad_rec_on_full, ModelKind::Qwen4_35BA3B).is_err());

    let bad_full_on_rec = scratch.0.join("full_on_rec.safetensors");
    fs::write(
        &bad_full_on_rec,
        build_safetensors(&[
            ("layers.2.self_attn.q_proj.lora_A.weight", "BF16", &[4, 2048]),
            ("layers.2.self_attn.q_proj.lora_B.weight", "BF16", &[8192, 4]),
        ]),
    )
    .unwrap();
    assert!(validate_adapter_for_family(&bad_full_on_rec, ModelKind::Qwen4_35BA3B).is_err());

    // Sanity check: layer 3 with self_attn.q_proj and layer 2 with linear_attn.in_proj_z succeed.
    let good_q_attn = scratch.0.join("good_q_attn.safetensors");
    fs::write(
        &good_q_attn,
        build_safetensors(&[
            ("layers.3.self_attn.q_proj.lora_A.weight", "BF16", &[8, 2048]),
            ("layers.3.self_attn.q_proj.lora_B.weight", "BF16", &[8192, 8]),
            ("layers.2.linear_attn.in_proj_z.lora_A.weight", "F32", &[4, 2048]),
            ("layers.2.linear_attn.in_proj_z.lora_B.weight", "F32", &[4096, 4]),
        ]),
    )
    .unwrap();
    let summary = validate_adapter_for_family(&good_q_attn, ModelKind::Qwen4_35BA3B).unwrap();
    assert_eq!(summary.pair_count, 2);
    assert_eq!(summary.max_rank, 8);
}

#[test]
fn validator_rejects_dora_corrupt_dtypes_and_bad_slugs() {
    let scratch = Scratch::new("validate-misc");

    // 4. Unknown module
    let unknown_mod = scratch.0.join("unknown.safetensors");
    fs::write(
        &unknown_mod,
        build_safetensors(&[
            ("layers.0.totally_unknown.lora_A.weight", "BF16", &[4, 2048]),
            ("layers.0.totally_unknown.lora_B.weight", "BF16", &[2048, 4]),
        ]),
    )
    .unwrap();
    assert!(validate_adapter_for_family(&unknown_mod, ModelKind::Qwen4_35BA3B).is_err());

    // 5. DoRA tensor
    let dora = scratch.0.join("dora.safetensors");
    fs::write(
        &dora,
        build_safetensors(&[
            ("layers.0.mlp.shared_expert.down_proj.lora_A.weight", "BF16", &[4, 512]),
            ("layers.0.mlp.shared_expert.down_proj.lora_B.weight", "BF16", &[2048, 4]),
            ("layers.0.mlp.shared_expert.down_proj.lora_magnitude_vector", "BF16", &[2048]),
        ]),
    )
    .unwrap();
    assert!(validate_adapter_for_family(&dora, ModelKind::Qwen4_35BA3B)
        .unwrap_err()
        .contains("DoRA"));

    // 6. Corrupt header / invalid JSON
    let corrupt = scratch.0.join("corrupt.safetensors");
    fs::write(&corrupt, b"\x05\x00\x00\x00\x00\x00\x00\x00notjs").unwrap();
    assert!(validate_adapter_for_family(&corrupt, ModelKind::Qwen4_35BA3B).is_err());

    // 7. Unsupported dtype, rank mismatch, and unpaired tensor
    let bad_dtype = scratch.0.join("bad_dtype.safetensors");
    fs::write(
        &bad_dtype,
        build_safetensors(&[
            ("layers.0.mlp.shared_expert.down_proj.lora_A.weight", "I32", &[4, 512]),
            ("layers.0.mlp.shared_expert.down_proj.lora_B.weight", "I32", &[2048, 4]),
        ]),
    )
    .unwrap();
    assert!(validate_adapter_for_family(&bad_dtype, ModelKind::Qwen4_35BA3B)
        .unwrap_err()
        .contains("unsupported dtype"));

    let rank_mismatch = scratch.0.join("rank_mismatch.safetensors");
    fs::write(
        &rank_mismatch,
        build_safetensors(&[
            ("layers.0.mlp.shared_expert.down_proj.lora_A.weight", "BF16", &[4, 512]),
            ("layers.0.mlp.shared_expert.down_proj.lora_B.weight", "BF16", &[2048, 8]),
        ]),
    )
    .unwrap();
    assert!(validate_adapter_for_family(&rank_mismatch, ModelKind::Qwen4_35BA3B)
        .unwrap_err()
        .contains("rank mismatch"));

    let unpaired = scratch.0.join("unpaired.safetensors");
    fs::write(
        &unpaired,
        build_safetensors(&[(
            "layers.0.mlp.shared_expert.down_proj.lora_A.weight",
            "BF16",
            &[4, 512],
        )]),
    )
    .unwrap();
    assert!(validate_adapter_for_family(&unpaired, ModelKind::Qwen4_35BA3B)
        .unwrap_err()
        .contains("unpaired"));

    // 8. Path traversal & invalid slugs
    for bad in ["", "../escape", "a/b", "a\\b", ".hidden", "-dash", "UPPER", "none"] {
        assert!(validate_slug(bad).is_err(), "slug {bad:?} must fail");
    }
    assert!(validate_slug("thinkingless_v2-ok").is_ok());
}

#[test]
fn preset_download_args_include_only_the_two_curated_files() {
    let stage = Path::new("/tmp/inkwell-stage");
    let qwen = preset_hf_download_args(&LORA_PRESETS[0], stage);
    assert_eq!(
        qwen,
        vec![
            OsString::from("download"),
            OsString::from("Ash-Eriga/Qwen4-35B-A3B-Thinkingless"),
            OsString::from("adapters/peft/adapter_model.safetensors"),
            OsString::from("adapters/peft/adapter_config.json"),
            OsString::from("--local-dir"),
            OsString::from("/tmp/inkwell-stage"),
        ]
    );
    let inkling = preset_hf_download_args(&LORA_PRESETS[1], stage);
    assert_eq!(
        inkling,
        vec![
            OsString::from("download"),
            OsString::from("Ash-Eriga/Inkling-2-Mini-Thinkingless"),
            OsString::from("adapters/thinkingless_lora.safetensors"),
            OsString::from("adapters/meta.json"),
            OsString::from("--local-dir"),
            OsString::from("/tmp/inkwell-stage"),
        ]
    );
    for args in [&qwen, &inkling] {
        let files: Vec<_> = args
            .iter()
            .skip(2)
            .take_while(|arg| *arg != "--local-dir")
            .collect();
        assert_eq!(files.len(), 2, "preset must request exactly two files");
        assert!(!args.iter().any(|arg| arg == "--include"));
    }
}

#[test]
fn custom_hf_download_args_request_only_adapter_patterns() {
    let args = custom_hf_download_args("owner/repo", Path::new("/tmp/inkwell-stage"));
    assert_eq!(args[0], OsString::from("download"));
    assert_eq!(args[1], OsString::from("owner/repo"));
    assert_eq!(args[args.len() - 2], OsString::from("--local-dir"));
    assert_eq!(args[args.len() - 1], OsString::from("/tmp/inkwell-stage"));
    assert!(!args.iter().any(|arg| arg == "*.safetensors"));
    let includes: Vec<_> = args
        .windows(2)
        .filter(|pair| pair[0] == "--include")
        .map(|pair| pair[1].to_string_lossy().into_owned())
        .collect();
    assert!(includes.iter().any(|p| p == "adapter_config.json"));
    assert!(includes.iter().any(|p| p == "**/adapter_model*.safetensors"));
    assert!(includes.iter().any(|p| p == "**/*lora*.safetensors"));
}

#[test]
fn config_active_loras_round_trip_backward_compat_and_zero_leakage() {
    let mut cfg = UserConfig::default();
    cfg.set_active_lora(
        ModelKind::Qwen4_35BA3B,
        Some(ActiveLora {
            slug: "thinkingless".to_owned(),
            scale: 0.75,
        }),
    );
    assert_eq!(
        cfg.active_lora(ModelKind::Qwen4_35BA3B)
            .map(|a| a.slug.as_str()),
        Some("thinkingless")
    );
    assert!(cfg.active_lora(ModelKind::Inkling2Mini).is_none());

    let bytes = serde_json::to_vec(&cfg).unwrap();
    let copy: UserConfig = serde_json::from_slice(&bytes).unwrap();
    let active = copy.active_lora(ModelKind::Qwen4_35BA3B).unwrap();
    assert_eq!(active.slug, "thinkingless");
    assert_eq!(active.scale.to_bits(), 0.75_f32.to_bits());
    assert!(copy.active_lora(ModelKind::Inkling2Mini).is_none());

    // Backward compatibility with old config lacking `active_loras`.
    let mut legacy = serde_json::to_value(UserConfig::default()).unwrap();
    legacy.as_object_mut().unwrap().remove("active_loras");
    let loaded: UserConfig = serde_json::from_value(legacy).unwrap();
    assert!(loaded.active_loras.is_empty());
}

#[test]
fn resolve_cross_family_slug_returns_explicit_family_error() {
    let scratch = Scratch::new("cross-resolve");
    let models_dir = scratch.0.join("models");
    let qwen_src = scratch.0.join("src-qwen");
    write_qwen4_adapter(&qwen_src);
    install_from_local(
        &models_dir,
        ModelKind::Qwen4_35BA3B,
        &qwen_src,
        Some("thinkingless"),
        None,
    )
    .unwrap();

    let ok = resolve_for_model(&models_dir, ModelKind::Qwen4_35BA3B, "thinkingless").unwrap();
    assert_eq!(
        ok.0,
        family_dir(&models_dir, ModelKind::Qwen4_35BA3B).join("thinkingless")
    );
    assert_eq!(ok.1.unwrap().to_bits(), 1.0_f32.to_bits());

    let err = resolve_for_model(&models_dir, ModelKind::Inkling2Mini, "thinkingless")
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("LoRA 'thinkingless' belongs to Qwen4-35B-A3B, not Inkling-2-Mini"),
        "{err}"
    );
}

#[test]
fn tampered_manifest_is_ignored_by_discover_and_rejected_by_resolve() {
    let scratch = Scratch::new("tampered");
    let models_dir = scratch.0.join("models");
    let qwen_src = scratch.0.join("src-qwen");
    write_qwen4_adapter(&qwen_src);
    let installed = install_from_local(
        &models_dir,
        ModelKind::Qwen4_35BA3B,
        &qwen_src,
        Some("tampered"),
        None,
    )
    .unwrap();

    let mut manifest: LoraManifest =
        serde_json::from_slice(&fs::read(installed.path.join(MANIFEST_FILE)).unwrap()).unwrap();
    manifest.model_kind = "inkling".to_owned();
    fs::write(
        installed.path.join(MANIFEST_FILE),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    assert!(discover_for_family(&models_dir, ModelKind::Qwen4_35BA3B).is_empty());
    let err = resolve_for_model(&models_dir, ModelKind::Qwen4_35BA3B, "tampered")
        .unwrap_err()
        .to_string();
    assert!(err.contains("model_kind 'inkling', not 'qwen4'"), "{err}");
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "Child-process test verifies INKWELL_LORA env isolation without racing sibling tests"
)]
fn apply_lora_for_model_handles_active_zero_leakage_and_no_lora() {
    const CHILD: &str = "INKWELL_TEST_APPLY_LORA_CHILD";
    if let Some(root) = std::env::var_os(CHILD) {
        let root = PathBuf::from(root);
        let models_dir = root.join("models");
        let qwen_src = root.join("src-qwen");
        write_qwen4_adapter(&qwen_src);
        let installed = install_from_local(
            &models_dir,
            ModelKind::Qwen4_35BA3B,
            &qwen_src,
            Some("thinkingless"),
            None,
        )
        .unwrap();

        let mut cfg = UserConfig::default();
        cfg.models_dir = Some(models_dir);
        cfg.set_active_lora(
            ModelKind::Qwen4_35BA3B,
            Some(ActiveLora {
                slug: "thinkingless".to_owned(),
                scale: 0.8,
            }),
        );

        // Auto on Qwen4 activates Qwen4's LoRA.
        apply_lora_for_model(&cfg, ModelKind::Qwen4_35BA3B, &LoraSelection::default()).unwrap();
        assert_eq!(
            std::env::var("INKWELL_LORA").unwrap(),
            installed.path.to_string_lossy()
        );
        assert_eq!(std::env::var("INKWELL_LORA_SCALE").unwrap(), "0.8");

        // Switching to Inkling with Auto clears stale env vars if unset, and fails closed
        // if INKWELL_LORA still points to Qwen4's adapter!
        assert!(
            apply_lora_for_model(&cfg, ModelKind::Inkling2Mini, &LoraSelection::default()).is_err()
        );

        // With INKWELL_LORA removed, Inkling sees zero leakage from Qwen4's active_loras.
        std::env::remove_var("INKWELL_LORA");
        std::env::remove_var("INKWELL_LORA_SCALE");
        apply_lora_for_model(&cfg, ModelKind::Inkling2Mini, &LoraSelection::default()).unwrap();
        assert!(std::env::var_os("INKWELL_LORA").is_none());
        assert!(std::env::var_os("INKWELL_LORA_SCALE").is_none());

        // --no-lora disables active LoRA on Qwen4 and clears env vars.
        apply_lora_for_model(&cfg, ModelKind::Qwen4_35BA3B, &LoraSelection::default()).unwrap();
        assert!(std::env::var_os("INKWELL_LORA").is_some());
        let disabled = LoraSelection {
            mode: LoraMode::Disabled,
            scale: None,
        };
        apply_lora_for_model(&cfg, ModelKind::Qwen4_35BA3B, &disabled).unwrap();
        assert!(std::env::var_os("INKWELL_LORA").is_none());
        assert!(std::env::var_os("INKWELL_LORA_SCALE").is_none());
        return;
    }

    let scratch = Scratch::new("apply-lora-child");
    let status = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "loras::tests::apply_lora_for_model_handles_active_zero_leakage_and_no_lora",
        ])
        .env(CHILD, &scratch.0)
        .env_remove("INKWELL_MODELS_DIR")
        .env_remove("INKWELL_LORA")
        .env_remove("INKWELL_LORA_SCALE")
        .status()
        .unwrap();
    assert!(status.success());
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "Child-process test isolates XDG_CONFIG_HOME and INKWELL_MODELS_DIR for cmd_loras"
)]
fn cmd_loras_end_to_end_lifecycle() {
    const CHILD: &str = "INKWELL_TEST_CMD_LORAS_CHILD";
    let strs = |items: &[&str]| items.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
    if let Some(root) = std::env::var_os(CHILD) {
        let root = PathBuf::from(root);
        let qwen_src = root.join("src-qwen");
        let inkling_src = root.join("src-inkling");
        write_qwen4_adapter(&qwen_src);
        write_inkling_adapter(&inkling_src);
        let qwen_str = qwen_src.to_string_lossy().into_owned();
        let ink_str = inkling_src.to_string_lossy().into_owned();

        cmd_loras(&strs(&["--help"])).unwrap();
        cmd_loras(&strs(&[])).unwrap();
        cmd_loras(&strs(&["list", "--for", "qwen4"])).unwrap();
        assert!(cmd_loras(&strs(&["bogus"])).is_err());
        assert!(cmd_loras(&strs(&["install", &qwen_str])).is_err());
        assert!(cmd_loras(&strs(&["install", &qwen_str, "--for", "unknown"])).is_err());
        assert!(cmd_loras(&strs(&["use", "missing", "--for", "qwen4"])).is_err());
        assert!(cmd_loras(&strs(&["install", &ink_str, "--for", "qwen4"])).is_err());

        cmd_loras(&strs(&["install", &qwen_str, "--for", "qwen4", "--name", "my-qwen", "--activate"])).unwrap();
        let cfg = UserConfig::load().unwrap();
        assert_eq!(cfg.active_lora(ModelKind::Qwen4_35BA3B).map(|a| a.slug.as_str()), Some("my-qwen"));
        assert!(cfg.active_lora(ModelKind::Inkling2Mini).is_none());

        cmd_loras(&strs(&["use", "my-qwen", "--for", "qwen4", "--scale", "0.5"])).unwrap();
        let cfg = UserConfig::load().unwrap();
        assert_eq!(cfg.active_lora(ModelKind::Qwen4_35BA3B).unwrap().scale.to_bits(), 0.5_f32.to_bits());
        assert!(cmd_loras(&strs(&["use", "my-qwen", "--for", "inkling"])).is_err());
        cmd_loras(&strs(&["list"])).unwrap();

        cmd_loras(&strs(&["use", "none", "--for", "qwen4"])).unwrap();
        assert!(UserConfig::load().unwrap().active_lora(ModelKind::Qwen4_35BA3B).is_none());

        cmd_loras(&strs(&["use", "my-qwen", "--for", "qwen4"])).unwrap();
        cmd_loras(&strs(&["remove", "my-qwen", "--for", "qwen4"])).unwrap();
        let cfg = UserConfig::load().unwrap();
        assert!(cfg.active_lora(ModelKind::Qwen4_35BA3B).is_none());
        assert!(discover_for_family(&cfg.effective_models_dir(), ModelKind::Qwen4_35BA3B).is_empty());
        assert!(remove_for_family(&cfg.effective_models_dir(), ModelKind::Qwen4_35BA3B, "my-qwen").is_err());
        return;
    }

    let scratch = Scratch::new("cmd-loras-child");
    let status = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "loras::tests::cmd_loras_end_to_end_lifecycle"])
        .env(CHILD, &scratch.0)
        .env("XDG_CONFIG_HOME", scratch.0.join("xdg"))
        .env("INKWELL_MODELS_DIR", scratch.0.join("models"))
        .env_remove("INKWELL_LORA")
        .env_remove("INKWELL_LORA_SCALE")
        .status()
        .unwrap();
    assert!(status.success());
}
