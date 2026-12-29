use super::*;
use serde_json::json;

/// `(name, dtype, shape, bytes)`
type Tensor<'a> = (&'a str, &'a str, Vec<usize>, Vec<u8>);

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("inkwell-lora-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn write(&self, name: &str, bytes: impl AsRef<[u8]>) -> PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn f32s(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u16s(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn with_header(header: &str, data: &[u8]) -> Vec<u8> {
    let mut file = u64::try_from(header.len()).unwrap().to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(data);
    file
}

fn safetensors(tensors: &[Tensor<'_>]) -> Vec<u8> {
    let mut header = Map::new();
    header.insert("__metadata__".to_owned(), json!({"format": "pt"}));
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            (*name).to_owned(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    with_header(&Value::Object(header).to_string(), &data)
}

/// A rank-1 F32 pair mapping 2 -> 1 for `module`.
fn simple(module: &str) -> Vec<u8> {
    let down = format!("{module}.lora_A.weight");
    let up = format!("{module}.lora_B.weight");
    safetensors(&[
        (down.as_str(), "F32", vec![1, 2], f32s(&[1.0, 2.0])),
        (up.as_str(), "F32", vec![1, 1], f32s(&[3.0])),
    ])
}

/// A rank-`rank` F32 pair mapping 2 -> 1 for `module`.
fn simple_rank(module: &str, rank: usize) -> Vec<u8> {
    let down = format!("{module}.lora_A.weight");
    let up = format!("{module}.lora_B.weight");
    let a = f32s(&vec![1.0; rank * 2]);
    let b = f32s(&vec![1.0; rank]);
    safetensors(&[
        (down.as_str(), "F32", vec![rank, 2], a),
        (up.as_str(), "F32", vec![1, rank], b),
    ])
}

fn load_error(path: &Path) -> String {
    LoraAdapter::load(path, 1.0).expect_err("adapter must be rejected").to_string()
}

#[test]
fn peft_directory_applies_plain_and_rslora_scales() {
    let dir = TempDir::new("peft");
    dir.write(
        "adapter_model.safetensors",
        simple_rank("base_model.model.model.llm.layers.0.attn.wq_du", 4),
    );
    for (config, expected) in [
        (json!({"r": 4, "lora_alpha": 8}), 2.0_f32),
        (json!({"r": 4, "lora_alpha": 8, "use_rslora": true}), 4.0),
        (json!({"r": 4, "lora_alpha": 2.0, "use_rslora": null, "rank_pattern": {}}), 0.5),
    ] {
        dir.write("adapter_config.json", config.to_string());
        let mut adapter = LoraAdapter::load(&dir.0, 0.5).unwrap();
        assert_eq!(adapter.source_scale().to_bits(), expected.to_bits(), "{config}");
        assert_eq!(adapter.user_scale().to_bits(), 0.5_f32.to_bits());
        let pair = adapter.take_matching("model.llm.layers.0.attn.wq_du", 2, 1).unwrap().unwrap();
        assert_eq!(pair.scale.to_bits(), (expected * 0.5).to_bits());
    }
}

#[test]
fn peft_config_rejects_what_the_delta_cannot_represent() {
    let dir = TempDir::new("peft-bad");
    dir.write("adapter_model.safetensors", simple("layers.0.q"));
    for (config, needle) in [
        (json!({"lora_alpha": 8}), "r must be"),
        (json!({"r": 0, "lora_alpha": 8}), "r must be"),
        (json!({"r": 4}), "lora_alpha"),
        (json!({"r": 4, "lora_alpha": "8"}), "lora_alpha"),
        (json!({"r": 4, "lora_alpha": 1e300}), "lora_alpha"),
        (json!({"r": 4, "lora_alpha": 8, "use_rslora": 1}), "use_rslora"),
        (json!({"r": 4, "lora_alpha": 8, "use_dora": true}), "DoRA"),
        (json!({"r": 4, "lora_alpha": 8, "rank_pattern": {"q": 2}}), "rank_pattern"),
        (json!({"r": 4, "lora_alpha": 8, "alpha_pattern": {"q": 2}}), "alpha_pattern"),
        (json!([]), "adapter_config.json"),
    ] {
        dir.write("adapter_config.json", config.to_string());
        let error = load_error(&dir.0);
        assert!(error.contains(needle), "{config}: {error}");
    }
}

#[test]
fn inkling_directory_prefers_the_named_file_and_skips_control_vectors() {
    let dir = TempDir::new("inkling");
    dir.write("meta.json", r#"{"scale": 0.25}"#);
    dir.write("My_Control.safetensors", "not a safetensors file");
    assert!(load_error(&dir.0).contains("no adapter"));
    dir.write("other.safetensors", simple("layers.1.q"));
    let adapter = LoraAdapter::load(&dir.0, 1.0).unwrap();
    assert_eq!(adapter.source_scale().to_bits(), 0.25_f32.to_bits());
    assert_eq!(adapter.remaining_keys(), ["layers.1.q"]);
    dir.write("second.safetensors", simple("layers.2.q"));
    assert!(load_error(&dir.0).contains("several"));
    dir.write("thinkingless_lora.safetensors", simple("layers.3.q"));
    dir.write("meta.json", "{}");
    let adapter = LoraAdapter::load(&dir.0, 1.0).unwrap();
    assert_eq!(adapter.source_scale().to_bits(), 1.0_f32.to_bits());
    assert_eq!(adapter.remaining_keys(), ["layers.3.q"]);
}

#[test]
fn direct_file_uses_an_optional_sibling_config() {
    let dir = TempDir::new("direct");
    let file = dir.write("weights.safetensors", simple("layers.0.q"));
    let scale = || LoraAdapter::load(&file, 1.0).unwrap().source_scale().to_bits();
    assert_eq!(scale(), 1.0_f32.to_bits());
    dir.write("meta.json", r#"{"scale": 3}"#);
    assert_eq!(scale(), 3.0_f32.to_bits());
    dir.write("adapter_config.json", r#"{"r": 1, "lora_alpha": 2}"#);
    assert_eq!(scale(), 2.0_f32.to_bits());
}

#[test]
fn peft_rank_must_match_the_tensor_rank() {
    let dir = TempDir::new("rank-mismatch");
    dir.write("adapter_model.safetensors", simple_rank("layers.0.q", 1));
    dir.write("adapter_config.json", r#"{"r": 2, "lora_alpha": 1}"#);
    let error = load_error(&dir.0);
    assert!(error.contains("rank 1") && error.contains("r=2"), "{error}");
}

#[test]
fn bad_paths_and_scales_are_rejected() {
    let dir = TempDir::new("paths");
    assert!(load_error(&dir.0).contains("adapter_config.json"));
    assert!(load_error(&dir.0.join("missing")).contains("expected an adapter directory"));
    assert!(load_error(&dir.0.join("missing.safetensors")).contains("missing.safetensors"));
    let file = dir.write("weights.safetensors", simple("layers.0.q"));
    assert!(LoraAdapter::load(&file, f32::NAN).is_err());
    dir.write("meta.json", r#"{"scale": 1e30}"#);
    assert!(LoraAdapter::load(&file, 1e30).is_err(), "the scale product overflows");
}

#[test]
fn every_dtype_decodes_losslessly() {
    let dir = TempDir::new("dtypes");
    let file = dir.write("weights.safetensors", safetensors(&[
        ("f.lora_A.weight", "F32", vec![1, 2], f32s(&[f32::MIN_POSITIVE, -1.1])),
        ("f.lora_B.weight", "BF16", vec![3, 1], u16s(&[0x3f80, 0xc040, 0x0001])),
        ("h.lora_A.weight", "F16", vec![1, 4], u16s(&[0x3c00, 0xc000, 0x0001, 0x7bff])),
        ("h.lora_B.weight", "F16", vec![1, 1], u16s(&[0x3800])),
    ]));
    let mut adapter = LoraAdapter::load(&file, 1.0).unwrap();
    let pair = adapter.take_matching("f", 2, 3).unwrap().unwrap();
    assert_eq!(bits(&pair.a), bits(&[f32::MIN_POSITIVE, -1.1]));
    assert_eq!(bits(&pair.b), [0x3f80_0000, 0xc040_0000, 0x0001_0000]);
    let pair = adapter.take_matching("h", 4, 1).unwrap().unwrap();
    assert_eq!(bits(&pair.a), bits(&[1.0, -2.0, 2f32.powi(-24), 65504.0]));
    assert_eq!(bits(&pair.b), bits(&[0.5]));
}

#[test]
fn names_normalize_until_stable() {
    for (name, module) in [
        ("layers.0.q.lora_A.weight", "layers.0.q"),
        ("base_model.model.model.llm.layers.0.q.lora_A.default.weight", "layers.0.q"),
        ("model.language_model.model.layers.0.q.lora_B.weight", "layers.0.q"),
        ("base_model.model.base_model.model.llm.unembed.lora_B.default.weight", "unembed"),
        ("layers.0.model.q.lora_A.weight", "layers.0.model.q"),
    ] {
        assert_eq!(split_name(name).map(|(module, _)| module), Some(module), "{name}");
    }
    for name in ["layers.0.q.weight", "layers.0.q.lora_A", "q.lora_magnitude_vector", "q.lora_A.other.weight"] {
        assert!(split_name(name).is_none(), "{name}");
    }
}

#[test]
fn zero_ranks_are_compacted_and_zero_pairs_pruned() {
    let dir = TempDir::new("compact");
    // Rank 1 has a zero A row and rank 2 a zero B column; 0 and 3 survive.
    let a = f32s(&[1.0, 2.0, 0.0, -0.0, 5.0, 6.0, 0.0, 8.0]);
    let b = f32s(&[1.0, 2.0, 0.0, 4.0, 5.0, 6.0, -0.0, 0.0, 9.0, 10.0, 0.0, 12.0]);
    let file = dir.write("weights.safetensors", safetensors(&[
        ("live.lora_A.weight", "F32", vec![4, 2], a),
        ("live.lora_B.weight", "F32", vec![3, 4], b),
        ("init.lora_A.weight", "F32", vec![1, 2], f32s(&[1.0, 2.0])),
        ("init.lora_B.weight", "F32", vec![2, 1], f32s(&[0.0, 0.0])),
        // Neither half is zero, but no single rank has both sides live.
        ("disjoint.lora_A.weight", "F32", vec![2, 1], f32s(&[1.0, 0.0])),
        ("disjoint.lora_B.weight", "F32", vec![1, 2], f32s(&[0.0, 1.0])),
    ]));
    let mut adapter = LoraAdapter::load(&file, 1.0).unwrap();
    assert_eq!(
        (adapter.total_raw_pairs(), adapter.active_count(), adapter.pruned_zero_pairs()),
        (3, 1, 2)
    );
    let pair = adapter.take_matching("live", 2, 3).unwrap().unwrap();
    assert_eq!((pair.k, pair.n, pair.rank), (2, 3, 2));
    assert_eq!(bits(&pair.a), bits(&[1.0, 2.0, 0.0, 8.0]));
    assert_eq!(bits(&pair.b), bits(&[1.0, 4.0, 5.0, 0.0, 9.0, 12.0]));
    assert!(adapter.take_matching("init", 2, 2).unwrap().is_none());
}

#[test]
fn matching_checks_shapes_and_fails_closed() {
    let dir = TempDir::new("matching");
    let names: Vec<String> = (0..7).map(|i| format!("layers.{i}.q")).collect();
    let tensors: Vec<(String, Vec<usize>, Vec<u8>)> = names.iter().flat_map(|name| [
        (format!("{name}.lora_A.weight"), vec![1, 2], f32s(&[1.0, 2.0])),
        (format!("{name}.lora_B.weight"), vec![3, 1], f32s(&[1.0, 2.0, 3.0])),
    ]).collect();
    let tensors: Vec<Tensor<'_>> = tensors.iter()
        .map(|(name, shape, bytes)| (name.as_str(), "F32", shape.clone(), bytes.clone())).collect();
    let file = dir.write("weights.safetensors", safetensors(&tensors));
    let mut adapter = LoraAdapter::load(&file, 1.0).unwrap();

    let error = adapter.ensure_matched(0, "Test-Model").expect_err("nothing matched").to_string();
    assert!(error.contains("Test-Model") && error.contains("layers.4.q"), "{error}");
    assert!(!error.contains("layers.5.q"), "only five keys are named: {error}");

    assert!(adapter.take_matching("layers.9.q", 2, 3).unwrap().is_none());
    assert!(adapter.take_matching("layers.0.q", 3, 2).is_err());
    assert_eq!(adapter.active_count(), 7, "a rejected pair stays unclaimed");
    assert!(adapter.take_matching("model.llm.layers.0.q", 2, 3).unwrap().is_some());
    assert!(adapter.take_matching("layers.0.q", 2, 3).unwrap().is_none(), "pairs are claimed once");
    assert_eq!(adapter.remaining_keys().len(), 6);
    adapter.ensure_matched(1, "Test-Model").unwrap();
}

#[test]
fn attach_counts_claims_and_reports_ignored_pairs() {
    let policy = |path: Option<&Path>| inkwell_core::runtime_config::LoraPolicy {
        path: path.map(Path::to_path_buf),
        scale: 1.0,
    };
    let mut none = LoraAttach::from_policy(&policy(None)).unwrap();
    assert!(none.claim("layers.0.q", 2, 1).unwrap().is_none());
    none.finish("Test-Model").unwrap();
    assert_eq!(none.summary("Test-Model"), None);

    let dir = TempDir::new("attach");
    let file = dir.write("weights.safetensors", safetensors(&[
        ("layers.0.q.lora_A.weight", "F32", vec![1, 2], f32s(&[1.0, 2.0])),
        ("layers.0.q.lora_B.weight", "F32", vec![1, 1], f32s(&[3.0])),
        ("layers.1.q.lora_A.weight", "F32", vec![1, 2], f32s(&[1.0, 2.0])),
        ("layers.1.q.lora_B.weight", "F32", vec![1, 1], f32s(&[3.0])),
    ]));
    let mut attach = LoraAttach::from_policy(&policy(Some(&file))).unwrap();
    assert!(attach.finish("Test-Model").is_err(), "nothing matched");
    assert!(attach.claim("model.llm.layers.0.q", 1, 2).is_err(), "shape mismatch");
    assert!(attach.claim("model.llm.layers.0.q", 2, 1).unwrap().is_some());
    let attached = "[lora] attached 1 projection(s) to Test-Model (1 KiB VRAM)";
    assert_eq!(
        attach.summary("Test-Model").unwrap(),
        format!("{attached}; ignored 1 pair(s) with no matching weight")
    );
    assert!(attach.claim("model.llm.layers.1.q", 2, 1).unwrap().is_some());
    assert_eq!(attach.summary("Test-Model").unwrap(), attached.replace("attached 1", "attached 2"));
    attach.finish("Test-Model").unwrap();
    assert!(LoraAttach::from_policy(&policy(Some(&dir.0.join("missing")))).is_err());
}

#[test]
fn an_output_prefix_keeps_whole_up_rows() {
    // SAFETY: only addresses and lengths are inspected; nothing is dereferenced.
    let slice = |bytes| unsafe { DeviceSlice::from_raw(std::ptr::without_provenance_mut(256), bytes) };
    let head = LoraW { a: slice(3 * 8 * 4), b: slice(64 * 3 * 4), k: 8, n: 64, rank: 3, scale: 0.5 };
    let cut = head.output_prefix(16);
    assert_eq!((cut.k, cut.n, cut.rank), (8, 16, 3));
    assert_eq!((cut.a.len(), cut.b.len()), (3 * 8 * 4, 16 * 3 * 4));
    assert_eq!(cut.b.as_f32(), head.b.as_f32());
}

#[test]
fn an_all_zero_adapter_has_nothing_to_match() {
    let dir = TempDir::new("all-zero");
    let file = dir.write("weights.safetensors", safetensors(&[
        ("q.lora_A.weight", "F32", vec![1, 1], f32s(&[1.0])),
        ("q.lora_B.weight", "F32", vec![1, 1], f32s(&[0.0])),
    ]));
    let adapter = LoraAdapter::load(&file, 1.0).unwrap();
    assert_eq!((adapter.active_count(), adapter.pruned_zero_pairs()), (0, 1));
    adapter.ensure_matched(0, "Test-Model").unwrap();
}

#[test]
fn malformed_tensors_are_rejected() {
    let dir = TempDir::new("malformed");
    let one = || f32s(&[1.0]);
    let a = |dtype, shape: &[usize], bytes| ("q.lora_A.weight", dtype, shape.to_vec(), bytes);
    let b = || ("q.lora_B.weight", "F32", vec![1, 1], one());
    for (tensors, needle) in [
        (vec![], "no LoRA tensors"),
        (vec![b()], "lacks its lora_A or lora_B"),
        (vec![a("F32", &[2, 1], f32s(&[1.0, 2.0])), b()], "rank 2"),
        (vec![a("F32", &[1], one()), b()], "two nonzero dimensions"),
        (vec![a("F32", &[0, 1], Vec::new()), b()], "two nonzero dimensions"),
        (vec![a("F32", &[1, 2], one()), b()], "does not fit its shape"),
        (vec![a("F32", &[usize::MAX, 2], one()), b()], "does not fit its shape"),
        (vec![a("I32", &[1, 1], one()), b()], "must be F32"),
        (vec![a("F32", &[1, 1], one()), b(), ("q.bias", "F32", vec![1, 1], one())], "unsupported tensor q.bias"),
        (vec![a("F32", &[1, 1], one()), b(), ("model.q.lora_B.weight", "F32", vec![1, 1], one())], "duplicates"),
    ] {
        let error = load_error(&dir.write("weights.safetensors", safetensors(&tensors)));
        assert!(error.contains(needle), "{needle}: {error}");
    }
}

#[test]
fn malformed_containers_are_rejected() {
    let dir = TempDir::new("container");
    let entry = |offsets: &str| {
        format!(r#"{{"q.lora_A.weight":{{"dtype":"F32","shape":[1,1],"data_offsets":{offsets}}}}}"#)
    };
    for (file, needle) in [
        (vec![0; 7], "too small"),
        (u64::MAX.to_le_bytes().to_vec(), "past the end"),
        (with_header("{", &[]), "header"),
        (with_header(&entry("[0,8]"), &[0; 4]), "out-of-file"),
        (with_header(&entry("[4,0]"), &[0; 4]), "out-of-file"),
        (with_header(&entry("[0]"), &[0; 4]), "malformed data_offsets"),
        (with_header(&entry("[-4,0]"), &[0; 4]), "malformed data_offsets"),
    ] {
        let error = load_error(&dir.write("weights.safetensors", file));
        assert!(error.contains(needle), "{needle}: {error}");
    }
}
