use std::path::Path;

use super::{exl3_group, Exl3Tensor, ModelDir};

/// Write one shard of `(base, words per tile)` single-tile trellises.
fn write_shard(path: &Path, groups: &[(String, usize)]) {
    let entries: Vec<String> = groups
        .iter()
        .map(|(base, words)| {
            let bytes = words * 2;
            format!(
                r#""{base}.trellis":{{"dtype":"I16","shape":[1,1,{words}],"data_offsets":[0,{bytes}]}}"#
            )
        })
        .collect();
    let header = format!("{{{}}}", entries.join(","));
    let mut file = u64::try_from(header.len()).unwrap().to_le_bytes().to_vec();
    file.extend(header.as_bytes());
    file.resize(file.len() + 192, 0);
    std::fs::write(path, file).unwrap();
}

fn linear<'m>(md: &'m ModelDir, base: &str) -> Option<&'m Exl3Tensor> {
    md.exl3.iter().find(|t| t.base.as_ref() == base)
}

#[test]
fn indexed_group_lookup_matches_the_linear_scan() {
    let root = std::env::temp_dir().join(format!("inkwell-exl3-lookup-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let mut names: Vec<String> = (0..500)
        .map(|i| format!("model.layers.{}.mlp.experts.{}.gate_proj", i / 25, i % 25))
        .collect();
    names.extend(["dup", "dup_raw_last", "dup_raw_first"].map(str::to_owned));
    let mut first: Vec<(String, usize)> = names.iter().map(|n| (n.clone(), 64)).collect();
    // 96 words is K6: a stored trellis that is no classified group.
    first.push(("lm_head".to_owned(), 96));
    if let Some(entry) = first.iter_mut().find(|(n, _)| n == "dup_raw_first") {
        entry.1 = 96;
    }
    write_shard(&root.join("model-1.safetensors"), &first);
    write_shard(&root.join("rexl3-1.safetensors"), &[
        ("dup".to_owned(), 32),
        ("dup_raw_last".to_owned(), 96),
        ("dup_raw_first".to_owned(), 32),
    ]);
    let md = ModelDir::open(&root).unwrap();
    assert_eq!(md.exl3.len(), 500 + 4);

    let id = |t: Option<&Exl3Tensor>| t.map(|t| (t.base.clone(), t.trellis));
    for name in &names {
        let found = id(exl3_group(&md, name));
        assert!(found.is_some(), "{name}");
        assert_eq!(found, id(linear(&md, name)), "{name}");
    }
    for miss in ["", "lm_head", "absent", "dup.trellis", "model.layers.0", "model.layers.0.mlp.experts.25.gate_proj"] {
        assert!(linear(&md, miss).is_none(), "{miss}");
        assert!(exl3_group(&md, miss).is_none(), "{miss}");
    }
    drop(md);
    std::fs::remove_dir_all(root).unwrap();
}
