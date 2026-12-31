use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use super::index::Index;
use super::sha256::{Sha256, to_hex};
use super::{DiskStore, FORMAT_VERSION, Lookup, ModelKey, StoreLimits, model_fingerprint};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "inkwell-prefix-disk-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_tokens(prefix: u32, len: usize, tail_seed: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let v = if i < 512 {
            prefix.wrapping_mul(1000).wrapping_add(u32::try_from(i).expect("idx fits u32"))
        } else {
            tail_seed.wrapping_mul(10_000).wrapping_add(u32::try_from(i).expect("idx fits u32"))
        };
        out.push(v);
    }
    out
}

fn test_key(fingerprint: &str, compat: &str, version: u32, block_len: usize) -> ModelKey {
    ModelKey::new("qwen4", version, fingerprint, compat, block_len)
}

#[test]
fn sha256_matches_nist_vectors() {
    assert_eq!(
        to_hex(&Sha256::digest(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        to_hex(&Sha256::digest(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        to_hex(&Sha256::digest(
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
        )),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    let mut h = Sha256::new();
    h.update(&[b'a'; 55]);
    assert_eq!(
        to_hex(&h.finalize()),
        "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"
    );
    let mut h2 = Sha256::new();
    h2.update(&[b'a'; 56]);
    assert_eq!(
        to_hex(&h2.finalize()),
        "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"
    );
    let mut h3 = Sha256::new();
    h3.update(&[b'a'; 64]);
    assert_eq!(
        to_hex(&h3.finalize()),
        "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"
    );
}

#[test]
fn index_json_roundtrip_and_rejects_bad_input() {
    let mut idx = Index::new(FORMAT_VERSION, 256);
    assert_eq!(idx.record_miss(&[1, 2, 3], 3), None);
    assert_eq!(idx.record_miss(&[1, 2, 4], 3), None);
    assert_eq!(idx.record_miss(&[1, 2, 5], 3), Some(512));
    let last_used = idx.bump_seq();
    idx.entries.push(super::index::IndexEntry {
        file: "pfx-0000000000000001-512.inkpfx".to_owned(),
        len: 512,
        prefix_hash: 0x0123_4567_89ab_cdef,
        bytes: 4096,
        last_used,
    });
    let json = idx.to_json();
    let parsed = Index::from_json(&json).expect("valid json roundtrip");
    assert_eq!(parsed, idx);

    assert!(Index::from_json("{}").is_none());
    assert!(Index::from_json("{truncated").is_none());
    assert!(
        Index::from_json(
            r#"{"version":1,"block_len":256,"next_seq":1,"window":[],"entries":[{"file":"../evil","len":256,"prefix_hash":"0000000000000001","bytes":10,"last_used":1}]}"#
        )
        .is_none()
    );
    assert!(
        Index::from_json(
            r#"{"version":1,"block_len":256,"next_seq":1,"window":[[],[],[],[],[],[]],"entries":[]}"#
        )
        .is_none()
    );
}

#[test]
fn three_of_five_promotion_and_rolling_eviction() {
    let tmp = TempDir::new("3of5");
    let store = DiskStore::open_with_limits(
        &tmp.0,
        test_key("abcd", "nvfp4_rm0", FORMAT_VERSION, 256),
        StoreLimits::default(),
    );
    let p_a = make_tokens(1, 600, 1);
    let p_b = make_tokens(1, 600, 2);
    let p_c = make_tokens(1, 600, 3);
    assert!(matches!(store.lookup_or_promote(&p_a), Lookup::Miss));
    assert!(matches!(store.lookup_or_promote(&p_b), Lookup::Miss));
    assert!(matches!(store.lookup_or_promote(&p_c), Lookup::Promote(512)));

    // Rolling window eviction: 2 hits of group 2 followed by 3 unrelated prompts
    // push group 2 out before it can reach 3-of-5.
    let g2_a = make_tokens(2, 600, 10);
    let g2_b = make_tokens(2, 600, 11);
    assert!(matches!(store.lookup_or_promote(&g2_a), Lookup::Miss));
    assert!(matches!(store.lookup_or_promote(&g2_b), Lookup::Miss));
    for seed in 20..23u32 {
        let noise = make_tokens(seed, 600, seed);
        assert!(matches!(store.lookup_or_promote(&noise), Lookup::Miss));
    }
    let g2_c = make_tokens(2, 600, 12);
    assert!(matches!(store.lookup_or_promote(&g2_c), Lookup::Miss));

    // Fast promotion with min_hits = 1.
    let fast = DiskStore::open_with_limits(
        &tmp.0,
        test_key("fast", "nvfp4_rm0", FORMAT_VERSION, 256),
        StoreLimits {
            min_hits: 1,
            ..StoreLimits::default()
        },
    );
    assert!(matches!(fast.lookup_or_promote(&p_a), Lookup::Promote(512)));
}

#[test]
fn lcp_saves_static_prefix_and_zero_writes_on_hit() {
    let tmp = TempDir::new("lcp-hit");
    let store = DiskStore::open_with_limits(
        &tmp.0,
        test_key("deadbeef", "nvfp4_rm0_cn", FORMAT_VERSION, 256),
        StoreLimits::default(),
    );
    let s1 = make_tokens(7, 640, 101);
    let s2 = make_tokens(7, 700, 202);
    let s3 = make_tokens(7, 550, 303);
    assert!(matches!(store.lookup_or_promote(&s1), Lookup::Miss));
    assert!(matches!(store.lookup_or_promote(&s2), Lookup::Miss));
    assert!(matches!(store.lookup_or_promote(&s3), Lookup::Promote(512)));

    let payload = b"serialized-qwen4-kv-state-512";
    assert!(store.save(&s3[..512], payload).expect("save blob"));
    // No leftover temp files.
    for entry in fs::read_dir(store.dir()).expect("read store dir") {
        let name = entry.expect("dir entry").file_name();
        assert!(!name.to_string_lossy().contains(".tmp"), "leftover tmp: {name:?}");
    }

    let writes_before = store.write_count();
    let idx_path = store.dir().join("index.json");
    let idx_mtime = fs::metadata(&idx_path).expect("idx meta").modified().expect("idx mtime");
    let idx_len = fs::metadata(&idx_path).expect("idx meta").len();

    let s4 = make_tokens(7, 590, 404);
    for _ in 0..3 {
        match store.lookup_or_promote(&s4) {
            Lookup::Hit(hit) => {
                assert_eq!(hit.boundary, 512);
                assert_eq!(hit.payload(), payload);
            }
            other => panic!("expected Hit(512), got {other:?}"),
        }
    }
    assert_eq!(store.write_count(), writes_before, "hits must perform zero disk writes");
    assert_eq!(
        fs::metadata(&idx_path).expect("idx meta").modified().expect("idx mtime"),
        idx_mtime
    );
    assert_eq!(fs::metadata(&idx_path).expect("idx meta").len(), idx_len);

    // Mutating the last token inside the cached prefix must miss.
    let mut mutated = s4.clone();
    mutated[511] ^= 1;
    assert!(store.lookup(&mutated).is_none());

    // Exact-length prompt must NOT hit (requires entry.len < tokens.len()).
    assert!(store.lookup(&s3[..512]).is_none());
    // And record_miss must not request rewriting an already-cached exact prefix.
    assert_eq!(store.record_miss(&s3[..512]), None);
}

#[test]
fn longest_matching_prefix_wins_and_falls_back_past_corruption() {
    let tmp = TempDir::new("longest-corrupt");
    let store = DiskStore::open_with_limits(
        &tmp.0,
        test_key("cafebabe", "f16_swa1024", FORMAT_VERSION, 256),
        StoreLimits::default(),
    );
    let full: Vec<u32> = (0..1024).collect();
    assert!(store.save(&full[..256], b"short-payload").expect("save 256"));
    assert!(store.save(&full[..768], b"long-payload").expect("save 768"));

    let hit = store.lookup(&full).expect("hit 768");
    assert_eq!(hit.boundary, 768);
    assert_eq!(hit.payload(), b"long-payload");

    let hit_short = store.lookup(&full[..768]).expect("hit 256 for 768");
    assert_eq!(hit_short.boundary, 256);
    assert_eq!(hit_short.payload(), b"short-payload");

    // Corrupt one byte in the 768-token blob -> must fall back to 256.
    let long_file = fs::read_dir(store.dir())
        .expect("read dir")
        .filter_map(Result::ok)
        .find(|e| e.file_name().to_string_lossy().ends_with("-768.inkpfx"))
        .expect("768 blob")
        .path();
    let mut bytes = fs::read(&long_file).expect("read blob");
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xff;
    fs::write(&long_file, &bytes).expect("write corrupt blob");

    let fallback = store.lookup(&full).expect("fallback to 256");
    assert_eq!(fallback.boundary, 256);
    assert_eq!(fallback.payload(), b"short-payload");

    // Truncate the 256-token blob -> cleanly returns None.
    let short_file = fs::read_dir(store.dir())
        .expect("read dir")
        .filter_map(Result::ok)
        .find(|e| e.file_name().to_string_lossy().ends_with("-256.inkpfx"))
        .expect("256 blob")
        .path();
    fs::write(&short_file, b"INKPFX01bad").expect("truncate blob");
    assert!(store.lookup(&full).is_none());

    // Wrong model fingerprint, compat tag, or format version must miss.
    for other_key in [
        test_key("otherfp", "f16_swa1024", FORMAT_VERSION, 256),
        test_key("cafebabe", "other_compat", FORMAT_VERSION, 256),
        test_key("cafebabe", "f16_swa1024", FORMAT_VERSION + 1, 256),
    ] {
        let other = DiskStore::open_with_limits(&tmp.0, other_key, StoreLimits::default());
        assert!(other.lookup(&full).is_none());
    }

    // Corrupt index.json recovers cleanly on next miss.
    fs::write(store.dir().join("index.json"), b"{broken").expect("corrupt index");
    assert!(store.lookup(&full).is_none());
    let _ = store.record_miss(&full);
    assert!(Index::from_json(&fs::read_to_string(store.dir().join("index.json")).expect("read")).is_some());
}

#[test]
fn fifo_enforces_max_entries_and_max_bytes() {
    let tmp = TempDir::new("fifo");
    let store = DiskStore::open_with_limits(
        &tmp.0,
        test_key("fifokey", "nvfp4", FORMAT_VERSION, 256),
        StoreLimits {
            min_hits: 1,
            max_entries: 3,
            max_bytes: 100_000,
        },
    );
    for i in 1..=4u32 {
        let toks = make_tokens(i, 256, i);
        assert!(store.save(&toks, &[u8::try_from(i).expect("byte"); 32]).expect("save"));
    }
    let blobs: Vec<_> = fs::read_dir(store.dir())
        .expect("read dir")
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().ends_with(".inkpfx"))
        .collect();
    assert_eq!(blobs.len(), 3, "must cap at 3 entries");
    // Entry 1 must have been evicted; entries 2, 3, 4 must remain.
    assert!(store.lookup(&make_tokens(1, 300, 1)).is_none());
    for i in 2..=4u32 {
        assert!(store.lookup(&make_tokens(i, 300, i)).is_some());
    }

    // Byte cap eviction and oversized rejection.
    let tight = DiskStore::open_with_limits(
        &tmp.0,
        test_key("tight", "nvfp4", FORMAT_VERSION, 256),
        StoreLimits {
            min_hits: 1,
            max_entries: 3,
            max_bytes: 2_500,
        },
    );
    let t1 = make_tokens(1, 256, 1);
    let t2 = make_tokens(2, 256, 2);
    assert!(tight.save(&t1, &[1u8; 600]).expect("save 1"));
    assert!(tight.save(&t2, &[2u8; 600]).expect("save 2"));
    assert!(tight.lookup(&make_tokens(1, 300, 1)).is_none(), "oldest evicted by bytes");
    assert!(tight.lookup(&make_tokens(2, 300, 2)).is_some());
    assert!(!tight.save(&make_tokens(3, 256, 3), &[3u8; 5_000]).expect("oversized skipped"));
}

#[test]
fn model_fingerprint_tracks_shards_and_config() {
    let tmp = TempDir::new("fp");
    fs::write(tmp.0.join("model-00001.safetensors"), b"12345").expect("shard 1");
    fs::write(tmp.0.join("config.json"), br#"{"hidden_size":2048}"#).expect("cfg");
    let fp0 = model_fingerprint(&tmp.0).expect("fp0");
    assert_eq!(fp0.len(), 32);

    // Unrelated file does not change fingerprint.
    fs::write(tmp.0.join("README.md"), b"hello").expect("readme");
    assert_eq!(model_fingerprint(&tmp.0).expect("fp same"), fp0);

    // Changing config.json changes fingerprint.
    fs::write(tmp.0.join("config.json"), br#"{"hidden_size":4096}"#).expect("cfg2");
    let fp1 = model_fingerprint(&tmp.0).expect("fp1");
    assert_ne!(fp1, fp0);

    // Changing shard size changes fingerprint.
    fs::write(tmp.0.join("model-00001.safetensors"), b"123456").expect("shard resize");
    let fp2 = model_fingerprint(&tmp.0).expect("fp2");
    assert_ne!(fp2, fp1);

    // Renaming shard changes fingerprint.
    fs::rename(
        tmp.0.join("model-00001.safetensors"),
        tmp.0.join("model-00002.safetensors"),
    )
    .expect("rename");
    let fp3 = model_fingerprint(&tmp.0).expect("fp3");
    assert_ne!(fp3, fp2);
}

#[test]
fn equal_length_shard_replacement_changes_key_and_prevents_reuse() {
    let model = TempDir::new("fp-same-len");
    let cache = TempDir::new("fp-same-len-cache");
    let shard = model.0.join("model-00001.safetensors");
    fs::write(model.0.join("config.json"), br#"{"hidden_size":2048}"#).expect("cfg");

    // Small shard replaced with exact same byte length.
    fs::write(&shard, b"weights-version-AAAA").expect("shard v1");
    let fp_v1 = model_fingerprint(&model.0).expect("fp v1");
    let store_v1 = DiskStore::open_with_limits(
        &cache.0,
        test_key(&fp_v1, "nvfp4", FORMAT_VERSION, 256),
        StoreLimits::default(),
    );
    let prompt = make_tokens(9, 600, 1);
    assert!(store_v1.save(&prompt[..512], b"kv-from-v1").expect("save v1"));
    assert_eq!(
        store_v1.lookup(&prompt).expect("hit v1").payload(),
        b"kv-from-v1"
    );

    fs::write(&shard, b"weights-version-BBBB").expect("shard v2 same len");
    assert_eq!(fs::metadata(&shard).expect("meta").len(), 20);
    let fp_v2 = model_fingerprint(&model.0).expect("fp v2");
    assert_ne!(fp_v2, fp_v1, "equal-length shard replacement must change fingerprint");
    let store_v2 = DiskStore::open_with_limits(
        &cache.0,
        test_key(&fp_v2, "nvfp4", FORMAT_VERSION, 256),
        StoreLimits::default(),
    );
    assert!(store_v2.lookup(&prompt).is_none(), "stale prefix must not be reused across fine-tunes");

    // Large shard (> 4.06 MiB) with valid safetensors header: equal-length edits
    // in the header, head, exact midpoint, and tail must all change the fingerprint.
    let header_a = br#"{"w":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}"#;
    let header_b = br#"{"w":{"dtype":"F16","shape":[1],"data_offsets":[0,4]}}"#;
    assert_eq!(header_a.len(), header_b.len());
    let body_len = 5 * 1024 * 1024usize;
    let mut big = Vec::with_capacity(8 + header_a.len() + body_len);
    big.extend_from_slice(&(header_a.len() as u64).to_le_bytes());
    big.extend_from_slice(header_a);
    big.resize(8 + header_a.len() + body_len, 0x11);
    fs::write(&shard, &big).expect("big v1");
    let big_fp0 = model_fingerprint(&model.0).expect("big fp0");

    // Mutate safetensors JSON header (same length).
    big[8..8 + header_b.len()].copy_from_slice(header_b);
    fs::write(&shard, &big).expect("big header edit");
    let big_fp_hdr = model_fingerprint(&model.0).expect("big fp hdr");
    assert_ne!(big_fp_hdr, big_fp0, "header edit must change fingerprint");

    // Restore header; mutate head, gap between former sample chunks (70,000),
    // midpoint, and tail bytes (exact same shard length).
    let body_start = 8 + header_a.len();
    for (label, offset) in [
        ("head", body_start),
        ("between_samples_70k", body_start + 70_000),
        ("mid", body_start + body_len / 2),
        ("tail", body_start + body_len - 1),
    ] {
        big[8..8 + header_a.len()].copy_from_slice(header_a);
        big[offset] ^= 0xff;
        fs::write(&shard, &big).expect("big mutate");
        let fp = model_fingerprint(&model.0).expect("big fp mutated");
        assert_ne!(fp, big_fp0, "{label} edit must change fingerprint");
        big[offset] ^= 0xff;
    }
}

#[test]
fn corrupt_or_missing_blob_is_invalidated_and_rebuilt() {
    let tmp = TempDir::new("invalidate-rebuild");
    let store = DiskStore::open_with_limits(
        &tmp.0,
        test_key("rebuildfp", "nvfp4", FORMAT_VERSION, 256),
        StoreLimits::default(),
    );
    let p1 = make_tokens(42, 600, 1);
    let p2 = make_tokens(42, 600, 2);
    let p3 = make_tokens(42, 600, 3);
    assert!(store.save(&p1[..512], b"initial-kv").expect("save initial"));
    assert_eq!(
        store.lookup(&p1).expect("initial hit").payload(),
        b"initial-kv"
    );

    let blob_path = fs::read_dir(store.dir())
        .expect("read dir")
        .filter_map(Result::ok)
        .find(|e| e.file_name().to_string_lossy().ends_with("-512.inkpfx"))
        .expect("blob file")
        .path();

    // Case 1: truncate the blob -> lookup misses, removes broken entry, and
    // repeated requests promote and rebuild it instead of staying blocked.
    fs::write(&blob_path, b"INKPFX01short").expect("truncate blob");
    assert!(matches!(store.lookup_or_promote(&p1), Lookup::Miss));
    assert!(!blob_path.exists(), "corrupt blob should be deleted");
    let idx_after_miss =
        Index::from_json(&fs::read_to_string(store.dir().join("index.json")).expect("read idx"))
            .expect("valid idx");
    assert!(idx_after_miss.entries.is_empty(), "broken entry must be removed from index");

    assert!(matches!(store.lookup_or_promote(&p2), Lookup::Miss));
    assert!(matches!(store.lookup_or_promote(&p3), Lookup::Promote(512)));
    assert!(store.save(&p3[..512], b"rebuilt-after-corrupt").expect("save rebuilt"));
    assert_eq!(
        store.lookup(&p1).expect("rebuilt hit").payload(),
        b"rebuilt-after-corrupt"
    );

    // Case 2: delete the blob externally -> lookup misses, invalidates entry,
    // and because the rolling window still holds 3 sightings of this prefix,
    // the next request immediately promotes and rebuilds it.
    fs::remove_file(&blob_path).expect("delete blob");
    assert!(store.lookup(&p1).is_none());
    let idx_after_del =
        Index::from_json(&fs::read_to_string(store.dir().join("index.json")).expect("read idx"))
            .expect("valid idx");
    assert!(idx_after_del.entries.is_empty(), "missing entry must be removed from index");

    assert!(matches!(store.lookup_or_promote(&p1), Lookup::Promote(512)));
    assert!(store.save(&p1[..512], b"rebuilt-after-delete").expect("save rebuilt 2"));
    assert_eq!(
        store.lookup(&p1).expect("rebuilt hit 2").payload(),
        b"rebuilt-after-delete"
    );
}

#[cfg(unix)]
#[test]
fn cache_dir_and_files_are_private() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new("unix-perms");
    let store = DiskStore::open_with_limits(
        &tmp.0,
        test_key("permkey", "nvfp4", FORMAT_VERSION, 256),
        StoreLimits::default(),
    );
    let p = make_tokens(5, 256, 1);
    assert!(store.save(&p, b"secret-prompt-kv").expect("save blob"));

    let dir_mode = fs::metadata(store.dir()).expect("dir meta").permissions().mode() & 0o777;
    assert_eq!(dir_mode, 0o700, "cache dir must be mode 0700");

    let idx_mode = fs::metadata(store.dir().join("index.json"))
        .expect("idx meta")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(idx_mode, 0o600, "index.json must be mode 0600");

    let lock_mode = fs::metadata(store.dir().join(".cache.lock"))
        .expect("lock meta")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(lock_mode, 0o600, ".cache.lock must be mode 0600");

    let mut saw_blob = false;
    for entry in fs::read_dir(store.dir()).expect("read dir") {
        let entry = entry.expect("dir entry");
        if entry.file_name().to_string_lossy().ends_with(".inkpfx") {
            let mode = entry.metadata().expect("blob meta").permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "blob {:?} must be mode 0600", entry.file_name());
            saw_blob = true;
        }
    }
    assert!(saw_blob, "expected at least one blob file");

    // Even if the leaf cache directory existed with looser permissions, saving tightens it.
    fs::set_permissions(store.dir(), fs::Permissions::from_mode(0o755)).expect("loosen dir");
    assert!(store.save(&make_tokens(6, 256, 2), b"secret-2").expect("save blob 2"));
    let tightened = fs::metadata(store.dir()).expect("dir meta").permissions().mode() & 0o777;
    assert_eq!(tightened, 0o700, "existing leaf cache dir must be tightened to 0700");
}

#[test]
fn orphaned_blobs_are_reconciled_against_disk_cap() {
    let tmp = TempDir::new("orphan-cap");
    let store = DiskStore::open_with_limits(
        &tmp.0,
        test_key("orphankey", "nvfp4", FORMAT_VERSION, 256),
        StoreLimits {
            min_hits: 1,
            max_entries: 2,
            max_bytes: 4_000,
        },
    );
    let t1 = make_tokens(1, 256, 1);
    let t2 = make_tokens(2, 256, 2);
    let t3 = make_tokens(3, 256, 3);
    assert!(store.save(&t1, &[1u8; 400]).expect("save 1"));
    assert!(store.save(&t2, &[2u8; 400]).expect("save 2"));

    // Place a locked active temp writer file and an extra unindexed orphan, then delete index.json.
    let active_tmp = store.dir().join(".tmp-active-writer.inkpfx");
    let _active_lock = super::lock::create_locked_tmp(&active_tmp).expect("lock active tmp");
    fs::write(&active_tmp, b"in-progress").expect("write tmp");
    let extra_orphan = store.dir().join("pfx-deadbeefdeadbeef-256.inkpfx");
    fs::write(&extra_orphan, [9u8; 2_500]).expect("write orphan");
    fs::remove_file(store.dir().join("index.json")).expect("remove index");

    assert!(store.save(&t3, &[3u8; 400]).expect("save 3 after missing index"));
    assert!(
        cfg!(not(unix)) || active_tmp.exists(),
        "locked active temp file must not be removed"
    );
    assert!(!extra_orphan.exists(), "orphaned blob must be removed");

    let finalized: Vec<_> = fs::read_dir(store.dir())
        .expect("read dir")
        .filter_map(Result::ok)
        .filter(|e| {
            let name = e.file_name();
            let s = name.to_string_lossy();
            !s.starts_with('.') && s.ends_with(".inkpfx")
        })
        .collect();
    assert_eq!(finalized.len(), 1, "only newly indexed blob should remain after reconciliation");
    let total_bytes: u64 = finalized
        .iter()
        .map(|e| e.metadata().expect("meta").len())
        .sum();
    assert!(total_bytes <= 4_000, "reconciled blobs must respect max_bytes");
    assert!(store.lookup(&make_tokens(3, 300, 3)).is_some());
    assert!(store.lookup(&make_tokens(1, 300, 1)).is_none());
    assert!(store.lookup(&make_tokens(2, 300, 2)).is_none());
}

#[cfg(unix)]
#[test]
fn interrupted_tmp_file_is_reclaimed_while_locked_tmp_is_preserved() {
    let tmp = TempDir::new("tmp-reclaim");
    let store = DiskStore::open_with_limits(
        &tmp.0,
        test_key("reclaimkey", "nvfp4", FORMAT_VERSION, 256),
        StoreLimits {
            min_hits: 1,
            max_entries: 2,
            max_bytes: 4_000,
        },
    );
    let t1 = make_tokens(1, 256, 1);
    assert!(store.save(&t1, &[1u8; 400]).expect("initial save"));

    // Simulate an interrupted partial write left behind by a dead process
    // (unlocked, large enough to blow past max_bytes alongside saved blobs).
    let abandoned_tmp = store.dir().join(".tmp-99999-1.inkpfx");
    fs::write(&abandoned_tmp, [0xaa_u8; 3_500]).expect("write abandoned tmp");

    // Simulate a live concurrent writer holding an exclusive flock on its temp file.
    let active_tmp = store.dir().join(".tmp-active-2.inkpfx");
    let active_lock = super::lock::create_locked_tmp(&active_tmp).expect("create active tmp");
    fs::write(&active_tmp, [0xbb_u8; 128]).expect("write active tmp");

    // Restarting/saving reclaims the abandoned temp file and preserves the locked one.
    let t2 = make_tokens(2, 256, 2);
    assert!(store.save(&t2, &[2u8; 400]).expect("save after restart"));
    assert!(!abandoned_tmp.exists(), "abandoned temp file must be reclaimed");
    assert!(active_tmp.exists(), "locked active temp file must be preserved");
    assert!(store.lookup(&make_tokens(2, 300, 2)).is_some());

    let non_locked_bytes: u64 = fs::read_dir(store.dir())
        .expect("read dir")
        .filter_map(Result::ok)
        .filter(|e| e.file_name() != ".tmp-active-2.inkpfx" && e.file_name() != ".cache.lock")
        .map(|e| e.metadata().expect("meta").len())
        .sum();
    assert!(
        non_locked_bytes <= 4_000,
        "reclaimed cache usage {non_locked_bytes} must stay within max_bytes"
    );

    // Once the writer drops its lock, the next save reclaims that temp file too.
    drop(active_lock);
    let t3 = make_tokens(3, 256, 3);
    assert!(store.save(&t3, &[3u8; 400]).expect("save after lock release"));
    assert!(!active_tmp.exists(), "released temp file must be reclaimed");
}

#[test]
fn prefix_cache_is_opt_in_by_default() {
    use inkwell_core::runtime_config::RuntimeConfig;

    let defaults = RuntimeConfig::from_pairs([
        ("HOME", "/tmp/home-dir"),
        ("XDG_CACHE_HOME", "/tmp/xdg-cache"),
    ])
    .expect("defaults");
    assert!(!DiskStore::is_enabled(&defaults));

    let opt_in = RuntimeConfig::from_pairs([
        ("INKWELL_PREFIX_DISK_CACHE", "1"),
        ("HOME", "/tmp/home-dir"),
    ])
    .expect("opt-in");
    assert!(DiskStore::is_enabled(&opt_in));

    let explicit_dir = RuntimeConfig::from_pairs([("INKWELL_PREFIX_CACHE_DIR", "/tmp/pfx")])
        .expect("explicit dir");
    assert!(DiskStore::is_enabled(&explicit_dir));

    let empty_dir =
        RuntimeConfig::from_pairs([("INKWELL_PREFIX_CACHE_DIR", "")]).expect("empty dir");
    assert!(!DiskStore::is_enabled(&empty_dir));

    let explicit_off = RuntimeConfig::from_pairs([
        ("INKWELL_PREFIX_DISK_CACHE", "0"),
        ("INKWELL_PREFIX_CACHE_DIR", "/tmp/pfx"),
    ])
    .expect("explicit off");
    assert!(!DiskStore::is_enabled(&explicit_off));
}
