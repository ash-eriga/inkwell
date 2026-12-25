use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::{Barrier, Mutex};

use super::*;

const MIB: usize = 1 << 20;
const GIB: usize = 1 << 30;

const LAYERS: usize = 24;
const EXPERTS: usize = 3;
/// Role name and trellis tiles (rows, cols), in blob order.
const ROLES: [(&str, usize, usize); 3] = [("gate_proj", 1, 2), ("up_proj", 1, 2), ("down_proj", 2, 1)];
const PIECES: [&str; 3] = ["trellis", "suh", "svh"];

/// Bytes of the K2 trellis, suh and svh of a projection.
fn piece_lens(rows: usize, cols: usize) -> [usize; 3] {
    [rows * cols * 64, rows * 32, cols * 32]
}

fn layer_bytes() -> usize {
    EXPERTS * ROLES.iter().flat_map(|&(_, rows, cols)| piece_lens(rows, cols)).sum::<usize>()
}

/// A synthetic one-shard checkpoint and the raw bytes it was written from.
struct Checkpoint {
    md: ModelDir,
    data: Vec<u8>,
    ranges: HashMap<String, Range<usize>>,
}

impl Checkpoint {
    /// Write and map a checkpoint; the tensor named `short` loses its last
    /// element.
    fn new(tag: &str, short: Option<&str>) -> Self {
        let mut header = Vec::new();
        let mut ranges = HashMap::new();
        let mut at = 0;
        for layer in 0..LAYERS {
            for expert in 0..EXPERTS {
                for (role, rows, cols) in ROLES {
                    let shapes = [vec![rows, cols, 32], vec![rows * 16], vec![cols * 16]];
                    for (piece, mut shape) in PIECES.into_iter().zip(shapes) {
                        let name = tensor_name(layer, expert, role, piece);
                        if short == Some(name.as_str()) {
                            *shape.last_mut().expect("tensors have a rank") -= 1;
                        }
                        let dtype = if piece == "trellis" { "I16" } else { "F16" };
                        let end = at + 2 * shape.iter().product::<usize>();
                        header.push(format!(
                            r#""{name}":{{"dtype":"{dtype}","shape":{shape:?},"data_offsets":[{at},{end}]}}"#
                        ));
                        ranges.insert(name, at..end);
                        at = end;
                    }
                }
            }
        }
        // Non-zero bytes, so an untouched zeroed buffer is recognizable.
        let data: Vec<u8> = (0..at)
            .map(|i| u8::try_from((i * 7 + i / 256) % 251 + 1).expect("below 256"))
            .collect();

        let header = format!("{{{}}}", header.join(","));
        let mut file = u64::try_from(header.len()).expect("small header").to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&data);
        let root = std::env::temp_dir().join(format!("inkwell-expert-fill-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("temp dir");
        std::fs::write(root.join("test.safetensors"), file).expect("write shard");
        let md = ModelDir::open(&root).expect("open checkpoint");
        // The mapping outlives the directory entry.
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(md.experts.len(), LAYERS * EXPERTS);
        Self { md, data, ranges }
    }

    fn index(&self) -> ExpertIndex<'_> {
        ExpertIndex::new(&self.md.experts, LAYERS, EXPERTS).expect("experts in range")
    }

    /// Bytes of one projection, taken from the source data by tensor name.
    fn expected_projection(&self, layer: usize, expert: usize, role: &str) -> Vec<u8> {
        PIECES
            .iter()
            .flat_map(|piece| &self.data[self.ranges[&tensor_name(layer, expert, role, piece)].clone()])
            .copied()
            .collect()
    }

    fn expected_layer(&self, layer: usize) -> Vec<u8> {
        (0..EXPERTS)
            .flat_map(|x| ROLES.map(|(role, ..)| self.expected_projection(layer, x, role)))
            .flatten()
            .collect()
    }

    fn fill(&self, index: &ExpertIndex<'_>, layer: usize, dst: &mut [u8]) -> Result<()> {
        let mut off = 0;
        for expert in 0..EXPERTS {
            let desc = index.get(layer, expert)?;
            for (proj, (_, rows, cols)) in [&desc.gate, &desc.up, &desc.down].into_iter().zip(ROLES) {
                let lens = piece_lens(rows, cols);
                copy_projection(&self.md, proj, dst, off, lens)?;
                off += lens.iter().sum::<usize>();
            }
        }
        Ok(())
    }
}

fn tensor_name(layer: usize, expert: usize, role: &str, piece: &str) -> String {
    format!("model.llm.layers.{layer}.mlp.experts.{expert}.{role}.{piece}")
}

fn slices(buffers: &mut [Vec<u8>]) -> Vec<&mut [u8]> {
    buffers.iter_mut().map(Vec::as_mut_slice).collect()
}

#[test]
fn shard_cache_is_kept_only_with_ample_ram() {
    let reserve = 3 * GIB;
    let pinned = 6452 * MIB;
    // 16 GiB desktop with 10.5 GiB available before the experts are pinned.
    assert!(should_drop_shard_cache(10_752 * MIB - pinned, reserve));
    // 32 GiB machine with 26 GiB available before.
    assert!(!should_drop_shard_cache(26 * GIB - pinned, reserve));
    // The boundary itself is not "more than" reserve + 2 GiB.
    assert!(should_drop_shard_cache(reserve + 2 * GIB, reserve));
    assert!(!should_drop_shard_cache(reserve + 2 * GIB + 1, reserve));
    // Below the reserve, unknown availability, and an extreme reserve.
    assert!(should_drop_shard_cache(reserve - 1, reserve));
    assert!(should_drop_shard_cache(0, 0));
    assert!(should_drop_shard_cache(64 * GIB, usize::MAX));
}

#[test]
fn select_host_mode_requires_all_preload_dev_pager_and_budget() {
    use inkwell_core::runtime_config::{HostRam, RuntimeConfig};
    let required = 6277 * MIB;
    let req = |preload, dev_pager| HostModeRequest { preload, dev_pager };
    let desktop = *RuntimeConfig::from_pairs([("INKWELL_Q4_HOST_RAM_RESERVE_MB", "3072")])
        .expect("desktop config")
        .resources();
    assert_eq!(desktop.host_ram_mb, HostRam::Auto);
    assert_eq!(select_host_mode(required, 32 * GIB, &desktop, req(true, true)), InklingHostMode::Paged);
    assert_eq!(select_host_mode(required, 32 * GIB, &desktop, req(false, true)), InklingHostMode::Paged);

    let dedicated = *RuntimeConfig::from_pairs([
        ("INKWELL_Q4_HOST_RAM_MB", "all"),
        ("INKWELL_Q4_HOST_RAM_RESERVE_MB", "3072"),
    ])
    .expect("dedicated config")
    .resources();
    assert_eq!(dedicated.host_ram_mb, HostRam::All);
    // All conditions met with spare RAM -> Pinned.
    assert_eq!(
        select_host_mode(required, 12 * GIB, &dedicated, req(true, true)),
        InklingHostMode::Pinned
    );
    // Missing preload or dev pager -> Paged.
    assert_eq!(
        select_host_mode(required, 12 * GIB, &dedicated, req(false, true)),
        InklingHostMode::Paged
    );
    assert_eq!(
        select_host_mode(required, 12 * GIB, &dedicated, req(true, false)),
        InklingHostMode::Paged
    );
    // Tight host RAM falls back to Paged instead of aborting startup.
    assert_eq!(
        select_host_mode(required, 8 * GIB, &dedicated, req(true, true)),
        InklingHostMode::Paged
    );
    // Exact boundary fits.
    assert_eq!(
        select_host_mode(required, required + 3 * GIB, &dedicated, req(true, true)),
        InklingHostMode::Pinned
    );
    assert_eq!(
        select_host_mode(required, required + 3 * GIB - 1, &dedicated, req(true, true)),
        InklingHostMode::Paged
    );

    // Off and explicit MiB caps always page.
    let off = *RuntimeConfig::from_pairs([("INKWELL_Q4_HOST_RAM_MB", "off")])
        .expect("off config")
        .resources();
    assert_eq!(select_host_mode(required, 64 * GIB, &off, req(true, true)), InklingHostMode::Paged);

    let capped = *RuntimeConfig::from_pairs([("INKWELL_Q4_HOST_RAM_MB", "8192")])
        .expect("capped config")
        .resources();
    assert_eq!(select_host_mode(required, 64 * GIB, &capped, req(true, true)), InklingHostMode::Paged);
}

#[test]
fn stream_drop_triggers_unless_spare_exceeds_headroom() {
    let required = 6277 * MIB;
    let shards = 6738 * MIB;
    let reserve = 3 * GIB;
    let exact = required + shards + reserve + SHARD_CACHE_HEADROOM;
    // 16 GiB desktop always streams drops.
    assert!(should_stream_drop_shard_cache(10 * GIB, required, shards, reserve));
    assert!(should_stream_drop_shard_cache(15 * GIB, required, shards, reserve));
    // Exact boundary still drops; strictly above keeps.
    assert!(should_stream_drop_shard_cache(exact, required, shards, reserve));
    assert!(!should_stream_drop_shard_cache(exact + 1, required, shards, reserve));
    // 32 GiB machine with ample free RAM keeps page cache.
    assert!(!should_stream_drop_shard_cache(26 * GIB, required, shards, reserve));
    // Overflow and unknown availability stream drops.
    assert!(should_stream_drop_shard_cache(0, required, shards, reserve));
    assert!(should_stream_drop_shard_cache(usize::MAX, usize::MAX, 1, 0));
    assert!(should_stream_drop_shard_cache(usize::MAX, required, shards, usize::MAX));
}

#[test]
fn expert_tensor_entries_copy_matches_projection_copy() {
    let ck = Checkpoint::new("entries", None);
    let desc = ck.index().get(5, 2).expect("classified");
    let entries = expert_tensor_entries(&ck.md, desc).expect("all 9 entries");
    let mut offs = [0usize; 9];
    let mut cur = 0usize;
    for (i, entry) in entries.iter().enumerate() {
        offs[i] = cur;
        cur += usize::try_from(entry.len).expect("small test tensor");
    }
    let mut via_entries = vec![0u8; cur];
    copy_expert_from_entries(&ck.md, &entries, &offs, &mut via_entries).expect("copy");
    let mut via_proj = vec![0u8; cur];
    let mut at = 0usize;
    for (proj, (_, rows, cols)) in [&desc.gate, &desc.up, &desc.down].into_iter().zip(ROLES) {
        let lens = piece_lens(rows, cols);
        copy_projection(&ck.md, proj, &mut via_proj, at, lens).expect("proj copy");
        at += lens.iter().sum::<usize>();
    }
    assert_eq!(via_entries, via_proj);
    // Out-of-bounds destination fails cleanly.
    assert!(copy_expert_from_entries(&ck.md, &entries, &offs, &mut vec![0u8; cur - 1]).is_err());
    // Missing piece fails cleanly.
    let mut bad = desc.clone();
    bad.down.suh = None;
    assert!(expert_tensor_entries(&ck.md, &bad).is_err());
}

#[test]
fn parallel_fill_matches_the_serial_fill() {
    let ck = Checkpoint::new("parallel", None);
    let index = ck.index();
    let mut serial = vec![vec![0u8; layer_bytes()]; LAYERS];
    for (layer, buf) in serial.iter_mut().enumerate() {
        ck.fill(&index, layer, buf).expect("serial fill");
        assert_eq!(*buf, ck.expected_layer(layer), "layer {layer}");
    }

    let mut parallel = vec![vec![0u8; layer_bytes()]; LAYERS];
    let threads = Mutex::new(HashSet::new());
    fill_layers(&mut slices(&mut parallel), |layer, dst| {
        threads.lock().expect("no worker panicked").insert(std::thread::current().id());
        ck.fill(&index, layer, dst)
    })
    .expect("parallel fill");
    assert_eq!(parallel, serial);
    assert_eq!(threads.into_inner().expect("no worker panicked").len(), MAX_FILL_THREADS);
}

#[test]
fn every_layer_is_filled_once_for_any_layer_count() {
    for layers in 0..=9 {
        let mut buffers = vec![vec![0u8; 1]; layers];
        fill_layers(&mut slices(&mut buffers), |layer, dst| {
            dst[0] += u8::try_from(layer).expect("few layers") + 1;
            Ok(())
        })
        .expect("fill");
        let expected: Vec<Vec<u8>> = (1..=layers).map(|n| vec![u8::try_from(n).expect("few layers")]).collect();
        assert_eq!(buffers, expected);
    }
}

#[test]
fn truncated_layer_error_reaches_the_caller() {
    let bad = tensor_name(7, 1, "up_proj", "suh");
    let ck = Checkpoint::new("truncated", Some(&bad));
    let index = ck.index();
    let serial = ck.fill(&index, 7, &mut vec![0; layer_bytes()]).expect_err("short suh");
    assert!(serial.to_string().contains(&format!("{bad}: 30 bytes, expected 32")), "{serial}");

    let mut buffers = vec![vec![0u8; layer_bytes()]; LAYERS];
    let parallel = fill_layers(&mut slices(&mut buffers), |layer, dst| ck.fill(&index, layer, dst))
        .expect_err("short suh");
    assert_eq!(parallel.to_string(), serial.to_string());
    // The failing worker owns layers 6..12 and goes no further than layer 7.
    for (layer, buf) in buffers.iter().enumerate().take(12).skip(8) {
        assert!(buf.iter().all(|&b| b == 0), "layer {layer} was filled after the error");
    }
}

#[test]
fn concurrent_errors_report_the_lowest_layer() {
    // Layers 0 and 18 open the first and last worker's runs; neither fails
    // before both are running.
    let both = Barrier::new(2);
    let mut buffers = vec![vec![0u8; 1]; LAYERS];
    let err = fill_layers(&mut slices(&mut buffers), |layer, _| {
        if layer == 0 || layer == 18 {
            both.wait();
            return Err(Error::Format(format!("layer {layer} failed")));
        }
        Ok(())
    })
    .expect_err("two layers fail");
    assert!(err.to_string().contains("layer 0 failed"), "{err}");
}

#[test]
fn workers_stop_before_the_next_layer_once_an_error_is_raised() {
    let stop = AtomicBool::new(false);
    let mut buffers = vec![vec![0u8; 1]; 6];
    let fill = |layer: usize, dst: &mut [u8]| {
        dst[0] = 1;
        if layer == 8 { Err(Error::Format("bad layer".into())) } else { Ok(()) }
    };
    assert!(fill_chunk(6, &mut slices(&mut buffers), &stop, &fill).is_err());
    assert!(stop.load(Ordering::Relaxed));
    assert_eq!(buffers.concat(), [1, 1, 1, 0, 0, 0]);

    // Another worker observing the flag leaves its layers alone.
    let mut other = vec![vec![0u8; 1]; 6];
    fill_chunk(12, &mut slices(&mut other), &stop, &fill).expect("stopping is not an error");
    assert_eq!(other.concat(), [0; 6]);
}

#[test]
fn index_finds_every_expert_in_any_input_order() {
    let ck = Checkpoint::new("index", None);
    let mut experts = ck.md.experts.clone();
    experts.reverse();
    let index = ExpertIndex::new(&experts, LAYERS, EXPERTS).expect("experts in range");
    for layer in 0..LAYERS {
        for expert in 0..EXPERTS {
            let e = index.get(layer, expert).expect("classified");
            assert_eq!((e.layer as usize, e.expert as usize), (layer, expert));
        }
    }
    assert!(index.get(0, EXPERTS).is_err(), "must not alias layer 1");
    assert!(index.get(LAYERS, 0).is_err());
    assert!(ExpertIndex::new(&experts, LAYERS - 1, EXPERTS).is_err());
    assert!(ExpertIndex::new(&experts, LAYERS, EXPERTS - 1).is_err());

    // Reversed, layer 0 expert 0 is last; without it the slot is empty.
    experts.pop();
    let index = ExpertIndex::new(&experts, LAYERS, EXPERTS).expect("experts in range");
    assert!(index.get(0, 0).is_err());

    // The first of two descriptors for one expert wins.
    let mut twice = vec![ck.md.experts[0].clone(), ck.md.experts[1].clone()];
    twice[1].expert = 0;
    let index = ExpertIndex::new(&twice, LAYERS, EXPERTS).expect("experts in range");
    assert_eq!(index.get(0, 0).expect("classified").gate.base, twice[0].gate.base);
}

#[test]
fn projection_copy_writes_exactly_its_range() {
    const OFF: usize = 5;
    let ck = Checkpoint::new("copy", None);
    let index = ck.index();
    let desc = index.get(17, 2).expect("classified");
    for (proj, (role, rows, cols)) in [&desc.gate, &desc.up, &desc.down].into_iter().zip(ROLES) {
        let lens = piece_lens(rows, cols);
        let len = lens.iter().sum::<usize>();
        let mut dst = vec![0u8; OFF + len + 7];
        copy_projection(&ck.md, proj, &mut dst, OFF, lens).expect("fits");
        assert_eq!(dst[..OFF], [0; OFF]);
        assert_eq!(dst[OFF..OFF + len], ck.expected_projection(17, 2, role));
        assert_eq!(dst[OFF + len..], [0; 7]);

        // One byte short of room, and an offset past the address space.
        assert!(copy_projection(&ck.md, proj, &mut dst[..OFF + len - 1], OFF, lens).is_err());
        assert!(copy_projection(&ck.md, proj, &mut dst, usize::MAX, lens).is_err());
    }
}

#[test]
fn projection_copy_rejects_missing_and_mis_sized_pieces() {
    let ck = Checkpoint::new("pieces", None);
    let mut gate = ck.md.experts[0].gate.clone();
    assert_eq!(piece_lens(1, 2), [128, 32, 64]);
    let mut dst = vec![0u8; 256];
    let mut copy = |gate: &Exl3Tensor, lens| copy_projection(&ck.md, gate, &mut dst, 0, lens);
    assert!(copy(&gate, [128, 32, 64]).is_ok());
    assert!(copy(&gate, [192, 32, 64]).is_err());
    assert!(copy(&gate, [128, 32, 62]).is_err());
    gate.svh = None;
    let err = copy(&gate, [128, 32, 64]).expect_err("no svh");
    assert!(err.to_string().contains(&format!("missing tensor {}.svh", gate.base)), "{err}");
}
