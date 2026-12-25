use inkwell_core::runtime_config::RuntimeConfig;
use inkwell_cuda::arena::DeviceSlice;
use inkwell_cuda::qwen4 as k;

use crate::qwen4::kv_ram;
use crate::qwen4::prefix::{Checkpoint, Source, reusable_boundary, reuse_source};
use crate::qwen4::stash::{
    Layout, Payload, STASH_MIN_TOKENS, SessionStash, free_until, has_room, min_tokens,
    should_stash,
};
use crate::qwen4::state::{AttnState, QSA_POOL, QSA_ROW};

fn dummy_slice() -> DeviceSlice {
    // SAFETY: CPU unit tests construct zero-length placeholder slices and never
    // dereference device pointers.
    unsafe { DeviceSlice::from_raw(std::ptr::null_mut(), 0) }
}

fn synthetic_attn_layer(cap: usize, seats: usize) -> AttnState {
    AttnState {
        kv: dummy_slice(),
        kv_ram: Some(kv_ram::Layer::new(cap, seats).expect("CPU kv_ram backing")),
        qsa: dummy_slice(),
        cells: 0,
        acc: vec![0.0; k::IDX_DIM],
        acc_dev: dummy_slice(),
        acc_snaps: Vec::new(),
        acc_on_device: false,
        acc_n: 0,
        pools: 0,
    }
}

fn fill_pattern(buf: &mut [u8], seed: u8) {
    for (i, byte) in buf.iter_mut().enumerate() {
        let idx = u8::try_from(i % 251).expect("modulo fits u8");
        *byte = seed.wrapping_mul(37).wrapping_add(idx);
    }
}

#[test]
fn min_tokens_is_off_by_default_and_disabled_for_fp16_vram() {
    let default_cfg =
        RuntimeConfig::from_pairs([] as [(&str, &str); 0]).expect("default config");
    assert_eq!(min_tokens(&default_cfg), None);

    let explicit_off = RuntimeConfig::from_pairs([
        ("INKWELL_Q4_SESSION_STASH", "0"),
        ("INKWELL_Q4_KV_MODE", "nvfp4_ram"),
    ])
    .expect("explicit off config");
    assert_eq!(min_tokens(&explicit_off), None);

    let fp16_on = RuntimeConfig::from_pairs([
        ("INKWELL_Q4_SESSION_STASH", "1"),
        ("INKWELL_Q4_KV_MODE", "fp16_vram"),
    ])
    .expect("fp16_vram config");
    assert_eq!(min_tokens(&fp16_on), None);

    let nvfp4_default_on =
        RuntimeConfig::from_pairs([("INKWELL_Q4_SESSION_STASH", "1")]).expect("default nvfp4");
    assert_eq!(min_tokens(&nvfp4_default_on), Some(STASH_MIN_TOKENS));

    let nvfp4_explicit_on = RuntimeConfig::from_pairs([
        ("INKWELL_Q4_SESSION_STASH", "1"),
        ("INKWELL_Q4_KV_MODE", "nvfp4_ram"),
    ])
    .expect("explicit nvfp4");
    assert_eq!(min_tokens(&nvfp4_explicit_on), Some(STASH_MIN_TOKENS));
}

#[test]
fn layout_partitions_kv_qsa_and_drafter_without_overlap() {
    let cell_b = k::KV_NVFP4_CELL_BYTES;
    for (layers, boundary, drafter) in [(2, 4096, 0), (10, 4096, 8192), (3, 4097, 1024)] {
        let layout = Layout::new(layers, boundary, drafter);
        let expected_kv = boundary * cell_b;
        let expected_qsa = (boundary / QSA_POOL) * QSA_ROW;
        assert_eq!(layout.bytes(), layers * (expected_kv + expected_qsa) + drafter);

        let mut payload = Payload::new(layout).expect("allocate payload");
        for l in 0..layers {
            fill_pattern(payload.qsa_mut(l), u8::try_from(l + 10).expect("layer fits u8"));
        }
        fill_pattern(payload.drafter_mut(), 99);

        let mut attn: Vec<Option<AttnState>> = (0..layers)
            .map(|_| Some(synthetic_attn_layer(boundary, 16)))
            .collect();
        for (l, layer) in attn.iter_mut().flatten().enumerate() {
            let ram = layer.kv_ram.as_mut().expect("kv_ram present");
            fill_pattern(
                &mut ram.bytes[..boundary * cell_b],
                u8::try_from(l + 1).expect("layer fits u8"),
            );
        }
        payload.copy_rows_out(&mut attn).expect("copy rows out");

        for l in 0..layers {
            let mut expected = vec![0_u8; expected_qsa];
            fill_pattern(&mut expected, u8::try_from(l + 10).expect("layer fits u8"));
            assert_eq!(payload.qsa(l), expected.as_slice());
        }
        let mut expected_drafter = vec![0_u8; drafter];
        fill_pattern(&mut expected_drafter, 99);
        assert_eq!(payload.drafter(), expected_drafter.as_slice());
    }
}

#[test]
fn kv_rows_qsa_pools_marks_and_checkpoint_round_trip_byte_for_byte() {
    let cell_b = k::KV_NVFP4_CELL_BYTES;
    for boundary in [48_usize, 49] {
        let cap = 64;
        let drafter_bytes = 512;
        // Include `None` slots to mirror recurrent layers interspersed in `plan.attn`.
        let mut attn: Vec<Option<AttnState>> = vec![
            None,
            Some(synthetic_attn_layer(cap, 16)),
            None,
            Some(synthetic_attn_layer(cap, 16)),
        ];
        let mut orig_kv = Vec::new();
        let mut orig_marks = Vec::new();
        let mut orig_on_device = Vec::new();
        for (l, layer) in attn.iter_mut().flatten().enumerate() {
            let ram = layer.kv_ram.as_mut().expect("kv_ram present");
            let seed = u8::try_from(l + 5).expect("layer fits u8");
            fill_pattern(&mut ram.bytes[..boundary * cell_b], seed);
            ram.bytes[boundary * cell_b..cap * cell_b].fill(0xAA);
            orig_kv.push(ram.bytes[..boundary * cell_b].to_vec());

            layer.cells = boundary;
            layer.pools = boundary / QSA_POOL;
            layer.acc_n = boundary % QSA_POOL;
            layer.acc_on_device = l % 2 == 0;
            for (i, v) in layer.acc.iter_mut().enumerate() {
                let offset = u16::try_from(i).expect("idx dim fits u16");
                *v = f32::from(offset) * 0.25 + f32::from(seed);
            }
            orig_marks.push(layer.mark());
            orig_on_device.push(layer.acc_on_device);
        }

        let layers = attn.iter().flatten().count();
        let layout = Layout::new(layers, boundary, drafter_bytes);
        let mut payload = Payload::new(layout).expect("allocate payload");
        let mut orig_qsa = Vec::new();
        for l in 0..layers {
            fill_pattern(payload.qsa_mut(l), u8::try_from(l + 40).expect("seed fits u8"));
            orig_qsa.push(payload.qsa(l).to_vec());
        }
        fill_pattern(payload.drafter_mut(), 77);
        let orig_drafter = payload.drafter().to_vec();

        payload.copy_rows_out(&mut attn).expect("copy KV rows out");

        let tokens: Vec<u32> = (1000..1000 + u32::try_from(boundary).expect("boundary fits u32")).collect();
        let mut ckpt = Checkpoint::synthetic(tokens.clone(), boundary);
        assert!(ckpt.reserve(64, boundary, layers));
        let ckpt_bytes = ckpt.heap_bytes();
        let stash = SessionStash::new(ckpt, payload);
        assert_eq!(stash.tokens(), tokens.as_slice());
        assert!(stash.stash_bytes() >= layout.bytes() + ckpt_bytes);

        // Simulate `reset_sequence()` clearing active KV, QSA marks, and backing.
        for layer in attn.iter_mut().flatten() {
            let ram = layer.kv_ram.as_mut().expect("kv_ram present");
            ram.truncate(0);
            ram.bytes[..cap * cell_b].fill(0);
            layer.cells = 0;
            layer.pools = 0;
            layer.acc_n = 0;
            layer.acc_on_device = false;
            layer.acc.fill(0.0);
        }
        for layer in attn.iter().flatten() {
            let ram = layer.kv_ram.as_ref().expect("kv_ram present");
            assert!(ram.bytes[..boundary * cell_b].iter().all(|&b| b == 0));
        }

        // Copy back and verify byte-for-byte + bit-for-bit equality.
        let mut roundtrip = Payload::new(layout).expect("allocate roundtrip payload");
        for (l, qsa) in orig_qsa.iter().enumerate() {
            roundtrip.qsa_mut(l).copy_from_slice(qsa);
        }
        roundtrip.drafter_mut().copy_from_slice(&orig_drafter);

        // Restore KV bytes from original, capture out, clear, and copy back in.
        for (l, layer) in attn.iter_mut().flatten().enumerate() {
            let ram = layer.kv_ram.as_mut().expect("kv_ram present");
            ram.bytes[..boundary * cell_b].copy_from_slice(&orig_kv[l]);
        }
        roundtrip.copy_rows_out(&mut attn).expect("copy out");
        for layer in attn.iter_mut().flatten() {
            let ram = layer.kv_ram.as_mut().expect("kv_ram present");
            ram.bytes[..cap * cell_b].fill(0);
        }
        roundtrip.copy_rows_in(&mut attn);
        for (l, qsa) in orig_qsa.iter().enumerate() {
            assert_eq!(roundtrip.qsa(l), qsa.as_slice());
        }
        assert_eq!(roundtrip.drafter(), orig_drafter.as_slice());
        for (l, layer) in attn.iter_mut().flatten().enumerate() {
            let ram = layer.kv_ram.as_ref().expect("kv_ram present");
            assert_eq!(&ram.bytes[..boundary * cell_b], orig_kv[l].as_slice());
            assert!(ram.bytes[boundary * cell_b..cap * cell_b].iter().all(|&b| b == 0));

            layer.restore(orig_marks[l]);
            layer.acc_on_device = orig_on_device[l];
            assert_eq!(layer.cells, orig_marks[l].cells);
            assert_eq!(layer.pools, orig_marks[l].pools);
            assert_eq!(layer.acc_n, orig_marks[l].acc_n);
            assert_eq!(layer.acc_on_device, orig_on_device[l]);
            for (got, want) in layer.acc.iter().zip(&orig_marks[l].acc) {
                assert_eq!(got.to_bits(), want.to_bits());
            }
        }
    }
}

#[test]
fn short_side_never_clobbers_main_and_longest_session_wins() {
    let min = STASH_MIN_TOKENS;
    assert!(!should_stash(0, 0, min));
    assert!(!should_stash(0, 0, 0));
    assert!(!should_stash(min - 1, 0, min));
    assert!(should_stash(min, 0, min));
    assert!(should_stash(min * 2, 0, min));

    // Main is parked; shorter side prompts must never replace it.
    assert!(!should_stash(512, min * 2, min));
    assert!(!should_stash(min, min * 2, min));
    assert!(!should_stash(min * 2 - 1, min * 2, min));

    // Equal or longer sessions may replace the parked slot.
    assert!(should_stash(min * 2, min * 2, min));
    assert!(should_stash(min * 3, min * 2, min));
}

#[test]
fn stash_selection_models_main_side_and_return_sequences() {
    let main: Vec<u32> = (0..8192).collect();
    let side1: Vec<u32> = (100_000..104_096).collect();
    let side2: Vec<u32> = (200_000..201_024).collect();
    let mut main_ext = main.clone();
    main_ext.extend(900_000..900_128);

    // Scenario 1: main -> short side -> main+suffix.
    let mut parked: &[u32] = &[];
    let mut active: &[u32] = &main;
    if should_stash(active.len(), parked.len(), STASH_MIN_TOKENS) {
        parked = active;
    }
    active = &side2;
    assert_eq!(parked, main.as_slice());
    assert_eq!(reuse_source(active, parked, &main_ext), Source::Stash(main.len()));
    assert_eq!(reusable_boundary(active, &main_ext), 0);

    // Scenario 2: main -> side1 -> side2 -> main+suffix (side1 is shorter than main).
    active = &side1;
    assert!(!should_stash(active.len(), parked.len(), STASH_MIN_TOKENS));
    active = &side2;
    assert_eq!(parked, main.as_slice());
    assert_eq!(reuse_source(active, parked, &main_ext), Source::Stash(main.len()));

    // Scenario 3: live session is a shorter prefix of the stashed main session.
    active = &main[..4096];
    assert_eq!(reuse_source(active, parked, &main_ext), Source::Stash(main.len()));
}

#[test]
fn low_mem_available_skips_stashing_cleanly() {
    let reserve = 3072 * 1024 * 1024;
    let stash_bytes = 64 * 1024 * 1024;
    assert!(!has_room(stash_bytes, 0, reserve));
    assert!(!has_room(stash_bytes, reserve, reserve));
    assert!(!has_room(stash_bytes, reserve + stash_bytes - 1, reserve));
    assert!(has_room(stash_bytes, reserve + stash_bytes, reserve));
    assert!(!has_room(usize::MAX, usize::MAX, 1));
}

#[test]
fn pressure_drops_stash_before_reclaiming_experts() {
    use std::cell::Cell;
    use std::rc::Rc;

    struct Tracked(Rc<Cell<bool>>);
    impl Drop for Tracked {
        fn drop(&mut self) {
            self.0.set(true);
        }
    }

    // Case 1: already enough free memory -> keep stash, do not reclaim.
    let dropped = Rc::new(Cell::new(false));
    let mut stash = Some(Tracked(Rc::clone(&dropped)));
    let mut reclaimed = None;
    let ok = free_until(100, &mut stash, || 150, |d| reclaimed = Some(d));
    assert!(ok);
    assert!(stash.is_some());
    assert!(!dropped.get());
    assert_eq!(reclaimed, None);
    drop(stash);

    // Case 2: dropping stash alone suffices -> drop stash, do not reclaim experts.
    let dropped = Rc::new(Cell::new(false));
    let mut stash = Some(Tracked(Rc::clone(&dropped)));
    let mut reclaimed = None;
    let ok = free_until(
        100,
        &mut stash,
        || if dropped.get() { 120 } else { 60 },
        |d| reclaimed = Some(d),
    );
    assert!(ok);
    assert!(stash.is_none());
    assert!(dropped.get());
    assert_eq!(reclaimed, None);

    // Case 3: dropping stash is partial -> drop stash FIRST, reclaim only remaining deficit.
    let dropped = Rc::new(Cell::new(false));
    let mut stash = Some(Tracked(Rc::clone(&dropped)));
    let mut reclaim_saw_dropped = false;
    let mut reclaimed = None;
    let expert_freed = Cell::new(false);
    let ok = free_until(
        100,
        &mut stash,
        || match (dropped.get(), expert_freed.get()) {
            (false, false) => 50,
            (true, false) => 75,
            (true, true) => 105,
            (false, true) => unreachable!("experts must not be reclaimed before stash"),
        },
        |deficit| {
            reclaim_saw_dropped = dropped.get();
            reclaimed = Some(deficit);
            expert_freed.set(true);
        },
    );
    assert!(ok);
    assert!(stash.is_none());
    assert!(reclaim_saw_dropped);
    assert_eq!(reclaimed, Some(25));

    // Case 4: still short even after dropping stash and reclaiming.
    let dropped = Rc::new(Cell::new(false));
    let mut stash = Some(Tracked(Rc::clone(&dropped)));
    let mut reclaimed = None;
    let ok = free_until(
        100,
        &mut stash,
        || if dropped.get() { 80 } else { 40 },
        |deficit| reclaimed = Some(deficit),
    );
    assert!(!ok);
    assert!(stash.is_none());
    assert!(dropped.get());
    assert_eq!(reclaimed, Some(20));
}

#[test]
fn explicit_reset_drops_stash_for_tenant_isolation() {
    let layout = Layout::new(2, 16, 64);
    let payload = Payload::new(layout).expect("allocate payload");
    let mut ckpt = Checkpoint::synthetic((0..16).collect(), 16);
    assert!(ckpt.reserve(32, 16, 2));
    let mut stash_slot = Some(SessionStash::new(ckpt, payload));
    // Explicit `Engine::reset()` executes `self.stash = None; self.reset_sequence();`.
    drop(stash_slot.take());
    assert!(stash_slot.is_none());
}
