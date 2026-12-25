use std::path::PathBuf;

use inkwell_core::Qwen4Config;
use inkwell_tokenizer::Tokenizer;

use crate::ModelConfig;
use crate::qwen4::prefix::{
    Checkpoint, MAX_BYTES, Source, admit_capture, capture_boundary, reusable_boundary,
    reuse_source,
};
use crate::qwen4::{Engine, argmax, mtp};

pub(super) fn model_dir() -> PathBuf {
    std::env::var_os("INKWELL_MODEL")
        .map(PathBuf::from)
        .expect("set INKWELL_MODEL to a Qwen4 checkpoint directory before running this GPU test")
}

fn set_mode(e: &mut Engine, drafts: usize) {
    e.drafts = drafts;
    e.mtp_adaptive = None;
    e.force_reject = false;
}

fn assert_pending(e: &Engine, turn: &str) {
    let layers: Vec<_> = e.plan.rec.iter().flatten().collect();
    assert!(!layers.is_empty(), "expected recurrent layers");
    assert!(
        layers.iter().all(|st| st.pending_slots > 0),
        "{turn}: skipped verify group left no pending DeltaNet update"
    );
}

fn accept_one_draft(e: &mut Engine, next: &mut u32) {
    set_mode(e, 4);
    for _ in 0..256 {
        let group = mtp::group(e, *next).expect("verify group");
        *next = group.next;
        if group.emitted.len() > 1 {
            return;
        }
    }
    panic!("no verify group accepted a draft in 256 groups");
}

fn greedy_tokens(e: &mut Engine, logits: &[f32], count: usize) -> (Vec<u32>, u32) {
    let mut out = Vec::with_capacity(count);
    let mut next = u32::try_from(argmax(logits)).expect("argmax fits in u32");
    while out.len() < count {
        let group = mtp::group(e, next).expect("verify group");
        out.extend_from_slice(&group.emitted);
        next = group.next;
    }
    out.truncate(count);
    (out, next)
}

pub(super) fn assert_logits_eq(cached: &[f32], cold: &[f32], turn: &str) {
    assert_eq!(cached.len(), cold.len(), "{turn}: logits length differs");
    for (index, (cached, cold)) in cached.iter().zip(cold).enumerate() {
        assert_eq!(
            cached.to_bits(),
            cold.to_bits(),
            "{turn}: logits differ at {index}: cached={cached} cold={cold}"
        );
    }
}

#[test]
#[ignore = "native CUDA parity; run on the GPU validation queue with INKWELL_MODEL set"]
fn prefix_restore_matches_cold_prefill_across_multi_turn_chat() {
    let dir = model_dir();
    let tokenizer = Tokenizer::from_hf_json(&dir.join("tokenizer.json"), Some("<|im_end|>"))
        .expect("load tokenizer");
    let mut e = Engine::open(
        &ModelConfig::Qwen4(Qwen4Config::qwen4_35b_a3b()),
        dir.as_os_str(),
    )
    .expect("open Qwen4 engine");

    let mut turn1 = Vec::new();
    let seed = "The quick brown fox jumps over the lazy dog. The capital of France is Paris, and the river runs through the old town. ";
    while turn1.len() <= 300 {
        turn1.extend_from_slice(&tokenizer.encode(seed));
    }
    turn1.truncate(320);

    for mode in [0usize, 4] {
        e.reset_sequence();
        set_mode(&mut e, 4);
        let (logits1, prefilled1) = e
            .prefill_continuation(&turn1, &|| false)
            .expect("turn 1 prefill");
        assert_eq!(prefilled1, turn1.len(), "turn 1 is cold");
        assert_eq!(e.prefix_checkpoint_len(), 256, "turn 1 checkpoint");
        let mut next = u32::try_from(argmax(&logits1)).expect("argmax fits in u32");
        accept_one_draft(&mut e, &mut next);
        assert_pending(&e, "turn 1");

        let mut turn2 = e.sess.tokens.clone();
        let suffix = "Please continue with a detailed description of the city and its history. ";
        while turn2.len() < 520 {
            turn2.extend_from_slice(&tokenizer.encode(suffix));
        }
        let (logits2, prefilled2) = e
            .prefill_continuation(&turn2, &|| false)
            .expect("turn 2 continuation");
        assert_eq!(prefilled2, turn2.len() - 256, "turn 2 must reuse the turn 1 checkpoint");
        assert_eq!(e.prefix_checkpoint_len(), 512, "turn 2 must recapture the checkpoint");

        set_mode(&mut e, mode);
        let (tokens2, mut next2) = greedy_tokens(&mut e, &logits2, 256);

        accept_one_draft(&mut e, &mut next2);
        assert_pending(&e, "turn 2");
        assert_eq!(e.prefix_checkpoint_len(), 512, "checkpoint before turn 3");
        let mut turn3 = e.sess.tokens.clone();
        turn3.extend_from_slice(&tokenizer.encode(suffix));
        let (logits3, prefilled3) = e
            .prefill_continuation(&turn3, &|| false)
            .expect("turn 3 continuation");
        assert_eq!(prefilled3, turn3.len() - 512, "turn 3 must reuse the recaptured checkpoint");

        set_mode(&mut e, mode);
        let (tokens3, _) = greedy_tokens(&mut e, &logits3, 256);

        e.reset_sequence();
        set_mode(&mut e, mode);
        let cold2 = e.prefill(&turn2).expect("cold turn 2 prefill");
        assert_logits_eq(&logits2, &cold2, &format!("turn 2 M={mode}"));
        let (cold_tokens2, _) = greedy_tokens(&mut e, &cold2, 256);
        assert_eq!(tokens2, cold_tokens2, "turn 2 greedy tokens differ for M={mode}");

        e.reset_sequence();
        set_mode(&mut e, mode);
        let cold3 = e.prefill(&turn3).expect("cold turn 3 prefill");
        assert_logits_eq(&logits3, &cold3, &format!("turn 3 M={mode}"));
        let (cold_tokens3, _) = greedy_tokens(&mut e, &cold3, 256);
        assert_eq!(tokens3, cold_tokens3, "turn 3 greedy tokens differ for M={mode}");
    }
}

#[test]
fn allocated_checkpoint_admits_recapture_without_reclaiming_ram() {
    let mut slot = Checkpoint::synthetic((0..512).collect(), 512);
    assert!(slot.reserve(1024, 4096, 10));
    let before = slot.heap_bytes();
    assert_eq!(slot.growth(1024, 4096, 10), 0);

    // Even when RAM is below the reserve, zero growth bypasses the RAM gate.
    let admitted = admit_capture(1024, slot.growth(1024, 4096, 10), 0, |_| {
        panic!("RAM gate must be bypassed when existing buffers suffice");
    });
    assert!(admitted);
    assert!(slot.reserve(1024, 4096, 10));
    assert_eq!(slot.heap_bytes(), before);
}

#[test]
fn growth_under_pressure_attempts_reclaim_and_preserves_checkpoint_on_failure() {
    let tokens: Vec<u32> = (0..512).collect();
    let mut extended = tokens.clone();
    extended.extend(512..1024);

    let mut slot = Checkpoint::synthetic(tokens.clone(), 512);
    assert!(slot.reserve(512, 512, 4));

    let growth = slot.growth(2048, 1024, 8);
    assert!(growth > 0);
    let mut attempted = None;
    let admitted = admit_capture(2048, growth, 0, |deficit| {
        attempted = Some(deficit);
        false
    });
    assert_eq!(attempted, Some(growth));
    assert!(!admitted);

    // Capture was skipped, so the reusable checkpoint remains completely intact.
    let kept = slot.committed(&extended).expect("checkpoint must survive failed admit");
    assert_eq!(kept.tokens(), tokens.as_slice());
    let survived = kept.surviving().expect("untouched checkpoint remains surviving");
    assert_eq!(reusable_boundary(survived.tokens(), &extended), 512);
}

#[test]
fn growth_under_pressure_succeeds_after_reclaim() {
    let mut slot = Checkpoint::synthetic((0..512).collect(), 512);
    assert!(slot.reserve(512, 512, 4));

    let growth = slot.growth(2048, 1024, 8);
    assert!(growth > 0);
    let mut attempted = None;
    let admitted = admit_capture(2048, growth, 0, |deficit| {
        attempted = Some(deficit);
        true
    });
    assert_eq!(attempted, Some(growth));
    assert!(admitted);
    assert!(slot.reserve(2048, 1024, 8));
    assert_eq!(slot.growth(2048, 1024, 8), 0);
}

#[test]
fn admit_capture_rejects_oversized_slot_before_reclaiming() {
    let ring_bytes = 16 * 1024 * 1024;
    let admitted = admit_capture(MAX_BYTES + ring_bytes + 1, 1024, ring_bytes, |_| {
        panic!("reclaim must not run when required exceeds the slot cap");
    });
    assert!(!admitted);
}

#[test]
fn mid_capture_failure_drops_overwritten_checkpoint() {
    let mut slot = Checkpoint::synthetic((0..512).collect(), 512);
    assert!(slot.reserve(512, 512, 4));
    slot.begin_capture();
    assert!(slot.surviving().is_none());
}

#[test]
fn exact_chunk_multiples_can_be_retried_from_their_checkpoint() {
    for (len, expected) in [
        (0, 0), (1, 0), (255, 0), (256, 0), (257, 256), (511, 256), (512, 256), (513, 512),
        (1024, 768), (1025, 1024),
    ] {
        assert_eq!(capture_boundary(len, 256), expected, "prompt of {len}");
    }
    // A 256-token prompt has no chunk boundary inside it, so it runs cold.
    for len in [512_u32, 1024] {
        let prompt: Vec<u32> = (0..len).collect();
        let boundary = capture_boundary(prompt.len(), 256);
        let slot = Checkpoint::synthetic(Vec::new(), boundary);
        let kept = slot.committed(&prompt).expect("captured checkpoint");
        assert_eq!(reusable_boundary(kept.tokens(), &prompt), prompt.len() - 256);
    }
}

#[test]
fn reuse_source_prefers_longer_prefix_and_active_on_tie() {
    let main: Vec<u32> = (0..1024).collect();
    let incoming: Vec<u32> = (0..1280).collect();

    assert_eq!(reuse_source(&main[..512], &main[..512], &incoming), Source::Active(512));
    assert_eq!(reuse_source(&main[..256], &main[..768], &incoming), Source::Stash(768));
    assert_eq!(reuse_source(&main[..768], &main[..256], &incoming), Source::Active(768));
    assert_eq!(reuse_source(&main[..256], &main[..256], &main[..256]), Source::Fresh);
    assert_eq!(reuse_source(&[], &[], &incoming), Source::Fresh);
}
