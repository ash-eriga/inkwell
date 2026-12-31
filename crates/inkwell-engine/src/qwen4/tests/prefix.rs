use std::path::PathBuf;

use inkwell_core::Qwen4Config;
use inkwell_tokenizer::Tokenizer;

use crate::ModelConfig;
use crate::qwen4::{Engine, argmax, mtp};

fn model_dir() -> PathBuf {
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

fn assert_logits_eq(cached: &[f32], cold: &[f32], turn: &str) {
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
