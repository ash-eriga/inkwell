use std::cell::Cell;

use inkwell_core::{Error, Qwen4Config};

use super::prefix::{assert_logits_eq, model_dir};
use crate::ModelConfig;
use crate::qwen4::Engine;
use crate::qwen4::ladder::{
    Climb, LADDER_SEGMENT, PrefixLadder, Segment, plan_segments, select_deepest,
};
use crate::qwen4::prefix::{Checkpoint, Source, reuse_source};

const ROWS: usize = 256;

fn prompt(len: u32) -> Vec<u32> {
    (0..len).collect()
}

fn rungs(tokens: &[u32], lens: &[usize]) -> Vec<Checkpoint> {
    lens.iter().map(|&len| Checkpoint::synthetic(tokens[..len].to_vec(), len)).collect()
}

fn buffers(count: usize) -> Vec<Checkpoint> {
    (0..count).map(|_| Checkpoint::default()).collect()
}

fn lens(rungs: &[Checkpoint]) -> Vec<usize> {
    rungs.iter().map(|rung| rung.tokens().len()).collect()
}

fn ladder_lens(ladder: Option<PrefixLadder>) -> Vec<usize> {
    ladder.map_or_else(Vec::new, |ladder| lens(&ladder.into_rungs()))
}

/// Complete the capture a segment asked for, as the engine would.
fn finish(segment: Segment, slot: Option<&mut Checkpoint>) {
    if let (Some(slot), Some(at)) = (slot, segment.capture) {
        *slot = Checkpoint::synthetic(Vec::new(), at);
    }
}

#[test]
fn select_deepest_finds_the_last_rung_before_an_edit() {
    let session = prompt(12_600);
    let ladder = rungs(&session, &[4096, 8192, 12_288, 12_544]);

    // (first edited token, deepest reusable rung)
    for (edit, expected) in [
        (0, None),
        (4095, None),
        (4096, Some(4096)),
        (4097, Some(4096)),
        (8191, Some(4096)),
        (8192, Some(8192)),
        (8193, Some(8192)),
        (12_287, Some(8192)),
        (12_288, Some(12_288)),
        (12_289, Some(12_288)),
        (12_543, Some(12_288)),
        (12_544, Some(12_544)),
    ] {
        let mut edited = session.clone();
        edited[edit..].fill(900_000);
        let picked = select_deepest(&ladder, &edited).map(|i| ladder[i].tokens().len());
        assert_eq!(picked, expected, "edit at {edit}");
    }

    // (prompt length, deepest reusable rung): a rung needs one more token.
    for (len, expected) in [
        (0, None),
        (4095, None),
        (4096, None),
        (4097, Some(4096)),
        (8192, Some(4096)),
        (8193, Some(8192)),
        (12_544, Some(12_288)),
        (12_600, Some(12_544)),
    ] {
        let picked = select_deepest(&ladder, &session[..len]).map(|i| ladder[i].tokens().len());
        assert_eq!(picked, expected, "prompt of {len}");
    }
    assert_eq!(select_deepest(&[], &session), None);
}

#[test]
fn deepest_rung_competes_with_the_stash_and_wins_ties() {
    let session = prompt(12_600);
    let ladder = rungs(&session, &[4096, 8192]);
    let mut edited = session.clone();
    edited[8000..].fill(900_000);
    let picked = select_deepest(&ladder, &edited).expect("shared rung");
    let live = ladder[picked].tokens();
    assert_eq!(reuse_source(live, &[], &edited), Source::Active(4096));
    assert_eq!(reuse_source(live, &session[..2048], &edited), Source::Active(4096));
    assert_eq!(reuse_source(live, &session[..4096], &edited), Source::Active(4096));
    assert_eq!(reuse_source(live, &session[..7936], &edited), Source::Stash(7936));
    // A stash past the edit is useless too.
    assert_eq!(reuse_source(live, &session[..12_288], &edited), Source::Active(4096));
}

#[test]
fn one_slot_never_segments() {
    for (boundary, len, capture) in [(0, 60_000, 59_904), (256, 60_000, 59_904), (0, 512, 256)] {
        assert_eq!(
            plan_segments(boundary, len, ROWS, 1),
            [Segment { start: boundary, end: len, capture: Some(capture) }]
        );
    }
    // A retry that already resumes at its own capture takes no new one.
    let retry = [Segment { start: 59_904, end: 60_000, capture: None }];
    assert_eq!(plan_segments(59_904, 60_000, ROWS, 1), retry);
    assert_eq!(plan_segments(59_904, 60_000, ROWS, 4), retry);
}

#[test]
fn segments_are_contiguous_and_aligned() {
    for (boundary, len) in [
        (0, 257), (0, 4096), (0, 4097), (0, 8192), (0, 8193), (0, 60_000), (59_904, 80_000),
        (4096, 12_288), (7936, 8400),
    ] {
        let plan = plan_segments(boundary, len, ROWS, 4);
        let (last, segments) = plan.split_last().expect("a prefill has a segment");
        let mut at = boundary;
        for segment in segments {
            assert_eq!(segment.start, at);
            assert!(segment.end > at && segment.end - at <= LADDER_SEGMENT);
            assert!(segment.end.is_multiple_of(LADDER_SEGMENT));
            assert_eq!(segment.capture, Some(segment.end));
            at = segment.end;
        }
        assert_eq!((last.start, last.end), (at, len));
        assert_eq!(last.capture, Some((len - 1) / ROWS * ROWS));
    }
    // Chunk sizes that do not divide a segment still capture on a chunk.
    for segment in plan_segments(0, 20_000, 192, 4) {
        assert!(segment.capture.is_some_and(|at| at.is_multiple_of(192)));
    }
}

#[test]
fn long_prefill_retains_the_newest_slots() {
    let tokens = prompt(60_000);
    let plan = plan_segments(0, tokens.len(), ROWS, 4);
    assert_eq!(plan.len(), 15);
    let climb = Climb { done: Vec::new(), spare: buffers(4) };
    let (ladder, logits) = climb.run(&tokens, &plan, |segment, slot| {
        assert!(slot.is_some(), "every capture has a buffer");
        finish(segment, slot);
        Ok(vec![1.0])
    });
    assert_eq!(logits.expect("logits").len(), 1);
    let kept = ladder.expect("ladder").into_rungs();
    assert_eq!(lens(&kept), [49_152, 53_248, 57_344, 59_904]);
    for rung in &kept {
        assert_eq!(rung.tokens(), &tokens[..rung.tokens().len()]);
    }
}

#[test]
fn cancelling_keeps_every_published_snapshot() {
    let tokens = prompt(60_000);
    for slots in [2, 4] {
        let plan = plan_segments(0, tokens.len(), ROWS, slots);
        for stop in 0..plan.len() {
            let calls = Cell::new(0);
            let climb = Climb { done: Vec::new(), spare: buffers(slots) };
            let (ladder, result) = climb.run(&tokens, &plan, |segment, slot| {
                if calls.replace(calls.get() + 1) == stop {
                    // Cancelled halfway through overwriting the buffer.
                    slot.expect("capture buffer").begin_capture();
                    return Err(Error::Cancelled);
                }
                finish(segment, slot);
                Ok(Vec::new())
            });
            assert!(matches!(result, Err(Error::Cancelled)));
            // One buffer was being captured into; the newest rung never is.
            let first = (stop + 1).saturating_sub(slots - 1).max(1);
            let expected: Vec<_> = (first..=stop).map(|n| n * LADDER_SEGMENT).collect();
            let kept = ladder.map_or_else(Vec::new, PrefixLadder::into_rungs);
            assert_eq!(lens(&kept), expected, "{slots} slots, cancelled in segment {stop}");
            let resumed = select_deepest(&kept, &tokens).map(|i| kept[i].tokens().len());
            assert_eq!(resumed, (stop > 0).then_some(stop * LADDER_SEGMENT));
        }
    }
}

#[test]
fn other_errors_drop_every_snapshot() {
    let tokens = prompt(60_000);
    let plan = plan_segments(8192, tokens.len(), ROWS, 4);
    for stop in 0..3 {
        let calls = Cell::new(0);
        let climb = Climb { done: rungs(&tokens, &[4096, 8192]), spare: buffers(2) };
        let (ladder, result) = climb.run(&tokens, &plan, |segment, slot| {
            if calls.replace(calls.get() + 1) == stop {
                return Err(Error::Invalid("kernel failure".into()));
            }
            finish(segment, slot);
            Ok(Vec::new())
        });
        assert!(matches!(result, Err(Error::Invalid(_))));
        assert!(ladder.is_none(), "failed in segment {stop}");
    }
}

#[test]
fn a_capture_is_published_only_after_its_segment_succeeds() {
    let tokens = prompt(9000);
    let plan = plan_segments(8192, tokens.len(), ROWS, 4);
    // The capture completes, but the tail behind it is cancelled: the session
    // never committed the tokens the capture covers.
    let climb = Climb { done: rungs(&tokens, &[4096, 8192]), spare: buffers(1) };
    let (ladder, result) = climb.run(&tokens, &plan, |segment, slot| {
        finish(segment, slot);
        Err(Error::Cancelled)
    });
    assert!(matches!(result, Err(Error::Cancelled)));
    assert_eq!(ladder_lens(ladder), [4096, 8192]);

    // A capture that never ran leaves no trace of the buffer's old snapshot.
    let climb = Climb { done: rungs(&tokens, &[4096, 8192]), spare: Vec::new() };
    let (ladder, _) = climb.run(&tokens, &plan, |_, _| Ok(Vec::new()));
    assert_eq!(ladder_lens(ladder), [8192]);
}

#[test]
fn the_newest_snapshot_is_never_a_capture_buffer() {
    let tokens = prompt(20_000);
    let plan = plan_segments(4096, tokens.len(), ROWS, 4);
    let climb = Climb { done: rungs(&tokens, &[4096]), spare: Vec::new() };
    let (ladder, result) = climb.run(&tokens, &plan, |_, slot| {
        assert!(slot.is_none(), "the only snapshot must not be overwritten");
        Ok(Vec::new())
    });
    assert!(result.is_ok());
    assert_eq!(ladder_lens(ladder), [4096]);
}

#[test]
fn shrinking_keeps_only_the_newest_snapshot() {
    let tokens = prompt(12_288);
    let mut ladder = PrefixLadder::from_rungs(rungs(&tokens, &[4096, 8192, 12_288])).expect("ladder");
    assert!(ladder.shrink());
    assert!(!ladder.shrink(), "nothing left to free");
    assert_eq!(ladder_lens(Some(ladder)), [12_288]);

    let mut climb = Climb { done: rungs(&tokens, &[4096, 8192]), spare: buffers(2) };
    assert!(climb.shrink());
    assert!(!climb.shrink(), "nothing left to free");
    assert_eq!(lens(&climb.done), [8192]);
    assert!(climb.spare.is_empty());
}

/// Needs `INKWELL_QWEN4_CTX` of at least 9216.
#[test]
#[ignore = "native CUDA parity; run on the GPU validation queue with INKWELL_MODEL set"]
fn ladder_resumes_edits_and_cancelled_prefills_bit_for_bit() {
    let dir = model_dir();
    let mut e = Engine::open(
        &ModelConfig::Qwen4(Qwen4Config::qwen4_35b_a3b()),
        dir.as_os_str(),
    )
    .expect("open Qwen4 engine");
    e.prefix_slots = 4;
    let tokens: Vec<u32> = (0..9000_u32).map(|i| 1000 + i * 7919 % 50_000).collect();

    let polls = Cell::new(0_usize);
    let (climbed, prefilled) = e
        .prefill_continuation(&tokens, &|| {
            polls.set(polls.get() + 1);
            false
        })
        .expect("laddered prefill");
    assert_eq!(prefilled, 9000);
    assert_eq!(e.prefix_checkpoint_len(), 8960);

    let mut edited = tokens.clone();
    edited[8500] = 7;
    let (resumed, prefilled) =
        e.prefill_continuation(&edited, &|| false).expect("prefill of edited history");
    assert_eq!(prefilled, 9000 - 8192, "resume from the rung before the edit");

    // Two thirds of the polls land inside the second of three segments.
    e.reset();
    let limit = polls.get() * 2 / 3;
    polls.set(0);
    let cancelled = e.prefill_continuation(&tokens, &|| {
        polls.set(polls.get() + 1);
        polls.get() > limit
    });
    assert!(matches!(cancelled, Err(Error::Cancelled)));
    assert_eq!(e.prefix_checkpoint_len(), 4096, "the finished segment survives");
    let (retried, prefilled) =
        e.prefill_continuation(&tokens, &|| false).expect("retry after cancelling");
    assert_eq!(prefilled, 9000 - 4096);

    e.reset();
    let cold = e.prefill(&tokens).expect("cold prefill");
    assert_logits_eq(&climbed, &cold, "laddered");
    assert_logits_eq(&retried, &cold, "retried after cancelling");
    e.reset();
    let cold = e.prefill(&edited).expect("cold prefill of edited history");
    assert_logits_eq(&resumed, &cold, "edited history");
}
