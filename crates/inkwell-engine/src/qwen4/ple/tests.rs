use std::collections::BTreeSet;

use super::advice::{coalesce, page_span, retention, Retention, Span, KEEP_HEADROOM, PAGE};
use super::ROW_BYTES;

const GIB: usize = 1 << 30;

/// Coalesced spans of rows at `offsets` in one tensor.
fn spans(phase: usize, limit: usize, offsets: &[usize]) -> Vec<Span> {
    coalesce(
        offsets
            .iter()
            .filter_map(|&at| page_span(phase, limit, at, ROW_BYTES))
            .map(|(start, end)| (0, start, end))
            .collect(),
    )
}

#[test]
fn no_rows_need_no_advice() {
    assert!(coalesce(Vec::new()).is_empty());
    assert!(spans(0, GIB, &[]).is_empty());
}

#[test]
fn rows_in_one_page_share_one_span() {
    assert_eq!(spans(0, GIB, &[100]), [(0, 0, PAGE)]);
    assert_eq!(spans(0, GIB, &[4000, 0, 132, 66, 66]), [(0, 0, PAGE)]);
}

#[test]
fn unsorted_adjacent_and_overlapping_pages_merge() {
    assert_eq!(spans(0, GIB, &[2 * PAGE, 0, PAGE]), [(0, 0, 3 * PAGE)]);
    // The row at 4090 straddles the first two pages.
    assert_eq!(spans(0, GIB, &[PAGE + 200, 4090, 10]), [(0, 0, 2 * PAGE)]);
    // A long span is not shortened by one it contains.
    assert_eq!(coalesce(vec![(0, PAGE, 2 * PAGE), (0, 0, 4 * PAGE)]), [(0, 0, 4 * PAGE)]);
}

#[test]
fn disjoint_pages_and_tensors_stay_apart() {
    assert_eq!(
        spans(0, GIB, &[5 * PAGE + 10, 0, 3 * PAGE]),
        [(0, 0, PAGE), (0, 3 * PAGE, 4 * PAGE), (0, 5 * PAGE, 6 * PAGE)]
    );
    assert_eq!(
        coalesce(vec![(1, PAGE, 2 * PAGE), (0, PAGE, 2 * PAGE), (0, 0, PAGE)]),
        [(0, 0, 2 * PAGE), (1, PAGE, 2 * PAGE)]
    );
}

#[test]
fn spans_follow_file_pages_when_the_tensor_starts_mid_page() {
    let phase = PAGE - 56;
    // Tensor byte 56 opens the second file page.
    assert_eq!(page_span(phase, GIB, 0, 56), Some((0, 56)));
    assert_eq!(page_span(phase, GIB, 0, ROW_BYTES), Some((0, 56 + PAGE)));
    assert_eq!(page_span(phase, GIB, 56, ROW_BYTES), Some((56, 56 + PAGE)));
}

#[test]
fn spans_clamp_to_the_tensor_and_never_overflow() {
    assert_eq!(page_span(0, 5000, 4990, ROW_BYTES), Some((PAGE, 5000)));
    assert_eq!(page_span(0, 5000, 5000, ROW_BYTES), None);
    assert_eq!(page_span(0, 5000, usize::MAX, ROW_BYTES), None);
    assert_eq!(page_span(0, 5000, 0, 0), None);
    assert_eq!(page_span(0, 0, 0, ROW_BYTES), None);
    assert_eq!(page_span(100, usize::MAX, usize::MAX - 10, ROW_BYTES), None);
    assert_eq!(page_span(0, usize::MAX, usize::MAX - 10, ROW_BYTES), None);
}

#[test]
fn spans_cover_exactly_the_touched_pages() {
    let limit = 200 * PAGE + 123;
    let mut seed = 1_usize;
    for phase in [0, 8, 1234, PAGE - 2] {
        let offsets: Vec<usize> = (0..80)
            .map(|_| {
                seed = (seed * 1_103_515 + 12_345) % (1 << 31);
                seed % (limit / ROW_BYTES) * ROW_BYTES
            })
            .collect();
        let touched: BTreeSet<usize> = offsets
            .iter()
            .flat_map(|at| (phase + at) / PAGE..=(phase + at + ROW_BYTES - 1) / PAGE)
            .collect();
        let merged = spans(phase, limit, &offsets);
        let covered: Vec<usize> = merged
            .iter()
            .flat_map(|&(_, start, end)| (phase + start) / PAGE..=(phase + end - 1) / PAGE)
            .collect();
        assert_eq!(covered, touched.iter().copied().collect::<Vec<_>>(), "phase {phase}");
        let runs = touched.iter().filter(|&&p| p == 0 || !touched.contains(&(p - 1))).count();
        assert_eq!(merged.len(), runs, "phase {phase}");
    }
}

#[test]
fn pages_are_kept_only_with_headroom_above_the_reserve() {
    let reserve = 3 * GIB;
    // 16 GiB desktop with the expert cache resident.
    assert_eq!(retention(4 * GIB + GIB / 2, reserve), Retention::Drop);
    // 32 GiB desktop.
    assert_eq!(retention(18 * GIB, reserve), Retention::Keep);
    // The boundary is inclusive.
    assert_eq!(retention(reserve + KEEP_HEADROOM, reserve), Retention::Keep);
    assert_eq!(retention(reserve + KEEP_HEADROOM - 1, reserve), Retention::Drop);
    // Below the reserve, or with `MemAvailable` unreadable.
    assert_eq!(retention(reserve - 1, reserve), Retention::Drop);
    assert_eq!(retention(0, 0), Retention::Drop);
    assert_eq!(retention(18 * GIB, usize::MAX), Retention::Drop);
}
