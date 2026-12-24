use std::collections::HashSet;

use super::fills::plan_chunks;
use super::Route;

fn route(slots: Vec<u32>, fills: Vec<(u32, u32, u32)>, inflight_slots: Vec<u32>) -> Route {
    Route {
        ids: vec![0; slots.len()],
        slots,
        fills,
        inflight_slots,
        staged: false,
        scan: false,
    }
}

fn reference_mask(route: &Route) -> Vec<bool> {
    let mut pending: HashSet<u32> = route.fills.iter().map(|&(_, _, slot)| slot).collect();
    pending.extend(route.inflight_slots.iter().copied());
    route.slots.iter().map(|slot| pending.contains(slot)).collect()
}

#[test]
fn fill_mask_matches_hash_set_reference_including_large_slots() {
    let cases = [
        route(vec![3, 5, 3, 4, 5], vec![(0, 8, 5)], vec![]),
        route(vec![], vec![], vec![]),
        route(vec![0, 1, 2, 3], vec![(0, 0, 0)], vec![2]),
        route(vec![7, 9, 7], vec![], vec![7, 9]),
        route(vec![4095, 0, 8191], vec![(0, 1, 4095)], vec![8191]),
        route(vec![8192, 0, 5], vec![(0, 1, 8192)], vec![]),
        route(vec![9999, 8192, 1], vec![(0, 1, 1)], vec![8192]),
        route(vec![42, 42], vec![(0, 2, 42)], vec![42]),
    ];
    for (index, route) in cases.iter().enumerate() {
        assert_eq!(route.fill_mask(), reference_mask(route), "case {index}");
    }
}

#[test]
fn plan_chunks_preserves_experts_and_order_like_old_slot_lookup() {
    let fills: Vec<(u32, u32, u32)> = (0..19u32)
        .map(|i| (i % 3, 100 + (i * 7) % 23, i * 2 + 1))
        .collect();
    let expected: Vec<(u32, u32)> = fills.iter().map(|&(_, expert, slot)| (expert, slot)).collect();
    for direct_count in 0..=fills.len() {
        for count in 1..=5 {
            let chunks = plan_chunks(&fills, direct_count, count);
            assert!(chunks.iter().all(|chunk| !chunk.is_empty()), "empty chunk at {direct_count}/{count}");
            assert!(chunks.len() <= count, "too many chunks at {direct_count}/{count}");
            let flattened: Vec<(u32, u32)> = chunks.iter().flatten().copied().collect();
            assert_eq!(flattened, expected, "order changed at {direct_count}/{count}");
            for &(expert, slot) in &flattened {
                let old_lookup = fills
                    .iter()
                    .find(|&&(_, _, s)| s == slot)
                    .map(|&(_, e, _)| e)
                    .expect("slot present in fills");
                assert_eq!(old_lookup, expert, "expert mismatch for slot {slot}");
            }
            if direct_count > 0 && direct_count < fills.len() && count >= 2 {
                let direct: HashSet<u32> =
                    fills[..direct_count].iter().map(|&(_, _, slot)| slot).collect();
                assert!(chunks[0].iter().all(|&(_, slot)| direct.contains(&slot)),
                    "chunk 0 must hold the direct-pinned prefix at {direct_count}/{count}");
            }
        }
    }
    assert!(plan_chunks(&[], 0, 1).is_empty());
}
