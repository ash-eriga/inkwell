use super::*;

#[test]
fn seeded_wave_and_rollback_keep_seat_bijection() {
    let mut seats = Seats::new(64, 8);
    let mut seed = 23_u32;
    for step in 0..200 {
        let mut needed = BTreeSet::new();
        for _ in 0..8 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            needed.insert(i32::try_from(seed >> 26).unwrap());
        }
        if step % 3 == 0 { seats.invalidate(step % 64); }
        let misses = needed.iter().filter(|&&id| seats.cell_to_slot[usize::try_from(id).unwrap()] < 0).count();
        assert_eq!(seats.plan_wave(&needed).len(), misses);
        for id in needed {
            let slot = usize::try_from(seats.cell_to_slot[usize::try_from(id).unwrap()]).unwrap();
            assert_eq!(seats.slot_owner[slot], id);
        }
        for (slot, &id) in seats.slot_owner.iter().enumerate() {
            if id < 0 {
                assert!(seats.free_list.contains(&u32::try_from(slot).unwrap()));
            } else {
                assert_eq!(seats.cell_to_slot[usize::try_from(id).unwrap()], i32::try_from(slot).unwrap());
            }
        }
        assert_eq!(seats.free_list.len(), seats.slot_owner.iter().filter(|&&id| id < 0).count());
        assert!(seats.free_list.windows(2).all(|w| w[0] > w[1]));
    }
}

#[test]
fn wave_protects_hits_and_evicts_oldest() {
    let mut s = Seats::new(10, 3);
    assert_eq!(s.plan_wave(&[0, 1, 2].into()), [(0, 0), (1, 1), (2, 2)]);
    assert_eq!(s.plan_wave(&[0].into()), [] as [(usize, i32); 0]);
    assert_eq!(s.plan_wave(&[1, 3].into()), [(3, 2)]);
    assert_eq!(s.cell_to_slot[1], 1);
    assert_eq!(s.cell_to_slot[2], -1);
}

#[test]
fn cache_off_reuploads_previous_visit_but_reuses_within_visit() {
    let mut s = Seats::new(16, 8);
    let cells = [0, 1, 2].into();
    assert_eq!(s.plan_wave(&cells).len(), 3);
    assert_eq!(s.plan_wave(&cells), [] as [(usize, i32); 0]);
    s.invalidate(0);
    assert_eq!(s.plan_wave(&cells).len(), 3);
    assert_eq!(s.plan_wave(&cells), [] as [(usize, i32); 0]);
}

#[test]
fn disjoint_five_rows_split_without_dropping_cells() {
    let rows: Vec<Vec<i32>> = (0..5).map(|r| (r * 2051..(r + 1) * 2051).collect()).collect();
    let mut start = 0;
    for expected in [2, 2, 1] {
        let (n, cells) = wave(&rows[start..], SEATS);
        assert_eq!(n, expected);
        assert_eq!(cells.len(), n * 2051);
        start += n;
    }
    assert_eq!(start, rows.len());
}

#[test]
fn full_reset_restores_identity_free_order() {
    let mut s = Seats::new(8, 4);
    assert_eq!(s.plan_sorted(4, 0..4), [(0, 0), (1, 1), (2, 2), (3, 3)]);
    assert_eq!(s.plan_sorted(1, 4..5), [(4, 0)]);
    s.invalidate(2);
    s.invalidate(0);
    assert_eq!(s.free_list, [3, 2, 1, 0]);
    assert!(s.is_identity(0, 1));
    assert_eq!(s.plan_sorted(1, 0..1), [(0, 0)]);
    assert!(s.is_identity(1, 3));
    assert_eq!(s.plan_sorted(3, 1..4), [(1, 1), (2, 2), (3, 3)]);
}

#[test]
fn partial_rollback_then_reset_restores_identity_free_order() {
    let mut s = Seats::new(8, 4);
    assert_eq!(s.plan_sorted(4, 0..4), [(0, 0), (1, 1), (2, 2), (3, 3)]);
    s.invalidate(2);
    assert_eq!(s.free_list, [3, 2]);
    assert_eq!(s.plan_sorted(1, 4..5), [(4, 2)]);
    s.invalidate(0);
    assert_eq!(s.free_list, [3, 2, 1, 0]);
    assert!(s.is_identity(0, 4));
    assert_eq!(s.plan_sorted(4, 0..4), [(0, 0), (1, 1), (2, 2), (3, 3)]);
    assert!(s.is_identity(4, 0));
}

#[test]
fn rollback_preserves_accepted_then_reset_reuploads_all() {
    for accepted in 1..=5 {
        let mut s = Seats::new(16, 8);
        let batch: BTreeSet<_> = (0..5).collect();
        assert_eq!(s.plan_wave(&batch).len(), 5);
        s.invalidate(accepted);
        for c in 0..5 {
            assert_eq!(s.cell_to_slot[c] >= 0, c < accepted);
        }
        assert_eq!(s.plan_wave(&batch).len(), 5 - accepted);
        s.invalidate(0);
        s.invalidate(0);
        assert_eq!(s.free_list.len(), 8);
        assert_eq!(s.plan_wave(&batch).len(), 5);
    }
}

#[test]
fn restore_identity_rebuilds_bijection_and_handles_overflow() {
    let mut s = Seats::new(16, 8);
    s.plan_sorted(5, [10, 11, 12, 13, 14].into_iter());
    s.restore_identity(4);
    assert!(s.is_identity(4, 4));
    assert!(s.is_identity_prefix());
    assert_eq!(s.free_list, [7, 6, 5, 4]);
    for c in 0..4 {
        assert_eq!(s.cell_to_slot[c], i32::try_from(c).unwrap());
        assert_eq!(s.slot_owner[c], i32::try_from(c).unwrap());
    }
    for c in 4..16 {
        assert_eq!(s.cell_to_slot[c], -1);
    }
    // Continuation stays on the fast identity path and eviction preserves invariants.
    assert_eq!(s.plan_sorted(4, 4..8), [(4, 4), (5, 5), (6, 6), (7, 7)]);
    assert_eq!(s.plan_sorted(1, 8..9), [(8, 0)]);
    // Empty and full boundaries.
    s.restore_identity(0);
    assert!(s.is_identity(0, 8));
    assert_eq!(s.free_list.len(), 8);
    s.restore_identity(8);
    assert!(s.is_identity(8, 0));
    assert!(s.free_list.is_empty());
    // Overflow past seat capacity falls back to invalidated (empty) seat table.
    s.restore_identity(12);
    assert_eq!(s.free_list.len(), 8);
    assert!(s.cell_to_slot.iter().all(|&v| v == -1));
}
