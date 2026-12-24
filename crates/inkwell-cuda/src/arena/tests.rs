use super::{copy_2d_extent, PinnedRing, VramArena};

#[test]
fn copy_2d_extent_checks_pitch_and_row_bounds() {
    assert!(copy_2d_extent(8, 4, 2, 12).is_ok());
    assert!(copy_2d_extent(8, 4, 2, 11).is_err());
    assert!(copy_2d_extent(4, 4, 1, 4).is_ok());
    assert!(copy_2d_extent(3, 4, 1, 4).is_err());
    assert!(copy_2d_extent(usize::MAX, 4, 2, 8).is_err());
    // draft_batch.rs geometry: width rows into a compact plane from a 4x-strided plane.
    assert!(copy_2d_extent(2048, 2048, 4, 4 * 2048).is_ok());
    assert!(copy_2d_extent(8192, 2048, 4, 4 * 8192).is_ok());
    assert!(copy_2d_extent(4, 4, 0, 0).is_ok());
    assert!(copy_2d_extent(0, 0, 3, 0).is_ok());
    assert!(copy_2d_extent(4, 0, 3, 0).is_ok());
}


#[test]
fn pinned_ring_reset_guard_drains_or_fences_before_rewinding() {
    let mut ring = PinnedRing::new(64 * 1024, 16 * 1024).expect("ring");
    ring.cur = 1;
    ring.off = 64;
    ring.reset();
    assert_eq!((ring.cur, ring.off), (0, 0), "clean ring rewinds");
    ring.cur = 1;
    ring.off = 64;
    ring.mark_h2d();
    ring.reset();
    assert_eq!((ring.cur, ring.off), (1, 64), "unguarded dirty ring fails closed");
    assert!(ring.h2d_dirty);
    ring.h2d_guard = Some(0x10);
    ring.note_synced_raw(0x11);
    assert!(ring.h2d_dirty, "unrelated stream sync leaves the guard dirty");
    ring.note_synced_raw(0x10);
    assert!(!ring.h2d_dirty);
    ring.reset();
    assert_eq!((ring.cur, ring.off), (0, 0));
    ring.cur = 1;
    ring.off = 64;
    ring.mark_h2d();
    ring.mark_fenced();
    assert!(ring.h2d_dirty && ring.h2d_fenced);
    ring.reset();
    assert_eq!((ring.cur, ring.off), (0, 0));
    assert!(!ring.h2d_dirty && !ring.h2d_fenced);
    ring.mark_h2d();
    ring.mark_fenced();
    ring.mark_h2d();
    assert!(ring.h2d_dirty && !ring.h2d_fenced, "copy after fence is uncovered");
}

#[test]
fn pinned_ring_reset_bounds_growth_and_reuses_chunks() {
    let _gpu = crate::GpuContext::open(0).expect("native CUDA test");
    let cap = 64 * 1024;
    let mut ring = PinnedRing::new(cap, 16 * 1024).expect("ring");
    let mut baseline = None;
    for _ in 0..64 {
        let small = ring.alloc(1024).expect("small");
        let large = ring.alloc(20 * 1024).expect("large");
        let block = ring.alloc(4 * 1024).expect("block");
        assert_eq!(small.len(), 1024);
        assert_eq!(large.len(), 20 * 1024);
        assert_eq!(block.len(), 4 * 1024);
        let pinned = ring.pinned_bytes();
        assert!(pinned <= cap);
        if let Some(before) = baseline {
            assert_eq!(pinned, before, "reset cycles must reuse pinned chunks");
        } else {
            baseline = Some(pinned);
        }
        assert!(ring.alloc(cap + 1).is_err());
        drop((small, large, block));
        ring.reset();
        assert_eq!(ring.pinned_bytes(), pinned);
    }
    let kept = ring.alloc(1024).expect("kept block");
    drop(ring);
    assert_eq!(kept.len(), 1024);
    assert_eq!(*kept.as_slice().first().expect("nonempty"), 0);
}

#[test]
fn vram_arena_reset_reuses_capacity_across_cycles() {
    let _gpu = crate::GpuContext::open(0).expect("native CUDA test");
    let cap = 1 << 20;
    let mut arena = VramArena::with_capacity(0, cap).expect("arena");
    for _ in 0..64 {
        let first = arena.alloc(4096).expect("first");
        let second = arena.alloc(8192).expect("second");
        assert_eq!(first.len(), 4096);
        assert_eq!(second.len(), 8192);
        assert!(arena.used() >= 4096 + 8192);
        assert!(arena.alloc(cap).is_err());
        arena.reset();
        assert_eq!(arena.used(), 0);
        assert_eq!(arena.free(), cap);
    }
    drop(arena);
}
