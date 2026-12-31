use super::*;

const ALIGN: usize = inkwell_cuda::arena::ARENA_ALIGN;

fn assert_disjoint_and_aligned(lay: &CrossTileLayout) {
    let mut regions = [
        (lay.extra_res_off, (lay.block_tiles - 1) * lay.tile_res_bytes),
        (lay.pooled_x_off, lay.pool_tiles * lay.tile_x_bytes),
        (lay.pooled_sh_y_off, lay.pool_tiles * lay.tile_x_bytes),
        (lay.pooled_inj_off, lay.pool_tiles * lay.tile_inj_bytes),
        (lay.pooled_wt_off, lay.pool_tiles * lay.tile_wt_bytes),
        (lay.pooled_dn_off, lay.pool_tiles * lay.tile_dn_bytes),
    ];
    regions.sort_by_key(|&(off, _)| off);
    let mut cursor = 0usize;
    for (off, len) in regions {
        assert_eq!(off % ALIGN, 0, "region offset {off} not aligned to {ALIGN}");
        assert!(off >= cursor, "region at {off} overlaps previous end {cursor}");
        cursor = off + len;
    }
    assert_eq!(cursor, lay.total_bytes);
}

#[test]
fn decoupled_planner_matches_baseline_blocks_with_omitted_moe_dn() {
    // Omitting unused moe_dn frees 16 MiB on top of the 119 MiB compact moe_xh
    // spare -> 135 MiB strictly inside the pre-reserved prefill storage slice.
    let spare_256 = (119 + 16) * 1024 * 1024;
    let baseline_b_256 = 1 + (119 * 1024 * 1024) / (256 * k::HC_MULT * k::N_EMBD * 4);
    assert_eq!(baseline_b_256, 15);

    for (total_tiles, want_b, want_t, want_blocks) in [
        (4usize, 4usize, 4usize, 1usize),  // 1K: 1 block, T=4
        (8, 8, 3, 1),                       // 2K: 1 block, T=3 (matches baseline 1 block!)
        (16, 10, 3, 2),                     // 4K: 2 blocks (10+6), T=3 (matches baseline 2 blocks!)
        (32, 12, 2, 3),                     // 8K: 3 blocks (12+12+8), T=2 (matches baseline 3 blocks!)
    ] {
        let lay = CrossTileLayout::plan(spare_256, ALIGN, 256, total_tiles, MAX_CROSS_TILES)
            .expect("cross-tile layout fits inside 135 MiB spare");
        assert_eq!((lay.block_tiles, lay.pool_tiles), (want_b, want_t), "tiles={total_tiles}");
        let blocks = total_tiles.div_ceil(lay.block_tiles);
        assert_eq!(blocks, want_blocks, "blocks for tiles={total_tiles}");
        assert_eq!(blocks, total_tiles.div_ceil(baseline_b_256), "must match baseline blocks");
        assert!(lay.total_bytes <= spare_256, "exceeds spare for tiles={total_tiles}");
        assert_disjoint_and_aligned(&lay);
    }

    // Even at 119 MiB spare (without omitting moe_dn), block counts stay minimal;
    // at 32 tiles both B=8 (T=3) and B=10 (T=2) take 4 blocks, so T=3 wins.
    let spare_119 = 119 * 1024 * 1024;
    for (total_tiles, want_b, want_t) in [(4usize, 4usize, 4usize), (8, 8, 3), (16, 8, 3), (32, 8, 3)] {
        let lay = CrossTileLayout::plan(spare_119, ALIGN, 256, total_tiles, MAX_CROSS_TILES)
            .expect("cross-tile layout fits inside 119 MiB spare");
        assert_eq!((lay.block_tiles, lay.pool_tiles), (want_b, want_t), "119MiB tiles={total_tiles}");
        assert!(lay.total_bytes <= spare_119);
        assert_disjoint_and_aligned(&lay);
    }

    // At rows = 128, compact + omitted moe_dn frees 59.5 + 8 = 67.5 MiB.
    let spare_128 = 67 * 1024 * 1024 + 512 * 1024;
    let lay_128_1k = CrossTileLayout::plan(spare_128, ALIGN, 128, 4, MAX_CROSS_TILES)
        .expect("rows=128 fits 4 tiles");
    assert_eq!((lay_128_1k.block_tiles, lay_128_1k.pool_tiles), (4, 4));
    assert!(lay_128_1k.total_bytes <= spare_128);
    assert_disjoint_and_aligned(&lay_128_1k);

    let lay_128_2k = CrossTileLayout::plan(spare_128, ALIGN, 128, 8, MAX_CROSS_TILES)
        .expect("rows=128 fits 8 tiles in 1 block");
    assert_eq!((lay_128_2k.block_tiles, lay_128_2k.pool_tiles), (8, 3));
    assert!(lay_128_2k.total_bytes <= spare_128);
    assert_disjoint_and_aligned(&lay_128_2k);
}

#[test]
fn balanced_groups_cover_tiles_and_avoid_single_tile_tails() {
    assert_eq!(balanced_group_ranges(0, 3), vec![]);
    assert_eq!(balanced_group_ranges(1, 3), vec![0..1]);
    assert_eq!(balanced_group_ranges(4, 4), vec![0..4]);
    assert_eq!(balanced_group_ranges(8, 3), vec![0..3, 3..6, 6..8]);
    assert_eq!(balanced_group_ranges(10, 3), vec![0..3, 3..6, 6..8, 8..10]);
    assert_eq!(balanced_group_ranges(6, 3), vec![0..3, 3..6]);
    assert_eq!(balanced_group_ranges(7, 3), vec![0..3, 3..5, 5..7]);
    assert_eq!(balanced_group_ranges(4, 3), vec![0..2, 2..4]);
    for n in 2..=32 {
        for max_t in 3..=4 {
            let ranges = balanced_group_ranges(n, max_t);
            assert_eq!(ranges.len(), n.div_ceil(max_t));
            let mut cursor = 0;
            for r in &ranges {
                assert_eq!(r.start, cursor);
                assert!((2..=max_t).contains(&r.len()), "n={n}, max_t={max_t}, r={r:?}");
                cursor = r.end;
            }
            assert_eq!(cursor, n);
        }
    }
}

#[test]
fn vram_budget_steps_down_cleanly_at_exact_boundaries() {
    let t4 = CrossTileLayout::for_bt(usize::MAX, ALIGN, 256, 4, 4).expect("t4 fits");
    let t3 = CrossTileLayout::for_bt(usize::MAX, ALIGN, 256, 3, 3).expect("t3 fits");
    let t2 = CrossTileLayout::for_bt(usize::MAX, ALIGN, 256, 2, 2).expect("t2 fits");

    assert_eq!(CrossTileLayout::plan(t4.total_bytes, ALIGN, 256, 4, 4).map(|l| (l.block_tiles, l.pool_tiles)), Some((4, 4)));
    assert_eq!(CrossTileLayout::plan(t4.total_bytes - 1, ALIGN, 256, 4, 4).map(|l| (l.block_tiles, l.pool_tiles)), Some((4, 3)));
    assert_eq!(CrossTileLayout::plan(t3.total_bytes, ALIGN, 256, 3, 4).map(|l| (l.block_tiles, l.pool_tiles)), Some((3, 3)));
    assert_eq!(CrossTileLayout::plan(t3.total_bytes - 1, ALIGN, 256, 3, 4).map(|l| (l.block_tiles, l.pool_tiles)), Some((3, 2)));
    assert_eq!(CrossTileLayout::plan(t2.total_bytes, ALIGN, 256, 2, 4).map(|l| (l.block_tiles, l.pool_tiles)), Some((2, 2)));
    assert!(CrossTileLayout::plan(t2.total_bytes - 1, ALIGN, 256, 4, 4).is_none());

    // Respects total_tiles, max_group, zero inputs, and overflow safety.
    assert!(CrossTileLayout::plan(t4.total_bytes, ALIGN, 256, 1, 4).is_none());
    assert_eq!(CrossTileLayout::plan(t4.total_bytes, ALIGN, 256, 3, 4).map(|l| (l.block_tiles, l.pool_tiles)), Some((3, 3)));
    assert_eq!(CrossTileLayout::plan(t4.total_bytes, ALIGN, 256, 8, 2).map(|l| l.pool_tiles), Some(2));
    assert!(CrossTileLayout::plan(t4.total_bytes, ALIGN, 0, 4, 4).is_none());
    assert!(CrossTileLayout::plan(t4.total_bytes, 0, 256, 4, 4).is_none());
    assert!(CrossTileLayout::plan(usize::MAX, ALIGN, usize::MAX / 4, 4, 4).is_none());
}

#[test]
fn cross_tile_rotating_kv_has_pooled_moe_dn_at_64k_desktop() {
    // At 64K desktop (256 tiles of 256 rows), cross-tile keeps omitting the
    // 16 MiB scratch moe_dn to preserve the 22-block layout; rotating KV
    // layers (active past 12,288 tokens) reuse one pooled dn tile instead.
    let spare_256 = (119 + 16) * 1024 * 1024;
    let lay = CrossTileLayout::plan(spare_256, ALIGN, 256, 256, MAX_CROSS_TILES)
        .expect("64K layout fits");
    assert_eq!((lay.block_tiles, lay.pool_tiles), (12, 2));
    assert_eq!(256usize.div_ceil(lay.block_tiles), 22);
    let needed_dn = 256 * k::N_EXPERT_USE * k::N_EMBD * 4;
    assert_eq!(lay.tile_dn_bytes, needed_dn);
    assert!(lay.pool_tiles * lay.tile_dn_bytes >= needed_dn);
    assert!(lay.pooled_dn_off + lay.tile_dn_bytes <= lay.total_bytes);
    assert!(super::super::rotate::rotate_dn_available(Some(lay.tile_dn_bytes), needed_dn));
    assert!(!super::super::rotate::rotate_dn_available(None, needed_dn));
    assert!(!super::super::rotate::rotate_dn_available(Some(needed_dn - 1), needed_dn));
}
