use super::{Scratch, k, nky_for_shape, nky_scratch_cap};

#[test]
fn nky_preserves_pascal_baseline_and_respects_scratch_caps() {
    let shapes = [
        (2048, 248_320, 1),
        (2048, 32_768, 1),
        (2048, 8192, 2),
        (2048, 4096, 2),
        (4096, 2048, 2),
        (2048, 2048, 2),
        (512, 2048, 2),
        (2048, 640, 8),
        (2048, 512, 8),
    ];
    for (k, n, expected_10) in shapes {
        assert_eq!(nky_for_shape(k, n, 10), expected_10, "k={k} n={n} sm=10");
        for sm in [28, 68, 128] {
            let got = nky_for_shape(k, n, sm);
            assert!((1..=nky_scratch_cap(n)).contains(&got), "k={k} n={n} sm={sm} got={got}");
            assert!(got <= (k / 16).max(1), "k={k} n={n} sm={sm} got={got}");
        }
    }
    assert_eq!(nky_for_shape(1024, 512, 10), 1);
    assert_eq!(nky_for_shape(1024, 512, 28), 8);
    assert_eq!(nky_for_shape(1024, 2048, 10), 1);
    assert_eq!(nky_for_shape(1024, 2048, 68), 2);
    assert_eq!(nky_for_shape(32, 512, 128), 2);
    assert_eq!(nky_for_shape(16, 512, 128), 1);
}

#[test]
fn dead_ffn_slab_is_contiguous_and_disjoint_from_attention_planes() {
let specs: Vec<_> = Scratch::tiled_specs(256).collect();
let start = specs.iter().position(|(name, _, _)| *name == "router").expect("router");
let end = specs.iter().position(|(name, _, _)| *name == "xd").expect("xd");
assert!(start < end);
let attn_planes = [
    "res", "xn", "li_rank", "li_inj", "gate", "mixed", "y",
    "qfull", "kk", "vv", "q", "gsig", "attn_out", "sel_ids",
    "attn_counts", "attn_batch", "idx", "idx_q",
    "xh", "t_wide", "t1", "t2", "t_idx", "w_q8",
];
for name in attn_planes {
    if let Some(idx) = specs.iter().position(|(n, _, _)| *n == name) {
        assert!(idx < start || idx > end, "attention plane {name} overlaps router..=xd");
    }
}
let bytes: usize = specs[start..=end].iter().fold(0usize, |acc, &(_, elems, eb)| {
    let elems = if elems == 256 * k::N_EXPERT_USE * 2 * 4 * 2048 { 256 * 9216 } else { elems };
    acc.next_multiple_of(inkwell_cuda::arena::ARENA_ALIGN) + elems * eb
});
assert!(bytes >= 64 * 1024 * k::KV_NVFP4_CELL_BYTES, "compact dead FFN slab {bytes} B must hold >= 64K cells");
}
