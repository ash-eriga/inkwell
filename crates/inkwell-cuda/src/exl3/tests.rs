//! CPU-only unit tests for EXL3 dense batch split-K capping and tiling invariants.

use std::collections::HashSet;

use super::{DenseGemvBatchArgs, DenseGemvProj};

/// Mirrors `inkwell_dense_sgemv_tgt` in `kernels/exl3/exl3_dense_fuse.cu`.
fn split_k_target_for_sm(sm: i32) -> i32 {
    if sm > 16 {
        (sm * 4).min(256)
    } else {
        32
    }
}

fn make_proj(tk: i32, tn: i32, tgt: i32) -> DenseGemvProj {
    let nb = (tn + 7) / 8;
    let mut nky = 1i32;
    while i64::from(nb) * i64::from(nky) < i64::from(tgt) && nky < 8 && nky * 2 <= tk {
        nky *= 2;
    }
    DenseGemvProj {
        trel: std::ptr::null(),
        xh: std::ptr::null(),
        svh: std::ptr::null(),
        y: std::ptr::null_mut(),
        t: std::ptr::null_mut(),
        ctr: std::ptr::null_mut(),
        tk,
        tn,
        ka: 4,
        halfk: 0,
        nky,
        nb,
    }
}

fn inkling_attn_projs(sm: i32) -> Vec<DenseGemvProj> {
    let tgt = split_k_target_for_sm(sm);
    // Inkling-2-Mini fused attention projections: q, k, v, r, g (k=2304 -> tk=144).
    [3072i32, 1024, 1024, 384, 3072]
        .into_iter()
        .map(|n| make_proj(144, n / 16, tgt))
        .collect()
}

fn assert_valid_batch(args: &DenseGemvBatchArgs, expected_np: usize) {
    assert_eq!(usize::try_from(args.np).expect("non-negative np"), expected_np);
    let total = usize::try_from(args.total).expect("non-negative total");
    assert!(total > 0 && total <= 512, "total={total} outside 1..=512");

    let mut expected_total = 0usize;
    let mut expected_entries = HashSet::new();
    for z in 0..expected_np {
        let pr = args.p[z];
        assert!((1..=8).contains(&pr.nky), "proj {z} invalid nky={}", pr.nky);
        assert!(pr.nb > 0, "proj {z} invalid nb={}", pr.nb);
        assert!(pr.nky <= pr.tk, "proj {z} nky={} > tk={}", pr.nky, pr.tk);

        // Verify kernel's ceiling-division tiling covers [0, tk) with no gaps or overlaps.
        let tkc = (pr.tk + pr.nky - 1) / pr.nky;
        let mut covered = 0i32;
        for ky in 0..pr.nky {
            let lo = ky * tkc;
            let hi = (lo + tkc).min(pr.tk);
            assert_eq!(lo, covered, "proj {z} tile gap/overlap at ky={ky}");
            assert!(hi > lo, "proj {z} empty k-slice at ky={ky}");
            covered = hi;
            for bx in 0..pr.nb {
                expected_entries.insert((z, ky, bx));
            }
        }
        assert_eq!(covered, pr.tk, "proj {z} did not cover full tk");
        let nb = usize::try_from(pr.nb).expect("non-negative nb");
        let nky = usize::try_from(pr.nky).expect("non-negative nky");
        expected_total += nb * nky;
    }

    assert_eq!(total, expected_total);
    let mut seen = HashSet::with_capacity(total);
    for &entry in &args.map[..total] {
        let z = usize::try_from(entry >> 20).expect("proj index fits usize");
        let ky = i32::try_from((entry >> 16) & 0xF).expect("ky fits i32");
        let bx = i32::try_from(entry & 0xFFFF).expect("bx fits i32");
        assert!(seen.insert((z, ky, bx)), "duplicate map entry ({z}, {ky}, {bx})");
        assert!(
            expected_entries.contains(&(z, ky, bx)),
            "unexpected map entry ({z}, {ky}, {bx})"
        );
    }
    assert_eq!(seen.len(), expected_entries.len());
}

#[test]
fn gtx1060_10_sm_batch_is_unchanged() {
    let projs = inkling_attn_projs(10);
    let orig_nkys: Vec<i32> = projs.iter().map(|p| p.nky).collect();
    assert_eq!(orig_nkys, vec![2, 4, 4, 8, 2]);
    let args = DenseGemvBatchArgs::build(&projs).expect("10-SM batch fits");
    assert_valid_batch(&args, 5);
    let got_nkys: Vec<i32> = args.p[..5].iter().map(|p| p.nky).collect();
    assert_eq!(got_nkys, orig_nkys);
    assert_eq!(args.total, 184);
}

#[test]
fn multi_sm_inkling_batches_fit_within_512_blocks() {
    for (arch, sms) in [("sm_75", 30), ("sm_86", 84), ("sm_89", 128)] {
        let projs = inkling_attn_projs(sms);
        let raw_total: i32 = projs.iter().map(|p| p.nb * p.nky).sum();
        assert_eq!(raw_total, 536, "{arch} ({sms} SMs) should reproduce raw 536-block overflow");

        let args = DenseGemvBatchArgs::build(&projs)
            .unwrap_or_else(|| panic!("{arch} ({sms} SMs) batch must cap split-K to fit 512 blocks"));
        assert_valid_batch(&args, 5);
        assert!(args.total <= 512, "{arch}: total={} > 512", args.total);
        // Only wk (nb=8) halves from 8 -> 4, cutting 32 blocks (536 - 32 = 504).
        let got_nkys: Vec<i32> = args.p[..5].iter().map(|p| p.nky).collect();
        assert_eq!(got_nkys, vec![8, 4, 8, 8, 8], "{arch} unexpected nky capping");
        assert_eq!(args.total, 504, "{arch} unexpected total blocks");
    }
}

#[test]
fn wider_model_halves_multiple_projections_to_fit() {
    // 5 projections with nb=80 (min_blocks=400 <= 512), tgt=256 => nky=4 (raw total=1600).
    let projs: Vec<DenseGemvProj> = (0..5).map(|_| make_proj(144, 640, 256)).collect();
    let args = DenseGemvBatchArgs::build(&projs).expect("400 base blocks should fit");
    assert_valid_batch(&args, 5);
    assert!(args.total <= 512);
    assert_eq!(args.total, 480);
}

#[test]
fn unsplit_batch_exceeding_512_blocks_returns_none() {
    // 5 projections with nb=120 => 600 base blocks even at nky=1.
    let mut projs: Vec<DenseGemvProj> = (0..5).map(|_| make_proj(144, 960, 1)).collect();
    for pr in &mut projs {
        pr.nky = 1;
    }
    assert!(DenseGemvBatchArgs::build(&projs).is_none());
}

#[test]
fn build_rejects_negative_or_oversized_nky() {
    let base = make_proj(144, 64, 32);
    for (nb, nky) in [(-1, 1), (8, -1), (8, 9)] {
        let mut bad = base;
        bad.nb = nb;
        bad.nky = nky;
        assert!(DenseGemvBatchArgs::build(&[bad]).is_none(), "nb={nb} nky={nky}");
    }
}
