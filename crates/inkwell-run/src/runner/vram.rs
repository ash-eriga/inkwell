//! Device-VRAM budgeting: expert placement, dynamic cache sizing, static cache tables.

/// Threshold separating the tuned 6 GiB (GTX 1060) placement/cache profile
/// from dynamic multi-GPU scaling (8 GiB, 12 GiB, 16 GiB P100, 24 GiB+).
pub(super) const VRAM_6GB_PROFILE_MAX_BYTES: usize = 6_700usize << 20;

/// Compute dynamic per-layer MoE VRAM placement for GPUs above the 6 GiB profile.
/// Returns `(plan[24], expert_budget_bytes, cache_reserve_bytes)`.
/// When all 24 layers fit with headroom (`post_loop_need`), every layer is
/// placed `on_dev` with zero cache reserve and zero pinned expert RAM.
pub(super) fn plan_dynamic_expert_placement(
    totals: &[usize; 24],
    free_now: usize,
    remaining_attn_exl3: usize,
    kv_est_bytes: usize,
) -> (Vec<bool>, usize, usize) {
    let all_experts: usize = totals.iter().sum();
    // Reserve headroom for staging, CUDA-graph capture, prefill arena, and desktop slack.
    let runtime_headroom: usize = 512usize << 20;
    let post_loop_need = remaining_attn_exl3
        .saturating_add(kv_est_bytes)
        .saturating_add(runtime_headroom);
    if free_now > all_experts.saturating_add(post_loop_need) {
        return (vec![true; 24], all_experts, 0);
    }

    // Partial fit (e.g. 8 GiB / 10 GiB GPU, or 12 GiB at very long context):
    // keep a slice of free VRAM for the kslot expert cache on streamed layers,
    // and greedily place the highest visits/byte layers (loop layers 6..18 run
    // 3 passes/token) into VRAM.
    let avail = free_now.saturating_sub(post_loop_need);
    let cache_reserve = (avail / 5).clamp(256usize << 20, 1024usize << 20).min(avail);
    let expert_bud = avail.saturating_sub(cache_reserve);
    let mut ord: Vec<usize> = (0..24).collect();
    ord.sort_by(|&a, &b| {
        let va = if (6..18).contains(&a) { 3usize } else { 1 };
        let vb = if (6..18).contains(&b) { 3usize } else { 1 };
        (vb * totals[a]).cmp(&(va * totals[b])).then_with(|| a.cmp(&b))
    });
    let mut plan = vec![false; 24];
    let mut used = 0usize;
    for &il in &ord {
        if used.saturating_add(totals[il]) <= expert_bud {
            plan[il] = true;
            used += totals[il];
        }
    }
    (plan, expert_bud, cache_reserve)
}

/// Distribute `budget_mib` across streamed (`!on_dev`) layers weighted by
/// per-token visits (3x for loop layers 6..18, 1x for outer layers), aligned to
/// 4 MiB granules and capped at each layer's usable kslot limit (`kmax <= 64`).
pub(super) fn plan_dynamic_cache_mb(
    on_dev: &[bool; 24],
    totals: &[usize; 24],
    max_slots: &[usize; 24],
    budget_mib: usize,
) -> (usize, [usize; 24]) {
    let mut out = [0usize; 24];
    if budget_mib < 16 {
        return (0, out);
    }
    let mut caps = [0usize; 24];
    let mut weights = [0usize; 24];
    let mut total_w = 0usize;
    for il in 0..24 {
        if on_dev[il] || max_slots[il] == 0 {
            continue;
        }
        // kslot claimed mask is u64 (at most 64 resident experts per layer).
        let max_kslot_bytes = 64usize.saturating_mul(3).saturating_mul(max_slots[il]);
        let cap_mib = (totals[il].min(max_kslot_bytes) >> 20) & !3usize;
        if cap_mib == 0 {
            continue;
        }
        caps[il] = cap_mib;
        weights[il] = if (6..18).contains(&il) { 3 } else { 1 };
        total_w += weights[il];
    }
    if total_w == 0 {
        return (0, out);
    }
    // Proportional pass in 4 MiB steps, followed by greedy top-up for leftover budget.
    let mut rem = budget_mib & !3usize;
    for il in 0..24 {
        if weights[il] == 0 {
            continue;
        }
        let share = ((budget_mib * weights[il]) / total_w) & !3usize;
        let alloc = share.min(caps[il]).min(rem);
        out[il] = alloc;
        rem = rem.saturating_sub(alloc);
    }
    // Distribute any remaining 4 MiB blocks to highest-weight layers below cap.
    let mut order: Vec<usize> = (0..24).filter(|&il| weights[il] > 0).collect();
    order.sort_by(|&a, &b| weights[b].cmp(&weights[a]).then_with(|| a.cmp(&b)));
    let mut progress = true;
    while rem >= 4 && progress {
        progress = false;
        for &il in &order {
            if rem < 4 {
                break;
            }
            if out[il] + 4 <= caps[il] {
                out[il] += 4;
                rem -= 4;
                progress = true;
            }
        }
    }
    let sum: usize = out.iter().sum();
    (sum, out)
}

/// Process device-memory estimate. NVML is exact; the fallback uses the
/// cudaMemGetInfo baseline captured just after context creation plus a
/// conservative fixed estimate for the context/ggml runtime itself.
pub(super) fn process_vram_bytes(baseline_free: usize) -> (usize, &'static str) {
    if let Some(b) = inkwell_cuda::process_memory_bytes() {
        return (b, "nvml");
    }
    let base: usize = std::env::var("INKWELL_VRAM_BASELINE_MB").ok()
        .and_then(|v| v.parse().ok()).unwrap_or(300) << 20;
    let (free_now, _) = inkwell_cuda::mem_info();
    (base + baseline_free.saturating_sub(free_now), "meminfo-baseline")
}


#[cfg(test)]
mod vram_plan_tests {
    use super::{plan_dynamic_cache_mb, plan_dynamic_expert_placement};

    #[test]
    pub(super) fn p100_16gb_places_all_24_layers_on_dev() {
        let totals = [300usize << 20; 24]; // 7.2 GiB total experts
        let (plan, bud, cache_res) = plan_dynamic_expert_placement(
            &totals,
            15_200usize << 20, // ~15.2 GiB free on P100 16 GB after dense/unembed
            700usize << 20,    // remaining attention EXL3
            200usize << 20,    // KV + conv at 4K ctx
        );
        assert!(plan.iter().all(|&x| x), "expected all 24 layers on_dev on 16 GB P100");
        assert_eq!(bud, 24 * (300usize << 20));
        assert_eq!(cache_res, 0);
    }

    #[test]
    pub(super) fn gpu_12gb_places_all_24_layers_at_standard_ctx() {
        let totals = [300usize << 20; 24]; // 7.2 GiB total experts
        let (plan, _, cache_res) = plan_dynamic_expert_placement(
            &totals,
            11_200usize << 20, // ~11.2 GiB free on 12 GB card
            700usize << 20,
            200usize << 20,
        );
        assert!(plan.iter().all(|&x| x), "expected all 24 layers on_dev on 12 GB GPU");
        assert_eq!(cache_res, 0);
    }

    #[test]
    pub(super) fn gpu_8gb_prioritizes_loop_layers_and_reserves_cache() {
        let totals = [300usize << 20; 24];
        let (plan, _, cache_res) = plan_dynamic_expert_placement(
            &totals,
            7_400usize << 20, // ~7.4 GiB free on 8 GB card
            700usize << 20,
            200usize << 20,
        );
        let on_cnt = plan.iter().filter(|&&x| x).count();
        assert!(on_cnt >= 14 && on_cnt < 24, "expected partial placement on 8 GB GPU, got {on_cnt}");
        // All 12 loop layers (6..18) run 3x/token and must be prioritized first.
        for il in 6..18 {
            assert!(plan[il], "loop layer {il} should be prioritized on_dev on 8 GB GPU");
        }
        assert!(cache_res >= (256usize << 20), "expected cache reserve >= 256 MiB");
    }

    #[test]
    pub(super) fn dynamic_cache_distributes_by_visit_weight_and_respects_caps() {
        let mut on_dev = [true; 24];
        on_dev[0] = false;
        on_dev[9] = false;  // loop layer (3x weight)
        on_dev[15] = false; // loop layer (3x weight)
        on_dev[23] = false;
        let totals = [300usize << 20; 24];
        let max_slots = [1usize << 20; 24]; // 64*3*1MiB = 192 MiB cap per layer
        let (sum, tbl) = plan_dynamic_cache_mb(&on_dev, &totals, &max_slots, 400);
        assert!(sum <= 400 && sum >= 380, "unexpected sum {sum}");
        assert_eq!(tbl[6], 0, "on_dev layer should get 0 cache");
        assert!(tbl[9] > tbl[0], "loop layer L9 should get more cache than outer L0: {tbl:?}");
        assert!(tbl[15] > tbl[23], "loop layer L15 should get more cache than outer L23: {tbl:?}");
        for il in 0..24 {
            assert_eq!(tbl[il] % 4, 0, "granule alignment");
            assert!(tbl[il] <= 192, "kslot u64 cap");
        }
    }
}

// Per-layer arena MiB, measured by replaying the real routing
// trace through the kslot policy (opt/ledger.md). Loop layers
// L16/L17 hold ~half the miss bytes at uniform sizing.
// INKWELL_NO_CACHEL=1 restores uniform ck*3*max_slot;
// INKWELL_CACHE_MB_L="16:150,17:200" overrides per layer.
pub(super) static CACHEL_MB: [usize; 24] = [
    56, 56, 56, 48, 56, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    156, 156, 48, 44, 48, 52, 48, 52];
pub(super) static T192: [usize; 24] = [
    0, 4, 0, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    56, 12, 24, 24, 24, 20, 12, 8];
pub(super) static T256: [usize; 24] = [
    0, 4, 0, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    72, 48, 24, 24, 24, 28, 12, 12];
pub(super) static T300: [usize; 24] = [
    0, 8, 0, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    72, 88, 24, 24, 24, 28, 12, 12];
pub(super) static T384: [usize; 24] = [
    0, 8, 0, 8, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    72, 88, 24, 24, 28, 40, 32, 40];
pub(super) static T600: [usize; 24] = [
    8, 48, 40, 8, 32, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    108, 120, 32, 36, 32, 40, 44, 40];
pub(super) static T940: [usize; 24] = [
    72, 68, 56, 40, 68, 76, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    136, 120, 52, 36, 52, 52, 48, 64];
pub(super) static T1200: [usize; 24] = [
    100, 80, 68, 80, 84, 96, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    156, 164, 52, 48, 64, 68, 64, 76];
pub(super) static T1400: [usize; 24] = [
    104, 100, 84, 100, 108, 108, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    176, 164, 68, 80, 80, 72, 68, 80];
// Joint-placement-aware tables for resident set
// [3,6,7,8,10,11,12,14,16,17], replayed through the exact kslot
// policy. They are one nested greedy allocation ladder truncated at
// each size, so every layer's bytes are monotonic in the budget and
// streamed loop layers L9/L13/L15 are never starved.
pub(super) static T192J: [usize; 24] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 36, 0, 0, 0, 48, 0, 48,
    0, 0, 12, 12, 12, 8, 12, 4];
pub(super) static T256J: [usize; 24] = [
    0, 0, 0, 0, 4, 0, 0, 0, 0, 48, 0, 0, 0, 52, 0, 72,
    0, 0, 12, 24, 16, 8, 12, 8];
pub(super) static T300J: [usize; 24] = [
    0, 4, 0, 0, 4, 0, 0, 0, 0, 48, 0, 0, 0, 56, 0, 72,
    0, 0, 24, 24, 24, 24, 12, 8];
pub(super) static T384J: [usize; 24] = [
    0, 8, 0, 0, 8, 12, 0, 0, 0, 48, 0, 0, 0, 56, 0, 72,
    0, 0, 24, 24, 24, 36, 32, 40];
pub(super) static T400J: [usize; 24] = [
    0, 8, 0, 0, 8, 12, 0, 0, 0, 48, 0, 0, 0, 56, 0, 80,
    0, 0, 24, 24, 28, 40, 32, 40];
pub(super) static T432J: [usize; 24] = [
    0, 8, 32, 0, 8, 12, 0, 0, 0, 48, 0, 0, 0, 56, 0, 80,
    0, 0, 24, 24, 28, 40, 32, 40];
pub(super) static T464J: [usize; 24] = [
    8, 8, 32, 0, 28, 12, 0, 0, 0, 48, 0, 0, 0, 56, 0, 80,
    0, 0, 24, 24, 32, 40, 32, 40];
pub(super) static T512J: [usize; 24] = [
    8, 32, 40, 0, 32, 12, 0, 0, 0, 48, 0, 0, 0, 56, 0, 80,
    0, 0, 24, 36, 32, 40, 32, 40];
pub(super) static T532J: [usize; 24] = [
    8, 48, 40, 0, 32, 12, 0, 0, 0, 48, 0, 0, 0, 56, 0, 80,
    0, 0, 24, 36, 32, 40, 36, 40];
// Real-text 64K routing replay, exact per-layer knapsack over the
// kslot policy (opt/kvq64/front4b/kslot_dp_alloc.py). Unlike the
// 68-token ctx512 greedy table, every small arena holds at least
// one full 8-expert visit and loop layer L9 is weighted correctly.
pub(super) static T568J: [usize; 24] = [
    36, 24, 20, 0, 24, 40, 0, 0, 0, 112, 0, 0, 0, 80, 0, 72,
    0, 0, 28, 24, 20, 36, 28, 24];
pub(super) static T600J: [usize; 24] = [
    8, 48, 40, 0, 32, 12, 0, 0, 0, 64, 0, 0, 0, 72, 0, 100,
    0, 0, 32, 36, 32, 40, 44, 40];
pub(super) static T768J: [usize; 24] = [
    64, 64, 40, 0, 36, 60, 0, 0, 0, 64, 0, 0, 0, 84, 0, 100,
    0, 0, 44, 36, 36, 40, 48, 52];
pub(super) static T940J: [usize; 24] = [
    72, 68, 64, 0, 68, 76, 0, 0, 0, 88, 0, 0, 0, 100, 0, 100,
    0, 0, 52, 36, 52, 52, 48, 64];
pub(super) static T1024J: [usize; 24] = [
    76, 76, 68, 0, 68, 88, 0, 0, 0, 104, 0, 0, 0, 100, 0, 100,
    0, 0, 52, 44, 52, 64, 64, 68];
pub(super) static T1164J: [usize; 24] = [
    100, 88, 68, 0, 84, 96, 0, 0, 0, 112, 0, 0, 0, 108, 0, 128,
    0, 0, 52, 48, 64, 72, 68, 76];
pub(super) static T1200J: [usize; 24] = [
    104, 96, 68, 0, 84, 96, 0, 0, 0, 112, 0, 0, 0, 112, 0, 128,
    0, 0, 64, 48, 72, 72, 68, 76];
pub(super) static T1216J: [usize; 24] = [
    100, 88, 80, 0, 92, 104, 0, 0, 0, 112, 0, 0, 0, 104, 0, 128,
    0, 0, 64, 64, 64, 72, 68, 76];
pub(super) static T1232J: [usize; 24] = [
    104, 96, 84, 0, 84, 100, 0, 0, 0, 112, 0, 0, 0, 124, 0, 128,
    0, 0, 64, 48, 72, 72, 68, 76];
pub(super) static T1264J: [usize; 24] = [
    104, 100, 84, 0, 92, 108, 0, 0, 0, 112, 0, 0, 0, 124, 0, 128,
    0, 0, 68, 48, 80, 72, 68, 76];

/// 68-token greedy ladders, `(total MiB, per-layer MiB)`, for non-joint
/// placement. Every table is truncated at `total`, so the largest one that
/// fits the budget is the allocation.
pub(super) static GREEDY_TABLES: [(usize, &[usize; 24]); 8] = [
    (192, &T192), (256, &T256), (300, &T300), (384, &T384),
    (600, &T600), (940, &T940), (1200, &T1200), (1392, &T1400),
];

/// Real-text 64K routing replay ladders (exact per-layer knapsack over the
/// kslot policy) for a joint-placement resident set.
pub(super) static JOINT_TABLES: [(usize, &[usize; 24]); 19] = [
    (192, &T192J), (256, &T256J), (300, &T300J), (384, &T384J),
    (400, &T400J), (432, &T432J), (464, &T464J), (512, &T512J),
    (532, &T532J), (568, &T568J), (600, &T600J), (768, &T768J), (940, &T940J),
    (1024, &T1024J), (1164, &T1164J), (1200, &T1200J), (1216, &T1216J),
    (1232, &T1232J), (1264, &T1264J),
];

/// All-zero layer table, the answer when even the smallest ladder overflows.
pub(super) static EMPTY_TABLE: [usize; 24] = [0; 24];

/// Largest ladder entry whose total fits `budget_mib`; the empty table when
/// none does. Both ladders are cumulative greedy allocations, so the biggest
/// fitting entry is also the best one.
pub(super) fn pick_cache_table(
    tables: &'static [(usize, &'static [usize; 24])],
    budget_mib: usize,
) -> (usize, &'static [usize; 24]) {
    let mut chosen = (0usize, &EMPTY_TABLE);
    for &(total, candidate) in tables {
        if total <= budget_mib {
            chosen = (total, candidate);
        }
    }
    chosen
}

#[cfg(test)]
mod cache_table_tests {
    use super::{pick_cache_table, CACHEL_MB, GREEDY_TABLES, JOINT_TABLES};

    /// The ladder is cumulative and truncated at each total, so the answer is
    /// the biggest entry whose total fits the budget.
    #[test]
    fn pick_cache_table_returns_the_largest_fitting_entry() {
        let (total, table) = pick_cache_table(&GREEDY_TABLES, 200);
        assert_eq!(total, 192, "200 MiB buys the 192 MiB ladder");
        assert_eq!(table, &super::T192);
        let (total, _) = pick_cache_table(&JOINT_TABLES, 4000);
        assert_eq!(total, 1264, "capped at the largest joint ladder");
    }

    /// A budget below the smallest ladder keeps every layer off the cache
    /// instead of handing out an allocation it cannot afford.
    #[test]
    fn pick_cache_table_falls_back_to_zero() {
        let (total, table) = pick_cache_table(&GREEDY_TABLES, 191);
        assert_eq!(total, 0);
        assert_eq!(table, &super::EMPTY_TABLE);
        assert_eq!(table.iter().sum::<usize>(), 0);
    }

    /// Every ladder entry sums to its advertised total (the loader prints that
    /// total as the cache footprint).
    #[test]
    fn every_ladder_entry_sums_to_its_total() {
        for &(total, table) in GREEDY_TABLES.iter().chain(JOINT_TABLES.iter()) {
            assert_eq!(table.iter().sum::<usize>(), total, "ladder entry {total} MiB");
        }
        assert_eq!(CACHEL_MB.len(), 24, "one entry per physical layer");
    }
}
