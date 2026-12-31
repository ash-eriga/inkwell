//! 2-tier (small/large) per-layer size-class slot layout for `ExpertPool`.

use super::weights::ExpertGeom;

/// Per-layer 2-tier slot counts, strides, region bases, and total cache bytes.
pub(super) struct TierPlan {
    pub(super) bases: Vec<u32>,
    pub(super) nsl: Vec<usize>,
    pub(super) nsl_s: Vec<usize>,
    pub(super) strides: Vec<usize>,
    pub(super) small_strides: Vec<usize>,
    pub(super) cache_bytes: usize,
}

/// Exclusive prefix sums of `v` (region base slot ids; totals stay <= 3072,
/// far below u32 wrap).
#[expect(clippy::cast_possible_truncation, reason = "slot totals <= 3072")]
pub(super) fn prefix_sums(v: &[usize]) -> Vec<u32> {
    let mut out = Vec::with_capacity(v.len());
    let mut acc = 0u32;
    for &x in v {
        out.push(acc);
        acc += x as u32;
    }
    out
}

/// Partition each layer's 128 experts into small/large size classes and
/// allocate VRAM slots with 5:2 core-loop weighting inside `budget`.
#[expect(clippy::too_many_lines, reason = "single self-contained 2-tier partitioning and budget solver")]
pub(super) fn plan_tiered_pool(
    geom: &[Box<[ExpertGeom]>],
    layer_bytes: &[usize],
    layer_used: &[usize],
    budget: usize,
) -> TierPlan {
    let n_layers = geom.len();
    let strides: Vec<usize> = layer_bytes
        .iter()
        .map(|b| b.div_ceil(256) * 256)
        .collect();
    // 2-tier size classes per layer: partition each layer's 128 experts into
    // small (<= small_stride) and large (> small_stride) slots so outlier
    // 3.5-4.0 MB experts do not pad every 1.6-2.5 MB slot in the same layer.
    let mut small_strides = strides.clone();
    let mut n_small_exp = vec![128usize; n_layers];
    let mut n_large_exp = vec![0usize; n_layers];
    for l in 0..n_layers {
        let large_s = strides[l];
        let mut sizes: Vec<usize> = geom[l]
            .iter()
            .map(|g| g.bytes.next_multiple_of(256))
            .collect();
        sizes.sort_unstable();
        let mut best_cost = 128 * large_s;
        let mut best_s = large_s;
        let mut best_ns = 128usize;
        for (idx, &s) in sizes.iter().enumerate() {
            if s >= large_s {
                break;
            }
            if idx + 1 < sizes.len() && sizes[idx + 1] == s {
                continue;
            }
            let ns = idx + 1;
            let nl = 128 - ns;
            let cost = ns * s + nl * large_s;
            if cost < best_cost {
                best_cost = cost;
                best_s = s;
                best_ns = ns;
            }
        }
        if best_ns < 128 && best_cost * 20 < 128 * large_s * 19 {
            small_strides[l] = best_s;
            n_small_exp[l] = best_ns;
            n_large_exp[l] = 128 - best_ns;
        }
    }
    // Core loop layers (6..18) are visited 3x per token (75% of all MoE
    // visits), while edge layers (0..6, 18..24) are visited 1x. Weight slot
    // allocation 5:2 (~2.5x) so core layers hold ~45% more experts in VRAM.
    let layer_weight = |l: usize| -> usize {
        if (6..18).contains(&l) { 5 } else { 2 }
    };
    let weighted_used: Vec<usize> = (0..n_layers)
        .map(|l| layer_used[l].saturating_mul(layer_weight(l)))
        .collect();
    let used_total: usize = weighted_used.iter().sum::<usize>().max(1);
    let eff_avg = (0..n_layers)
        .map(|l| (n_small_exp[l] * small_strides[l] + n_large_exp[l] * strides[l]) / 128)
        .sum::<usize>()
        / n_layers.max(1);
    let t_slots = budget / eff_avg.max(1);
    let mut nsl_s = vec![0usize; n_layers];
    let mut nsl_l = vec![0usize; n_layers];
    for l in 0..n_layers {
        let tot = ((t_slots * weighted_used[l]) / used_total).clamp(8, 128);
        if n_large_exp[l] == 0 {
            nsl_s[l] = tot;
        } else {
            let min_l = n_large_exp[l].min(4);
            let nl = ((tot * n_large_exp[l] + 64) / 128)
                .clamp(min_l, n_large_exp[l])
                .min(tot);
            let ns = (tot - nl).min(n_small_exp[l]);
            let nl = (tot - ns).min(n_large_exp[l]);
            nsl_s[l] = ns;
            nsl_l[l] = nl;
        }
    }
    let tier_bytes = |ns: &[usize], nl: &[usize]| -> usize {
        (0..n_layers)
            .map(|l| ns[l] * small_strides[l] + nl[l] * strides[l])
            .sum()
    };
    // Trim to fit budget and the 3072-slot ceiling.
    loop {
        let total: usize = (0..n_layers).map(|l| nsl_s[l] + nsl_l[l]).sum();
        let bytes = tier_bytes(&nsl_s, &nsl_l);
        if (total <= 3072 && bytes <= budget)
            || (0..n_layers).all(|l| nsl_s[l] + nsl_l[l] <= 8)
        {
            break;
        }
        let worst = (0..n_layers)
            .filter(|&l| nsl_s[l] + nsl_l[l] > 8)
            .max_by_key(|&l| (nsl_s[l] * small_strides[l] + nsl_l[l] * strides[l]) / layer_weight(l))
            .unwrap_or(0);
        let min_l = n_large_exp[worst].min(4);
        if nsl_l[worst] > min_l
            && nsl_l[worst] * n_small_exp[worst] > nsl_s[worst] * n_large_exp[worst]
        {
            nsl_l[worst] -= 1;
        } else if nsl_s[worst] > 1 {
            nsl_s[worst] -= 1;
        } else if nsl_l[worst] > 0 {
            nsl_l[worst] -= 1;
        }
    }
    // Greedily fill any leftover budget while respecting 5:2 weighting.
    loop {
        let total: usize = (0..n_layers).map(|l| nsl_s[l] + nsl_l[l]).sum();
        let bytes = tier_bytes(&nsl_s, &nsl_l);
        if total >= 3072 || bytes >= budget {
            break;
        }
        let rem = budget - bytes;
        let mut best: Option<(usize, bool, usize)> = None;
        for l in 0..n_layers {
            let can_s = nsl_s[l] < n_small_exp[l] && small_strides[l] <= rem;
            let can_l = nsl_l[l] < n_large_exp[l] && strides[l] <= rem;
            if !can_s && !can_l {
                continue;
            }
            let add_large = match (can_s, can_l) {
                (true, true) => nsl_l[l] * n_small_exp[l] < nsl_s[l] * n_large_exp[l],
                (false, true) => true,
                _ => false,
            };
            let score = (nsl_s[l] + nsl_l[l]) * 100 / layer_weight(l);
            if best.is_none_or(|(_, _, bs)| score < bs) {
                best = Some((l, add_large, score));
            }
        }
        let Some((l, add_large, _)) = best else {
            break;
        };
        if add_large {
            nsl_l[l] += 1;
        } else {
            nsl_s[l] += 1;
        }
    }
    let nsl: Vec<usize> = (0..n_layers).map(|l| nsl_s[l] + nsl_l[l]).collect();
    let cache_bytes = tier_bytes(&nsl_s, &nsl_l);
    TierPlan { bases: prefix_sums(&nsl), nsl, nsl_s, strides, small_strides, cache_bytes }
}
