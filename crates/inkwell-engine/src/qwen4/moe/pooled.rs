//! Cross-tile pooled `MoE` dispatch.
//!
//! Pools routed `(tile, row, slot)` draws across a bounded group of `T` prefill
//! tiles into shared expert buckets so EXL3 trellis weight decodes, panel
//! setup, and H2D/SSD fills amortize over `T * rows` tokens instead of a single
//! tile. Every pooled draw is mapped back to its exact `(tile, row, slot)`
//! output position in `pooled_dn` in deterministic `(tile, row, slot)` order.

use super::wave::{DispatchClass, Item, Layout, classify_count, dispatch_thresholds, push_item};
use super::{
    CudaEvent, CudaStream, DeviceSlice, Dp, ExpertGeom, ExpertSources, PinnedRing, Result,
    Route, Scratch, Weights, exl3, grouped_batches, k, profile, run_panel_chunked, stage_fills,
    sys,
};

/// Pooled cross-tile dispatch plan for one layer across `T` tiles.
#[derive(Debug)]
pub(in crate::qwen4) struct PooledPlan {
    /// Experts routed to the narrow grouped `R = 16` kernel: `(slot, pooled_pairs)`.
    pub grouped: Vec<(u32, Vec<i32>)>,
    /// Experts routed to the wide grouped `R = 64` kernel: `(slot, pooled_pairs)`.
    pub wide: Vec<(u32, Vec<i32>)>,
    /// Experts routed to the chunked panel GEMM path: `(slot, pooled_pairs)`.
    pub panels: Vec<(u32, Vec<i32>)>,
    /// Low-multiplicity residue partitioned per tile: `(expert, slot, local_pair)`.
    /// Keeps `moe_gu`/`moe_act` bounded to one tile's scratch plane.
    pub np_by_tile: Vec<Vec<(u32, u32, i32)>>,
    /// Total pooled multiplicity per expert ID across all `T` tiles.
    #[cfg(test)]
    pub visits: [usize; k::N_EXPERT],
}

/// Partition pooled `(tile, row, slot)` draws across `tile_lens` into shared
/// expert buckets using the exact wave dispatch policy.
///
/// `ids` and `slots` must be concatenated in ascending `(tile, row, slot)`
/// order with total length `tile_lens.iter().sum::<usize>() * n_use`.
/// Each pooled pair ID is `(tile * tile_row_stride + row) * n_use + slot`,
/// which directly addresses contiguous `[T * tile_row_stride][N_EMBD]` input
/// and `[T * tile_row_stride * n_use][N_EMBD]` output planes even when the last
/// tile is a partial tail (`tile_len < tile_row_stride`).
#[expect(clippy::too_many_arguments, reason = "pure planner mirrors wave dispatch thresholds")]
pub(in crate::qwen4) fn plan_pooled(
    ids: &[u32],
    slots: &[u32],
    tile_lens: &[usize],
    tile_row_stride: usize,
    n_use: usize,
    wide_max: Option<usize>,
    grouped_range: Option<(usize, usize)>,
    panel_min: Option<usize>,
) -> PooledPlan {
    let expected: usize = tile_lens.iter().sum::<usize>().saturating_mul(n_use);
    debug_assert_eq!(ids.len(), expected);
    debug_assert_eq!(slots.len(), expected);
    debug_assert!(tile_lens.iter().all(|&len| len <= tile_row_stride));

    let mut visits = [0usize; k::N_EXPERT];
    for &id in ids {
        visits[id as usize] += 1;
    }

    let mut wide = Vec::<(u32, Vec<i32>)>::new();
    let mut grouped = Vec::<(u32, Vec<i32>)>::new();
    let mut panels = Vec::<(u32, Vec<i32>)>::new();
    let mut np_by_tile = vec![Vec::new(); tile_lens.len()];
    let mut bucket = [usize::MAX; k::N_EXPERT];

    let mut flat = 0usize;
    for (tile, &len) in tile_lens.iter().enumerate() {
        for r in 0..len {
            for s in 0..n_use {
                let expert = ids[flat];
                let slot = slots[flat];
                flat += 1;
                let pooled_row = tile * tile_row_stride + r;
                #[expect(clippy::cast_possible_truncation, reason = "pooled pair ids fit i32")]
                #[expect(clippy::cast_possible_wrap, reason = "pooled pair ids fit i32")]
                let pooled_pair = (pooled_row * n_use + s) as i32;
                let count = visits[expert as usize];
                let target = match classify_count(count, wide_max, grouped_range, panel_min) {
                    DispatchClass::Wide => Some(&mut wide),
                    DispatchClass::Grouped => Some(&mut grouped),
                    DispatchClass::Panel => Some(&mut panels),
                    DispatchClass::Np => {
                        #[expect(clippy::cast_possible_truncation, reason = "local pair ids fit i32")]
                        #[expect(clippy::cast_possible_wrap, reason = "local pair ids fit i32")]
                        let local_pair = (r * n_use + s) as i32;
                        np_by_tile[tile].push((expert, slot, local_pair));
                        None
                    }
                };
                if let Some(target) = target {
                    let index = &mut bucket[expert as usize];
                    if *index == usize::MAX {
                        *index = target.len();
                        target.push((slot, vec![pooled_pair]));
                    } else {
                        debug_assert_eq!(target[*index].0, slot);
                        target[*index].1.push(pooled_pair);
                    }
                }
            }
        }
    }

    PooledPlan {
        grouped,
        wide,
        panels,
        np_by_tile,
        #[cfg(test)]
        visits,
    }
}

/// Launch one pooled layer's routed experts across `T` tiles.
///
/// Stages all demand fills once on `h2d`, waits once on `compute` if any fill
/// or prefetched slot is in flight, executes `grouped`/`wide`/`panels` directly
/// against `pooled_x` and `pooled_dn`, and dispatches any low-multiplicity
/// `NP = 1..5` residue per tile so `moe_gu`/`moe_act` stay single-tile bounded.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(in crate::qwen4) fn dispatch_pooled(
    w: &Weights,
    sources: &ExpertSources,
    bank: &DeviceSlice,
    layer: u32,
    geom: &ExpertGeom,
    route: &Route,
    pooled_x: &DeviceSlice,
    pooled_dn: &DeviceSlice,
    tile_lens: &[usize],
    tile_row_stride: usize,
    n_use: usize,
    ring: &mut PinnedRing,
    h2d: &CudaStream,
    compute: &CudaStream,
    ev: &CudaEvent,
    scratch: &Scratch,
    dp: Option<&Dp>,
) -> Result<()> {
    if !route.staged && !route.fills.is_empty() {
        stage_fills(
            w, sources, bank, geom.total, geom, layer, &route.fills, ring, h2d, dp, route.scan, None,
        )?;
        ev.record(h2d)?;
    }
    if route.has_pending_transfers() {
        compute.wait_event(ev)?;
    }
    profile::mark("moe_fill", compute)?;

    let (wide_max, grouped_range, panel_min, cap, wide_cap) =
        dispatch_thresholds(geom, tile_lens.iter().sum::<usize>(), scratch)?;
    let plan = plan_pooled(
        &route.ids,
        &route.slots,
        tile_lens,
        tile_row_stride,
        n_use,
        wide_max,
        grouped_range,
        panel_min,
    );

    if profile::on() {
        for (experts, pairs, group) in [
            ("moe_wide_experts", "moe_wide_pairs", &plan.wide),
            ("moe_narrow_experts", "moe_narrow_pairs", &plan.grouped),
            ("moe_panel_experts", "moe_panel_pairs", &plan.panels),
        ] {
            profile::count(experts, group.len() as u64);
            profile::count(pairs, group.iter().map(|(_, p)| p.len() as u64).sum());
        }
    }

    let slot_bytes = geom.total;
    let gu = scratch.all("moe_gu");
    let xh = scratch.all("moe_xh");
    let raw = scratch.all("moe_act");
    let desc = scratch.all("moe_ipairs");
    let (g, u, d) = (&geom.gate, &geom.up, &geom.down);

    // 1. Cross-tile grouped & wide grouped batches write directly into pooled_dn.
    if !plan.grouped.is_empty() || !plan.wide.is_empty() {
        let proj = |p: &crate::qwen4::weights::ProjGeom| exl3::GroupedProj {
            trel: p.trel_off,
            suh: p.suh_off,
            svh: p.svh_off,
            ka: i32::from(p.rate.ka),
            hk: i32::from(p.rate.halfk),
        };
        let spec = exl3::GroupedGeom { proj: [proj(g), proj(u), proj(d)], slot_bytes };
        if !plan.grouped.is_empty() {
            grouped_batches::<16>(
                &plan.grouped, cap, &spec, bank, pooled_x, pooled_dn, &xh, &gu, &raw, &desc, n_use,
                ring, compute,
            )?;
        }
        if !plan.wide.is_empty() {
            grouped_batches::<64>(
                &plan.wide, wide_cap, &spec, bank, pooled_x, pooled_dn, &xh, &gu, &raw, &desc,
                n_use, ring, compute,
            )?;
        }
    }

    // 2. Cross-tile panels chunked safely to moe_xh / moe_ipairs capacity.
    for (slot, pairs) in &plan.panels {
        run_panel_chunked(
            bank, *slot as usize, geom, pooled_x, pooled_dn, n_use, pairs, scratch, ring, compute,
        )?;
    }

    // 3. Per-tile NP=1..5 residue keeps moe_gu / moe_act strictly single-tile bounded.
    let tile_x_bytes = tile_row_stride * k::N_EMBD * 4;
    let tile_dn_bytes = tile_row_stride * n_use * k::N_EMBD * 4;
    let gu_offs = [g.trel_off, g.suh_off, g.svh_off, u.trel_off, u.suh_off, u.svh_off];
    let d_offs = [d.trel_off, d.suh_off, d.svh_off];
    let descriptors = scratch.all("moe_host_desc");
    for (tile, entries) in plan.np_by_tile.iter().enumerate() {
        if entries.is_empty() {
            continue;
        }
        let rows = tile_lens[tile];
        let mut items: Vec<Item> = Vec::with_capacity(entries.len());
        let mut last = [usize::MAX; k::N_EXPERT];
        for &(expert, slot, local_pair) in entries {
            push_item(&mut items, &mut last, expert, slot, local_pair);
        }
        let layout = Layout::new(items.len());
        let mut block = ring.alloc(layout.bytes())?;
        let counts = layout.encode(&items, block.as_mut_slice());
        let slice = descriptors.range(0, layout.bytes());
        sys::memcpy_async(
            slice.as_ptr().cast(),
            block.ptr().cast(),
            layout.bytes(),
            sys::MEMCPY_H2D,
            compute.raw(),
        )?;
        let (islot, ipairs, inp, seg) = layout.ranges(&slice);
        let tile_x = pooled_x.range(tile * tile_x_bytes, rows * k::N_EMBD * 4);
        let tile_dn = pooled_dn.range(tile * tile_dn_bytes, rows * n_use * k::N_EMBD * 4);
        let mut launched = false;
        for (class, count) in counts.iter().copied().enumerate() {
            if count == 0 {
                continue;
            }
            k::moe_gate_up(
                bank, slot_bytes, &islot, &ipairs, &inp, &seg, class + 1, &tile_x, &gu, &xh, count,
                rows, n_use, g.k, g.n, g.rate, gu_offs, compute,
            )?;
            launched = true;
        }
        if launched {
            exl3::swiglu_pair(&raw, &gu, rows * n_use, g.n, compute)?;
        }
        for (class, count) in counts.iter().copied().enumerate() {
            if count == 0 {
                continue;
            }
            k::moe_down(
                bank, slot_bytes, &islot, &ipairs, &inp, &seg, class + 1, &raw, &tile_dn, count,
                rows, n_use, d.k, d.n, d.rate, d_offs, compute,
            )?;
        }
    }

    profile::mark("moe_chain", compute)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn classify_count_matches_wave_policy_boundaries() {
        assert_eq!(classify_count(1, Some(128), Some((2, 15)), Some(16)), DispatchClass::Np);
        assert_eq!(classify_count(2, Some(128), Some((2, 15)), Some(16)), DispatchClass::Grouped);
        assert_eq!(classify_count(15, Some(128), Some((2, 15)), Some(16)), DispatchClass::Grouped);
        assert_eq!(classify_count(16, Some(128), Some((2, 15)), Some(16)), DispatchClass::Wide);
        assert_eq!(classify_count(128, Some(128), Some((2, 15)), Some(16)), DispatchClass::Wide);
        assert_eq!(classify_count(129, Some(128), Some((2, 15)), Some(16)), DispatchClass::Panel);
        // Without wide_grouped, > narrow_max goes to Panel.
        assert_eq!(classify_count(16, None, Some((2, 15)), Some(16)), DispatchClass::Panel);
        // Without grouped or wide, panel_min governs.
        assert_eq!(classify_count(15, None, None, Some(16)), DispatchClass::Np);
        assert_eq!(classify_count(16, None, None, Some(16)), DispatchClass::Panel);
    }

    #[test]
    fn pooling_preserves_exact_ownership_and_order_across_tiles_and_tail() {
        let n_use = 8;
        let stride = 6;
        for tile_lens in [vec![6usize], vec![6, 6], vec![6, 6, 3, 2], vec![6, 4, 6, 1]] {
            let mut ids = Vec::new();
            let mut slots = Vec::new();
            let mut expected = BTreeMap::<i32, (u32, u32)>::new();
            for (tile, &len) in tile_lens.iter().enumerate() {
                for r in 0..len {
                    for s in 0..n_use {
                        // Deterministic mix producing Np (count=1), Grouped (2..15),
                        // Wide (16..32), and Panel (>32) experts simultaneously.
                        let expert = match (tile + r + s) % 13 {
                            0..=5 => 10,
                            6..=8 => 20 + u32::try_from((tile * 3 + r) % 3).expect("small offset"),
                            9..=11 => 50 + u32::try_from(r % 5).expect("small offset"),
                            _ => u32::try_from((100 + tile * 31 + r * 7 + s) % 256).expect("expert fits u32"),
                        };
                        let slot = 1000 + expert;
                        let pooled_pair = i32::try_from((tile * stride + r) * n_use + s).expect("pair fits i32");
                        expected.insert(pooled_pair, (expert, slot));
                        ids.push(expert);
                        slots.push(slot);
                    }
                }
            }

            let plan = plan_pooled(&ids, &slots, &tile_lens, stride, n_use, Some(32), Some((2, 15)), Some(16));
            let mut seen = BTreeMap::<i32, u32>::new();
            for group in [&plan.grouped, &plan.wide, &plan.panels] {
                for (slot, pairs) in group {
                    // Pairs within each expert bucket must be strictly ascending.
                    assert!(pairs.windows(2).all(|w| w[0] < w[1]));
                    for &pair in pairs {
                        assert!(seen.insert(pair, *slot).is_none(), "duplicate pooled pair {pair}");
                    }
                }
            }
            for (tile, entries) in plan.np_by_tile.iter().enumerate() {
                let max_local = i32::try_from(tile_lens[tile] * n_use).expect("local pair fits i32");
                for &(expert, slot, local_pair) in entries {
                    assert!((0..max_local).contains(&local_pair));
                    let pooled_pair = i32::try_from(tile * stride * n_use).expect("tile base fits i32") + local_pair;
                    assert_eq!(expected.get(&pooled_pair), Some(&(expert, slot)));
                    assert!(seen.insert(pooled_pair, slot).is_none(), "duplicate np pair {pooled_pair}");
                }
            }
            assert_eq!(seen.len(), expected.len());
            for (pair, (_expert, slot)) in expected {
                assert_eq!(seen.get(&pair), Some(&slot));
            }
        }
    }

    #[test]
    fn pooling_lifts_multiplicity_from_grouped_to_wide_and_panel() {
        let n_use = 8;
        let stride = 2;
        // Expert 7 appears 8 times per tile (16 pairs across 2 tiles, 32 across 4 tiles).
        let ids_1 = vec![7u32; 8];
        let slots_1 = vec![77u32; 8];
        let p1 = plan_pooled(&ids_1, &slots_1, &[1], stride, n_use, Some(24), Some((2, 15)), Some(16));
        assert_eq!(p1.visits[7], 8);
        assert_eq!(p1.grouped.len(), 1);
        assert!(p1.wide.is_empty() && p1.panels.is_empty());

        let ids_2 = vec![7u32; 16];
        let slots_2 = vec![77u32; 16];
        let p2 = plan_pooled(&ids_2, &slots_2, &[1, 1], stride, n_use, Some(24), Some((2, 15)), Some(16));
        assert_eq!(p2.visits[7], 16);
        assert_eq!(p2.wide.len(), 1);
        assert_eq!(p2.wide[0].1.len(), 16);
        assert!(p2.grouped.is_empty() && p2.panels.is_empty());

        let ids_4 = vec![7u32; 32];
        let slots_4 = vec![77u32; 32];
        let p4 = plan_pooled(&ids_4, &slots_4, &[1, 1, 1, 1], stride, n_use, Some(24), Some((2, 15)), Some(16));
        assert_eq!(p4.visits[7], 32);
        assert_eq!(p4.panels.len(), 1);
        assert_eq!(p4.panels[0].1.len(), 32);
        assert!(p4.grouped.is_empty() && p4.wide.is_empty());
    }
}
