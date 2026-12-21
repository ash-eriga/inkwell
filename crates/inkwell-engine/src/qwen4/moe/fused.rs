use super::{Weights, ExpertSources, DeviceSlice, ExpertGeom, Route, PinnedRing, CudaStream, CudaEvent, Scratch, Dp, Result, NP_MAX, grouped_cap_for, exl3, k, stage_fills, sys, profile, grouped_batches, run_panel};

#[expect(
    clippy::too_many_arguments,
    reason = "the engine context (weights, pager, bank, sources) is one coherent bundle"
)]
pub(super) fn run_fused(
    w: &Weights,
    sources: &ExpertSources,
    bank: &DeviceSlice,
    layer: u32,
    geom: &ExpertGeom,
    route: &Route,
    x: &DeviceSlice,
    dn: &DeviceSlice,
    rows: usize,
    n_use: usize,
    ring: &mut PinnedRing,
    h2d: &CudaStream,
    compute: &CudaStream,
    ev: &CudaEvent,
    scratch: &Scratch,
    dp: Option<&Dp>,
) -> Result<()> {
    let has_pending = !route.fills.is_empty() || !route.inflight_slots.is_empty();
    if rows <= 5 && has_pending {
        let mask = route.fill_mask();
        if mask.contains(&false) {
            run_fused_wave(w, sources, bank, layer, geom, route, x, dn, rows, n_use,
                ring, h2d, compute, ev, scratch, dp, Some((&mask, false)))?;
            if !route.staged && !route.fills.is_empty() {
                stage_fills(w, sources, bank, geom.total, geom, layer, &route.fills, ring, h2d, dp, route.scan)?;
                ev.record(h2d)?;
            }
            compute.wait_event(ev)?;
            if mask.contains(&true) {
                return run_fused_wave(w, sources, bank, layer, geom, route, x, dn, rows, n_use,
                    ring, h2d, compute, ev, scratch, dp, Some((&mask, true)));
            }
            return Ok(());
        }
    }
    run_fused_wave(w, sources, bank, layer, geom, route, x, dn, rows, n_use,
        ring, h2d, compute, ev, scratch, dp, None)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::similar_names, clippy::many_single_char_names)]
fn run_fused_wave(
    w: &Weights, sources: &ExpertSources, bank: &DeviceSlice, layer: u32,
    geom: &ExpertGeom, route: &Route, x: &DeviceSlice, dn: &DeviceSlice,
    rows: usize, n_use: usize, ring: &mut PinnedRing, h2d: &CudaStream,
    compute: &CudaStream, ev: &CudaEvent, scratch: &Scratch, dp: Option<&Dp>,
    wave: Option<(&[bool], bool)>,
) -> Result<()> {
    let ids_u32 = &route.ids;
    let slots = &route.slots;
    let fills = &route.fills;
    let slot_bytes = geom.total;
    // items: unique experts in draw order; pair ids are r*n_use + s (the
    // row-major layout of the dn/act/gu planes). An expert drawn by more
    // than NP_MAX rows splits into several <=NP_MAX-pair items (same slot,
    // disjoint pairs) so every launch's NP covers all its rows.
    let policy = inkwell_core::runtime_config::RuntimeConfig::global()?.qwen4().moe_policy;
    let panel_min = policy.panel_min.filter(|_| rows > NP_MAX);
    let gu = scratch.all("moe_gu");
    let xh = scratch.all("moe_xh");
    let raw = scratch.all("moe_act");
    let desc = scratch.all("moe_ipairs");
    let cap = grouped_cap_for::<16>(xh.len(), gu.len(), raw.len(), desc.len());
    let grouped_range = (cap != 0 && exl3::pf_dp4a_enabled()
        && policy.narrow_dp4a
        && [(geom.gate.k, geom.gate.n), (geom.up.k, geom.up.n), (geom.down.k, geom.down.n)]
            == [(2048, 512), (2048, 512), (512, 2048)]
        && exl3::grouped_supported()).then_some(policy.narrow_range);
    let wide_cap = grouped_cap_for::<64>(xh.len(), gu.len(), raw.len(), desc.len());
    let wide_max = (wide_cap != 0 && exl3::pf_dp4a_enabled()
        && policy.wide_grouped
        && [(geom.gate.k, geom.gate.n), (geom.up.k, geom.up.n), (geom.down.k, geom.down.n)]
            == [(2048, 512), (2048, 512), (512, 2048)]
        && exl3::grouped_supported()).then_some(policy.wide_max);
    let mut wide = Vec::<(u32, Vec<i32>)>::new();
    let mut grouped = Vec::<(u32, Vec<i32>)>::new();
    let mut panels = Vec::<(u32, Vec<i32>)>::new();
    let mut counts = [0usize; k::N_EXPERT];
    if panel_min.is_some() || grouped_range.is_some() || wide_max.is_some() {
        for &id in ids_u32 {
            counts[id as usize] += 1;
        }
    }
    let mut items: Vec<Item> = Vec::with_capacity(ids_u32.len());
    let mut last = [usize::MAX; k::N_EXPERT];
    let mut bucket = [usize::MAX; k::N_EXPERT];
    for (i, e) in ids_u32.iter().enumerate() {
        if wave.is_some_and(|(mask, miss)| mask[i] != miss) { continue; }
        let r = i / n_use;
        let s = i % n_use;
        #[expect(clippy::cast_possible_truncation, reason = "pair ids fit i32")]
        #[expect(clippy::cast_possible_wrap, reason = "pair ids fit i32")]
        let pair = (r * n_use + s) as i32;
        let count = counts[*e as usize];
        let target = if let Some(max) = wide_max.filter(|_| count >= 16) {
            if count <= max { Some(&mut wide) } else { Some(&mut panels) }
        } else if let Some((min, max)) = grouped_range {
            if count > max { Some(&mut panels) }
            else if count >= min { Some(&mut grouped) }
            else { None }
        } else if panel_min.is_some_and(|min| count >= min) {
            Some(&mut panels)
        } else {
            None
        };
        if let Some(target) = target {
            let index = &mut bucket[*e as usize];
            if *index == usize::MAX {
                *index = target.len();
                target.push((slots[i], vec![pair]));
            } else {
                debug_assert_eq!(target[*index].0, slots[i]);
                target[*index].1.push(pair);
            }
            continue;
        }
        push_item(&mut items, &mut last, *e, slots[i], pair);
    }
    // stage the misses on the h2d stream (parallel host copies)
    if wave.is_none() && !route.staged {
        stage_fills(w, sources, bank, slot_bytes, geom, layer, fills, ring, h2d, dp, route.scan)?;
    }
    let n_items = items.len();
    let descriptors = scratch.all("moe_host_desc");
    let layout = Layout::new(n_items.max(1));
    let islot = descriptors.range(0, layout.pairs);
    let ipairs = descriptors.range(layout.pairs, layout.np - layout.pairs);
    let inp = descriptors.range(layout.np, layout.seg - layout.np);
    let seg = descriptors.range(layout.seg, NP_MAX * 8);
    let mut counts = [0; NP_MAX];
    if profile::on() {
        for (experts, pairs, group) in [
            ("moe_wide_experts", "moe_wide_pairs", &wide),
            ("moe_narrow_experts", "moe_narrow_pairs", &grouped),
            ("moe_panel_experts", "moe_panel_pairs", &panels),
        ] {
            profile::count(experts, group.len() as u64);
            profile::count(pairs, group.iter().map(|(_, p)| p.len() as u64).sum());
        }
        if rows == 5 {
            let mut visits = [0; k::N_EXPERT];
            for item in &items {
                visits[item.expert as usize] += item.len;
            }
            profile::count("moe_np4_plus_np1", visits.iter().filter(|&&n| n == 5).count() as u64);
        }
    }
    if n_items != 0 {
        let mut block = ring.alloc(layout.bytes())?;
        counts = layout.encode(&items, block.as_mut_slice());
        if profile::on() {
            for (np, ((experts, pairs), count)) in [
                ("moe_np1_items", "moe_np1_pairs"), ("moe_np2_items", "moe_np2_pairs"),
                ("moe_np3_items", "moe_np3_pairs"), ("moe_np4_items", "moe_np4_pairs"),
            ].into_iter().zip(counts).enumerate() {
                profile::count(experts, count as u64);
                profile::count(pairs, (count * (np + 1)) as u64);
            }
        }
        sys::memcpy_async(descriptors.as_ptr().cast(), block.ptr().cast(), layout.bytes(),
            sys::MEMCPY_H2D, if wave.is_some() { compute.raw() } else { h2d.raw() })?;
    }
    // The bank writes and the descriptor copies land on the h2d stream; the
    // event the compute stream waits on orders them before the fused
    // launches read the bank, and bounds the staged pinned blocks before
    // the ring rewinds. The host does not wait for the copies: it proceeds
    // to enqueue the launches, and the copy tail overlaps the shared-expert
    // compute ahead of them on the compute stream.
    if wave.is_none() && (!fills.is_empty() || !route.inflight_slots.is_empty() || n_items != 0) {
        ev.record(h2d)?;
        compute.wait_event(ev)?;
    }
    profile::mark("moe_fill", compute)?;

    let gu = scratch.all("moe_gu");
    let xh = scratch.all("moe_xh");
    let act = scratch.all("moe_act");
    let (g, u, d) = (&geom.gate, &geom.up, &geom.down);
    let gu_offs = [
        g.trel_off, g.suh_off, g.svh_off, u.trel_off, u.suh_off, u.svh_off,
    ];
    let d_offs = [d.trel_off, d.suh_off, d.svh_off];
    // per row-count group: gate/up (both projections, decode amortized over
    // the group's rows), then one swiglu over every pair, then down.
    let mut launched = false;
    // the kernels index the descriptor planes absolutely (item = seg base +
    // block) and read their class's seg pair from the full plane
    for (n_g, np) in counts.iter().copied().enumerate().filter_map(|(class, count)| (count != 0).then_some((count, class + 1))) {
        k::moe_gate_up(
            bank,
            slot_bytes,
            &islot,
            &ipairs,
            &inp,
            &seg,
            np,
            x,
            &gu,
            &xh,
            n_g,
            rows,
            n_use,
            g.k,
            g.n,
            g.rate,
            gu_offs,
            compute,
        )?;
        launched = true;
    }
    if launched {
        exl3::swiglu_pair(&act, &gu, rows * n_use, g.n, compute)?;
    }
    for (n_g, np) in counts.iter().copied().enumerate().filter_map(|(class, count)| (count != 0).then_some((count, class + 1))) {
        k::moe_down(
            bank,
            slot_bytes,
            &islot,
            &ipairs,
            &inp,
            &seg,
            np,
            &act,
            dn,
            n_g,
            rows,
            n_use,
            d.k,
            d.n,
            d.rate,
            d_offs,
            compute,
        )?;

    }
    if !grouped.is_empty() || !wide.is_empty() {
        let proj = |p: &crate::qwen4::weights::ProjGeom| exl3::GroupedProj {
            trel: p.trel_off, suh: p.suh_off, svh: p.svh_off,
            ka: i32::from(p.rate.ka), hk: i32::from(p.rate.halfk),
        };
        let spec = exl3::GroupedGeom {
            proj: [proj(g), proj(u), proj(d)], slot_bytes,
        };
        if !grouped.is_empty() {
            grouped_batches::<16>(&grouped, cap, &spec, bank, x, dn, &xh, &gu, &raw, &desc, n_use, ring, compute)?;
        }
        if !wide.is_empty() {
            grouped_batches::<64>(&wide, wide_cap, &spec, bank, x, dn, &xh, &gu, &raw, &desc, n_use, ring, compute)?;
        }
    }
    for (slot, pairs) in panels {
        run_panel(bank, slot as usize, geom, x, dn, n_use, &pairs, scratch, ring, compute)?;
    }
    Ok(())
}

struct Item {
    expert: u32,
    slot: u32,
    pairs: [i32; NP_MAX],
    len: usize,
}

fn push_item(items: &mut Vec<Item>, last: &mut [usize; k::N_EXPERT], expert: u32, slot: u32, pair: i32) {
    let index = &mut last[expert as usize];
    if let Some(item) = items.get_mut(*index).filter(|item| item.len < NP_MAX) {
        debug_assert_eq!(item.expert, expert);
        item.pairs[item.len] = pair;
        item.len += 1;
    } else {
        *index = items.len();
        let mut pairs = [-1; NP_MAX];
        pairs[0] = pair;
        items.push(Item { expert, slot, pairs, len: 1 });
    }
}

#[test]
fn indexed_items_match_linear_descriptor_order() {
    let mut indexed = Vec::new();
    let mut linear: Vec<Item> = Vec::new();
    let mut last = [usize::MAX; k::N_EXPERT];
    for pair in 0..2048 {
        let expert = u32::try_from(((pair * 33) ^ (pair / 7)) % 256).expect("nonnegative expert");
        let slot = expert + 1024;
        push_item(&mut indexed, &mut last, expert, slot, pair);
        if let Some(item) = linear.iter_mut().find(|item| item.expert == expert && item.len < NP_MAX) {
            item.pairs[item.len] = pair;
            item.len += 1;
        } else {
            let mut pairs = [-1; NP_MAX];
            pairs[0] = pair;
            linear.push(Item { expert, slot, pairs, len: 1 });
        }
    }
    assert_eq!(indexed.len(), linear.len());
    for (actual, expected) in indexed.iter().zip(&linear) {
        assert_eq!((actual.expert, actual.slot, actual.len, actual.pairs),
                   (expected.expert, expected.slot, expected.len, expected.pairs));
    }
}

struct Layout { pairs: usize, np: usize, seg: usize }

impl Layout {
    fn new(items: usize) -> Self {
        Self { pairs: items * 4, np: items * (1 + NP_MAX) * 4, seg: items * (2 + NP_MAX) * 4 }
    }

    fn bytes(&self) -> usize { self.seg + NP_MAX * 8 }

    fn encode(&self, items: &[Item], dst: &mut [u8]) -> [usize; NP_MAX] {
        let mut write = |at: usize, value: [u8; 4]| dst[at..at + 4].copy_from_slice(&value);
        let mut counts = [0; NP_MAX];
        let mut next = 0;
        for (class, count) in counts.iter_mut().enumerate() {
            let base = next;
            let np = class + 1;
            for item in items.iter().filter(|item| item.len == np) {
                write(next * 4, item.slot.to_le_bytes());
                for (j, &pair) in item.pairs.iter().enumerate() {
                    write(self.pairs + (next * NP_MAX + j) * 4, pair.to_le_bytes());
                }
                write(self.np + next * 4, u32::try_from(np).expect("descriptor indices fit u32").to_le_bytes());
                next += 1;
            }
            *count = next - base;
            write(self.seg + class * 8, u32::try_from(base).expect("descriptor indices fit u32").to_le_bytes());
            write(self.seg + class * 8 + 4, u32::try_from(*count).expect("descriptor indices fit u32").to_le_bytes());
        }
        counts
    }
}

#[test]
fn packed_descriptors_keep_group_order_and_pair_padding() {
    let items = [
        Item { expert: 2, slot: 9, pairs: [2, 5, 13, 19], len: 4 },
        Item { expert: 7, slot: 12, pairs: [0, -1, -1, -1], len: 1 },
        Item { expert: 2, slot: 9, pairs: [32, -1, -1, -1], len: 1 },
        Item { expert: 6, slot: 5, pairs: [1, 8, -1, -1], len: 2 },
    ];
    let layout = Layout::new(items.len());
    let mut dst = vec![0xff; layout.bytes()];
    assert_eq!(layout.encode(&items, &mut dst), [2, 1, 0, 1]);
    let words: Vec<_> = dst.as_chunks::<4>().0.iter().copied().map(i32::from_le_bytes).collect();
    assert_eq!(words, [
        12, 9, 5, 9,
        0, -1, -1, -1, 32, -1, -1, -1, 1, 8, -1, -1, 2, 5, 13, 19,
        1, 1, 2, 4,
        0, 2, 2, 1, 3, 0, 3, 1,
    ]);
}
