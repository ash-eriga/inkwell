use super::{Weights, ExpertSources, DeviceSlice, ExpertGeom, Route, PinnedRing, CudaStream, CudaEvent, Scratch, Dp, Result, NP_MAX, grouped_cap_for, exl3, k, stage_fills, sys, profile, grouped_batches, run_panel};

#[expect(
    clippy::too_many_arguments,
    reason = "the engine context (weights, pager, bank, sources) is one coherent bundle"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one coherent staging + launch sequence; splitting it scatters the invariants"
)]
#[allow(clippy::similar_names, reason = "islot/ipairs/inp are one descriptor triple")]
#[expect(
    clippy::many_single_char_names,
    reason = "the engine context bundle's conventional short bindings"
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
    let ids_u32 = &route.ids;
    let slots = &route.slots;
    let fills = &route.fills;
    let slot_bytes = geom.total;
    // items: unique experts in draw order; pair ids are r*n_use + s (the
    // row-major layout of the dn/act/gu planes). An expert drawn by more
    // than NP_MAX rows splits into several <=NP_MAX-pair items (same slot,
    // disjoint pairs) so every launch's NP covers all its rows.
    let panel_min = (rows > NP_MAX).then(|| {
        inkwell_core::runtime_config::startup_var("INKWELL_Q4_MOE_PANEL_MIN").ok()
            .and_then(|v| v.parse::<usize>().ok()).filter(|&v| v >= 16)
    }).flatten();
    let gu = scratch.all("moe_gu");
    let xh = scratch.all("moe_xh");
    let raw = scratch.all("moe_act");
    let desc = scratch.all("moe_ipairs");
    let cap = grouped_cap_for::<16>(xh.len(), gu.len(), raw.len(), desc.len());
    let grouped_range = (cap != 0 && exl3::pf_dp4a_enabled()
        && inkwell_core::runtime_config::startup_var("INKWELL_Q4_MOE_NARROW_DP4A").as_deref() == Ok("1")
        && [(geom.gate.k, geom.gate.n), (geom.up.k, geom.up.n), (geom.down.k, geom.down.n)]
            == [(2048, 512), (2048, 512), (512, 2048)]
        && exl3::grouped_supported()).then(|| {
            let setting = |key, default| inkwell_core::runtime_config::startup_var(key).ok()
                .and_then(|v| v.parse::<usize>().ok()).unwrap_or(default);
            let min = setting("INKWELL_Q4_MOE_NARROW_MIN", 2).clamp(1, 15);
            let max = setting("INKWELL_Q4_MOE_NARROW_MAX", 15).clamp(min, 63);
            (min, max)
        });
    let wide_cap = grouped_cap_for::<64>(xh.len(), gu.len(), raw.len(), desc.len());
    let wide_max = (wide_cap != 0 && exl3::pf_dp4a_enabled()
        && inkwell_core::runtime_config::startup_var("INKWELL_Q4_MOE_WIDE_GROUPED").as_deref() == Ok("1")
        && [(geom.gate.k, geom.gate.n), (geom.up.k, geom.up.n), (geom.down.k, geom.down.n)]
            == [(2048, 512), (2048, 512), (512, 2048)]
        && exl3::grouped_supported()).then(|| inkwell_core::runtime_config::startup_var("INKWELL_Q4_MOE_WIDE_GROUPED_MAX")
            .ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(128).clamp(32, 128));
    let mut wide = Vec::<(u32, Vec<i32>)>::new();
    let mut grouped = Vec::<(u32, Vec<i32>)>::new();
    let mut panels = Vec::<(u32, Vec<i32>)>::new();
    let mut counts = [0usize; k::N_EXPERT];
    if panel_min.is_some() || grouped_range.is_some() || wide_max.is_some() {
        for &id in ids_u32 {
            counts[id as usize] += 1;
        }
    }
    let mut items: Vec<(u32, u32, Vec<i32>)> = Vec::new();
    for (i, e) in ids_u32.iter().enumerate() {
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
            match target.iter_mut().find(|(slot, _)| *slot == slots[i]) {
                Some((_, pairs)) => pairs.push(pair),
                None => target.push((slots[i], vec![pair])),
            }
            continue;
        }
        match items.iter_mut().find(|(ie, _, ps)| *ie == *e && ps.len() < NP_MAX) {
            Some((_, _, ps)) => ps.push(pair),
            None => items.push((*e, slots[i], vec![pair])),
        }
    }
    // group items by row count; every launch's NP matches exactly
    let mut groups: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for (idx, (_, _, pairs)) in items.iter().enumerate() {
        groups[pairs.len() - 1].push(idx);
    }
    // stage the misses on the h2d stream (parallel host copies)
    stage_fills(
        w, sources, bank, slot_bytes, geom, layer, fills, ring, h2d, dp,
    )?;
    // item descriptors: per group, compacted [slot | pairs | np] arrays at
    // group bases inside the descriptor planes; one pinned upload, three
    // async copies, covered by the fill sync below.
    let n_items: usize = items.len();
    let islot = scratch.all("moe_islot");
    let ipairs = scratch.all("moe_ipairs");
    let inp = scratch.all("moe_inp");
    let mut group_spans: Vec<(usize, usize)> = Vec::new();
    // one pinned upload, laid out per group as [slot | pairs | np | seg];
    // the plane destinations follow the same order.
    let mut blob: Vec<u8> = Vec::new();
    let mut items_so_far = 0usize;
    for (npg, group) in groups.iter().enumerate() {
        let np = npg + 1;
        if group.is_empty() {
            continue;
        }
        group_spans.push((group.len(), np));
        let seg_base = items_so_far;
        items_so_far += group.len();
        for &idx in group {
            #[expect(clippy::cast_possible_wrap, reason = "slots fit i32")]
            blob.extend_from_slice(&(items[idx].1 as i32).to_le_bytes());
        }
        // pairs: 4 slots per item (the kernel indexes item*4), -1 pad
        for &idx in group {
            for p in &items[idx].2 {
                blob.extend_from_slice(&p.to_le_bytes());
            }
            for _ in items[idx].2.len()..4 {
                blob.extend_from_slice(&(-1i32).to_le_bytes());
            }
        }
        for _ in group {
            #[expect(clippy::cast_possible_truncation, reason = "np <= 4")]
            #[expect(clippy::cast_possible_wrap, reason = "np <= 4")]
            blob.extend_from_slice(&(np as i32).to_le_bytes());
        }
        // the launch's [segment base, count] pair (the kernel maps its
        // block index through it)
        #[expect(clippy::cast_possible_truncation, reason = "item count <= 32")]
        #[expect(clippy::cast_possible_wrap, reason = "item count <= 32")]
        blob.extend_from_slice(&(seg_base as i32).to_le_bytes());
        #[expect(clippy::cast_possible_truncation, reason = "group size <= 32")]
        #[expect(clippy::cast_possible_wrap, reason = "group size <= 32")]
        blob.extend_from_slice(&(group.len() as i32).to_le_bytes());
    }
    // upload the blob through the pinned ring, then the four plane copies
    let seg = scratch.all("moe_seg");
    if !blob.is_empty() {
        let mut block = ring.alloc(blob.len())?;
        block.as_mut_slice()[..blob.len()].copy_from_slice(&blob);
        let mut at = 0usize;
        let mut islot_at = 0usize;
        let mut pairs_at = 0usize;
        let mut inp_at = 0usize;
        for (n_g, np) in group_spans.iter().map(|(n, np)| (*n, *np)) {
            let n_i32 = n_g * 4;
            let pairs_i32 = n_g * 4 * 4; // 4 pair slots per item
            // SAFETY: the descriptor planes are live device buffers sized
            // rows*n_use (x4 for pairs); the pinned block outlives the
            // copies until the sync below.
            unsafe {
                sys::memcpy_async(
                    islot.range(islot_at, n_i32).as_ptr().cast(),
                    block.ptr().add(at).cast(),
                    n_i32,
                    sys::MEMCPY_H2D,
                    h2d.raw(),
                )?;
                at += n_i32;
                sys::memcpy_async(
                    ipairs.range(pairs_at, pairs_i32).as_ptr().cast(),
                    block.ptr().add(at).cast(),
                    pairs_i32,
                    sys::MEMCPY_H2D,
                    h2d.raw(),
                )?;
                at += pairs_i32;
                sys::memcpy_async(
                    inp.range(inp_at, n_i32).as_ptr().cast(),
                    block.ptr().add(at).cast(),
                    n_i32,
                    sys::MEMCPY_H2D,
                    h2d.raw(),
                )?;
                at += n_i32;
                // the seg pair lands at its class slot: the kernels index
                // `seg` by their template np
                sys::memcpy_async(
                    seg.range((np - 1) * 8, 8).as_ptr().cast(),
                    block.ptr().add(at).cast(),
                    8,
                    sys::MEMCPY_H2D,
                    h2d.raw(),
                )?;
                at += 8;
            }
            islot_at += n_i32;
            pairs_at += pairs_i32;
            inp_at += n_i32;
        }
    }
    // The bank writes and the descriptor copies land on the h2d stream; the
    // event the compute stream waits on orders them before the fused
    // launches read the bank, and bounds the staged pinned blocks before
    // the ring rewinds. The host does not wait for the copies: it proceeds
    // to enqueue the launches, and the copy tail overlaps the shared-expert
    // compute ahead of them on the compute stream.
    if !fills.is_empty() || !blob.is_empty() {
        ev.record(h2d)?;
        compute.wait_event(ev)?;
    }
    profile::mark("moe_fill", compute)?;

    let _ = n_items;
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
    for (n_g, np) in group_spans.iter().map(|(n, np)| (*n, *np)) {
        let _ = np;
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
    for (n_g, np) in group_spans.iter().map(|(n, np)| (*n, *np)) {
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
