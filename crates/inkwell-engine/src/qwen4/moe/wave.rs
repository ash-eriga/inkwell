use super::{DeviceSlice, ExpertGeom, PinnedBlock, PinnedRing, Route, CudaStream, Scratch, Result, NP_MAX,
    grouped_cap_for, exl3, grouped_batches, k, profile, run_panel_chunked, sys};

/// Per-wave fused-MoE preparation: items grouped by NP class (plus the
/// wide/grouped/panel paths) and the encoded descriptor block ready for a
/// single H2D upload into its own descriptor slot.
pub(super) struct WavePrep {
    pub(super) counts: [usize; NP_MAX],
    pub(super) wide: Vec<(u32, Vec<i32>)>,
    pub(super) mid: Vec<(u32, Vec<i32>)>,
    pub(super) grouped: Vec<(u32, Vec<i32>)>,
    pub(super) tiny: Vec<(u32, Vec<i32>)>,
    pub(super) panels: Vec<(u32, Vec<i32>)>,
    tiny_cap: usize,
    cap: usize,
    mid_cap: usize,
    wide_cap: usize,
    layout: Layout,
    encoded: Option<PinnedBlock>,
}

impl WavePrep {
    /// Upload the encoded descriptor block into `dest` (a full descriptor
    /// slot). No-op when the wave has no NP-class items.
    pub(super) fn upload(&self, dest: &DeviceSlice, stream: &CudaStream) -> Result<()> {
        if let Some(block) = &self.encoded {
            debug_assert!(self.layout.bytes() <= dest.len());
            sys::memcpy_async(dest.as_ptr().cast(), block.ptr().cast(), self.layout.bytes(),
                sys::MEMCPY_H2D, stream.raw())?;
        }
        Ok(())
    }
}

/// Execution kernel class chosen for an expert based on its total multiplicity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::qwen4) enum DispatchClass {
    Np,
    Grouped,
    Wide,
    Panel,
}

/// Classify an expert's total pair multiplicity using the exact wave policy.
#[must_use]
pub(in crate::qwen4) fn classify_count(
    count: usize,
    wide_max: Option<usize>,
    grouped_range: Option<(usize, usize)>,
    panel_min: Option<usize>,
) -> DispatchClass {
    if let Some(max) = wide_max.filter(|_| count >= 16) {
        if count <= max { DispatchClass::Wide } else { DispatchClass::Panel }
    } else if let Some((min, max)) = grouped_range {
        if count > max { DispatchClass::Panel }
        else if count >= min { DispatchClass::Grouped }
        else { DispatchClass::Np }
    } else if panel_min.is_some_and(|min| count >= min) {
        DispatchClass::Panel
    } else {
        DispatchClass::Np
    }
}

/// Compute the active wave dispatch thresholds for a layer geometry and scratch.
pub(super) fn dispatch_thresholds(
    geom: &ExpertGeom,
    rows: usize,
    scratch: &Scratch,
) -> Result<(Option<usize>, Option<(usize, usize)>, Option<usize>, usize, usize)> {
    let policy = inkwell_core::runtime_config::RuntimeConfig::global()?.qwen4().moe_policy;
    let panel_min = policy.panel_min.filter(|_| rows > NP_MAX);
    let gu = scratch.all("moe_gu");
    let xh = scratch.all("moe_xh");
    let raw = scratch.all("moe_act");
    let desc = scratch.all("moe_ipairs");
    let shape_ok = [(geom.gate.k, geom.gate.n), (geom.up.k, geom.up.n), (geom.down.k, geom.down.n)]
        == [(2048, 512), (2048, 512), (512, 2048)]
        && exl3::pf_dp4a_enabled()
        && exl3::grouped_supported();
    let cap = grouped_cap_for::<16>(xh.len(), gu.len(), raw.len(), desc.len());
    let grouped_range = (cap != 0 && policy.narrow_dp4a && shape_ok).then_some(policy.narrow_range);
    let wide_cap = grouped_cap_for::<64>(xh.len(), gu.len(), raw.len(), desc.len());
    let wide_max = (wide_cap != 0 && policy.wide_grouped && shape_ok).then_some(policy.wide_max);
    Ok((wide_max, grouped_range, panel_min, cap, wide_cap))
}

/// Build one wave's item lists and descriptor block (host-side) without
/// touching any stream. The caller decides when and on which stream the
/// descriptor upload is issued, so it can precede the fill copies in the
/// DMA queue instead of blocking the compute launches behind them.
#[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::similar_names, clippy::many_single_char_names)]
pub(super) fn prepare_wave(
    geom: &ExpertGeom, route: &Route, rows: usize, n_use: usize,
    _policy: inkwell_core::runtime_config::Qwen4MoePolicy,
    scratch: &Scratch, ring: &mut PinnedRing, wave: Option<(&[bool], bool)>,
) -> Result<WavePrep> {
    let ids_u32 = &route.ids;
    let slots = &route.slots;
    // items: unique experts in draw order; pair ids are r*n_use + s (the
    // row-major layout of the dn/act/gu planes). An expert drawn by more
    // than NP_MAX rows splits into several <=NP_MAX-pair items (same slot,
    // disjoint pairs) so every launch's NP covers all its rows.
    let (wide_max, grouped_range, panel_min, cap, wide_cap) =
        dispatch_thresholds(geom, rows, scratch)?;
    let gu = scratch.all("moe_gu");
    let xh = scratch.all("moe_xh");
    let raw = scratch.all("moe_act");
    let desc = scratch.all("moe_ipairs");
    let k2_shapes = [(geom.gate.k, geom.gate.n), (geom.up.k, geom.up.n), (geom.down.k, geom.down.n)]
        == [(2048, 512), (2048, 512), (512, 2048)];
    let all_k2 = k2_shapes
        && geom.gate.rate.ka == 2 && !geom.gate.rate.halfk
        && geom.up.rate.ka == 2 && !geom.up.rate.halfk
        && geom.down.rate.ka == 2 && !geom.down.rate.halfk;
    let tiny_cap = if all_k2 { grouped_cap_for::<8>(xh.len(), gu.len(), raw.len(), desc.len()) } else { 0 };
    let mid_cap = if all_k2 { grouped_cap_for::<32>(xh.len(), gu.len(), raw.len(), desc.len()) } else { 0 };
    let reserve = if panel_min.is_some() || grouped_range.is_some() || wide_max.is_some() {
        ids_u32.len().min(32)
    } else {
        0
    };
    let mut wide = Vec::<(u32, Vec<i32>)>::with_capacity(reserve);
    let mut mid = Vec::<(u32, Vec<i32>)>::with_capacity(reserve);
    let mut grouped = Vec::<(u32, Vec<i32>)>::with_capacity(reserve);
    let mut tiny = Vec::<(u32, Vec<i32>)>::with_capacity(reserve);
    let mut panels = Vec::<(u32, Vec<i32>)>::with_capacity(reserve);
    let mut visits = [0usize; k::N_EXPERT];
    if panel_min.is_some() || grouped_range.is_some() || wide_max.is_some() {
        for &id in ids_u32 {
            visits[id as usize] += 1;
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
        let count = visits[*e as usize];
        let target = if let Some(max) = wide_max.filter(|_| count >= 16) {
            if count <= 32 && mid_cap != 0 { Some(&mut mid) }
            else if count <= max { Some(&mut wide) }
            else { Some(&mut panels) }
        } else if let Some((min, max)) = grouped_range {
            if count > max { Some(&mut panels) }
            else if count <= 8 && count >= min && tiny_cap != 0 { Some(&mut tiny) }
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
    let n_items = items.len();
    let layout = Layout::new(n_items.max(1));
    let mut counts = [0usize; NP_MAX];
    let encoded = if n_items != 0 {
        let mut block = ring.alloc(layout.bytes())?;
        counts = layout.encode(&items, block.as_mut_slice());
        Some(block)
    } else {
        None
    };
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
            let mut pair_visits = [0; k::N_EXPERT];
            for item in &items {
                pair_visits[item.expert as usize] += item.len;
            }
            profile::count("moe_np4_plus_np1",
                pair_visits.iter().filter(|&&n| n == 5).count() as u64);
        }
        for (np, ((experts, pairs), count)) in [
            ("moe_np1_items", "moe_np1_pairs"), ("moe_np2_items", "moe_np2_pairs"),
            ("moe_np3_items", "moe_np3_pairs"), ("moe_np4_items", "moe_np4_pairs"),
            ("moe_np5_items", "moe_np5_pairs"),
        ].into_iter().zip(counts).enumerate() {
            profile::count(experts, count as u64);
            profile::count(pairs, (count * (np + 1)) as u64);
        }
    }
    Ok(WavePrep { counts, wide, mid, grouped, tiny, panels, tiny_cap, cap, mid_cap, wide_cap, layout, encoded })
}

/// Launch one prepared wave's fused kernels off its descriptor slot.
#[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::similar_names, clippy::many_single_char_names)]
pub(super) fn launch_wave(
    bank: &DeviceSlice, geom: &ExpertGeom, x: &DeviceSlice, dn: &DeviceSlice,
    rows: usize, n_use: usize, scratch: &Scratch, ring: &mut PinnedRing,
    compute: &CudaStream, descriptors: &DeviceSlice, prep: &WavePrep,
) -> Result<()> {
    profile::mark("moe_fill", compute)?;
    let slot_bytes = geom.total;
    let (islot, ipairs, inp, seg) = prep.layout.ranges(descriptors);
    let gu = scratch.all("moe_gu");
    let xh = scratch.all("moe_xh");
    let act = scratch.all("moe_act");
    let raw = scratch.all("moe_act");
    let desc = scratch.all("moe_ipairs");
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
    for (n_g, np) in prep.counts.iter().copied().enumerate().filter_map(|(class, count)| (count != 0).then_some((count, class + 1))) {
        k::moe_gate_up(bank, slot_bytes, &islot, &ipairs, &inp, &seg, np, x, &gu, &xh,
            n_g, rows, n_use, g.k, g.n, g.rate, gu_offs, compute)?;
        launched = true;
    }
    if launched {
        exl3::swiglu_pair(&act, &gu, rows * n_use, g.n, compute)?;
    }
    for (n_g, np) in prep.counts.iter().copied().enumerate().filter_map(|(class, count)| (count != 0).then_some((count, class + 1))) {
        k::moe_down(bank, slot_bytes, &islot, &ipairs, &inp, &seg, np, &act, dn,
            n_g, rows, n_use, d.k, d.n, d.rate, d_offs, compute)?;
    }
    if !prep.tiny.is_empty() || !prep.grouped.is_empty() || !prep.mid.is_empty() || !prep.wide.is_empty() {
        let proj = |p: &crate::qwen4::weights::ProjGeom| exl3::GroupedProj {
            trel: p.trel_off, suh: p.suh_off, svh: p.svh_off,
            ka: i32::from(p.rate.ka), hk: i32::from(p.rate.halfk),
        };
        let spec = exl3::GroupedGeom {
            proj: [proj(g), proj(u), proj(d)], slot_bytes,
        };
        if !prep.tiny.is_empty() {
            grouped_batches::<8>(&prep.tiny, prep.tiny_cap, &spec, bank, x, dn, &xh, &gu, &raw, &desc, n_use, ring, compute)?;
        }
        if !prep.grouped.is_empty() {
            grouped_batches::<16>(&prep.grouped, prep.cap, &spec, bank, x, dn, &xh, &gu, &raw, &desc, n_use, ring, compute)?;
        }
        if !prep.mid.is_empty() {
            grouped_batches::<32>(&prep.mid, prep.mid_cap, &spec, bank, x, dn, &xh, &gu, &raw, &desc, n_use, ring, compute)?;
        }
        if !prep.wide.is_empty() {
            grouped_batches::<64>(&prep.wide, prep.wide_cap, &spec, bank, x, dn, &xh, &gu, &raw, &desc, n_use, ring, compute)?;
        }
    }
    for (slot, pairs) in &prep.panels {
        run_panel_chunked(bank, *slot as usize, geom, x, dn, n_use, pairs, scratch, ring, compute)?;
    }
    Ok(())
}

pub(super) struct Item {
    pub(super) expert: u32,
    pub(super) slot: u32,
    pub(super) pairs: [i32; NP_MAX],
    pub(super) len: usize,
}

pub(super) fn push_item(items: &mut Vec<Item>, last: &mut [usize; k::N_EXPERT], expert: u32, slot: u32, pair: i32) {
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

pub(super) struct Layout { pairs: usize, np: usize, seg: usize }

impl Layout {
    pub(super) fn new(items: usize) -> Self {
        Self { pairs: items * 4, np: items * (1 + NP_MAX) * 4, seg: items * (2 + NP_MAX) * 4 }
    }

    pub(super) fn bytes(&self) -> usize { self.seg + NP_MAX * 8 }

    pub(super) fn ranges(&self, descriptors: &DeviceSlice) -> (DeviceSlice, DeviceSlice, DeviceSlice, DeviceSlice) {
        (descriptors.range(0, self.pairs),
         descriptors.range(self.pairs, self.np - self.pairs),
         descriptors.range(self.np, self.seg - self.np),
         descriptors.range(self.seg, NP_MAX * 8))
    }

    pub(super) fn encode(&self, items: &[Item], dst: &mut [u8]) -> [usize; NP_MAX] {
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

#[test]
fn packed_descriptors_keep_group_order_and_pair_padding() {
    let items = [
        Item { expert: 2, slot: 9, pairs: [2, 5, 13, 19, 25], len: 5 },
        Item { expert: 7, slot: 12, pairs: [0, -1, -1, -1, -1], len: 1 },
        Item { expert: 2, slot: 9, pairs: [32, -1, -1, -1, -1], len: 1 },
        Item { expert: 6, slot: 5, pairs: [1, 8, -1, -1, -1], len: 2 },
    ];
    let layout = Layout::new(items.len());
    let mut dst = vec![0xff; layout.bytes()];
    assert_eq!(layout.encode(&items, &mut dst), [2, 1, 0, 0, 1]);
    let words: Vec<_> = dst.as_chunks::<4>().0.iter().copied().map(i32::from_le_bytes).collect();
    assert_eq!(words, [
        12, 9, 5, 9,
        0, -1, -1, -1, -1, 32, -1, -1, -1, -1, 1, 8, -1, -1, -1, 2, 5, 13, 19, 25,
        1, 1, 2, 5,
        0, 2, 2, 1, 3, 0, 3, 0, 3, 1,
    ]);
}
