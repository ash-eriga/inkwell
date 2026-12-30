use super::{exl3, DeviceSlice, PinnedRing, CudaStream, Result, sys, ExpertGeom, Scratch, k, nky_of, ModelDir, ExpertSources, Error};

#[allow(clippy::too_many_arguments)]
pub(super) fn grouped_batches<const R: usize>(
    groups: &[(u32, Vec<i32>)], cap: usize, spec: &exl3::GroupedGeom,
    bank: &DeviceSlice, x: &DeviceSlice, dn: &DeviceSlice, xh: &DeviceSlice,
    gu: &DeviceSlice, raw: &DeviceSlice, desc: &DeviceSlice, n_use: usize,
    ring: &mut PinnedRing, compute: &CudaStream,
) -> Result<()> {
    let tiles: Vec<_> = groups.iter().flat_map(|(slot, pairs)| {
        pairs.chunks(R).map(|part| grouped_desc_for::<R>(*slot, part))
    }).collect();
    for batch in tiles.chunks(cap) {
        let bytes = batch.len() * (R + 2) * 4;
        let mut host = ring.alloc(bytes)?;
        for (dst, entry) in host.as_mut_slice()[..bytes].as_chunks_mut::<4>().0.iter_mut()
            .zip(batch.iter().flat_map(|d| &d[..R+2])) {
            dst.copy_from_slice(&entry.to_le_bytes());
        }
        sys::memcpy_async(desc.as_ptr().cast(), host.ptr().cast(), bytes,
            sys::MEMCPY_H2D, compute.raw())?;
        // SAFETY: slots came from the live bank, draw IDs are unique,
        // and the cap bounds all four reused scratch planes.
        unsafe { exl3::grouped(x, bank, desc, xh, gu, raw, dn,
            spec, batch.len(), n_use, R, compute)?; }
    }
    Ok(())
}

pub(super) fn grouped_cap_for<const R: usize>(xh: usize, gu: usize, raw: usize, desc: usize) -> usize {
    32.min(xh / (R * 5120)).min(gu / (R * 4096)).min(raw / (R * 8192)).min(desc / ((R + 2) * 4))
}

pub(super) fn grouped_desc_for<const R: usize>(slot: u32, pairs: &[i32]) -> [i32; 66] {
    debug_assert!(pairs.len() <= R && R <= 64);
    let mut out = [-1; 66];
    out[0] = i32::try_from(slot).expect("slot fits i32");
    out[1] = i32::try_from(pairs.len()).expect("tile has at most 64 rows");
    out[2..2 + pairs.len()].copy_from_slice(pairs);
    out
}

#[test]
pub(super) fn grouped_panel_tiles_preserve_pair_ids() {
    assert_eq!(grouped_cap_for::<16>(81_919, 65_536, 131_072, 72), 0);
    assert_eq!(grouped_cap_for::<16>(81_920, 65_536, 131_071, 72), 0);
    assert_eq!(grouped_cap_for::<16>(81_920 * 100, 65_536 * 100, 131_072 * 100, 72 * 100), 32);
    assert_eq!(grouped_cap_for::<16>(81_920 * 4, 65_536 * 3, 65_536 * 2, 72), 1);
    for m in 1usize..=63 {
        let pairs: Vec<_> = (0..i32::try_from(m).unwrap()).map(|i| i * 8 + 3).collect();
        let tiles: Vec<_> = pairs.chunks(16).map(|part| grouped_desc_for::<16>(7, part)).collect();
        assert_eq!(tiles.len(), m.div_ceil(16));
        assert_eq!(tiles.iter().flat_map(|d| d[2..2 + usize::try_from(d[1]).unwrap()].iter().copied())
            .collect::<Vec<_>>(), pairs);
    }
}

#[test]
pub(super) fn wide_grouped_tiles_preserve_draw_order() {
    assert_eq!(grouped_cap_for::<64>(327_679, 262_144, 524_288, 264), 0);
    assert_eq!(grouped_cap_for::<64>(327_680, 262_144, 524_287, 264), 0);
    assert_eq!(grouped_cap_for::<64>(327_680 * 3, 262_144 * 3, 524_288 * 2, 264 * 3), 2);
    assert_eq!(panel_row_cap(256 * 9216 * 4, 256 * 8 * 5 * 4, 2048, 512, 2048, true), 283);
    assert_eq!(panel_row_cap(256 * 9216 * 4, 256 * 8 * 5 * 4, 2048, 512, 2048, false), 307);
    assert_eq!(panel_row_cap(256 * 9216 * 4, 80, 2048, 512, 2048, true), 10);
    assert_eq!(panel_row_cap(33_279, 40_960, 2048, 512, 2048, true), 0);
    assert_eq!(panel_row_cap(33_280, 8, 2048, 512, 2048, true), 1);
    for m in 16usize..=128 {
        let pairs: Vec<_> = (0..i32::try_from(m).unwrap()).map(|i| i * 8 + 5).collect();
        let tiles: Vec<_> = pairs.chunks(64).map(|part| grouped_desc_for::<64>(7, part)).collect();
        assert_eq!(tiles.len(), m.div_ceil(64));
        assert_eq!(tiles.iter().flat_map(|d| d[2..2 + usize::try_from(d[1]).unwrap()].iter().copied())
            .collect::<Vec<_>>(), pairs);
    }
}

/// Maximum pairs one `run_panel` call can process within `work_bytes` (`moe_xh`)
/// and `desc_bytes` (`moe_ipairs`). Returns `0` if even one pair does not fit.
#[must_use]
pub(in crate::qwen4) fn panel_row_cap(
    work_bytes: usize,
    desc_bytes: usize,
    gate_k: usize,
    gate_n: usize,
    down_n: usize,
    dp4a: bool,
) -> usize {
    let wide = gate_k.max(down_n).saturating_mul(4);
    let xh = wide.saturating_add(if dp4a { wide / 4 + wide / 16 } else { 0 });
    let narrow = gate_n.saturating_mul(4);
    let per_pair_work = wide.saturating_mul(2).saturating_add(xh).saturating_add(narrow.saturating_mul(3));
    let work_cap = work_bytes.checked_div(per_pair_work).unwrap_or(0);
    let desc_cap = desc_bytes / 8;
    work_cap.min(desc_cap)
}

#[expect(clippy::too_many_arguments, reason = "one expert panel over the staged bank and scratch")]
pub(super) fn run_panel_chunked(
    bank: &DeviceSlice, slot: usize, geom: &ExpertGeom, x: &DeviceSlice, dn: &DeviceSlice,
    n_use: usize, pairs: &[i32], scratch: &Scratch, ring: &mut PinnedRing,
    compute: &CudaStream,
) -> Result<()> {
    let work = scratch.all("moe_xh");
    let buf = scratch.all("moe_ipairs");
    let cap = panel_row_cap(
        work.len(),
        buf.len(),
        geom.gate.k,
        geom.gate.n,
        geom.down.n,
        exl3::pf_dp4a_enabled(),
    );
    if cap == 0 {
        return Err(Error::Invalid("moe_xh/moe_ipairs too small for panel dispatch".into()));
    }
    for chunk in pairs.chunks(cap) {
        run_panel(bank, slot, geom, x, dn, n_use, chunk, scratch, ring, compute)?;
    }
    Ok(())
}

#[expect(clippy::too_many_arguments, reason = "one expert panel over the staged bank and scratch")]
fn run_panel(
    bank: &DeviceSlice, slot: usize, geom: &ExpertGeom, x: &DeviceSlice, dn: &DeviceSlice,
    n_use: usize, pairs: &[i32], scratch: &Scratch, ring: &mut PinnedRing,
    compute: &CudaStream,
) -> Result<()> {
    let rows = pairs.len();
    let (gate, up, down) = (&geom.gate, &geom.up, &geom.down);
    let wide = rows * gate.k.max(down.n) * 4;
    let narrow = rows * gate.n * 4;
    // The fused chain has retired its uses of these planes on the same stream.
    let work = scratch.all("moe_xh");
    let io = work.range(0, wide);
    let xh_bytes = wide + if exl3::pf_dp4a_enabled() { wide / 4 + wide / 16 } else { 0 };
    let xh = work.range(wide, xh_bytes);
    let tmp = work.range(wide + xh_bytes, wide);
    let gu = work.range(2 * wide + xh_bytes, 2 * narrow);
    let act = work.range(2 * wide + xh_bytes + 2 * narrow, narrow);
    let buf = scratch.all("moe_ipairs");
    let pair_ids = buf.range(0, rows * 4);
    let row_ids = buf.range(rows * 4, rows * 4);
    let mut host = ring.alloc(2 * rows * 4)?;
    for (r, &pair) in pairs.iter().enumerate() {
        host.as_mut_slice()[r * 4..r * 4 + 4].copy_from_slice(&pair.to_le_bytes());
        let row = pair / i32::try_from(n_use).expect("expert uses fit i32");
        let at = (rows + r) * 4;
        host.as_mut_slice()[at..at + 4].copy_from_slice(&row.to_le_bytes());
    }
    // Keep the host ring live until the next compute-stream drain.
    sys::memcpy_async(buf.as_ptr().cast(), host.ptr().cast(), 2 * rows * 4,
        sys::MEMCPY_H2D, compute.raw())?;
    k::moe_gather(&io, x, &row_ids, rows, gate.k, compute)?;
    let at = |off, len| bank.range(slot * geom.total + off, len);
    if gate.n == 512 && up.n == 512 && down.k == 512
        && inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.qwen4().moe_policy.panel_fuse)
    {
        let gt = gu.range(0, narrow);
        let ut = gu.range(narrow, narrow);
        for (p, dst) in [(gate, &gt), (up, &ut)] {
            let suh = at(p.suh_off, p.k * 2);
            let trel = at(p.trel_off, p.trel_b);
            if !exl3::try_pf_fused(exl3::PfInput::Had(&io, &suh), &trel, &xh, dst, scratch.w_q8(),
                rows, p.k, p.n, p.rate, compute)? {
                exl3::had_in_pf(&io, &suh, &xh, rows, p.k, compute)?;
                exl3::gemm_pf(&trel, &xh, dst, rows, p.k, p.n, p.rate, compute)?;
            }
        }
        let scales = [&at(gate.svh_off, 1024), &at(up.svh_off, 1024), &at(down.suh_off, 1024)];
        if !exl3::try_pf_fused(exl3::PfInput::SwiGlu(&gt, &ut, scales),
            &at(down.trel_off, down.trel_b), &xh, &tmp, scratch.w_q8(), rows, down.k, down.n, down.rate, compute)? {
            exl3::pf_swiglu(&gt, &ut, [&at(gate.svh_off, 1024), &at(up.svh_off, 1024),
                &at(down.suh_off, 1024)], &xh, rows, compute)?;
            exl3::gemm_pf(&at(down.trel_off, down.trel_b), &xh, &tmp, rows, down.k, down.n, down.rate, compute)?;
        }
        exl3::had_out_pf(&tmp, &at(down.svh_off, down.n * 2), &io, rows, down.n, compute)?;
        // SAFETY: pairs are unique draw indices into the existing combine plane.
        return unsafe { k::moe_scatter(dn, &io, &pair_ids, rows, down.n, compute) };
    }
    let proj = |p: &crate::qwen4::weights::ProjGeom, src: &DeviceSlice, dst: &DeviceSlice| {
        let suh = at(p.suh_off, p.k * 2);
        let trel = at(p.trel_off, p.trel_b);
        if !exl3::try_pf_fused(exl3::PfInput::Had(src, &suh), &trel, &xh, &tmp, scratch.w_q8(),
            rows, p.k, p.n, p.rate, compute)? {
            exl3::had_in_pf(src, &suh, &xh, rows, p.k, compute)?;
            exl3::gemm_pf(&trel, &xh, &tmp, rows, p.k, p.n, p.rate, compute)?;
        }
        exl3::had_out_pf(&tmp, &at(p.svh_off, p.n * 2), dst, rows, p.n, compute)
    };
    proj(gate, &io, &gu.range(0, narrow))?;
    proj(up, &io, &gu.range(narrow, narrow))?;
    exl3::swiglu_split(&act, &gu, rows * gate.n, rows, gate.n, compute)?;
    proj(down, &act, &io)?;
    // SAFETY: pairs are unique draw indices into the existing combine plane.
    unsafe { k::moe_scatter(dn, &io, &pair_ids, rows, down.n, compute) }
}

/// One expert's gate/up/down chain from its bank slot into `dn_s` (unweighted;
/// the caller's `moe_combine` applies the router weights and the shared term).
#[expect(clippy::too_many_arguments, reason = "one expert pass over the scratch planes")]
pub(super) fn expert_chain(
    bank: &DeviceSlice,
    base: usize,
    geom: &ExpertGeom,
    x: &DeviceSlice,
    xh: &DeviceSlice,
    xd: &DeviceSlice,
    gu: &DeviceSlice,
    act: &DeviceSlice,
    t1: &DeviceSlice,
    t2: &DeviceSlice,
    dn_s: &DeviceSlice,
    stream: &CudaStream,
) -> Result<()> {
    let at = |off: usize, len: usize| bank.range(base + off, len);
    let g = &geom.gate;
    let u = &geom.up;
    let d = &geom.down;
    let nky = nky_of(g.k);

    // gate: had -> gemv -> had_out into gu[0..n)
    exl3::had_in(x, &at(g.suh_off, g.k * 2), xh, g.k, stream)?;
    exl3::gemv_m1(&at(g.trel_off, g.trel_b), xh, t1, g.k, g.n, g.rate, nky, stream)?;
    exl3::had_out(t1, &at(g.svh_off, g.n * 2), gu, g.n, nky, g.n, stream)?;
    // up: had -> gemv -> had_out into gu[n..2n)
    exl3::had_in(x, &at(u.suh_off, u.k * 2), xh, u.k, stream)?;
    exl3::gemv_m1(&at(u.trel_off, u.trel_b), xh, t1, u.k, u.n, u.rate, nky, stream)?;
    exl3::had_out(t1, &at(u.svh_off, u.n * 2), &gu.range(g.n * 4, g.n * 4), u.n, nky, u.n, stream)?;
    // swiglu over the adjacent halves
    exl3::swiglu_pair(act, gu, 1, g.n, stream)?;
    // down
    exl3::had_in(act, &at(d.suh_off, d.k * 2), xd, d.k, stream)?;
    exl3::gemv_m1(&at(d.trel_off, d.trel_b), xd, t2, d.k, d.n, d.rate, nky, stream)?;
    exl3::had_out(t2, &at(d.svh_off, d.n * 2), dn_s, d.n, nky, d.n, stream)?;
    Ok(())
}

/// ids D2H through the pinned ring (one small sync).
pub(super) fn d2h_i32(
    ids: &DeviceSlice,
    n: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<Vec<i32>> {
    let block = ring.alloc(n * 4)?;
    // `ids` is a live device buffer of n i32; the sync below bounds the
    // copy's lifetime before the ring is rewound.
    sys::memcpy_async(
        block.ptr().cast(),
        ids.as_const_ptr().cast(),
        n * 4,
        sys::MEMCPY_D2H,
        stream.raw(),
    )?;
    stream.synchronize()?;
    let v = block.as_slice()[..n * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect();
    ring.note_stream_synced(stream);
    ring.reset();
    Ok(v)
}

/// Copy one expert's nine pieces from the checkpoint mmaps into a pinned
/// slot-sized block (pure host bandwidth; the piece layout is the slot's).
/// Returns `Ok(true)` when read from checkpoint mmaps (SSD/page-cache),
/// or `Ok(false)` when satisfied from the preloaded host-RAM copy.
pub(crate) fn fill_block(
    md: &ModelDir,
    sources: &ExpertSources,
    geom: &ExpertGeom,
    layer: u32,
    expert: u32,
    host: &mut [u8],
) -> Result<bool> {
    let pieces = sources.get(layer, expert);
    if let Some(image) = sources.preloaded(layer, expert).filter(|image| image.len() == host.len()) {
        host.copy_from_slice(image);
        return Ok(false);
    }
    let offs = [
        geom.gate.trel_off,
        geom.up.trel_off,
        geom.down.trel_off,
        geom.gate.suh_off,
        geom.gate.svh_off,
        geom.up.suh_off,
        geom.up.svh_off,
        geom.down.suh_off,
        geom.down.svh_off,
    ];
    for (i, e) in pieces.iter().enumerate() {
        let src = md.data(e)?;
        let off = offs[i];
        let end = off + src.len();
        if end > host.len() {
            return Err(Error::Format(format!(
                "expert {layer}/{expert} piece {i} overflows its slot"
            )));
        }
        host[off..end].copy_from_slice(src);
    }
    Ok(true)
}
