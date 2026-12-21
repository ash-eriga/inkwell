use super::{Weights, ExpertSources, DeviceSlice, ExpertGeom, Route, PinnedRing, CudaStream, CudaEvent, Scratch, Dp, Result, NP_MAX, MAX_FILL_CHUNKS, ChunkSink, stage_fills, k};
use super::wave::{launch_wave, prepare_wave};

/// Descriptor slot stride for one fused wave: the maximum encoded size of a
/// `rows`-row wave (every pair its own NP-class item).
fn desc_stride(rows: usize) -> usize {
    (rows * k::N_EXPERT_USE * (2 + NP_MAX) + 2 * NP_MAX) * 4
}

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
    evs: &[CudaEvent],
    scratch: &Scratch,
    dp: Option<&Dp>,
) -> Result<()> {
    let descriptors = scratch.all("moe_host_desc");
    let stride = desc_stride(rows);
    if rows <= 5 && !route.fills.is_empty() && !evs.is_empty() && !route.staged {
        let mask = route.fill_mask();
        let mut slot = 0usize;
        if mask.contains(&false) {
            let prep = prepare_wave(geom, route, rows, n_use, scratch, ring, Some((&mask, false)))?;
            let slice = descriptors.range(slot * stride, stride);
            slot += 1;
            // Descriptor and fill copies share the copy engine; a descriptor
            // copy on the lower-priority compute stream would starve behind
            // the high-priority H2D stream until every fill finished.
            prep.upload(&slice, h2d)?;
            ev.record(h2d)?;
            compute.wait_event(ev)?;
            launch_wave(bank, geom, x, dn, rows, n_use, scratch, ring, compute, &slice, &prep)?;
        }
        let mut fills = route.fills.clone();
        sources.sort_fills_by_tier(layer, &mut fills);
        let mut sink = ChunkSink::new(&fills, evs, h2d, MAX_FILL_CHUNKS);
        let mut waves = Vec::with_capacity(sink.slots().len());
        for chunk_slots in sink.slots() {
            let chunk_mask: Vec<bool> = route.slots.iter()
                .map(|slot| chunk_slots.contains(slot))
                .collect();
            let prep = prepare_wave(geom, route, rows, n_use, scratch, ring, Some((&chunk_mask, true)))?;
            let slice = descriptors.range(slot * stride, stride);
            // Upload every chunk's descriptors ahead of the fill DMAs in the
            // same H2D stream so each chunk's completion event covers them.
            prep.upload(&slice, h2d)?;
            waves.push((prep, slice));
            slot += 1;
        }
        stage_fills(w, sources, bank, geom.total, geom, layer, &fills, ring, h2d, dp,
            route.scan, Some(&mut sink))?;
        let chunks = sink.finish()?;
        debug_assert_eq!(chunks.len(), waves.len());
        for (i, (prep, slice)) in waves.iter().enumerate() {
            compute.wait_event(&evs[i])?;
            launch_wave(bank, geom, x, dn, rows, n_use, scratch, ring, compute, slice, prep)?;
        }
        return Ok(());
    }
    let prep = prepare_wave(geom, route, rows, n_use, scratch, ring, None)?;
    let slice = descriptors.range(0, stride);
    if route.fills.is_empty() && route.inflight_slots.is_empty() {
        prep.upload(&slice, compute)?;
    } else {
        prep.upload(&slice, h2d)?;
        if !route.staged && !route.fills.is_empty() {
            stage_fills(w, sources, bank, geom.total, geom, layer, &route.fills, ring, h2d, dp,
                route.scan, None)?;
        }
        ev.record(h2d)?;
        compute.wait_event(ev)?;
    }
    launch_wave(bank, geom, x, dn, rows, n_use, scratch, ring, compute, &slice, &prep)
}
