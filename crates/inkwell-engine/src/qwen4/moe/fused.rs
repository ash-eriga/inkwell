use super::{Weights, ExpertSources, DeviceSlice, ExpertGeom, Route, PinnedRing, CudaStream, CudaEvent, Scratch, Dp, Result, NP_MAX, MAX_FILL_CHUNKS, ChunkSink, stage_fills, stage_fills_streaming, k};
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
    let policy = inkwell_core::runtime_config::RuntimeConfig::global()?.qwen4().moe_policy;
    if !route.fills.is_empty() && !evs.is_empty() && !route.staged {
        let mask = route.fill_mask();
        let has_hit = mask.contains(&false);
        let has_inflight = !route.inflight_slots.is_empty();
        let mut slot = 0usize;
        if has_hit {
            let prep = prepare_wave(geom, route, rows, n_use, policy, scratch, ring, Some((&mask, false)))?;
            let slice = descriptors.range(slot * stride, stride);
            slot += 1;
            if has_inflight {
                // Keep `ev` pointing at prefetch_layer's completion event.
                prep.upload(&slice, compute)?;
            } else {
                // Upload descriptor ahead of fill DMAs on the H2D stream so it
                // never starves behind them on the lower-priority compute stream.
                prep.upload(&slice, h2d)?;
                ring.mark_h2d();
                ev.record(h2d)?;
                compute.wait_event(ev)?;
                ring.mark_fenced();
            }
            launch_wave(bank, geom, x, dn, rows, n_use, scratch, ring, compute, &slice, &prep)?;
        }
        if has_inflight {
            let inf_mask: Vec<bool> = route.slots.iter()
                .map(|s| route.inflight_slots.contains(s))
                .collect();
            if inf_mask.contains(&true) {
                let prep = prepare_wave(geom, route, rows, n_use, policy, scratch, ring, Some((&inf_mask, true)))?;
                let slice = descriptors.range(slot * stride, stride);
                slot += 1;
                prep.upload(&slice, compute)?;
                compute.wait_event(ev)?;
                ring.mark_fenced();
                launch_wave(bank, geom, x, dn, rows, n_use, scratch, ring, compute, &slice, &prep)?;
            }
        }
        let max_chunks = (1 + MAX_FILL_CHUNKS).saturating_sub(slot).max(1);
        let mut fills = route.fills.clone();
        let direct_count = sources.sort_fills_by_tier(layer, &mut fills);
        let target_chunks = if fills.len() <= 3 && (direct_count == 0 || direct_count == fills.len()) {
            1
        } else if fills.len() <= 8 {
            max_chunks.min(2)
        } else {
            max_chunks
        };
        let mut sink = ChunkSink::new_tiered(&fills, direct_count, evs, h2d, target_chunks);
        let mut waves = Vec::with_capacity(sink.chunks().len());
        for chunk in sink.chunks() {
            let chunk_mask: Vec<bool> = route.slots.iter()
                .map(|s| chunk.iter().any(|&(_, slot)| slot == *s))
                .collect();
            let prep = prepare_wave(geom, route, rows, n_use, policy, scratch, ring, Some((&chunk_mask, true)))?;
            let slice = descriptors.range(slot * stride, stride);
            // Upload every chunk's descriptors ahead of the fill DMAs in the
            // same H2D stream so each chunk's completion event covers them.
            prep.upload(&slice, h2d)?;
            ring.mark_h2d();
            waves.push((prep, slice));
            slot += 1;
        }
        stage_fills_streaming(w, sources, bank, geom.total, geom, layer, &fills, ring, h2d, dp,
            route.scan, Some(&mut sink), |ci, ring| {
                compute.wait_event(&evs[ci])?;
                let (prep, slice) = &waves[ci];
                launch_wave(bank, geom, x, dn, rows, n_use, scratch, ring, compute, slice, prep)
            })?;
        ring.mark_fenced();
        let chunks = sink.finish()?;
        debug_assert_eq!(chunks.len(), waves.len());
        return Ok(());
    }
    let prep = prepare_wave(geom, route, rows, n_use, policy, scratch, ring, None)?;
    let slice = descriptors.range(0, stride);
    if !route.has_pending_transfers() {
        prep.upload(&slice, compute)?;
    } else {
        prep.upload(&slice, h2d)?;
        ring.mark_h2d();
        if !route.staged && !route.fills.is_empty() {
            stage_fills(w, sources, bank, geom.total, geom, layer, &route.fills, ring, h2d, dp,
                route.scan, None)?;
        }
        ev.record(h2d)?;
        compute.wait_event(ev)?;
        ring.mark_fenced();
    }
    launch_wave(bank, geom, x, dn, rows, n_use, scratch, ring, compute, &slice, &prep)
}
