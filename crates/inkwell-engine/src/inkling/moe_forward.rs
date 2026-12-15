use inkwell_core::Result;
use inkwell_cuda::{exl3, sys, CudaEvent, CudaStream, DeviceSlice};
use super::InklingEngine;
use super::ffi::{inkwell_moe_gather2, inkwell_exl3_dp_resolve, inkwell_exl3_dp_fill, inkwell_exl3_dp_stage};
use super::profile::{PROF_GPU, G_FUSED_VISITS, G_CHAIN_VISITS};
use super::weights::{erng, ExpertGeom};
use super::staging::{ST_SLOTS, ST_RATES, Stage};
use super::scratch::Scratch;
use super::residency::ExpertPool;
use super::helpers::{fused_dev_pager, FUSED_MOE};

impl InklingEngine {

    /// Resident-dispatch expert pipeline: the router ids never reach the
    /// host, the descriptor tables resolve every expert to its pool slot or
    /// zero-copy blob on device. `ring` indexes the per-visit pager rings
    /// (the visit's kv ring slot, stable across graph replays); `timing` is
    /// false inside a full-visit capture, where piece-event records would
    /// poison the events.
    #[expect(clippy::too_many_arguments, reason = "one linear expert pipeline; the args are the pipeline's stages")]
    #[expect(clippy::fn_params_excessive_bools, reason = "the timing gate mirrors the capture state the caller knows")]
    pub(super) fn moe_forward_desc(
        pool: &mut ExpertPool,
        sc: &Scratch,
        layer_ix: usize,
        situ_beta: f32,
        situ_linear_beta: f32,
        ids_dev: &DeviceSlice,
        w8: &DeviceSlice,
        ring: usize,
        stream: &CudaStream,
        ev_gu_t: &CudaEvent,
        ev_dn_t: &CudaEvent,
        timing: bool,
    ) -> Result<()> {
        G_FUSED_VISITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let g0 = &pool.geom[layer_ix][0];
        #[expect(clippy::cast_ptr_alignment, reason = "table allocs are 256-byte aligned")]
        let rtab = pool.desc_rows.as_ptr().cast::<u64>();
        let ttab = pool.desc_rates.as_ptr();
        // SAFETY: the id table holds 8 valid expert indices for this layer;
        // the descriptor tables cover all 128 experts of every layer and the
        // scratch buffers are the 576 B / 48 B / 12 KiB tables the gemv ABI
        // expects.
        unsafe {
            #[expect(clippy::cast_ptr_alignment, reason = "table allocs are 256-byte aligned")]
            inkwell_moe_gather2(
                ids_dev.as_const_ptr().cast(),
                rtab.add(layer_ix * 128 * 9),
                sc.slots_dev.as_f32().cast::<u64>(),
                ttab.add(layer_ix * 128 * 8),
                sc.rates_dev.as_f32().cast::<u8>(),
                sc.moe_descs.as_f32().cast::<u64>(),
                stream.raw(),
            );
        }
        if fused_dev_pager()
            // the resolve kernel's shared tag array covers DP_NS_MAX slots;
            // a larger pool simply stays on the zero-copy blob path
            && pool.n_slots <= 2048
        {
            // device pager, all on the compute stream inside the visit
            // graph: the resolve claims slots (hits) or marks a pending
            // slot per miss, the stage kernel repoints the per-visit tables
            // at every slotted expert (hits AND pending misses), and the
            // fill kernel bulk-copies each miss's pinned host blob into its
            // pending slot before flipping its tag — stream order puts the
            // gemv behind every fill it depends on, so a miss costs one
            // fast contiguous DMA instead of a scattered zero-copy read
            // plus the host pump's duplicate fill.
            let nslots = i32::try_from(pool.nsl[layer_ix]).unwrap_or(1);
            let slot_base = i32::try_from(pool.base[layer_ix]).unwrap_or(0);
            let key_base = i32::try_from(layer_ix * 128).unwrap_or(0);
            let ring_i = i32::try_from(ring).unwrap_or(0);
            let stride_l = pool.strides[layer_ix] as u64;
            let cnt_off = pool.n_slots * 4;
            let n_keys = pool.geom.len() * 128;
            let mm_off = cnt_off + n_keys * 4;
            // SAFETY: the pager state covers n_slots tags + n_keys counters
            // + 128 rings of 8 map/miss entries, plus the per-slot fill
            // counters and stats; the descriptor tables cover every (layer,
            // expert); all pointers are live for the launch, and the ring
            // index is the visit's kv ring slot, unique among queued visits.
            unsafe {
                inkwell_exl3_dp_resolve(
                    ids_dev.as_const_ptr().cast(),
                    pool.dp.as_f32().add(pool.base[layer_ix] as usize).cast::<i32>(),
                    pool.dp.as_f32().add(cnt_off / 4).cast::<i32>(),
                    pool.dp.as_f32().add(mm_off / 4).cast::<i32>(),
                    pool.dp.as_f32().add(mm_off / 4).cast::<i32>(),
                    nslots,
                    slot_base,
                    key_base,
                    ring_i,
                    pool.pctl.as_f32().cast::<i32>(),
                    #[expect(clippy::cast_ptr_alignment, reason = "counter allocs are 256-byte aligned")]
                    pool.hm.as_f32().cast::<u64>(),
                    stream.raw(),
                );
                inkwell_exl3_dp_stage(
                    rtab.add(layer_ix * 128 * 9),
                    ids_dev.as_const_ptr().cast(),
                    pool.dp.as_f32().add(mm_off / 4).cast::<i32>(),
                    #[expect(clippy::cast_ptr_alignment, reason = "table allocs are 256-byte aligned")]
                    sc.slots_dev.as_f32().cast::<u64>(),
                    #[expect(clippy::cast_ptr_alignment, reason = "table allocs are 256-byte aligned")]
                    sc.moe_descs.as_f32().cast::<u64>(),
                    pool.cache.as_ptr(),
                    pool.reg_off[layer_ix],
                    stride_l,
                    slot_base,
                    ring_i,
                    stream.raw(),
                );
                inkwell_exl3_dp_fill(
                    rtab.add(layer_ix * 128 * 9),
                    ids_dev.as_const_ptr().cast(),
                    pool.dp.as_f32().add(mm_off / 4).cast::<i32>(),
                    pool.dp.as_f32().cast::<i32>(),
                    pool.pctl.as_f32().cast::<i32>(),
                    pool.cache.as_ptr(),
                    pool.reg_off[layer_ix],
                    stride_l,
                    #[expect(clippy::cast_ptr_alignment, reason = "counter allocs are 256-byte aligned")]
                    pool.bytes_tab.as_f32().cast::<u64>(),
                    #[expect(clippy::cast_ptr_alignment, reason = "counter allocs are 256-byte aligned")]
                    pool.fill_bytes.as_f32().cast::<u64>(),
                    key_base,
                    slot_base,
                    16,
                    ring_i,
                    stream.raw(),
                );
            }
        }
        Self::moe_fused_launch(sc, g0, w8, situ_beta, situ_linear_beta, stream, ev_gu_t, ev_dn_t, &pool.ev_dn, &pool.ev_cd, false, false, timing)
    }

    /// Router output -> experts: pool stage (LFU resolve + H2D fills on the
    /// high-priority stream), gate/up gemvs, situ, down gemvs, weighted sum.
    /// Weights are read from VRAM pool slots; an expert the pager could not
    /// slot falls back to its pinned host blob (zero-copy, the pre-pool path).
    #[expect(clippy::too_many_arguments, reason = "one linear expert pipeline; the args are the pipeline's stages")]
    #[expect(clippy::too_many_lines, reason = "one linear expert pipeline; splitting it would hide the data flow")]
    pub(super) fn moe_forward(
        pool: &mut ExpertPool,
        sc: &Scratch,
        stage: &Stage,
        layer_ix: usize,
        situ_beta: f32,
        situ_linear_beta: f32,
        ids: &[i32],
        w8: &DeviceSlice,
        stream: &CudaStream,
        ev_gu_t: &CudaEvent,
        ev_dn_t: &CudaEvent,
    ) -> Result<()> {
        let ids_u: Vec<u32> = ids.iter().map(|&e| u32::try_from(e).unwrap_or(0)).collect();
        let layer_u = u32::try_from(layer_ix).unwrap_or(0);
        let slots = pool.pager.resolve(layer_u, &ids_u);
        let fills = pool.pager.take_fills();
        let stride = pool.slot_stride;
        let cache_ptr = pool.cache.as_ptr();
        let h2d = pool.h2d.raw();
        // the fill stream must not lap the compute stream: a refill that
        // reuses a slot has to wait until every gemv queued behind the last
        // pool visit has read it
        pool.h2d.wait_event(&pool.ev_cd)?;
        // gate/up pieces first (the gemvs need them), down pieces behind so
        // their copies overlap the gate/up math
        for &(_, e, s) in &fills {
            let (eix, s_base) = (e as usize, s as usize * stride);
            let g = pool.geom[layer_ix][eix];
            let src = pool.host[layer_ix].as_const_ptr().wrapping_add(g.host_off + g.off[0]);
            let dst = cache_ptr.wrapping_add(s_base + g.off[0]);
            sys::memcpy_async(dst.cast(), src.cast(), g.down_off, sys::MEMCPY_H2D, h2d)?;
        }
        pool.ev_gu.record(&pool.h2d)?;
        for &(_, e, s) in &fills {
            let (eix, s_base) = (e as usize, s as usize * stride);
            let g = pool.geom[layer_ix][eix];
            let src = pool.host[layer_ix].as_const_ptr().wrapping_add(g.host_off + g.off[6]);
            let dst = cache_ptr.wrapping_add(s_base + g.off[6]);
            sys::memcpy_async(
                dst.cast(),
                src.cast(),
                g.bytes - g.down_off,
                sys::MEMCPY_H2D,
                h2d,
            )?;
            pool.staged_bytes += u64::try_from(g.bytes).unwrap_or(0);
        }
        pool.ev_dn.record(&pool.h2d)?;
        // Fused path: the multi-expert kernels address weights through
        // per-expert base pointers (pool slot, or the pinned host blob for
        // an expert the pager could not slot), so a miss reads zero-copy
        // inside the gemv instead of gating the visit on its staging copy.
        // Per-expert quant rates ride in a side table, so mixed-rate UD
        // experts take the fused launches too.
        let fused = FUSED_MOE.load(std::sync::atomic::Ordering::Relaxed) && ids.len() == 8;
        if fused {
            // chain semantics: the gate/up fills complete before the kernels
            // read pool slots; an expert the pager could not slot reads its
            // weights zero-copy from the pinned host blob, so the fills no
            // longer gate the launches. `INKWELL_FUSED_HOST=0` opts back out.
            let host_fallback =
                !inkwell_core::runtime_config::startup_var("INKWELL_FUSED_HOST").is_ok_and(|v| v == "0");
            if host_fallback {
                G_FUSED_VISITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                stream.wait_event(&pool.ev_gu)?;
                let g0 = &pool.geom[layer_ix][usize::try_from(ids[0]).unwrap_or(0)];
                let cache_base = pool.cache.as_ptr() as usize;
                // Per-row weight/scale pointers: row = expert*2 + proj for
                // gate/up (16 rows), expert for down (8 rows). An expert the
                // pager could not slot reads its weights zero-copy from the
                // pinned host blob inside the gemv (the chain path's
                // fallback), so the fused launches run every visit while the
                // copy engine stages its slot for later ones. The blob layout
                // offsets differ per rate, so each row carries its own
                // pointers instead of a shared expert base + offsets.
                let expert_base = |i: usize| -> usize {
                    let s = slots[i];
                    let g = &pool.geom[layer_ix][usize::try_from(ids[i]).unwrap_or(0)];
                    if s == inkwell_pager::NONE {
                        pool.host[layer_ix].as_const_ptr() as usize + g.host_off
                    } else {
                        cache_base + usize::try_from(s).unwrap_or(0) * stride
                    }
                };
                let mut rows = [0u64; 72];
                let mut rates = [0u8; 48];
                for (i, &eid) in ids.iter().enumerate() {
                    let g = &pool.geom[layer_ix][usize::try_from(eid).unwrap_or(0)];
                    let eb = expert_base(i);
                    // De-interleaved row layout (gates 0..7, ups 8..15; suh /
                    // svh / rate tables in the same order) so the fused
                    // gemv's had_in outputs read as two slot-major planes —
                    // the layout the patched-cubin gemv consumes. Row r's
                    // rate pair lives at rates[2 * r].
                    rows[i] = (eb + g.off[0]) as u64;
                    rows[8 + i] = (eb + g.off[3]) as u64;
                    rows[16 + i] = (eb + g.off[1]) as u64;
                    rows[24 + i] = (eb + g.off[4]) as u64;
                    rows[32 + i] = (eb + g.off[2]) as u64;
                    rows[40 + i] = (eb + g.off[5]) as u64;
                    rows[48 + i] = (eb + g.off[6]) as u64;
                    rows[56 + i] = (eb + g.off[7]) as u64;
                    rows[64 + i] = (eb + g.off[8]) as u64;
                    rates[2 * i] = g.gate.rate.ka;
                    rates[2 * i + 1] = u8::from(g.gate.rate.halfk);
                    rates[2 * (8 + i)] = g.up.rate.ka;
                    rates[2 * (8 + i) + 1] = u8::from(g.up.rate.halfk);
                    rates[32 + 2 * i] = g.down.rate.ka;
                    rates[32 + 2 * i + 1] = u8::from(g.down.rate.halfk);
                }
                stage.write_u64s(ST_SLOTS, &rows);
                sys::memcpy_async(
                    sc.slots_dev.as_ptr().cast(),
                    stage.src(ST_SLOTS).cast(),
                    576,
                    sys::MEMCPY_H2D,
                    stream.raw(),
                )?;
                stage.write_bytes(ST_RATES, &rates);
                sys::memcpy_async(
                    sc.rates_dev.as_ptr().cast(),
                    stage.src(ST_RATES).cast(),
                    48,
                    sys::MEMCPY_H2D,
                    stream.raw(),
                )?;
                // The patched-cubin gemv stages index the master-format desc
                // tables by expert id (route_out[8..16]); build them on
                // device from the pool's per-layer tables like the resident
                // path does (this also rewrites slots_dev/rates_dev with
                // the same pointers the host build above produced).
                #[expect(clippy::cast_ptr_alignment, reason = "table allocs are 256-byte aligned")]
                unsafe {
                    inkwell_moe_gather2(
                        sc.route_out.as_f32().add(8).cast::<i32>(),
                        pool.desc_rows.as_ptr().cast::<u64>().add(layer_ix * 128 * 9),
                        sc.slots_dev.as_f32().cast::<u64>(),
                        pool.desc_rates.as_ptr().add(layer_ix * 128 * 8),
                        sc.rates_dev.as_f32().cast::<u8>(),
                        sc.moe_descs.as_f32().cast::<u64>(),
                        stream.raw(),
                    );
                }
                Self::moe_fused_launch(sc, g0, w8, situ_beta, situ_linear_beta, stream, ev_gu_t, ev_dn_t, &pool.ev_dn, &pool.ev_cd, true, true, true)?;
                return Ok(());
            }
        }
        // hit experts first: their weights are already resident, so their
        // gemvs run while the copy engine fills the misses; only a missing
        // expert's own kernels queue behind its fill
        G_CHAIN_VISITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let miss_ids: Vec<u32> = fills.iter().map(|&(_, e, _)| e).collect();
        for wait in [false, true] {
            if wait {
                stream.wait_event(&pool.ev_gu)?;
            }
            for (sl, &eid) in ids.iter().enumerate() {
                let eix = usize::try_from(eid).unwrap_or(0);
                if miss_ids.contains(&(u32::try_from(eix).unwrap_or(u32::MAX))) != wait {
                    continue;
                }
                let g = pool.geom[layer_ix][eix];
                // cache slot, or the pinned host blob when the pager ran dry
                let host = slots[sl] == inkwell_pager::NONE;
                let x_off = if host { g.host_off } else { slots[sl] as usize * stride };
                let blob = if host { &pool.host[layer_ix] } else { &pool.cache };
                let gu_g = erng(&sc.gu, sl * 2304, 1152);
                let suh = blob.range(x_off + g.off[1], ExpertGeom::suh_bytes(&g.gate));
                exl3::had_in(&sc.fcur_n, &suh, &sc.xh, g.gate.k, stream)?;
                let trel = blob.range(x_off + g.off[0], g.gate.trel_bytes());
                exl3::gemv_m1(&trel, &sc.xh, &sc.t, g.gate.k, g.gate.n, g.gate.rate, g.gate.nky, stream)?;
                let svh = blob.range(x_off + g.off[2], ExpertGeom::svh_bytes(&g.gate));
                exl3::had_out(&sc.t, &svh, &gu_g, g.gate.n, g.gate.nky, g.gate.n, stream)?;
                let gu_u = erng(&sc.gu, sl * 2304 + 1152, 1152);
                let suh = blob.range(x_off + g.off[4], ExpertGeom::suh_bytes(&g.up));
                exl3::had_in(&sc.fcur_n, &suh, &sc.xh, g.up.k, stream)?;
                let trel = blob.range(x_off + g.off[3], g.up.trel_bytes());
                exl3::gemv_m1(&trel, &sc.xh, &sc.t, g.up.k, g.up.n, g.up.rate, g.up.nky, stream)?;
                let svh = blob.range(x_off + g.off[5], ExpertGeom::svh_bytes(&g.up));
                exl3::had_out(&sc.t, &svh, &gu_u, g.up.n, g.up.nky, g.up.n, stream)?;
            }
        }
        let gpu = PROF_GPU.load(std::sync::atomic::Ordering::Relaxed);
        if gpu {
            ev_gu_t.record(stream)?;
        }
        // hidden = situ(gate, up) for all 8 slots, then the down projections
        exl3::situ_pair(&sc.gu, None, &sc.hid, situ_beta, situ_linear_beta, 1152, 8, stream)?;
        for wait in [false, true] {
            if wait {
                stream.wait_event(&pool.ev_dn)?;
            }
            for (sl, &eid) in ids.iter().enumerate() {
                let eix = usize::try_from(eid).unwrap_or(0);
                if miss_ids.contains(&(u32::try_from(eix).unwrap_or(u32::MAX))) != wait {
                    continue;
                }
                let g = pool.geom[layer_ix][eix];
                let host = slots[sl] == inkwell_pager::NONE;
                let x_off = if host { g.host_off } else { slots[sl] as usize * stride };
                let blob = if host { &pool.host[layer_ix] } else { &pool.cache };
                let hid_s = erng(&sc.hid, sl * 1152, 1152);
                let suh = blob.range(x_off + g.off[7], ExpertGeom::suh_bytes(&g.down));
                exl3::had_in(&hid_s, &suh, &sc.xh, g.down.k, stream)?;
                let trel = blob.range(x_off + g.off[6], g.down.trel_bytes());
                exl3::gemv_m1(&trel, &sc.xh, &sc.t, g.down.k, g.down.n, g.down.rate, g.down.nky, stream)?;
                let svh = blob.range(x_off + g.off[8], ExpertGeom::svh_bytes(&g.down));
                exl3::had_out(&sc.t, &svh, &erng(&sc.dn, sl * 2304, 2304), 2304, g.down.nky, 2304, stream)?;
            }
        }
        if gpu {
            ev_dn_t.record(stream)?;
        }
        exl3::expert_wsum(&sc.dn, w8, None, &sc.moe_out, 2304, 8, stream)?;
        pool.ev_cd.record(stream)?;
        Ok(())
    }
}
