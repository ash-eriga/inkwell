use super::{Dp, DeviceSlice, ExpertGeom, Scratch, CudaStream, Result, k, profile, exl3, ExpertSources};

/// The routed half of one `MoE` layer on the device pager: the route kernel
/// dedupes the draws into items, resolves a bank slot per item (LFU over
/// the layer's region) and marks pending slots; the fill kernel copies each
/// miss's pinned pool blob into its slot in-stream; the fused launches then
/// run straight off the device-built descriptor planes. No host sync, no
/// host staging: the host only enqueues.
///
/// # Errors
/// [`Error::Cuda`] on a launch failure.
#[expect(
    clippy::too_many_arguments,
    reason = "the engine context (pager, bank, geometry, scratch) is one coherent bundle"
)]
pub fn experts_forward_dp(
    dp: &Dp,
    bank: &DeviceSlice,
    layer: u32,
    geom: &ExpertGeom,
    ids: &DeviceSlice,
    x: &DeviceSlice,
    dn: &DeviceSlice,
    rows: usize,
    n_use: usize,
    scratch: &Scratch,
    compute: &CudaStream,
) -> Result<()> {
    let d = rows * n_use;
    let islot = scratch.all("moe_islot");
    let ipairs = scratch.all("moe_ipairs");
    let inp = scratch.all("moe_inp");
    let iexp = scratch.all("moe_iexp");
    let imiss = scratch.all("moe_imiss");
    let seg = scratch.all("moe_seg");
    let per_layer = dp.per_layer();
    let slot_base = layer as usize * per_layer;
    let key_base = layer as usize * dp.n_expert();
    k::dp_route(
        ids,
        &dp.tag_region(layer),
        &dp.cnt(),
        &dp.pctl(),
        &islot,
        &ipairs,
        &inp,
        &iexp,
        &imiss,
        &seg,
        d,
        n_use,
        per_layer,
        slot_base,
        key_base,
        compute,
    )?;
    k::dp_fill(
        &dp.blob_tab(),
        &iexp,
        &imiss,
        &inp,
        &islot,
        &dp.tags(),
        &dp.pctl(),
        bank,
        dp.slot_bytes(),
        key_base,
        Dp::parts(),
        d,
        compute,
    )?;
    profile::mark("moe_fill", compute)?;
    let gu = scratch.all("moe_gu");
    let xh = scratch.all("moe_xh");
    let act = scratch.all("moe_act");
    let (g, u, dwn) = (&geom.gate, &geom.up, &geom.down);
    let gu_offs = [
        g.trel_off, g.suh_off, g.svh_off, u.trel_off, u.suh_off, u.svh_off,
    ];
    let d_offs = [dwn.trel_off, dwn.suh_off, dwn.svh_off];
    // one launch per np class (the device scatter's segments); the grid
    // covers the draw upper bound and the kernel's segment count gates the
    // overshoot blocks. M=1 draws 8 distinct experts, so the np>1 classes
    // are always empty there.
    let np_max = if rows == 1 { 1 } else { 4 };
    for np in 1..=np_max {
        k::moe_gate_up(
            bank,
            dp.slot_bytes(),
            &islot,
            &ipairs,
            &inp,
            &seg,
            np,
            x,
            &gu,
            &xh,
            d,
            rows,
            n_use,
            g.k,
            g.n,
            g.rate,
            gu_offs,
            compute,
        )?;
    }
    exl3::swiglu_pair(&act, &gu, d, g.n, compute)?;
    profile::mark("moe_gu", compute)?;
    for np in 1..=np_max {
        k::moe_down(
            bank,
            dp.slot_bytes(),
            &islot,
            &ipairs,
            &inp,
            &seg,
            np,
            &act,
            dn,
            d,
            rows,
            n_use,
            dwn.k,
            dwn.n,
            dwn.rate,
            d_offs,
            compute,
        )?;
    }
    Ok(())
}

impl ExpertSources {
    pub(in crate::qwen4) fn set_pending_kv_bytes(&self, bytes: usize) {
        if let Some(cache) = &self.smart {
            cache.lock().expect("smart cache poisoned").set_pending_kv_bytes(bytes);
        }
    }

    pub(in crate::qwen4) fn residency(&self) -> (usize, usize) {
        let count = self.smart.as_ref().map_or(0, |s| s.lock().expect("smart cache poisoned").resident());
        (count.saturating_add(self.preloaded.len()).min(self.pieces.len()), self.pieces.len())
    }

    pub(in crate::qwen4) fn log_residency(&self, pager: &inkwell_pager::Pager) {
        if let Some(cache) = &self.smart {
            let (gpu, shared, host, target, pool, pinned) =
                cache.lock().expect("smart cache poisoned").audit(pager.resident_keys());
            let unique = gpu + host - shared;
            let exclusive = pager.fixed_resident();
            eprintln!("moe_residency: union={unique}/{} gpu={gpu} exclusive={exclusive}/{} host={host} shared={shared} target={target} pool={pool} pinned={pinned} gpu_hits={} gpu_misses={}",
                self.pieces.len(), self.exclusive_slots, pager.hits, pager.misses);
        }
    }
}
