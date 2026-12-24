use super::{CudaStream, DeviceSlice, Error, Result, dim, inkwell_exl3_cache_resolve, inkwell_exl3_expert_wsum, inkwell_exl3_kslot_resolve, inkwell_exl3_moe_ccopy, inkwell_exl3_moe_stage, inkwell_exl3_situ_pair, inkwell_exl3_swiglu_pair, inkwell_exl3_swiglu_split};

/// `MoE` expert staging into the staging arena; one block per slot-projection
/// pair.
///
/// # Errors
/// [`Error::Invalid`] on bad shapes, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn moe_stage(
    descs_g: &DeviceSlice,
    descs_u: &DeviceSlice,
    descs_d: &DeviceSlice,
    ids: &DeviceSlice,
    staging: &DeviceSlice,
    sdescs_g: &DeviceSlice,
    sdescs_u: &DeviceSlice,
    sdescs_d: &DeviceSlice,
    trel_tiles: usize,
    blob: &ExpertBlobBytes,
    stage_proj: usize,
    nslots: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_moe_stage";
    let (trel_tiles, stage_proj, nslots) = (
        i64::try_from(trel_tiles)
            .map_err(|_| Error::Invalid(format!("{ctx}: trel_tiles overflow")))?,
        i64::try_from(stage_proj)
            .map_err(|_| Error::Invalid(format!("{ctx}: stage_proj overflow")))?,
        dim(ctx, "nslots", nslots)?,
    );
    // SAFETY: slices are live device buffers laid out per the pager contract.
    unsafe {
        inkwell_exl3_moe_stage(
            descs_g.as_const_ptr().cast(),
            descs_u.as_const_ptr().cast(),
            descs_d.as_const_ptr().cast(),
            ids.as_const_ptr().cast(),
            staging.as_ptr(),
            sdescs_g.as_ptr().cast(),
            sdescs_u.as_ptr().cast(),
            sdescs_d.as_ptr().cast(),
            trel_tiles,
            blob.suh_b_gu,
            blob.svh_b_gu,
            blob.suh_b_d,
            blob.svh_b_d,
            stage_proj,
            nslots,
            stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// suh/svh byte extents of the three expert projections (gate/up share one
/// input width; down has its own).
#[derive(Debug, Clone, Copy)]
pub struct ExpertBlobBytes {
    /// gate/up suh bytes
    pub suh_b_gu: i32,
    /// gate/up svh bytes
    pub svh_b_gu: i32,
    /// down suh bytes
    pub suh_b_d: i32,
    /// down svh bytes
    pub svh_b_d: i32,
}

/// Per-layer LFU cache resolve (uniform slots).
///
/// # Errors
/// [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
#[allow(clippy::fn_params_excessive_bools, reason = "force_direct mirrors the kernel flag")]
pub fn cache_resolve(
    ids: &DeviceSlice,
    tag: &DeviceSlice,
    map: &DeviceSlice,
    miss: &DeviceSlice,
    cnt: &DeviceSlice,
    nslots: usize,
    k: usize,
    ptag: Option<&DeviceSlice>,
    pready: Option<&DeviceSlice>,
    pf_hit: Option<&DeviceSlice>,
    pnexp: Option<&DeviceSlice>,
    key_base: i32,
    force_direct: bool,
    hm: Option<&DeviceSlice>,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_cache_resolve";
    if k == 0 || k > 256 {
        return Err(Error::Invalid(format!("{ctx}: k {k} outside 1..=256")));
    }
    let (nslots, k) = (dim(ctx, "nslots", nslots)?, dim(ctx, "k", k)?);
    // SAFETY: slices are live device buffers per the pager contract; the
    // optional pointers are null when the feature is off.
    unsafe {
        inkwell_exl3_cache_resolve(
            ids.as_const_ptr().cast(),
            tag.as_ptr().cast(),
            map.as_ptr().cast(),
            miss.as_ptr().cast(),
            cnt.as_ptr().cast(),
            nslots,
            k,
            ptag.map_or(std::ptr::null(), DeviceSlice::as_const_ptr).cast(),
            pready.map_or(std::ptr::null(), DeviceSlice::as_const_ptr).cast(),
            pf_hit.map_or(std::ptr::null_mut(), DeviceSlice::as_ptr).cast(),
            pnexp.map_or(std::ptr::null(), DeviceSlice::as_const_ptr).cast(),
            key_base,
            i32::from(force_direct),
            hm.map_or(std::ptr::null_mut(), DeviceSlice::as_ptr).cast(),
            stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// Variable-size kslot resolve over the granule arena.
///
/// # Errors
/// [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
#[allow(clippy::fn_params_excessive_bools, reason = "force_direct mirrors the kernel flag")]
pub fn kslot_resolve(
    ids: &DeviceSlice,
    soff: &DeviceSlice,
    tag: &DeviceSlice,
    map: &DeviceSlice,
    miss: &DeviceSlice,
    cnt: &DeviceSlice,
    nslots: usize,
    kmax: usize,
    gexp: &DeviceSlice,
    fl: &DeviceSlice,
    ptag: Option<&DeviceSlice>,
    pready: Option<&DeviceSlice>,
    pf_hit: Option<&DeviceSlice>,
    pnexp: Option<&DeviceSlice>,
    key_base: i32,
    force_direct: bool,
    hm: Option<&DeviceSlice>,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_kslot_resolve";
    if kmax == 0 || kmax > 256 {
        return Err(Error::Invalid(format!("{ctx}: kmax {kmax} outside 1..=256")));
    }
    let (nslots, kmax) = (dim(ctx, "nslots", nslots)?, dim(ctx, "kmax", kmax)?);
    // SAFETY: slices are live device buffers per the pager contract.
    unsafe {
        inkwell_exl3_kslot_resolve(
            ids.as_const_ptr().cast(),
            soff.as_ptr().cast(),
            tag.as_ptr().cast(),
            map.as_ptr().cast(),
            miss.as_ptr().cast(),
            cnt.as_ptr().cast(),
            nslots,
            kmax,
            gexp.as_const_ptr().cast(),
            fl.as_ptr().cast(),
            ptag.map_or(std::ptr::null(), DeviceSlice::as_const_ptr).cast(),
            pready.map_or(std::ptr::null(), DeviceSlice::as_const_ptr).cast(),
            pf_hit.map_or(std::ptr::null_mut(), DeviceSlice::as_ptr).cast(),
            pnexp.map_or(std::ptr::null(), DeviceSlice::as_const_ptr).cast(),
            key_base,
            i32::from(force_direct),
            hm.map_or(std::ptr::null_mut(), DeviceSlice::as_ptr).cast(),
            stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// Miss copy into the cache (or prefetch bank). `blocks` is the mode's
/// (slot, proj) packing: `3*nslots` for modes 1..=3, `2*nslots` for mode 4,
/// `nslots` for mode 5; `nparts` y-splits each copy.
///
/// # Errors
/// [`Error::Invalid`] on bad modes, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn moe_ccopy(
    descs_g: &DeviceSlice,
    descs_u: &DeviceSlice,
    descs_d: &DeviceSlice,
    ids: &DeviceSlice,
    cache: &DeviceSlice,
    map: &DeviceSlice,
    miss: &DeviceSlice,
    bank: &DeviceSlice,
    slot_proj: usize,
    sdescs_g: &DeviceSlice,
    sdescs_u: &DeviceSlice,
    sdescs_d: &DeviceSlice,
    mode: i32,
    pnexp: Option<&DeviceSlice>,
    soff: Option<&DeviceSlice>,
    trel_tiles: usize,
    blob: &ExpertBlobBytes,
    blocks: usize,
    nparts: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_moe_ccopy";
    if !(1..=5).contains(&mode) {
        return Err(Error::Invalid(format!("{ctx}: mode {mode} outside 1..=5")));
    }
    let slot_proj = i64::try_from(slot_proj)
        .map_err(|_| Error::Invalid(format!("{ctx}: slot_proj overflow")))?;
    let trel_tiles = i64::try_from(trel_tiles)
        .map_err(|_| Error::Invalid(format!("{ctx}: trel_tiles overflow")))?;
    let mode_usize =
        usize::try_from(i64::from(mode)).map_err(|_| Error::Invalid(format!("{ctx}: mode {mode} out of range")))?;
    let (mode, blocks, nparts) = (
        dim(ctx, "mode", mode_usize)?,
        dim(ctx, "blocks", blocks)?,
        dim(ctx, "nparts", nparts)?,
    );
    // SAFETY: slices are live device buffers per the pager contract.
    unsafe {
        inkwell_exl3_moe_ccopy(
            descs_g.as_const_ptr().cast(),
            descs_u.as_const_ptr().cast(),
            descs_d.as_const_ptr().cast(),
            ids.as_const_ptr().cast(),
            cache.as_ptr(),
            map.as_const_ptr().cast(),
            miss.as_const_ptr().cast(),
            bank.as_ptr(),
            slot_proj,
            sdescs_g.as_ptr().cast(),
            sdescs_u.as_ptr().cast(),
            sdescs_d.as_ptr().cast(),
            mode,
            pnexp.map_or(std::ptr::null(), DeviceSlice::as_const_ptr).cast(),
            soff.map_or(std::ptr::null(), DeviceSlice::as_const_ptr).cast(),
            trel_tiles,
            blob.suh_b_gu,
            blob.svh_b_gu,
            blob.suh_b_d,
            blob.svh_b_d,
            blocks,
            nparts,
            stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// situ activation over `[nslots, ncols]` slot rows (gate and up halves of
/// `gu`, scaled per slot).
///
/// # Errors
/// [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn situ_pair(
    gu: &DeviceSlice,
    sgu: Option<&DeviceSlice>,
    hid: &DeviceSlice,
    situ_beta: f32,
    situ_lin_beta: f32,
    ncols: usize,
    nslots: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_situ_pair";
    let (ncols, nslots) = (
        i64::try_from(ncols).map_err(|_| Error::Invalid(format!("{ctx}: ncols overflow")))?,
        i64::try_from(nslots).map_err(|_| Error::Invalid(format!("{ctx}: nslots overflow")))?,
    );
    // SAFETY: slices are live device buffers of 2*nslots*ncols / nslots*ncols.
    unsafe {
        inkwell_exl3_situ_pair(
            gu.as_f32(),
            sgu.map_or(std::ptr::null_mut(), DeviceSlice::as_f32).cast_const(),
            hid.as_f32(),
            situ_beta,
            situ_lin_beta,
            ncols,
            nslots,
            stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// swiglu activation over `[nslots, ncols]` slot rows: `y = silu(g) * u`.
///
/// # Errors
/// [`Error::Cuda`] on launch failure.
pub fn swiglu_pair(
    y: &DeviceSlice,
    gu: &DeviceSlice,
    nslots: usize,
    ncols: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_swiglu_pair";
    let (nslots, ncols) = (
        i64::try_from(nslots).map_err(|_| Error::Invalid(format!("{ctx}: nslots overflow")))?,
        i64::try_from(ncols).map_err(|_| Error::Invalid(format!("{ctx}: ncols overflow")))?,
    );
    // SAFETY: slices are live device buffers of nslots*2*ncols / nslots*ncols.
    unsafe {
        inkwell_exl3_swiglu_pair(y.as_f32(), gu.as_f32(), nslots, ncols, stream.raw());
    }
    crate::sys::check_launch(ctx)
}

/// swiglu over two contiguous `[nslots, ncols]` blocks of one buffer: the
/// gate block at `gu[0..nslots*ncols)`, the up block at
/// `gu[un..un + nslots*ncols)`; `un` is the up block's f32 offset.
///
/// # Errors
/// [`Error::Cuda`] on launch failure.
pub fn swiglu_split(
    y: &DeviceSlice,
    gu: &DeviceSlice,
    un: usize,
    nslots: usize,
    ncols: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_swiglu_split";
    let (un, nslots, ncols) = (
        i64::try_from(un).map_err(|_| Error::Invalid(format!("{ctx}: un overflow")))?,
        i64::try_from(nslots).map_err(|_| Error::Invalid(format!("{ctx}: nslots overflow")))?,
        i64::try_from(ncols).map_err(|_| Error::Invalid(format!("{ctx}: ncols overflow")))?,
    );
    // SAFETY: slices are live device buffers of un + nslots*ncols / nslots*ncols.
    unsafe {
        inkwell_exl3_swiglu_split(y.as_f32(), gu.as_f32(), un, nslots, ncols, stream.raw());
    }
    crate::sys::check_launch(ctx)
}

/// Weighted expert sum: `out[c] = sum_s w[s] * sd[s] * dn[s*ncols + c]`.
///
/// # Errors
/// [`Error::Cuda`] on launch failure.
pub fn expert_wsum(
    dn: &DeviceSlice,
    w: &DeviceSlice,
    sd: Option<&DeviceSlice>,
    out: &DeviceSlice,
    ncols: usize,
    nslots: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_expert_wsum";
    let (ncols, nslots) = (
        i64::try_from(ncols).map_err(|_| Error::Invalid(format!("{ctx}: ncols overflow")))?,
        i64::try_from(nslots).map_err(|_| Error::Invalid(format!("{ctx}: nslots overflow")))?,
    );
    // SAFETY: slices are live device buffers of nslots*ncols / ncols elements.
    unsafe {
        inkwell_exl3_expert_wsum(
            dn.as_f32(),
            w.as_f32(),
            sd.map_or(std::ptr::null_mut(), DeviceSlice::as_f32).cast_const(),
            out.as_f32(),
            ncols,
            nslots,
            stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}
