//! Ragged deduplicated MoE union launchers (`B = 2..=4`).

use super::super::{check, dim, invalid, opt_f32, spec_ffi as ffi, CudaStream, DeviceSlice, Result};
use super::check_b;

/// Device buffers for ragged MoE union dispatch (`MAX_U = MAX_C = 8 * max_b`).
#[derive(Debug, Clone, Copy)]
pub struct MoeRaggedMeta<'a> {
    /// `[1]` i32: live unique expert count.
    pub d_n_union: &'a DeviceSlice,
    /// `[max_u]` i32: deduplicated expert ids.
    pub u_ids: &'a DeviceSlice,
    /// `[max_u + 1]` i32: CSR consumer offsets.
    pub u_off: &'a DeviceSlice,
    /// `[8 * b]` i32: token index for each consumer.
    pub u_tok: &'a DeviceSlice,
    /// `[8 * b]` i32: router slot `0..7` for each consumer.
    pub u_slot: &'a DeviceSlice,
    /// `[8 * b]` i32: union index for each consumer.
    pub u_of_c: &'a DeviceSlice,
    /// `[8 * b]` i32: consumer index for `(b, s)`.
    pub bs_to_c: &'a DeviceSlice,
    /// `[8 * b]` i32: union index for `(b, s)`.
    pub bs_to_u: &'a DeviceSlice,
    /// `[max_u * 9]` u64: resolved row pointers (pool slot or host blob).
    pub u_rows: &'a DeviceSlice,
    /// `[max_u * 6]` u8: `(ka, halfk)` rate pairs for gate/up/down.
    pub u_rates: &'a DeviceSlice,
}

/// Optional device-pager state passed to [`moe_ragged_build`].
#[derive(Debug, Clone, Copy)]
pub struct MoeRaggedPager<'a> {
    /// Layer tag slice.
    pub tag: &'a DeviceSlice,
    /// Global LFU counters.
    pub cnt: &'a DeviceSlice,
    /// Ring map/miss buffer `[128][2 * max_u]`.
    pub mm_u: &'a DeviceSlice,
    /// Pool cache arena base.
    pub cache: &'a DeviceSlice,
    /// Layer region byte offset inside `cache`.
    pub region_off: u64,
    /// Small-tier slot stride.
    pub small_stride: u64,
    /// Large-tier slot stride.
    pub slot_stride: u64,
    /// Small-tier slot count.
    pub n_small: usize,
    /// Total layer slots.
    pub nslots: usize,
    /// Global slot base of layer.
    pub slot_base: usize,
    /// `layer_ix * 128`.
    pub key_base: usize,
    /// Ring index (`kv_slot % 128`).
    pub ring: usize,
    /// Pending-fill part counters.
    pub pctl: &'a DeviceSlice,
    /// Hit/miss u64[2] counters.
    pub hm: &'a DeviceSlice,
    /// Per-(layer, expert) byte sizes.
    pub bytes_tab: &'a DeviceSlice,
}

/// Optional multiplicity-bucketed ragged MoE dispatch metadata (`M = 1..=4`).
#[derive(Debug, Clone, Copy)]
pub struct MoeRaggedBuckets<'a> {
    /// `[4]` i32 on device: live expert count for multiplicity `1, 2, 3, >=4`.
    pub d_m_cnt: &'a DeviceSlice,
    /// `[4 * max_u]` i32 on device: compact union indices per multiplicity bucket.
    pub u_m_list: &'a DeviceSlice,
    /// Optional host-known counts `[c1, c2, c3, c4]` (`Paged` mode) to skip
    /// empty `M` buckets and launch exact active grid height.
    pub h_m_cnt: Option<[usize; 4]>,
}

/// Optional residency split of the multiplicity buckets, so experts already
/// in VRAM can launch before the missing ones finish their H2D copy.
#[derive(Debug, Clone, Copy)]
pub struct MoeRaggedSplit<'a> {
    /// Experts awaiting H2D: bit `e` of `.0`, or bit `e - 64` of `.1`.
    pub miss_mask: (u64, u64),
    /// `[4]` i32: resident expert count per multiplicity.
    pub d_hit_cnt: &'a DeviceSlice,
    /// `[4 * max_u]` i32: resident union indices per multiplicity bucket.
    pub u_hit_list: &'a DeviceSlice,
    /// `[4]` i32: missing expert count per multiplicity.
    pub d_miss_cnt: &'a DeviceSlice,
    /// `[4 * max_u]` i32: missing union indices per multiplicity bucket.
    pub u_miss_list: &'a DeviceSlice,
    /// `[max_u]` u8: 1 when the union entry awaits H2D.
    pub u_is_miss: &'a DeviceSlice,
}

/// Side of a [`MoeRaggedSplit`] a launch is restricted to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeResidency {
    /// Experts whose weights the GPU can already read.
    Hit,
    /// Experts awaiting H2D.
    Miss,
}

/// Build the deduplicated MoE expert union (and optionally resolve device pager
/// slots and issue single-copy fills for unique missing experts).
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn moe_ragged_build(
    ids: &DeviceSlice,
    bsz: usize,
    max_u: usize,
    rtab: &DeviceSlice,
    ttab: &DeviceSlice,
    meta: MoeRaggedMeta<'_>,
    pager: Option<MoeRaggedPager<'_>>,
    fill_bytes: Option<&DeviceSlice>,
    stream: &CudaStream,
) -> Result<()> {
    moe_ragged_build_bucketed(ids, bsz, max_u, rtab, ttab, meta, None, None, pager, fill_bytes, stream)
}

/// Build the deduplicated MoE expert union with optional multiplicity buckets
/// and an optional hit/miss split of those buckets.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn moe_ragged_build_bucketed(
    ids: &DeviceSlice,
    bsz: usize,
    max_u: usize,
    rtab: &DeviceSlice,
    ttab: &DeviceSlice,
    meta: MoeRaggedMeta<'_>,
    buckets: Option<MoeRaggedBuckets<'_>>,
    split: Option<MoeRaggedSplit<'_>>,
    pager: Option<MoeRaggedPager<'_>>,
    fill_bytes: Option<&DeviceSlice>,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_moe_ragged_build";
    let b_i = check_b(ctx, bsz)?;
    let max_u_i = dim(ctx, "max_u", max_u)?;
    let d_m_cnt = buckets.map_or(std::ptr::null_mut(), |b| b.d_m_cnt.as_ptr().cast());
    let u_m_list = buckets.map_or(std::ptr::null_mut(), |b| b.u_m_list.as_ptr().cast());
    let (miss_lo, miss_hi) = split.map_or((0, 0), |s| s.miss_mask);
    let hit_cnt = split.map_or(std::ptr::null_mut(), |s| s.d_hit_cnt.as_ptr().cast());
    let hit_list = split.map_or(std::ptr::null_mut(), |s| s.u_hit_list.as_ptr().cast());
    let miss_cnt = split.map_or(std::ptr::null_mut(), |s| s.d_miss_cnt.as_ptr().cast());
    let miss_list = split.map_or(std::ptr::null_mut(), |s| s.u_miss_list.as_ptr().cast());
    let is_miss = split.map_or(std::ptr::null_mut(), |s| s.u_is_miss.as_ptr());
    // SAFETY: caller sizes every meta and split buffer for `max_u >= 8 * bsz`.
    unsafe {
        if let Some(p) = pager {
            let n_small_i = dim(ctx, "n_small", p.n_small)?;
            let nslots_i = dim(ctx, "nslots", p.nslots)?;
            let slot_base_i = dim(ctx, "slot_base", p.slot_base)?;
            let key_base_i = dim(ctx, "key_base", p.key_base)?;
            let ring_i = dim(ctx, "ring", p.ring)?;
            ffi::inkwell_spec_moe_ragged_build(
                ids.as_const_ptr().cast(), b_i, rtab.as_const_ptr().cast(), ttab.as_const_ptr(),
                meta.d_n_union.as_ptr().cast(), meta.u_ids.as_ptr().cast(), meta.u_off.as_ptr().cast(),
                meta.u_tok.as_ptr().cast(), meta.u_slot.as_ptr().cast(), meta.u_of_c.as_ptr().cast(),
                meta.bs_to_c.as_ptr().cast(), meta.bs_to_u.as_ptr().cast(), d_m_cnt, u_m_list,
                meta.u_rows.as_ptr().cast(), meta.u_rates.as_ptr(),
                p.tag.as_ptr().cast(), p.cnt.as_ptr().cast(), p.mm_u.as_ptr().cast(),
                p.cache.as_ptr(), p.region_off, p.small_stride, p.slot_stride, n_small_i, nslots_i,
                slot_base_i, key_base_i, ring_i, max_u_i, p.pctl.as_ptr().cast(), p.hm.as_ptr().cast(),
                p.bytes_tab.as_const_ptr().cast(),
                miss_lo, miss_hi, hit_cnt, hit_list, miss_cnt, miss_list, is_miss, stream.raw(),
            );
            check(ctx)?;
            if let Some(fb) = fill_bytes {
                ffi::inkwell_spec_moe_ragged_dp_fill(
                    rtab.as_const_ptr().cast(), meta.d_n_union.as_const_ptr().cast(), meta.u_ids.as_const_ptr().cast(),
                    p.mm_u.as_const_ptr().cast(), p.tag.as_ptr().cast(), p.pctl.as_ptr().cast(), p.cache.as_ptr(),
                    p.region_off, p.small_stride, p.slot_stride, n_small_i, p.bytes_tab.as_const_ptr().cast(),
                    fb.as_ptr().cast(), key_base_i, slot_base_i, 4, ring_i, max_u_i, stream.raw(),
                );
                check("spec_moe_ragged_dp_fill")?;
            }
        } else {
            ffi::inkwell_spec_moe_ragged_build(
                ids.as_const_ptr().cast(), b_i, rtab.as_const_ptr().cast(), ttab.as_const_ptr(),
                meta.d_n_union.as_ptr().cast(), meta.u_ids.as_ptr().cast(), meta.u_off.as_ptr().cast(),
                meta.u_tok.as_ptr().cast(), meta.u_slot.as_ptr().cast(), meta.u_of_c.as_ptr().cast(),
                meta.bs_to_c.as_ptr().cast(), meta.bs_to_u.as_ptr().cast(), d_m_cnt, u_m_list,
                meta.u_rows.as_ptr().cast(), meta.u_rates.as_ptr(),
                std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
                std::ptr::null_mut(), 0, 0, 0, 0, 0, 0, 0, 0, max_u_i,
                std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null(),
                miss_lo, miss_hi, hit_cnt, hit_list, miss_cnt, miss_list, is_miss, stream.raw(),
            );
            check(ctx)?;
        }
    }
    Ok(())
}

/// Ragged MoE gate/up `had_in` over all `bsz * 8` consumers.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn moe_ragged_had_in(
    fcur_n: &DeviceSlice,
    meta: MoeRaggedMeta<'_>,
    xh_g: &DeviceSlice,
    xh_u: &DeviceSlice,
    k: usize,
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_moe_ragged_had_in";
    let b_i = check_b(ctx, bsz)?;
    // SAFETY: caller sizes consumer buffers for `bsz * 8` rows of `k` f32.
    unsafe {
        ffi::inkwell_spec_moe_ragged_had_in(
            fcur_n.as_f32(), meta.u_tok.as_const_ptr().cast(), meta.u_of_c.as_const_ptr().cast(),
            meta.u_rows.as_const_ptr().cast(), xh_g.as_f32(), xh_u.as_f32(), dim(ctx, "k", k)?,
            b_i, stream.raw(),
        );
    }
    check(ctx)
}

/// Ragged MoE gate/up `had_in` filtered to consumers whose expert multiplicity
/// lies in `m_lo..=m_hi` (enabling `m >= 2` early overlap with `m == 1` H2D).
/// `only` further restricts it to one side of a [`MoeRaggedSplit`], given that
/// split's `u_is_miss` flags.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn moe_ragged_had_in_range(
    fcur_n: &DeviceSlice,
    meta: MoeRaggedMeta<'_>,
    xh_g: &DeviceSlice,
    xh_u: &DeviceSlice,
    k: usize,
    bsz: usize,
    m_lo: usize,
    m_hi: usize,
    only: Option<(&DeviceSlice, MoeResidency)>,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_moe_ragged_had_in_range";
    let b_i = check_b(ctx, bsz)?;
    let (is_miss, filter) = match only {
        None => (std::ptr::null(), 0),
        Some((flags, MoeResidency::Hit)) => (flags.as_const_ptr(), 1),
        Some((flags, MoeResidency::Miss)) => (flags.as_const_ptr(), 2),
    };
    if m_lo < 1 || m_hi > 4 || m_lo > m_hi {
        return Err(invalid(ctx, "m range must lie in 1..=4"));
    }
    // SAFETY: caller sizes consumer buffers for `bsz * 8` rows of `k` f32.
    unsafe {
        ffi::inkwell_spec_moe_ragged_had_in_range(
            fcur_n.as_f32(), meta.u_tok.as_const_ptr().cast(), meta.u_of_c.as_const_ptr().cast(),
            meta.u_off.as_const_ptr().cast(), meta.u_rows.as_const_ptr().cast(),
            xh_g.as_f32(), xh_u.as_f32(), dim(ctx, "k", k)?, b_i,
            dim(ctx, "m_lo", m_lo)?, dim(ctx, "m_hi", m_hi)?, is_miss, filter, stream.raw(),
        );
    }
    check(ctx)
}

/// Ragged MoE EXL3 GEMV (`is_gu`: gate+up `tk=144, tn=72`; else down `tk=72, tn=144`).
/// `max_m` bounds the expert multiplicity launched by the NVCC split-by-M
/// cubin kernels (`1..=4`, normally the verify batch size `bsz`).
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
pub fn moe_ragged_gemv_s(
    meta: MoeRaggedMeta<'_>,
    xh_a: &DeviceSlice,
    xh_b: Option<&DeviceSlice>,
    t_a: &DeviceSlice,
    t_b: Option<&DeviceSlice>,
    tk: usize,
    tn: usize,
    is_gu: bool,
    max_u: usize,
    max_m: usize,
    stream: &CudaStream,
) -> Result<()> {
    moe_ragged_gemv_s_bucketed(meta, None, xh_a, xh_b, t_a, t_b, tk, tn, is_gu, max_u, max_m, stream)
}

/// Ragged MoE EXL3 GEMV using optional compact multiplicity buckets to skip
/// empty `M` launches and eliminate idle blocks.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
pub fn moe_ragged_gemv_s_bucketed(
    meta: MoeRaggedMeta<'_>,
    buckets: Option<MoeRaggedBuckets<'_>>,
    xh_a: &DeviceSlice,
    xh_b: Option<&DeviceSlice>,
    t_a: &DeviceSlice,
    t_b: Option<&DeviceSlice>,
    tk: usize,
    tn: usize,
    is_gu: bool,
    max_u: usize,
    max_m: usize,
    stream: &CudaStream,
) -> Result<()> {
    moe_ragged_gemv_s_bucketed_range(
        meta, buckets, xh_a, xh_b, t_a, t_b, tk, tn, is_gu, max_u, 1, max_m, stream,
    )
}

/// Ragged MoE EXL3 GEMV restricted to expert multiplicities in `m_lo..=m_hi`
/// (enabling `m >= 2` early overlap with `m == 1` H2D staging).
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
pub fn moe_ragged_gemv_s_bucketed_range(
    meta: MoeRaggedMeta<'_>,
    buckets: Option<MoeRaggedBuckets<'_>>,
    xh_a: &DeviceSlice,
    xh_b: Option<&DeviceSlice>,
    t_a: &DeviceSlice,
    t_b: Option<&DeviceSlice>,
    tk: usize,
    tn: usize,
    is_gu: bool,
    max_u: usize,
    m_lo: usize,
    m_hi: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_moe_ragged_gemv_s";
    if tn != 72 && tn != 144 {
        return Err(invalid(ctx, "tn must be 72 (gate/up) or 144 (down)"));
    }
    if m_lo < 1 || m_hi > 4 || m_lo > m_hi {
        return Err(invalid(ctx, "m range must lie in 1..=4"));
    }
    let tk_i = dim(ctx, "tk", tk)?;
    let tn_i = dim(ctx, "tn", tn)?;
    let is_gu_i = i32::from(is_gu);
    let max_u_i = dim(ctx, "max_u", max_u)?;
    let m_lo_i = dim(ctx, "m_lo", m_lo)?;
    let m_hi_i = dim(ctx, "m_hi", m_hi)?;
    let d_m_cnt = buckets.map_or(std::ptr::null(), |b| b.d_m_cnt.as_const_ptr().cast());
    let u_m_list = buckets.map_or(std::ptr::null(), |b| b.u_m_list.as_const_ptr().cast());
    let h_m_arr = buckets.and_then(|b| b.h_m_cnt).map(|c| {
        [
            i32::try_from(c[0]).unwrap_or(0),
            i32::try_from(c[1]).unwrap_or(0),
            i32::try_from(c[2]).unwrap_or(0),
            i32::try_from(c[3]).unwrap_or(0),
        ]
    });
    let h_m_ptr = h_m_arr.as_ref().map_or(std::ptr::null(), |a| a.as_ptr());
    // SAFETY: caller sizes `xh`/`t` for `max_u` consumer rows.
    unsafe {
        let ok = ffi::inkwell_spec_cubin_moe_ragged_gemv_s_range(
            meta.d_n_union.as_const_ptr().cast(), meta.u_off.as_const_ptr().cast(),
            meta.u_rows.as_const_ptr().cast(), meta.u_rates.as_const_ptr(),
            xh_a.as_f32(), opt_f32(xh_b), t_a.as_f32(),
            t_b.map_or(std::ptr::null_mut(), DeviceSlice::as_f32),
            d_m_cnt, u_m_list, h_m_ptr,
            tk_i, tn_i, is_gu_i, max_u_i, m_lo_i, m_hi_i, stream.raw(),
        );
        if ok == 0 {
            if m_lo > 1 || m_hi < 4 {
                return Err(invalid(ctx, "range dispatch requires exl3spec cubin"));
            }
            ffi::inkwell_spec_moe_ragged_gemv_s(
                meta.d_n_union.as_const_ptr().cast(), meta.u_off.as_const_ptr().cast(),
                meta.u_rows.as_const_ptr().cast(), meta.u_rates.as_const_ptr(),
                xh_a.as_f32(), opt_f32(xh_b), t_a.as_f32(),
                t_b.map_or(std::ptr::null_mut(), DeviceSlice::as_f32),
                tk_i, tn_i, is_gu_i, max_u_i, stream.raw(),
            );
        }
    }
    check(ctx)
}

/// Fused ragged MoE gate/up `had_out` + SiTU + down `had_in`.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn moe_ragged_epilogue_gu_had_in(
    t_g: &DeviceSlice,
    t_u: &DeviceSlice,
    meta: MoeRaggedMeta<'_>,
    xh_d: &DeviceSlice,
    n: usize,
    bsz: usize,
    beta: f32,
    lin_beta: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_moe_ragged_epilogue";
    let b_i = check_b(ctx, bsz)?;
    // SAFETY: caller sizes buffers for `bsz * 8` consumer rows of `n` f32.
    unsafe {
        ffi::inkwell_spec_moe_ragged_epilogue_gu_had_in(
            t_g.as_f32(), t_u.as_f32(), meta.u_of_c.as_const_ptr().cast(),
            meta.u_rows.as_const_ptr().cast(), xh_d.as_f32(), dim(ctx, "n", n)?,
            b_i, beta, lin_beta, stream.raw(),
        );
    }
    check(ctx)
}

/// Fused ragged MoE gate/up `had_out` + SiTU + down `had_in`, filtered by
/// multiplicity `m_lo..=m_hi` and optional residency flag.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn moe_ragged_epilogue_gu_had_in_range(
    t_g: &DeviceSlice,
    t_u: &DeviceSlice,
    meta: MoeRaggedMeta<'_>,
    xh_d: &DeviceSlice,
    n: usize,
    bsz: usize,
    beta: f32,
    lin_beta: f32,
    m_lo: usize,
    m_hi: usize,
    only: Option<(&DeviceSlice, MoeResidency)>,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_moe_ragged_epilogue_range";
    let b_i = check_b(ctx, bsz)?;
    if m_lo < 1 || m_hi > 4 || m_lo > m_hi {
        return Err(invalid(ctx, "m range must lie in 1..=4"));
    }
    let (is_miss, filter) = match only {
        None => (std::ptr::null(), 0),
        Some((flags, MoeResidency::Hit)) => (flags.as_const_ptr(), 1),
        Some((flags, MoeResidency::Miss)) => (flags.as_const_ptr(), 2),
    };
    // SAFETY: caller sizes buffers for `bsz * 8` consumer rows of `n` f32.
    unsafe {
        ffi::inkwell_spec_moe_ragged_epilogue_gu_had_in_range(
            t_g.as_f32(), t_u.as_f32(), meta.u_of_c.as_const_ptr().cast(),
            meta.u_off.as_const_ptr().cast(), meta.u_rows.as_const_ptr().cast(),
            xh_d.as_f32(), dim(ctx, "n", n)?, b_i, beta, lin_beta,
            dim(ctx, "m_lo", m_lo)?, dim(ctx, "m_hi", m_hi)?, is_miss, filter, stream.raw(),
        );
    }
    check(ctx)
}

/// Fused ragged MoE down `had_out` + exact slot-ordered `0..7` weighted sum.
///
/// # Errors
/// Invalid shape or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn moe_ragged_had_out_wsum(
    t_d: &DeviceSlice,
    meta: MoeRaggedMeta<'_>,
    route_out: &DeviceSlice,
    out: &DeviceSlice,
    n: usize,
    bsz: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "spec_moe_ragged_wsum";
    let b_i = check_b(ctx, bsz)?;
    // SAFETY: caller sizes `t_d` for `bsz * 8` rows and `out` for `bsz * n`.
    unsafe {
        ffi::inkwell_spec_moe_ragged_had_out_wsum(
            t_d.as_f32(), meta.bs_to_c.as_const_ptr().cast(), meta.bs_to_u.as_const_ptr().cast(),
            meta.u_rows.as_const_ptr().cast(), route_out.as_f32(), out.as_f32(),
            dim(ctx, "n", n)?, b_i, stream.raw(),
        );
    }
    check(ctx)
}
