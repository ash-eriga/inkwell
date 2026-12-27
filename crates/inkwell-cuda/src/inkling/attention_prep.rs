use super::{inkwell_attn_qkvr_prep, CudaStream, DeviceSlice, K8v4Quality, Result, check, dim, invalid, opt_f32, ptr, ptr_mut};

/// One-launch decode pre-projection: Q/K/V/R from the fused `proj` buffer,
/// the K/V conv state rings updated in place and appended to the FP16 ring,
/// and the optional fused sink projection + relative-bias gather.
///
/// `proj` is [5][nmax] f32 per head block (Q rows at 0, R at 2, K at 3, V at
/// 4); `state` holds the two 3-deep conv rings at `k_region_off` /
/// `v_region_off` (f32 per channel, ch = hd * hkv). `kdst`/`vdst` are the
/// FP16 rings ([hkv][kvcap][hd] halves) appended at `kvpos[0]`. When
/// `sink_w` is given, the head-relative bias gather writes
/// `[nh][sink_ystride]` f32 at `out + sink_bias_off`, with `sink_mode`
/// selecting the position mapping (>= 0: live ring from `sink_pos`/`sink_dnkv`,
/// 1: SWA, 2: reverse, < 0: per-head table in `sink_pos`).
///
/// # Errors
/// [`Error::Invalid`] on a zero extent, [`Error::Cuda`] when the launch fails.
#[allow(
    clippy::too_many_arguments,
    reason = "launch ABI mirrors the C signature"
)]
#[allow(
    clippy::fn_params_excessive_bools,
    reason = "the two ring pointers are optional toggles of one launch"
)]
pub fn attn_qkvr_prep(
    proj: &DeviceSlice,
    nmax: usize,
    dynkv: Option<&DeviceSlice>,
    kw: Option<&DeviceSlice>,
    vw: Option<&DeviceSlice>,
    qw: Option<&DeviceSlice>,
    rw: Option<&DeviceSlice>,
    tau: Option<&DeviceSlice>,
    state: &DeviceSlice,
    k_region_off: usize,
    v_region_off: usize,
    out: &DeviceSlice,
    kvpos: &DeviceSlice,
    kdst: Option<&DeviceSlice>,
    vdst: Option<&DeviceSlice>,
    mdst: Option<&DeviceSlice>,
    kvcap: usize,
    hd: usize,
    nh: usize,
    hkv: usize,
    nrel: usize,
    conv_scale: f32,
    qk_thr: f32,
    rel_thr: f32,
    sink: Option<SinkGather<'_>>,
    k8v4: Option<K8v4Quality<'_>>,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "attn_qkvr_prep";
    if nmax == 0 || hd == 0 || nh == 0 || hkv == 0 {
        return Err(invalid(ctx, "nmax, hd, nh and hkv must be positive"));
    }
    let sink = sink.unwrap_or(SinkGather {
        w: None,
        inp: None,
        rel_bias: None,
        pos: None,
        dnkv: None,
        bias_off: 0,
        ystride: 0,
        nkv_static: 0,
        ncols2: 0,
        mode: 0,
        swa: 0,
        rel_extent: 0,
    });
    let (nmax_i, kvcap_i) = (dim(ctx, "nmax", nmax)?, dim(ctx, "kvcap", kvcap)?);
    let (hd_i, nh_i, hkv_i, nrel_i) = (
        dim(ctx, "hd", hd)?,
        dim(ctx, "nh", nh)?,
        dim(ctx, "hkv", hkv)?,
        dim(ctx, "nrel", nrel)?,
    );
    let (kr, vr) = (
        dim(ctx, "k_region_off", k_region_off)?,
        dim(ctx, "v_region_off", v_region_off)?,
    );
    let (hk_rot, hv_rot, pkv_pat_ptr, pkv_idx_ptr, pkv_npat_ptr) = if mdst.is_some() {
        let opts = k8v4.unwrap_or_default();
        (
            i32::from(opts.hk_rot),
            i32::from(opts.hv_rot),
            opts.pkv_pat.map_or(std::ptr::null(), ptr::<f32>),
            opts.pkv_idx.map_or(std::ptr::null_mut(), ptr_mut::<u8>),
            opts.pkv_npat.map_or(std::ptr::null(), ptr::<i32>),
        )
    } else {
        (0, 0, std::ptr::null(), std::ptr::null_mut(), std::ptr::null())
    };
    // SAFETY: every pointer is a live device buffer of the extents the launch
    // ABI documents; optional ones are null when absent.
    unsafe {
        inkwell_attn_qkvr_prep(
            proj.as_f32(),
            nmax_i,
            opt_f32(dynkv),
            opt_f32(kw),
            opt_f32(vw),
            opt_f32(qw),
            opt_f32(rw),
            opt_f32(tau),
            state.as_f32(),
            kr,
            vr,
            out.as_f32(),
            kvpos.as_f32().cast::<i32>(),
            kdst.map_or(std::ptr::null_mut(), ptr_mut::<u8>),
            vdst.map_or(std::ptr::null_mut(), ptr_mut::<u8>),
            mdst.map_or(std::ptr::null_mut(), ptr_mut::<u8>),
            kvcap_i,
            hd_i,
            nh_i,
            hkv_i,
            nrel_i,
            conv_scale,
            qk_thr,
            rel_thr,
            sink.w.map_or(std::ptr::null(), ptr::<u8>),
            sink.inp.map_or(std::ptr::null(), ptr::<f32>),
            sink.rel_bias.map_or(std::ptr::null(), ptr::<u8>),
            sink.pos.map_or(std::ptr::null(), ptr::<i32>),
            sink.dnkv.map_or(std::ptr::null(), ptr::<i32>),
            dim(ctx, "bias_off", sink.bias_off)?,
            dim(ctx, "ystride", sink.ystride)?,
            dim(ctx, "nkv_static", sink.nkv_static)?,
            dim(ctx, "ncols2", sink.ncols2)?,
            sink.mode,
            sink.swa,
            dim(ctx, "rel_extent", sink.rel_extent)?,
            hk_rot,
            hv_rot,
            pkv_pat_ptr,
            pkv_idx_ptr,
            pkv_npat_ptr,
            stream.raw(),
        );
    }
    check(ctx)
}

/// The optional fused sink projection + relative-bias gather of
/// [`attn_qkvr_prep`]. `mode` mirrors the donor: `>= 0` recomputes the ring
/// row from the live position (`1` = SWA, `2` = reverse, other = linear
/// clamp), `< 0` reads per-head positions from `pos`.
#[derive(Debug)]
pub struct SinkGather<'a> {
    /// `[nh][2 * ncols2]` bf16 sink weights (top 16 bits of f32)
    pub w: Option<&'a DeviceSlice>,
    /// `[2 * ncols2]` f32 sink input
    pub inp: Option<&'a DeviceSlice>,
    /// `[rel_extent + 1][16]` bf16 relative-bias rows
    pub rel_bias: Option<&'a DeviceSlice>,
    /// live position scalar, or `[nh][nkv_static]` when `mode < 0`
    pub pos: Option<&'a DeviceSlice>,
    /// device `nkv` override (graph-capture-safe live length)
    pub dnkv: Option<&'a DeviceSlice>,
    /// f32 offset of the score block inside `out`
    pub bias_off: usize,
    /// f32 stride between heads of the score block
    pub ystride: usize,
    /// static `nkv` used when `dnkv` is absent
    pub nkv_static: usize,
    /// bf16 pairs per sink row
    pub ncols2: usize,
    /// position mapping mode (see above)
    pub mode: i32,
    /// SWA window for `mode == 1`
    pub swa: i32,
    /// relative-bias rows available (`rel_bias` holds `rel_extent + 1`)
    pub rel_extent: usize,
}
