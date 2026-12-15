//! Launch table for the `exl3/` kernel group: one static `extern "C"` symbol
//! per kernel, wrapped in typed launchers. No dynamic symbol lookup on the hot
//! path (DESIGN §5).
//!
//! EXL3 geometry: weights are `tk * tn` tiles of 16x16, each tile
//! `words_of(ka, halfk)` u32 words; `k = tk * 16`, `n = tn * 16`. Rates are
//! `K = ka + (halfk ? 0.5 : 0.0)` with ka in 1..=6 (K = 6 is Qwen4 `lm_head`).

use inkwell_core::{Error, Result};

use crate::arena::DeviceSlice;
use crate::stream::CudaStream;

unsafe extern "C" {
    fn inkwell_exl3_gemv_m1(
        trel: *const u32,
        xh: *const f32,
        t: *mut f32,
        tk: i32,
        tn: i32,
        ka: i32,
        halfk: i32,
        nky: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_exl3_gemv_mb(
        trel: *const u32,
        xh: *const f32,
        t: *mut f32,
        nm: i32,
        tk: i32,
        tn: i32,
        ka: i32,
        halfk: i32,
        nky: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_exl3_had_in_b(
        x: *const f32,
        suh: *const u16,
        xh: *mut f32,
        k: i32,
        m: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_exl3_had_in_gated(
        a: *const f32,
        gate: *const f32,
        suh: *const u16,
        xh: *mut f32,
        k: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_exl3_had_out_b(
        t: *const f32,
        svh: *const u16,
        y: *mut f32,
        n: i32,
        nky: i32,
        tstride: i32,
        m: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_exl3_moe_stage(
        descs_g: *const u64,
        descs_u: *const u64,
        descs_d: *const u64,
        ids: *const i32,
        staging: *mut u8,
        sdescs_g: *mut u64,
        sdescs_u: *mut u64,
        sdescs_d: *mut u64,
        trel_tiles: i64,
        suh_b_gu: i32,
        svh_b_gu: i32,
        suh_b_d: i32,
        svh_b_d: i32,
        stage_proj: i64,
        nslots: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_exl3_cache_resolve(
        ids: *const i32,
        tag: *mut i32,
        map: *mut i32,
        miss: *mut i32,
        cnt: *mut i32,
        nslots: i32,
        k: i32,
        ptag: *const i32,
        pready: *const i32,
        pf_hit: *mut i32,
        pnexp: *const i32,
        key_base: i32,
        force_direct: i32,
        hm: *mut i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_exl3_kslot_resolve(
        ids: *const i32,
        soff: *mut u64,
        tag: *mut i32,
        map: *mut i32,
        miss: *mut i32,
        cnt: *mut i32,
        nslots: i32,
        kmax: i32,
        gexp: *const i32,
        fl: *mut i32,
        ptag: *const i32,
        pready: *const i32,
        pf_hit: *mut i32,
        pnexp: *const i32,
        key_base: i32,
        force_direct: i32,
        hm: *mut i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_exl3_moe_ccopy(
        descs_g: *const u64,
        descs_u: *const u64,
        descs_d: *const u64,
        ids: *const i32,
        cache: *mut u8,
        map: *const i32,
        miss: *const i32,
        bank: *mut u8,
        slot_proj: i64,
        sdescs_g: *mut u64,
        sdescs_u: *mut u64,
        sdescs_d: *mut u64,
        mode: i32,
        pnexp: *const i32,
        soff: *const u64,
        trel_tiles: i64,
        suh_b_gu: i32,
        svh_b_gu: i32,
        suh_b_d: i32,
        svh_b_d: i32,
        blocks: i32,
        nparts: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_exl3_situ_pair(
        gu: *const f32,
        sgu: *const f32,
        hid: *mut f32,
        situ_beta: f32,
        situ_lin_beta: f32,
        ncols: i64,
        nslots: i64,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_exl3_swiglu_pair(
        y: *mut f32,
        gu: *const f32,
        nslots: i64,
        ncols: i64,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_exl3_swiglu_split(
        y: *mut f32,
        gu: *const f32,
        un: i64,
        nslots: i64,
        ncols: i64,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_exl3_expert_wsum(
        dn: *const f32,
        w: *const f32,
        sd: *const f32,
        out: *mut f32,
        ncols: i64,
        nslots: i64,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_exl3_had_in_pf(
        x: *const f32,
        suh: *const u16,
        xh: *mut f32,
        m: i32,
        k: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_exl3_had_out_pf(
        t: *const f32,
        svh: *const u16,
        y: *mut f32,
        m: i32,
        n: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_exl3_pf_swiglu(
        gt: *const f32, ut: *const f32, gs: *const u16, us: *const u16, ds: *const u16,
        xh: *mut f32, rows: i32, stream: crate::sys::cudaStream_t,
    );
    fn inkwell_exl3_try_pf_fused(
        trel: *const u32, x: *const f32, up: *const f32, s0: *const u16,
        s1: *const u16, s2: *const u16, q: *mut i32, scales: *mut f32,
        t: *mut f32, m: i32, tk: i32, tn: i32, ka: i32, hk: i32,
        w: *mut u32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    fn inkwell_exl3_try_gemm_pf_dp4a(
        trel: *const u32, x: *const f32, t: *mut f32, q: *mut i32, scales: *mut f32,
        m: i32, tk: i32, tn: i32, ka: i32, hk: i32, stream: crate::sys::cudaStream_t,
    ) -> i32;
    fn inkwell_exl3_gemm_pf(
        trel: *const u32,
        xh: *const f32,
        t: *mut f32,
        m: i32,
        tk: i32,
        tn: i32,
        ka: i32,
        halfk: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_dense_had_in_n(
        x: *const *const f32,
        suh: *const *const u16,
        xh: *const *mut f32,
        n: i32,
        k: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_dense_gemv_sf_ch2(
        trel: *const u32,
        xh: *const f32,
        svh: *const u16,
        y: *mut f32,
        t: *mut f32,
        ctr: *mut i32,
        tk: i32,
        tn: i32,
        ka: i32,
        halfk: i32,
        nky: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_dense_gemv_batchf(args: *const DenseGemvBatchArgs, stream: crate::sys::cudaStream_t);
    fn inkwell_dense_sgemv_tgt() -> i32;
    fn inkwell_dense_batchf_launch(args: *const DenseGemvBatchArgs, total: u32, stream: crate::sys::cudaStream_t) -> i32;
}

/// Trellis rate: `K = ka + 0.5 * halfk` bits per weight, ka in 1..=6.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rate {
    /// integer part of the bit rate
    pub ka: u8,
    /// half-bit tail (K = ka + 0.5)
    pub halfk: bool,
}

impl Rate {
    /// Ring words per 16x16 trellis tile.
    #[must_use]
    pub fn words(self) -> usize {
        let base = 256 * self.ka as usize;
        let bits = if self.halfk { base + 128 } else { base };
        bits / 32
    }

    /// `k`/`n` elements: 16 per tile row/column.
    #[must_use]
    pub fn valid(self) -> bool {
        matches!((self.ka, self.halfk), (1..=3, true) | (2..=6, false))
    }
}

fn dim(context: &'static str, name: &str, v: usize) -> Result<i32> {
    i32::try_from(v).map_err(|_| Error::Invalid(format!("{context}: {name} {v} exceeds i32 launch limits")))
}

/// Validated EXL3 weight shape: `k = tk*16` inputs, `n = tn*16` outputs.
#[derive(Debug, Clone, Copy)]
struct Shape {
    tk: i32,
    tn: i32,
}

/// Tile dims `(tk, tn)` of a weight shape, for callers that lay out
/// fused-launch scratch from Rust (rate-independent).
///
/// # Errors
/// [`Error::Invalid`] when the shape is unsupported.
pub fn proj_shape(k: usize, n: usize) -> Result<(i32, i32)> {
    const CTX: &str = "exl3_proj_shape";
    if k == 0 || n == 0 || !k.is_multiple_of(16) || !n.is_multiple_of(16) {
        return Err(Error::Invalid(format!(
            "{CTX}: k={k} n={n} must be positive multiples of 16"
        )));
    }
    Ok((dim(CTX, "tk", k / 16)?, dim(CTX, "tn", n / 16)?))
}

fn shape(context: &'static str, k: usize, n: usize, rate: Rate) -> Result<Shape> {
    if !rate.valid() {
        return Err(Error::Invalid(format!(
            "{context}: unsupported rate ka={} halfk={}",
            rate.ka, rate.halfk
        )));
    }
    if k == 0 || n == 0 || !k.is_multiple_of(16) || !n.is_multiple_of(16) {
        return Err(Error::Invalid(format!(
            "{context}: k={k} n={n} must be positive multiples of 16"
        )));
    }
    Ok(Shape {
        tk: dim(context, "tk", k / 16)?,
        tn: dim(context, "tn", n / 16)?,
    })
}

/// M=1 decode GEMV: `t[z][n] = affine(xh @ dec(W))` over `nky` k-slices.
///
/// # Errors
/// [`Error::Invalid`] on unsupported shapes, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn gemv_m1(
    trel: &DeviceSlice,
    xh: &DeviceSlice,
    t: &DeviceSlice,
    k: usize,
    n: usize,
    rate: Rate,
    nky: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_gemv_m1";
    let s = shape(ctx, k, n, rate)?;
    let nky = dim(ctx, "nky", nky)?;
    // SAFETY: slices are live device buffers sized by the caller for the
    // validated shape. The nvcc module copy is tried first (fail-closed).
    unsafe {
        if super::q4cubin::gemv_m1(
            trel.as_const_ptr().cast(),
            xh.as_f32(),
            t.as_f32(),
            s.tk,
            s.tn,
            i32::from(rate.ka),
            i32::from(rate.halfk),
            nky,
            stream,
        ) {
            return Ok(());
        }
        inkwell_exl3_gemv_m1(
            trel.as_const_ptr().cast(),
            xh.as_f32(),
            t.as_f32(),
            s.tk,
            s.tn,
            i32::from(rate.ka),
            i32::from(rate.halfk),
            nky,
            stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// Batched verify GEMV for `nm` in 2..=5 rows: `t[z][row][n]`.
///
/// # Errors
/// [`Error::Invalid`] on unsupported shapes, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn gemv_batched(
    trel: &DeviceSlice,
    xh: &DeviceSlice,
    t: &DeviceSlice,
    nm: usize,
    k: usize,
    n: usize,
    rate: Rate,
    nky: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_gemv_mb";
    if !(2..=5).contains(&nm) {
        return Err(Error::Invalid(format!("{ctx}: nm {nm} outside 2..=5")));
    }
    let s = shape(ctx, k, n, rate)?;
    let (nm, nky) = (dim(ctx, "nm", nm)?, dim(ctx, "nky", nky)?);
    // SAFETY: slices are live device buffers sized by the caller for the
    // validated shape. The nvcc module copy is tried first (fail-closed).
    unsafe {
        if super::q4cubin::gemv_mb(
            trel.as_const_ptr().cast(),
            xh.as_f32(),
            t.as_f32(),
            nm,
            s.tk,
            s.tn,
            i32::from(rate.ka),
            i32::from(rate.halfk),
            nky,
            stream,
        ) {
            return Ok(());
        }
        inkwell_exl3_gemv_mb(
            trel.as_const_ptr().cast(),
            xh.as_f32(),
            t.as_f32(),
            nm,
            s.tk,
            s.tn,
            i32::from(rate.ka),
            i32::from(rate.halfk),
            nky,
            stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// One member projection of a fused dense GEMV batch (mirrors master's
/// `GemvSfBatchProj`; pointers are device addresses).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DenseGemvProj {
    /// expert trellis words, `[tk][tn][nw]`
    pub trel: *const u32,
    /// had-transformed input, `[k]`
    pub xh: *const f32,
    /// output scale bits, `[n]` f16
    pub svh: *const u16,
    /// scaled output, `[n]`
    pub y: *mut f32,
    /// split-K partial planes, `[nky][n]`
    pub t: *mut f32,
    /// split-K arrival counters, `[nb]`
    pub ctr: *mut i32,
    /// input rows (k = tk * 16)
    pub tk: i32,
    /// output tiles (n = tn * 16)
    pub tn: i32,
    /// trellis K high bits
    pub ka: i32,
    /// trellis K half bit
    pub halfk: i32,
    /// split-K planes
    pub nky: i32,
    /// launch blocks for this projection
    pub nb: i32,
}

/// Launch block of the fused dense batch (mirrors master's `GemvSfBatchArgs`):
/// `map[b] = proj<<20 | ky<<16 | local_bx`.
#[repr(C)]
#[derive(Debug)]
pub struct DenseGemvBatchArgs {
    /// member projections (up to [`GEMV_SF_BATCH_MAXP`])
    pub p: [DenseGemvProj; 8],
    /// block map: projection id, k slice, local block
    pub map: [u32; 512],
    /// member projection count
    pub np: i32,
    /// total launch blocks across all projections and k slices
    pub total: i32,
}

impl Default for DenseGemvBatchArgs {
    fn default() -> Self {
        Self {
            p: [DenseGemvProj {
                trel: std::ptr::null(),
                xh: std::ptr::null(),
                svh: std::ptr::null(),
                y: std::ptr::null_mut(),
                t: std::ptr::null_mut(),
                ctr: std::ptr::null_mut(),
                tk: 0,
                tn: 0,
                ka: 0,
                halfk: 0,
                nky: 0,
                nb: 0,
            }; 8],
            map: [0u32; 512],
            np: 0,
            total: 0,
        }
    }
}

impl DenseGemvBatchArgs {
    /// Split-K target the launcher tuned the members against (master's
    /// `ink_sgemv_dense_tgt`).
    #[must_use]
    pub fn split_k_target() -> i32 {
        // SAFETY: plain attribute query with a static-lifetime cached result.
        unsafe { inkwell_dense_sgemv_tgt() }
    }

    /// Pack `projs` (each with its `nb` block count) into the interleaved
    /// ky-major launch map, mirroring master's `exl3_mz` builder. Returns
    /// `None` when the batch exceeds the `512`-block ABI bound.
    #[must_use]
    pub fn build(projs: &[DenseGemvProj]) -> Option<Self> {
        if projs.is_empty() || projs.len() > 8 {
            return None;
        }
        let mut args = Self::default();
        let mut maxnb = 0i32;
        for (z, pr) in projs.iter().enumerate() {
            args.p[z] = *pr;
            maxnb = maxnb.max(pr.nb);
        }
        let mut total = 0usize;
        'outer: for ky in 0..8i32 {
            let mut any = false;
            for bx in 0..maxnb {
                for (z, pr) in projs.iter().enumerate() {
                    if bx < pr.nb && ky < pr.nky {
                        if total >= 512 {
                            return None;
                        }
                        #[expect(
                            clippy::cast_possible_truncation,
                            clippy::cast_sign_loss,
                            reason = "projection id, k slice and block are small non-negative ints"
                        )]
                        let map = ((z as u32) << 20) | ((ky as u32) << 16) | (bx as u32);
                        args.map[total] = map;
                        total += 1;
                        any = true;
                    }
                }
            }
            if !any {
                break 'outer;
            }
        }
        args.np = i32::try_from(projs.len()).unwrap_or(0);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "total is bounded by the 512-block ABI"
        )]
        let total_i32 = total as i32;
        args.total = total_i32;
        Some(args)
    }
}

/// Merged multi-member `had_in`: `xh[z] = H128 * (suh[z] .* x[z]) / sqrt(128)`
/// for up to `8` members in one launch.
///
/// # Errors
/// [`Error::Invalid`] on bad shapes, [`Error::Cuda`] on launch failure.
pub fn dense_had_in_n(
    x: &[&DeviceSlice],
    suh: &[&DeviceSlice],
    xh: &[&DeviceSlice],
    k: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_dense_had_in_n";
    let n = x.len();
    if n == 0 || n > 8 || suh.len() != n || xh.len() != n || k == 0 || !k.is_multiple_of(128) {
        return Err(Error::Invalid(format!(
            "{ctx}: members {n} (suh {}, xh {}) k {k} must match, be 1..=8 and a multiple of 128",
            suh.len(),
            xh.len()
        )));
    }
    let mut xp = [std::ptr::null::<f32>(); 8];
    let mut sp = [std::ptr::null::<u16>(); 8];
    let mut hp = [std::ptr::null_mut::<f32>(); 8];
    for z in 0..n {
        xp[z] = x[z].as_f32();
        sp[z] = suh[z].as_const_ptr().cast();
        hp[z] = xh[z].as_f32();
    }
    // SAFETY: each slice is a live device buffer of at least k elements and
    // the pointers arrays live across the launch call.
    unsafe {
        inkwell_dense_had_in_n(
            xp.as_ptr(),
            sp.as_ptr(),
            hp.as_ptr().cast(),
            dim(ctx, "n", n)?,
            dim(ctx, "k", k)?,
            stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// Dense fused GEMV + `had_out` for one projection (master's `gemv_sf_ch2`):
/// `y = svh .* (H128 * affine(xh @ dec(W)))`, split-K partials in `t`, strip
/// counters in `ctr` (pre-zeroed once; the kernel self-resets them).
///
/// # Errors
/// [`Error::Invalid`] on unsupported shapes, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn dense_gemv_sf_ch2(
    trel: &DeviceSlice,
    xh: &DeviceSlice,
    svh: &DeviceSlice,
    y_out: &DeviceSlice,
    t_part: &DeviceSlice,
    ctr: &DeviceSlice,
    k_in: usize,
    n_out: usize,
    rate: Rate,
    nky: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_dense_gemv_sf_ch2";
    let shp = shape(ctx, k_in, n_out, rate)?;
    let nky = dim(ctx, "nky", nky)?;
    // SAFETY: slices are live device buffers sized by the caller for the
    // validated shape; t holds nky*n floats and ctr at least tn/8 ints.
    unsafe {
        inkwell_dense_gemv_sf_ch2(
            trel.as_const_ptr().cast(),
            xh.as_f32(),
            svh.as_const_ptr().cast(),
            y_out.as_f32(),
            t_part.as_f32(),
            ctr.as_ptr().cast(),
            shp.tk,
            shp.tn,
            i32::from(rate.ka),
            i32::from(rate.halfk),
            nky,
            stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// Fused multi-projection dense GEMV batch (master's `gemv_batchf`): one
/// launch over every (projection, k-slice, tile) block; each output is
/// bit-identical to a separate [`dense_gemv_sf_ch2`] launch.
///
/// # Errors
/// [`Error::Invalid`] on a malformed batch, [`Error::Cuda`] on launch failure.
pub fn dense_gemv_batchf(args: &DenseGemvBatchArgs, stream: &CudaStream) -> Result<()> {
    let ctx = "exl3_dense_gemv_batchf";
    let total = usize::try_from(args.total).unwrap_or(0);
    if total == 0 || total > args.map.len() {
        return Err(Error::Invalid(format!("{ctx}: total {}", args.total)));
    }
    // SAFETY: args' pointers are live device buffers sized by the caller;
    // the struct is copied into the launch's parameter buffer. The module
    // (nvcc-compiled) kernel is tried first; 0 falls back to the
    // runtime-linked kernel.
    unsafe {
        if inkwell_dense_batchf_launch(
            std::ptr::from_ref(args).cast(),
            u32::try_from(args.total).unwrap_or(0),
            stream.raw(),
        ) == 0
        {
            inkwell_dense_gemv_batchf(std::ptr::from_ref(args).cast(), stream.raw());
        }
    }
    crate::sys::check_launch(ctx)
}

/// Batched input Hadamard over `m` rows: `xh[row] = H128 * (suh .* x[row]) /
/// sqrt(128)`; `x`/`xh` are `[m][k]` contiguous, `suh` is `k` f16 bits. A
/// partial trailing 128-block is zero-padded, exactly like the reference.
///
/// # Errors
/// [`Error::Invalid`] on bad shapes, [`Error::Cuda`] on launch failure.
pub fn had_in_b(
    x: &DeviceSlice,
    suh: &DeviceSlice,
    xh: &DeviceSlice,
    k: usize,
    m: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_had_in_b";
    if k == 0 {
        return Err(Error::Invalid(format!("{ctx}: k {k} must be positive")));
    }
    let (k, m) = (dim(ctx, "k", k)?, dim(ctx, "m", m)?);
    // SAFETY: slices are live device buffers of m*k / k elements.
    unsafe {
        inkwell_exl3_had_in_b(x.as_f32(), suh.as_const_ptr().cast(), xh.as_f32(), k, m, stream.raw());
    }
    crate::sys::check_launch(ctx)
}

/// M=1 input Hadamard (single row).
///
/// # Errors
/// As [`had_in_b`].
pub fn had_in(
    x: &DeviceSlice,
    suh: &DeviceSlice,
    xh: &DeviceSlice,
    k: usize,
    stream: &CudaStream,
) -> Result<()> {
    had_in_b(x, suh, xh, k, 1, stream)
}

/// Gated input Hadamard: `xh = H128 * (suh .* (a .* sigmoid(gate))) / sqrt(128)`.
///
/// # Errors
/// [`Error::Invalid`] on bad shapes, [`Error::Cuda`] on launch failure.
pub fn had_in_gated(
    a: &DeviceSlice,
    gate: &DeviceSlice,
    suh: &DeviceSlice,
    xh: &DeviceSlice,
    k: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_had_in_gated";
    if k == 0 || !k.is_multiple_of(128) {
        return Err(Error::Invalid(format!("{ctx}: k {k} must be a positive multiple of 128")));
    }
    let k = dim(ctx, "k", k)?;
    // SAFETY: slices are live device buffers of k elements.
    unsafe {
        inkwell_exl3_had_in_gated(
            a.as_f32(),
            gate.as_f32(),
            suh.as_const_ptr().cast(),
            xh.as_f32(),
            k,
            stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// Batched output Hadamard over `m` rows: `y[row] = svh .* (H128 * sum_z
/// t[z][row]) / sqrt(128)`; `t` is `[nky][m][n]` with `tstride = m*n`, `y` is
/// `[m][n]`.
///
/// # Errors
/// [`Error::Invalid`] on bad shapes, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn had_out_b(
    t: &DeviceSlice,
    svh: &DeviceSlice,
    y: &DeviceSlice,
    n: usize,
    nky: usize,
    tstride: usize,
    m: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_had_out_b";
    if n == 0 {
        return Err(Error::Invalid(format!("{ctx}: n {n} must be positive")));
    }
    let (n, nky, tstride, m) = (
        dim(ctx, "n", n)?,
        dim(ctx, "nky", nky)?,
        dim(ctx, "tstride", tstride)?,
        dim(ctx, "m", m)?,
    );
    // SAFETY: slices are live device buffers of nky*tstride / m*n elements.
    unsafe {
        inkwell_exl3_had_out_b(
            t.as_f32(),
            svh.as_const_ptr().cast(),
            y.as_f32(),
            n,
            nky,
            tstride,
            m,
            stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// M=1 output Hadamard: `y = svh .* (H128 * sum_z t[z]) / sqrt(128)`.
///
/// # Errors
/// As [`had_out_b`].
pub fn had_out(
    t: &DeviceSlice,
    svh: &DeviceSlice,
    y: &DeviceSlice,
    n: usize,
    nky: usize,
    tstride: usize,
    stream: &CudaStream,
) -> Result<()> {
    had_out_b(t, svh, y, n, nky, tstride, 1, stream)
}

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

/// Prefill input Hadamard over `m` rows (k multiple of 128).
///
/// # Errors
/// [`Error::Invalid`] on bad shapes, [`Error::Cuda`] on launch failure.
pub fn had_in_pf(
    x: &DeviceSlice,
    suh: &DeviceSlice,
    xh: &DeviceSlice,
    m: usize,
    k: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_had_in_pf";
    if k == 0 || !k.is_multiple_of(128) {
        return Err(Error::Invalid(format!("{ctx}: k {k} must be a positive multiple of 128")));
    }
    let (k, m) = (dim(ctx, "k", k)?, dim(ctx, "m", m)?);
    // SAFETY: slices are live device buffers of m*k / k elements. The nvcc
    // module copy is tried first (fail-closed).
    unsafe {
        if super::q4cubin::had_in_pf(
            x.as_f32(),
            suh.as_const_ptr().cast(),
            xh.as_f32(),
            m,
            k,
            stream,
        ) {
            return Ok(());
        }
        inkwell_exl3_had_in_pf(x.as_f32(), suh.as_const_ptr().cast(), xh.as_f32(), m, k, stream.raw());
    }
    crate::sys::check_launch(ctx)
}

/// Transform gate/up, apply `SwiGLU`, and transform the 512-wide down input.
///
/// # Errors
/// Invalid plane size or CUDA launch failure.
pub fn pf_swiglu(
    gt: &DeviceSlice, ut: &DeviceSlice, scales: [&DeviceSlice; 3], xh: &DeviceSlice,
    rows: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_pf_swiglu";
    if !(1..=256).contains(&rows)
        || [gt, ut, xh].iter().any(|s| s.len() < rows * 512 * 4)
        || scales.iter().any(|s| s.len() < 512 * 2)
    {
        return Err(Error::Invalid(format!("{ctx}: invalid planes")));
    }
    // SAFETY: all inputs and outputs cover the checked fixed-width rows.
    unsafe {
        inkwell_exl3_pf_swiglu(gt.as_f32(), ut.as_f32(), scales[0].as_const_ptr().cast(),
            scales[1].as_const_ptr().cast(), scales[2].as_const_ptr().cast(),
            xh.as_f32(), dim(ctx, "rows", rows)?, stream.raw());
    }
    crate::sys::check_launch(ctx)
}

/// Prefill output Hadamard over `m` rows (n multiple of 128).
///
/// # Errors
/// [`Error::Invalid`] on bad shapes, [`Error::Cuda`] on launch failure.
pub fn had_out_pf(
    t: &DeviceSlice,
    svh: &DeviceSlice,
    y: &DeviceSlice,
    m: usize,
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_had_out_pf";
    if n == 0 || !n.is_multiple_of(128) {
        return Err(Error::Invalid(format!("{ctx}: n {n} must be a positive multiple of 128")));
    }
    let (n, m) = (dim(ctx, "n", n)?, dim(ctx, "m", m)?);
    // SAFETY: slices are live device buffers of m*n elements. The nvcc
    // module copy is tried first (fail-closed).
    unsafe {
        if super::q4cubin::had_out_pf(
            t.as_f32(),
            svh.as_const_ptr().cast(),
            y.as_f32(),
            m,
            n,
            stream,
        ) {
            return Ok(());
        }
        inkwell_exl3_had_out_pf(
            t.as_f32(),
            svh.as_const_ptr().cast(),
            y.as_f32(),
            m,
            n,
            stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// Prefill GEMM stage: `t = xh @ dec(W)` with the affine epilogue; M <= 32
/// takes the BM=32 core, larger M the BM=64 core.
///
/// # Errors
/// [`Error::Invalid`] on bad shapes, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
#[allow(clippy::many_single_char_names, reason = "t/m/k/n are the GEMM's own dimension names")]
pub fn gemm_pf(
    trel: &DeviceSlice,
    xh: &DeviceSlice,
    t: &DeviceSlice,
    m: usize,
    k: usize,
    n: usize,
    rate: Rate,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_gemm_pf";
    let s = shape(ctx, k, n, rate)?;
    let words_bytes = m * k;
    let scales_bytes = words_bytes / 4;
    let input_bytes = words_bytes * 4;
    if pf_dp4a_enabled() && m >= 16 && k.is_multiple_of(32) && n.is_multiple_of(64)
        && xh.len() >= input_bytes + words_bytes + scales_bytes
    {
        let q = xh.range(input_bytes, words_bytes);
        let scales = xh.range(input_bytes + words_bytes, scales_bytes);
        // SAFETY: the optional tail is disjoint from input and output.
        let launched = unsafe {
            inkwell_exl3_try_gemm_pf_dp4a(trel.as_const_ptr().cast(), xh.as_f32(), t.as_f32(),
                q.as_ptr().cast(), scales.as_f32(), dim(ctx, "m", m)?, s.tk, s.tn,
                i32::from(rate.ka), i32::from(rate.halfk), stream.raw())
        };
        if launched != 0 {
            return crate::sys::check_launch(ctx);
        }
    }
    let m = dim(ctx, "m", m)?;
    // SAFETY: slices are live device buffers sized for the validated shape.
    // The nvcc module copy is tried first (fail-closed).
    unsafe {
        if super::q4cubin::gemm_pf(
            trel.as_const_ptr().cast(),
            xh.as_f32(),
            t.as_f32(),
            m,
            s.tk,
            s.tn,
            i32::from(rate.ka),
            i32::from(rate.halfk),
            stream,
        ) {
            return Ok(());
        }
        inkwell_exl3_gemm_pf(
            trel.as_const_ptr().cast(),
            xh.as_f32(),
            t.as_f32(),
            m,
            s.tk,
            s.tn,
            i32::from(rate.ka),
            i32::from(rate.halfk),
            stream.raw(),
        );
    }
    crate::sys::check_launch(ctx)
}

/// Whether the optional Q8 workspace should be reserved for prefill.
#[must_use]
pub fn pf_dp4a_enabled() -> bool {
    pf_dp4a_mode() != 0
}

/// Prefill DP4A mode: disabled, fused trellis, or hybrid staged Q8.
pub fn pf_dp4a_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match inkwell_core::runtime_config::startup_var("INKWELL_EXL3_PF_DP4A").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

/// Producer feeding a prefill GEMM.
#[derive(Debug, Clone, Copy)]
pub enum PfInput<'a> {
    /// Raw activation and input Hadamard scales.
    Had(&'a DeviceSlice, &'a DeviceSlice),
    /// Gate/up GEMM outputs and the two output scales plus down input scale.
    SwiGlu(&'a DeviceSlice, &'a DeviceSlice, [&'a DeviceSlice; 3]),
}

/// Try a fused producer and DP4A GEMM. A false result enqueues nothing.
///
/// # Errors
/// Invalid shape or a CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn try_pf_fused(
    src: PfInput<'_>, trel: &DeviceSlice, scratch: &DeviceSlice, output: &DeviceSlice,
    w_q8: Option<&DeviceSlice>,
    m: usize, k: usize, n: usize, rate: Rate, stream: &CudaStream,
) -> Result<bool> {
    static STAGED_MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    if !pf_dp4a_enabled() || m < 16 || !k.is_multiple_of(128) || !n.is_multiple_of(64) {
        return Ok(false);
    }
    let bytes = m * k;
    if scratch.len() < bytes * 5 + bytes / 4 {
        return Ok(false);
    }
    let ctx = "exl3_try_pf_fused";
    let shape = shape(ctx, k, n, rate)?;
    let quantized = scratch.range(bytes * 4, bytes);
    let scales = scratch.range(bytes * 5, bytes / 4);
    let (input, up, s0, s1, s2) = match src {
        PfInput::Had(input, suh) if input.len() >= bytes * 4 && suh.len() >= k * 2 =>
            (input.as_f32(), core::ptr::null(), suh.as_const_ptr().cast(),
              core::ptr::null(), core::ptr::null()),
        PfInput::SwiGlu(gate_row, up_row, [gs, us, ds]) if k == 512 && gate_row.len() >= bytes * 4
            && up_row.len() >= bytes * 4 && [gs, us, ds].iter().all(|s| s.len() >= k * 2) =>
            (gate_row.as_f32(), up_row.as_f32().cast_const(), gs.as_const_ptr().cast(),
             us.as_const_ptr().cast(), ds.as_const_ptr().cast()),
        _ => return Ok(false),
    };
    let staged = w_q8.filter(|staged| pf_dp4a_mode() == 2 && m >= *STAGED_MIN.get_or_init(|| {
        inkwell_core::runtime_config::startup_var("INKWELL_EXL3_PF_DP4A_STAGED_MIN").ok()
            .and_then(|v| v.parse().ok()).filter(|v| (16..=129).contains(v)).unwrap_or(129)
    })
        && k.checked_mul(n).is_some_and(|bytes| bytes <= staged.len())
        && (staged.as_ptr() as usize).is_multiple_of(16))
        .map_or(core::ptr::null_mut(), |staged| staged.as_ptr().cast());
    // SAFETY: checked producer planes and disjoint Q8 scratch; GEMM uses the
    // same trellis/output contract as gemm_pf. Both launches share a stream.
    let launched = unsafe {
        inkwell_exl3_try_pf_fused(trel.as_const_ptr().cast(), input, up, s0, s1, s2,
            quantized.as_ptr().cast(), scales.as_f32(), output.as_f32(), dim(ctx, "m", m)?,
            shape.tk, shape.tn, i32::from(rate.ka), i32::from(rate.halfk), staged, stream.raw())
    };
    if launched != 0 { crate::sys::check_launch(ctx)?; }
    Ok(launched != 0)
}

/// Slot-relative geometry for the grouped `MoE` projections.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GroupedProj {
    /// Trellis byte offset.
    pub trel: usize,
    /// Input scale byte offset.
    pub suh: usize,
    /// Output scale byte offset.
    pub svh: usize,
    /// Integer part of the EXL3 rate.
    pub ka: i32,
    /// Half-bit flag.
    pub hk: i32,
}

/// Shared expert slot layout for grouped prefill.
#[repr(C)]
#[derive(Debug)]
pub struct GroupedGeom {
    /// Gate, up, down in that order.
    pub proj: [GroupedProj; 3],
    /// Bank stride in bytes.
    pub slot_bytes: usize,
}

unsafe extern "C" {
    fn inkwell_exl3_grouped_supported() -> i32;
    fn inkwell_exl3_grouped(x: *const f32, bank: *const u8, desc: *const i32,
        xh: *mut u8, gu: *mut f32, raw: *mut f32, dn: *mut f32,
        geom: *const GroupedGeom, tiles: i32, n_use: i32, rows: i32, stream: *mut core::ffi::c_void);
}

/// Whether grouped prefill can launch on the current CUDA device.
#[must_use]
pub fn grouped_supported() -> bool {
    // SAFETY: the query has no pointer arguments.
    unsafe { inkwell_exl3_grouped_supported() != 0 }
}

/// Enqueue the five grouped prefill stages.
///
/// # Safety
/// Descriptor slots and pair IDs must be in bounds and pair IDs must be unique.
/// Scratch must be disjoint and sized for all tiles. The caller keeps allocations
/// live and ordered on this stream.
/// # Errors
/// Invalid dimensions or a CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub unsafe fn grouped(
    x: &DeviceSlice, bank: &DeviceSlice, desc: &DeviceSlice, xh: &DeviceSlice,
    gu: &DeviceSlice, raw: &DeviceSlice, dn: &DeviceSlice, geom: &GroupedGeom,
    tiles: usize, n_use: usize, rows: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_grouped";
    // SAFETY: the caller guarantees descriptor and scratch validity.
    unsafe {
        inkwell_exl3_grouped(x.as_f32(), bank.as_const_ptr().cast(), desc.as_const_ptr().cast(),
            xh.as_ptr().cast(), gu.as_f32(), raw.as_f32(), dn.as_f32(), geom,
            dim(ctx, "tiles", tiles)?, dim(ctx, "n_use", n_use)?, dim(ctx, "rows", rows)?, stream.raw());
    }
    crate::sys::check_launch(ctx)
}

#[test]
fn supported_rates_are_explicit() {
    for ka in 0..=8 {
        for halfk in [false, true] {
            let rate = Rate { ka, halfk };
            assert_eq!(rate.valid(), [3, 4, 5, 6, 7, 8, 10, 12].contains(&(2 * ka + u8::from(halfk))));
        }
    }
}
