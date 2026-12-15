//! Launch table for the `inkling/` kernel group: static `extern "C"` symbols
//! wrapped in typed launchers, no dynamic lookup on the hot path
//! (DESIGN §5).
//!
//! Geometry is Inkling's: `head_dim = 128`, `n_head = 3 * n_head_kv`
//! (24/8), so every kernel here hard-codes a 128-wide register tile and the
//! three-query-heads-per-KV-head grouping. KV payloads are FP16 (exact
//! default) or E4M3 (opt-in); each launcher states which it reads.

use crate::sys::check_launch as check;
use inkwell_core::{Error, Result};

use crate::arena::DeviceSlice;
use crate::stream::CudaStream;

/// Head dimension the Inkling kernels are tiled for.
pub const HEAD_DIM: usize = 128;

/// Largest split grid the partials table and the reduce kernel accept.
pub const MAX_SPLIT: usize = 512;

/// Floats per chunk partial: `max`, `den`, then `HEAD_DIM` accumulator
/// values.
pub const PART_STRIDE: usize = HEAD_DIM + 2;

/// Largest KV length the single-block exact path can stage: its dynamic
/// shared memory is `3 * n_kv + 384` floats on top of the 32 KiB row buffer,
/// and a block gets 48 KiB.
pub const EXACT_MAX_NKV: usize = (48 * 1024 - 33_152) / 12 - 128;

/// KV length at which [`attn_decode`] stops using the single-block path.
/// Under it one CTA per KV head owns the whole window and never pays for the
/// partials round trip; past it the split grid wins by using every SM. 320 is
/// the crossover the Inkwell donor measured on the same shape.
pub const SPLIT_MIN_NKV: usize = 320;

/// KV cache payload format. The Inkling ports keep exactly these two
/// (DESIGN §6.5); INT8/E5M2/K8V4 are not ported.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvFormat {
    /// IEEE binary16, the exact default.
    F16,
    /// `E4M3FN`: 4 exponent bits, 3 mantissa, saturating at 448.
    E4M3,
}

impl KvFormat {
    /// ABI id matching `INK_KV_*` in `kernels/include/inkling.h`.
    #[must_use]
    pub fn id(self) -> i32 {
        match self {
            Self::F16 => 0,
            Self::E4M3 => 1,
        }
    }

    /// Bytes per head-dim element in this format.
    #[must_use]
    pub fn elem_bytes(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::E4M3 => 1,
        }
    }

    /// Bytes of one head row (`HEAD_DIM` elements).
    #[must_use]
    pub fn row_bytes(self) -> usize {
        HEAD_DIM * self.elem_bytes()
    }
}

/// Ring addressing of a KV pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvRing {
    /// Compact cache: token `pos` lives at row `pos`.
    Compact,
    /// Sliding window: token `pos` lives at row `pos % cap`, overwriting
    /// `pos - cap`.
    Wrap,
}

/// One KV cache pass. Layout mirrors `InkKvSlot` in
/// `kernels/include/inkling.h`; build it with [`InkKvSlot::f16_ring`] or
/// [`InkKvSlot::e4m3_ring`] so the format and payload pointers always agree.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct InkKvSlot {
    /// E4M3 key bytes, `[cap][krow]`.
    pub kq: *mut u8,
    /// E4M3 value bytes, `[cap][vrow]`.
    pub vq: *mut u8,
    /// FP16 keys, `[n_kv_head][cap][HEAD_DIM]` halves.
    pub khp: *mut u8,
    /// FP16 values, `[n_kv_head][cap][HEAD_DIM]` halves.
    pub vhp: *mut u8,
    /// Ring capacity in tokens.
    pub cap: i32,
    /// 1 when the ring wraps at `cap`.
    pub is_swa: i32,
    /// KV heads in the ring.
    pub n_kv_head: i32,
    /// [`KvFormat::id`] of the live payload.
    pub fmt: i32,
    /// Bytes per E4M3 key row.
    pub krow: i32,
    /// Bytes per E4M3 value row.
    pub vrow: i32,
}

impl InkKvSlot {
    fn blank() -> Self {
        Self {
            kq: std::ptr::null_mut(),
            vq: std::ptr::null_mut(),
            khp: std::ptr::null_mut(),
            vhp: std::ptr::null_mut(),
            cap: 0,
            is_swa: 0,
            n_kv_head: 0,
            fmt: 0,
            krow: 0,
            vrow: 0,
        }
    }

    fn ring(slot: &mut Self, cap: usize, n_kv_head: usize, ring: KvRing) -> Result<()> {
        slot.cap = dim("kv_slot", "cap", cap)?;
        slot.n_kv_head = dim("kv_slot", "n_kv_head", n_kv_head)?;
        slot.is_swa = i32::from(ring == KvRing::Wrap);
        if cap == 0 || n_kv_head == 0 {
            return Err(Error::Invalid(
                "kv_slot: cap and n_kv_head must be positive".into(),
            ));
        }
        Ok(())
    }

    /// FP16 ring over `khp`/`vhp`, each `n_kv_head * cap * HEAD_DIM` halves.
    ///
    /// # Errors
    /// [`Error::Invalid`] on a zero extent or a dimension past `i32`.
    pub fn f16_ring(
        khp: &DeviceSlice,
        vhp: &DeviceSlice,
        cap: usize,
        n_kv_head: usize,
        ring: KvRing,
    ) -> Result<Self> {
        let mut s = Self::blank();
        Self::ring(&mut s, cap, n_kv_head, ring)?;
        s.khp = khp.as_ptr();
        s.vhp = vhp.as_ptr();
        Ok(s)
    }

    /// E4M3 ring over `kq`/`vq`, each `cap` rows of
    /// `n_kv_head * HEAD_DIM` bytes.
    ///
    /// # Errors
    /// [`Error::Invalid`] on a zero extent or a dimension past `i32`.
    pub fn e4m3_ring(
        kq: &DeviceSlice,
        vq: &DeviceSlice,
        cap: usize,
        n_kv_head: usize,
        ring: KvRing,
    ) -> Result<Self> {
        let mut s = Self::blank();
        Self::ring(&mut s, cap, n_kv_head, ring)?;
        s.fmt = KvFormat::E4M3.id();
        s.krow = dim("kv_slot", "krow", n_kv_head * KvFormat::E4M3.row_bytes())?;
        s.vrow = s.krow;
        s.kq = kq.as_ptr();
        s.vq = vq.as_ptr();
        Ok(s)
    }
}

/// Strides of one attention view: K/V in bytes (format dependent), Q and bias
/// in f32 elements. The byte form is what lets the same kernel read FP16 and
/// E4M3 rows.
#[derive(Debug, Clone, Copy)]
pub struct AttnStrides {
    /// K row stride, bytes.
    pub k_s1: usize,
    /// K head stride, bytes.
    pub k_s2: usize,
    /// V row stride, bytes.
    pub v_s1: usize,
    /// V head stride, bytes.
    pub v_s2: usize,
    /// Q head stride, f32 elements.
    pub q_s2: usize,
    /// Bias head stride, f32 elements.
    pub b_s2: usize,
}

impl AttnStrides {
    /// Strides for a `[n_kv][n_kv_head][HEAD_DIM]` KV cache (fp16 halves or
    /// E4M3 bytes per element), a `[nh][HEAD_DIM]` query and a `[n_kv][nh]`
    /// bias: the layout the decode kernels address as
    /// `K[row * k_s1 + head * k_s2 + dim]`.
    #[must_use]
    pub fn contiguous(fmt: KvFormat, n_kv_head: usize, nh: usize) -> Self {
        let (row, head) = (n_kv_head * fmt.row_bytes(), fmt.row_bytes());
        Self {
            k_s1: row,
            k_s2: head,
            v_s1: row,
            v_s2: head,
            q_s2: HEAD_DIM,
            b_s2: nh,
        }
    }
}

/// Size in floats of the partials buffer for a `nchunks`-wide split grid.
#[must_use]
pub fn split_partials_len(nh: usize, nchunks: usize) -> usize {
    nh * nchunks * PART_STRIDE
}

unsafe extern "C" {
    fn inkwell_attn_decode_gqa3_exact(
        k: *const u8,
        v: *const u8,
        q: *const f32,
        bias: *const f32,
        mask: *const f32,
        out: *mut f32,
        n_kv_head: i32,
        n_kv: i32,
        d_nkv: *const i32,
        k_s1: i32,
        k_s2: i32,
        v_s1: i32,
        v_s2: i32,
        q_s2: i32,
        b_s2: i32,
        scale: f32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_attn_decode_splitw(
        k: *const u8,
        v: *const u8,
        q: *const f32,
        bias: *const f32,
        mask: *const f32,
        part: *mut f32,
        nh: i32,
        n_kv_head: i32,
        n_kv: i32,
        d_nkv: *const i32,
        d_row0: *const i32,
        k_s1: i32,
        k_s2: i32,
        v_s1: i32,
        v_s2: i32,
        q_s2: i32,
        b_s2: i32,
        scale: f32,
        chunk_len: i32,
        fmt: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_attn_decode_reduce(
        part: *const f32,
        mask: *const f32,
        out: *mut f32,
        nh: i32,
        n_kv: i32,
        d_nkv: *const i32,
        nchunks: i32,
        chunk_len: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_flash_prefill_gqa3(
        k: *const u8,
        v: *const u8,
        q: *const f32,
        out: *mut f32,
        count: i32,
        pos0: i32,
        nh: i32,
        n_kv_head: i32,
        kv_cap: i32,
        swa_win: i32,
        scale: f32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_kv_append_f16(
        kcur: *const f32,
        vcur: *const f32,
        pos: *const i32,
        slot: *const InkKvSlot,
        dep: *mut f32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_kv_append_e4m3(
        kcur: *const f32,
        vcur: *const f32,
        pos: *const i32,
        slot: *const InkKvSlot,
        dep: *mut f32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_kv_write_batch_f16(
        k: *const f32,
        v: *const f32,
        slot: *const InkKvSlot,
        count: i32,
        pos0: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_kv_write_batch_e4m3(
        k: *const f32,
        v: *const f32,
        slot: *const InkKvSlot,
        count: i32,
        pos0: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_kv_quant_e4m3(
        src: *const f32,
        dst: *mut u8,
        n: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_softcap(x: *mut f32, n: i32, cap: f32, stream: crate::sys::cudaStream_t);
    fn inkwell_clip(
        x: *mut f32,
        scale: *const f32,
        dim: i32,
        n_rows: i32,
        threshold: f32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_clip_l2(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        d: i32,
        h: i32,
        threshold: f32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_kv_sconv(
        wk: *const u8,
        wv: *const u8,
        xk: *const f32,
        xv: *const f32,
        dk: *mut f32,
        dv: *mut f32,
        nrows: i32,
        ncols2: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_mix_ptrs(
        rowptr: *const *const f32,
        q: *const f32,
        out: *mut f32,
        embd: i32,
        rows: i32,
        qcols: i32,
        scale: f32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_mix_ptrs_dev(
        rows_dev: *const *const f32,
        nrows_dev: *const i32,
        q: *const f32,
        out: *mut f32,
        embd: i32,
        qcols: i32,
        scale: f32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_mix_launch(
        rowptr: *const *const f32,
        q: *const f32,
        out: *mut f32,
        embd: i32,
        rows: i32,
        scale: f32,
        xb: u32,
        qcols: u32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    fn inkwell_mix_dev_launch(
        rows_dev: *const *const f32,
        nrows_dev: *const i32,
        q: *const f32,
        out: *mut f32,
        embd: i32,
        scale: f32,
        xb: u32,
        qcols: u32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn inkwell_attn_qkvr_prep(
        proj: *const f32,
        nmax: i32,
        dynkv: *const f32,
        kw: *const f32,
        vw: *const f32,
        qw: *const f32,
        rw: *const f32,
        tau: *const f32,
        state: *mut f32,
        k_region_off: i32,
        v_region_off: i32,
        out: *mut f32,
        kvpos: *const i32,
        kdst: *mut u8,
        vdst: *mut u8,
        kvcap: i32,
        hd: i32,
        nh: i32,
        hkv: i32,
        nrel: i32,
        conv_scale: f32,
        qk_thr: f32,
        rel_thr: f32,
        sink_w: *const u8,
        sink_inp: *const f32,
        sink_rel_bias: *const u8,
        sink_pos: *const i32,
        sink_dnkv: *const i32,
        sink_bias_off: i32,
        sink_ystride: i32,
        sink_nkv_static: i32,
        sink_ncols2: i32,
        sink_mode: i32,
        sink_swa: i32,
        sink_rel_extent: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_ctrl_apply(
        g3: *const f32,
        cur: *const f32,
        msg: *const f32,
        y: *mut f32,
        n: i32,
        ng: i32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_gf_apply(
        x: *const u8,
        x_is_bf16: i32,
        y: *const f32,
        cur: *const f32,
        msg: *const f32,
        dst: *mut f32,
        n: i32,
        fo: i32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    fn inkwell_ctrl_triad(
        x0: *const *const f32,
        x1: *const *const f32,
        down: *const *const u8,
        gates: *const *mut f32,
        wg: *const *const u8,
        wf: *const *const u8,
        cur: *const *const f32,
        msg: *const *const f32,
        dst: *const *mut f32,
        n: i32,
        eps: f32,
        stream: crate::sys::cudaStream_t,
    );
    #[allow(clippy::too_many_arguments)]
    fn inkwell_ctrl_one(
        x0: *const f32,
        x1: *const f32,
        down: *const u8,
        gate: *mut f32,
        wg: *const u8,
        wf: *const u8,
        cur: *const f32,
        msg: *const f32,
        dst: *mut f32,
        n: i32,
        eps: f32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_rmsnorm_mul3(
        xs: *const *const f32,
        ws: *const *const f32,
        outs: *const *mut f32,
        rows: i32,
        n: i32,
        eps: f32,
        stream: crate::sys::cudaStream_t,
    );
    fn inkwell_rmsnorm_mul3_launch(
        xs: *const *const f32,
        ws: *const *const f32,
        outs: *const *mut f32,
        rows: i32,
        n: i32,
        eps: f32,
        stream: crate::sys::cudaStream_t,
    ) -> i32;
    fn inkwell_gate_router_fused(
        w: *const u8,
        x: *const f32,
        bias: *const f32,
        out: *mut f32,
        nrows: i32,
        ncols2: i32,
        k: i32,
        wscale: f32,
        wfloor: f32,
        stream: crate::sys::cudaStream_t,
    );
}

/// Narrow a dimension to `i32` for the C launch ABI, rejecting out-of-range
/// shapes instead of truncating.
fn dim(context: &'static str, name: &str, v: usize) -> Result<i32> {
    i32::try_from(v)
        .map_err(|_| Error::Invalid(format!("{context}: {name} {v} exceeds i32 launch limits")))
}

fn invalid(context: &'static str, message: &str) -> Error {
    Error::Invalid(format!("{context}: {message}"))
}

/// Optional `f32` device pointer; null means "not supplied" to the kernel.
fn opt_f32(d: Option<&DeviceSlice>) -> *const f32 {
    d.map_or(std::ptr::null(), ptr::<f32>)
}

/// Reinterpret an arena slice as a `T` device pointer.
///
/// Arena sub-allocations are 256-byte aligned ([`crate::arena::ARENA_ALIGN`]),
/// so the stricter `T` alignment always holds; the lint cannot see through the
/// type-erased slice.
#[allow(
    clippy::cast_ptr_alignment,
    reason = "arena slices are 256-byte aligned"
)]
fn ptr<T>(d: &DeviceSlice) -> *const T {
    d.as_const_ptr().cast::<T>()
}

/// Mutable form of [`ptr`].
#[allow(
    clippy::cast_ptr_alignment,
    reason = "arena slices are 256-byte aligned"
)]
fn ptr_mut<T>(d: &DeviceSlice) -> *mut T {
    d.as_ptr().cast::<T>()
}

/// Exact single-block GQA3 decode: one CTA per KV head scores the whole window
/// in f32 and softmaxes it exactly, then applies it to V.
///
/// `k`/`v` are FP16 (`head_dim` 128) views described by `st`;
/// `bias` is `[n_kv][b_s2]` per query head, `mask` holds `n_kv` additive
/// entries plus the zero-logit sink at `mask[n_kv]`. `out` is
/// `[n_kv_head * 3][HEAD_DIM]`. `d_nkv`, when given, is a device `i32` that
/// overrides `n_kv` at execution time (fixed-grid graph capture).
///
/// The path is structurally GQA3: the caller must supply exactly
/// `3 * n_kv_head` query heads, since the C wrapper derives the head count
/// from the KV head count. [`attn_decode`] enforces that before dispatching
/// here.
///
/// # Errors
/// [`Error::Invalid`] on an empty shape or `n_kv > `[`EXACT_MAX_NKV`],
/// [`Error::Cuda`] when the launch fails.
#[allow(
    clippy::too_many_arguments,
    reason = "launch ABI mirrors the C signature"
)]
pub fn attn_decode_exact(
    k: &DeviceSlice,
    v: &DeviceSlice,
    q: &DeviceSlice,
    bias: &DeviceSlice,
    mask: &DeviceSlice,
    out: &DeviceSlice,
    n_kv_head: usize,
    n_kv: usize,
    d_nkv: Option<&DeviceSlice>,
    st: AttnStrides,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "attn_decode_exact";
    if n_kv == 0 || n_kv_head == 0 {
        return Err(invalid(ctx, "n_kv and n_kv_head must be positive"));
    }
    // The dynamic shared memory is sized from the *host* `n_kv` even when a
    // device scalar supplies the live length, so the capacity itself must fit
    // the block limit.
    if n_kv > EXACT_MAX_NKV {
        return Err(invalid(
            ctx,
            "n_kv past the single-block shared-memory limit",
        ));
    }
    let (n_kv_head, n_kv) = (dim(ctx, "n_kv_head", n_kv_head)?, dim(ctx, "n_kv", n_kv)?);
    let (k_s1, k_s2) = (dim(ctx, "k_s1", st.k_s1)?, dim(ctx, "k_s2", st.k_s2)?);
    let (v_s1, v_s2) = (dim(ctx, "v_s1", st.v_s1)?, dim(ctx, "v_s2", st.v_s2)?);
    let (q_s2, b_s2) = (dim(ctx, "q_s2", st.q_s2)?, dim(ctx, "b_s2", st.b_s2)?);
    // SAFETY: every slice is a live device buffer sized by the caller for the
    // stride/length combination above; the optional length scalar is an i32.
    unsafe {
        inkwell_attn_decode_gqa3_exact(
            k.as_const_ptr(),
            v.as_const_ptr(),
            q.as_f32(),
            bias.as_f32(),
            mask.as_f32(),
            out.as_f32(),
            n_kv_head,
            n_kv,
            d_nkv.map_or(std::ptr::null(), ptr::<i32>),
            k_s1,
            k_s2,
            v_s1,
            v_s2,
            q_s2,
            b_s2,
            scale,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Split-K decode attention plus its merge: one pass over `chunk_len`-sized
/// KV chunks in `part`, then the reduce that folds them with the sink.
///
/// `n_kv` is the grid capacity (the widest length the caller will ever pass
/// through `d_nkv`); `part` must hold [`split_partials_len`]`(nh, nchunks)`
/// floats where `nchunks = ceil(n_kv / chunk_len)`, and `out` is
/// `[nh][HEAD_DIM]`. `fmt` selects the K/V row format; both use `st`'s byte
/// strides.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape or a `part` buffer that is too small,
/// [`Error::Cuda`] when a launch fails.
#[allow(
    clippy::too_many_arguments,
    reason = "launch ABI mirrors the C signature"
)]
pub fn attn_decode_split(
    k: &DeviceSlice,
    v: &DeviceSlice,
    q: &DeviceSlice,
    bias: &DeviceSlice,
    mask: &DeviceSlice,
    part: &DeviceSlice,
    out: &DeviceSlice,
    nh: usize,
    n_kv_head: usize,
    n_kv: usize,
    d_nkv: Option<&DeviceSlice>,
    d_row0: Option<&DeviceSlice>,
    st: AttnStrides,
    fmt: KvFormat,
    chunk_len: usize,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "attn_decode_split";
    if n_kv == 0 || n_kv_head == 0 || nh == 0 || chunk_len == 0 {
        return Err(invalid(
            ctx,
            "n_kv, n_kv_head, nh and chunk_len must be positive",
        ));
    }
    if !nh.is_multiple_of(n_kv_head) {
        return Err(invalid(ctx, "nh must be a multiple of n_kv_head"));
    }
    let nchunks = n_kv.div_ceil(chunk_len);
    if nchunks > MAX_SPLIT {
        return Err(invalid(ctx, "split grid past MAX_SPLIT; raise chunk_len"));
    }
    if part.len() < split_partials_len(nh, nchunks) * 4 {
        return Err(invalid(
            ctx,
            "partials buffer smaller than nh * nchunks * 130 f32",
        ));
    }
    let nsub = (nh / n_kv_head).div_ceil(3);
    if n_kv_head * nsub > 65_535 {
        return Err(invalid(ctx, "grid y dimension past 65535"));
    }
    let (nh_i, hkv_i) = (dim(ctx, "nh", nh)?, dim(ctx, "n_kv_head", n_kv_head)?);
    let (n_kv_i, nchunks_i) = (dim(ctx, "n_kv", n_kv)?, dim(ctx, "nchunks", nchunks)?);
    let (chunk_i, fmt_i) = (dim(ctx, "chunk_len", chunk_len)?, fmt.id());
    let (k_s1, k_s2) = (dim(ctx, "k_s1", st.k_s1)?, dim(ctx, "k_s2", st.k_s2)?);
    let (v_s1, v_s2) = (dim(ctx, "v_s1", st.v_s1)?, dim(ctx, "v_s2", st.v_s2)?);
    let (q_s2, b_s2) = (dim(ctx, "q_s2", st.q_s2)?, dim(ctx, "b_s2", st.b_s2)?);
    let d_ptr = d_nkv.map_or(std::ptr::null(), ptr::<i32>);
    let row0_ptr = d_row0.map_or(std::ptr::null(), ptr::<i32>);
    // SAFETY: every slice is a live device buffer sized by the caller for the
    // shape validated above.
    unsafe {
        inkwell_attn_decode_splitw(
            k.as_const_ptr(),
            v.as_const_ptr(),
            q.as_f32(),
            bias.as_f32(),
            mask.as_f32(),
            part.as_f32(),
            nh_i,
            hkv_i,
            n_kv_i,
            d_ptr,
            row0_ptr,
            k_s1,
            k_s2,
            v_s1,
            v_s2,
            q_s2,
            b_s2,
            scale,
            chunk_i,
            fmt_i,
            stream.raw(),
        );
    }
    check(ctx)?;
    // SAFETY: same buffers; `part` was written by the launch above on the same
    // stream, so read-after-write is ordered.
    unsafe {
        inkwell_attn_decode_reduce(
            part.as_f32(),
            mask.as_f32(),
            out.as_f32(),
            nh_i,
            n_kv_i,
            d_ptr,
            nchunks_i,
            chunk_i,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Decode attention with the path chosen from the shape: the single-block
/// exact kernel for the GQA3 grouping below [`SPLIT_MIN_NKV`], the split kernel
/// otherwise.
///
/// # Errors
/// As [`attn_decode_exact`] and [`attn_decode_split`].
#[allow(
    clippy::too_many_arguments,
    reason = "launch ABI mirrors the C signature"
)]
pub fn attn_decode(
    k: &DeviceSlice,
    v: &DeviceSlice,
    q: &DeviceSlice,
    bias: &DeviceSlice,
    mask: &DeviceSlice,
    part: &DeviceSlice,
    out: &DeviceSlice,
    nh: usize,
    n_kv_head: usize,
    n_kv: usize,
    d_nkv: Option<&DeviceSlice>,
    d_row0: Option<&DeviceSlice>,
    st: AttnStrides,
    fmt: KvFormat,
    chunk_len: usize,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    if fmt == KvFormat::F16 && nh == 3 * n_kv_head && n_kv < SPLIT_MIN_NKV {
        return attn_decode_exact(
            k, v, q, bias, mask, out, n_kv_head, n_kv, d_nkv, st, scale, stream,
        );
    }
    attn_decode_split(
        k, v, q, bias, mask, part, out, nh, n_kv_head, n_kv, d_nkv, d_row0, st, fmt, chunk_len,
        scale, stream,
    )
}

/// Exact f32-softmax prefill attention (causal + sliding window) over an FP16
/// ring: one CTA per (KV head, 32-query block), K/V tiles reused by the three
/// GQA query heads.
///
/// `q`/`out` are `[count][nh][HEAD_DIM]` with `nh == 3 * n_kv_head`, `k`/`v`
/// are `[n_kv_head][kv_cap][HEAD_DIM]` halves and row `p` holds position
/// `p % swa_win` when `swa_win` is non-zero (0 = no window). Query row `c`
/// sits at absolute position `pos0 + c`.
///
/// # Errors
/// [`Error::Invalid`] on a zero extent or a dimension past `i32`,
/// [`Error::Cuda`] when the launch fails.
#[allow(
    clippy::too_many_arguments,
    reason = "launch ABI mirrors the C signature"
)]
pub fn flash_prefill_gqa3(
    k: &DeviceSlice,
    v: &DeviceSlice,
    q: &DeviceSlice,
    out: &DeviceSlice,
    count: usize,
    pos0: usize,
    nh: usize,
    n_kv_head: usize,
    kv_cap: usize,
    swa_win: usize,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "flash_prefill_gqa3";
    if count == 0 || nh == 0 || n_kv_head == 0 || kv_cap == 0 {
        return Err(invalid(
            ctx,
            "count, nh, n_kv_head and kv_cap must be positive",
        ));
    }
    if nh != 3 * n_kv_head {
        return Err(invalid(ctx, "prefill path needs nh == 3 * n_kv_head"));
    }
    if swa_win != 0 && swa_win > kv_cap {
        return Err(invalid(ctx, "swa_win cannot exceed kv_cap"));
    }
    let (count_i, pos0_i) = (dim(ctx, "count", count)?, dim(ctx, "pos0", pos0)?);
    let (nh_i, hkv_i) = (dim(ctx, "nh", nh)?, dim(ctx, "n_kv_head", n_kv_head)?);
    let (cap_i, swa_i) = (dim(ctx, "kv_cap", kv_cap)?, dim(ctx, "swa_win", swa_win)?);
    // SAFETY: slices are live device buffers of the documented shape.
    unsafe {
        inkwell_flash_prefill_gqa3(
            k.as_const_ptr(),
            v.as_const_ptr(),
            q.as_f32(),
            out.as_f32(),
            count_i,
            pos0_i,
            nh_i,
            hkv_i,
            cap_i,
            swa_i,
            scale,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Append one token to the KV ring: `kcur`/`vcur` are
/// `[n_kv_head][HEAD_DIM]` f32 rows for position `*pos` (a device scalar), and
/// `dep`, when given, receives 1.0 from the last thread so a dependent launch
/// can order behind the write. The slot's format picks the kernel.
///
/// # Errors
/// [`Error::Cuda`] when the launch fails.
pub fn kv_append(
    slot: &InkKvSlot,
    kcur: &DeviceSlice,
    vcur: &DeviceSlice,
    pos: &DeviceSlice,
    dep: Option<&DeviceSlice>,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "kv_append";
    let dep = dep.map_or(std::ptr::null_mut(), ptr_mut::<f32>);
    if slot.fmt == KvFormat::E4M3.id() {
        // SAFETY: buffers are live device allocations, the slot describes
        // their layout, and `pos` is a device i32.
        unsafe {
            inkwell_kv_append_e4m3(
                kcur.as_f32(),
                vcur.as_f32(),
                ptr::<i32>(pos),
                slot,
                dep,
                stream.raw(),
            );
        }
    } else {
        // SAFETY: as above, FP16 ring payload.
        unsafe {
            inkwell_kv_append_f16(
                kcur.as_f32(),
                vcur.as_f32(),
                ptr::<i32>(pos),
                slot,
                dep,
                stream.raw(),
            );
        }
    }
    check(ctx)
}

/// Batch-write `count` prefill tokens starting at position `pos0` into the KV
/// ring, reproducing the single-token ring ordering exactly.
///
/// `k`/`v` are `[count][n_kv_head][HEAD_DIM]` f32 rows.
///
/// # Errors
/// [`Error::Invalid`] on a zero extent, [`Error::Cuda`] when the launch fails.
pub fn kv_write_batch(
    slot: &InkKvSlot,
    k: &DeviceSlice,
    v: &DeviceSlice,
    count: usize,
    pos0: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "kv_write_batch";
    if count == 0 {
        return Ok(());
    }
    let (count_i, pos0_i) = (dim(ctx, "count", count)?, dim(ctx, "pos0", pos0)?);
    if slot.fmt == KvFormat::E4M3.id() {
        // SAFETY: buffers are live device allocations matching the slot layout.
        unsafe {
            inkwell_kv_write_batch_e4m3(
                k.as_f32(),
                v.as_f32(),
                slot,
                count_i,
                pos0_i,
                stream.raw(),
            );
        }
    } else {
        // SAFETY: as above, FP16 ring payload.
        unsafe {
            inkwell_kv_write_batch_f16(k.as_f32(), v.as_f32(), slot, count_i, pos0_i, stream.raw());
        }
    }
    check(ctx)
}

/// E4M3 quantizer for the opt-in KV path: one byte per input element,
/// saturating at 448, round-to-nearest-even, `-0` preserved.
///
/// # Errors
/// [`Error::Invalid`] when `dst` is smaller than `n`, [`Error::Cuda`] when the
/// launch fails.
pub fn kv_quant_e4m3(
    src: &DeviceSlice,
    dst: &DeviceSlice,
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "kv_quant_e4m3";
    if n == 0 {
        return Ok(());
    }
    if dst.len() < n {
        return Err(invalid(ctx, "dst buffer smaller than n bytes"));
    }
    let n = dim(ctx, "n", n)?;
    // SAFETY: `src` holds n f32 and `dst` at least n bytes, both live.
    unsafe {
        inkwell_kv_quant_e4m3(src.as_f32(), dst.as_ptr(), n, stream.raw());
    }
    check(ctx)
}

/// In-place logit softcap: `x = cap * tanh(x / cap)`.
///
/// # Errors
/// [`Error::Cuda`] when the launch fails.
pub fn softcap(x: &DeviceSlice, n: usize, cap: f32, stream: &CudaStream) -> Result<()> {
    let ctx = "softcap";
    if n == 0 {
        return Ok(());
    }
    let n = dim(ctx, "n", n)?;
    // SAFETY: `x` is a live buffer of at least n f32.
    unsafe {
        inkwell_softcap(x.as_f32(), n, cap, stream.raw());
    }
    check(ctx)
}

unsafe extern "C" {
    fn inkwell_loopcd(z: *mut f32, reference: *const f32, mask: *const u32,
        weight: *mut f32, n: i32, omega: f32, hidden: i32, stream: crate::sys::cudaStream_t);
}

/// Apply `LoopCD` to a residual or raw logits on the specified stream.
///
/// # Errors
/// Invalid buffer extents or a CUDA launch failure.
#[expect(clippy::too_many_arguments, clippy::fn_params_excessive_bools, reason = "Thin wrapper preserves the CUDA launch contract and its hidden-mode flag")]
pub fn loopcd(z: &DeviceSlice, reference: &DeviceSlice, mask: Option<&DeviceSlice>,
    weight: Option<&DeviceSlice>, n: usize, omega: f32, hidden: bool,
    stream: &CudaStream) -> Result<()> {
    if n == 0 || omega == 0.0 { return Ok(()); }
    if n > z.len() / 4 || n > reference.len() / 4
        || mask.is_some_and(|m| m.len() / 4 < n.div_ceil(32))
        || weight.is_some_and(|w| w.len() < 4) {
        return Err(Error::Invalid("LoopCD buffer is too short".into()));
    }
    // SAFETY: Device slices are owned by the engine and sized for the supplied
    // vocabulary or residual; all uses remain on the engine stream.
    unsafe {
        inkwell_loopcd(z.as_f32(), reference.as_f32(), mask.map_or(std::ptr::null(),
            |m| m.as_const_ptr().cast()), weight.map_or(std::ptr::null_mut(), DeviceSlice::as_f32),
            dim("loopcd", "n", n)?, omega, i32::from(hidden), stream.raw());
    }
    check("loopcd")
}

/// In-place row clip to an L2 norm of at most `threshold`, after an optional
/// per-channel `scale` (`[dim]`) is applied.
///
/// # Errors
/// [`Error::Invalid`] on a zero extent, [`Error::Cuda`] when the launch fails.
pub fn clip(
    x: &DeviceSlice,
    scale: Option<&DeviceSlice>,
    width: usize,
    n_rows: usize,
    threshold: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "clip";
    if width == 0 || n_rows == 0 {
        return Err(invalid(ctx, "width and n_rows must be positive"));
    }
    let (d, r) = (dim(ctx, "width", width)?, dim(ctx, "n_rows", n_rows)?);
    // SAFETY: `x` holds n_rows * dim f32 and `scale`, when present, dim f32.
    unsafe {
        inkwell_clip(x.as_f32(), opt_f32(scale), d, r, threshold, stream.raw());
    }
    check(ctx)
}

/// Per-column clip: `y = x * w * min(1, thr / (|x * w|[col] + 1e-6))` over
/// `rows` columns of `len` elements. `weights` is optional.
///
/// # Errors
/// [`Error::Invalid`] on a zero extent, [`Error::Cuda`] when the launch fails.
pub fn clip_l2(
    x: &DeviceSlice,
    weights: Option<&DeviceSlice>,
    y: &DeviceSlice,
    len: usize,
    rows: usize,
    threshold: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "clip_l2";
    if len == 0 || rows == 0 {
        return Err(invalid(ctx, "len and rows must be positive"));
    }
    let (len_i, rows_i) = (dim(ctx, "len", len)?, dim(ctx, "rows", rows)?);
    // SAFETY: `x`, `y` and optional `weights` are live buffers of rows * len f32.
    unsafe {
        inkwell_clip_l2(
            x.as_f32(),
            opt_f32(weights),
            y.as_f32(),
            len_i,
            rows_i,
            threshold,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Short-conv K/V projection: `k_out[r] = sum_c bf16(k_w[r][c]) * k_x[c]` over
/// `2 * ncols2` interleaved columns, and the same for V in one launch.
///
/// `wk`/`wv` are `[nrows][2 * ncols2]` bf16 (the top 16 bits of an f32),
/// `xk`/`xv` are `2 * ncols2` f32, and `dk`/`dv` receive `nrows` f32 each.
///
/// # Errors
/// [`Error::Invalid`] on a zero extent, [`Error::Cuda`] when the launch fails.
#[allow(
    clippy::too_many_arguments,
    reason = "launch ABI mirrors the C signature"
)]
pub fn kv_sconv(
    wk: &DeviceSlice,
    wv: &DeviceSlice,
    xk: &DeviceSlice,
    xv: &DeviceSlice,
    dk: &DeviceSlice,
    dv: &DeviceSlice,
    nrows: usize,
    ncols2: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "kv_sconv";
    if nrows == 0 || ncols2 == 0 {
        return Err(invalid(ctx, "nrows and ncols2 must be positive"));
    }
    let (r, c) = (dim(ctx, "nrows", nrows)?, dim(ctx, "ncols2", ncols2)?);
    // SAFETY: weight rows hold 2 * ncols2 bf16, inputs 2 * ncols2 f32, outputs
    // nrows f32; all are live device buffers.
    unsafe {
        inkwell_kv_sconv(
            wk.as_const_ptr(),
            wv.as_const_ptr(),
            xk.as_f32(),
            xv.as_f32(),
            dk.as_f32(),
            dv.as_f32(),
            r,
            c,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Maximum state columns the fused residual-stack mix accepts (the kernel
/// carries the pointer table in launch-parameter memory).
pub const MIX_MAX_ROWS: usize = 9;

/// Fused residual-stack softmax mix over `rows` state columns:
/// `out[:,qc] = sum_j normed(col_j) * softmax(scale * normed(col_j) . q[:,qc])[j]`.
///
/// `rowptr` holds up to [`MIX_MAX_ROWS`] host addresses of device columns
/// (`embd` f32 each, e.g. slices of one arena allocation); `q` is
/// `[qcols][embd]` f32 and `out` `[qcols][embd]` f32.
///
/// # Errors
/// [`Error::Invalid`] on an empty shape or too many rows, [`Error::Cuda`]
/// when the launch fails.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn mix_ptrs(
    rowptr: &[*const f32],
    q: &DeviceSlice,
    out: &DeviceSlice,
    embd: usize,
    rows: usize,
    qcols: usize,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "mix_ptrs";
    if rows == 0 || qcols == 0 || embd == 0 {
        return Err(invalid(ctx, "embd, rows and qcols must be positive"));
    }
    if rows > MIX_MAX_ROWS {
        return Err(invalid(ctx, "rows exceeds the fused mix limit"));
    }
    if qcols > 8 {
        return Err(invalid(ctx, "qcols exceeds the fused mix limit of 8"));
    }
    let (e, r, qc) = (
        dim(ctx, "embd", embd)?,
        dim(ctx, "rows", rows)?,
        dim(ctx, "qcols", qcols)?,
    );
    // SAFETY: each entry of `rowptr` is a live device buffer of `embd` f32;
    // `q`/`out` hold qcols * embd f32. The host pointer table is copied into
    // the launch parameters and needs no device lifetime. The module kernel
    // takes the pointer table by value (10 entries), so the table is padded
    // to the full struct size before the launch.
    unsafe {
        if embd == 2304 && inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().aux_policy.aux_mix) {
            let mut tbl = [std::ptr::null::<f32>(); MIX_MAX_ROWS + 1];
            for (i, &p) in rowptr.iter().enumerate() {
                tbl[i] = p;
            }
            if inkwell_mix_launch(
                tbl.as_ptr(),
                q.as_f32(),
                out.as_f32(),
                e,
                r,
                scale,
                if qc == 1 { 9 } else { 3 },
                u32::try_from(qc).unwrap_or(1),
                stream.raw(),
            ) == 0
            {
                inkwell_mix_ptrs(
                    rowptr.as_ptr(),
                    q.as_f32(),
                    out.as_f32(),
                    e,
                    r,
                    qc,
                    scale,
                    stream.raw(),
                );
            }
        } else {
            inkwell_mix_ptrs(
                rowptr.as_ptr(),
                q.as_f32(),
                out.as_f32(),
                e,
                r,
                qc,
                scale,
                stream.raw(),
            );
        }
    }
    check(ctx)
}

/// Graph-capture variant of [`mix_ptrs`]: the row pointer table and the
/// live row count are read from device memory at kernel run time, so a
/// captured launch replays with fresh rows. `rows_dev` holds up to
/// [`MIX_MAX_ROWS`] consecutive device pointers and `nrows_dev` one i32.
///
/// # Errors
/// [`Error::Invalid`] on an empty shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn mix_ptrs_dev(
    rows_dev: &DeviceSlice,
    nrows_dev: &DeviceSlice,
    q: &DeviceSlice,
    out: &DeviceSlice,
    embd: usize,
    qcols: usize,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "mix_ptrs_dev";
    if qcols == 0 || embd == 0 {
        return Err(invalid(ctx, "embd and qcols must be positive"));
    }
    if rows_dev.len() < MIX_MAX_ROWS * 8 {
        return Err(invalid(ctx, "row table holds fewer than 9 pointers"));
    }
    if nrows_dev.len() < 4 {
        return Err(invalid(ctx, "row count buffer too small"));
    }
    if qcols > 8 {
        return Err(invalid(ctx, "qcols exceeds the fused mix limit of 8"));
    }
    let e = dim(ctx, "embd", embd)?;
    let qc = dim(ctx, "qcols", qcols)?;
    // SAFETY: `rows_dev` holds live device addresses of `embd`-f32 columns
    // and `nrows_dev` the live row count; `q`/`out` hold qcols * embd f32.
    // The nvcc module kernel (h2304 shape) is tried first.
    unsafe {
        if embd == 2304
            && inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().aux_policy.aux_mix)
            && inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().aux_policy.aux_mixdev)
            && inkwell_mix_dev_launch(
                rows_dev.as_const_ptr().cast(),
                nrows_dev.as_const_ptr().cast(),
                q.as_f32(),
                out.as_f32(),
                e,
                scale,
                if qc == 1 { 9 } else { 3 },
                u32::try_from(qc).unwrap_or(1),
                stream.raw(),
            ) == 0
        {
            inkwell_mix_ptrs_dev(
                rows_dev.as_const_ptr().cast(),
                nrows_dev.as_const_ptr().cast(),
                q.as_f32(),
                out.as_f32(),
                e,
                qc,
                scale,
                stream.raw(),
            );
        }
    }
    check(ctx)
}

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
    kvcap: usize,
    hd: usize,
    nh: usize,
    hkv: usize,
    nrel: usize,
    conv_scale: f32,
    qk_thr: f32,
    rel_thr: f32,
    sink: Option<SinkGather<'_>>,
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

/// Loop controller: `y[i] = (cur[i] - tanh(g3[ng+i]) * cur[i]) + tanh(g3[i]) * msg[i]`.
///
/// # Errors
/// [`Error::Invalid`] on a zero extent, [`Error::Cuda`] when the launch fails.
pub fn ctrl_apply(
    g3: &DeviceSlice,
    cur: &DeviceSlice,
    msg: &DeviceSlice,
    y: &DeviceSlice,
    n: usize,
    ng: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "ctrl_apply";
    if n == 0 {
        return Err(invalid(ctx, "n must be positive"));
    }
    let (n_i, ngroups_i) = (dim(ctx, "n", n)?, dim(ctx, "ng", ng)?);
    // SAFETY: `g3` holds n + ng f32; `cur`, `msg`, `y` hold n f32 each.
    unsafe {
        inkwell_ctrl_apply(
            g3.as_f32(),
            cur.as_f32(),
            msg.as_f32(),
            y.as_f32(),
            n_i,
            ngroups_i,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Loop controller with the gate GEMV folded in: `x` holds `2n` rows of 64
/// weights (gain rows `0..n`, forget rows `fo..fo+n`), `y` is the 64-wide
/// gate vector, and `y[i] = (cur[i] - tanh(f) * cur[i]) + tanh(g) * msg[i]`
/// with `g`/`f` the two dots of row `i` / row `fo + i`.
///
/// `x_is_bf16` selects bf16 (top-16-bits) or f32 weights.
///
/// # Errors
/// [`Error::Invalid`] on a zero extent, [`Error::Cuda`] when the launch fails.
#[allow(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    reason = "launch ABI mirrors the C signature"
)]
pub fn gf_apply(
    x: &DeviceSlice,
    x_is_bf16: bool,
    y: &DeviceSlice,
    cur: &DeviceSlice,
    msg: &DeviceSlice,
    dst: &DeviceSlice,
    n: usize,
    fo: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "gf_apply";
    if n == 0 {
        return Err(invalid(ctx, "n must be positive"));
    }
    let (n_i, fo_i) = (dim(ctx, "n", n)?, dim(ctx, "fo", fo)?);
    // SAFETY: `x` holds 2n rows of 64 weights, `y` 64 f32, `cur`/`msg`/`dst`
    // n f32 each.
    unsafe {
        inkwell_gf_apply(
            x.as_const_ptr(),
            i32::from(x_is_bf16),
            y.as_f32(),
            cur.as_f32(),
            msg.as_f32(),
            dst.as_f32(),
            n_i,
            fo_i,
            stream.raw(),
        );
    }
    check(ctx)
}

/// One controller in the fused rms2down + gain/forget launches (port of
/// master's controller triad): the down projection folds the two RMS norms,
/// the gain/forget dots fold the ctrl apply. All views are device buffers.
#[derive(Debug)]
pub struct CtrlTriadIo<'a> {
    /// Attention input the controller gates (rms-normed on the fly).
    pub cur: &'a DeviceSlice,
    /// Message the controller mixes in.
    pub msg: &'a DeviceSlice,
    /// Down projection, `[64][2n]` bf16 packed pairs.
    pub down: &'a DeviceSlice,
    /// 64 f32 gate: written by the down projection, read by the gain/forget
    /// dots.
    pub gate: &'a DeviceSlice,
    /// Gain weights, `[n][64]` bf16 packed pairs.
    pub gain: &'a DeviceSlice,
    /// Forget weights, `[n][64]` bf16 packed pairs.
    pub forget: &'a DeviceSlice,
    /// Output, `n` f32 (usually `cur`, in place).
    pub dst: &'a DeviceSlice,
}

const CTRL_EPS: f32 = 1e-6;

/// Three controllers in two launches: `rms2down` over the triad (one block
/// column each), then the gain/forget dots + ctrl apply (one warp per
/// element). Mirrors master's `ink_launch_ctrl_triad`.
///
/// # Errors
/// [`Error::Invalid`] on a zero extent, [`Error::Cuda`] when the launch fails.
pub fn ctrl_triad(ios: &[CtrlTriadIo<'_>; 3], n: usize, stream: &CudaStream) -> Result<()> {
    let ctx = "ctrl_triad";
    if n == 0 {
        return Err(invalid(ctx, "n must be positive"));
    }
    let n_i = dim(ctx, "n", n)?;
    let mut x0 = [std::ptr::null(); 3];
    let mut x1 = [std::ptr::null(); 3];
    let mut down = [std::ptr::null(); 3];
    let mut gates = [std::ptr::null_mut(); 3];
    let mut wg = [std::ptr::null(); 3];
    let mut wf = [std::ptr::null(); 3];
    let mut cur = [std::ptr::null(); 3];
    let mut msg = [std::ptr::null(); 3];
    let mut dst = [std::ptr::null_mut(); 3];
    for (i, io) in ios.iter().enumerate() {
        x0[i] = io.cur.as_f32();
        x1[i] = io.msg.as_f32();
        down[i] = io.down.as_const_ptr();
        gates[i] = io.gate.as_f32();
        wg[i] = io.gain.as_const_ptr();
        wf[i] = io.forget.as_const_ptr();
        cur[i] = io.cur.as_f32();
        msg[i] = io.msg.as_f32();
        dst[i] = io.dst.as_f32();
    }
    // SAFETY: each `down` holds 64 * 2n bf16 pairs, each `gain`/`forget` n
    // rows of 64 pairs, each `gate` 64 f32, and each of `cur`/`msg`/`dst` n
    // f32; all are live device buffers for the duration of the launches.
    unsafe {
        inkwell_ctrl_triad(
            x0.as_ptr(),
            x1.as_ptr(),
            down.as_ptr(),
            gates.as_ptr(),
            wg.as_ptr(),
            wf.as_ptr(),
            cur.as_ptr(),
            msg.as_ptr(),
            dst.as_ptr(),
            n_i,
            CTRL_EPS,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Single controller (the FFN one) in the same two fused launches.
///
/// # Errors
/// [`Error::Invalid`] on a zero extent, [`Error::Cuda`] when the launch fails.
#[allow(
    clippy::too_many_arguments,
    reason = "launch ABI mirrors the C signature"
)]
pub fn ctrl_one(
    cur: &DeviceSlice,
    msg: &DeviceSlice,
    down: &DeviceSlice,
    gate: &DeviceSlice,
    gain: &DeviceSlice,
    forget: &DeviceSlice,
    dst: &DeviceSlice,
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "ctrl_one";
    if n == 0 {
        return Err(invalid(ctx, "n must be positive"));
    }
    let n_i = dim(ctx, "n", n)?;
    // SAFETY: same buffer contracts as `ctrl_triad`, for the single member.
    unsafe {
        inkwell_ctrl_one(
            cur.as_f32(),
            msg.as_f32(),
            down.as_const_ptr(),
            gate.as_f32(),
            gain.as_const_ptr(),
            forget.as_const_ptr(),
            cur.as_f32(),
            msg.as_f32(),
            dst.as_f32(),
            n_i,
            CTRL_EPS,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Three independent RMS-norm+multiply rows in one launch (the attention
/// input norms of a full-attn layer). Each `x[i]`/`out[i]` holds `n` f32 and
/// each `w[i]` the row's norm weights; `out[i]` may alias `x[i]`.
///
/// # Errors
/// [`Error::Invalid`] on a zero extent, [`Error::Cuda`] when the launch fails.
pub fn rmsnorm_mul3(
    xs: &[&DeviceSlice; 3],
    ws: &[&DeviceSlice; 3],
    outs: &[&DeviceSlice; 3],
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    rmsnorm_mul_rows(xs, ws, outs, n, stream)
}

/// One row using the same float4 reduction as [`rmsnorm_mul3`].
///
/// # Errors
/// Invalid extent or CUDA launch failure.
pub fn rmsnorm_mul1(x: &DeviceSlice, w: &DeviceSlice, out: &DeviceSlice, n: usize, stream: &CudaStream) -> Result<()> {
    rmsnorm_mul_rows(&[x], &[w], &[out], n, stream)
}

fn rmsnorm_mul_rows<const ROWS: usize>(
    xs: &[&DeviceSlice; ROWS],
    ws: &[&DeviceSlice; ROWS],
    outs: &[&DeviceSlice; ROWS],
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "rmsnorm_mul";
    let rows = dim(ctx, "rows", ROWS)?;
    if n == 0 {
        return Err(invalid(ctx, "n must be positive"));
    }
    let n_i = dim(ctx, "n", n)?;
    let mut xp = [std::ptr::null(); ROWS];
    let mut wp = [std::ptr::null(); ROWS];
    let mut op = [std::ptr::null_mut(); ROWS];
    for i in 0..ROWS {
        xp[i] = xs[i].as_f32();
        wp[i] = ws[i].as_f32();
        op[i] = outs[i].as_f32();
    }
    // SAFETY: each `x`/`out` holds n f32, each `w` n f32 of norm weights; all
    // are live device buffers for the launch. The nvcc module kernel is
    // bitwise-identical to the runtime kernel (startup selftest + per-call
    // host A/B verified) and used by default: one launch covers the three
    // attention input norms. `INKWELL_NO_AUX_RMS3=1` forces the runtime
    // kernel (the old host-pump NaN corruption it used to expose is gone
    // with the device pager's stream-ordered tables).
    unsafe {
        let module_used = inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().aux_policy.aux_rms3)
            && inkwell_rmsnorm_mul3_launch(
            xp.as_ptr(),
            wp.as_ptr(),
            op.as_ptr(),
            rows,
            n_i,
            1e-6,
            stream.raw(),
        ) != 0;
        if !module_used {
            inkwell_rmsnorm_mul3(xp.as_ptr(), wp.as_ptr(), op.as_ptr(), rows, n_i, 1e-6, stream.raw());
        }
    }
    check(ctx)
}

/// Fused mlp.gate: 128 bf16 rows dotted against the f32 gate vector, then the
/// 128-expert top-k router with sigmoid + bias + weight normalization, all in
/// one launch. `out[0..k)` receives the normalized weights scaled by
/// `wscale`, `out[k..2k)` the selected expert ids as i32 bit patterns.
///
/// # Errors
/// [`Error::Invalid`] on a shape other than 128 rows, [`Error::Cuda`] when
/// the launch fails.
#[allow(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "launch ABI mirrors the C signature (w/x are the kernel's names)"
)]
pub fn gate_router_fused(
    w: &DeviceSlice,
    x: &DeviceSlice,
    bias: &DeviceSlice,
    out: &DeviceSlice,
    nrows: usize,
    ncols2: usize,
    k: usize,
    wscale: f32,
    wfloor: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "gate_router_fused";
    if nrows != 128 || ncols2 == 0 || k == 0 {
        return Err(invalid(ctx, "nrows must be 128; ncols2 and k positive"));
    }
    let (r, c, k_i) = (
        dim(ctx, "nrows", nrows)?,
        dim(ctx, "ncols2", ncols2)?,
        dim(ctx, "k", k)?,
    );
    // SAFETY: `w` holds 128 * 2 * ncols2 bf16, `x` 2 * ncols2 f32, `bias` and
    // `out` 2 * k f32 each.
    unsafe {
        inkwell_gate_router_fused(
            w.as_const_ptr(),
            x.as_f32(),
            bias.as_f32(),
            out.as_f32(),
            r,
            c,
            k_i,
            wscale,
            wfloor,
            stream.raw(),
        );
    }
    check(ctx)
}
