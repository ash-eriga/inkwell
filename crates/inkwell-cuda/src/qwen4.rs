//! Launch table for the `qwen4/` kernel group: static `extern "C"`
//! symbols wrapped in typed launchers, no dynamic lookup on the hot path
//! (DESIGN §5).
//!
//! Geometry is the Qwen4-35B-A3B one. Per layer: 30 of 40 layers are `DeltaNet`
//! (`d_state` 128, 16 key and 32 value heads, a 4-tap depthwise conv over 8192
//! channels), the other 10 are full attention (16 q heads of 256 dims over 2 kv
//! heads, a 4-of-4 lightning indexer at 128 dims). Every block is wrapped in 4
//! hyper-connection streams of 2048, and 26 layers route to 8 of 256 experts.

// The launchers carry the C signature's own parameter names (`q`, `k`, `v`,
// `n_kh`, `n_kv`) so a reader can check the call against the declaration line by
// line; renaming them for clippy would cost that mapping.
// Arena sub-allocations are 256-byte aligned (`arena::ARENA_ALIGN`), so the
// u8 -> i32/f64 views below are aligned in fact; clippy can only see the cast.
#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::cast_ptr_alignment
)]

use crate::sys::check_launch as check;
use core::ffi::c_void;

use inkwell_core::{Error, Result};

use crate::arena::DeviceSlice;
use crate::stream::CudaStream;
use crate::sys::cudaStream_t;

/// `n_embd`: the model width, and the width of one hyper-connection stream.
pub const N_EMBD: usize = 2048;
/// Hyper-connection stream count.
pub const HC_MULT: usize = 4;
/// Hyper-connection low-rank width (`W_down_inject` rows before the inject rows).
pub const HC_RANK: usize = 256;
/// Query heads of a full-attention layer.
pub const N_HEAD: usize = 16;
/// KV heads of a full-attention layer (`GQA` 16:2).
pub const N_HEAD_KV: usize = 2;
/// Full-attention head dim.
pub const HEAD_DIM: usize = 256;
/// Rotated dims of the partial `RoPE`.
pub const N_ROT: usize = 64;
/// `1 / sqrt(head_dim)`: the attention score scale.
pub const ATTN_SCALE: f32 = 0.062_5;
/// `DeltaNet` state dim, and the l2-normalised q/k head dim.
pub const SSM_D_STATE: usize = 128;
/// `DeltaNet` key heads.
pub const SSM_N_K_HEAD: usize = 16;
/// `DeltaNet` value heads (the state is `[SSM_N_V_HEAD][SSM_D_STATE]^2` f32).
pub const SSM_N_V_HEAD: usize = 32;
/// Depthwise conv taps on the `DeltaNet` `qkvz` stream.
pub const SSM_CONV_K: usize = 4;
/// Conv channels: `q | k | v` of the `DeltaNet` block.
pub const SSM_CONV_CHANNELS: usize = 8192;
/// Lightning-indexer heads.
pub const IDX_N_HEAD: usize = 4;
/// Lightning-indexer head dim.
pub const IDX_DIM: usize = 128;
/// Indexer score scale: `1 / sqrt(IDX_DIM)`.
pub const IDX_SCORE_SCALE: f32 = 0.088_388_346;
/// Experts per routed `MoE` layer.
pub const N_EXPERT: usize = 256;
/// Experts active per token.
pub const N_EXPERT_USE: usize = 8;

/// Elements of one `DeltaNet` `pending` slot:
/// `decay[n_vh] | delta[n_vh][dv] | ks[n_kh][dk]`.
pub const DELTANET_PENDING: usize =
    SSM_N_V_HEAD + SSM_N_V_HEAD * SSM_D_STATE + SSM_N_K_HEAD * SSM_D_STATE;

/// Which nonlinearity the gated `RMSNorm` applies to its `z` input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormGate {
    /// `silu(z)`: the ggml `DeltaNet` convention.
    Silu,
    /// `sigmoid(z)`: the attention-block and SSM block norm this model uses.
    Sigmoid,
}

impl NormGate {
    const fn flag(self) -> i32 {
        match self {
            Self::Silu => 1,
            Self::Sigmoid => 0,
        }
    }
}

/// How [`grouped_norm`] reduces the sum of squares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormReduce {
    /// One ordered f64 chain by thread 0: the host's `rmsnorm_into` bits.
    Serial,
    /// Strided f64 partials combined in ascending order: faster, one bit off the
    /// serial chain, and only for planes outside the residual stream.
    Parallel,
}

impl NormReduce {
    const fn flag(self) -> i32 {
        match self {
            Self::Serial => 0,
            Self::Parallel => 1,
        }
    }
}

/// Which gate the `MoE` router applies before selecting the top-k experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouterGate {
    /// `softmax(logits)` over all `n_experts`.
    Softmax,
    /// `sigmoid(logit)` per expert.
    Sigmoid,
}

impl RouterGate {
    const fn flag(self) -> i32 {
        match self {
            Self::Softmax => 0,
            Self::Sigmoid => 1,
        }
    }
}

unsafe extern "C" {
    fn inkwell_qwen4_conv1d_ring(
        state: *mut f32,
        x: *const f32,
        w: *const f32,
        out: *mut f32,
        channels: i32,
        k: i32,
        pos: u32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_conv1d_rows(
        state: *mut f32,
        x: *const f32,
        w: *const f32,
        out: *mut f32,
        channels: i32,
        k: i32,
        pos0: u32,
        rows: i32,
        x_pitch: i64,
        o_pitch: i64,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_conv_copy(dst: *mut f32, src: *const f32, n: i32, stream: cudaStream_t);
    fn inkwell_qwen4_deltanet_gate(
        ba: *const f32,
        dt_bias: *const f32,
        a: *const f32,
        beta: *mut f32,
        gate: *mut f32,
        n: i32,
        rows: i32,
        ba_pitch: i64,
        g_pitch: i64,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_gated_rmsnorm(
        x: *const f32,
        z: *const f32,
        w: *const f32,
        out: *mut f32,
        n_heads: i32,
        dh: i32,
        rows: i32,
        eps: f32,
        z_off: i32,
        use_silu: i32,
        x_pitch: i64,
        z_pitch: i64,
        o_pitch: i64,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_deltanet_step(
        state: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        gate: *const f32,
        beta: *const f32,
        out: *mut f32,
        n_kh: i32,
        n_vh: i32,
        dk: i32,
        dv: i32,
        l2_eps: f32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_deltanet_step_pending(
        state: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        gate: *const f32,
        beta: *const f32,
        out: *mut f32,
        pending: *mut f32,
        n_kh: i32,
        n_vh: i32,
        dk: i32,
        dv: i32,
        l2_eps: f32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_deltanet_step_multi(
        state: *mut f32,
        ptrs: *const *const c_void,
        pending: *mut f32,
        pending_stride: i32,
        rows: i32,
        n_kh: i32,
        n_vh: i32,
        dk: i32,
        dv: i32,
        l2_eps: f32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_deltanet_chunk(
        state: *mut f32, qkv: *const f32, bg: *const f32, out: *mut f32,
        rows: i32, n_kh: i32, n_vh: i32, eps: f32, stream: cudaStream_t,
    );
    fn inkwell_qwen4_deltanet_fold(
        state: *mut f32,
        pending: *const f32,
        n_kh: i32,
        n_vh: i32,
        dk: i32,
        dv: i32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_attn_qk_prep(
        qfull: *const f32,
        qn: *const f32,
        kraw: *const f32,
        kn: *const f32,
        q: *mut f32,
        k: *mut f32,
        gate_sig: *mut f32,
        freq: *const f64,
        pos: i64,
        n_qh: i32,
        n_kvh: i32,
        dh: i32,
        n_rot: i32,
        eps: f32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_attn_qk_prep_rows(
        qfull: *const f32,
        qn: *const f32,
        kraw: *const f32,
        kn: *const f32,
        q: *mut f32,
        k: *mut f32,
        gate_sig: *mut f32,
        freq: *const f64,
        pos0: i64,
        rows: i32,
        n_qh: i32,
        n_kvh: i32,
        dh: i32,
        n_rot: i32,
        eps: f32,
        q_full_pitch: i64,
        k_raw_pitch: i64,
        q_pitch: i64,
        k_pitch: i64,
        g_pitch: i64,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_kv_pack_nvfp4(k: *const f32, v: *const f32, dst: *mut u8, rows: i32, stream: *mut core::ffi::c_void);
    fn inkwell_qwen4_kv_scatter_nvfp4(src: *const u8, slots: *const i32, slab: *mut u8, entrants: i32, capacity: i32, stream: *mut core::ffi::c_void);
    fn inkwell_qwen4_attn_nvfp4_rows(slab: *const u8, ids: *const i32, counts: *const i32, q: *const f32, gate: *const f32, out: *mut f32, partial: *mut f32, slots: i32, rows: i32, split_cap: i32, stream: *mut core::ffi::c_void);
    fn inkwell_qwen4_attn_online_nvfp4_rows(slab: *const u8, ids: *const i32, counts: *const i32, q: *const f32, gate: *const f32, out: *mut f32, slots: i32, rows: i32, stream: *mut core::ffi::c_void);
    fn inkwell_qwen4_attn_online_fp16_rows(
        kv: *const c_void, ids: *const i32, counts: *const i32, q: *const f32,
        gate: *const f32, out: *mut f32, pos0: i32, rows: i32,
        heads: i32, kv_heads: i32, scale: f32, pingpong: i32, stream: crate::sys::cudaStream_t,
    );
    fn inkwell_qwen4_attn_fp16_rows(
        kv: *const std::ffi::c_void, ids: *const i32, counts: *const i32, q: *const f32,
        gate: *const f32, out: *mut f32, partial: *mut f32, pos0: i32, rows: i32,
        heads: i32, kv_heads: i32, split_cap: i32, scale: f32, stream: crate::sys::cudaStream_t,
    );
    fn inkwell_qwen4_attn_fp16(
        kv: *const c_void,
        block_table: *const i32,
        page_tokens: i32,
        ids: *const i32,
        n_ids: i32,
        n_kv: i32,
        q: *const f32,
        gate: *const f32,
        out: *mut f32,
        n_qh: i32,
        n_kvh: i32,
        dh: i32,
        scale: f32,
        scratch: *mut f32,
        scratch_bytes: i64,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_attn_paged_q8(
        kv: *const c_void,
        block_table: *const i32,
        page_tokens: i32,
        ids: *const i32,
        n_ids: i32,
        n_kv: i32,
        q: *const f32,
        gate: *const f32,
        out: *mut f32,
        n_qh: i32,
        n_kvh: i32,
        dh: i32,
        scale: f32,
        scratch: *mut f32,
        scratch_bytes: i64,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_attn_online_rows(
        q: *const f32,
        kc: *const f32,
        vc: *const f32,
        gate: *const f32,
        out: *mut f32,
        ids: *const i32,
        ids_stride: i32,
        n_ids_per_row: *const i32,
        rows: i32,
        pos0: i32,
        n_kv: i32,
        n_kh: i32,
        n_qh: i32,
        dh: i32,
        scale: f32,
        q_pitch: i64,
        kv_pitch: i64,
        g_pitch: i64,
        o_pitch: i64,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_qsa_rows(
        idx: *const std::ffi::c_void, q: *const f32, pools: *const i32,
        scores: *mut f32, top: *mut i32, rows: i32, stride: i32,
        scale: f32, stream: crate::sys::cudaStream_t,
    );
    fn inkwell_qwen4_qsa_indexer_prep(
        idx: *mut f32, qn: *const f32, kn: *const f32, q: *mut f32,
        acc: *mut f32, qsa: *mut c_void, rows: i32, carry: i32, stream: cudaStream_t,
    );
    fn inkwell_qwen4_qsa_rows_metadata(
        pools: *mut i32, ends: *mut i32, end0: i32, rows: i32, stream: cudaStream_t,
    );
    fn inkwell_qwen4_qsa_expand_rows(
        top: *const i32, pools: *const i32, ends: *const i32, ids: *mut i32,
        counts: *mut i32, rows: i32, stream: cudaStream_t,
    );
    fn inkwell_qwen4_qsa_score_q8(
        idx: *const c_void,
        q: *const f32,
        score: *mut f32,
        n_pool: i32,
        scale: f32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_qsa_topk(
        scores: *const f32,
        n_pool: i32,
        n_top: i32,
        out: *mut i32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_qsa_scatter(
        dst: *mut c_void,
        src: *const c_void,
        slots: *const i32,
        n: i32,
        cell_bytes: i32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_hc_pre(
        xn: *const f32,
        gate: *const f32,
        mixed: *mut f32,
        rows: i32,
        n: i32,
        hc: i32,
        inv_hc: f32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_hc_pre_act(
        x: *mut f32,
        rows: i32,
        stride: i32,
        n: i32,
        inv_hc: f32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_hc_post(
        res: *mut f32,
        block: *const f32,
        inject: *const f32,
        rows: i32,
        n: i32,
        hc: i32,
        inv_hc: f32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_hc_post_w(
        res: *mut f32,
        block: *const f32,
        w: *const f32,
        rows: i32,
        n: i32,
        hc: i32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_grouped_norm(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        rows: i32,
        streams: i32,
        n: i32,
        eps: f32,
        par: i32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_ple_norm_gate(
        res: *const f32,
        key: *const f32,
        val: *const f32,
        gk: *const f32,
        gq: *const f32,
        gated: *mut f32,
        qnorm: *mut f32,
        eps: f32,
        scale: f32,
        rows: i32,
        n: i32,
        hc: i32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_ple_normed(
        gated: *const f32,
        gc: *const f32,
        normed: *mut f32,
        eps: f32,
        rows: i32,
        n: i32,
        hc: i32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_ple_conv(
        normed: *const f32,
        convw: *const f32,
        hist0: *const f32,
        conv_out: *mut f32,
        hist_out: *mut f32,
        rows: i32,
        channels: i32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_ple_res_add(
        gated: *const f32,
        conv_out: *const f32,
        res: *mut f32,
        total: i32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_moe_route(
        logits: *const f32,
        ids: *mut i32,
        weights: *mut f32,
        n_experts: i32,
        n_use: i32,
        rows: i32,
        sigmoid_gate: i32,
        prob_out: *mut f32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_moe_scatter(
        dst: *mut f32, src: *const f32, pairs: *const i32, rows: i32, ncols: i32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_moe_gather(
        dst: *mut f32,
        src: *const f32,
        ids: *const i32,
        n_rows: i32,
        ncols: i32,
        stream: cudaStream_t,
    );
    fn inkwell_qwen4_moe_combine(
        dn: *const f32,
        w: *const f32,
        shared: *const f32,
        out: *mut f32,
        ncols: i32,
        n_slots: i32,
        rows: i32,
        stream: cudaStream_t,
    );
    fn inkwell_q4_moe_gate_up(
        bank: *const c_void,
        slot_bytes: i64,
        item_slot: *const i32,
        item_pairs: *const i32,
        item_np: *const i32,
        seg: *const i32,
        np: i32,
        x: *const f32,
        gu: *mut f32,
        xh: *mut f32,
        n_items: i32,
        rows: i32,
        n_use: i32,
        k: i32,
        n: i32,
        ka: i32,
        halfk: i32,
        off_gt: i64,
        off_gs: i64,
        off_gv: i64,
        off_ut: i64,
        off_us: i64,
        off_uv: i64,
        stream: cudaStream_t,
    );
    fn inkwell_q4_moe_down(
        bank: *const c_void,
        slot_bytes: i64,
        item_slot: *const i32,
        item_pairs: *const i32,
        item_np: *const i32,
        seg: *const i32,
        np: i32,
        act: *const f32,
        dn: *mut f32,
        n_items: i32,
        rows: i32,
        n_use: i32,
        k: i32,
        n: i32,
        ka: i32,
        halfk: i32,
        off_t: i64,
        off_suh: i64,
        off_svh: i64,
        stream: cudaStream_t,
    );
    fn inkwell_q4_dp_route(
        ids: *const i32,
        tag: *const i32,
        cnt: *const i32,
        pctl: *const i32,
        islot: *const i32,
        ipairs: *const i32,
        inp: *const i32,
        iexp: *const i32,
        imiss: *const i32,
        seg: *const i32,
        d: i32,
        n_use: i32,
        nslots: i32,
        slot_base: i32,
        key_base: i32,
        stream: cudaStream_t,
    );
    fn inkwell_q4_dp_fill(
        blob_tab: *const u64,
        iexp: *const i32,
        imiss: *const i32,
        inp: *const i32,
        islot: *const i32,
        tag: *const i32,
        pctl: *const i32,
        bank: *const c_void,
        slot_bytes: i64,
        key_base: i32,
        parts: i32,
        d: i32,
        stream: cudaStream_t,
    );

}

/// Narrow a dimension to `i32` for the C launch ABI, rejecting out-of-range
/// shapes instead of truncating.
fn dim(context: &'static str, name: &str, v: usize) -> Result<i32> {
    i32::try_from(v)
        .map_err(|_| Error::Invalid(format!("{context}: {name} {v} exceeds i32 launch limits")))
}

/// Narrow an element pitch to the ABI's `long long`.
fn pitch(context: &'static str, name: &str, v: usize) -> Result<i64> {
    i64::try_from(v)
        .map_err(|_| Error::Invalid(format!("{context}: {name} {v} exceeds i64 pitch limits")))
}

/// Causal depthwise conv1d + silu with the `k-1` taps in a ring, in place for
/// the state: tap `j` of position `pos` lives at slot `(pos + j) % (k-1)`.
///
/// `state` holds `(k - 1) * channels` f32, `w` holds `k * channels` (channel-major:
/// `w[j + k * c]`), `x`/`out` hold `channels`.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn conv1d_ring(
    state: &DeviceSlice,
    x: &DeviceSlice,
    w: &DeviceSlice,
    out: &DeviceSlice,
    channels: usize,
    k: usize,
    pos: u32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_conv1d_ring";
    let c = dim(ctx, "channels", channels)?;
    let kk = dim(ctx, "k", k)?;
    // SAFETY: the arena slices are live device buffers of the sizes above.
    unsafe {
        inkwell_qwen4_conv1d_ring(
            state.as_f32(),
            x.as_f32(),
            w.as_f32(),
            out.as_f32(),
            c,
            kk,
            pos,
            stream.raw(),
        );
    }
    check(ctx)
}

/// The same conv over `rows` chunk rows from ring position `pos0`, pitched
/// `x`/`out` planes. Row `t` is bit-identical to the single-row launch.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn conv1d_rows(
    state: &DeviceSlice,
    x: &DeviceSlice,
    w: &DeviceSlice,
    out: &DeviceSlice,
    channels: usize,
    k: usize,
    pos0: u32,
    rows: usize,
    x_pitch: usize,
    o_pitch: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_conv1d_rows";
    let c = dim(ctx, "channels", channels)?;
    let kk = dim(ctx, "k", k)?;
    let r = dim(ctx, "rows", rows)?;
    let xp = pitch(ctx, "x_pitch", x_pitch)?;
    let op = pitch(ctx, "o_pitch", o_pitch)?;
    // SAFETY: the slices are live device buffers sized by the caller for `rows`
    // pitched planes of at least `channels`.
    unsafe {
        inkwell_qwen4_conv1d_rows(
            state.as_f32(),
            x.as_f32(),
            w.as_f32(),
            out.as_f32(),
            c,
            kk,
            pos0,
            r,
            xp,
            op,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Copy the conv ring state: `dst = src` over `n` f32.
///
/// This is the `MTP` conv snapshot (`dst` = the snapshot, `src` = the live ring)
/// and the rewind (arguments swapped), one launch either way, so rolling back a
/// rejected draft never leaves the device for the copy.
///
/// # Errors
/// [`Error::Invalid`] on a bad length, [`Error::Cuda`] on launch failure.
pub fn conv_copy(
    dst: &DeviceSlice,
    src: &DeviceSlice,
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_conv_copy";
    let n = dim(ctx, "n", n)?;
    // SAFETY: both slices are live device buffers of at least n f32.
    unsafe { inkwell_qwen4_conv_copy(dst.as_f32(), src.as_f32(), n, stream.raw()) };
    check(ctx)
}

/// The two per-head scalars of the delta rule over `rows` tokens:
/// `beta = sigmoid(ba[v])`, `gate = softplus(ba[n + v] + dt_bias[v]) * a[v]`.
///
/// `ba` is the ssm beta/alpha GEMV output, `2 * n` wide per row (beta then
/// alpha). Both writable planes are pitched by `g_pitch`.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn deltanet_gate(
    ba: &DeviceSlice,
    dt_bias: &DeviceSlice,
    a: &DeviceSlice,
    beta: &DeviceSlice,
    gate: &DeviceSlice,
    n: usize,
    rows: usize,
    ba_pitch: usize,
    g_pitch: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_deltanet_gate";
    let n = dim(ctx, "n", n)?;
    let r = dim(ctx, "rows", rows)?;
    let bp = pitch(ctx, "ba_pitch", ba_pitch)?;
    let gp = pitch(ctx, "g_pitch", g_pitch)?;
    // SAFETY: live device buffers; `ba` holds rows planes of 2n from `ba_pitch`.
    unsafe {
        inkwell_qwen4_deltanet_gate(
            ba.as_f32(),
            dt_bias.as_f32(),
            a.as_f32(),
            beta.as_f32(),
            gate.as_f32(),
            n,
            r,
            bp,
            gp,
            stream.raw(),
        );
    }
    check(ctx)
}

/// `out = rmsnorm_dh(x) * w * f(z)` per head-block over `rows` tokens, with `f`
/// chosen by [`NormGate`]. `z_off` is the head-block offset into the `z` plane;
/// the three planes are pitched in f32 elements.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn gated_rmsnorm(
    x: &DeviceSlice,
    z: &DeviceSlice,
    w: &DeviceSlice,
    out: &DeviceSlice,
    n_heads: usize,
    dh: usize,
    rows: usize,
    eps: f32,
    z_off: usize,
    gate: NormGate,
    pitches: [usize; 3],
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_gated_rmsnorm";
    let nh = dim(ctx, "n_heads", n_heads)?;
    let d = dim(ctx, "dh", dh)?;
    let r = dim(ctx, "rows", rows)?;
    let zo = dim(ctx, "z_off", z_off)?;
    let xp = pitch(ctx, "x_pitch", pitches[0])?;
    let zp = pitch(ctx, "z_pitch", pitches[1])?;
    let op = pitch(ctx, "o_pitch", pitches[2])?;
    // SAFETY: live device buffers sized by the caller for rows x n_heads blocks.
    unsafe {
        inkwell_qwen4_gated_rmsnorm(
            x.as_f32(),
            z.as_f32(),
            w.as_f32(),
            out.as_f32(),
            nh,
            d,
            r,
            eps,
            zo,
            gate.flag(),
            xp,
            zp,
            op,
            stream.raw(),
        );
    }
    check(ctx)
}

/// One committed delta-rule step over `n_vh` value heads: the state
/// (`[n_vh][dv][dk]` f32) decays by `exp(gate)`, takes the rank-1 update
/// `k (x) ((v - S^T k) * beta)`, and `out` receives `(S^T q) / sqrt(dk)`.
///
/// The head geometry is compiled for `dk == dv == 128`.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn deltanet_step(
    state: &DeviceSlice,
    q: &DeviceSlice,
    k: &DeviceSlice,
    v: &DeviceSlice,
    gate: &DeviceSlice,
    beta: &DeviceSlice,
    out: &DeviceSlice,
    n_kh: usize,
    n_vh: usize,
    l2_eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_deltanet_step";
    let nkh = dim(ctx, "n_kh", n_kh)?;
    let nvh = dim(ctx, "n_vh", n_vh)?;
    // SAFETY: live device buffers for the validated head geometry.
    unsafe {
        inkwell_qwen4_deltanet_step(
            state.as_f32(),
            q.as_f32(),
            k.as_f32(),
            v.as_f32(),
            gate.as_f32(),
            beta.as_f32(),
            out.as_f32(),
            nkh,
            nvh,
            dim(ctx, "dk", SSM_D_STATE)?,
            dim(ctx, "dv", SSM_D_STATE)?,
            l2_eps,
            stream.raw(),
        );
    }
    check(ctx)
}

/// The speculator's arm of [`deltanet_step`]: the same `out`, but the rank-1
/// update is withheld into `pending` ([`DELTANET_PENDING`] f32) instead of
/// applied, so a rejected draft needs no copy to undo.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn deltanet_step_pending(
    state: &DeviceSlice,
    q: &DeviceSlice,
    k: &DeviceSlice,
    v: &DeviceSlice,
    gate: &DeviceSlice,
    beta: &DeviceSlice,
    out: &DeviceSlice,
    pending: &DeviceSlice,
    n_kh: usize,
    n_vh: usize,
    l2_eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_deltanet_step_pending";
    let nkh = dim(ctx, "n_kh", n_kh)?;
    let nvh = dim(ctx, "n_vh", n_vh)?;
    // SAFETY: live device buffers; `pending` holds DELTANET_PENDING f32.
    unsafe {
        inkwell_qwen4_deltanet_step_pending(
            state.as_f32(),
            q.as_f32(),
            k.as_f32(),
            v.as_f32(),
            gate.as_f32(),
            beta.as_f32(),
            out.as_f32(),
            pending.as_f32(),
            nkh,
            nvh,
            dim(ctx, "dk", SSM_D_STATE)?,
            dim(ctx, "dv", SSM_D_STATE)?,
            l2_eps,
            stream.raw(),
        );
    }
    check(ctx)
}

/// The `M` verify rows of [`deltanet_step_multi`]: one slice per row, all of the
/// same length.
#[derive(Debug, Clone, Copy)]
pub struct DeltaRows<'a> {
    /// Per-row q planes, `[n_kh][dk]` each.
    pub q: &'a [DeviceSlice],
    /// Per-row k planes, `[n_kh][dk]` each.
    pub k: &'a [DeviceSlice],
    /// Per-row v planes, `[n_vh][dv]` each.
    pub v: &'a [DeviceSlice],
    /// Per-row decay pre-activations, `n_vh` each.
    pub gate: &'a [DeviceSlice],
    /// Per-row already-sigmoided betas, `n_vh` each.
    pub beta: &'a [DeviceSlice],
    /// Per-row outputs, `[n_vh][dv]` each.
    pub out: &'a [DeviceSlice],
}

/// `M = 1..=4` verify rows through one pass over the state.
///
/// Row 0 commits; rows 1..M-1 update the registers (so the next row sees them)
/// and stage their own rank-1 update into slots `0..M-1` of `pending`, each
/// `pending_stride` f32 apart. The result matches `M` sequential
/// [`deltanet_step`] calls bit for bit, and rolling back to an accepted prefix
/// `k` is `k-1` [`deltanet_fold`] launches over slots `0..k-1`. `M == 1` is
/// exactly [`deltanet_step`].
///
/// # Errors
/// [`Error::Invalid`] on a bad shape or row count, [`Error::Cuda`] on launch
/// failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn deltanet_step_multi(
    state: &DeviceSlice,
    rows: &DeltaRows<'_>,
    pending: &DeviceSlice,
    pending_stride: usize,
    n_kh: usize,
    n_vh: usize,
    l2_eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_deltanet_step_multi";
    let m = rows.q.len();
    if rows.k.len() != m || rows.v.len() != m || rows.gate.len() != m || rows.beta.len() != m || rows.out.len() != m {
        return Err(Error::Invalid(format!("{ctx}: row slice lengths disagree")));
    }
    if m == 0 || m > 5 {
        return Err(Error::Invalid(format!("{ctx}: rows {m} outside 1..=5")));
    }
    let nkh = dim(ctx, "n_kh", n_kh)?;
    let nvh = dim(ctx, "n_vh", n_vh)?;
    if m == 1 {
        return deltanet_step(
            state,
            &rows.q[0],
            &rows.k[0],
            &rows.v[0],
            &rows.gate[0],
            &rows.beta[0],
            &rows.out[0],
            n_kh,
            n_vh,
            l2_eps,
            stream,
        );
    }
    if pending_stride < DELTANET_PENDING {
        return Err(Error::Invalid(format!(
            "{ctx}: pending_stride {pending_stride} below {DELTANET_PENDING}"
        )));
    }
    let stride = dim(ctx, "pending_stride", pending_stride)?;
    // Field-major pointer table, with five slots per operand.
    let mut ptrs = [core::ptr::null::<c_void>(); 30];
    for (i, row) in rows.q.iter().enumerate() {
        ptrs[i] = row.as_const_ptr().cast();
        ptrs[5 + i] = rows.k[i].as_const_ptr().cast();
        ptrs[10 + i] = rows.v[i].as_const_ptr().cast();
        ptrs[15 + i] = rows.gate[i].as_const_ptr().cast();
        ptrs[20 + i] = rows.beta[i].as_const_ptr().cast();
        ptrs[25 + i] = rows.out[i].as_f32().cast();
    }
    // SAFETY: every pointer is a live device buffer for its row, and the slice
    // of pointers outlives the launch (the wrapper copies them into the
    // argument block synchronously).
    unsafe {
        inkwell_qwen4_deltanet_step_multi(
            state.as_f32(),
            ptrs.as_ptr(),
            pending.as_f32(),
            stride,
            dim(ctx, "rows", m)?,
            nkh,
            nvh,
            dim(ctx, "dk", SSM_D_STATE)?,
            dim(ctx, "dv", SSM_D_STATE)?,
            l2_eps,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Commit contiguous prefill rows in token order.
///
/// # Errors
/// Invalid dimensions or a CUDA launch failure.
pub fn deltanet_chunk(
    state: &DeviceSlice,
    qkv: &DeviceSlice,
    bg: &DeviceSlice,
    out: &DeviceSlice,
    rows: usize,
    eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_deltanet_chunk";
    if !(2..=512).contains(&rows)
        || qkv.len() < rows * SSM_CONV_CHANNELS * 4
        || bg.len() < rows * 2 * SSM_N_V_HEAD * 4
        || out.len() < rows * SSM_N_V_HEAD * SSM_D_STATE * 4
        || state.len() < SSM_N_V_HEAD * SSM_D_STATE * SSM_D_STATE * 4
    {
        return Err(Error::Invalid(format!("{ctx}: invalid chunk buffers")));
    }
    // SAFETY: the contiguous planes cover all rows at the fixed Qwen geometry.
    unsafe {
        inkwell_qwen4_deltanet_chunk(
            state.as_f32(), qkv.as_f32(), bg.as_f32(), out.as_f32(),
            dim(ctx, "rows", rows)?, dim(ctx, "n_kh", SSM_N_K_HEAD)?,
            dim(ctx, "n_vh", SSM_N_V_HEAD)?, eps, stream.raw(),
        );
    }
    check(ctx)
}

/// Apply one withheld rank-1 update: `state = state * decay + ks (x) delta`,
/// character for character the expression the committing step writes, so a
/// folded step leaves the state in exactly the committed bits.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
pub fn deltanet_fold(
    state: &DeviceSlice,
    pending: &DeviceSlice,
    n_kh: usize,
    n_vh: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_deltanet_fold";
    let nkh = dim(ctx, "n_kh", n_kh)?;
    let nvh = dim(ctx, "n_vh", n_vh)?;
    // SAFETY: live device buffers; `pending` holds DELTANET_PENDING f32.
    unsafe {
        inkwell_qwen4_deltanet_fold(
            state.as_f32(),
            pending.as_f32(),
            nkh,
            nvh,
            dim(ctx, "dk", SSM_D_STATE)?,
            dim(ctx, "dv", SSM_D_STATE)?,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Fused q/k preparation for one token: per-head f64-sum rmsnorm, the output
/// gate sigmoid, and partial `RoPE` over `n_rot` of `dh` dims.
///
/// `qfull` is the q projection's `[n_qh][2 * dh]` (q, gate per head) plane,
/// `kraw` the k projection's `[n_kvh][dh]`; `freq` holds `n_rot / 2` f64
/// inverse frequencies. Writes `q`, `k` and `sigmoid(gate)`.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn attn_qk_prep(
    qfull: &DeviceSlice,
    qn: &DeviceSlice,
    kraw: &DeviceSlice,
    kn: &DeviceSlice,
    q: &DeviceSlice,
    k: &DeviceSlice,
    gate_sig: &DeviceSlice,
    freq: &DeviceSlice,
    pos: usize,
    n_qh: usize,
    n_kvh: usize,
    dh: usize,
    n_rot: usize,
    eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_attn_qk_prep";
    let nh = dim(ctx, "n_qh", n_qh)?;
    let nkv = dim(ctx, "n_kvh", n_kvh)?;
    let d = dim(ctx, "dh", dh)?;
    let nr = dim(ctx, "n_rot", n_rot)?;
    let p = pitch(ctx, "pos", pos)?;
    // SAFETY: live device buffers for the validated shape.
    unsafe {
        inkwell_qwen4_attn_qk_prep(
            qfull.as_f32(),
            qn.as_f32(),
            kraw.as_f32(),
            kn.as_f32(),
            q.as_f32(),
            k.as_f32(),
            gate_sig.as_f32(),
            freq.as_const_ptr().cast(),
            p,
            nh,
            nkv,
            d,
            nr,
            eps,
            stream.raw(),
        );
    }
    check(ctx)
}

/// The f32-element pitches of the q/k preparation planes for a chunk of rows.
#[derive(Debug, Clone, Copy)]
pub struct QkPitches {
    /// Row pitch of the `q` projection output (`[n_qh][2 * dh]` per row).
    pub q_full: usize,
    /// Row pitch of the `k` projection output.
    pub k_raw: usize,
    /// Row pitch of the rotated q output.
    pub q: usize,
    /// Row pitch of the rotated k output.
    pub k: usize,
    /// Row pitch of the gate-sigmoid plane.
    pub gate_sig: usize,
}

/// [`attn_qk_prep`] for `rows` chunk rows at positions `pos0 + row`, pitched
/// planes.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn attn_qk_prep_rows(
    qfull: &DeviceSlice,
    qn: &DeviceSlice,
    kraw: &DeviceSlice,
    kn: &DeviceSlice,
    q: &DeviceSlice,
    k: &DeviceSlice,
    gate_sig: &DeviceSlice,
    freq: &DeviceSlice,
    pos0: usize,
    rows: usize,
    n_qh: usize,
    n_kvh: usize,
    dh: usize,
    n_rot: usize,
    eps: f32,
    pitches: QkPitches,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_attn_qk_prep_rows";
    let nh = dim(ctx, "n_qh", n_qh)?;
    let nkv = dim(ctx, "n_kvh", n_kvh)?;
    let d = dim(ctx, "dh", dh)?;
    let nr = dim(ctx, "n_rot", n_rot)?;
    let p0 = pitch(ctx, "pos0", pos0)?;
    let r = dim(ctx, "rows", rows)?;
    let qf = pitch(ctx, "q_full", pitches.q_full)?;
    let kr = pitch(ctx, "k_raw", pitches.k_raw)?;
    let qp = pitch(ctx, "q", pitches.q)?;
    let kp = pitch(ctx, "k", pitches.k)?;
    let gp = pitch(ctx, "gate_sig", pitches.gate_sig)?;
    // SAFETY: live device buffers sized by the caller for `rows` pitched planes.
    unsafe {
        inkwell_qwen4_attn_qk_prep_rows(
            qfull.as_f32(),
            qn.as_f32(),
            kraw.as_f32(),
            kn.as_f32(),
            q.as_f32(),
            k.as_f32(),
            gate_sig.as_f32(),
            freq.as_const_ptr().cast(),
            p0,
            r,
            nh,
            nkv,
            d,
            nr,
            eps,
            qf,
            kr,
            qp,
            kp,
            gp,
            stream.raw(),
        );
    }
    check(ctx)
}

/// `GQA` decode attention over an fp16 KV cache (the exact default):
/// `gate * softmax(q k^T * scale) v` per q head.
///
/// `kv` is the paged fp16 cache (`2 * n_kvh * dh` values per cell: every kv
/// head's K, then every kv head's V), `block_table` maps page index to page,
/// and `ids` lists the `n_ids` cells to attend to (logical positions, each in
/// `[0, n_kv)`). `scratch` holds `n_qh * n_splits * (dh + 2)` f32 for the
/// flash-decoding partials.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape or a short scratch, [`Error::Cuda`] on
/// launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn attn_fp16(
    kv: &DeviceSlice,
    block_table: &DeviceSlice,
    page_tokens: usize,
    ids: &DeviceSlice,
    n_ids: usize,
    n_kv: usize,
    q: &DeviceSlice,
    gate: &DeviceSlice,
    out: &DeviceSlice,
    n_qh: usize,
    n_kvh: usize,
    dh: usize,
    scale: f32,
    scratch: &DeviceSlice,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_attn_fp16";
    let page = dim(ctx, "page_tokens", page_tokens)?;
    let ni = dim(ctx, "n_ids", n_ids)?;
    let nkv = dim(ctx, "n_kv", n_kv)?;
    let nh = dim(ctx, "n_qh", n_qh)?;
    let nkvh = dim(ctx, "n_kvh", n_kvh)?;
    let d = dim(ctx, "dh", dh)?;
    let sb = pitch(ctx, "scratch_bytes", scratch.len())?;
    // SAFETY: live device buffers; `scratch` is at least the size the wrapper
    // validates against the split count.
    unsafe {
        inkwell_qwen4_attn_fp16(
            kv.as_const_ptr().cast(),
            block_table.as_const_ptr().cast(),
            page,
            ids.as_const_ptr().cast(),
            ni,
            nkv,
            q.as_f32(),
            gate.as_f32(),
            out.as_f32(),
            nh,
            nkvh,
            d,
            scale,
            scratch.as_f32(),
            sb,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Bytes per trunk full-attention KV cell in NVFP4 block-16 format (512 code B + 64 scale B).
pub const KV_NVFP4_CELL_BYTES: usize = 576;

fn nvfp4_extent(slice: &DeviceSlice, bytes: usize, alignment: usize) -> bool {
    slice.len() >= bytes && (slice.as_const_ptr() as usize).is_multiple_of(alignment)
}

fn nvfp4_capacity(slab: &DeviceSlice) -> Result<i32> {
    if !nvfp4_extent(slab, KV_NVFP4_CELL_BYTES, 16)
        || !slab.len().is_multiple_of(KV_NVFP4_CELL_BYTES)
    {
        return Err(Error::Invalid("invalid NVFP4 slab extent or alignment".into()));
    }
    dim("nvfp4", "slab slots", slab.len() / KV_NVFP4_CELL_BYTES)
}

/// Pack post-RoPE K and projected V. Nonfinite channels encode as zero.
///
/// # Errors
/// Invalid extents, alignment, or a CUDA launch failure.
pub fn kv_pack_nvfp4(
    k: &DeviceSlice,
    v: &DeviceSlice,
    dst: &DeviceSlice,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "kv_pack_nvfp4";
    if !(1..=256).contains(&rows)
        || ![k, v].iter().all(|x| nvfp4_extent(x, rows * N_HEAD_KV * HEAD_DIM * 4, 4))
        || !nvfp4_extent(dst, rows * KV_NVFP4_CELL_BYTES, 16)
    {
        return Err(Error::Invalid("invalid NVFP4 pack extents or alignment".into()));
    }
    // SAFETY: row buffers are aligned and sized for the bounded launch.
    unsafe { inkwell_qwen4_kv_pack_nvfp4(k.as_f32(), v.as_f32(), dst.as_ptr(), dim(ctx, "rows", rows)?, stream.raw()) };
    check(ctx)
}

/// Scatter compact cells to distinct slab slots. Out-of-range slots are ignored.
/// Source and destination must not overlap.
///
/// # Errors
/// Invalid extents, alignment, or a CUDA launch failure.
pub fn kv_scatter_nvfp4(
    src: &DeviceSlice,
    dst_slots: &DeviceSlice,
    slab: &DeviceSlice,
    n_entrants: usize,
    stream: &CudaStream,
) -> Result<()> {
    if n_entrants == 0 {
        return Ok(());
    }
    let ctx = "kv_scatter_nvfp4";
    if n_entrants > 4224
        || !nvfp4_extent(src, n_entrants * KV_NVFP4_CELL_BYTES, 16)
        || !nvfp4_extent(dst_slots, n_entrants * 4, 4)
    {
        return Err(Error::Invalid("invalid NVFP4 scatter extents or alignment".into()));
    }
    let slots = nvfp4_capacity(slab)?;
    // SAFETY: aligned input bounds checked above; the kernel bounds each slot.
    unsafe { inkwell_qwen4_kv_scatter_nvfp4(src.as_const_ptr(), dst_slots.as_const_ptr().cast(), slab.as_ptr(), dim(ctx, "entrants", n_entrants)?, slots, stream.raw()) };
    check(ctx)
}

fn nvfp4_attention_capacity(slab: &DeviceSlice, ids: &DeviceSlice, counts: &DeviceSlice,
    planes: [&DeviceSlice; 3], rows: usize) -> Result<i32> {
    if !nvfp4_extent(ids, rows * 2056 * 4, 4)
        || !nvfp4_extent(counts, rows * 4, 4)
        || !planes.iter().all(|x| nvfp4_extent(x, rows * N_HEAD * HEAD_DIM * 4, 4))
    {
        return Err(Error::Invalid("invalid NVFP4 attention extents or alignment".into()));
    }
    nvfp4_capacity(slab)
}

/// Split-K attention over explicit causal slab slots (2,056 i32 IDs per row).
/// Counts are clamped to 0–2,056. Invalid slots are ignored. Gate is already sigmoided.
///
/// # Errors
/// Invalid extents, alignment, or a CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn attn_nvfp4_rows(
    slab: &DeviceSlice,
    slot_ids: &DeviceSlice,
    counts: &DeviceSlice,
    q: &DeviceSlice,
    gate: &DeviceSlice,
    out: &DeviceSlice,
    scratch: &DeviceSlice,
    rows: usize,
    split_cap: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "attn_nvfp4_rows";
    if !(1..=8).contains(&rows) || !matches!(split_cap, 4 | 8 | 32)
        || !nvfp4_extent(scratch, rows * N_HEAD * split_cap * (HEAD_DIM + 2) * 4, 4)
    {
        return Err(Error::Invalid("invalid NVFP4 split attention geometry".into()));
    }
    let slots = nvfp4_attention_capacity(slab, slot_ids, counts, [q, gate, out], rows)?;
    // SAFETY: all planes are sized and aligned; the kernels bound counts and slots.
    unsafe {
        inkwell_qwen4_attn_nvfp4_rows(slab.as_const_ptr(), slot_ids.as_const_ptr().cast(),
            counts.as_const_ptr().cast(), q.as_f32(), gate.as_f32(), out.as_f32(),
            scratch.as_f32(), slots, dim(ctx, "rows", rows)?, dim(ctx, "split cap", split_cap)?, stream.raw());
    }
    check(ctx)
}

/// Online attention over explicit causal slab slots, with the same layout as
/// split-K attention and no scratch allocation.
///
/// # Errors
/// Invalid extents, alignment, or a CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn attn_online_nvfp4_rows(
    slab: &DeviceSlice,
    slot_ids: &DeviceSlice,
    counts: &DeviceSlice,
    q: &DeviceSlice,
    gate: &DeviceSlice,
    out: &DeviceSlice,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "attn_online_nvfp4_rows";
    if !(1..=256).contains(&rows) {
        return Err(Error::Invalid("invalid NVFP4 online attention rows".into()));
    }
    let slots = nvfp4_attention_capacity(slab, slot_ids, counts, [q, gate, out], rows)?;
    // SAFETY: all planes are sized and aligned; the kernel bounds counts and slots.
    unsafe {
        inkwell_qwen4_attn_online_nvfp4_rows(slab.as_const_ptr(), slot_ids.as_const_ptr().cast(),
            counts.as_const_ptr().cast(), q.as_f32(), gate.as_f32(), out.as_f32(),
            slots, dim(ctx, "rows", rows)?, stream.raw());
    }
    check(ctx)
}

/// Flat FP16 causal attention without split-K partials.
///
/// # Errors
/// Invalid extents or a CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn attn_online_fp16_rows(
    kv: &DeviceSlice, ids: &DeviceSlice, counts: &DeviceSlice, q: &DeviceSlice,
    gate: &DeviceSlice, out: &DeviceSlice, pos0: usize, rows: usize, stream: &CudaStream,
) -> Result<()> {
    static PINGPONG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let ctx = "qwen4_attn_online_fp16_rows";
    if !(16..=256).contains(&rows)
        || counts.len() < rows * 4 || ids.len() < rows * 2056 * 4
        || [q, gate, out].iter().any(|x| x.len() < rows * N_HEAD * HEAD_DIM * 4)
        || pos0.saturating_add(rows) > kv.len() / (4 * N_HEAD_KV * HEAD_DIM)
        || pos0.saturating_add(rows) > i32::MAX as usize
        || !(kv.as_const_ptr() as usize).is_multiple_of(16)
    {
        return Err(Error::Invalid("invalid online attention extents".into()));
    }
    // SAFETY: extents and vector-load alignment were validated above. The
    // kernel clamps list lengths and checks each sparse cell before loading.
    let pingpong = *PINGPONG.get_or_init(|| {
        inkwell_core::runtime_config::startup_var("INKWELL_Q4_ATTN_ONLINE_PP").as_deref() == Ok("1")
    });
    unsafe {
        inkwell_qwen4_attn_online_fp16_rows(
            kv.as_const_ptr().cast(), ids.as_const_ptr().cast(), counts.as_const_ptr().cast(),
            q.as_f32(), gate.as_f32(), out.as_f32(),
            dim(ctx, "position", pos0)?, dim(ctx, "rows", rows)?,
            dim(ctx, "heads", N_HEAD)?, dim(ctx, "kv_heads", N_HEAD_KV)?,
            ATTN_SCALE, i32::from(pingpong), stream.raw(),
        );
    }
    check(ctx)
}

/// Flat FP16 causal attention, retaining each row's split and combine order.
///
/// # Errors
/// Invalid extents or a CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn attn_fp16_rows(
    kv: &DeviceSlice, ids: &DeviceSlice, counts: &DeviceSlice, q: &DeviceSlice,
    gate: &DeviceSlice, out: &DeviceSlice, scratch: &DeviceSlice,
    pos0: usize, rows: usize, split_cap: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_attn_fp16_rows";
    if !(1..=8).contains(&rows)
        || !matches!(split_cap, 4 | 8 | 32)
        || scratch.len() < rows * N_HEAD * split_cap * (HEAD_DIM + 2) * 4
        || counts.len() < rows * 4 || ids.len() < rows * 2056 * 4
        || [q, gate, out].iter().any(|x| x.len() < rows * N_HEAD * HEAD_DIM * 4)
        || pos0.saturating_add(rows) > kv.len() / (4 * N_HEAD_KV * HEAD_DIM)
    {
        return Err(Error::Invalid("invalid batched attention extents".into()));
    }
    // SAFETY: row planes and cache extents were validated above. Counts and
    // causally bounded sparse IDs are prepared by the layer traversal.
    unsafe {
        inkwell_qwen4_attn_fp16_rows(
            kv.as_const_ptr().cast(), ids.as_const_ptr().cast(), counts.as_const_ptr().cast(),
            q.as_f32(), gate.as_f32(), out.as_f32(), scratch.as_f32(),
            i32::try_from(pos0).map_err(|_| Error::Invalid("position exceeds i32".into()))?, dim(ctx, "rows", rows)?,
            dim(ctx, "heads", N_HEAD)?, dim(ctx, "kv_heads", N_HEAD_KV)?,
            dim(ctx, "split cap", split_cap)?, ATTN_SCALE, stream.raw(),
        );
    }
    check(ctx)
}

/// The same attention over a paged `Q8_0` KV cache (opt-in): 34-byte ggml blocks,
/// dequantized once per cell into shared and read by all `n_qh / n_kvh` heads.
///
/// A `Q8_0` cell is `2 * page_tokens * n_kvh * (dh / 32)` blocks; the scale gate
/// for this path is the format's measured KLD bound, not the parity suite alone.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape or a short scratch, [`Error::Cuda`] on
/// launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn attn_paged_q8(
    kv: &DeviceSlice,
    block_table: &DeviceSlice,
    page_tokens: usize,
    ids: &DeviceSlice,
    n_ids: usize,
    n_kv: usize,
    q: &DeviceSlice,
    gate: &DeviceSlice,
    out: &DeviceSlice,
    n_qh: usize,
    n_kvh: usize,
    dh: usize,
    scale: f32,
    scratch: &DeviceSlice,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_attn_paged_q8";
    let page = dim(ctx, "page_tokens", page_tokens)?;
    let ni = dim(ctx, "n_ids", n_ids)?;
    let nkv = dim(ctx, "n_kv", n_kv)?;
    let nh = dim(ctx, "n_qh", n_qh)?;
    let nkvh = dim(ctx, "n_kvh", n_kvh)?;
    let d = dim(ctx, "dh", dh)?;
    let sb = pitch(ctx, "scratch_bytes", scratch.len())?;
    // SAFETY: live device buffers; `scratch` is at least the validated size.
    unsafe {
        inkwell_qwen4_attn_paged_q8(
            kv.as_const_ptr().cast(),
            block_table.as_const_ptr().cast(),
            page,
            ids.as_const_ptr().cast(),
            ni,
            nkv,
            q.as_f32(),
            gate.as_f32(),
            out.as_f32(),
            nh,
            nkvh,
            d,
            scale,
            scratch.as_f32(),
            sb,
            stream.raw(),
        );
    }
    check(ctx)
}

/// The per-row cell list of a selected (`QSA`) prefill chunk.
#[derive(Debug, Clone, Copy)]
pub struct CellList<'a> {
    /// `rows x stride` cell positions, row-major.
    pub ids: &'a DeviceSlice,
    /// Positions per row: the list length of each row is `n_ids_per_row[row]`.
    pub stride: usize,
    /// `rows` u32/i32 counts, one per row.
    pub n_ids_per_row: &'a DeviceSlice,
}

/// Exact f32-softmax prefill attention over flat f32 KV planes: one block per
/// (row, kv head), online softmax, ascending cell order.
///
/// Dense mode walks the causal cells `0 ..= pos0 + row`; with a [`CellList`] it
/// walks each row's own selected list instead (the caller builds it causal-safe).
/// `gate` already holds `sigmoid(gate)`.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn attn_online_rows(
    q: &DeviceSlice,
    kc: &DeviceSlice,
    vc: &DeviceSlice,
    gate: &DeviceSlice,
    out: &DeviceSlice,
    cells: Option<CellList<'_>>,
    rows: usize,
    pos0: usize,
    n_kv: usize,
    n_kh: usize,
    n_qh: usize,
    scale: f32,
    pitches: [usize; 4],
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_attn_online_rows";
    let r = dim(ctx, "rows", rows)?;
    let p0 = dim(ctx, "pos0", pos0)?;
    let nkv = dim(ctx, "n_kv", n_kv)?;
    let nkh = dim(ctx, "n_kh", n_kh)?;
    let nh = dim(ctx, "n_qh", n_qh)?;
    let qp = pitch(ctx, "q_pitch", pitches[0])?;
    let kp = pitch(ctx, "kv_pitch", pitches[1])?;
    let gp = pitch(ctx, "g_pitch", pitches[2])?;
    let op = pitch(ctx, "o_pitch", pitches[3])?;
    let (ids, stride, per_row) = cells.map_or((core::ptr::null(), 0, core::ptr::null()), |c| {
        (
            c.ids.as_const_ptr().cast::<i32>(),
            c.stride,
            c.n_ids_per_row.as_const_ptr().cast::<i32>(),
        )
    });
    let stride = dim(ctx, "ids_stride", stride)?;
    // SAFETY: live device buffers sized by the caller for `rows` pitched planes;
    // the cell list, when present, is `rows x rows` positions.
    unsafe {
        inkwell_qwen4_attn_online_rows(
            q.as_f32(),
            kc.as_f32(),
            vc.as_f32(),
            gate.as_f32(),
            out.as_f32(),
            ids,
            stride,
            per_row,
            r,
            p0,
            nkv,
            nkh,
            nh,
            dim(ctx, "dh", HEAD_DIM)?,
            scale,
            qp,
            kp,
            gp,
            op,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Indexer scores off the `Q8_0` index store: `scale * sum_h relu(q[h] . k_pool[p][h])`
/// for 4 heads of 128 dims. One pooled key is `4 * 34` bytes (`IDX_N_HEAD` `Q8_0`
/// blocks), so `idx` holds `n_pool * 136` bytes.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
pub fn qsa_score_q8(
    idx: &DeviceSlice,
    q: &DeviceSlice,
    score: &DeviceSlice,
    n_pool: usize,
    scale: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_qsa_score_q8";
    let np = dim(ctx, "n_pool", n_pool)?;
    // SAFETY: live device buffers: `idx` holds n_pool key rows, `q` IDX_N_HEAD * 128.
    unsafe {
        inkwell_qwen4_qsa_score_q8(
            idx.as_const_ptr().cast(),
            q.as_f32(),
            score.as_f32(),
            np,
            scale,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Deterministic top-`n_top` of `n_pool` scores, entirely on the device: largest
/// first, ties to the lower pool index, non-finite last. The selection is a
/// radix select on the order-preserving bit key, so it does not depend on thread
/// scheduling.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
pub fn qsa_topk(
    scores: &DeviceSlice,
    n_pool: usize,
    n_top: usize,
    out: &DeviceSlice,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_qsa_topk";
    if n_top > n_pool {
        return Err(Error::Invalid(format!(
            "{ctx}: n_top {n_top} exceeds n_pool {n_pool}"
        )));
    }
    let np = dim(ctx, "n_pool", n_pool)?;
    let nt = dim(ctx, "n_top", n_top)?;
    // SAFETY: live device buffers of n_pool scores and n_top ids.
    unsafe {
        inkwell_qwen4_qsa_topk(scores.as_f32(), np, nt, out.as_ptr().cast(), stream.raw());
    }
    check(ctx)
}

/// Copy `n` compact `cell_bytes`-sized cells into the resident slab at
/// `slots[i]`: the new cells a `QSA` selection admitted since the last token, put
/// down in free-list order without a host gather.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
pub fn qsa_scatter(
    dst: &DeviceSlice,
    src: &DeviceSlice,
    slots: &DeviceSlice,
    n: usize,
    cell_bytes: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_qsa_scatter";
    let nn = dim(ctx, "n", n)?;
    let cb = dim(ctx, "cell_bytes", cell_bytes)?;
    // SAFETY: live device buffers; `slots` holds n i32 and the slab is large
    // enough for every slot.
    unsafe {
        inkwell_qwen4_qsa_scatter(
            dst.as_ptr().cast(),
            src.as_const_ptr().cast(),
            slots.as_const_ptr().cast(),
            nn,
            cb,
            stream.raw(),
        );
    }
    check(ctx)
}

/// `mixed[r][e] = inv_hc * sum_s xn[r][s][e] * sigmoid(gate[r][s][e])` over
/// `rows` (M = 1..4) tokens of `hc` streams.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn hc_pre(
    xn: &DeviceSlice,
    gate: &DeviceSlice,
    mixed: &DeviceSlice,
    rows: usize,
    n: usize,
    hc: usize,
    inv_hc: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_hc_pre";
    let r = dim(ctx, "rows", rows)?;
    let nn = dim(ctx, "n", n)?;
    let h = dim(ctx, "hc", hc)?;
    // SAFETY: live device buffers of rows * hc * n elements.
    unsafe {
        inkwell_qwen4_hc_pre(
            xn.as_f32(),
            gate.as_f32(),
            mixed.as_f32(),
            r,
            nn,
            h,
            inv_hc,
            stream.raw(),
        );
    }
    check(ctx)
}

/// In-place `x[r][i] = silu(x[r][i] * inv_hc)` over the low-rank rows of each
/// row's inject GEMV output; `stride` is that output's row pitch.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
pub fn hc_pre_act(
    x: &DeviceSlice,
    rows: usize,
    stride: usize,
    n: usize,
    inv_hc: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_hc_pre_act";
    let r = dim(ctx, "rows", rows)?;
    let s = dim(ctx, "stride", stride)?;
    let nn = dim(ctx, "n", n)?;
    // SAFETY: live device buffer of rows * stride elements.
    unsafe { inkwell_qwen4_hc_pre_act(x.as_f32(), r, s, nn, inv_hc, stream.raw()) };
    check(ctx)
}

/// `res[r][s][e] += block[r][e] * 2*sigmoid(inject[r][s] * inv_hc)`, in place
/// over `rows` tokens of `hc` streams.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn hc_post(
    res: &DeviceSlice,
    block: &DeviceSlice,
    inject: &DeviceSlice,
    rows: usize,
    n: usize,
    hc: usize,
    inv_hc: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_hc_post";
    let r = dim(ctx, "rows", rows)?;
    let nn = dim(ctx, "n", n)?;
    let h = dim(ctx, "hc", hc)?;
    // SAFETY: live device buffers of rows * hc * n elements.
    unsafe {
        inkwell_qwen4_hc_post(
            res.as_f32(),
            block.as_f32(),
            inject.as_f32(),
            r,
            nn,
            h,
            inv_hc,
            stream.raw(),
        );
    }
    check(ctx)
}

/// The same add with the per-stream weights already formed
/// (`2*sigmoid(inject / hc)`, computed host-side).
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
pub fn hc_post_w(
    res: &DeviceSlice,
    block: &DeviceSlice,
    w: &DeviceSlice,
    rows: usize,
    n: usize,
    hc: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_hc_post_w";
    let r = dim(ctx, "rows", rows)?;
    let nn = dim(ctx, "n", n)?;
    let h = dim(ctx, "hc", hc)?;
    // SAFETY: live device buffers; `w` holds rows * hc weights.
    unsafe {
        inkwell_qwen4_hc_post_w(
            res.as_f32(),
            block.as_f32(),
            w.as_f32(),
            r,
            nn,
            h,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Grouped rmsnorm: `y = (((x as f64) * inv) as f32) * w[r % streams]` with
/// `inv = 1 / sqrt(sum(x^2) / n + eps)` from an ordered f64 chain.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape (including `n` past the 2048-float staged
/// row), [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn grouped_norm(
    x: &DeviceSlice,
    w: &DeviceSlice,
    y: &DeviceSlice,
    rows: usize,
    streams: usize,
    n: usize,
    eps: f32,
    reduce: NormReduce,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_grouped_norm";
    let r = dim(ctx, "rows", rows)?;
    let s = dim(ctx, "streams", streams)?;
    let nn = dim(ctx, "n", n)?;
    // SAFETY: live device buffers of rows * n and streams * n elements.
    unsafe {
        inkwell_qwen4_grouped_norm(
            x.as_f32(),
            w.as_f32(),
            y.as_f32(),
            r,
            s,
            nn,
            eps,
            reduce.flag(),
            stream.raw(),
        );
    }
    check(ctx)
}

/// The `PLE`/`Engram` gate pass over `rows` tokens: normalize the key and query
/// streams, gate `value` by the host sigmoid of the scaled f64 dot, and write
/// both `gated` and `qnorm` (the conv's input).
///
/// `rows * hc * n` elements per plane, `val` `rows * n`.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn ple_norm_gate(
    res: &DeviceSlice,
    key: &DeviceSlice,
    val: &DeviceSlice,
    gk: &DeviceSlice,
    gq: &DeviceSlice,
    gated: &DeviceSlice,
    qnorm: &DeviceSlice,
    eps: f32,
    scale: f32,
    rows: usize,
    n: usize,
    hc: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_ple_norm_gate";
    let r = dim(ctx, "rows", rows)?;
    let nn = dim(ctx, "n", n)?;
    let h = dim(ctx, "hc", hc)?;
    // SAFETY: live device buffers sized for rows * hc * n.
    unsafe {
        inkwell_qwen4_ple_norm_gate(
            res.as_f32(),
            key.as_f32(),
            val.as_f32(),
            gk.as_f32(),
            gq.as_f32(),
            gated.as_f32(),
            qnorm.as_f32(),
            eps,
            scale,
            r,
            nn,
            h,
            stream.raw(),
        );
    }
    check(ctx)
}

/// `normed = grouped_rmsnorm(gated, gc)` over the `[rows][hc][n]` plane.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn ple_normed(
    gated: &DeviceSlice,
    gc: &DeviceSlice,
    normed: &DeviceSlice,
    eps: f32,
    rows: usize,
    n: usize,
    hc: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_ple_normed";
    let r = dim(ctx, "rows", rows)?;
    let nn = dim(ctx, "n", n)?;
    let h = dim(ctx, "hc", hc)?;
    // SAFETY: live device buffers sized for rows * hc * n.
    unsafe {
        inkwell_qwen4_ple_normed(
            gated.as_f32(),
            gc.as_f32(),
            normed.as_f32(),
            eps,
            r,
            nn,
            h,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Depthwise causal conv (4 taps, dilation 3) over `rows` tokens in order,
/// carrying the 9-deep history, then `silu`. `convw` is `[channels][4]`,
/// `hist` planes are `[9][channels]`.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn ple_conv(
    normed: &DeviceSlice,
    convw: &DeviceSlice,
    hist_in: &DeviceSlice,
    conv_out: &DeviceSlice,
    hist_out: &DeviceSlice,
    rows: usize,
    channels: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_ple_conv";
    let r = dim(ctx, "rows", rows)?;
    let c = dim(ctx, "channels", channels)?;
    // SAFETY: live device buffers sized for rows x channels and 9 x channels.
    unsafe {
        inkwell_qwen4_ple_conv(
            normed.as_f32(),
            convw.as_f32(),
            hist_in.as_f32(),
            conv_out.as_f32(),
            hist_out.as_f32(),
            r,
            c,
            stream.raw(),
        );
    }
    check(ctx)
}

/// `res += gated + conv_out` over `total` values: the `PLE` residual add.
///
/// # Errors
/// [`Error::Invalid`] on a bad length, [`Error::Cuda`] on launch failure.
pub fn ple_res_add(
    gated: &DeviceSlice,
    conv_out: &DeviceSlice,
    res: &DeviceSlice,
    total: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_ple_res_add";
    let n = dim(ctx, "total", total)?;
    // SAFETY: live device buffers of total elements.
    unsafe {
        inkwell_qwen4_ple_res_add(
            gated.as_f32(),
            conv_out.as_f32(),
            res.as_f32(),
            n,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Router over `rows` tokens: `gate = softmax(logits)` (or `sigmoid`), `ids` the
/// top `n_use` experts with ties to the lower id, `weights` renormalised to 1.
///
/// `ids`/`weights` are `rows * n_use`; `prob_out`, when present, is the full
/// `rows * n_experts` gate plane.
///
/// # Errors
/// [`Error::Invalid`] on an unsupported expert count (over the 256-thread block),
/// [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn moe_route(
    logits: &DeviceSlice,
    ids: &DeviceSlice,
    weights: &DeviceSlice,
    n_experts: usize,
    n_use: usize,
    rows: usize,
    gate: RouterGate,
    prob_out: Option<&DeviceSlice>,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_moe_route";
    let ne = dim(ctx, "n_experts", n_experts)?;
    let nu = dim(ctx, "n_use", n_use)?;
    let r = dim(ctx, "rows", rows)?;
    let prob = prob_out.map_or(core::ptr::null_mut(), crate::arena::DeviceSlice::as_f32);
    // SAFETY: live device buffers of rows x n_experts logits and rows x n_use ids.
    unsafe {
        inkwell_qwen4_moe_route(
            logits.as_f32(),
            ids.as_ptr().cast(),
            weights.as_f32(),
            ne,
            nu,
            r,
            gate.flag(),
            prob,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Gather `n_rows` rows of a `[n_experts][ncols]` f32 table into slot order:
/// `dst[s][c] = src[ids[s]][c]`.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
pub fn moe_gather(
    dst: &DeviceSlice,
    src: &DeviceSlice,
    ids: &DeviceSlice,
    n_rows: usize,
    ncols: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_moe_gather";
    let r = dim(ctx, "n_rows", n_rows)?;
    let c = dim(ctx, "ncols", ncols)?;
    // SAFETY: live device buffers; `ids` holds n_rows expert indices.
    unsafe {
        inkwell_qwen4_moe_gather(
            dst.as_f32(),
            src.as_f32(),
            ids.as_const_ptr().cast(),
            r,
            c,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Scatter contiguous rows to distinct pair slots.
///
/// # Safety
/// Every device index must be distinct and address a full output row.
///
/// # Errors
/// Invalid dimensions or CUDA launch failure.
pub unsafe fn moe_scatter(
    dst: &DeviceSlice, src: &DeviceSlice, pairs: &DeviceSlice, rows: usize, cols: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_moe_scatter";
    unsafe {
        inkwell_qwen4_moe_scatter(dst.as_f32(), src.as_f32(), pairs.as_const_ptr().cast(),
            dim(ctx, "rows", rows)?, dim(ctx, "cols", cols)?, stream.raw());
    }
    check(ctx)
}

/// `out[r][c] = sum_s w[r][s] * dn[r][s][c] + shared[r][c]`: the routed
/// experts' weighted sum with the shared expert folded in, all rows in one
/// launch (`dn` is `rows` x `n_slots` x `ncols`, `w` `rows` x `n_slots`).
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[expect(
    clippy::too_many_arguments,
    reason = "the launch ABI mirrors the C signature"
)]
pub fn moe_combine(
    dn: &DeviceSlice,
    w: &DeviceSlice,
    shared: Option<&DeviceSlice>,
    out: &DeviceSlice,
    ncols: usize,
    n_slots: usize,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_moe_combine";
    let c = dim(ctx, "ncols", ncols)?;
    let s = dim(ctx, "n_slots", n_slots)?;
    let r = dim(ctx, "rows", rows)?;
    let sh: *const f32 = shared.map_or(core::ptr::null(), |s| s.as_const_ptr().cast());
    // SAFETY: live device buffers; `dn` is rows x n_slots x ncols, `w` rows x n_slots.
    unsafe {
        inkwell_qwen4_moe_combine(
            dn.as_f32(),
            w.as_f32(),
            sh,
            out.as_f32(),
            c,
            s,
            r,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Fused routed-expert gate/up chain for one row-count group: grid
/// `(n_items, 2)`, one expert's gate and up projections (all its rows,
/// decode amortized) into the pair-adjacent `gu` plane, bit-identical to
/// the per-expert `had_in -> gemv_m1 -> had_out` chain.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn moe_gate_up(
    bank: &DeviceSlice,
    slot_bytes: usize,
    item_slot: &DeviceSlice,
    item_pairs: &DeviceSlice,
    item_np: &DeviceSlice,
    seg: &DeviceSlice,
    np: usize,
    x: &DeviceSlice,
    gu: &DeviceSlice,
    xh: &DeviceSlice,
    n_items: usize,
    rows: usize,
    n_use: usize,
    k: usize,
    n: usize,
    rate: crate::exl3::Rate,
    offs: [usize; 6],
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "q4_moe_gate_up";
    if !(1..=4).contains(&np) || n_items == 0 {
        return Err(Error::Invalid(format!("{ctx}: np {np} / items {n_items}")));
    }
    // the fused kernels stage np activation planes in 48 KB of smem
    if np * k * 4 > 48 * 1024 {
        return Err(Error::Invalid(format!(
            "{ctx}: np {np} x k {k} exceeds the 48 KB staged-plane budget"
        )));
    }
    let o = |v: usize| -> Result<i64> {
        i64::try_from(v).map_err(|_| Error::Invalid(format!("{ctx}: offset {v}")))
    };
    // SAFETY: live device buffers laid out per the pager slot contract.
    // The nvcc module copy is tried first (fail-closed).
    unsafe {
        if super::q4cubin::moe_gu(
            bank.as_const_ptr().cast(),
            i64::try_from(slot_bytes)
                .map_err(|_| Error::Invalid(format!("{ctx}: slot_bytes {slot_bytes}")))?,
            item_slot.as_const_ptr().cast(),
            item_pairs.as_const_ptr().cast(),
            item_np.as_const_ptr().cast(),
            seg.as_const_ptr().cast(),
            i32::try_from(np).map_err(|_| Error::Invalid(format!("{ctx}: np {np}")))?,
            x.as_f32(),
            gu.as_f32(),
            xh.as_f32(),
            i32::try_from(n_items).map_err(|_| Error::Invalid(format!("{ctx}: items")))?,
            i32::try_from(rows).map_err(|_| Error::Invalid(format!("{ctx}: rows")))?,
            i32::try_from(n_use).map_err(|_| Error::Invalid(format!("{ctx}: n_use")))?,
            i32::try_from(k).map_err(|_| Error::Invalid(format!("{ctx}: k")))?,
            i32::try_from(n).map_err(|_| Error::Invalid(format!("{ctx}: n")))?,
            i32::from(rate.ka),
            i32::from(rate.halfk),
            [
                o(offs[0])?,
                o(offs[1])?,
                o(offs[2])?,
                o(offs[3])?,
                o(offs[4])?,
                o(offs[5])?,
            ],
            stream,
        ) {
            return Ok(());
        }
        inkwell_q4_moe_gate_up(
            bank.as_const_ptr().cast(),
            i64::try_from(slot_bytes)
                .map_err(|_| Error::Invalid(format!("{ctx}: slot_bytes {slot_bytes}")))?,
            item_slot.as_const_ptr().cast(),
            item_pairs.as_const_ptr().cast(),
            item_np.as_const_ptr().cast(),
            seg.as_const_ptr().cast(),
            i32::try_from(np).map_err(|_| Error::Invalid(format!("{ctx}: np {np}")))?,
            x.as_f32(),
            gu.as_f32(),
            xh.as_f32(),
            i32::try_from(n_items).map_err(|_| Error::Invalid(format!("{ctx}: items")))?,
            i32::try_from(rows).map_err(|_| Error::Invalid(format!("{ctx}: rows")))?,
            i32::try_from(n_use).map_err(|_| Error::Invalid(format!("{ctx}: n_use")))?,
            i32::try_from(k).map_err(|_| Error::Invalid(format!("{ctx}: k")))?,
            i32::try_from(n).map_err(|_| Error::Invalid(format!("{ctx}: n")))?,
            i32::from(rate.ka),
            i32::from(rate.halfk),
            o(offs[0])?,
            o(offs[1])?,
            o(offs[2])?,
            o(offs[3])?,
            o(offs[4])?,
            o(offs[5])?,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Fused routed-expert down chain for one row-count group: grid
/// `(n_items, n/128)`, one 128-output chunk per block, input activations
/// already silu'd.
///
/// # Errors
/// As [`moe_gate_up`].
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn moe_down(
    bank: &DeviceSlice,
    slot_bytes: usize,
    item_slot: &DeviceSlice,
    item_pairs: &DeviceSlice,
    item_np: &DeviceSlice,
    seg: &DeviceSlice,
    np: usize,
    act: &DeviceSlice,
    dn: &DeviceSlice,
    n_items: usize,
    rows: usize,
    n_use: usize,
    k: usize,
    n: usize,
    rate: crate::exl3::Rate,
    offs: [usize; 3],
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "q4_moe_down";
    if !(1..=4).contains(&np) || n_items == 0 {
        return Err(Error::Invalid(format!("{ctx}: np {np} / items {n_items}")));
    }
    // the fused kernels stage np activation planes in 48 KB of smem
    if np * k * 4 > 48 * 1024 {
        return Err(Error::Invalid(format!(
            "{ctx}: np {np} x k {k} exceeds the 48 KB staged-plane budget"
        )));
    }
    let o = |v: usize| -> Result<i64> {
        i64::try_from(v).map_err(|_| Error::Invalid(format!("{ctx}: offset {v}")))
    };
    // SAFETY: live device buffers laid out per the pager slot contract.
    // The nvcc module copy is tried first (fail-closed).
    unsafe {
        if super::q4cubin::moe_dn(
            bank.as_const_ptr().cast(),
            i64::try_from(slot_bytes)
                .map_err(|_| Error::Invalid(format!("{ctx}: slot_bytes {slot_bytes}")))?,
            item_slot.as_const_ptr().cast(),
            item_pairs.as_const_ptr().cast(),
            item_np.as_const_ptr().cast(),
            seg.as_const_ptr().cast(),
            i32::try_from(np).map_err(|_| Error::Invalid(format!("{ctx}: np {np}")))?,
            act.as_f32(),
            dn.as_f32(),
            i32::try_from(n_items).map_err(|_| Error::Invalid(format!("{ctx}: items")))?,
            i32::try_from(rows).map_err(|_| Error::Invalid(format!("{ctx}: rows")))?,
            i32::try_from(n_use).map_err(|_| Error::Invalid(format!("{ctx}: n_use")))?,
            i32::try_from(k).map_err(|_| Error::Invalid(format!("{ctx}: k")))?,
            i32::try_from(n).map_err(|_| Error::Invalid(format!("{ctx}: n")))?,
            i32::from(rate.ka),
            i32::from(rate.halfk),
            [o(offs[0])?, o(offs[1])?, o(offs[2])?],
            stream,
        ) {
            return Ok(());
        }
        inkwell_q4_moe_down(
            bank.as_const_ptr().cast(),
            i64::try_from(slot_bytes)
                .map_err(|_| Error::Invalid(format!("{ctx}: slot_bytes {slot_bytes}")))?,
            item_slot.as_const_ptr().cast(),
            item_pairs.as_const_ptr().cast(),
            item_np.as_const_ptr().cast(),
            seg.as_const_ptr().cast(),
            i32::try_from(np).map_err(|_| Error::Invalid(format!("{ctx}: np {np}")))?,
            act.as_f32(),
            dn.as_f32(),
            i32::try_from(n_items).map_err(|_| Error::Invalid(format!("{ctx}: items")))?,
            i32::try_from(rows).map_err(|_| Error::Invalid(format!("{ctx}: rows")))?,
            i32::try_from(n_use).map_err(|_| Error::Invalid(format!("{ctx}: n_use")))?,
            i32::try_from(k).map_err(|_| Error::Invalid(format!("{ctx}: k")))?,
            i32::try_from(n).map_err(|_| Error::Invalid(format!("{ctx}: n")))?,
            i32::from(rate.ka),
            i32::from(rate.halfk),
            o(offs[0])?,
            o(offs[1])?,
            o(offs[2])?,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Device-pager route for one layer visit: resolves a bank slot per deduped
/// item (LFU over the layer's region), dedupes the batch's draws into the
/// class-segmented item descriptor planes the fused kernels read, and marks
/// pending slots for [`dp_fill`]. All on the compute stream, in visit order.
///
/// # Errors
/// [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn dp_route(
    ids: &DeviceSlice,
    tag: &DeviceSlice,
    cnt: &DeviceSlice,
    pctl: &DeviceSlice,
    islot: &DeviceSlice,
    ipairs: &DeviceSlice,
    inp: &DeviceSlice,
    iexp: &DeviceSlice,
    imiss: &DeviceSlice,
    seg: &DeviceSlice,
    d: usize,
    n_use: usize,
    nslots: usize,
    slot_base: usize,
    key_base: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "q4_dp_route";
    let i = |v: usize, name: &str| -> Result<i32> {
        i32::try_from(v).map_err(|_| Error::Invalid(format!("{ctx}: {name} {v}")))
    };
    // SAFETY: the ids plane holds `d` live draws and every pager/scratch
    // plane is a live device buffer sized for the pass (the launcher checks
    // `d <= rows * n_use <= 32`).
    unsafe {
        inkwell_q4_dp_route(
            ids.as_const_ptr().cast(),
            tag.as_const_ptr().cast(),
            cnt.as_const_ptr().cast(),
            pctl.as_const_ptr().cast(),
            islot.as_ptr().cast(),
            ipairs.as_ptr().cast(),
            inp.as_ptr().cast(),
            iexp.as_ptr().cast(),
            imiss.as_ptr().cast(),
            seg.as_ptr().cast(),
            i(d, "d")?,
            i(n_use, "n_use")?,
            i(nslots, "nslots")?,
            i(slot_base, "slot_base")?,
            i(key_base, "key_base")?,
            stream.raw(),
        );
    }
    check(ctx)
}

/// In-stream fill of the route's pending slots: copies each missed expert's
/// pinned host blob into its bank slot (narrow 4-byte loads, near-peak `PCIe`)
/// and publishes the slot's tag on the last part. Stream-ordered before the
/// fused launches that read the slot.
///
/// # Errors
/// [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn dp_fill(
    blob_tab: &DeviceSlice,
    iexp: &DeviceSlice,
    imiss: &DeviceSlice,
    inp: &DeviceSlice,
    islot: &DeviceSlice,
    tag: &DeviceSlice,
    pctl: &DeviceSlice,
    bank: &DeviceSlice,
    slot_bytes: usize,
    key_base: usize,
    parts: usize,
    d: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "q4_dp_fill";
    let i = |v: usize, name: &str| -> Result<i32> {
        i32::try_from(v).map_err(|_| Error::Invalid(format!("{ctx}: {name} {v}")))
    };
    // SAFETY: the tables are live device buffers (route wrote them on the
    // same stream), the bank holds every slot, and the blob table's host
    // pointers are pinned pool regions of `slot_bytes` bytes.
    unsafe {
        inkwell_q4_dp_fill(
            blob_tab.as_const_ptr().cast(),
            iexp.as_const_ptr().cast(),
            imiss.as_const_ptr().cast(),
            inp.as_const_ptr().cast(),
            islot.as_const_ptr().cast(),
            tag.as_const_ptr().cast(),
            pctl.as_const_ptr().cast(),
            bank.as_const_ptr().cast(),
            i64::try_from(slot_bytes)
                .map_err(|_| Error::Invalid(format!("{ctx}: slot_bytes {slot_bytes}")))?,
            i(key_base, "key_base")?,
            i(parts, "parts")?,
            i(d, "d")?,
            stream.raw(),
        );
    }
    check(ctx)
}


/// Batched QSA scoring and top-512; pool counts must be in `512..=stride`.
///
/// # Safety
/// Device pool counts must satisfy the specified bounds for every row.
///
/// # Errors
/// Invalid buffer extents or CUDA launch failure.
#[expect(clippy::too_many_arguments, reason = "Thin CUDA wrapper exposes the required device planes and launch dimensions")]
pub unsafe fn qsa_rows(
    idx: &DeviceSlice, q: &DeviceSlice, pools: &DeviceSlice, scores: &DeviceSlice,
    top: &DeviceSlice, rows: usize, stride: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_qsa_rows";
    let nr = dim(ctx, "rows", rows)?;
    let ns = dim(ctx, "stride", stride)?;
    if !(1..=32).contains(&rows) || stride < 512 || idx.len() / 136 < stride
        || pools.len() / 4 < rows || q.len() / (512 * 4) < rows
        || scores.len() / (rows * 4) < stride || top.len() / (512 * 4) < rows
    {
        return Err(Error::Invalid("invalid batched QSA extents".into()));
    }
    unsafe {
        inkwell_qwen4_qsa_rows(idx.as_const_ptr().cast(), q.as_f32(), pools.as_const_ptr().cast(),
            scores.as_f32(), top.as_ptr().cast(), nr, ns, IDX_SCORE_SCALE, stream.raw());
    }
    check(ctx)
}

/// Normalize indexer projections and append completed pools, preserving the residual.
///
/// # Errors
/// Invalid extents or CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn qsa_indexer_prep(
    idx: &DeviceSlice, qn: &DeviceSlice, kn: &DeviceSlice, q: &DeviceSlice,
    acc: &DeviceSlice, qsa: &DeviceSlice, rows: usize, carry: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_qsa_indexer_prep";
    if !(1..=256).contains(&rows) || carry >= 4 || idx.len() < rows * 640 * 4
        || q.len() < rows * 512 * 4 || qsa.len() < (carry + rows) / 4 * 136
        || [qn, kn, acc].iter().any(|x| x.len() < 128 * 4)
    {
        return Err(Error::Invalid("invalid indexer preparation extents".into()));
    }
    unsafe {
        inkwell_qwen4_qsa_indexer_prep(
            idx.as_f32(), qn.as_f32(), kn.as_f32(), q.as_f32(), acc.as_f32(),
            qsa.as_ptr().cast(), dim(ctx, "rows", rows)?, dim(ctx, "carry", carry)?,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Write completed-pool prefixes and exclusive cell ends for consecutive rows.
///
/// # Errors
/// Invalid extents or CUDA launch failure.
pub fn qsa_rows_metadata(
    pools: &DeviceSlice, ends: &DeviceSlice, end0: usize, rows: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_qsa_rows_metadata";
    if !(1..=32).contains(&rows) || pools.len() < rows * 4 || ends.len() < rows * 4
        || end0.saturating_add(rows - 1) > i32::MAX as usize
    {
        return Err(Error::Invalid("invalid QSA metadata extents".into()));
    }
    unsafe {
        inkwell_qwen4_qsa_rows_metadata(
            pools.as_ptr().cast(), ends.as_ptr().cast(), dim(ctx, "end0", end0)?,
            dim(ctx, "rows", rows)?, stream.raw(),
        );
    }
    check(ctx)
}

/// Expand sorted cell lists from the batched selector's top-512 pool IDs.
///
/// # Safety
/// Each row must contain 512 unique pool IDs in `0..pools[row]`. Its
/// exclusive end must be in `4 * pools[row]..=4 * pools[row] + 3`.
///
/// # Errors
/// Invalid extents or CUDA launch failure.
pub unsafe fn qsa_expand_rows(
    top: &DeviceSlice, pools: &DeviceSlice, ends: &DeviceSlice, ids: &DeviceSlice,
    counts: &DeviceSlice, rows: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_qsa_expand_rows";
    if !(1..=32).contains(&rows) || top.len() / (512 * 4) < rows
        || ids.len() / (2056 * 4) < rows || !(ids.as_ptr() as usize).is_multiple_of(16)
        || [pools, ends, counts].iter().any(|x| x.len() / 4 < rows)
    {
        return Err(Error::Invalid("invalid QSA expansion extents".into()));
    }
    unsafe {
        inkwell_qwen4_qsa_expand_rows(
            top.as_const_ptr().cast(), pools.as_const_ptr().cast(), ends.as_const_ptr().cast(),
            ids.as_ptr().cast(), counts.as_ptr().cast(), dim(ctx, "rows", rows)?, stream.raw(),
        );
    }
    check(ctx)
}
