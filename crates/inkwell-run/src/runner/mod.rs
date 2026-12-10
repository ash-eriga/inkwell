//! Decode-time (n_tokens = 1, single sequence) forward runner.
//!
//! Weights: dense tensors on the CUDA buffer; `*_exps` expert tensors live in
//! pinned+mapped host memory and stream over PCIe into own GEMV kernels via a
//! `GGML_OP_CUSTOM` per MoE visit (Strata-style zero-copy offload).

use crate::ops::{custom, env_flag, t, Buf, Ptr, Rt, MAX_CUSTOM_ARGS};
use crate::callbacks::{
    clip_l2_cb, conv_step_add_cb, conv_step_cb, ctrl_apply_cb, ctrl_triad_cb, exl3_mz_cb,
    feat_copy_cb, gate_router_cb, gf_apply_cb, kv_sconv_cb, mix_cb, mix_ptrs_cb, qkvr_prep_cb,
    relbias_cb, relbias_dyn_cb, relbias_dynpos_cb, rms2cat_cb, rms2down_cb, rmsnorm3_cb,
    router_cb, sink_relbias_cb, sink_relbias_table_cb, ClipL2Args, ConvStepArgs, CtrlTriadArgs,
    Exl3MzArgs, MixArgs, MixPtrsArgs, QkvrPrepArgs, RelbiasDynPosArgs, RouterArgs,
    SinkRelbiasArgs,
};
// Public paths kept for callers: the callback addresses and the EXL3 weight
// types were part of `runner`'s surface before the callbacks moved out.
pub use crate::callbacks::{exl3_cb_addr, exl3_gated_cb_addr, exl3_ntok_cb_addr, Exl3Blk, Exl3W};
use inkwell_gguf::GgufFile;
use inkwell_core::InklingConfig;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use block::{kvq_append_cb, kvq_attn_cb, AttnDynArgs, KvQAttnArgs, NT};
use dumps::{dump_enabled, prof_enabled};
use kv::{
    fill_mask_into, fill_rel_pos_into, kvq_chunk_len, kvq_swa_chunk_len, KvQ, RelGeo, VisitPlan,
};
use load::sink_relbias_fusable;
use stepprof::{stepprof_dur, stepprof_enabled, stepprof_push, StepProfRow};

static VERBOSE: AtomicBool = AtomicBool::new(true);

/// Control internal diagnostic logging (`false` for clean interactive/server UX).
pub fn set_verbose(v: bool) {
    VERBOSE.store(v, AtomicOrdering::Relaxed);
}

#[inline]
fn is_verbose() -> bool {
    VERBOSE.load(AtomicOrdering::Relaxed)
}

macro_rules! vlog {
    ($($arg:tt)*) => {
        if is_verbose() {
            eprintln!($($arg)*);
        }
    };
}

/// `env_flag!(CELL, "NAME")` — one process-lifetime `OnceLock` per call site.
macro_rules! env_flag {
    ($cell:ident, $name:literal) => {{
        static $cell: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        env_flag(&$cell, $name)
    }};
}

/// Cached string env value (`None` when unset), for switches that need the
/// value and not just its presence.
fn env_str(cell: &'static std::sync::OnceLock<Option<String>>, name: &'static str)
    -> Option<&'static str> {
    cell.get_or_init(|| std::env::var(name).ok()).as_deref()
}

/// `NAME=1` switch, read once per call site.
macro_rules! env_is_one {
    ($name:literal) => {{
        static CELL: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        env_str(&CELL, $name) == Some("1")
    }};
}

/// On-by-default switch (`NAME=0` turns it off), read once per call site.
macro_rules! env_not_zero {
    ($name:literal) => {{
        static CELL: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        env_str(&CELL, $name) != Some("0")
    }};
}

mod stepprof;
mod dumps;
mod vram;
mod kv;
mod load;
mod block;
mod prefill;

pub use block::{attn_cb_addr, attn_dyn_cb_addr, dense_cb_addr};
pub use stepprof::stepprof_dump;
pub(crate) use load::bf16_to_f32_into;

/// Graph-build userdata allocations, freed when the graph that points at them
/// is dropped.
///
/// A `GGML_OP_CUSTOM` callback receives `userdata` as a raw pointer, so the
/// argument struct has to outlive the graph build. It must also stay put while
/// the graph is replayed: `RefCell<Vec<Box<_>>>` gives stable heap addresses
/// that survive the vector reallocating.
#[derive(Default)]
struct UserDataArena(std::cell::RefCell<Vec<Box<dyn std::any::Any>>>);

impl std::fmt::Debug for UserDataArena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "UserDataArena({})", self.0.borrow().len())
    }
}

impl UserDataArena {
    /// Box `v`, remember it, and hand back its address for the custom op.
    fn keep<T: 'static>(&self, v: T) -> *mut T {
        let b = Box::new(v);
        let p = (&*b as *const T).cast_mut();
        self.0.borrow_mut().push(b);
        p
    }

    /// Drop every kept argument (only valid once no graph references them).
    fn clear(&self) {
        self.0.borrow_mut().clear();
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.0.borrow().len()
    }
}

/// Identity of the zeroed `direct_relbias` mask inputs: both device pointers
/// *and* both byte lengths. The pointer alone is not enough — a rebuild at a
/// larger `max_ctx` can reuse the address for a longer mask, which then needs
/// zeroing again.
type RelbiasMaskKey = (usize, usize, usize, usize);

fn relbias_mask_key(full: (usize, usize), swa: (usize, usize)) -> RelbiasMaskKey {
    (full.0, swa.0, full.1, swa.1)
}

/// Pinned `in_pin` mirror bytes needed to hold one step's packed input block
/// (`StepCache::in_span`) at `max_ctx`.
///
/// `rel_pos_full` is 4 B/token and `mask_full` 4 B/token; the sliding-window
/// copies of both never exceed `max_ctx` tokens. The embedding row and one
/// 256 B alignment pad per input are the only fixed terms. Rounded up to whole
/// MiB so a ragged `max_ctx` cannot land a byte short.
fn in_pin_bytes_for_ctx(max_ctx: usize) -> usize {
    const MIB: usize = 1 << 20;
    // embedding row (2304 f32) + 12 inputs x 256 B alignment padding
    const FIXED: usize = 2304 * 4 + 12 * 256;
    let span = 16 * max_ctx + FIXED + 8;
    span.div_ceil(MIB) * MIB
}

/// Device `in_buf` bytes needed at `max_ctx` / `cap_swa`, covering both input
/// layouts that share the buffer:
///
/// * `step` — rel_pos + mask for the full and sliding-window layers, 8 B per
///   context token each, plus the small scalars and the embedding row.
/// * `step_block` — the same rel_pos/mask pair per token of the 8-token block,
///   so 8 B/token/context x 16 (two layers) x [`NT`] rows, plus the batched
///   embedding matrix.
///
/// Both are rounded up to whole MiB so a ragged `max_ctx` cannot land a byte
/// short (the old fixed 8/16 MiB buffers silently overflowed past ~64k tokens).
fn in_buf_bytes_for_ctx(max_ctx: usize, cap_swa: usize) -> usize {
    const MIB: usize = 1 << 20;
    // 12 inputs x up to 255 B of 256-alignment padding each.
    const PADS: usize = 12 * 256;
    let step = 8 * (max_ctx + cap_swa) + 2304 * 4 + PADS;
    let block = 64 * (max_ctx + cap_swa) + 2304 * 4 * NT + 64 * 256;
    step.max(block).div_ceil(MIB) * MIB
}


const F32: i32 = 0;
const F16: i32 = 1;
const I32: i32 = 26;
pub(crate) const BF16: i32 = 30;



fn kv_bucket(n: i64, max: i64) -> i64 {
    ((n + 63) & !63).min(max)
}

/// Device-scalar exact n_kv attention is the default decode path.  The
/// unfused rel-bias fallback and the pow2 attention dump keep the old shapes.
fn dyn_nkv_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("INKWELL_NO_DYN_NKV").is_none()
        && std::env::var_os("INKWELL_NO_RELGATHER").is_none()
        && std::env::var_os("INKWELL_ATTN_DUMP_DIR").is_none())
}

/// `(no_split, split_min, chunk_override)`, mirroring the CUDA dispatcher.
fn attn_split_cfg() -> (bool, i64, i64) {
    static CFG: std::sync::OnceLock<(bool, i64, i64)> = std::sync::OnceLock::new();
    *CFG.get_or_init(|| {
        let no_split = std::env::var_os("INKWELL_NO_ATTNSPLIT").is_some();
        let split_min = std::env::var("INKWELL_ATTNSPLIT_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(320);
        let mut chunk = std::env::var("INKWELL_ATTNSPLIT_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        if chunk != 0 && chunk < 32 { chunk = 32; }
        (no_split, split_min, chunk)
    })
}

/// Kernel-topology regime for the padded length master would have used.  Using
/// the padded length here (rather than raw n_kv) preserves master's exact kernel
/// choice at pos=256 while the dynamic kernels still skip padded work on device.
fn attn_regime_for_pad(n_kv_pad: i64) -> u8 {
    let (no_split, split_min, chunk_override) = attn_split_cfg();
    if no_split || n_kv_pad < split_min { return 0; }
    if chunk_override == 0 && n_kv_pad > 16384 { 2 } else { 1 }
}

fn attn_chunk_len(regime: u8) -> i32 {
    let (_, _, chunk_override) = attn_split_cfg();
    let v = if chunk_override != 0 { chunk_override } else if regime == 2 { 256 } else { 32 };
    i32::try_from(v).expect("attention chunk length fits i32")
}



/// per-layer weight handles resolved by name
#[derive(Debug, Default)]
struct L {
    attn_norm: Option<Ptr>, attn_q_inp_norm: Option<Ptr>, attn_k_inp_norm: Option<Ptr>, attn_v_inp_norm: Option<Ptr>,
    attn_res_query: Option<Ptr>, ffn_res_query: Option<Ptr>,
    wq: Option<Ptr>, wk: Option<Ptr>, wv: Option<Ptr>, wo: Option<Ptr>,
    attn_rel: Option<Ptr>, attn_rel_bias_pad: Option<Ptr>, attn_rel_clip: Option<Ptr>, attn_q_clip: Option<Ptr>,
    attn_sink_proj: Option<Ptr>, wqkv_gate: Option<Ptr>,
    // concat of same-type {q,gate,rel} projections sharing inputs[0]
    proj0_cat: Option<Ptr>, proj0_off: [i64; 3],
    attn_k_conv: Option<Ptr>, attn_v_conv: Option<Ptr>, attn_post_conv: Option<Ptr>, ffn_post_conv: Option<Ptr>,
    attn_k_conv_proj: Option<Ptr>, attn_v_conv_proj: Option<Ptr>,
    ffn_norm: Option<Ptr>, ffn_gate_inp: Option<Ptr>, ffn_exp_probs_b: Option<Ptr>,
    gate_up_scale: Option<Ptr>, down_scale: Option<Ptr>,
    moe: Option<usize>,
    /// EXL3 weight descriptor index per short name (REXL3 only)
    exl3: HashMap<&'static str, usize>,
    /// EXL3 MoE binding index (REXL3 only)
    moe_exl3: Option<usize>,
    msg_query: Option<Ptr>, ctrl_down: [Option<Ptr>; 4], ctrl_gain: [Option<Ptr>; 4], ctrl_forget: [Option<Ptr>; 4],
    /// concat of same-type {ctrl_gain, ctrl_forget} (shared input) -> 1 GEMV + slices
    ctrl_gf_cat: [Option<Ptr>; 4], ctrl_gf_off: [[i64; 2]; 4],
}

/// Reusable host staging buffers for the input-upload paths.
///
/// One allocation per buffer, grown on first use and kept for the life of the
/// runner: `read_argmax` used to allocate a `n_embd` row per token and
/// `step_block` a fresh `Vec` per input tensor (~36 per 8-token block).
#[derive(Debug, Default)]
struct HostScratch {
    /// one `n_embd`-wide f32 row: a dequantized embedding row, or the hidden
    /// state handed to the own lm_head
    host_row: Vec<f32>,
    /// `step_block` rel-pos of one token (`n_kv` entries)
    rel_pos: Vec<i32>,
    /// `step_block` mask of one token (`n_kv + 1` entries)
    mask: Vec<f32>,
    /// `step_block` tau values (`NT`)
    tau: Vec<f32>,
    /// `step_block` dequantized embedding rows (`NT * n_embd`)
    embd_rows: Vec<f32>,
}

/// Grow `v` to at least `n` elements and hand back exactly the first `n`.
///
/// The fills overwrite every element, so the allocation is only ever grown:
/// shrinking would make the next wider fill zero the tail again, and
/// `step_block` alternates a sliding-window vector with a full-context one for
/// every token of the block.
fn slice_mut<T: Clone + Default>(v: &mut Vec<T>, n: usize) -> &mut [T] {
    if v.len() < n { v.resize(n, T::default()); }
    &mut v[..n]
}

impl HostScratch {
    /// The shared f32 row, grown to `n` on first use.
    fn row(&mut self, n: usize) -> &mut [f32] { slice_mut(&mut self.host_row, n) }
}

/// Everything the decode step needs.
#[derive(Debug)]
pub struct Runner {
    rt: Rt,
    sched: Ptr,
    /// (sched, cpu backend) for pinning expert-chain ops to CPU
    sched_cpu: Option<(Ptr, Ptr)>,
    /// pooled userdata for fused conv-step custom ops (stable addresses)
    conv_args: std::cell::UnsafeCell<Vec<Box<ConvStepArgs>>>,
    conv_arg_idx: std::cell::Cell<usize>,
    /// userdata of the live step graph's custom ops; cleared on every rebuild
    userdata: UserDataArena,
    /// persistent ggml context (graph nodes), reset per step
    cur_ctx: Ptr,
    /// per-step cache of mix()'s block-stack prefix concat. The key is the
    /// exact list of block pointers, not a hash: a collision would silently
    /// reuse another stack's concat.
    mix_prefix: std::cell::UnsafeCell<Option<(Vec<usize>, Ptr)>>,
    dump_list: std::cell::UnsafeCell<Vec<(String, Ptr)>>,
    /// persistent device buffer for step inputs (ids/pos/onehot/sink)
    in_buf: Option<Buf>,
    /// bytes allocated for `in_buf`; sized from `max_ctx` so `step` and
    /// `step_block` share one buffer large enough for either layout.
    in_buf_bytes: usize,
    #[expect(dead_code)]
    dev_buf: Buf,
    /// pinned+mapped expert weight copies (zero-copy GEMV over PCIe)
    #[expect(dead_code, reason = "owns the pinned expert/embedding copies that kernels read over PCIe")]
    pinned: Vec<inkwell_cuda::PinnedBuf>,
    /// VRAM-resident expert weight blobs (REXL3)
    #[expect(dead_code, reason = "owns the VRAM expert blobs the MoE descriptors point at")]
    expert_dev: Vec<inkwell_cuda::DevBuf>,
    /// per-layer MoE weight bindings consumed by the custom op
    moe_args: Vec<Box<crate::moe::MoeArgs>>,
    /// EXL3 weight descriptors (device-resident trellis+suh+svh)
    exl3_w: Vec<Box<Exl3W>>,
    /// 8-token variants sharing `exl3_w` weights (spec-decode verify)
    exl3_blk: Vec<Box<Exl3Blk>>,
    /// EXL3 MoE bindings per visit
    moe_args_exl3: Vec<Box<crate::moe::MoeArgsExl3>>,
    /// unembed as EXL3 (REXL3)
    output_exl3: Option<usize>,
    cfg: InklingConfig,
    layers: Vec<L>,
    // globals
    embd_src: (*const u8, i32, usize),
    /// rows of the embedding table `embd_src` points at (token-id bound).
    embd_rows: usize,
    /// Reused host staging buffers (see [`HostScratch`]): the embedding row,
    /// and the `step_block` rel_pos/mask/tau/embedding payloads. Reusing them
    /// removes every per-token and per-block payload allocation.
    host_scratch: std::cell::RefCell<HostScratch>,
    embd_dev: *mut std::ffi::c_void, embd_row: Ptr, tok_norm: Ptr, output: Ptr, output_norm: Ptr, output_res_query: Ptr,
    /// packed middle-cycle msg queries [n_embd, 48] (zero-copy per-layer views)
    msg_query_packed: Ptr,
    // own lm_head path: device ptr to output.weight + work buffers (Some iff type==IQ4_XS)
    out_head: Option<(inkwell_cuda::DevBuf, inkwell_cuda::DevBuf, inkwell_cuda::DevBuf)>,
    // per-visit KV arenas + conv states (visit → tensors)
    k_arena: Vec<Ptr>, v_arena: Vec<Ptr>, conv_state: Vec<Ptr>,
    /// quantized KV cache state (opt-in `INKWELL_KV`)
    kvq: Option<KvQ>,
    /// per-position conv snapshots for spec rollback: [slot][NT][3*n_sconv].
    conv_snap: Vec<inkwell_cuda::DevBuf>,
    /// DSpark ctx taps captured by step_block: [NT][4][n_embd] f32
    /// (visits {5,23,41} inputs + final-norm output).
    block_feats: Option<inkwell_cuda::DevBuf>,
    /// boxed `*mut c_void` dsts for feat_tap ops; cleared per `step_block`.
    feat_ud: std::cell::RefCell<Vec<Box<*mut std::ffi::c_void>>>,
    /// tap-op tensors to expand into the `step_block` graph.
    feat_ops: std::cell::RefCell<Vec<Ptr>>,
    max_ctx: i64,
    swa: i64,
    swa_oracle: bool,
    swa_legacy_min: bool,
    visits: Vec<(usize /*layer*/, usize /*slot*/)>,
    /// device ptrs of the `mask_full`/`mask_swa` inputs already zeroed for the
    /// `direct_relbias` fast path (see [`RelbiasMaskKey`]; all-zero = nothing).
    relbias_zeroed: std::cell::Cell<RelbiasMaskKey>,
    /// built step graph kept alive across tokens while padded n_kv shapes are
    /// stable (rebuild on each 64-token boundary). `None` after `step_block`.
    step_gcache: Option<StepCache>,
    /// pinned/device side buffers for the `step_id` decode path
    sid: Option<SidBufs>,
}

/// Live objects of a built step graph: the cgraph + its input tensors (via
/// `step`). Device addresses never change (inputs sit in `in_buf`,
/// intermediates in the sched's allocated splits, which are not reset while
/// this is alive).
#[derive(Copy, Clone, Debug)]
struct StepCache {
    step: Step,
    graph: Ptr,
    /// final tensor read back for logits (`cur` at graph end)
    out: Ptr,
    /// normalised hidden state entering the output head
    head_in: Ptr,
    /// device offsets of the input tensors inside `in_buf` + span bytes
    /// (indices 9/10 are the dynamic n_kv scalars when enabled)
    in_offs: [usize; 11],
    in_span: usize,
    /// embedding row offset inside the packed input span (`usize::MAX` when unpacked)
    embd_off: usize,
    /// packed input bytes the pipelined device-resolver path copies, or
    /// `None` when the input block has no packed span (`INKWELL_NO_ONEH2D`)
    input_copy_len: Option<usize>,
    /// whether the cached graph output includes the lm_head logits
    has_head: bool,
}


impl Drop for Runner {
    /// Release the two ggml objects the runner owns directly. `Rt` frees the
    /// CUDA backend and the weight context on its own drop; the per-step graph
    /// context and the CPU backend used for `-ncmoe` pinning had no owner and
    /// leaked one context + one backend per loaded model.
    fn drop(&mut self) {
        unsafe {
            if !self.cur_ctx.is_null() {
                inkwell_ggml::ink_ctx_free(self.cur_ctx.0);
                self.cur_ctx = Ptr(std::ptr::null_mut());
            }
            if let Some((_, cpu)) = self.sched_cpu.take() {
                inkwell_ggml::ink_backend_free(cpu.0);
            }
        }
    }
}

// ============ forward ============


impl Runner {
    /// Reject batch positions that would index outside the allocated KV arenas.
    fn check_ctx_span(&self, pos: i64, n: i64, what: &str) {
        let end = pos.checked_add(n).expect("context position overflow");
        assert!(pos >= 0 && n >= 0 && end <= self.max_ctx,
            "{what} positions [{pos}, {end}) exceed max_ctx {}; encode/decode must stop at the configured context cap",
            self.max_ctx);
    }

    /// layer helpers
    fn is_swa_layer(&self, il: usize) -> bool { !self.cfg.is_conv_layer(il as u32) }

    /// This runner's sliding-window geometry (see [`RelGeo`]).
    fn rel_geo(&self) -> RelGeo {
        RelGeo {
            swa: self.swa,
            rel_extent: i64::from(self.cfg.rel_extent),
            swa_oracle: self.swa_oracle,
            swa_legacy_min: self.swa_legacy_min,
        }
    }

    fn swa_capacity(&self) -> i64 { if self.swa_oracle { self.max_ctx } else { self.swa } }

    fn swa_positions(&self, n: i64) -> i64 { self.rel_geo().swa_positions(n) }

    fn swa_kv_idx(&self, pos: i64) -> i64 { self.rel_geo().swa_kv_idx(pos) }

    /// Fill one visit's rel-pos vector (see [`fill_rel_pos_into`]).
    fn fill_rel_pos(&self, dst: &mut [i32], is_swa: bool, pos: i64, raw: i64) {
        fill_rel_pos_into(dst, self.rel_geo(), is_swa, pos, raw);
    }

    /// Fill one visit's attention mask (see [`fill_mask_into`]).
    fn fill_mask(&self, dst: &mut [f32], is_swa: bool, pos: i64, raw: i64) {
        fill_mask_into(dst, self.rel_geo(), is_swa, pos, raw);
    }

    fn swa_wrap_hazard(&self, pos: i64, n: i64) -> bool {
        // Once the ring is full, every later write evicts a row near the edge of
        // every earlier token's window in the same batch.
        !self.swa_oracle && !self.swa_legacy_min && n > 1 && pos + n - 1 >= self.swa
    }

    /// GEMV dispatch: EXL3 descriptor or ggml mmq.
    fn proj(&self, c: Ptr, l: &L, key: &'static str, w: Option<Ptr>, x: Ptr) -> Ptr {
        match l.exl3.get(key) {
            Some(&i) => {
                let e = &*self.exl3_w[i];
                custom(c, [e.n as i64, 1, 1, 1], &[x],
                    exl3_cb_addr(), (e as *const Exl3W).cast_mut().cast())
            }
            None => t::mmq(c, w.expect(key), x),
        }
    }

    fn norm(&self, x: Ptr, w: Ptr) -> Ptr {
        let c = self.cur_ctx;
        t::mul(c, t::rms_norm(c, x, 1e-6), w)
    }

    /// Three independent attention RMS norms in one kernel, bit-identical to
    /// ggml's fused rms_norm+mul for one 2304-wide token row.
    fn norm3(&self, xs: [Ptr; 3], ws: [Ptr; 3]) -> Option<[Ptr; 3]> {
        let c = self.cur_ctx;
        let n = self.cfg.n_embd as i64;
        if n != 2304 || env_flag!(NO_RMS3, "INKWELL_NO_RMS3") { return None; }
        let ok = xs.iter().chain(ws.iter()).all(|x| unsafe {
            inkwell_ggml::ink_is_contiguous(x.0) != 0
                && inkwell_ggml::ink_tensor_type(x.0) == F32
                && inkwell_ggml::ink_tensor_ne(x.0, 0) == n
        }) && xs.iter().all(|x| t::ne(*x, 1) == 1);
        if !ok { return None; }
        let out = custom(c, [n, 3, 1, 1], &[xs[0], xs[1], xs[2], ws[0], ws[1], ws[2]],
            rmsnorm3_cb as *const () as usize, std::ptr::null_mut());
        let stride = t::nb(out, 1);
        Some([
            t::view2(c, out, n, 1, stride, 0),
            t::view2(c, out, n, 1, stride, stride),
            t::view2(c, out, n, 1, stride, 2 * stride),
        ])
    }

}

impl Runner {
    /// Keep a custom-op argument struct alive for the current graph: the
    /// graph references it by raw pointer and it is freed by
    /// `userdata.clear()` on the next rebuild.
    fn keep<T: 'static>(&self, v: T) -> *mut T {
        self.userdata.keep(v)
    }

    fn clip(&self, x: Ptr, scale: Option<Ptr>, thr: f32) -> Ptr {
        let c = self.cur_ctx;
        if !env_flag!(NO_CLIPFUSE, "INKWELL_NO_CLIPFUSE") {
            let a = self.keep(ClipL2Args { thr, has_w: scale.is_some() as i32 });
            // the weight is optional: keep the pair contiguous either way
            let mut args = [x, x];
            let n = scale.map_or(1, |s| { args[1] = s; 2 });
            let (d, h, nt) = (t::ne(x, 0), t::ne(x, 1), t::ne(x, 2));
            return custom(c, [d, h, nt, 1], &args[..n], clip_l2_cb as *const () as usize, a.cast());
        }
        let mut cur = x;
        if let Some(s) = scale { cur = t::mul(c, cur, s); }
        let norm = t::scale_bias(c, t::sqrt(c, t::sum_rows(c, t::sqr(c, cur))), 1.0, 1e-6);
        let factor = t::div(c, t::fill(c, norm, thr), norm);
        t::mul(c, cur, t::clamp(c, factor, 0.0, 1.0))
    }

    /// attention over depth stack: mix(blocks, cur, query)
    fn mix(&self, blocks: &[Ptr], cur: Ptr, query: Ptr) -> Ptr {
        let c = self.cur_ctx;
        let n_embd = self.cfg.n_embd as i64;
        let q_cols = t::ne(query, 1);
        let n_rows = blocks.len() as i64 + 1;
        let zero_cat = !env_flag!(NO_MIX_ZEROCAT, "INKWELL_NO_MIX_ZEROCAT")
            && !env_flag!(NO_MIXFUSE_A, "INKWELL_NO_MIXFUSE")
            && n_embd == 2304 && n_rows <= 9 && q_cols <= 8
            && unsafe { inkwell_ggml::ink_is_contiguous(cur.0) != 0 }
            && unsafe { inkwell_ggml::ink_is_contiguous(query.0) != 0 }
            && blocks.iter().all(|b| unsafe { inkwell_ggml::ink_is_contiguous(b.0) != 0 });
        if zero_cat {
            // args are [b_n..b_1, cur, query]; the newest blocks fill the stack
            // buffer first and the tail (cur, query) is always present.
            let mut margs = [cur; MAX_CUSTOM_ARGS];
            let mut n = 0;
            for b in blocks.iter().rev().take(MAX_CUSTOM_ARGS - 2) { margs[n] = *b; n += 1; }
            margs[n] = cur; n += 1;
            margs[n] = query; n += 1;
            let ud = self.keep(MixPtrsArgs {
                embd: n_embd as i32, rows: n_rows as i32, qcols: q_cols as i32,
                scale: 1.0 / (n_embd as f32).sqrt() });
            return custom(c, [n_embd, q_cols, 1, 1], &margs[..n],
                mix_ptrs_cb as *const () as usize, ud.cast());
        }
        // same block stack is re-mixed ~4x per visit (res/ffn/msg/output):
        // cache the [b_n..b_1] prefix so only one concat adds `cur` per call
        let cached = unsafe { &*self.mix_prefix.get() }.as_ref()
            .is_some_and(|(k, _)| k.len() == blocks.len()
                && k.iter().zip(blocks.iter()).all(|(a, b)| *a == b.0 as usize));
        let prefix = if cached {
            unsafe { (*self.mix_prefix.get()).as_ref().expect("mix prefix").1 }
        } else {
            let mut p = t::reshape3(c, if blocks.is_empty() { cur } else { blocks[0] }, n_embd, 1, 1);
            for b in &blocks[1..] {
                p = t::concat(c, t::reshape3(c, *b, n_embd, 1, 1), p, 1);
            }
            let key: Vec<usize> = blocks.iter().map(|b| b.0 as usize).collect();
            unsafe { *self.mix_prefix.get() = Some((key, p)) };
            p
        };
        let states = if blocks.is_empty() { prefix } else { t::concat(c, prefix, t::reshape3(c, cur, n_embd, 1, 1), 1) };
        let n_rows = t::ne(states, 1);
        let wide_ok = n_rows <= 8 && q_cols <= 64 && !env_flag!(NO_MIX_V2_A, "INKWELL_NO_MIX_V2");
        if ((n_rows <= 64 && q_cols <= 8) || wide_ok) && !env_flag!(NO_MIXFUSE_B, "INKWELL_NO_MIXFUSE") {
            let ud = self.keep(MixArgs {
                embd: n_embd as i32, rows: n_rows as i32, qcols: q_cols as i32,
                scale: 1.0 / (n_embd as f32).sqrt() });
            custom(c, [n_embd, q_cols, 1, 1], &[states, query],
                mix_cb as *const () as usize, ud.cast())
        } else {
            let states = t::rms_norm(c, states, 1e-6);
            let n_rows = t::ne(query, 1);
            let queries = t::repeat(c, query, t::new(c, F32, &[n_embd, n_rows, 1]));
            let scores = t::soft_max(c, t::mmq(c, states, queries), Ptr(std::ptr::null_mut()), 1.0 / (n_embd as f32).sqrt(), 0.0);
            t::mmq(c, t::cont(c, t::transpose(c, states)), scores)
        }
    }

    /// conv state: x rows [4, ch] = [past(3), cur]; shift-store last 3 into region.
    /// `region` = channel offset inside the per-visit conv state [3, n_sconv].
    /// pin a tensor (and its producer ops) to the CPU backend, like
    /// upstream's offload of host-resident expert matmuls (-ncmoe)
    fn set_cpu(&self, t0: Ptr) {
        if let Some((sched, cpu)) = self.sched_cpu {
            unsafe { inkwell_ggml::ink_sched_set_tensor_backend(sched.0, t0.0, cpu.0) };
        }
    }

    /// Pooled userdata for the fused conv-step op: `(ch, pool idx, arg)`.
    ///
    /// `step_block` visits conv sites in a different order than `step()`, so
    /// every call rebinds its arena slot: a pooled `ConvStepArgs` never keeps
    /// another site's fields.
    fn conv_args(&self, x_in: Ptr, dynamic: Option<Ptr>, slot: usize, region_off: i64, snap: *mut f32)
        -> (i64, usize, *const ConvStepArgs) {
        const N_CONV: i64 = 4;
        let ch = t::ne(x_in, 0); // x_in: [ch, 1]
        let n_heads = dynamic.map_or(0, |d| t::ne(d, 0) / N_CONV) as i32;
        let scale = 1.0 / ((if dynamic.is_some() { 2.0 } else { 1.0 }) * N_CONV as f32 + 1.0).sqrt();
        let idx = self.conv_arg_idx.get();
        let pool = unsafe { &mut *self.conv_args.get() };
        let fresh = ConvStepArgs {
            state: unsafe { inkwell_ggml::ink_tensor_data(self.conv_state[slot].0) }.cast(),
            region_off: region_off as i32,
            ch: ch as i32,
            n_heads,
            scale,
            snap,
        };
        if idx >= pool.len() {
            pool.push(Box::new(fresh));
        } else {
            *pool[idx] = fresh;
        }
        let arg = &*pool[idx];
        self.conv_arg_idx.set(idx + 1);
        (ch, idx, arg as *const ConvStepArgs)
    }

    /// `dynamic` = per-head taps tensor (conv-gated layers).
    fn convolve(&self, x_in: Ptr, w: Ptr, dynamic: Option<Ptr>, slot: usize, region_off: i64, snap: *mut f32) -> Ptr {
        let c = self.cur_ctx;
        let (ch, idx, arg) = self.conv_args(x_in, dynamic, slot, region_off, snap);
        if env_flag!(VDBG_CONV, "INKWELL_VDBG") {
            eprintln!("convdbg idx={idx} slot={slot} roff={region_off} ch={ch} nh={} state={:?}",
                unsafe { (*arg).n_heads }, unsafe { (*arg).state });
        }
        // the per-head tap tensor is optional, so the third slot is only used
        // when it is present
        let mut args = [x_in, w, x_in];
        let n = dynamic.map_or(2, |d| { args[2] = d; 3 });
        custom(c, [ch, 1, 1, 1], &args[..n],
            conv_step_cb as *const () as usize, arg.cast_mut().cast())
    }

    fn convolve_add(&self, x_in: Ptr, w: Ptr, dynamic: Option<Ptr>, slot: usize, region_off: i64, snap: *mut f32, residual: Ptr) -> Ptr {
        let c = self.cur_ctx;
        let contiguous = unsafe { inkwell_ggml::ink_is_contiguous(x_in.0) != 0 }
            && unsafe { inkwell_ggml::ink_is_contiguous(residual.0) != 0 };
        if contiguous && !env_flag!(NO_CONV_ADD, "INKWELL_NO_CONV_ADD") {
            let (ch, _idx, arg) = self.conv_args(x_in, dynamic, slot, region_off, snap);
            // [x_in, w, dynamic?, residual]: the residual always takes the last slot
            let mut args = [x_in, w, x_in, residual];
            let n = dynamic.map_or(3, |d| { args[2] = d; 4 });
            return custom(c, [ch, 1, 1, 1], &args[..n],
                conv_step_add_cb as *const () as usize, arg.cast_mut().cast());
        }
        t::add(c, residual, self.convolve(x_in, w, dynamic, slot, region_off, snap))
    }

    fn kvq_append_op(&self, c: Ptr, k: Ptr, v: Ptr, pos: Ptr, slot: usize) -> Ptr {
        let pass = self.kvq.as_ref().expect("kvq").passes[slot].as_ref().expect("kvq slot");
        custom(c, [1, 1, 1, 1], &[k, v, pos], kvq_append_cb as *const () as usize,
            (&pass.desc as *const inkwell_cuda::KvQSlot).cast_mut().cast())
    }

    #[expect(clippy::too_many_arguments)]
    fn kvq_attn_op(&self, c: Ptr, q3: Ptr, kq_b: Ptr, kq_mask: Ptr, pos: Ptr, nkv: Ptr, dep: Ptr, slot: usize, hd: i64, nh: i64, chunk_len: i32, mask_zero: i32, key_cap: i32, bias_mode: i32) -> Ptr {
        let pass = self.kvq.as_ref().expect("kvq").passes[slot].as_ref().expect("kvq slot");
        let ud = self.keep(KvQAttnArgs { desc: &pass.desc, chunk_len, mask_zero, key_cap, bias_mode,
            swa: self.swa as i32, rel_extent: self.cfg.rel_extent as i32 });
        custom(c, [hd * nh, 1, 1, 1], &[q3, kq_b, kq_mask, pos, nkv, dep],
            kvq_attn_cb as *const () as usize, ud.cast())
    }

    /// device ptr into `conv_snap[slot]` for verify position `j`.
    fn snap_ptr(&self, slot: usize, j: usize) -> *mut f32 {
        if self.conv_snap.len() <= slot { return std::ptr::null_mut(); }
        let n = (t::ne(self.conv_state[slot], 0) * t::ne(self.conv_state[slot], 1)) as usize;
        unsafe { self.conv_snap[slot].dev_ptr().cast::<f32>().add(j * n) }
    }

    /// Spec partial-accept: rewind conv state to after verify input index
    /// `emitted - 1` (`snap` copies written during `step_block`). No-op on
    /// full acceptance.
    pub fn rollback_conv(&self, emitted: usize) {
        if emitted == 0 || emitted >= NT { return; }
        let m = emitted - 1;
        for (s, snap) in self.conv_state.iter().zip(self.conv_snap.iter()) {
            let n = (t::ne(*s, 0) * t::ne(*s, 1)) as usize * 4;
            unsafe {
                inkwell_cuda::memcpy_d2d_async(
                    inkwell_ggml::ink_tensor_data(s.0),
                    snap.dev_ptr().cast::<u8>().add(m * n).cast(), n);
            }
        }
    }

    /// DSpark ctx tap: copy `cur` [n_embd, NT] into `block_feats` tap slab
    /// (layout [4][NT][n_embd]) when `vi` is a tap visit.
    fn feat_tap(&self, c: &Ptr, vi: usize, cur: Ptr) {
        let slab = match vi { 5 | 23 | 41 => (vi - 5) / 18, 48 => 3, _ => return };
        let fb = self.block_feats.as_ref().expect("block_feats");
        let slab_bytes = NT * self.cfg.n_embd as usize * 4;
        let d = unsafe { fb.dev_ptr().cast::<u8>().add(slab * slab_bytes) };
        let arg: Box<*mut std::ffi::c_void> = Box::new(d.cast());
        let ud = (&*arg as *const *mut std::ffi::c_void).cast_mut().cast::<std::ffi::c_void>();
        self.feat_ud.borrow_mut().push(arg);
        let op = custom(*c, [1, 1, 1, 1], &[t::cont(*c, cur)],
            feat_copy_cb as *const () as usize, ud.cast());
        self.feat_ops.borrow_mut().push(op);
    }

    /// The target unembed EXL3 desc `(trel, suh, svh, k, n, ka, halfk,
    /// scratch)` — borrowed device pointers for the DSpark drafter.
    #[must_use]
    pub fn unembed_desc(&self) -> Option<(*const std::ffi::c_void, *const std::ffi::c_void,
            *const std::ffi::c_void, usize, usize, usize, bool, *mut f32)> {
        self.output_exl3.map(|i| {
            let w = &*self.exl3_w[i];
            (w.trel.dev_ptr().cast_const(), w.suh.dev_ptr().cast_const(), w.svh.dev_ptr().cast_const(),
                w.k, w.n, w.ka, w.halfk, w.scratch.dev_ptr().cast())
        })
    }

    /// device ptr to the `[4][NT][n_embd]` tap slabs written by the last
    /// `step_block` (visits {5,23,41} + final norm).
    #[must_use]
    pub fn block_feats_ptr(&self) -> *const f32 {
        match self.block_feats.as_ref() {
            Some(b) => b.dev_ptr().cast(),
            None => std::ptr::null(),
        }
    }

    /// Batch the three attention controllers into one custom op when their
    /// BF16 concatenated gain/forget layout exactly matches gf_apply.
    fn control_triad(&self, inputs: [Ptr; 3], msgs: [Ptr; 3], l: &L) -> Option<[Ptr; 3]> {
        if env_flag!(NO_CTRLBATCH, "INKWELL_NO_CTRLBATCH") { return None; }
        let c = self.cur_ctx;
        let n = t::ne(inputs[0], 0);
        if n != 2304 { return None; }
        let mut down = [std::ptr::null(); 3];
        let mut gf = [std::ptr::null(); 3];
        let mut fo = 0i32;
        for j in 0..3 {
            let (dn, cat) = (l.ctrl_down[j]?, l.ctrl_gf_cat[j]?);
            let [go, foj] = l.ctrl_gf_off[j];
            unsafe {
                if inkwell_ggml::ink_tensor_type(dn.0) != BF16
                    || inkwell_ggml::ink_tensor_type(cat.0) != BF16
                    || inkwell_ggml::ink_tensor_ne(dn.0, 0) != 2 * n
                    || inkwell_ggml::ink_tensor_ne(dn.0, 1) != 64
                    || inkwell_ggml::ink_tensor_ne(cat.0, 0) != 64
                    || go != 0 || foj != n || inkwell_ggml::ink_tensor_ne(cat.0, 1) - foj != n {
                    return None;
                }
                down[j] = inkwell_ggml::ink_tensor_data(dn.0);
                gf[j] = inkwell_ggml::ink_tensor_data(cat.0);
            }
            fo = foj as i32;
        }
        let ud = self.keep(CtrlTriadArgs { down, gf, fo });
        let out = custom(c, [n, 3, 1, 1],
            &[inputs[0], msgs[0], inputs[1], msgs[1], inputs[2], msgs[2]],
            ctrl_triad_cb as *const () as usize, ud.cast());
        let stride = t::nb(out, 1);
        Some([
            t::view2(c, out, n, 1, stride, 0),
            t::view2(c, out, n, 1, stride, stride),
            t::view2(c, out, n, 1, stride, 2 * stride),
        ])
    }

    /// loop control gate: (1-forget)*cur + gain*msg
    fn control(&self, cur: Ptr, msg: Ptr, l: &L, ctrl: usize) -> Ptr {
        let c = self.cur_ctx;
        // glue fusion (INKWELL_NO_CTRLFUSE=1 restores the unfused chain):
        // rms2cat packs the two rms_norms + concat into one kernel, and
        // ctrl_apply does tanh x2 + the (1-forget)*cur + gain*msg tail.
        let fuse = !env_flag!(NO_CTRLFUSE, "INKWELL_NO_CTRLFUSE");
        let n = t::ne(cur, 0);
        let ntok = t::ne(cur, 1);
        if ntok > 1 {
            // The fused control kernels are single-token. Preserve their exact
            // serial numerics in NT batches by applying them per token.
            let mut xs = Vec::with_capacity(ntok as usize);
            for j in 0..ntok {
                let cj = t::cont(c, self.tokslice(c, cur, n, j));
                let mj = t::cont(c, self.tokslice(c, msg, n, j));
                xs.push(self.control(cj, mj, l, ctrl));
            }
            let mut acc = t::reshape3(c, xs[0], n, 1, 1);
            for x in &xs[1..] {
                acc = t::concat(c, acc, t::reshape3(c, *x, n, 1, 1), 1);
            }
            return t::reshape2(c, acc, n, ntok);
        }
        let dn = l.ctrl_down[ctrl].expect("ctrl_down");
        // rms2down fuses rms2cat + the down GEMV (INKWELL_NO_RMSDOWN=1
        // restores the pair). Bit-identical to it.
        let gate = if fuse && n == 2304 && !env_flag!(NO_RMSDOWN, "INKWELL_NO_RMSDOWN") {
            custom(c, [t::ne(dn, 1), 1, 1, 1], &[cur, msg, dn],
                rms2down_cb as *const () as usize, std::ptr::null_mut())
        } else {
            let gate = if fuse && n % 4 == 0 && n / 4 <= 1024 {
                custom(c, [2 * n, 1, 1, 1], &[cur, msg],
                    rms2cat_cb as *const () as usize, std::ptr::null_mut())
            } else {
                t::concat(c, t::rms_norm(c, cur, 1e-6), t::rms_norm(c, msg, 1e-6), 0)
            };
            t::mmq(c, dn, gate)
        };
        let (gain, forget);
        if let Some(cat) = l.ctrl_gf_cat[ctrl] {
            let [go, fo] = l.ctrl_gf_off[ctrl];
            let ok = fuse && n % 4 == 0 && n / 4 <= 1024 && go == 0 && fo == n && t::ne(cat, 1) - fo == n;
            // gf_apply fuses the g3 GEMV + apply tail (INKWELL_NO_GFAPPLY=1
            // restores the mmq + ctrl_apply chain). Bit-identical to it.
            if ok && !env_flag!(NO_GFAPPLY, "INKWELL_NO_GFAPPLY") {
                return custom(c, [n, 1, 1, 1], &[cat, gate, cur, msg],
                    gf_apply_cb as *const () as usize, fo as usize as *mut std::ffi::c_void);
            }
            let g3 = t::mmq(c, cat, gate);
            // fused kernel reads gain = g3[0..n), forget = g3[fo..fo+n):
            // only valid for that exact layout. ng travels in the userdata
            // pointer value (no per-build allocation).
            if ok {
                return custom(c, [n, 1, 1, 1], &[g3, cur, msg],
                    ctrl_apply_cb as *const () as usize, fo as usize as *mut std::ffi::c_void);
            }
            gain = t::tanh(c, t::view1(c, g3, fo - go, go * 4));
            forget = t::tanh(c, t::view1(c, g3, t::ne(cat, 1) - fo, fo * 4));
        } else {
            gain = t::tanh(c, t::mmq(c, l.ctrl_gain[ctrl].expect("ctrl_gain"), gate));
            forget = t::tanh(c, t::mmq(c, l.ctrl_forget[ctrl].expect("ctrl_forget"), gate));
        }
        t::add(c, t::sub(c, cur, t::mul(c, forget, cur)), t::mul(c, gain, msg))
    }

    /// one layer; returns (new cur, attn_out push or add). messages present on loop passes>0.
    #[expect(clippy::too_many_arguments)]
    fn layer(&self, il: usize, ip: usize, slot: usize, pass: usize, cur: Ptr, blocks: &mut Vec<Ptr>,
             messages: Option<Ptr>, l: &L, step: &Step) -> Ptr {
        let c = self.cur_ctx;
        let is_swa = self.is_swa_layer(il);
        let (n_embd, hd, nh, hkv, n_rel) =
            (self.cfg.n_embd as i64, i64::from(self.cfg.head_dim),
             i64::from(self.cfg.n_head), i64::from(self.cfg.n_head_kv), self.cfg.n_rel as i64);
        let inp_sa = cur;

        // attention inputs
        let mut inputs = [cur, cur, cur];
        if let Some(rq) = l.attn_res_query {
            let mixed = self.mix(blocks, cur, rq);
            for (j, inp) in inputs.iter_mut().enumerate() {
                *inp = t::view2(c, mixed, n_embd, 1, t::nb(mixed, 2), (if is_swa { 0 } else { j as i64 }) * t::nb(mixed, 1));
            }
        }
        if let Some(msgs) = messages {
            let ms = [
                t::view2(c, msgs, n_embd, 1, t::nb(msgs, 2), 0),
                t::view2(c, msgs, n_embd, 1, t::nb(msgs, 2), t::nb(msgs, 1)),
                t::view2(c, msgs, n_embd, 1, t::nb(msgs, 2), 2 * t::nb(msgs, 1)),
            ];
            if let Some(batched) = self.control_triad(inputs, ms, l) {
                inputs = batched;
            } else {
                for (j, inp) in inputs.iter_mut().enumerate() {
                    *inp = self.control(*inp, ms[j], l, j);
                }
            }
        }
        if il == 0 && dump_enabled() {
            let nw = l.attn_norm.expect("attn_norm");
            let mut nv = vec![0f32; 8];
            unsafe { t::get(nw, nv.as_mut_ptr().cast(), 0, 32) };
            eprintln!("DBG attn_norm_w first8={nv:?} n0={}", t::ne(nw, 0));
        }
        if is_swa && messages.is_some() {
            let w = l.attn_norm.expect("attn_norm");
            if let Some(batched) = self.norm3(inputs, [w, w, w]) {
                inputs = batched;
            } else {
                for inp in inputs.iter_mut() { *inp = self.norm(*inp, w); }
            }
        } else if is_swa {
            inputs[0] = self.norm(inputs[0], l.attn_norm.expect("attn_norm"));
            inputs[1] = inputs[0];
            inputs[2] = inputs[0];
        } else {
            let ws = [l.attn_q_inp_norm.expect("q_inp"), l.attn_k_inp_norm.expect("k_inp"), l.attn_v_inp_norm.expect("v_inp")];
            if let Some(batched) = self.norm3(inputs, ws) {
                inputs = batched;
            } else {
                inputs[0] = self.norm(inputs[0], ws[0]);
                inputs[1] = self.norm(inputs[1], ws[1]);
                inputs[2] = self.norm(inputs[2], ws[2]);
            }
        }

        // projections: on all-EXL3 layers fuse the 5 independent projections
        // (wq/gate/rel on inputs[0..2]) into one multi-stream custom op —
        // each ~100us gemv runs as a parallel branch of the captured graph.
        let mz_keys: [&'static str; 5] = ["wq", "gate", "rel", "wk", "wv"];
        let mz_ok = !env_flag!(NO_MZ, "INKWELL_NO_MZ")
            && mz_keys.iter().all(|k| l.exl3.contains_key(*k));
        let mut mz_nmax = 0i64;
        let (q, gate_lin, r_pre, wk_p, wv_p) = if mz_ok {
            let mut ws = [std::ptr::null::<Exl3W>(); 6];
            let mut n_max = 0i64;
            for (z, k) in mz_keys.iter().enumerate() {
                let e: &Exl3W = &*self.exl3_w[l.exl3[k]];
                ws[z] = e;
                n_max = n_max.max(e.n as i64);
            }
            mz_nmax = n_max;
            let a = self.keep(Exl3MzArgs { ws, xidx: [0, 0, 0, 1, 2, 0], nz: 5 });
            let out = custom(c, [n_max, 5, 1, 1], &[inputs[0], inputs[1], inputs[2]],
                exl3_mz_cb as *const () as usize, a.cast());
            let n = |k: &'static str| self.exl3_w[l.exl3[k]].n as i64;
            (
                t::view1(c, out, n("wq"), 0),
                t::view1(c, out, n("gate"), n_max * 4),
                t::view1(c, out, n("rel"), 2 * n_max * 4),
                t::view1(c, out, n("wk"), 3 * n_max * 4),
                t::view1(c, out, n("wv"), 4 * n_max * 4),
            )
        } else {
            let (q, gate_lin, r_pre) = if let Some(cat) = l.proj0_cat {
                let out = t::mmq(c, cat, inputs[0]);
                // ggml_view_1d offset is in BYTES in this fork — out is F32 (row idx * 4)
                let slice = |off: i64, n: i64, key: &'static str, w: Option<Ptr>| {
                    if off >= 0 { t::view1(c, out, n, off * 4) } else { self.proj(c, l, key, w, inputs[0]) }
                };
                (
                    slice(l.proj0_off[0], 3072, "wq", l.wq),
                    slice(l.proj0_off[1], 3072, "gate", l.wqkv_gate),
                    slice(l.proj0_off[2], 384, "rel", l.attn_rel),
                )
            } else {
                (
                    self.proj(c, l, "wq", l.wq, inputs[0]),
                    self.proj(c, l, "gate", l.wqkv_gate, inputs[0]),
                    self.proj(c, l, "rel", l.attn_rel, inputs[0]),
                )
            };
            (q, gate_lin, r_pre,
                self.proj(c, l, "wk", l.wk, inputs[1]),
                self.proj(c, l, "wv", l.wv, inputs[2]))
        };
        let mut kv_dyn_batch = false;
        let (k_dyn, v_dyn) = if is_swa {
            (None, None)
        } else {
            let (wk, wv) = (l.attn_k_conv_proj.expect("kcp"), l.attn_v_conv_proj.expect("vcp"));
            let batch = !env_flag!(NO_KVBATCH, "INKWELL_NO_KVBATCH") && unsafe {
                inkwell_ggml::ink_tensor_type(wk.0) == BF16 && inkwell_ggml::ink_tensor_type(wv.0) == BF16
                    && inkwell_ggml::ink_tensor_ne(wk.0, 0) == 2304 && inkwell_ggml::ink_tensor_ne(wk.0, 1) == 32
                    && inkwell_ggml::ink_tensor_ne(wv.0, 0) == 2304 && inkwell_ggml::ink_tensor_ne(wv.0, 1) == 32
            };
            if batch {
                kv_dyn_batch = true;
                let out = custom(c, [32, 2, 1, 1], &[wk, inputs[1], wv, inputs[2]],
                    kv_sconv_cb as *const () as usize, std::ptr::null_mut());
                let stride = t::nb(out, 1);
                (Some(t::view2(c, out, 32, 1, stride, 0)), Some(t::view2(c, out, 32, 1, stride, stride)))
            } else {
                (Some(t::mmq(c, wk, inputs[1])), Some(t::mmq(c, wv, inputs[2])))
            }
        };
        let gqa = (hd * hkv) as i64;
        let use_kvq = self.kvq.as_ref().is_some_and(|q| q.active(slot));
        let n_kv = if step.dyn_nkv {
            if is_swa { step.cap_swa } else { step.cap_full }
        } else if is_swa {
            step.n_kv_swa_pad
        } else {
            step.n_kv_full_pad
        };
        let kv_idx = if is_swa { step.kv_idx_swa } else { step.kv_idx_full };
        let qkvr_kvwrite = !use_kvq && !env_flag!(NO_QKVR_KVWRITE, "INKWELL_NO_QKVR_KVWRITE")
            && unsafe { inkwell_ggml::ink_tensor_type(self.k_arena[slot].0) == F16 }
            && unsafe { inkwell_ggml::ink_tensor_type(self.v_arena[slot].0) == F16 };
        let qkvr_active = !env_flag!(NO_QKVR_FUSE, "INKWELL_NO_QKVR_FUSE")
            && mz_ok && hd == 128 && nh == 24 && hkv == 8 && n_rel == 16 && mz_nmax > 0
            && (is_swa || kv_dyn_batch)
            && l.attn_q_clip.is_none_or(|x| unsafe { inkwell_ggml::ink_is_contiguous(x.0) != 0 })
            && l.attn_rel_clip.is_none_or(|x| unsafe { inkwell_ggml::ink_is_contiguous(x.0) != 0 });
        let mut qkvr_bias = None;
        let (q, k, v, r, qkvr_fused) = if qkvr_active {
            let qkvr_total = hd * nh + 2 * hd * hkv + n_rel * nh;
            let qkvr_sink_w = l.attn_sink_proj.expect("sink");
            let qkvr_rel_w = l.attn_rel_bias_pad.expect("relbias");
            let qkvr_sink = !env_flag!(NO_QKVR_SINK, "INKWELL_NO_QKVR_SINK")
                && !env_flag!(NO_SINKRELBIAS_A, "INKWELL_NO_SINKRELBIAS")
                && !use_kvq && step.dyn_nkv
                && sink_relbias_fusable(qkvr_sink_w, qkvr_rel_w, n_rel);
            let bias_len = if qkvr_sink { n_kv * nh } else { 0 };
            let total = qkvr_total + bias_len;
            // at most four source tensors: q, the optional dynamic taps, tau
            // and the optional sink input
            let mut args = [q; 4];
            let mut next = 1i32;
            let mut take = |x: Ptr| { let v = next; args[next as usize] = x; next += 1; v };
            let dyn_src = if is_swa { -1 } else { take(k_dyn.expect("k dyn")) };
            let wptr = |x: Ptr| unsafe { inkwell_ggml::ink_tensor_data(x.0) as *const f32 };
            let kw = wptr(l.attn_k_conv.expect("kconv"));
            let vw = wptr(l.attn_v_conv.expect("vconv"));
            let qw = l.attn_q_clip.map_or(std::ptr::null(), wptr);
            let rw = l.attn_rel_clip.map_or(std::ptr::null(), wptr);
            let tau_src = if is_swa { -1 } else { take(step_tau(step)) };
            let rel_pos = if is_swa { step.rel_pos_swa } else { step.rel_pos_full };
            let (sink_mode, sink_pos_t, sink_nkv_t) = if qkvr_sink {
                let nkv_dev = if is_swa { step.n_kv_swa_dev } else { step.n_kv_full_dev }.expect("dyn n_kv scalar");
                if step.direct_relbias {
                    let mode = if !is_swa { 0 } else if self.swa_legacy_min { 2 } else { 1 };
                    (mode, step.pos, nkv_dev)
                } else {
                    (-1, rel_pos, nkv_dev)
                }
            } else {
                (0, rel_pos, rel_pos)
            };
            let (sink_inp_src, sink_w, sink_rel, sink_pos, sink_nkv, sink_ncols2) = if qkvr_sink {
                (
                    take(inputs[0]),
                    unsafe { inkwell_ggml::ink_tensor_data(qkvr_sink_w.0) as *const std::ffi::c_void },
                    unsafe { inkwell_ggml::ink_tensor_data(qkvr_rel_w.0) as *const std::ffi::c_void },
                    unsafe { inkwell_ggml::ink_tensor_data(sink_pos_t.0) as *const std::ffi::c_void },
                    unsafe { inkwell_ggml::ink_tensor_data(sink_nkv_t.0) as *const i32 },
                    unsafe { inkwell_ggml::ink_tensor_ne(qkvr_sink_w.0, 0) as i32 / 2 },
                )
            } else {
                (-1, std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), 0)
            };
            let conv_scale = 1.0 / ((if is_swa { 1.0 } else { 2.0 }) * 4.0f32 + 1.0).sqrt();
            let ud = self.keep(QkvrPrepArgs {
                state: unsafe { inkwell_ggml::ink_tensor_data(self.conv_state[slot].0) }.cast(),
                kvpos: if qkvr_kvwrite { unsafe { inkwell_ggml::ink_tensor_data(kv_idx.0) }.cast() } else { std::ptr::null() },
                kdst: if qkvr_kvwrite { unsafe { inkwell_ggml::ink_tensor_data(self.k_arena[slot].0) } } else { std::ptr::null_mut() },
                vdst: if qkvr_kvwrite { unsafe { inkwell_ggml::ink_tensor_data(self.v_arena[slot].0) } } else { std::ptr::null_mut() },
                kvcap: if qkvr_kvwrite { t::ne(self.k_arena[slot], 1) as i32 } else { 0 },
                k_region_off: 0,
                v_region_off: gqa as i32,
                nmax: mz_nmax as i32,
                hd: hd as i32,
                nh: nh as i32,
                hkv: hkv as i32,
                nrel: n_rel as i32,
                conv_scale,
                qk_thr: self.cfg.qk_clip,
                rel_thr: self.cfg.rel_clip,
                dyn_src,
                tau_src,
                sink_inp_src,
                kw,
                vw,
                qw,
                rw,
                sink_w,
                sink_rel,
                sink_pos,
                sink_nkv,
                sink_bias_off: if qkvr_sink { qkvr_total as i32 } else { 0 },
                sink_ystride: n_kv as i32,
                sink_nkv_static: n_kv as i32,
                sink_ncols2,
                sink_mode,
                sink_swa: self.swa as i32,
                sink_rel_extent: self.cfg.rel_extent as i32,
            });
            let packed = custom(c, [total, 1, 1, 1], &args[..next as usize],
                qkvr_prep_cb as *const () as usize, ud.cast());
            if qkvr_sink {
                qkvr_bias = Some(t::reshape4(c,
                    t::view1(c, packed, bias_len, qkvr_total * 4), n_kv, 1, nh, 1));
            }
            let koff = hd * nh * 4;
            let voff = koff + hd * hkv * 4;
            let roff = voff + hd * hkv * 4;
            (
                t::reshape3(c, t::view1(c, packed, hd * nh, 0), hd, nh, 1),
                t::reshape3(c, t::view1(c, packed, hd * hkv, koff), hd, hkv, 1),
                t::reshape3(c, t::view1(c, packed, hd * hkv, voff), hd, hkv, 1),
                t::reshape3(c, t::view1(c, packed, n_rel * nh, roff), n_rel, nh, 1),
                true,
            )
        } else {
            let k = self.convolve(wk_p, l.attn_k_conv.expect("kconv"), k_dyn, slot, 0, std::ptr::null_mut());
            let v = self.convolve(wv_p, l.attn_v_conv.expect("vconv"), v_dyn, slot, gqa, std::ptr::null_mut());
            let r = r_pre;
            (
                self.clip(t::reshape3(c, q, hd, nh, 1), l.attn_q_clip, self.cfg.qk_clip),
                self.clip(t::reshape3(c, k, hd, hkv, 1), None, self.cfg.qk_clip),
                t::rms_norm(c, t::reshape3(c, v, hd, hkv, 1), 1e-6),
                self.clip(t::reshape3(c, r, n_rel, nh, 1), l.attn_rel_clip, self.cfg.rel_clip),
                false,
            )
        };
        if il == 0 {
            self.dump("rel_raw", r); self.dump("inputs0", inputs[0]);
            // Weight raw-bytes check (GGUF path only): a synchronous DtoH per
            // rebuild, so it stays behind the cached INKWELL_VDBG switch.
            if env_flag!(VDBG_REL, "INKWELL_VDBG") {
                if let Some(wp) = l.attn_rel {
                    let nbytes = t::nbytes(wp);
                    let mut vb = vec![0u8; nbytes.min(64) as usize];
                    let head = vb.len().min(16);
                    unsafe { t::get(wp, vb.as_mut_ptr().cast(), 0, vb.len()) };
                    eprintln!("DBG attn_rel nbytes={nbytes} head={:?}", &vb[..head]);
                }
            }
        }

        if il == 0 {
            self.dump("Qcur-0", q); self.dump("Kcur-0", k); self.dump("Vcur-0", v); self.dump("Rcur-0", r);
        }

        // KV write via set_rows: in-place write into arena + dep edge so the
        // attention reads below see this token's k/v (upstream pattern).
        // Dynamic mode uses fixed-capacity views and reads exact n_kv from a
        // device scalar; the fallback keeps master's 64-token padded shapes.
        let direct_kvwrite = qkvr_fused && qkvr_kvwrite;
        let (k_upd, v_upd, kvq_dep) = if use_kvq {
            let dep = self.kvq_append_op(c, k, v, step.pos, slot);
            (Ptr(std::ptr::null_mut()), Ptr(std::ptr::null_mut()), Some(dep))
        } else if direct_kvwrite {
            (self.k_arena[slot], self.v_arena[slot], None)
        } else {
            // set_rows wants b [hd, n_idx, hkv]: permute [hd,hkv,1] -> [hd,1,hkv]
            let k_rows = t::permute(c, k, 0, 2, 1, 3);
            let v_rows = t::permute(c, v, 0, 2, 1, 3);
            (t::set_rows(c, self.k_arena[slot], k_rows, kv_idx),
             t::set_rows(c, self.v_arena[slot], v_rows, kv_idx), None)
        };

        // tau scale on full layers
        let mut q = q;
        let mut r = r;
        if !is_swa && !qkvr_fused {
            q = t::mul(c, q, step_tau(step));
            r = t::mul(c, r, step_tau(step));
        }

        // rel bias (upstream): table = mm(pad(rel_bias), r) - sinks; gather by distance
        let sink_w = l.attn_sink_proj.expect("sink");
        let rel_w = l.attn_rel_bias_pad.expect("relbias");
        let rel_pos = if is_swa { step.rel_pos_swa } else { step.rel_pos_full };
        let fuse_sink_relbias = !env_flag!(NO_SINKRELBIAS_B, "INKWELL_NO_SINKRELBIAS")
            && sink_relbias_fusable(sink_w, rel_w, n_rel);
        let compact_bias = fuse_sink_relbias && use_kvq && step.direct_relbias;
        let (kq_b, table_dbg) = if let Some(kqb) = qkvr_bias {
            (kqb, None)
        } else if compact_bias {
            let out = custom(c, [self.cfg.rel_extent as i64 + 1, 1, nh, 1],
                &[sink_w, inputs[0], rel_w, r],
                sink_relbias_table_cb as *const () as usize, std::ptr::null_mut());
            (out, None)
        } else if fuse_sink_relbias {
            let (mode, pos_src, nkv_src, dynamic) = if step.dyn_nkv {
                let nkv_dev = if is_swa { step.n_kv_swa_dev } else { step.n_kv_full_dev }.expect("dyn n_kv scalar");
                if step.direct_relbias {
                    let mode = if !is_swa { 0 } else if self.swa_legacy_min { 2 } else { 1 };
                    (mode, step.pos, nkv_dev, 1)
                } else {
                    (-1, rel_pos, nkv_dev, 1)
                }
            } else {
                (-1, rel_pos, rel_pos, 0)
            };
            let ud = self.keep(SinkRelbiasArgs {
                mode, swa: self.swa as i32, rel_extent: self.cfg.rel_extent as i32, dynamic });
            // [sink_w, x, rel_w, r, pos, nkv]: the n_kv scalar is only read by
            // the dynamic pass, so it just shortens the slice otherwise
            let args = [sink_w, inputs[0], rel_w, r, pos_src, nkv_src];
            let n_args = if dynamic != 0 { 6 } else { 5 };
            let out = custom(c, [n_kv, 1, nh, 1], &args[..n_args],
                sink_relbias_cb as *const () as usize, ud.cast());
            (out, None)
        } else {
            let sinks = t::mmq(c, sink_w, inputs[0]); // [nh, 1]
            let table = t::mmq(c, rel_w, r); // [ext+1, nh, 1]
            // fused gather+sub (INKWELL_NO_RELGATHER=1 restores the chain):
            // kq_b[j,0,h] = table[rel_pos[j], h] - sinks[h] in one kernel.
            let kq_b = if step.dyn_nkv {
                let nkv_dev = if is_swa { step.n_kv_swa_dev } else { step.n_kv_full_dev }.expect("dyn n_kv scalar");
                if step.direct_relbias {
                    let mode = if !is_swa { 0 } else if self.swa_legacy_min { 2 } else { 1 };
                    let ud = self.keep(RelbiasDynPosArgs {
                        mode, swa: self.swa as i32, rel_extent: self.cfg.rel_extent as i32 });
                    custom(c, [n_kv, 1, nh, 1], &[table, sinks, step.pos, nkv_dev],
                        relbias_dynpos_cb as *const () as usize, ud.cast())
                } else {
                    custom(c, [n_kv, 1, nh, 1], &[table, sinks, rel_pos, nkv_dev],
                        relbias_dyn_cb as *const () as usize, std::ptr::null_mut())
                }
            } else if !env_flag!(NO_RELGATHER, "INKWELL_NO_RELGATHER") {
                custom(c, [n_kv, 1, nh, 1], &[table, sinks, rel_pos],
                    relbias_cb as *const () as usize, std::ptr::null_mut())
            } else {
                let table = t::sub(c, table, t::reshape3(c, sinks, 1, nh, 1));
                let table = t::cont(c, t::permute(c, table, 1, 0, 2, 3)); // [nh, ext+1, 1]
                let kq_b = t::get_rows(c, table, rel_pos); // [nh, n_kv, 1]
                // permute(2,0,1,3): src dim i goes to dst dim arg_i -> [n_kv, 1, nh, 1]
                t::cont(c, t::permute(c, t::reshape4(c, kq_b, nh, n_kv, 1, 1), 2, 0, 1, 3))
            };
            (kq_b, Some(table))
        };
        if il == 0 {
            if let Some(table) = table_dbg { self.dump("table-0", table); }
            self.dump("kqb-0", kq_b);
        }
        self.sr_dump(il, pass, step.pos_val, "inp0", inputs[0]);
        self.sr_dump(il, pass, step.pos_val, "r", r);
        self.sr_dump(il, pass, step.pos_val, "kqb", kq_b);

        // Fused decode attention (replaces kq GEMV + softmax + V GEMV chain)
        let q3 = t::permute(c, q, 0, 2, 1, 3); // [hd, 1, nh]
        let kq_mask = if is_swa { step.mask_swa } else { step.mask_full };
        let pow2_ctx = (step.pos_val + 1) & step.pos_val == 0;
        let out = if let Some(dep) = kvq_dep {
            let nkv_dev = if is_swa { step.n_kv_swa_dev } else { step.n_kv_full_dev }.expect("dyn n_kv scalar");
            let regime = if is_swa { step.attn_regime_swa } else { step.attn_regime_full };
            let chunk_len = if is_swa { kvq_swa_chunk_len(regime, n_kv) } else { kvq_chunk_len(regime, n_kv) };
            self.kvq_attn_op(c, q3, kq_b, kq_mask, step.pos, nkv_dev, dep, slot, hd, nh, chunk_len,
                i32::from(!is_swa || step.direct_relbias),
                if is_swa { step.cap_swa as i32 } else { step.cap_full as i32 },
                if compact_bias { if !is_swa { 0 } else if self.swa_legacy_min { 2 } else { 1 } } else { -1 })
        } else {
        let k_view = t::view3(c, k_upd, hd, n_kv, hkv, t::nb(k_upd, 1), t::nb(k_upd, 2), 0);
        let v_view = t::view3(c, v_upd, hd, n_kv, hkv, t::nb(v_upd, 1), t::nb(v_upd, 2), 0);
        if !is_swa && pow2_ctx && (1024..=32768).contains(&(step.pos_val + 1))
            && Self::attn_dump_enabled(il, pass, step.pos_val + 1) {
            self.dump_attn_bin(format!("attn_pos{}_l{il}p{pass}_k", step.pos_val), t::cont(c, k_view));
            self.dump_attn_bin(format!("attn_pos{}_l{il}p{pass}_v", step.pos_val), t::cont(c, v_view));
            self.dump_attn_bin(format!("attn_pos{}_l{il}p{pass}_q", step.pos_val), q);
            self.dump_attn_bin(format!("attn_pos{}_l{il}p{pass}_bias", step.pos_val), kq_b);
            self.dump_attn_bin(format!("attn_pos{}_l{il}p{pass}_mask", step.pos_val), kq_mask);
        }
        if step.dyn_nkv {
            let nkv_dev = if is_swa { step.n_kv_swa_dev } else { step.n_kv_full_dev }.expect("dyn n_kv scalar");
            let (regime, allow_gqa) = if is_swa {
                (step.attn_regime_swa, step.attn_allow_gqa_swa)
            } else {
                (step.attn_regime_full, step.attn_allow_gqa_full)
            };
            let ud = self.keep(AttnDynArgs {
                use_split: i32::from(regime != 0), allow_gqa: i32::from(allow_gqa),
                chunk_len: attn_chunk_len(regime), split_min: attn_split_cfg().1,
            });
            t::attn_fused_dyn(c, k_view, v_view, q3, kq_b, kq_mask, nkv_dev, hd, nh, ud.cast())
        } else {
            t::attn_fused(c, k_view, v_view, q3, kq_b, kq_mask, hd, nh)
        }
        }; // [hd*nh, 1]

        if il == 0 { self.dump("kqv_out-0", out); }
        let fuse_wo_gate = !env_flag!(NO_WO_GATE_FUSE, "INKWELL_NO_WO_GATE_FUSE")
            && l.exl3.contains_key("wo")
            && unsafe {
                inkwell_ggml::ink_is_contiguous(out.0) != 0
                    && inkwell_ggml::ink_is_contiguous(gate_lin.0) != 0
                    && inkwell_ggml::ink_tensor_ne(out.0, 0) == self.exl3_w[l.exl3["wo"]].k as i64
            };
        let wo_in = if fuse_wo_gate {
            let e = &*self.exl3_w[l.exl3["wo"]];
            custom(c, [e.n as i64, 1, 1, 1], &[out, gate_lin],
                exl3_gated_cb_addr(), (e as *const Exl3W).cast_mut().cast())
        } else {
            let curg = t::mul(c, out, t::sigmoid(c, gate_lin));
            self.proj(c, l, "wo", l.wo, curg)
        };
        let cur;
        if ip % (self.cfg.attn_res_block_size as usize) == 0 {
            cur = self.convolve(wo_in, l.attn_post_conv.expect("postconv"), None, slot, 2 * gqa, std::ptr::null_mut());
            blocks.push(inp_sa);
        } else {
            cur = self.convolve_add(wo_in, l.attn_post_conv.expect("postconv"), None, slot, 2 * gqa, std::ptr::null_mut(), inp_sa);
        }
        let ffn_inp = cur;

        // ffn mix + control + norm
        let mut fcur = t::reshape2(c, self.mix(blocks, cur, l.ffn_res_query.expect("ffn_res")), n_embd, 1);
        if let Some(msgs) = messages {
            let m = t::view2(c, msgs, n_embd, 1, t::nb(msgs, 2), 3 * t::nb(msgs, 1));
            fcur = self.control(fcur, m, l, 3);
        }
        fcur = self.norm(fcur, l.ffn_norm.expect("ffn_norm"));

        // MoE — sigmoid gating + bias select, fused gate_up, SITU
        let gate_w = l.ffn_gate_inp.expect("g");
        let (ids, weights3);
        if !env_flag!(NO_ROUTERFUSE, "INKWELL_NO_ROUTERFUSE") {
            // fused: sigmoid+bias+top8+normalize in one kernel; dst[0..8]=w, dst[8..16]=ids bits
            let pb = l.ffn_exp_probs_b.expect("pb");
            let ud = self.keep(RouterArgs {
                wscale: self.cfg.expert_weights_scale, wfloor: 6.103515625e-5 });
            let fuse_gate = unsafe {
                inkwell_ggml::ink_tensor_type(gate_w.0) == BF16
                    && inkwell_ggml::ink_tensor_ne(gate_w.0, 0) == 2304
                    && inkwell_ggml::ink_tensor_ne(gate_w.0, 1) == 128
            };
            let r_out = if fuse_gate {
                custom(c, [16, 1, 1, 1], &[gate_w, fcur, pb],
                    gate_router_cb as *const () as usize, ud.cast())
            } else {
                // Non-BF16 fallback: keep the ggml GEMV but use the parallel router.
                let logits = t::mmq(c, gate_w, fcur); // [128, 1]
                custom(c, [16, 1, 1, 1], &[logits, pb],
                    router_cb as *const () as usize, ud.cast())
            };
            ids = t::view1(c, r_out, 8, 32);
            weights3 = t::reshape3(c, t::view1(c, r_out, 8, 0), 1, 8, 1);
        } else {
            let logits = t::mmq(c, gate_w, fcur); // [128, 1]
            let probs = t::sigmoid(c, logits);
            let sel = t::add(c, probs, l.ffn_exp_probs_b.expect("pb"));
            ids = t::argsort_top_k(c, sel, 8); // [8, ntok]
            let probs3 = t::reshape3(c, probs, 1, 128, 1); // [1, n_expert, ntok]
            let mut weights = t::get_rows(c, probs3, ids); // [1, 8, ntok]
            let weights2 = t::reshape2(c, weights, 8, 1);
            let wsum = t::clamp(c, t::sum_rows(c, weights2), 6.103515625e-5, f32::INFINITY);
            weights = t::reshape3(c, t::div(c, weights2, wsum), 1, 8, 1);
            weights = t::scale(c, weights, self.cfg.expert_weights_scale);
            weights3 = weights;
        }

        // custom op: 8 expert GEMVs on GPU over zero-copy pinned weights +
        // fused SITU + per-expert scales + weighted sum — all in one callback
        if il == 0 { self.dump("moe_in-0", fcur); self.dump("moe_ids-0", ids); self.dump("moe_w-0", weights3); }
        if let Some(mi) = l.moe_exl3 {
            let m = &self.moe_args_exl3[mi];
            let pc = l.ffn_post_conv.expect("fpc");
            let inkling_shape = n_embd == 2304 && hd == 128 && nh == 24 && hkv == 8
                && n_rel == 16 && self.cfg.expert_ff == 1152 && self.cfg.n_expert == 128;
            let fuse_moe_conv = inkling_shape
                && unsafe { inkwell_ggml::ink_is_contiguous(pc.0) != 0 }
                && unsafe { inkwell_ggml::ink_is_contiguous(ffn_inp.0) != 0 }
                && !env_flag!(NO_MOE_CONV, "INKWELL_NO_MOE_CONV")
                && !env_flag!(NO_HADVEC, "INKWELL_NO_HADVEC");
            let ud = self.keep(crate::moe::MoeExl3Call {
                args: &**m as *const crate::moe::MoeArgsExl3, fuse_conv: fuse_moe_conv });
            let ffn_out = custom(c, [n_embd, 1, 1, 1],
                &[fcur, ids, weights3, pc, ffn_inp, self.conv_state[slot]],
                crate::moe::moe_cb_exl3_addr(), ud.cast());
            // EXL3 experts are device-side (VRAM staging + pinned DMA): do NOT pin
            // ffn_out to CPU — that forced a backend split + host copies per layer.
            let fcur = if fuse_moe_conv { ffn_out } else {
                self.convolve_add(ffn_out, pc, None, slot, 2 * gqa + n_embd, std::ptr::null_mut(), ffn_inp)
            };
            if il == 0 { self.dump("ffn_out-0", fcur); }
            let out = fcur;
            if dump_enabled() { self.dump(&format!("s_lout{il}"), out); }
            return out;
        }
        let m = &self.moe_args[l.moe.expect("moe")];
        // [x, ids, weights, gate_up scale?, down scale?]
        let mut args = [fcur, ids, weights3, fcur, fcur];
        let mut n_args = 3;
        if m.has_sgu {
            args[n_args] = t::get_rows(c, t::reshape3(c, l.gate_up_scale.expect("s"), 1, 128, 1), ids);
            n_args += 1;
        }
        if m.has_sdn {
            args[n_args] = t::get_rows(c, t::reshape3(c, l.down_scale.expect("s"), 1, 128, 1), ids);
            n_args += 1;
        }
        let ffn_out = custom(c, [n_embd, 1, 1, 1], &args[..n_args],
            crate::moe::moe_cb_addr(), (&**m as *const crate::moe::MoeArgs).cast_mut().cast());
        self.set_cpu(ffn_out);

        let fcur = self.convolve_add(ffn_out, l.ffn_post_conv.expect("fpc"), None, slot, 2 * gqa + n_embd, std::ptr::null_mut(), ffn_inp);
        if il == 0 { self.dump("ffn_out-0", fcur); }
        let out2 = fcur;
        if dump_enabled() { self.dump(&format!("l_out-{slot}"), out2); }
        out2
    }
}


/// tau scale tensor (built per step in `step()`)
fn step_tau(s: &Step) -> Ptr { s.tau }

#[derive(Copy, Clone, Debug)]
struct Step {
    ids: Ptr,
    kv_idx_full: Ptr,
    kv_idx_swa: Ptr,
    pos: Ptr,
    rel_pos_full: Ptr,
    rel_pos_swa: Ptr,
    sink_zero: Ptr,
    tau: Ptr,
    pos_val: i64,
    mask_full: Ptr,
    mask_swa: Ptr,
    n_kv_full_pad: i64,
    n_kv_swa_pad: i64,
    n_kv_full_dev: Option<Ptr>,
    n_kv_swa_dev: Option<Ptr>,
    cap_full: i64,
    cap_swa: i64,
    attn_regime_full: u8,
    attn_regime_swa: u8,
    attn_allow_gqa_full: bool,
    attn_allow_gqa_swa: bool,
    dyn_nkv: bool,
    direct_relbias: bool,
}

fn step_shape_match(step: &Step, pos: i64, max_ctx: i64, swa: i64) -> bool {
    let n_kv_full = kv_bucket(pos + 1, max_ctx);
    let n_kv_swa = kv_bucket((pos + 1).min(swa), swa);
    if step.dyn_nkv {
        let (_, split_min, _) = attn_split_cfg();
        step.attn_regime_full == attn_regime_for_pad(n_kv_full)
            && step.attn_regime_swa == attn_regime_for_pad(n_kv_swa)
            && step.attn_allow_gqa_full == (n_kv_full < split_min)
            && step.attn_allow_gqa_swa == (n_kv_swa < split_min)
    } else {
        step.n_kv_full_pad == n_kv_full && step.n_kv_swa_pad == n_kv_swa
    }
}


impl Runner {
    /// Decode one step: `id` at absolute `pos`. Returns logits [vocab_unpadded].
    ///
    /// # Panics
    /// On graph/alloc/compute failure.
    pub fn step(&mut self, id: u32, pos: i64) -> Vec<f32> {
        self.step_impl(id, pos, false)
    }

    fn step_impl(&mut self, id: u32, pos: i64, dump_selection: bool) -> Vec<f32> {
        self.step_impl_mode(id, pos, dump_selection, false, true)
    }

    fn step_impl_mode(&mut self, id: u32, pos: i64, dump_selection: bool,
        skip_head: bool, need_logits: bool) -> Vec<f32> {
        self.check_ctx_span(pos, 1, "decode");
        // A rebuild re-allocates the graph and its inputs: any decode step still
        // enqueued by the pipeline can never be consumed now.
        self.set_queued(i64::MIN);
        self.set_marshaled(i64::MIN);
        let tb0 = std::time::Instant::now();
        // per-visit max n_kv this step, padded to a bucket multiple so tensor
        // shapes stay constant across steps (CUDA-graph replayable). The
        // -inf softmax masks cover the padding columns.
        let n_kv_full_raw = pos + 1;
        let n_kv_swa_raw = self.swa_positions(pos + 1);
        let n_kv_full = kv_bucket(n_kv_full_raw, self.max_ctx);
        let n_kv_swa = kv_bucket(n_kv_swa_raw, self.swa_capacity());

        // Reuse the built ggml graph + sched splits + instantiated CUDA graph
        // while the shape signature is unchanged: only input data varies.
        // Killswitch: INKWELL_NO_GCACHE=1 forces the per-step rebuild.
        static CACHING: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static ATTN_DUMP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let caching = *CACHING.get_or_init(|| std::env::var_os("INKWELL_NO_GCACHE").is_none());
        let dump_pow2 = *ATTN_DUMP.get_or_init(|| std::env::var_os("INKWELL_ATTN_DUMP_DIR").is_some())
            && ((pos + 1) & pos) == 0 && (1024..=32768).contains(&(pos + 1));
        if caching && !dump_pow2 {
            if let Some(gc) = self.step_gcache.take() {
                if step_shape_match(&gc.step, pos, self.max_ctx, self.swa_capacity())
                    && gc.has_head == !skip_head {
                    let logits = self.step_cached(id, pos, &gc);
                    self.step_gcache = Some(gc);
                    if dump_selection && crate::head_dump::enabled() {
                        let token = host_argmax(&logits);
                        self.dump_head_record(pos, token, gc.head_in, gc.out, Some(&logits));
                    }
                    return logits;
                }
            }
        }

        // drop the live split before ctx_reset frees the tensor objects it
        // references (is_alloc survives across steps when caching is on)
        unsafe { inkwell_ggml::ink_sched_reset(self.sched.0) };
        // persistent ctx + reset: tensor addresses repeat every token so the
        // CUDA graph cache key (nodes[0]) matches and capture can warm up
        if self.cur_ctx.0.is_null() {
            self.cur_ctx = Ptr(unsafe { inkwell_ggml::ink_ctx_new() });
        } else {
            unsafe { inkwell_ggml::ink_ctx_reset(self.cur_ctx.0) };
        }
        unsafe { *self.mix_prefix.get() = None };
        self.conv_arg_idx.set(0);
        // The cached step graph (and every custom-op userdata it points at) is
        // gone: sched_reset + ctx_reset just invalidated it, so the arena can
        // be emptied before this rebuild starts filling it again.
        self.userdata.clear();
        let c = self.cur_ctx;
        let n_embd = self.cfg.n_embd as i64;
        let (nh, hkv) = (i64::from(self.cfg.n_head), i64::from(self.cfg.n_head_kv));
        let n_rep = nh / hkv;

        // --- inputs ---
        let dyn_nkv = dyn_nkv_enabled();
        let cap_full = if dyn_nkv { self.max_ctx } else { n_kv_full };
        let cap_swa = if dyn_nkv { self.max_ctx.min(self.swa_capacity()) } else { n_kv_swa };
        let ids = t::new(c, I32, &[1]);
        let pos_t = t::new(c, I32, &[1]);
        let kv_idx_full = t::new(c, I32, &[1]);
        let kv_idx_swa = t::new(c, I32, &[1]);
        let rel_pos_full = t::new(c, I32, &[cap_full, 1]);
        let rel_pos_swa = t::new(c, I32, &[cap_swa, 1]);
        let mask_full = t::new(c, F32, &[cap_full + 1, 1, 1, 1]);
        let mask_swa = t::new(c, F32, &[cap_swa + 1, 1, 1, 1]);
        let sink_zero = t::new(c, F32, &[1, 1, hkv, n_rep]);
        let (n_kv_full_dev, n_kv_swa_dev) = if dyn_nkv {
            (Some(t::new(c, I32, &[1])), Some(t::new(c, I32, &[1])))
        } else {
            (None, None)
        };
        // upload input data into cpu-side buffers? These tensors are graph
        // inputs — allocate them in the device buffer and set.
        // (they're tiny; alloc in dev buf of the step)
        let (buf, buf_bytes) = self.ensure_in_buf();
        let mut o = 0usize;
        let mut in_offs = [usize::MAX; 11];
        let mut inputs: Vec<(usize, Ptr)> = vec![
            (0, ids), (1, pos_t), (2, kv_idx_full), (3, kv_idx_swa)];
        if let (Some(nf), Some(ns)) = (n_kv_full_dev, n_kv_swa_dev) {
            inputs.push((9, nf));
            inputs.push((10, ns));
        }
        let n_small_inputs = inputs.len();
        inputs.extend([
            (4, rel_pos_full), (5, rel_pos_swa), (6, mask_full), (7, mask_swa), (8, sink_zero)]);
        let mut small_end = 0usize;
        for (ord, (i, x)) in inputs.iter().enumerate() {
            unsafe { inkwell_ggml::ink_set_input(x.0) };
            let off = (o + 255) & !255;
            buf.assign(*x, off);
            in_offs[*i] = off;
            o = off + t::nbytes(*x);
            if ord + 1 == n_small_inputs { small_end = o; }
        }
        let direct_relbias = dyn_nkv && !self.swa_oracle;
        // Pack the embedding row after the small inputs so the cached fast path
        // needs one HtoD copy per token. INKWELL_NO_ONEH2D keeps the old copy pair.
        let embd_off = if !env_flag!(NO_ONEH2D, "INKWELL_NO_ONEH2D") {
            let off = (o + 255) & !255;
            buf.assign(self.embd_row, off);
            o = off + t::nbytes(self.embd_row);
            off
        } else {
            usize::MAX
        };
        // Direct-relbias resolves the embedding row on device, so only the
        // small inputs are copied; otherwise the copy ends at the packed row.
        // `embd_off == usize::MAX` means no packed span at all.
        let input_copy_len = if direct_relbias {
            Some(small_end)
        } else if embd_off == usize::MAX {
            None
        } else {
            Some(embd_off)
        };
        assert!(o <= buf_bytes,
            "step inputs {o} B exceed the {buf_bytes} B in_buf at max_ctx={}", self.max_ctx);
        // keep buf alive for the graph
        let _ = buf;

        // tau: log-scaled position (full layers)
        let posf = t::cast(c, pos_t, F32);
        let posf = t::scale_bias(c, posf, 1.0, 1.0);
        let tau = t::log(c, t::clamp(c, t::scale(c, posf, 1.0 / self.cfg.log_scale_floor as f32), 1.0, f32::INFINITY));
        let tau = t::reshape3(c, t::scale_bias(c, tau, self.cfg.log_scale_alpha, 1.0), 1, 1, 1);

        let step = Step { ids, kv_idx_full, kv_idx_swa, pos: pos_t, rel_pos_full, rel_pos_swa, sink_zero, tau, pos_val: pos,
                          mask_full, mask_swa, n_kv_full_pad: n_kv_full, n_kv_swa_pad: n_kv_swa,
                          n_kv_full_dev, n_kv_swa_dev, cap_full, cap_swa,
                          attn_regime_full: attn_regime_for_pad(n_kv_full),
                          attn_regime_swa: attn_regime_for_pad(n_kv_swa),
                          attn_allow_gqa_full: n_kv_full < attn_split_cfg().1,
                          attn_allow_gqa_swa: n_kv_swa < attn_split_cfg().1, dyn_nkv, direct_relbias };
        self.upload_step_inputs(&step, id, pos);

        // embed: dequantize the row host-side (embd stays quantized, ~230 MiB not 1.85 GiB)
        self.upload_embd_row(id);
        let mut cur = self.embd_row;
        self.dump("embd_raw", cur);
        cur = self.norm(cur, self.tok_norm);
        self.dump("embd0", cur);

        // driver: prelude, n_passes loop, tail, all from the config's visit plan
        let plan = VisitPlan::new(&self.cfg);
        debug_assert_eq!(plan.len(), self.visits.len(), "visit plan and KV slots agree");
        let (start, end, np) = (plan.start, plan.end, plan.passes);
        let mut blocks: Vec<Ptr> = Vec::new();
        let mut vi = 0usize;
        for il in 0..start {
            cur = self.layer(il, il, self.visits[vi].1, 0, cur, &mut blocks, None, &self.layers[il], &step);
            vi += 1;
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let msg_batch = !env_flag!(NO_MSG_BATCH, "INKWELL_NO_MSG_BATCH")
            && !env_flag!(NO_MIX_V2_B, "INKWELL_NO_MIX_V2")
            && !self.msg_query_packed.is_null();
        for pass in 0..np {
            let mut bank: Vec<Ptr> = Vec::new();
            let mut bank_out = Ptr(std::ptr::null_mut());
            let mut pass_msgs = Ptr(std::ptr::null_mut());
            if pass > 0 {
                bank = blocks[prelude_blocks.len() + 1..].to_vec();
                bank_out = cur;
                cur = prelude;
                blocks = prelude_blocks.clone();
                if msg_batch {
                    pass_msgs = self.mix(&bank, bank_out, self.msg_query_packed);
                }
            }
            for ip in start..end {
                let (il_v, slot) = self.visits[vi];
                debug_assert_eq!(il_v, ip);
                if pass == 0 {
                    cur = self.layer(ip, ip, slot, pass, cur, &mut blocks, None, &self.layers[ip], &step);
                } else {
                    let l = &self.layers[ip];
                    let msgs = if pass_msgs.is_null() {
                        self.mix(&bank, bank_out, l.msg_query.expect("msg_query"))
                    } else {
                        let off = (ip - start) as i64 * 4 * t::nb(pass_msgs, 1);
                        t::view2(c, pass_msgs, n_embd, 4, t::nb(pass_msgs, 1), off)
                    };
                    cur = self.layer(ip, ip, slot, pass, cur, &mut blocks, Some(msgs), l, &step);
                }
                vi += 1;
            }
        }
        for il in end..plan.n_layer {
            let (_il_v, slot) = self.visits[vi];
            cur = self.layer(il, il, slot, 0, cur, &mut blocks, None, &self.layers[il], &step);
            vi += 1;
        }
        debug_assert_eq!(vi, self.visits.len());

        // output head: mix → norm → lm_head → softcap → unpadded
        cur = t::reshape2(c, self.mix(&blocks, cur, self.output_res_query), n_embd, 1);
        cur = self.norm(cur, self.output_norm);
        self.dump("result_norm", cur);
        let head_in = cur;
        let own_head = self.out_head.is_some();
        if !skip_head && !own_head {
            cur = if let Some(oi) = self.output_exl3 {
                let e = &*self.exl3_w[oi];
                custom(c, [e.n as i64, 1, 1, 1], &[cur],
                    exl3_cb_addr(), (e as *const Exl3W).cast_mut().cast())
            } else {
                t::mmq(c, self.output, cur)
            };
            if self.cfg.softcap != 0.0 {
                let cap = self.cfg.softcap;
                cur = t::scale(c, t::tanh(c, t::scale(c, cur, 1.0 / cap)), cap);
            }
        }
        t::output(cur);

        // graph
        let g = Ptr(unsafe { inkwell_ggml::ink_graph_new(c.0, 32768) });
        t::build_forward(g, cur);
        for (_, ptr) in unsafe { &*self.dump_list.get() } {
            t::build_forward(g, *ptr);
        }
        if env_flag!(OPCNT, "INKWELL_OPCNT") {
            unsafe { inkwell_ggml::ink_graph_op_counts(g.0) };
        }
        if env_flag!(GRAPHDUMP, "INKWELL_GRAPHDUMP") && pos == 0 {
            unsafe { inkwell_ggml::ink_graph_dump(g.0) };
        }
        // issue this token's expert prefetch on the side stream: predicted
        // ids are hist[] from the last token (already drained). Overlaps the
        // graph build + early compute below.
        self.issue_moe_prefetch(pos);
        let prof = prof_enabled();
        if prof { eprintln!("PROF build={:.1}ms", tb0.elapsed().as_secs_f64()*1e3); }
        let t0 = std::time::Instant::now();
        unsafe {
            assert_eq!(inkwell_ggml::ink_sched_compute(self.sched.0, g.0), 0, "sched compute");
            self.dump_all();
        }
        if prof { eprintln!("PROF compute={:.1}ms", t0.elapsed().as_secs_f64() * 1e3); }
        let logits = if need_logits { self.read_logits(cur, Some(cur), prof) } else { Vec::new() };
        if dump_selection && crate::head_dump::enabled() {
            let token = host_argmax(&logits);
            self.dump_head_record(pos, token, head_in, cur, Some(&logits));
        }
        // (unpadded vocab is a contiguous prefix slice of the padded logits)
        if caching {
            // The pinned mirror replays this exact span on every cache hit.
            self.check_in_span(o);
            // keep ctx + cgraph + sched split + instantiated CUDA graph alive
            self.step_gcache = Some(StepCache { step, graph: g, out: cur, head_in, in_offs, in_span: o, embd_off, input_copy_len, has_head: !skip_head });
        } else {
            // release the cached split plan so the next step's graph gets re-allocated
            unsafe { inkwell_ggml::ink_sched_reset(self.sched.0) };
        }
        logits
    }

    /// Cache-hit step: same cgraph, same sched splits, same instantiated CUDA
    /// graph — refresh input data and replay. Bit-identical to a rebuild:
    /// every graph node, kernel argument and device address is unchanged.
    fn step_cached(&mut self, id: u32, pos: i64, gc: &StepCache) -> Vec<f32> {
        let tb0 = std::time::Instant::now();
        // The replay below is synchronous, so the single packed HtoD of
        // `stage_pinned_inputs` is safe here and replaces the twelve synced
        // per-tensor uploads of `upload_step_inputs`. The unpacked layout
        // (`INKWELL_NO_ONEH2D`) has no packed span and keeps the slow path.
        let packed = gc.embd_off != usize::MAX;
        if packed {
            let _ = self.stage_pinned_inputs(id, pos, gc);
        } else {
            self.upload_step_inputs(&gc.step, id, pos);
            self.upload_embd_row(id);
        }
        self.issue_moe_prefetch(pos);
        let prof = prof_enabled();
        if prof { eprintln!("PROF build={:.1}ms", tb0.elapsed().as_secs_f64()*1e3); }
        let t0 = std::time::Instant::now();
        unsafe {
            assert_eq!(inkwell_ggml::ink_sched_compute(self.sched.0, gc.graph.0), 0, "sched compute");
            self.dump_all();
        }
        if prof { eprintln!("PROF compute={:.1}ms", t0.elapsed().as_secs_f64() * 1e3); }
        // Nothing is left enqueued: the copy and the replay both completed, so
        // the pipeline flags must not claim `pos` for a later step.
        if packed { self.set_marshaled(pos); }
        self.set_queued(i64::MIN);
        self.read_logits(gc.out, Some(gc.out), prof)
    }

    /// Upload this step's input values into already buffer-assigned tensors.
    fn upload_step_inputs(&self, s: &Step, id: u32, pos: i64) {
        // rel_pos[j] = distance (pos - key_pos) clamped to extent. Ring mode
        // recovers the key position modulo swa; padded slots get a harmless
        // index because their logits are masked to -inf before softmax.
        let n_kv_full_raw = pos + 1;
        let n_kv_swa_raw = self.swa_positions(pos + 1);
        // Dynamic mode uploads exactly the written rows; the padded fallback
        // uploads the whole fixed-width vector.
        let (len_full, len_swa) = if s.dyn_nkv {
            (n_kv_full_raw, n_kv_swa_raw)
        } else {
            (s.n_kv_full_pad, s.n_kv_swa_pad)
        };
        // One reused staging buffer per vector instead of a fresh `Vec` per
        // upload: this runs on every cached decode step.
        let mut scratch = self.host_scratch.borrow_mut();
        unsafe {
            t::set(s.ids, [id as i32].as_ptr().cast(), 0, 4);
            t::set(s.pos, [pos as i32].as_ptr().cast(), 0, 4);
            t::set(s.kv_idx_full, [pos as i32].as_ptr().cast(), 0, 4);
            t::set(s.kv_idx_swa, [self.swa_kv_idx(pos) as i32].as_ptr().cast(), 0, 4);
            if let Some(nf) = s.n_kv_full_dev {
                t::set(nf, [n_kv_full_raw as i32].as_ptr().cast(), 0, 4);
            }
            if let Some(ns) = s.n_kv_swa_dev {
                t::set(ns, [n_kv_swa_raw as i32].as_ptr().cast(), 0, 4);
            }
            if !s.direct_relbias {
                for (x, is_swa, len, raw) in [
                    (s.rel_pos_full, false, len_full, n_kv_full_raw),
                    (s.rel_pos_swa, true, len_swa, n_kv_swa_raw),
                ] {
                    let n = usize::try_from(len).expect("n_kv fits usize");
                    let rp = slice_mut(&mut scratch.rel_pos, n);
                    self.fill_rel_pos(rp, is_swa, pos, raw);
                    t::set(x, rp.as_ptr().cast(), 0, n * 4);
                }
            }
            if s.direct_relbias {
                // The mask is a fixed all-zero vector here: zero the device
                // inputs once per buffer instead of uploading ~256 KiB of zeros
                // on every decode step. The key carries the byte lengths too, so
                // a mask that grew under a recycled address is zeroed again
                // instead of being trusted.
                let key = relbias_mask_key(
                    (inkwell_ggml::ink_tensor_data(s.mask_full.0) as usize, t::nbytes(s.mask_full)),
                    (inkwell_ggml::ink_tensor_data(s.mask_swa.0) as usize, t::nbytes(s.mask_swa)));
                if self.relbias_zeroed.get() != key {
                    for (x, cap) in [(s.mask_full, s.cap_full), (s.mask_swa, s.cap_swa)] {
                        let n = usize::try_from(cap + 1).expect("n_kv + 1 fits usize");
                        let mk = slice_mut(&mut scratch.mask, n);
                        mk.fill(0.0);
                        t::set(x, mk.as_ptr().cast(), 0, n * 4);
                    }
                    self.relbias_zeroed.set(key);
                }
            } else {
                // Real masks are about to land in these buffers: any zeroed
                // direct-relbias state is stale.
                self.relbias_zeroed.set((0, 0, 0, 0));
                for (x, is_swa, len, raw) in [
                    (s.mask_full, false, len_full, n_kv_full_raw),
                    (s.mask_swa, true, len_swa, n_kv_swa_raw),
                ] {
                    let n = usize::try_from(len + 1).expect("n_kv + 1 fits usize");
                    let mk = slice_mut(&mut scratch.mask, n);
                    self.fill_mask(mk, is_swa, pos, raw);
                    t::set(x, mk.as_ptr().cast(), 0, n * 4);
                }
            }
            // sink_zero is all zeros and never written: a stack block instead
            // of a heap `Vec` on every step.
            let n_sink = usize::try_from(t::ne(s.sink_zero, 2) * t::ne(s.sink_zero, 3))
                .expect("sink lane count fits usize");
            let zeros = [0f32; 32];
            assert!(n_sink <= zeros.len(),
                "sink_zero has {n_sink} lanes; the stack block holds {}", zeros.len());
            t::set(s.sink_zero, zeros.as_ptr().cast(), 0, n_sink * 4);
        }
    }

    /// Host-dequantize embd row `id` and upload it (embd stays quantized,
    /// ~230 MiB not 1.85 GiB).
    ///
    /// # Panics
    /// When `id` is outside the embedding table.
    fn upload_embd_row(&self, id: u32) {
        // Reused across tokens: this runs once per decode step, and a fresh
        // 9 KiB row per token was pure allocator traffic.
        let mut scratch = self.host_scratch.borrow_mut();
        let n_embd = self.cfg.n_embd as usize;
        let row = scratch.row(n_embd);
        unsafe { dequant_embd_row(self.embd_src, self.embd_rows, id, row.as_mut_ptr(), n_embd) };
        unsafe { t::set(self.embd_row, row.as_ptr().cast(), 0, row.len() * 4) };
    }

    /// Issue this token's expert prefetch on the side stream.
    fn issue_moe_prefetch(&mut self, pos: i64) {
        let pfstat = pos % 7 == 6 && env_flag!(PF_STAT, "INKWELL_PF_STAT");
        let active = self.moe_args_exl3.iter().any(|a|
            a.cache.as_ref().is_some_and(|c| c.prefetch.is_some()));
        let mut reuse_event = std::ptr::null_mut();
        if active {
            static REUSE_EV: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            static CLEAR_EV: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            reuse_event = *REUSE_EV.get_or_init(|| inkwell_cuda::new_event() as usize)
                as *mut std::ffi::c_void;
            let clear_event = *CLEAR_EV.get_or_init(|| inkwell_cuda::new_event() as usize)
                as *mut std::ffi::c_void;
            unsafe {
                inkwell_cuda::set_stream(inkwell_ggml::cuda_stream());
                inkwell_cuda::event_record_current(reuse_event);
                for a in &mut self.moe_args_exl3 {
                    let Some(c) = &a.cache else { continue };
                    let Some(pf) = &c.prefetch else { continue };
                    inkwell_cuda::exl3_prefetch_clear_async(pf.pready.dev_ptr().cast());
                }
                inkwell_cuda::event_record(clear_event, inkwell_cuda::side_stream_raw());
                inkwell_cuda::stream_wait_current(clear_event);
            }
        }
        for a in &mut self.moe_args_exl3 {
            let Some(c) = &mut a.cache else { continue };
            if pfstat {
                let mut b = [0u8; 8];
                c.hm.read_bytes(&mut b);
                let hits = i32::from_le_bytes(b[0..4].try_into().unwrap());
                let misses = i32::from_le_bytes(b[4..8].try_into().unwrap());
                eprintln!("PFSTAT L{} hits={} misses={}", a.layer, hits, misses);
            }
            let Some(pf) = &mut c.prefetch else { continue };
            unsafe {
                inkwell_cuda::exl3_prefetch2_async(
                    a.descs_g.dev(), a.descs_u.dev(), a.descs_d.dev(),
                    pf.hist.dev_ptr().cast(), c.tag.dev_ptr().cast(),
                    pf.bank.dev_ptr(), pf.ptag.dev_ptr().cast(),
                    pf.pready.dev_ptr().cast(), pf.pf_map.dev_ptr().cast(),
                    pf.pf_miss.dev_ptr().cast(), 8, c.k, c.slot as i64,
                    reuse_event);
            }
        }
    }

    /// Run the own-head IQ4_XS lm_head on `hidden` (when given) and return its
    /// unpadded logits prefix. `hidden == None` only reads back the vector the
    /// previous run left in the head's output buffer (dump path).
    ///
    /// # Panics
    /// When the model has no own head.
    fn own_head_logits(&mut self, hidden: Option<Ptr>) -> Vec<f32> {
        let (n_embd, nv, cap) = (self.cfg.n_embd as usize, self.cfg.vocab_unpadded as usize, self.cfg.softcap);
        if let Some(out) = hidden {
            // one reused row: a fresh 9 KiB buffer per token was allocator
            // traffic on the decode fast path
            let mut scratch = self.host_scratch.borrow_mut();
            let normed = scratch.row(n_embd);
            unsafe { t::get(out, normed.as_mut_ptr().cast(), 0, n_embd * 4) };
            let (w, x_dev, y_dev) = self.out_head.as_mut().expect("own head");
            x_dev.write(normed);
            unsafe {
                inkwell_cuda::mmvq_iq4_xs_moe(
                    w.dev_ptr(), x_dev.dev_ptr(), y_dev,
                    self.cfg.vocab as usize, n_embd, n_embd, 1);
            }
            inkwell_cuda::softcap(y_dev, cap);
        }
        let mut all = self.out_head.as_ref().expect("own head").2.read();
        // The head writes the padded vocab; truncating in place avoids the
        // second 800 KB allocation + memcpy this used to do per token.
        all.truncate(nv);
        all
    }

    /// Read back the [vocab_unpadded] logits from graph output tensor `out`
    /// (or run the own-head IQ4_XS lm_head when the model has no EXL3 head).
    ///
    /// `hidden` is the residual the own head consumes: `Some(out)` reads it
    /// from the graph output, `None` reuses the row the head already holds
    /// (the head-dump path, which must not re-run the graph read).
    fn read_logits(&mut self, out: Ptr, hidden: Option<Ptr>, prof: bool) -> Vec<f32> {
        let tl0 = std::time::Instant::now();
        let logits = if self.out_head.is_some() {
            self.own_head_logits(hidden)
        } else {
            assert!(t::ne(out, 0) as usize >= self.cfg.vocab_unpadded as usize,
                "logits tensor has {} rows, fewer than vocab_unpadded {}",
                t::ne(out, 0), self.cfg.vocab_unpadded);
            let mut logits = vec![0f32; self.cfg.vocab_unpadded as usize];
            unsafe { t::get(out, logits.as_mut_ptr().cast(), 0, logits.len() * 4) };
            logits
        };
        if prof { eprintln!("PROF logits={:.1}ms", tl0.elapsed().as_secs_f64()*1e3); }
        logits
    }

}

impl Runner {

    /// Lazily create the pinned/device side buffers of the `step_id` path.
    fn sid_bufs(&mut self) -> &mut SidBufs {
        if self.sid.is_none() {
            let am = inkwell_cuda::DevBuf::new(8 + 2 * 128 + 8);
            am.zero(); // argmax ticket ctr must start at 0
            // Sized from max_ctx: the mirror holds the two rel_pos vectors and
            // the two -inf masks, which are 4 B/token each. A flat 1 MiB
            // overflowed past 64k tokens (1.05 MiB at --ctx 131072).
            let pin_bytes = in_pin_bytes_for_ctx(self.max_ctx_usize());
            let in_pin = [
                inkwell_cuda::host_alloc_mapped(pin_bytes),
                inkwell_cuda::host_alloc_mapped(pin_bytes),
            ];
            // zero once: the sink_zero mirror region stays zero forever
            unsafe {
                std::ptr::write_bytes(in_pin[0].host, 0, pin_bytes);
                std::ptr::write_bytes(in_pin[1].host, 0, pin_bytes);
            }
            self.sid = Some(SidBufs {
                am,
                out_pin: inkwell_cuda::host_alloc_mapped(64),
                in_pin,
                emb_pin: inkwell_cuda::host_alloc_mapped(self.cfg.n_embd as usize * 4 + 256),
                ev: inkwell_cuda::event_new(),
                marshaled: i64::MIN,
                queued: i64::MIN,
            });
        }
        self.sid.as_mut().expect("sid")
    }

    /// Configured context length as a host `usize` (always > 0).
    fn max_ctx_usize(&self) -> usize {
        usize::try_from(self.max_ctx.max(1)).expect("max_ctx fits usize")
    }

    /// Bytes `in_buf` must hold for both input layouts at this runner's ctx.
    fn required_in_buf_bytes(&self) -> usize {
        let cap_swa = usize::try_from(self.swa_capacity().max(1))
            .expect("swa capacity fits usize")
            .min(self.max_ctx_usize());
        in_buf_bytes_for_ctx(self.max_ctx_usize(), cap_swa)
    }

    /// Return the shared input buffer, growing it when the required span is
    /// larger than what is allocated (first use, or a larger `max_ctx` after a
    /// `step_block` sized the buffer for its own layout).
    fn ensure_in_buf(&mut self) -> (Buf, usize) {
        let need = self.required_in_buf_bytes();
        if self.in_buf.is_none() || need > self.in_buf_bytes {
            self.in_buf = Some(self.rt.buf(self.rt.device_buft(), need));
            self.in_buf_bytes = need;
        }
        (*self.in_buf.as_ref().expect("in_buf"), self.in_buf_bytes)
    }

    /// The pinned `in_pin` mirror has to hold one packed step input block:
    /// assert it while building the graph cache, where `in_span` is known.
    fn check_in_span(&self, span: usize) {
        let cap = in_pin_bytes_for_ctx(self.max_ctx_usize());
        assert!(span <= cap,
            "step input span {span} B exceeds the {cap} B pinned in_pin mirror at max_ctx={}",
            self.max_ctx);
    }

    /// Raw pointers into `sid` (argmax buf, readback, mirrors, event) —
    /// copied out so no `&mut self` borrow persists across kernel launches.
    fn sid_parts(&mut self) -> SidParts {
        let s = self.sid_bufs();
        SidParts {
            am: s.am.dev_ptr(),
            ctr: unsafe { (s.am.dev_ptr() as *mut u32).add(8 + 2 * 128) },
            out: s.out_pin.host,
            inp: [s.in_pin[0].host, s.in_pin[1].host],
            emb: s.emb_pin.host,
            ev: s.ev,
        }
    }
    /// Pos whose pos-dep inputs are marshaled in `in_pin` (`i64::MIN` = none).
    fn marshaled(&self) -> i64 {
        self.sid.as_ref().map_or(i64::MIN, |s| s.marshaled)
    }
    /// Record the pos the `in_pin` mirror now holds (or `i64::MIN`).
    fn set_marshaled(&mut self, v: i64) {
        if let Some(s) = self.sid.as_mut() { s.marshaled = v; }
    }

    fn queued(&mut self) -> i64 {
        self.sid.as_mut().map_or(i64::MIN, |s| s.queued)
    }

    fn set_queued(&mut self, v: i64) {
        if let Some(s) = self.sid.as_mut() { s.queued = v; }
    }

    /// Marshal the pos-dependent inputs into the pinned `in_buf` mirror.
    /// `ids` is written by the caller once the token id is known; the
    /// sink_zero region stays zeroed since buffer init.
    fn marshal_inputs(&self, s: &Step, offs: &[usize; 11], pos: i64, dst: *mut u8) {
        // SAFETY: the caller passes the `in_pin` mirror for `pos`, and
        // `check_in_span` proved at build time that its `in_span` covers every
        // offset in `offs` at the tensor's full width.
        unsafe {
            (dst.add(offs[1]) as *mut i32).write(pos as i32);
            (dst.add(offs[2]) as *mut i32).write(pos as i32);
            (dst.add(offs[3]) as *mut i32).write(self.swa_kv_idx(pos) as i32);
            let nfr = pos + 1;
            let nsr = self.swa_positions(pos + 1);
            if s.dyn_nkv {
                (dst.add(offs[9]) as *mut i32).write(nfr as i32);
                (dst.add(offs[10]) as *mut i32).write(nsr as i32);
            }
            // Dynamic mode rewrites exactly the written rows, the padded
            // fallback the whole fixed-width vector.
            let n_full = if s.dyn_nkv { nfr } else { s.cap_full };
            let n_swa = if s.dyn_nkv { nsr } else { s.cap_swa };
            if !s.direct_relbias {
                let rf = std::slice::from_raw_parts_mut(dst.add(offs[4]).cast::<i32>(),
                    usize::try_from(n_full).expect("n_kv fits usize"));
                self.fill_rel_pos(rf, false, pos, nfr);
                let rs = std::slice::from_raw_parts_mut(dst.add(offs[5]).cast::<i32>(),
                    usize::try_from(n_swa).expect("n_kv fits usize"));
                self.fill_rel_pos(rs, true, pos, nsr);
            }
            if s.dyn_nkv {
                if self.swa_oracle {
                    // Non-zero mask bytes reach the device input buffer below:
                    // the one-shot direct-relbias zeroing is stale after this.
                    self.relbias_zeroed.set((0, 0, 0, 0));
                    let ms = std::slice::from_raw_parts_mut(dst.add(offs[7]).cast::<f32>(),
                        usize::try_from(nsr + 1).expect("n_kv + 1 fits usize"));
                    self.fill_mask(ms, true, pos, nsr);
                }
            } else {
                self.relbias_zeroed.set((0, 0, 0, 0));
                let mf = std::slice::from_raw_parts_mut(dst.add(offs[6]).cast::<f32>(),
                    usize::try_from(s.n_kv_full_pad + 1).expect("n_kv + 1 fits usize"));
                self.fill_mask(mf, false, pos, nfr);
                let ms = std::slice::from_raw_parts_mut(dst.add(offs[7]).cast::<f32>(),
                    usize::try_from(s.n_kv_swa_pad + 1).expect("n_kv + 1 fits usize"));
                self.fill_mask(ms, true, pos, nsr);
            }
        }
    }

    /// Device argmax of the step logits: 4 B readback instead of the full
    /// [vocab] DtoH. Bit-identical to host `max_by(total_cmp)` (same key
    /// order, same last-max tiebreak).
    fn read_argmax(&mut self, gc: &StepCache) -> u32 {
        let sp = self.sid_parts();
        let (nv, cap, ne) = (self.cfg.vocab_unpadded as usize, self.cfg.softcap, self.cfg.n_embd as usize);
        unsafe {
            inkwell_cuda::set_stream(inkwell_ggml::cuda_stream());
            if let Some((w, x_dev, y_dev)) = self.out_head.as_mut() {
                // own-head: normed activations -> host-launched IQ4_XS mmvq
                let mut scratch = self.host_scratch.borrow_mut();
                let normed = scratch.row(ne);
                t::get(gc.out, normed.as_mut_ptr().cast(), 0, ne * 4);
                x_dev.write(normed);
                inkwell_cuda::mmvq_iq4_xs_moe(
                    w.dev_ptr(), x_dev.dev_ptr(), y_dev, self.cfg.vocab as usize, ne, ne, 1);
                inkwell_cuda::softcap(y_dev, cap);
                inkwell_cuda::argmax_async(y_dev.dev_ptr(), nv, sp.am.cast(), sp.ctr);
            } else {
                inkwell_cuda::argmax_async(inkwell_ggml::tensor_data(gc.out.0),
                    nv, sp.am.cast(), sp.ctr);
            }
            inkwell_cuda::memcpy_d2h_async(sp.out.cast(), sp.am, 4);
            inkwell_cuda::event_record(sp.ev, inkwell_ggml::cuda_stream());
            inkwell_cuda::event_sync(sp.ev);
            *(sp.out as *const u32)
        }
    }

    /// Decode one step and return the greedy token id.
    /// Fast path: packed pinned input upload + async sched compute + device
    /// argmax (4 B readback) + pos-dep marshal of the next step overlapped
    /// with the GPU. `INKWELL_NO_GARGMAX` restores the Vec logits read-back
    /// + host argmax; `INKWELL_NO_ASYNCSTEP` restores the per-tensor synced
    /// uploads + blocking sched compute (device argmax is kept).
    ///
    /// # Panics
    /// On sched compute failure.
    pub fn step_id(&mut self, id: u32, pos: i64) -> u32 {
        self.check_ctx_span(pos, 1, "decode");
        static NO_GA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *NO_GA.get_or_init(|| std::env::var_os("INKWELL_NO_GARGMAX").is_some()) {
            return host_argmax(&self.step_impl(id, pos, true));
        }
        static CACHING: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *CACHING.get_or_init(|| std::env::var_os("INKWELL_NO_GCACHE").is_none()) {
            if let Some(gc) = self.step_gcache.take() {
                if step_shape_match(&gc.step, pos, self.max_ctx, self.swa_capacity()) && gc.has_head {
                    let r = self.step_id_cached(id, pos, &gc);
                    self.step_gcache = Some(gc);
                    return r;
                }
                self.step_gcache = Some(gc);
            }
        }
        self.set_queued(i64::MIN);
        host_argmax(&self.step_impl(id, pos, true))
    }

    /// Stage one token's inputs into the pinned input mirror and publish them
    /// to the device input buffer.
    ///
    /// The mirror is double buffered on `pos & 1`; `marshal_inputs` refreshes
    /// the pos-dependent fields only when the mirror does not already hold
    /// `pos`. The embedding row is dequantised into the mirror itself unless
    /// `embd_off` is `usize::MAX`, which needs the separate staging buffer.
    ///
    /// Returns the instants taken after marshaling, after the embedding row and
    /// after the async upload, for the `stepprof` breakdown.
    fn stage_pinned_inputs(&mut self, id: u32, pos: i64, gc: &StepCache)
        -> [std::time::Instant; 3] {
        let sp = self.sid_parts();
        let cur_pin = sp.inp[(pos & 1) as usize];
        if self.marshaled() != pos {
            self.marshal_inputs(&gc.step, &gc.in_offs, pos, cur_pin);
        }
        unsafe { (cur_pin.add(gc.in_offs[0]) as *mut i32).write(id as i32) };
        let after_marshal = std::time::Instant::now();
        let row = if gc.embd_off == usize::MAX {
            sp.emb as *mut f32
        } else {
            unsafe { cur_pin.add(gc.embd_off) as *mut f32 }
        };
        unsafe { dequant_embd_row(self.embd_src, self.embd_rows, id, row, self.cfg.n_embd as usize) };
        let after_embd = std::time::Instant::now();
        unsafe {
            inkwell_cuda::set_stream(inkwell_ggml::cuda_stream());
            let base = inkwell_ggml::ink_buf_base(self.in_buf.as_ref().expect("in_buf").ptr().0);
            inkwell_cuda::memcpy_h2d_async(base, cur_pin.cast_const().cast(), gc.in_span);
            if gc.embd_off == usize::MAX {
                inkwell_cuda::memcpy_h2d_async(
                    inkwell_ggml::tensor_data(self.embd_row.0),
                    sp.emb.cast_const().cast(), self.cfg.n_embd as usize * 4);
            }
        }
        [after_marshal, after_embd, std::time::Instant::now()]
    }

    /// Cached prompt-state step. The graph ends at the normed hidden state, so
    /// neither the lm_head nor any logit readback runs. The blocking compute is
    /// deliberate: it makes reuse of the pinned input mirror safe without the
    /// speculative generation pipeline.
    fn step_prompt_cached(&mut self, id: u32, pos: i64, gc: &StepCache) {
        let _marks = self.stage_pinned_inputs(id, pos, gc);
        self.issue_moe_prefetch(pos);
        unsafe {
            assert_eq!(inkwell_ggml::ink_sched_compute(self.sched.0, gc.graph.0), 0,
                "prompt sched compute");
            self.dump_all();
        }
        self.set_marshaled(pos);
        self.set_queued(i64::MIN);
    }

    /// Teacher-forced prompt/state step with the lm_head omitted. This is used
    /// only for rows whose logits are never consumed; state updates are the
    /// same graph nodes in the same order.
    pub fn step_prompt_state(&mut self, id: u32, pos: i64) {
        self.check_ctx_span(pos, 1, "prompt decode");
        static CACHING: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let caching = *CACHING.get_or_init(|| std::env::var_os("INKWELL_NO_GCACHE").is_none());
        if caching {
            if let Some(gc) = self.step_gcache.take() {
                if step_shape_match(&gc.step, pos, self.max_ctx, self.swa_capacity()) && !gc.has_head {
                    self.step_prompt_cached(id, pos, &gc);
                    self.step_gcache = Some(gc);
                    return;
                }
                self.step_gcache = Some(gc);
            }
        }
        self.set_queued(i64::MIN);
        let _ = self.step_impl_mode(id, pos, false, true, false);
    }

    /// Drop the prompt-shaped cache before generation builds/uses the headed graph.
    pub fn clear_step_cache(&mut self) {
        self.step_gcache = None;
        // nothing can replay the dropped graph, so its custom-op userdata goes
        self.userdata.clear();
        self.set_queued(i64::MIN);
        self.set_marshaled(i64::MIN);
    }


    /// Gcache-hit step returning the greedy id (see [`Self::step_id`]).
    fn step_id_cached(&mut self, id: u32, pos: i64, gc: &StepCache) -> u32 {
        static NO_AS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof = prof_enabled();
        if *NO_AS.get_or_init(|| std::env::var_os("INKWELL_NO_ASYNCSTEP").is_some()) {
            // killswitch: per-tensor synced uploads + blocking sched compute
            self.upload_step_inputs(&gc.step, id, pos);
            self.upload_embd_row(id);
            self.issue_moe_prefetch(pos);
            unsafe {
                assert_eq!(inkwell_ggml::ink_sched_compute(self.sched.0, gc.graph.0), 0, "sched compute");
                self.dump_all();
            }
            let token = self.read_argmax(gc);
            self.dump_head_record(pos, token, gc.head_in, gc.out, None);
            return token;
        }
        let tb0 = std::time::Instant::now();
        let detailed = stepprof_enabled();
        let sp = self.sid_parts();
        let already = self.queued() == pos;
        let mut tp1 = tb0;
        let mut tp2 = tb0;
        let mut tp3 = tb0;
        let mut tp4 = tb0;
        if !already {
            let [m1, m2, m3] = self.stage_pinned_inputs(id, pos, gc);
            tp1 = m1;
            tp2 = m2;
            tp3 = m3;
            if prof { eprintln!("PROF build={:.1}ms", tb0.elapsed().as_secs_f64() * 1e3); }
            let t0 = std::time::Instant::now();
            self.issue_moe_prefetch(pos);
            tp4 = std::time::Instant::now();
            unsafe {
                assert_eq!(
                    inkwell_ggml::ink_sched_compute_async(self.sched.0, gc.graph.0), 0,
                    "sched compute async");
                self.dump_all();
            }
            if prof { eprintln!("PROF compute={:.1}ms", t0.elapsed().as_secs_f64() * 1e3); }
        }
        let tp5 = std::time::Instant::now();
        // queue argmax + 4B readback after the replay, then marshal the next
        // step's pos-dep inputs while the GPU is still busy (single pinned
        // buf: this step's copy already ran before the graph).
        let next = pos + 1;
        let premarshal = step_shape_match(&gc.step, next, self.max_ctx, self.swa_capacity());
        unsafe {
            inkwell_cuda::set_stream(inkwell_ggml::cuda_stream());
            if self.out_head.is_none() {
                inkwell_cuda::argmax_async(inkwell_ggml::tensor_data(gc.out.0),
                    self.cfg.vocab_unpadded as usize, sp.am.cast(), sp.ctr);
                inkwell_cuda::memcpy_d2h_async(sp.out.cast(), sp.am, 4);
                inkwell_cuda::event_record(sp.ev, inkwell_ggml::cuda_stream());
            }
        }
        let tp6 = std::time::Instant::now();
        static NO_PIPE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let no_pipe = *NO_PIPE.get_or_init(|| std::env::var_os("INKWELL_NO_PIPESTEP").is_some());
        let prefetch_active = self.moe_args_exl3.iter().any(|a|
            a.cache.as_ref().map_or(false, |c| c.prefetch.is_some()));
        let (_, ty, stride) = self.embd_src;
        let dev_resolve = ty == -2 && !self.embd_dev.is_null();
        let pipeline = premarshal && !no_pipe && gc.embd_off != usize::MAX
            && gc.input_copy_len.is_some()
            && self.out_head.is_none() && !prefetch_active && dev_resolve;
        if pipeline {
            let next_pin = sp.inp[(next & 1) as usize];
            let copy_len = gc.input_copy_len.expect("pipeline requires a packed input span");
            self.marshal_inputs(&gc.step, &gc.in_offs, next, next_pin);
            unsafe {
                inkwell_cuda::set_stream(inkwell_ggml::cuda_stream());
                let base = inkwell_ggml::ink_buf_base(self.in_buf.as_ref().expect("in_buf").ptr().0);
                inkwell_cuda::memcpy_h2d_async(base, next_pin.cast_const().cast(), copy_len);
                let b = base as *mut u8;
                inkwell_cuda::pipe_resolve_async(
                    sp.am.cast(), self.embd_dev.cast_const(), stride,
                    b.add(gc.in_offs[0]).cast(), b.add(gc.embd_off).cast(), 1);
                assert_eq!(
                    inkwell_ggml::ink_sched_compute_async(self.sched.0, gc.graph.0), 0,
                    "pipelined sched compute async");
            }
            self.set_queued(next);
            self.set_marshaled(next);
        } else {
            self.set_queued(i64::MIN);
            if premarshal {
                self.marshal_inputs(&gc.step, &gc.in_offs, next, sp.inp[(next & 1) as usize]);
                self.set_marshaled(next);
            } else {
                self.set_marshaled(i64::MIN);
            }
        }
        let tp7 = std::time::Instant::now();
        if self.out_head.is_some() {
            // own-head needs host launches: sync then take the slow read path
            inkwell_cuda::DevBuf::sync();
            let token = self.read_argmax(gc);
            self.dump_head_record(pos, token, gc.head_in, gc.out, None);
            return token;
        }
        unsafe { inkwell_cuda::event_sync(sp.ev) };
        let tp8 = std::time::Instant::now();
        if detailed {
            stepprof_push(StepProfRow {
                marshal: stepprof_dur(tb0, tp1),
                embd: stepprof_dur(tp1, tp2),
                h2d: stepprof_dur(tp2, tp3),
                prefetch: stepprof_dur(tp3, tp4),
                sched: stepprof_dur(tp4, tp5),
                tailq: stepprof_dur(tp5, tp6),
                premarshal: stepprof_dur(tp6, tp7),
                wait: stepprof_dur(tp7, tp8),
                total: stepprof_dur(tb0, tp8),
            });
        }
        let token = unsafe { *(sp.out as *const u32) };
        self.dump_head_record(pos, token, gc.head_in, gc.out, None);
        token
    }
}

/// Raw pointers into [`SidBufs`], copied out of the `&mut self` borrow.
struct SidParts {
    /// argmax device buf base
    am: *mut std::ffi::c_void,
    /// ticket counter (u32 index 8+2*128)
    ctr: *mut u32,
    /// 4 B readback pinned buf
    out: *mut u8,
    /// in_buf mirror pinned bufs (parity by pos)
    inp: [*mut u8; 2],
    /// embd row staging pinned buf
    emb: *mut u8,
    /// readback event
    ev: *mut std::ffi::c_void,
}

/// Pinned/device side buffers for `Runner::step_id`.
#[derive(Debug)]
struct SidBufs {
    /// argmax device buf: [0..2] final {idx,key}, [8..264] block partials,
    /// ticket ctr at u32 index 8+2*128
    am: inkwell_cuda::DevBuf,
    /// 4 B argmax readback
    out_pin: inkwell_cuda::PinnedBuf,
    /// mirror of the `in_buf` input block (packed single HtoD), parity by
    /// pos so next-step marshaling can't race this step's async copy
    in_pin: [inkwell_cuda::PinnedBuf; 2],
    /// dequantized embd row staging (one async HtoD)
    emb_pin: inkwell_cuda::PinnedBuf,
    /// argmax readback completion event
    ev: *mut std::ffi::c_void,
    /// pos whose pos-dep inputs are already marshaled in `in_pin`
    marshaled: i64,
    /// pos whose graph is already enqueued by the decode pipeline
    queued: i64,
}

/// Host-side greedy argmax (the pre-`step_id` selection rule).
fn host_argmax(l: &[f32]) -> u32 {
    l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32)
}

/// Host-dequantize embedding row `id` into `row` (`n_embd` f32).
///
/// `embd` is `(table base, ggml type, bytes per row)`; `ty == -2` marks the
/// bf16 rows of the safetensors path, anything else goes through ggml's
/// dequantizer. `n_embd` is the row width taken from the config, so a model
/// with a different width cannot overrun the caller's row buffer.
///
/// # Safety
/// `row` must be writable for `n_embd` f32 and `embd.0` must point at
/// `rows * stride` readable bytes.
///
/// # Panics
/// When `id` is outside the table: a corrupt token id must panic here instead
/// of reading past the mmap.
unsafe fn dequant_embd_row(
    embd: (*const u8, i32, usize), rows: usize, id: u32, row: *mut f32, n_embd: usize,
) {
    let (src, ty, stride) = embd;
    let id = id as usize;
    assert!(id < rows, "token id {id} outside the {rows}-row embedding table");
    assert!(stride >= n_embd * 2 || ty != -2,
        "embedding row stride {stride} B is shorter than the {n_embd}-wide bf16 row");
    if ty == -2 {
        // bf16 rows (safetensors path)
        let s = unsafe { src.add(id * stride) } as *const u16;
        for i in 0..n_embd {
            unsafe { *row.add(i) = f32::from_bits(u32::from(*s.add(i)) << 16) };
        }
    } else {
        let rc = unsafe {
            inkwell_ggml::ink_dequant(ty, src.add(id * stride).cast(), row,
                i64::try_from(n_embd).expect("n_embd fits i64"))
        };
        assert_eq!(rc, 0, "dequant embd row");
    }
}

// ============ spec-decode verify: ntok=8 block forward ============


#[cfg(test)]
mod graph_lifetime_tests {
    use super::load::bf16_to_f32_t;
    use super::prefill::{pf_mix_banks, PF_MIX_MAX_STATES};
    use super::{in_buf_bytes_for_ctx, in_pin_bytes_for_ctx, relbias_mask_key, UserDataArena, NT};

    /// `bf16_to_f32_t` widens exactly (a 16-bit shift) and transposes
    /// `[r, c]` -> `[c, r]`. It widens row by row now, so a non-square shape is
    /// what proves the row stride and the scatter are still right.
    #[test]
    fn bf16_to_f32_transposes_a_non_square_matrix_exactly() {
        let (r, c) = (3usize, 5usize);
        let mut d = vec![0u8; r * c * 2];
        for i in 0..r * c {
            // Distinct bit patterns incl. sign, subnormal, max-finite and NaN.
            let bump = u16::try_from(i).expect("test matrix fits u16").wrapping_mul(7);
            let bits: u16 = [0x3f80u16, 0xbf00, 0x0001, 0x7f7f, 0x8000][i % 5].wrapping_add(bump);
            d[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
        }
        let got = bf16_to_f32_t(&d, &[r as u64, c as u64]);
        assert_eq!(got.len(), r * c * 4);
        for a in 0..r {
            for b in 0..c {
                let src = (a * c + b) * 2;
                let bits = u32::from(d[src]) | (u32::from(d[src + 1]) << 8);
                let want = f32::from_bits(bits << 16).to_bits();
                let off = (b * r + a) * 4; // transposed: [c, r]
                let got = u32::from_le_bytes([got[off], got[off + 1], got[off + 2], got[off + 3]]);
                assert_eq!(got, want, "src [{a}][{b}] -> dst [{b}][{a}]");
            }
        }
    }

    /// Byte span of one `step` input block: the 11 graph inputs (256-aligned
    /// each) followed by the packed embedding row, exactly as `step` lays it
    /// out. `max_ctx`/`cap_swa` are the worst-case row counts.
    fn step_input_span(max_ctx: usize, cap_swa: usize) -> usize {
        let inputs: [usize; 12] = [
            4, 4, 4, 4, 4, 4, // ids, pos, kv idx full/swa, dyn n_kv x2
            4 * max_ctx, 4 * cap_swa, // rel_pos full/swa (i32)
            4 * (max_ctx + 1), 4 * (cap_swa + 1), // mask full/swa (f32)
            96,       // sink_zero [1,1,8,3]
            2304 * 4, // embedding row
        ];
        let mut o = 0usize;
        for n in inputs {
            let off = (o + 255) & !255;
            o = off + n;
        }
        o
    }

    /// Byte span of one `step_block` input block: batched embedding + tau, then
    /// per token the two kv indices and the rel_pos/mask pair of both layers.
    fn step_block_input_span(max_ctx: usize, cap_swa: usize) -> usize {
        let mut o = 0usize;
        let mut add = |n: usize| {
            let off = (o + 255) & !255;
            o = off + n;
        };
        add(2304 * 4 * NT);
        add(4 * NT);
        for _ in 0..NT {
            add(4);
            add(4);
            for nk in [cap_swa, max_ctx] {
                add(4 * nk);
                add(4 * (nk + 1));
            }
        }
        o
    }

    /// One shared `in_buf` feeds both input layouts. Its old fixed sizes
    /// (16 MiB in `step`, 8 MiB in `step_block`) silently overran at high
    /// context; the sizing helper must cover both through 1M tokens.
    #[test]
    fn in_buf_sizing_covers_step_and_step_block_up_to_1m_ctx() {
        for max_ctx in [256usize, 4096, 65_536, 131_072, 1_048_576] {
            for cap_swa in [4096.min(max_ctx), max_ctx] {
                let got = in_buf_bytes_for_ctx(max_ctx, cap_swa);
                assert_eq!(got % (1 << 20), 0, "whole MiB at max_ctx={max_ctx}");
                assert!(got >= step_input_span(max_ctx, cap_swa),
                    "step span exceeds in_buf at max_ctx={max_ctx} cap_swa={cap_swa}");
                assert!(got >= step_block_input_span(max_ctx, cap_swa),
                    "step_block span exceeds in_buf at max_ctx={max_ctx} cap_swa={cap_swa}");
            }
        }
        // the exact cases the hardcoded buffers overflowed
        assert!(in_buf_bytes_for_ctx(1_048_576, 4096) > 16 << 20);
        assert!(in_buf_bytes_for_ctx(131_072, 131_072) > 8 << 20);
    }

    /// The step input block is 4 B/token for `rel_pos_full` and 4 B/token for
    /// `mask_full`, plus the same pair for the sliding window (never wider than
    /// `max_ctx`). The old flat 1 MiB pinned mirror overflowed at 128k.
    #[test]
    fn in_pin_mirror_fits_the_step_input_span() {
        for (max_ctx, want) in [(4096usize, 1usize << 20), (65_536, 2 << 20),
                                (131_072, 3 << 20), (262_144, 5 << 20)] {
            let got = in_pin_bytes_for_ctx(max_ctx);
            assert_eq!(got, want, "max_ctx={max_ctx}");
            assert_eq!(got % (1 << 20), 0, "whole MiB at max_ctx={max_ctx}");
            assert!(got > 16 * max_ctx,
                "must exceed the four 4 B/token vectors: {got} vs {}", 16 * max_ctx);
        }
        // the 128k case that broke the hardcoded 1 MiB buffer
        assert!(in_pin_bytes_for_ctx(131_072) > 1 << 20);
        assert!(in_pin_bytes_for_ctx(262_144) > in_pin_bytes_for_ctx(131_072));
        // 4k needs less than a MiB but still gets a usable single-MiB mirror
        assert!(in_pin_bytes_for_ctx(4096) > 16 * 4096);
    }

    /// The prefill mix kernels index `PfMixStates.p[8]` with `rows` while the
    /// launcher copies at most 8 pointers, so a taller residual stack has to be
    /// capped on the host: newest blocks first, one slot left for `cur`.
    #[test]
    fn pf_mix_banks_caps_the_residual_stack() {
        let (_, n) = pf_mix_banks(&[]);
        assert_eq!(n, 0, "no blocks: only `cur` is mixed");

        let (names, n) = pf_mix_banks(&[0, 1, 2]);
        assert_eq!(&names[..n], &["blk2", "blk1", "blk0"], "newest block first");

        // a stack taller than the kernel array (`attn_res_block_size = 1`
        // reaches 24 blocks) keeps only the newest slots
        let tall: Vec<usize> = (0..24).map(|i| i % 4).collect();
        let (names, n) = pf_mix_banks(&tall);
        assert_eq!(n, PF_MIX_MAX_STATES - 1, "one slot is reserved for `cur`");
        assert_eq!(names[..n], ["blk3", "blk2", "blk1", "blk0", "blk3", "blk2", "blk1"]);
    }

    /// `keep` must hand out heap addresses that survive the arena growing, and
    /// `clear` must drop everything so a rebuild starts from an empty arena.
    #[test]
    fn userdata_arena_keeps_addresses_stable_until_cleared() {
        struct Arg(u64);
        let arena = UserDataArena::default();
        let mut ptrs = Vec::new();
        for v in 0..64u64 {
            let p = arena.keep(Arg(v));
            unsafe { assert_eq!((*p).0, v) };
            ptrs.push(p);
        }
        assert_eq!(arena.len(), 64);
        // every push may have reallocated the Vec of boxes; the boxes themselves
        // must not have moved, because the graph holds their raw addresses
        for (v, p) in ptrs.iter().enumerate() {
            let q: *mut Arg = *p;
            unsafe { assert_eq!((*q).0, v as u64, "userdata {v} moved while the arena grew") };
        }
        arena.clear();
        assert_eq!(arena.len(), 0);
        // reusing a cleared arena keeps working
        let p = arena.keep(Arg(7));
        unsafe { assert_eq!((*p).0, 7) };
        assert_eq!(arena.len(), 1);
    }

    /// The direct-relbias key must distinguish the same device address with a
    /// different mask length: a rebuild at a larger `max_ctx` reuses the address.
    #[test]
    fn relbias_zeroed_key_covers_mask_lengths() {
        let same_ptr_short = relbias_mask_key((0x1000, 65_540), (0x2000, 4100));
        let same_ptr_long = relbias_mask_key((0x1000, 131_076), (0x2000, 4100));
        assert_ne!(same_ptr_short, same_ptr_long,
            "a longer mask at the same pointer must re-zero");
        assert_eq!(same_ptr_short, relbias_mask_key((0x1000, 65_540), (0x2000, 4100)),
            "equal keys must not re-zero every step");
        let other_swa = relbias_mask_key((0x1000, 65_540), (0x3000, 4100));
        assert_ne!(same_ptr_short, other_swa, "swa pointer is part of the key");
    }
}
