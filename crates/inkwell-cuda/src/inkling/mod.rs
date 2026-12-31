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

/// K8V4 rotation and `PatternKV-V4` buffers passed to K8V4 prep and attention kernels.
#[derive(Debug, Clone, Copy)]
pub struct K8v4Quality<'a> {
    /// Apply normalized `H128` to keys before INT8 quant and to queries before attention.
    pub hk_rot: bool,
    /// Apply normalized `H128` to values before UINT4 quant and inverse `H128` to attention output.
    pub hv_rot: bool,
    /// Mined `PatternKV-V4` centroids (`[hkv][16][128]` f32).
    pub pkv_pat: Option<&'a DeviceSlice>,
    /// Per-row `PatternKV-V4` pattern ids (`[hkv][cap]` u8; `255` = raw V).
    pub pkv_idx: Option<&'a DeviceSlice>,
    /// Per-head active pattern counts (`[hkv]` i32).
    pub pkv_npat: Option<&'a DeviceSlice>,
}

impl Default for K8v4Quality<'_> {
    fn default() -> Self {
        Self {
            hk_rot: true,
            hv_rot: true,
            pkv_pat: None,
            pkv_idx: None,
            pkv_npat: None,
        }
    }
}

/// KV cache payload format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvFormat {
    /// IEEE binary16, the exact default.
    F16,
    /// `E4M3FN`: 4 exponent bits, 3 mantissa, saturating at 448.
    E4M3,
    /// K8V4 + H128-V4: symmetric int8 keys, H128-rotated packed uint4 values,
    /// and 6 fp16 metadata values per row (`[ksc0, ksc1, vsc0, vmn0, vsc1, vmn1]`).
    K8V4,
}

impl KvFormat {
    /// ABI id matching `INK_KV_*` in `kernels/include/inkling.h`.
    #[must_use]
    pub fn id(self) -> i32 {
        match self {
            Self::F16 => 0,
            Self::E4M3 => 1,
            Self::K8V4 => 2,
        }
    }

    /// Bytes per head-dim element for keys in this format.
    #[must_use]
    pub fn elem_bytes(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::E4M3 | Self::K8V4 => 1,
        }
    }

    /// Bytes of one key head row (`HEAD_DIM` elements).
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

/// Strides of one attention view: K/V/meta in bytes (format dependent), Q and
/// bias in f32 elements. The byte form is what lets the same kernel read FP16,
/// E4M3, and K8V4 rows.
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
    /// K8V4 metadata row stride, bytes (`0` for F16/E4M3).
    pub m_s1: usize,
    /// K8V4 metadata head stride, bytes (`0` for F16/E4M3).
    pub m_s2: usize,
    /// Q head stride, f32 elements.
    pub q_s2: usize,
    /// Bias head stride, f32 elements.
    pub b_s2: usize,
}

impl AttnStrides {
    /// Strides for a `[n_kv][n_kv_head][HEAD_DIM]` KV cache (fp16 halves or
    /// E4M3 bytes per element, or K8V4 int8 K / packed uint4 V / 6 fp16 meta),
    /// a `[nh][HEAD_DIM]` query and a `[n_kv][nh]` bias: the layout the decode
    /// kernels address as `K[row * k_s1 + head * k_s2 + dim]`.
    #[must_use]
    pub fn contiguous(fmt: KvFormat, n_kv_head: usize, nh: usize) -> Self {
        if fmt == KvFormat::K8V4 {
            let k_head = HEAD_DIM;
            let v_head = HEAD_DIM / 2;
            let m_head = 6 * 2;
            return Self {
                k_s1: n_kv_head * k_head,
                k_s2: k_head,
                v_s1: n_kv_head * v_head,
                v_s2: v_head,
                m_s1: n_kv_head * m_head,
                m_s2: m_head,
                q_s2: HEAD_DIM,
                b_s2: nh,
            };
        }
        let (row, head) = (n_kv_head * fmt.row_bytes(), fmt.row_bytes());
        Self {
            k_s1: row,
            k_s2: head,
            v_s1: row,
            v_s2: head,
            m_s1: 0,
            m_s2: 0,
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

mod ffi;
mod spec_ffi;
use ffi::{inkwell_attn_qkvr_prep, inkwell_ctrl_triad, inkwell_ctrl_one, inkwell_attn_decode_gqa3_exact, inkwell_attn_decode_splitw, inkwell_attn_decode_reduce, inkwell_flash_prefill_gqa3, inkwell_attn_v8_init, inkwell_attn_v8_launch_ex, inkwell_attn_v8_release_stream, inkwell_prefill_attn_wide, inkwell_prefill_attn_wide_fp32, inkwell_kv_append_f16, inkwell_kv_append_e4m3, inkwell_kv_write_batch_f16, inkwell_kv_write_batch_e4m3, inkwell_kv_quant_e4m3, inkwell_softcap, inkwell_clip, inkwell_clip_l2, inkwell_kv_sconv, inkwell_mix_ptrs, inkwell_mix_ptrs_dev, inkwell_mix_launch, inkwell_mix_dev_launch, inkwell_ctrl_apply, inkwell_gf_apply, inkwell_rmsnorm_mul3, inkwell_rmsnorm_mul3_launch, inkwell_gate_router_fused, inkwell_loopcd};

mod attention;
pub(crate) use attention::release_attn_v8_stream;
pub use attention::{attn_decode_exact, attn_decode_split, attn_decode, attn_v8_init, flash_prefill_gqa3, prefill_attn_wide, prefill_attn_wide_fp32, prefill_attn_wide_v8};

mod kv;
pub use kv::{kv_append, kv_write_batch, kv_quant_e4m3, softcap, loopcd, clip, clip_l2, kv_sconv};

mod mix;
pub use mix::{MIX_MAX_ROWS, mix_ptrs, mix_ptrs_dev};

mod attention_prep;
pub use attention_prep::{attn_qkvr_prep, SinkGather};

mod control;
pub use control::{ctrl_apply, gf_apply, CtrlTriadIo, ctrl_triad, ctrl_one, rmsnorm_mul3, rmsnorm_mul1, gate_router_fused};

pub mod spec;
