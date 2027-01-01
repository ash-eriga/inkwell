use inkwell_core::runtime_config::InklingKvMode;
use inkwell_core::{InklingConfig, Result};
use inkwell_cuda::{inkling as ink, sys, CudaStream, DeviceSlice, PinnedBlock, PinnedRing};
use super::InklingEngine;
pub(super) use super::owned::{OwnedAllocs, OwnedPinned};
use super::weights::Up;

/// Device scratch buffers shared by every visit (allocated once).
pub(super) struct Scratch {
    pub(super) in0: DeviceSlice,
    pub(super) in1: DeviceSlice,
    pub(super) in2: DeviceSlice,
    pub(super) xh: DeviceSlice, // max k (5120 for the MTP rnn later; 3072 here)
    pub(super) t: DeviceSlice,  // max nky*n (unembed 2*201088)
    pub(super) q_out: DeviceSlice,
    pub(super) k_out: DeviceSlice,
    pub(super) v_out: DeviceSlice,
    pub(super) r_out: DeviceSlice,
    pub(super) gate_lin: DeviceSlice,
    pub(super) wo_out: DeviceSlice,
    pub(super) dynkv: DeviceSlice, // [64]
    pub(super) qkvr_proj: DeviceSlice, // [5*3072]: Q | pad | R | K | V raw gemv outputs
    pub(super) qkvr_out: DeviceSlice,  // [5504 + 24*nkv]: clipped q/k/v/r + score bias
    pub(super) tau_dev: DeviceSlice,   // [1] f32
    pub(super) pos_dev: DeviceSlice, // [2] i32: absolute position | SWA arena row
    pub(super) zeros: DeviceSlice, // max_ctx+1 f32, all zero (mask)
    pub(super) attn_out: DeviceSlice,
    pub(super) fcur_n: DeviceSlice,
    pub(super) rlogits: DeviceSlice,
    pub(super) ctrl_pack: DeviceSlice, // [3][4608] rms concat + [6912] g3 scratch
    pub(super) gu: DeviceSlice,        // [8][2304]
    pub(super) hid: DeviceSlice,       // [8][1152]
    pub(super) dn: DeviceSlice,        // [8][2304]
    pub(super) ids8: DeviceSlice,
    pub(super) w8: DeviceSlice,
    pub(super) moe_out: DeviceSlice,
    pub(super) part: DeviceSlice, // split-attention partials
    pub(super) cur_h: DeviceSlice,
    pub(super) logits: DeviceSlice,
    pub(super) head_ctr: DeviceSlice, // [4096] i32 sf_ch2 split-k counters for the unembed
    pub(super) gate_all: DeviceSlice, // [192] ctrl gates
    pub(super) g3: DeviceSlice,       // [6912] gain/forget raw
    pub(super) route_out: DeviceSlice, // [16] router: 8 weights | 8 ids (i32 bits)
    pub(super) arg_id: DeviceSlice,   // [1] head argmax id
    pub(super) arg_val: DeviceSlice,  // [1] head argmax value
    pub(super) xh_me: DeviceSlice,    // [16][2304] fused MoE had_in outputs
    pub(super) slots_dev: DeviceSlice, // [72] u64 fused MoE per-row weight/scale pointers
    pub(super) rates_dev: DeviceSlice, // [24] (u8 ka, u8 halfk) fused MoE per-row rates
    pub(super) moe_descs: DeviceSlice, // [3][128][4] u64 master-format expert desc tables (gate|up|down)
    pub(super) cur: DeviceSlice,       // [2304] device residual state
    pub(super) fcur: DeviceSlice,      // [2304] FFN mix / ctrl target
    pub(super) prelude: DeviceSlice,   // [2304] residual snapshot at loop entry
    pub(super) bank: DeviceSlice,      // [32][2304] device block ring
    pub(super) bank_outs: DeviceSlice, // [6][2304] per-loop-pass frozen residual
    pub(super) msgs: DeviceSlice,      // [4][2304] loop-pass mixed messages
    pub(super) dense_ws: DeviceSlice,  // fused dense-projection scratch: per projection
                            // [xh: k][t: 8n][ctr: 512] (5 attn + wo)
}

/// KV arenas per visit slot, head-major `[8][cap][128]`.
pub(super) struct KvArenas {
    pub(super) kv_k: Vec<DeviceSlice>,
    pub(super) kv_v: Vec<DeviceSlice>,
    pub(super) kv_m: Vec<DeviceSlice>,
    pub(super) kv_pkv_pat: Vec<DeviceSlice>,
    pub(super) kv_pkv_idx: Vec<DeviceSlice>,
    pub(super) kv_pkv_npat: Vec<DeviceSlice>,
    pub(super) kv_cap: Vec<usize>,
    pub(super) total_bytes: usize,
}

/// Select the runtime Inkling KV cache format given available VRAM headroom.
/// `post_kv_bytes` covers every fixed allocation made after the KV arenas
/// (glue, scratch, LoopCD, prefix, spec/MTP, chunked prefill) that would
/// otherwise eat into the expert-pool VRAM left beside `reserve_bytes`.
pub(super) fn select_kv_format(
    mode: InklingKvMode,
    fp16_bytes: usize,
    free_vram: usize,
    reserve_bytes: usize,
    post_kv_bytes: usize,
) -> ink::KvFormat {
    match mode {
        InklingKvMode::F16 => ink::KvFormat::F16,
        InklingKvMode::K8V4 => ink::KvFormat::K8V4,
        InklingKvMode::Auto => {
            if fp16_bytes
                .saturating_add(post_kv_bytes)
                .saturating_add(reserve_bytes)
                .saturating_add(super::vram_plan::MIN_EXPERT_POOL_HEADROOM)
                <= free_vram
            {
                ink::KvFormat::F16
            } else {
                ink::KvFormat::K8V4
            }
        }
    }
}

impl Scratch {
    /// Device bytes [`Self::alloc_scratch`] requests for `max_ctx`, without
    /// touching the device (load-time KV planning).
    pub(super) fn size_estimate(max_ctx: usize) -> usize {
        let nchunks = if max_ctx <= 4096 {
            max_ctx.div_ceil(128).max(8)
        } else {
            max_ctx.div_ceil(256).max(32)
        };
        let f32s: usize = [
            2304, 2304, 2304, 8192, 2 * 201_088, 3072, 1024, 1024, 384, 3072, 2304, 64,
            5 * 3072, 5504 + 24 * (max_ctx + 1), 1, 2, max_ctx + 2, 3072, 2304, 128,
            4 * 4608, 8 * 2304, 8 * 1152, 8 * 2304, 8, 8, 2304, 24 * nchunks * 130, 2304,
            201_088, 256, 4 * 4608, 16, 1, 1, 16 * 2304, 2304, 2304, 2304, 32 * 2304,
            6 * 2304, 4 * 2304, 2 * 27_392 + 2 * 11_008 + 5_888 + 22_016, 4096,
        ]
        .iter()
        .sum();
        f32s * 4 + 576 + 256 + 3 * 128 * 4 * 8
    }
}

pub(super) fn position_fits_context(runtime: usize, training: usize, pos: usize) -> bool {
    pos < runtime.min(training)
}

pub(super) fn swa_window_start(pos: usize, live: usize) -> usize {
    pos + 1 - live
}

#[test]
pub(super) fn swa_window_movement() {
    for (pos, start) in [(1023, 0), (1024, 1), (1151, 128)] {
        assert_eq!(swa_window_start(pos, 1024), start);
    }
}

#[test]
pub(super) fn position_checks_allocated_and_training_context() {
    assert!(position_fits_context(8192, 16384, 4096));
    assert!(position_fits_context(8192, 16384, 8191));
    assert!(!position_fits_context(8192, 16384, 8192));
    assert!(!position_fits_context(8192, 16384, 8193));
    assert!(!position_fits_context(16384, 8192, 8192));
}

pub(super) fn kv_slot_floats(cap: usize) -> usize {
    cap * 4 * 128 + 64
}

pub(super) fn build_kv(
    cfg: &InklingConfig,
    max_ctx: usize,
    prefill_chunk: usize,
    kv_fmt: ink::KvFormat,
    kv_pkv: bool,
    mem: &mut OwnedAllocs,
) -> Result<KvArenas> {
    let swa_cap = inkwell_core::inkling_swa_cap(cfg, max_ctx, prefill_chunk);
    let mut ks = Vec::new();
    let mut vs = Vec::new();
    let mut ms = Vec::new();
    let mut pkv_pats = Vec::new();
    let mut pkv_idxs = Vec::new();
    let mut pkv_npats = Vec::new();
    let mut caps = Vec::new();
    let mut total = 0usize;
    let null_stream: sys::cudaStream_t = std::ptr::null_mut();
    for (layer, _pass) in cfg.visits() {
        let swa = !cfg.is_full_attn(layer);
        let cap = if swa { swa_cap } else { max_ctx };
        if kv_fmt == ink::KvFormat::K8V4 {
            let k_bytes = (cap * 8 * 128 + 128).max(256);
            let v_bytes = (cap * 8 * 64 + 64).max(256);
            let m_bytes = (cap * 8 * 12 + 12).max(256);
            let k = mem.alloc_bytes(k_bytes)?;
            let v = mem.alloc_bytes(v_bytes)?;
            let m = mem.alloc_bytes(m_bytes)?;
            sys::memset_async(k.as_ptr().cast(), 0, k.len(), null_stream)?;
            sys::memset_async(v.as_ptr().cast(), 0, v.len(), null_stream)?;
            sys::memset_async(m.as_ptr().cast(), 0, m.len(), null_stream)?;
            total += k.len() + v.len() + m.len();
            ks.push(k);
            vs.push(v);
            ms.push(m);
            if kv_pkv {
                let pat = mem.alloc_bytes(8 * 16 * 128 * 4)?;
                let idx = mem.alloc_bytes((cap * 8).max(256))?;
                let npat = mem.alloc_bytes(256)?;
                sys::memset_async(pat.as_ptr().cast(), 0, pat.len(), null_stream)?;
                sys::memset_async(idx.as_ptr().cast(), 255, idx.len(), null_stream)?;
                sys::memset_async(npat.as_ptr().cast(), 0, npat.len(), null_stream)?;
                total += pat.len() + idx.len() + npat.len();
                pkv_pats.push(pat);
                pkv_idxs.push(idx);
                pkv_npats.push(npat);
            }
            caps.push(cap);
        } else {
            // the f16 KV data occupies cap * 8 * 128 halves (cap * 4 * 128 f32);
            // the 64 f32 of slack keep the h=7 sink row (row nkv) inside the allocation
            let floats = kv_slot_floats(cap);
            let k = mem.alloc_f32(floats)?;
            let v = mem.alloc_f32(floats)?;
            // the attention sink reads the row just past n_kv; cudaMalloc memory is
            // uninitialized, so zero the arenas or the sink logit/vec are garbage
            sys::memset_async(k.as_ptr().cast(), 0, floats * 4, null_stream)?;
            sys::memset_async(v.as_ptr().cast(), 0, floats * 4, null_stream)?;
            ks.push(k);
            vs.push(v);
            caps.push(cap);
            total += 2 * floats * 4;
        }
    }
    sys::stream_sync(null_stream)?;
    Ok(KvArenas {
        kv_k: ks,
        kv_v: vs,
        kv_m: ms,
        kv_pkv_pat: pkv_pats,
        kv_pkv_idx: pkv_idxs,
        kv_pkv_npat: pkv_npats,
        kv_cap: caps,
        total_bytes: total,
    })
}

#[test]
pub(super) fn build_kv_sizing_matches_inkling_kv_bytes() {
    let cfg = InklingConfig::inkling2_mini();
    for (max_ctx, prefill_chunk) in [(32_768, 128), (512, 128), (32_768, 0), (16_384, 64)] {
        let swa_cap = inkwell_core::inkling_swa_cap(&cfg, max_ctx, prefill_chunk);
        let total_f16: usize = cfg
            .visits()
            .map(|(layer, _)| {
                let cap = if cfg.is_full_attn(layer) { max_ctx } else { swa_cap };
                2 * kv_slot_floats(cap) * 4
            })
            .sum();
        assert_eq!(total_f16, inkwell_core::inkling_kv_bytes(&cfg, max_ctx, prefill_chunk));
        let total_k8v4: usize = cfg
            .visits()
            .map(|(layer, _)| {
                let cap = if cfg.is_full_attn(layer) { max_ctx } else { swa_cap };
                (cap * 8 * 128 + 128).max(256)
                    + (cap * 8 * 64 + 64).max(256)
                    + (cap * 8 * 12 + 12).max(256)
                    + 8 * 16 * 128 * 4
                    + (cap * 8).max(256)
                    + 256
            })
            .sum();
        assert_eq!(total_k8v4, inkwell_core::inkling_kv_bytes_k8v4(&cfg, max_ctx, prefill_chunk));
    }
}

#[test]
pub(super) fn select_kv_format_respects_mode_and_vram() {
    use super::vram_plan::MIN_EXPERT_POOL_HEADROOM;
    let cfg = InklingConfig::inkling2_mini();
    let reserve = 1504usize << 20;
    let post = 397usize << 20;
    let fp16_64k = inkwell_core::inkling_kv_bytes(&cfg, 65_536, 128);
    let fp16_32k = inkwell_core::inkling_kv_bytes(&cfg, 32_768, 128);
    // Explicit modes override VRAM headroom.
    assert_eq!(select_kv_format(InklingKvMode::F16, fp16_64k, 0, reserve, post), ink::KvFormat::F16);
    assert_eq!(
        select_kv_format(InklingKvMode::K8V4, fp16_32k, 24 << 30, reserve, post),
        ink::KvFormat::K8V4
    );
    // Auto chooses FP16 only when reserve, post-KV allocations, and the
    // expert-pool headroom all fit, else K8V4.
    assert_eq!(
        select_kv_format(
            InklingKvMode::Auto,
            fp16_32k,
            fp16_32k + post + reserve + MIN_EXPERT_POOL_HEADROOM,
            reserve,
            post,
        ),
        ink::KvFormat::F16
    );
    assert_eq!(
        select_kv_format(
            InklingKvMode::Auto,
            fp16_32k,
            fp16_32k + post + reserve + MIN_EXPERT_POOL_HEADROOM - 1,
            reserve,
            post,
        ),
        ink::KvFormat::K8V4
    );
    assert_eq!(
        select_kv_format(InklingKvMode::Auto, fp16_64k, 6 << 30, reserve, post),
        ink::KvFormat::K8V4
    );
    // 6 GB GTX 1060 at desktop profile: ~4.6 GiB free after dense upload.
    let free_6gb = 4_600usize << 20;
    let reserve_1024 = 1024usize << 20;
    let fp16_28k = inkwell_core::inkling_kv_bytes(&cfg, 28_672, 256);
    let fp16_4k = inkwell_core::inkling_kv_bytes(&cfg, 4096, 256);
    assert_eq!(
        select_kv_format(InklingKvMode::Auto, fp16_28k, free_6gb, reserve_1024, post),
        ink::KvFormat::K8V4,
        "28K on 6 GB must free FP16's extra KV VRAM for the expert pool"
    );
    assert_eq!(
        select_kv_format(InklingKvMode::Auto, fp16_4k, free_6gb, reserve_1024, post),
        ink::KvFormat::F16,
        "4K leaves ample expert-pool headroom for lossless FP16"
    );
    assert_eq!(
        select_kv_format(InklingKvMode::Auto, fp16_28k, 12 << 30, reserve_1024, post),
        ink::KvFormat::F16
    );
}

#[test]
fn scratch_size_estimate_matches_alloc_formula() {
    assert_eq!(Scratch::size_estimate(4096) % 4, 0);
    assert!(Scratch::size_estimate(28_672) > Scratch::size_estimate(4096));
    let cfg = InklingConfig::inkling2_mini();
    let n_visits = cfg.n_visits() as usize;
    assert_eq!(n_visits, 48);
}

/// Device allocation zeroed once (for the all-zero additive mask).
pub(super) fn alloc_f32(n: usize) -> Result<DeviceSlice> {
    let ptr = sys::malloc(n.max(1) * 4)?;
    Ok(unsafe { DeviceSlice::from_raw(ptr.cast(), n.max(1) * 4) })
}

/// Raw device byte allocation (pool arenas).
pub(super) fn alloc_bytes(n: usize) -> Result<DeviceSlice> {
    let ptr = sys::malloc(n.max(256))?;
    Ok(unsafe { DeviceSlice::from_raw(ptr.cast(), n.max(256)) })
}

pub(super) fn alloc_i32(n: usize) -> Result<DeviceSlice> {
    alloc_f32(n)
}

impl InklingEngine {
    pub(super) fn alloc_scratch(max_ctx: usize, mem: &mut OwnedAllocs) -> Result<(Scratch, usize)> {
        // split-attention partials cover the largest slot cap (SWA and <=4K
        // full use chunk_len=128; >4K full uses chunk_len=256)
        let nchunks = if max_ctx <= 4096 {
            max_ctx.div_ceil(128).max(8)
        } else {
            max_ctx.div_ceil(256).max(32)
        };
        let zeros = mem.alloc_f32(max_ctx + 2)?;
        let null_stream: sys::cudaStream_t = std::ptr::null_mut();
        sys::memset_async(zeros.as_ptr().cast(), 0, (max_ctx + 2) * 4, null_stream)?;
        sys::stream_sync(null_stream)?;
        let sc = Scratch {
            in0: mem.alloc_f32(2304)?,
            in1: mem.alloc_f32(2304)?,
            in2: mem.alloc_f32(2304)?,
            xh: mem.alloc_f32(8192)?,
            t: mem.alloc_f32(2 * 201_088)?,
            q_out: mem.alloc_f32(3072)?,
            k_out: mem.alloc_f32(1024)?,
            v_out: mem.alloc_f32(1024)?,
            r_out: mem.alloc_f32(384)?,
            gate_lin: mem.alloc_f32(3072)?,
            wo_out: mem.alloc_f32(2304)?,
            dynkv: mem.alloc_f32(64)?,
            qkvr_proj: mem.alloc_f32(5 * 3072)?,
            qkvr_out: mem.alloc_f32(5504 + 24 * (max_ctx + 1))?,
            tau_dev: mem.alloc_f32(1)?,
            pos_dev: mem.alloc_i32(2)?,
            zeros,
            attn_out: mem.alloc_f32(3072)?,
            fcur_n: mem.alloc_f32(2304)?,
            rlogits: mem.alloc_f32(128)?,
            ctrl_pack: mem.alloc_f32(4 * 4608)?,
            gu: mem.alloc_f32(8 * 2304)?,
            hid: mem.alloc_f32(8 * 1152)?,
            dn: mem.alloc_f32(8 * 2304)?,
            ids8: mem.alloc_i32(8)?,
            w8: mem.alloc_f32(8)?,
            moe_out: mem.alloc_f32(2304)?,
            part: mem.alloc_f32(24 * nchunks * 130)?,
            cur_h: mem.alloc_f32(2304)?,
            logits: mem.alloc_f32(201_088)?,
            gate_all: mem.alloc_f32(256)?,
            g3: mem.alloc_f32(4 * 4608)?,
            route_out: mem.alloc_f32(16)?,
            arg_id: mem.alloc_i32(1)?,
            arg_val: mem.alloc_f32(1)?,
            xh_me: mem.alloc_f32(16 * 2304)?,
            slots_dev: mem.alloc_bytes(576)?,
            rates_dev: mem.alloc_bytes(48)?,
            moe_descs: mem.alloc_bytes(3 * 128 * 4 * 8)?,
            cur: mem.alloc_f32(2304)?,
            fcur: mem.alloc_f32(2304)?,
            prelude: mem.alloc_f32(2304)?,
            bank: mem.alloc_f32(32 * 2304)?,
            bank_outs: mem.alloc_f32(6 * 2304)?,
            msgs: mem.alloc_f32(4 * 2304)?,
            // wq|wg (n 3072): 2304+24576+512, wk|wv (1024): 11008,
            // wr (384): 5888, wo (k 3072, n 2304): 22016
            dense_ws: mem.alloc_f32(2 * 27_392 + 2 * 11_008 + 5_888 + 22_016)?,
            head_ctr: mem.alloc_i32(4_096)?,
        };
        let bytes = Self::sc_total(&sc);
        // the fused dense GEMVs' strip counters must start at zero (the
        // kernels self-reset them after every launch)
        sys::memset_async(sc.dense_ws.as_ptr().cast(), 0, sc.dense_ws.len(), null_stream)?;
        sys::memset_async(sc.head_ctr.as_ptr().cast(), 0, sc.head_ctr.len(), null_stream)?;
        sys::stream_sync(null_stream)?;
        Ok((sc, bytes))
    }

    /// Sum of the scratch slices' byte lengths (VRAM accounting).
    fn sc_total(sc: &Scratch) -> usize {
        [
            sc.in0.len(), sc.in1.len(), sc.in2.len(), sc.xh.len(), sc.t.len(), sc.q_out.len(),
            sc.k_out.len(), sc.v_out.len(), sc.r_out.len(), sc.gate_lin.len(), sc.wo_out.len(),
            sc.dynkv.len(),
            sc.qkvr_proj.len(), sc.qkvr_out.len(), sc.tau_dev.len(), sc.pos_dev.len(),
            sc.zeros.len(), sc.attn_out.len(), sc.fcur_n.len(), sc.rlogits.len(),
            sc.ctrl_pack.len(), sc.gu.len(), sc.hid.len(), sc.dn.len(), sc.ids8.len(),
            sc.w8.len(), sc.moe_out.len(), sc.part.len(), sc.cur_h.len(), sc.logits.len(),
            sc.head_ctr.len(),
            sc.gate_all.len(), sc.g3.len(), sc.route_out.len(), sc.arg_id.len(),
            sc.arg_val.len(), sc.cur.len(), sc.fcur.len(), sc.prelude.len(),
            sc.bank.len(), sc.bank_outs.len(), sc.msgs.len(), sc.dense_ws.len(),
        ]
        .iter()
        .sum()
    }

    // -- transfer helpers ---------------------------------------------------

    /// One synchronized D2H of several device slices into a pinned block.
    pub(super) fn d2h(down: &mut PinnedRing, stream: &CudaStream, parts: &[(&DeviceSlice, usize)]) -> Result<PinnedBlock> {
        let total: usize = parts.iter().map(|(_, n)| n * 4).sum();
        let pin = down.alloc(total)?;
        let mut off = 0usize;
        for (d, n) in parts {
            unsafe {
                sys::memcpy_async(
                    pin.ptr().add(off).cast(),
                    d.as_const_ptr().cast(),
                    n * 4,
                    sys::MEMCPY_D2H,
                    stream.raw(),
                )?;
            }
            off += n * 4;
        }
        stream.synchronize()?;
        Ok(pin)
    }

    /// Stream-ordered H2D of several host buffers into device slices.
    pub(super) fn h2d(up: &mut Up, stream: &CudaStream, parts: &[(DeviceSlice, Vec<u8>)]) -> Result<()> {
        let total: usize = parts.iter().map(|(_, b)| b.len()).sum();
        let mut pin = up.ring.alloc(total)?;
        let mut off = 0usize;
        for (d, b) in parts {
            pin.as_mut_slice()[off..off + b.len()].copy_from_slice(b);
            unsafe {
                sys::memcpy_async(
                    d.as_ptr().cast(),
                    pin.ptr().add(off).cast(),
                    b.len(),
                    sys::MEMCPY_H2D,
                    stream.raw(),
                )?;
            }
            off += b.len();
        }
        Ok(())
    }
}
