use inkwell_core::{InklingConfig, Result};
use inkwell_cuda::{inkling as ink, sys, CudaStream, DeviceSlice, PinnedBlock, PinnedRing};
use super::InklingEngine;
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

/// KV arenas per visit slot: F16, head-major `[8][cap][128]`.
/// The per-visit KV arenas: K/V device buffers, per-slot caps, total
/// allocated bytes.
pub(super) type KvArenas = (Vec<ink::InkKvSlot>, Vec<DeviceSlice>, Vec<DeviceSlice>, Vec<usize>, usize);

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

/// f32 elements of one K or V arena: F16 `[8][cap][128]` fills `4 * 128` f32
/// per row, plus one slack F16 row for the sink read just past the last row.
pub(super) fn kv_arena_floats(cap: usize) -> usize {
    cap * 4 * 128 + 64
}

#[test]
pub(super) fn kv_arena_holds_f16_rows_plus_one_slack_row() {
    for cap in [2304, 16_384, 65_536] {
        assert_eq!(kv_arena_floats(cap) * 4, 8 * cap * 128 * 2 + 128 * 2);
    }
}

/// Allocate the per-visit KV arenas: `max_ctx` rows for full attention,
/// `swa_cap` rows for the sliding window.
pub(super) fn build_kv(cfg: &InklingConfig, max_ctx: usize, swa_cap: usize, mem: &mut OwnedAllocs) -> Result<KvArenas> {
    let mut slots = Vec::new();
    let mut ks = Vec::new();
    let mut vs = Vec::new();
    let mut caps = Vec::new();
    let mut total = 0usize;
    for (layer, _pass) in cfg.visits() {
        let swa = !cfg.is_full_attn(layer);
        // SWA windows are stored compactly at row = pos - swa_base and the
        // attention reads the live window through a row offset. The default
        // SWA capacity covers the whole context, so the base stays 0.
        let cap = if swa { swa_cap } else { max_ctx };
        let floats = kv_arena_floats(cap);
        let k = mem.alloc_f32(floats)?;
        let v = mem.alloc_f32(floats)?;
        // the attention sink reads the row just past n_kv; cudaMalloc memory is
        // uninitialized, so zero the arenas or the sink logit/vec are garbage
        let null_stream: sys::cudaStream_t = std::ptr::null_mut();
        sys::memset_async(k.as_ptr().cast(), 0, floats * 4, null_stream)?;
        sys::memset_async(v.as_ptr().cast(), 0, floats * 4, null_stream)?;
        let ring = if swa { ink::KvRing::Wrap } else { ink::KvRing::Compact };
        slots.push(ink::InkKvSlot::f16_ring(&k, &v, cap, 8, ring)?);
        ks.push(k);
        vs.push(v);
        caps.push(cap);
        total += 2 * floats * 4;
    }
    let null_stream: sys::cudaStream_t = std::ptr::null_mut();
    sys::stream_sync(null_stream)?;
    Ok((slots, ks, vs, caps, total))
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

/// Raw page-locked host allocation (uninitialized).
fn alloc_host(bytes: usize) -> Result<DeviceSlice> {
    let len = bytes.max(256);
    let ptr = sys::malloc_host(len)?;
    Ok(unsafe { DeviceSlice::from_raw(ptr.cast(), len) })
}

/// Owned set of the engine's one-shot allocations. Every device and pinned
/// host buffer registered here is freed when the set drops, so engine drop
/// and load-error unwind both release VRAM and page-locked RAM.
pub(super) struct OwnedAllocs {
    device: Vec<DeviceSlice>,
    pinned: Vec<DeviceSlice>,
    free_device: unsafe fn(*mut u8),
    free_pinned: unsafe fn(*mut u8),
}

unsafe fn free_device_default(ptr: *mut u8) {
    // SAFETY: the caller registered a whole allocation from `sys::malloc`.
    unsafe { sys::free(ptr.cast()) };
}

unsafe fn free_pinned_default(ptr: *mut u8) {
    // SAFETY: the caller registered a whole allocation from `sys::malloc_host`.
    unsafe { sys::free_host(ptr.cast()) };
}

impl OwnedAllocs {
    pub(super) fn new() -> Self {
        Self {
            device: Vec::new(),
            pinned: Vec::new(),
            free_device: free_device_default,
            free_pinned: free_pinned_default,
        }
    }

    pub(super) fn alloc_f32(&mut self, n: usize) -> Result<DeviceSlice> {
        let slice = alloc_f32(n)?;
        self.device.push(slice);
        Ok(slice)
    }

    pub(super) fn alloc_bytes(&mut self, n: usize) -> Result<DeviceSlice> {
        let slice = alloc_bytes(n)?;
        self.device.push(slice);
        Ok(slice)
    }

    pub(super) fn alloc_i32(&mut self, n: usize) -> Result<DeviceSlice> {
        let slice = alloc_i32(n)?;
        self.device.push(slice);
        Ok(slice)
    }

    pub(super) fn pin_host(&mut self, bytes: usize) -> Result<DeviceSlice> {
        let slice = alloc_host(bytes)?;
        self.pinned.push(slice);
        Ok(slice)
    }

    #[cfg(test)]
    pub(super) fn with_frees(free_device: unsafe fn(*mut u8), free_pinned: unsafe fn(*mut u8)) -> Self {
        Self { device: Vec::new(), pinned: Vec::new(), free_device, free_pinned }
    }

    #[cfg(test)]
    pub(super) fn adopt_device(&mut self, slice: DeviceSlice) {
        self.device.push(slice);
    }

    #[cfg(test)]
    pub(super) fn adopt_pinned(&mut self, slice: DeviceSlice) {
        self.pinned.push(slice);
    }
}

impl Drop for OwnedAllocs {
    fn drop(&mut self) {
        for slice in self.device.drain(..) {
            // SAFETY: each slice is one whole allocation registered in this set.
            unsafe { (self.free_device)(slice.as_ptr()) };
        }
        for slice in self.pinned.drain(..) {
            // SAFETY: each slice is one whole pinned allocation registered here.
            unsafe { (self.free_pinned)(slice.as_ptr()) };
        }
    }
}

/// One owned pinned host block, freed on drop (temporary seed pins).
pub(super) struct OwnedPinned {
    slice: DeviceSlice,
}

impl OwnedPinned {
    pub(super) fn new(bytes: usize) -> Result<Self> {
        Ok(Self { slice: alloc_host(bytes)? })
    }

    pub(super) fn as_ptr(&self) -> *mut u8 {
        self.slice.as_ptr()
    }
}

impl Drop for OwnedPinned {
    fn drop(&mut self) {
        // SAFETY: allocated in `new`; freed once.
        unsafe { sys::free_host(self.slice.as_ptr().cast()) };
    }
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
