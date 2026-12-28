//! Chunked batched prefill for Inkling-2-Mini.
//!
//! A chunk of C tokens is processed through the same 48-visit sequence in
//! lockstep: the loop bookkeeping (block-ring slots, prelude, msgs) is
//! deterministic and shared, while every per-token residual lives in its own
//! row of the chunk scratch. Dense EXL3 projections use the exact batched
//! prefill GEMM kernels; attention uses a batched causal kernel with the
//! decode sink and relative-bias math; MoE groups the C*8 routed pairs by
//! expert and runs a rate-specialized exact-FP32 grouped GEMV (2/4/8 rows) over
//! those rows, reusing the learned expert pool slots across visits and chunks.

use inkwell_core::{Error, Result};
use inkwell_cuda::{exl3, sys, DeviceSlice};

use super::ffi::inkwell_prefill_mix;
use super::helpers::FUSED_MOE;
use super::residency::HostBacking;
pub(super) use super::chunk_pool::PoolCache;
use super::chunk_sets::ChunkSet;
use super::scratch::{alloc_bytes, alloc_f32};
use super::weights::{erng, Exl3W};
use super::InklingEngine;

use std::time::Instant;
pub(super) static CP: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];
pub(super) static CS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];
pub(super) fn cp_add(i: usize, t: Instant) {
    CP[i].fetch_add(u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX), std::sync::atomic::Ordering::Relaxed);
}

pub(super) const EMB: usize = 2304;
pub(super) const BANK_SLOTS: usize = 8;
pub(super) const MOE_STAGE_SLOTS: usize = 32;
/// Elements needed in `xh_dense` for `exl3::gemm_pf` to take the `dp4a` path
/// (`m * k * (4 + 1 + 0.25)` bytes = `m * (k + k/4 + k/16)` f32s).
pub(super) const fn dp4a_xh_elems(c: usize, k: usize) -> usize {
    c * (k + k / 4 + k / 16)
}
pub(super) fn moe_nc(c: usize) -> usize {
    if c <= 40 {
        4
    } else {
        8
    }
}

/// Device scratch for one chunk of up to `c` tokens.
pub(super) struct ChunkScratch {
    pub(super) c: usize,
    pub(super) max_rows: usize,
    pub(super) max_pad_rows: usize,
    pub(super) cur: DeviceSlice,
    pub(super) prelude: DeviceSlice,
    pub(super) in0: DeviceSlice,
    pub(super) in1: DeviceSlice,
    pub(super) in2: DeviceSlice,
    pub(super) fcur: DeviceSlice,
    pub(super) fcur_n: DeviceSlice,
    pub(super) msgs: DeviceSlice,
    pub(super) bank: DeviceSlice,
    pub(super) bank_outs: DeviceSlice,
    pub(super) q_proj: DeviceSlice,
    pub(super) k_proj: DeviceSlice,
    pub(super) v_proj: DeviceSlice,
    pub(super) r_proj: DeviceSlice,
    pub(super) gate_lin: DeviceSlice,
    pub(super) attn_out: DeviceSlice,
    pub(super) wo_out: DeviceSlice,
    pub(super) xh_dense: DeviceSlice,
    pub(super) t_dense: DeviceSlice,
    pub(super) dynkv: DeviceSlice,
    pub(super) bias: DeviceSlice,
    pub(super) tau: DeviceSlice,
    pub(super) logits: DeviceSlice,
    pub(super) route_out: DeviceSlice,
    pub(super) x_batch: DeviceSlice,
    pub(super) meta: DeviceSlice,
    pub(super) dn_all: DeviceSlice,
    pub(super) xh_rows: DeviceSlice,
    pub(super) t_rows: DeviceSlice,
    pub(super) stage: Option<DeviceSlice>,
    pub(super) stage_slots: usize,
    pub(super) stage_buf_bytes: usize,
    pub(super) gate_all: DeviceSlice,
    pub(super) moe_out: DeviceSlice,
    pub(super) loopcd_snap: Option<DeviceSlice>,
    /// State set that is not selected (see `chunk_sets`).
    pub(super) alt: ChunkSet,
    pub(super) active_set: usize,
    pub(super) bytes: usize,
}

fn free_slice(slice: DeviceSlice) {
    // SAFETY: callers pass a whole allocation returned by alloc_f32/alloc_bytes.
    unsafe { sys::free(slice.as_ptr().cast()) };
}

pub(super) trait ChunkDevice {
    fn alloc_f32(&mut self, n: usize) -> Result<DeviceSlice>;
    fn alloc_bytes(&mut self, n: usize) -> Result<DeviceSlice>;
    fn free(&mut self, slice: DeviceSlice);
}

pub(super) struct CudaDevice;

impl ChunkDevice for CudaDevice {
    fn alloc_f32(&mut self, n: usize) -> Result<DeviceSlice> {
        alloc_f32(n)
    }

    fn alloc_bytes(&mut self, n: usize) -> Result<DeviceSlice> {
        alloc_bytes(n)
    }

    fn free(&mut self, slice: DeviceSlice) {
        free_slice(slice);
    }
}

struct AllocTx<'a, D: ChunkDevice> {
    dev: &'a mut D,
    held: Vec<DeviceSlice>,
    armed: bool,
}

impl<'a, D: ChunkDevice> AllocTx<'a, D> {
    fn new(dev: &'a mut D) -> Self {
        Self { dev, held: Vec::new(), armed: true }
    }

    fn f32(&mut self, n: usize) -> Result<DeviceSlice> {
        let slice = self.dev.alloc_f32(n)?;
        self.held.push(slice);
        Ok(slice)
    }

    fn bytes(&mut self, n: usize) -> Result<DeviceSlice> {
        let slice = self.dev.alloc_bytes(n)?;
        self.held.push(slice);
        Ok(slice)
    }

    fn commit(&mut self) {
        self.armed = false;
    }
}

impl<D: ChunkDevice> Drop for AllocTx<'_, D> {
    fn drop(&mut self) {
        if self.armed {
            for slice in self.held.drain(..) {
                self.dev.free(slice);
            }
        }
    }
}

impl ChunkScratch {
    /// Chunk scratch for `c` tokens, or `None` when the device cannot fit it.
    /// The expert staging arena is attached separately (`chunk_reserve`).
    pub(super) fn try_alloc_with<D: ChunkDevice>(
        c: usize,
        hidden_loopcd: bool,
        dev: &mut D,
    ) -> Option<Self> {
        Self::alloc_with(c, hidden_loopcd, dev).ok()
    }

    pub(super) fn alloc_with<D: ChunkDevice>(
        c: usize,
        hidden_loopcd: bool,
        dev: &mut D,
    ) -> Result<Self> {
        let emb = c * EMB;
        let max_rows = c * 8;
        let nc = moe_nc(c);
        let max_pad_rows = max_rows + (nc - 1) * max_rows.min(128);
        let max_groups = max_pad_rows;
        let meta_bytes = max_pad_rows * 4 + 6 * max_pad_rows * 8 + 3 * max_groups * 32 + 64;
        let mut tx = AllocTx::new(dev);
        // Attention scratch (`in0..in2`, `q_proj..bias`) and MoE scratch
        // (`x_batch`, `xh_rows`, `t_rows`) have strictly disjoint lifetimes
        // inside each visit. Aliasing them permanently shrinks ChunkScratch
        // by ~55 MB at c=256 (+~26 resident experts) with zero invalidation.
        let x_batch = tx.f32((max_pad_rows * EMB).max(c * (24 * 1025 + 64)))?;
        let xh_rows = tx.f32((max_pad_rows * EMB).max(c * (3072 + 1024 + 1024 + 384 + 3072 + 3072 + 2304 + 4096 + 3072)))?;
        let t_rows = tx.f32((max_pad_rows * EMB).max(c * 3 * EMB))?;
        let mut xh_off = 0usize;
        let mut take_xh = |elems: usize| -> DeviceSlice {
            let s = slab(&xh_rows, xh_off, elems);
            xh_off += elems;
            s
        };
        let mut sl = Self {
            c,
            max_rows,
            max_pad_rows,
            cur: tx.f32(emb)?,
            prelude: tx.f32(emb)?,
            in0: slab(&t_rows, 0, emb),
            in1: slab(&t_rows, emb, emb),
            in2: slab(&t_rows, 2 * emb, emb),
            fcur: tx.f32(emb)?,
            fcur_n: tx.f32(emb)?,
            msgs: tx.f32(c * 4 * EMB)?,
            bank: tx.f32(BANK_SLOTS * emb)?,
            bank_outs: tx.f32(2 * emb)?,
            q_proj: take_xh(c * 3072),
            k_proj: take_xh(c * 1024),
            v_proj: take_xh(c * 1024),
            r_proj: take_xh(c * 384),
            gate_lin: take_xh(c * 3072),
            attn_out: take_xh(c * 3072),
            wo_out: take_xh(c * 2304),
            xh_dense: take_xh(c * 4096),
            t_dense: take_xh(c * 3072),
            dynkv: slab(&x_batch, c * 24 * 1025, c * 64),
            bias: slab(&x_batch, 0, c * 24 * 1025),
            tau: tx.f32(c)?,
            logits: tx.f32(c * 128)?,
            route_out: tx.f32(c * 16)?,
            x_batch,
            meta: tx.bytes(meta_bytes)?,
            dn_all: tx.f32(max_rows * EMB)?,
            xh_rows,
            t_rows,
            stage: None,
            stage_slots: 0,
            stage_buf_bytes: 0,
            gate_all: tx.f32(4 * c * 64)?,
            moe_out: tx.f32(c * EMB)?,
            loopcd_snap: if hidden_loopcd { Some(tx.f32(emb)?) } else { None },
            alt: ChunkSet::alloc_with(|n| tx.f32(n), c, hidden_loopcd)?,
            active_set: 0,
            bytes: 0,
        };
        sl.bytes = sl.total_bytes();
        tx.commit();
        Ok(sl)
    }

    fn total_bytes(&self) -> usize {
        [
            self.cur, self.prelude, self.fcur, self.fcur_n,
            self.msgs, self.bank, self.bank_outs, self.tau, self.logits, self.route_out,
            self.x_batch, self.meta, self.dn_all, self.xh_rows, self.t_rows,
            self.gate_all, self.moe_out,
        ]
        .iter()
        .map(DeviceSlice::len)
        .sum::<usize>()
            + self.loopcd_snap.map_or(0, |s| s.len())
            + self.alt.slices().map(|s| s.len()).sum::<usize>()
            + self.stage.map_or(0, |s| s.len())
    }

    pub(super) fn set_stage(&mut self, stage: DeviceSlice, slots: usize, buf_bytes: usize) {
        self.stage = Some(stage);
        self.stage_slots = slots;
        self.stage_buf_bytes = buf_bytes;
        self.bytes = self.total_bytes();
    }

    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for ChunkScratch {
    fn drop(&mut self) {
        for slice in [
            self.cur, self.prelude, self.fcur, self.fcur_n,
            self.msgs, self.bank, self.bank_outs, self.tau, self.logits, self.route_out,
            self.x_batch, self.meta, self.dn_all, self.xh_rows, self.t_rows,
            self.gate_all, self.moe_out,
        ] {
            free_slice(slice);
        }
        if let Some(slice) = self.loopcd_snap {
            free_slice(slice);
        }
        for slice in self.alt.slices() {
            free_slice(slice);
        }
        if let Some(slice) = self.stage {
            free_slice(slice);
        }
    }
}

pub(super) fn i32_of(v: usize) -> Result<i32> {
    i32::try_from(v).map_err(|_| Error::Invalid("chunk prefill dimension exceeds i32".into()))
}

pub(super) fn slab(s: &DeviceSlice, elem_off: usize, elems: usize) -> DeviceSlice {
    s.range(elem_off * 4, elems * 4)
}

impl InklingEngine {
    /// Whether the chunked prefill path is active for this engine and runtime
    /// policy.
    pub(super) fn chunk_active(&self) -> bool {
        self.chunk.as_ref().is_some_and(|c| c.stage.is_some())
            && FUSED_MOE.load(std::sync::atomic::Ordering::Relaxed)
            && (self.pool.uses_dev_pager() || self.pool.is_paged())
            && self.pool.n_slots > 0
            && self.pool.n_slots <= 3072
    }

    pub(super) fn prefill_step_len(&self) -> usize {
        if self.chunk_active() {
            self.chunk.as_ref().map_or(1, |c| c.c)
        } else {
            1
        }
    }

    /// Chunked prefill entry point: processes `ids` in macro-blocks (or
    /// single chunks) while polling `cancelled` between visits and blocks.
    pub(super) fn prefill_chunked_interruptible(
        &mut self,
        ids: &[u32],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<()> {
        let Some(mut ch) = self.chunk.take() else {
            return Err(Error::Invalid("chunk prefill scratch missing".into()));
        };
        for c in CP.iter().chain(CS.iter()) {
            c.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        self.stream.synchronize()?;
        let mut cache = match PoolCache::new(&self.pool) {
            Ok(c) => c,
            Err(e) => {
                self.chunk = Some(ch);
                return Err(e);
            }
        };
        let result = self.prefill_chunked_inner(&mut ch, ids, &mut cache, cancelled);
        let writeback = (|| -> Result<()> {
            self.stream.synchronize()?;
            self.pool.h2d.synchronize()?;
            // Prefill boundary: demote LFU counters to zero while keeping
            // the promoted residency, as the serial pager does after prefill.
            cache.decay();
            if self.pool.is_paged() {
                if let HostBacking::Paged(ph) = &mut self.pool.host {
                    ph.pager.sync_from_pool(
                        cache.cnt,
                        cache.map,
                        cache.slot_expert,
                        cache.hits,
                        cache.misses,
                        cache.fill_bytes,
                    );
                }
                if let Some(rows_bytes) = self.pool.paged_desc_rows_bytes() {
                    Self::h2d(&mut self.up, &self.stream, &[(self.pool.desc_rows, rows_bytes)])?;
                    self.stream.synchronize()?;
                }
                self.up.ring.reset();
                self.down.reset();
                return Ok(());
            }
            let dp_bytes = cache.dp_bytes();
            let dp_dev = self.pool.dp.range(0, dp_bytes.len());
            let mut hm = [0u64; 2];
            // SAFETY: hm is 16 bytes matching the device hit/miss counter pair.
            sys::memcpy(
                hm.as_mut_ptr().cast(),
                self.pool.hm.as_ptr().cast(),
                16,
                sys::MEMCPY_D2H,
            )?;
            let mut fb = [0u64; 1];
            // SAFETY: fb is 8 bytes matching the device fill-byte counter.
            sys::memcpy(
                fb.as_mut_ptr().cast(),
                self.pool.fill_bytes.as_ptr().cast(),
                8,
                sys::MEMCPY_D2H,
            )?;
            hm[0] = hm[0].saturating_add(cache.hits);
            hm[1] = hm[1].saturating_add(cache.misses);
            fb[0] = fb[0].saturating_add(cache.fill_bytes);
            let hm_bytes: Vec<u8> = hm.iter().flat_map(|v| v.to_le_bytes()).collect();
            let fb_bytes = fb[0].to_le_bytes().to_vec();
            let hm_dev = self.pool.hm;
            let fb_dev = self.pool.fill_bytes;
            Self::h2d(
                &mut self.up,
                &self.stream,
                &[(dp_dev, dp_bytes), (hm_dev, hm_bytes), (fb_dev, fb_bytes)],
            )?;
            self.stream.synchronize()?;
            self.up.ring.reset();
            self.down.reset();
            Ok(())
        })();
        self.chunk = Some(ch);
        if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().profiler_policy.host_prof) {
            let g = |i: usize| CP[i].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0;
            eprintln!("chunk host ms: prep {:.1} attn_launch {:.1} attn_gpu {:.1} ffn_gpu {:.1} moe_launch {:.1} moe_gpu {:.1} slice_sync {:.1}", g(0), g(1), g(6), g(2), g(3), g(5), g(4));
            let s = |i: usize| CS[i].load(std::sync::atomic::Ordering::Relaxed);
            eprintln!("chunk stats: prefetch_mib {:.0} pre_cnt {} promo_mib {:.0} promo_cnt {} hot {} cold {}", s(0) as f64 / 1048576.0, s(2), s(1) as f64 / 1048576.0, s(3), s(4), s(5));
        }
        result?;
        writeback?;
        Ok(())
    }

    fn prefill_chunked_inner(
        &mut self,
        ch: &mut ChunkScratch,
        ids: &[u32],
        cache: &mut PoolCache,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<()> {
        self.prefill_chunked_dispatch(ch, ids, cache, cancelled)
    }


    pub(super) fn mix_chunk_rows(
        &self,
        ch: &ChunkScratch,
        slots: &[usize],
        extra_kind: i32,
        bout_off_f32: usize,
        query_off: usize,
        qcols: usize,
        out: [Option<DeviceSlice>; 4],
        out_tstride: usize,
        c: usize,
    ) -> Result<()> {
        let slot_i32: Vec<i32> = slots.iter().map(|&s| i32::try_from(s).unwrap_or(i32::MAX)).collect();
        let q = erng(&self.ws.glue_dev, query_off, qcols * 2304);
        let bout = if extra_kind == 1 {
            ch.bank_outs.as_f32().wrapping_add(bout_off_f32)
        } else {
            std::ptr::null()
        };
        let p = |o: Option<DeviceSlice>| -> *mut f32 {
            o.map_or(std::ptr::null_mut(), |d| d.as_f32())
        };
        let scale = 1.0 / 2304f32.sqrt();
        // SAFETY: all slices cover the documented chunk buffers; the row ids
        // are host-side indices <= 7, and outputs are null only for unused
        // query columns.
        unsafe {
            inkwell_prefill_mix(
                ch.bank.as_f32(),
                ch.cur.as_f32(),
                bout,
                slot_i32.as_ptr(),
                i32_of(slots.len())?,
                extra_kind,
                q.as_f32(),
                i32_of(qcols)?,
                p(out[0]),
                p(out[1]),
                p(out[2]),
                p(out[3]),
                i32_of(out_tstride)?,
                i32_of(c)?,
                i32_of(2304)?,
                scale,
                self.stream.raw(),
            );
        }
        Ok(())
    }

    pub(super) fn dense_proj(
        &self,
        ch: &ChunkScratch,
        w: &Exl3W,
        x: &DeviceSlice,
        out: &DeviceSlice,
        c: usize,
    ) -> Result<()> {
        let x_s = x.range(0, c * w.k * 4);
        let xh_had = ch.xh_dense.range(0, c * w.k * 4);
        let xh_need = dp4a_xh_elems(c, w.k) * 4;
        let xh_gemm = if xh_need <= ch.xh_dense.len() { ch.xh_dense.range(0, xh_need) } else { xh_had };
        let t_s = ch.t_dense.range(0, c * w.n * 4);
        let out_s = out.range(0, c * w.n * 4);
        exl3::had_in_pf(&x_s, &w.suh, &xh_had, c, w.k, &self.stream)?;
        exl3::gemm_pf(&w.trel, &xh_gemm, &t_s, c, w.k, w.n, w.rate, &self.stream)?;
        exl3::had_out_pf(&t_s, &w.svh, &out_s, c, w.n, &self.stream)
    }
}
