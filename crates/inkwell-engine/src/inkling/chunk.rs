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
use super::helpers::{fused_dev_pager, FUSED_MOE};
pub(super) use super::chunk_pool::PoolCache;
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
    pub(super) hid_rows: DeviceSlice,
    pub(super) stage: Option<DeviceSlice>,
    pub(super) stage_slots: usize,
    pub(super) stage_buf_bytes: usize,
    pub(super) gate_all: DeviceSlice,
    pub(super) moe_out: DeviceSlice,
    pub(super) loopcd_snap: Option<DeviceSlice>,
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

struct CudaDevice;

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
    /// Chunk scratch for the configured size, or `None` when the device
    /// cannot fit it so the engine can fall back to serial prefill.
    pub(super) fn try_alloc(c: usize, hidden_loopcd: bool) -> Option<Self> {
        Self::try_alloc_with(c, hidden_loopcd, &mut CudaDevice)
    }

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
        let mut sl = Self {
            c,
            max_rows,
            max_pad_rows,
            cur: tx.f32(emb)?,
            prelude: tx.f32(emb)?,
            in0: tx.f32(emb)?,
            in1: tx.f32(emb)?,
            in2: tx.f32(emb)?,
            fcur: tx.f32(emb)?,
            fcur_n: tx.f32(emb)?,
            msgs: tx.f32(c * 4 * EMB)?,
            bank: tx.f32(BANK_SLOTS * emb)?,
            bank_outs: tx.f32(2 * emb)?,
            q_proj: tx.f32(c * 3072)?,
            k_proj: tx.f32(c * 1024)?,
            v_proj: tx.f32(c * 1024)?,
            r_proj: tx.f32(c * 384)?,
            gate_lin: tx.f32(c * 3072)?,
            attn_out: tx.f32(c * 3072)?,
            wo_out: tx.f32(c * 2304)?,
            xh_dense: tx.f32(c * 3072)?,
            t_dense: tx.f32(c * 3072)?,
            dynkv: tx.f32(c * 64)?,
            bias: tx.f32(c * 24 * 1025)?,
            tau: tx.f32(c)?,
            logits: tx.f32(c * 128)?,
            route_out: tx.f32(c * 16)?,
            x_batch: tx.f32(max_pad_rows * EMB)?,
            meta: tx.bytes(meta_bytes)?,
            dn_all: tx.f32(max_rows * EMB)?,
            xh_rows: tx.f32(max_pad_rows * EMB)?,
            t_rows: tx.f32(max_pad_rows * EMB)?,
            hid_rows: tx.f32(max_pad_rows * 1152)?,
            stage: None,
            stage_slots: 0,
            stage_buf_bytes: 0,
            gate_all: tx.f32(4 * c * 64)?,
            moe_out: tx.f32(c * EMB)?,
            loopcd_snap: if hidden_loopcd { Some(tx.f32(emb)?) } else { None },
            bytes: 0,
        };
        sl.bytes = sl.total_bytes();
        tx.commit();
        Ok(sl)
    }

    fn total_bytes(&self) -> usize {
        [
            self.cur, self.prelude, self.in0, self.in1, self.in2, self.fcur, self.fcur_n,
            self.msgs, self.bank, self.bank_outs, self.q_proj, self.k_proj, self.v_proj,
            self.r_proj, self.gate_lin, self.attn_out, self.wo_out, self.xh_dense,
            self.t_dense, self.dynkv, self.bias, self.tau, self.logits, self.route_out,
            self.x_batch, self.meta, self.dn_all, self.xh_rows, self.t_rows, self.hid_rows,
            self.gate_all, self.moe_out,
        ]
        .iter()
        .map(DeviceSlice::len)
        .sum::<usize>()
            + self.loopcd_snap.map_or(0, |s| s.len())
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

    pub(super) fn has_stage(&self) -> bool {
        self.stage.is_some()
    }
}

impl Drop for ChunkScratch {
    fn drop(&mut self) {
        for slice in [
            self.cur, self.prelude, self.in0, self.in1, self.in2, self.fcur, self.fcur_n,
            self.msgs, self.bank, self.bank_outs, self.q_proj, self.k_proj, self.v_proj,
            self.r_proj, self.gate_lin, self.attn_out, self.wo_out, self.xh_dense,
            self.t_dense, self.dynkv, self.bias, self.tau, self.logits, self.route_out,
            self.x_batch, self.meta, self.dn_all, self.xh_rows, self.t_rows, self.hid_rows,
            self.gate_all, self.moe_out,
        ] {
            free_slice(slice);
        }
        if let Some(slice) = self.loopcd_snap {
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
            && fused_dev_pager()
            && FUSED_MOE.load(std::sync::atomic::Ordering::Relaxed)
            && self.pool.n_slots > 0
            && self.pool.n_slots <= 2048
    }

    pub(super) fn prefill_step_len(&self) -> usize {
        if self.chunk_active() {
            self.chunk.as_ref().map_or(1, |c| c.c)
        } else {
            1
        }
    }

    /// Chunked prefill entry point: processes `ids` in slices up to the
    /// configured chunk size.
    pub(super) fn prefill_chunked(&mut self, ids: &[u32]) -> Result<()> {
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
        let result = self.prefill_chunked_inner(&mut ch, ids, &mut cache);
        let writeback = (|| -> Result<()> {
            self.stream.synchronize()?;
            self.pool.h2d.synchronize()?;
            // Prefill boundary: demote LFU counters to zero while keeping
            // the promoted residency, as the serial pager does after prefill.
            cache.decay();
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
    ) -> Result<()> {
        let chunk_size = ch.c;
        let cap = self.kv_cap.iter().copied().fold(self.max_ctx, usize::min);
        let limit = cap.min(self.cfg.ctx_train as usize);
        for part in ids.chunks(chunk_size) {
            let room = limit.saturating_sub(self.pos as usize);
            if room == 0 {
                return Err(Error::Invalid("context exhausted".into()));
            }
            if part.len() > room {
                self.prefill_slice(ch, &part[..room], cache)?;
                return Err(Error::Invalid("context exhausted".into()));
            }
            self.prefill_slice(ch, part, cache)?;
        }
        Ok(())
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
        let xh = ch.xh_dense.range(0, c * w.k * 4);
        let t_s = ch.t_dense.range(0, c * w.n * 4);
        let out_s = out.range(0, c * w.n * 4);
        exl3::had_in_pf(&x_s, &w.suh, &xh, c, w.k, &self.stream)?;
        exl3::gemm_pf(&w.trel, &xh, &t_s, c, w.k, w.n, w.rate, &self.stream)?;
        exl3::had_out_pf(&t_s, &w.svh, &out_s, c, w.n, &self.stream)
    }
}
