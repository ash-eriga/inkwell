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
use super::residency::ExpertPool;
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
pub(super) const MOE_STAGE_SLOTS: usize = 16;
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

fn f32_vec(n: usize) -> Result<DeviceSlice> {
    alloc_f32(n)
}

impl ChunkScratch {
    pub(super) fn alloc(c: usize, hidden_loopcd: bool) -> Result<Self> {
        let emb = c * EMB;
        let max_rows = c * 8;
        let nc = moe_nc(c);
        let max_pad_rows = max_rows + (nc - 1) * max_rows.min(128);
        let max_groups = max_pad_rows;
        let meta_bytes = max_pad_rows * 4 + 6 * max_pad_rows * 8 + 3 * max_groups * 32 + 64;
        let sl = Self {
            c,
            max_rows,
            max_pad_rows,
            cur: f32_vec(emb)?,
            prelude: f32_vec(emb)?,
            in0: f32_vec(emb)?,
            in1: f32_vec(emb)?,
            in2: f32_vec(emb)?,
            fcur: f32_vec(emb)?,
            fcur_n: f32_vec(emb)?,
            msgs: f32_vec(c * 4 * EMB)?,
            bank: f32_vec(BANK_SLOTS * emb)?,
            bank_outs: f32_vec(2 * emb)?,
            q_proj: f32_vec(c * 3072)?,
            k_proj: f32_vec(c * 1024)?,
            v_proj: f32_vec(c * 1024)?,
            r_proj: f32_vec(c * 384)?,
            gate_lin: f32_vec(c * 3072)?,
            attn_out: f32_vec(c * 3072)?,
            wo_out: f32_vec(c * 2304)?,
            xh_dense: f32_vec(c * 3072)?,
            t_dense: f32_vec(c * 3072)?,
            dynkv: f32_vec(c * 64)?,
            bias: f32_vec(c * 24 * 1025)?,
            tau: f32_vec(c)?,
            logits: f32_vec(c * 128)?,
            route_out: f32_vec(c * 16)?,
            x_batch: f32_vec(max_pad_rows * EMB)?,
            meta: alloc_bytes(meta_bytes)?,
            dn_all: f32_vec(max_rows * EMB)?,
            xh_rows: f32_vec(max_pad_rows * EMB)?,
            t_rows: f32_vec(max_pad_rows * EMB)?,
            hid_rows: f32_vec(max_pad_rows * 1152)?,
            stage: None,
            stage_slots: 0,
            stage_buf_bytes: 0,
            gate_all: f32_vec(4 * c * 64)?,
            moe_out: f32_vec(c * EMB)?,
            loopcd_snap: hidden_loopcd.then(|| f32_vec(emb)).transpose()?,
            bytes: 0,
        };
        let mut sl = sl;
        sl.bytes = sl.total_bytes();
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

/// Host-side mirror of the device expert pool's residency during a chunked
/// prefill call. The prefill path promotes the hottest active experts of each
/// layer into the layer's pool slots and writes the tag array, LFU counters
/// and pager stats back before returning, so serial decode sees a coherent,
/// warmed cache.
pub(super) struct PoolCache {
    pub(super) nsl: Vec<usize>,
    pub(super) base: Vec<u32>,
    pub(super) strides: Vec<usize>,
    pub(super) reg_off: Vec<u64>,
    pub(super) tags: Vec<i32>,
    /// Device LFU counters (`dp` after the tag table), one per (layer, expert).
    pub(super) cnt: Vec<i32>,
    pub(super) map: Vec<Vec<Option<usize>>>,
    pub(super) slot_expert: Vec<Vec<Option<usize>>>,
    /// Pager hit/miss/H2D-byte deltas accumulated for this prefill call.
    pub(super) hits: u64,
    pub(super) misses: u64,
    pub(super) fill_bytes: u64,
}

impl PoolCache {
    pub(super) fn new(pool: &ExpertPool) -> Result<Self> {
        let nslots = pool.n_slots;
        if nslots == 0 || nslots > 2048 {
            return Err(Error::Invalid("expert pool outside chunk pager range".into()));
        }
        let n_layers = pool.geom.len();
        let n_keys = n_layers * 128;
        // The tag table and LFU counters are contiguous at the start of `dp`.
        let mut raw = vec![0i32; nslots + n_keys];
        // SAFETY: raw is a host buffer of nslots + n_keys i32 and `dp` starts
        // with exactly that many entries.
        sys::memcpy(
            raw.as_mut_ptr().cast(),
            pool.dp.as_ptr().cast(),
            (nslots + n_keys) * 4,
            sys::MEMCPY_D2H,
        )?;
        let cnt = raw.split_off(nslots);
        let mut tags = raw;
        let mut map = vec![vec![None; 128]; n_layers];
        let mut slot_expert: Vec<Vec<Option<usize>>> =
            pool.nsl.iter().map(|&n| vec![None; n]).collect();
        for l in 0..n_layers {
            let base = pool.base[l] as usize;
            for j in 0..pool.nsl[l] {
                let tag = tags[base + j];
                if tag >= 0 {
                    let key = tag as usize;
                    if key / 128 == l {
                        let e = key % 128;
                        if map[l][e].is_none() {
                            map[l][e] = Some(j);
                            slot_expert[l][j] = Some(e);
                        }
                    }
                } else {
                    tags[base + j] = -1;
                }
            }
        }
        Ok(Self {
            nsl: pool.nsl.clone(),
            base: pool.base.clone(),
            strides: pool.strides.clone(),
            reg_off: pool.reg_off.clone(),
            tags,
            cnt,
            map,
            slot_expert,
            hits: 0,
            misses: 0,
            fill_bytes: 0,
        })
    }

    fn dp_bytes(&self) -> Vec<u8> {
        self.tags
            .iter()
            .chain(self.cnt.iter())
            .flat_map(|t| t.to_le_bytes())
            .collect()
    }

    /// Promote the layer's hottest active experts into its pool slots. Any
    /// expert needing a new slot is copied from its pinned host blob on the
    /// compute stream; the caller launches the visit's kernels afterwards, so
    /// stream order makes the copy visible before the grouped GEMV reads it.
    /// The LFU counters and pager hit/miss/H2D-byte stats are mirrored with
    /// the serial pager's semantics over the chunk's routed pairs.
    pub(super) fn plan_layer(
        &mut self,
        pool: &ExpertPool,
        stream: sys::cudaStream_t,
        layer: usize,
        pair_counts: &[usize; 128],
    ) -> Result<()> {
        let n = self.nsl[layer];
        let mut active: Vec<usize> = (0..128).filter(|&e| pair_counts[e] > 0).collect();
        if n == 0 || active.is_empty() {
            return Ok(());
        }
        let cnt_base = layer * 128;
        for &e in &active {
            let add = i32::try_from(pair_counts[e]).unwrap_or(i32::MAX);
            self.cnt[cnt_base + e] = self.cnt[cnt_base + e].saturating_add(add);
        }
        let mut was_resident = [false; 128];
        for &e in &active {
            was_resident[e] = self.map[layer][e].is_some();
        }
        active.sort_unstable_by(|&a, &b| {
            self.cnt[cnt_base + b].cmp(&self.cnt[cnt_base + a]).then(a.cmp(&b))
        });
        let take = active.len().min(n);
        let mut desired = [false; 128];
        for &e in &active[..take] {
            desired[e] = true;
        }
        // A slot already holding a desired expert stays untouched.
        let mut missing: Vec<usize> = active[..take]
            .iter()
            .copied()
            .filter(|&e| self.map[layer][e].is_none())
            .collect();
        if !missing.is_empty() {
            // Candidate victims: slots whose expert is not desired. Free slots
            // sort before occupied ones (the boolean orders false < true), then
            // coldest counter first.
            let mut victims: Vec<(bool, i32, usize)> = Vec::new();
            for j in 0..n {
                let keep = self.slot_expert[layer][j].is_some_and(|e| desired[e]);
                if !keep {
                    let (occupied, score) = match self.slot_expert[layer][j] {
                        Some(e) => (true, self.cnt[cnt_base + e]),
                        None => (false, 0),
                    };
                    victims.push((occupied, score, j));
                }
            }
            victims.sort_unstable();
            if missing.len() > victims.len() {
                return Err(Error::Invalid("expert pool promotion has too few slots".into()));
            }
            for (e, (_, _, slot)) in missing.drain(..).zip(victims.into_iter()) {
                if let Some(old) = self.slot_expert[layer][slot] {
                    self.map[layer][old] = None;
                }
                let g = &pool.geom[layer][e];
                let off = self.reg_off[layer] as usize + slot * self.strides[layer];
                // SAFETY: slot is inside the pool cache allocation and the pinned
                // host blob covers g.bytes.
                unsafe {
                    let dst = pool.cache.as_ptr().add(off);
                    let src = pool.host[layer].as_const_ptr().add(g.host_off);
                    sys::memcpy_async(dst.cast(), src.cast(), g.bytes, sys::MEMCPY_H2D, stream)?;
                }
                CS[1].fetch_add(g.bytes as u64, std::sync::atomic::Ordering::Relaxed);
                CS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.fill_bytes = self.fill_bytes.saturating_add(g.bytes as u64);
                self.slot_expert[layer][slot] = Some(e);
                self.map[layer][e] = Some(slot);
                self.tags[self.base[layer] as usize + slot] = i32::try_from(layer * 128 + e)
                    .map_err(|_| Error::Invalid("expert key exceeds i32".into()))?;
            }
        }
        // Account against final residence: a promoted expert's first routed
        // pair misses (the fill) and later ones hit, as serial decode would
        // over the chunk's tokens; an expert left cold (no pool slot) misses
        // on every routed pair.
        for &e in &active {
            let pairs = u64::try_from(pair_counts[e]).unwrap_or(u64::MAX);
            if self.map[layer][e].is_some() {
                if was_resident[e] {
                    self.hits = self.hits.saturating_add(pairs);
                } else {
                    self.misses = self.misses.saturating_add(1);
                    self.hits = self.hits.saturating_add(pairs.saturating_sub(1));
                }
            } else {
                self.misses = self.misses.saturating_add(pairs);
            }
        }
        Ok(())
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
