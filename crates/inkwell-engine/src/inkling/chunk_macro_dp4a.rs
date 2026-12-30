//! Pooled cross-chunk `dp4a` INT8 `MoE` execution and zero-sync VRAM `moe_out`
//! slabs for layer-major macro-block prefill.

use std::sync::atomic::{AtomicBool, Ordering};

use inkwell_core::{Error, Result};
use inkwell_cuda::{exl3, sys, CudaStream, DeviceSlice};

use super::chunk::{dp4a_xh_elems, i32_of, moe_nc, slab, ChunkScratch, BANK_SLOTS, EMB};
use super::chunk_macro_io::{vram_sets, MacroChunkState};
use super::chunk_macro_vram::MacroVramAct;
use super::ffi::{
    inkwell_prefill_epilogue_gu_had_in, inkwell_prefill_gather,
    inkwell_prefill_scatter_wadd_slabs, inkwell_prefill_wsum_pairs,
};
use super::weights::{ExpertGeom, Up};
use super::InklingEngine;

/// Set once `exl3::try_pf_fused` has launched. It refuses devices without the
/// `dp4a` tile GEMM, whose body the grouped row-table launch shares and which
/// compiles to nothing below sm_61.
static FUSED_SEEN: AtomicBool = AtomicBool::new(false);

/// Whether the row-table wave kernels are known to work on this device.
pub(super) fn row_kernels_ready() -> bool {
    FUSED_SEEN.load(Ordering::Relaxed)
}

/// Maximum chunks backed by dead `ChunkScratch` VRAM slabs during Phase B.
pub(super) const MAX_VRAM_MOE_SLABS: usize = 16;
/// Flush `up.ring` (`32 MiB` cap) proactively past this queued byte watermark.
pub(super) const UP_RING_FLUSH_BYTES: usize = 24 << 20;

/// One pooled routed pair targeting `(chunk, tok)` with router weight `weight`.
#[derive(Clone, Copy)]
pub(super) struct PooledPair {
    pub(super) chunk: usize,
    pub(super) tok: usize,
    pub(super) weight: f32,
}

/// Whether pooled cross-chunk `dp4a` `MoE` is active.
pub(super) fn pf_moe_dp4a_active() -> bool {
    exl3::pf_dp4a_enabled()
        && inkwell_core::runtime_config::RuntimeConfig::global()
            .is_ok_and(|cfg| cfg.inkling().pf_moe_dp4a)
}

/// Borrow up to 16 strictly disjoint VRAM slabs of `ch.c * EMB` f32s that are
/// dead throughout `macro_phase_b` and `macro_phase_c` (none alias `ch.cur`,
/// `ch.moe_out`, `ch.loopcd_snap`, `ch.x_batch`, `ch.xh_rows`, `ch.t_rows`,
/// `ch.dn_all`, `ch.meta`, `ch.logits`, or `ch.route_out`). A block that keeps
/// its state in VRAM sets only borrows `ch.msgs`: `bank`, `bank_outs` and
/// `prelude` stay live there.
pub(super) fn moe_vram_slabs(ch: &ChunkScratch, count: usize) -> Vec<DeviceSlice> {
    debug_assert!(count <= MAX_VRAM_MOE_SLABS);
    let stride = ch.c * EMB;
    if vram_sets(count) {
        return (0..count).map(|i| slab(&ch.msgs, i * stride, stride)).collect();
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..BANK_SLOTS {
        out.push(slab(&ch.bank, i * stride, stride));
    }
    for i in 0..4 {
        out.push(slab(&ch.msgs, i * stride, stride));
    }
    for i in 0..2 {
        out.push(slab(&ch.bank_outs, i * stride, stride));
    }
    out.push(slab(&ch.fcur, 0, stride));
    out.push(slab(&ch.prelude, 0, stride));
    out.truncate(count);
    out
}

/// GEMM work of an expert with `rows` routed rows, in 64-row tiles.
fn tile_work(rows: usize) -> usize {
    rows.div_ceil(64)
}

/// Spreads the experts that already sit in VRAM over the DMA steps of a visit.
///
/// A staged wave can only be overwritten once its kernels are done, so running
/// all resident experts first leaves the copy engine idle as soon as both stage
/// buffers are full. Instead, enough resident work runs ahead of each step to
/// keep the compute stream busy for that step's share of the transfers.
pub(super) struct HotFiller {
    queue: Vec<usize>,
    next: usize,
    done: usize,
    total: usize,
    step: usize,
    steps: usize,
}

impl HotFiller {
    /// `queue` holds the resident experts and `steps` the number of DMA steps.
    /// With `spread` unset everything runs before the first step.
    pub(super) fn new(queue: Vec<usize>, pair_counts: &[usize; 128], steps: usize, spread: bool) -> Self {
        let total = if spread { pair_counts.iter().map(|&n| tile_work(n)).sum() } else { usize::MAX };
        Self { queue, next: 0, done: 0, total, step: 0, steps }
    }

    /// Resident experts to run before the step that computes `wave`.
    pub(super) fn before_step(&mut self, wave: &[usize], pair_counts: &[usize; 128]) -> Vec<usize> {
        self.step += 1;
        let target = if self.total == usize::MAX {
            usize::MAX
        } else {
            self.total * self.step / (self.steps + 1)
        };
        let first = self.next;
        while self.next < self.queue.len() && self.done < target {
            self.done += tile_work(pair_counts[self.queue[self.next]]);
            self.next += 1;
        }
        self.done += wave.iter().map(|&e| tile_work(pair_counts[e])).sum::<usize>();
        self.queue[first..self.next].to_vec()
    }

    /// Resident experts no step has taken.
    pub(super) fn rest(&self) -> &[usize] {
        &self.queue[self.next..]
    }
}

/// Partition a wave into pooled `dp4a` experts and exact FP32 grouped-GEMV
/// fallback experts. The fallback costs several launches and uploads per chunk
/// while an extra tile in a row-table wave costs neither, so once the row
/// kernels are up every expert is pooled. The per-expert path needs 16 rows.
pub(super) fn partition_wave_dp4a(
    wave: &[usize],
    pair_counts: &[usize; 128],
    use_dp4a: bool,
) -> (Vec<usize>, Vec<usize>) {
    let min_rows = if row_kernels_ready() { 1 } else { 16 };
    let mut dp4a = Vec::new();
    let mut fp32 = Vec::new();
    for &e in wave {
        if use_dp4a && pair_counts[e] >= min_rows {
            dp4a.push(e);
        } else {
            fp32.push(e);
        }
    }
    (dp4a, fp32)
}

/// Slice length for `dp4a` batching that avoids leaving a `< 16` tail slice.
pub(super) fn next_dp4a_slice(rem: usize, m_cap: usize) -> usize {
    if rem <= m_cap {
        return rem;
    }
    if rem - m_cap < 16 && m_cap >= 32 {
        return rem - 16;
    }
    m_cap
}

/// Synchronize and rewind `up.ring` only when the next allocation would exceed
/// the flush watermark.
pub(super) fn ensure_up_ring(
    up: &mut Up,
    stream: &CudaStream,
    up_used: &mut usize,
    need: usize,
) -> Result<()> {
    if *up_used > 0 && up_used.saturating_add(need) > UP_RING_FLUSH_BYTES {
        stream.synchronize()?;
        up.ring.reset();
        *up_used = 0;
    }
    Ok(())
}

/// Upload raw bytes to `dst`, syncing/rewinding `up.ring` only when full.
pub(super) fn h2d_bytes_ring(
    up: &mut Up,
    stream: &CudaStream,
    up_used: &mut usize,
    dst: &DeviceSlice,
    bytes: &[u8],
) -> Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    ensure_up_ring(up, stream, up_used, bytes.len())?;
    let mut pin = match up.ring.alloc(bytes.len()) {
        Ok(p) => p,
        Err(_) => {
            stream.synchronize()?;
            up.ring.reset();
            *up_used = 0;
            up.ring.alloc(bytes.len())?
        }
    };
    let want = pin.len();
    pin.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
    sys::memcpy_async(dst.as_ptr().cast(), pin.ptr().cast(), bytes.len(), sys::MEMCPY_H2D, stream.raw())?;
    *up_used = up_used.saturating_add(want);
    Ok(())
}

/// Upload the host `fcur_n` rows of `slice` to consecutive rows of `dst`,
/// chunked to at most 4 MiB per `up.ring` allocation so `PinnedRing` never
/// needs a chunk larger than its 4 MiB slab size.
pub(super) fn gather_expert_x_h2d(
    up: &mut Up,
    stream: &CudaStream,
    up_used: &mut usize,
    dst: &DeviceSlice,
    states: &[MacroChunkState],
    slice: &[PooledPair],
) -> Result<()> {
    const ROW_BYTES: usize = EMB * 4;
    const MAX_SLICE_ROWS: usize = (4 << 20) / ROW_BYTES;
    for (chunk_idx, sub) in slice.chunks(MAX_SLICE_ROWS).enumerate() {
        let off_bytes = chunk_idx * MAX_SLICE_ROWS * ROW_BYTES;
        let bytes = sub.len() * ROW_BYTES;
        ensure_up_ring(up, stream, up_used, bytes)?;
        let pin = match up.ring.alloc(bytes) {
            Ok(p) => p,
            Err(_) => {
                stream.synchronize()?;
                up.ring.reset();
                *up_used = 0;
                up.ring.alloc(bytes)?
            }
        };
        let dst_base = pin.ptr();
        for (r, p) in sub.iter().enumerate() {
            let src = &states[p.chunk].fcur_n[p.tok * EMB..(p.tok + 1) * EMB];
            // SAFETY: `pin` covers `sub.len() * ROW_BYTES`; `src` covers `ROW_BYTES`.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), dst_base.add(r * ROW_BYTES), ROW_BYTES);
            }
        }
        // SAFETY: `dst` covers `slice.len() * ROW_BYTES`, so `off_bytes + bytes` stays in bounds.
        let dev_dst = unsafe { dst.as_ptr().add(off_bytes) };
        sys::memcpy_async(dev_dst.cast(), dst_base.cast(), bytes, sys::MEMCPY_H2D, stream.raw())?;
        *up_used = up_used.saturating_add(pin.len());
    }
    Ok(())
}

fn build_dp4a_meta(
    base_e: usize,
    g: &ExpertGeom,
    slab_ptrs: &[u64],
    slice: &[PooledPair],
) -> Result<(Vec<u8>, [usize; 7])> {
    let m = slice.len();
    let total = (3 * m + slab_ptrs.len()) * 8 + m * 12;
    let mut blob = Vec::with_capacity(total);
    let mut offs = [0usize; 7];
    for (i, &off_ix) in [2usize, 5, 7].iter().enumerate() {
        offs[i] = blob.len();
        let addr = (base_e as u64 + g.off[off_ix] as u64).to_le_bytes();
        for _ in 0..m {
            blob.extend_from_slice(&addr);
        }
    }
    offs[3] = blob.len();
    for &p in slab_ptrs {
        blob.extend_from_slice(&p.to_le_bytes());
    }
    offs[4] = blob.len();
    for p in slice {
        blob.extend_from_slice(&i32_of(p.chunk)?.to_le_bytes());
    }
    offs[5] = blob.len();
    for p in slice {
        blob.extend_from_slice(&i32_of(p.tok)?.to_le_bytes());
    }
    offs[6] = blob.len();
    for p in slice {
        blob.extend_from_slice(&p.weight.to_le_bytes());
    }
    Ok((blob, offs))
}

pub(super) fn build_pooled_pairs(
    expert: usize,
    states: &[MacroChunkState],
    all_groups: &[Vec<Vec<usize>>],
) -> Vec<PooledPair> {
    let mut out = Vec::new();
    for (chunk, (st, groups)) in states.iter().zip(all_groups.iter()).enumerate() {
        for &pair in &groups[expert] {
            let tok = pair / 8;
            let slot = pair % 8;
            out.push(PooledPair { chunk, tok, weight: st.route_out[tok * 16 + slot] });
        }
    }
    out
}

impl InklingEngine {
    /// Gather the rows of `slice` from the VRAM sets into `dst`. Uses `ch.meta`
    /// for the pair table; later uploads to it are ordered on the stream.
    fn gather_expert_x_sets(
        &mut self,
        ch: &ChunkScratch,
        up_used: &mut usize,
        dst: &DeviceSlice,
        slice: &[PooledPair],
    ) -> Result<()> {
        let mut table = Vec::with_capacity(slice.len() * 4);
        for p in slice {
            table.extend_from_slice(&i32_of(p.tok * 8)?.to_le_bytes());
        }
        let table_dst = ch.meta.range(0, table.len());
        h2d_bytes_ring(&mut self.up, &self.stream, up_used, &table_dst, &table)?;
        let mut start = 0usize;
        // Pairs are ordered by chunk, so each chunk is one contiguous run.
        while start < slice.len() {
            let chunk = slice[start].chunk;
            let rows = slice[start..].iter().take_while(|p| p.chunk == chunk).count();
            // SAFETY: the table and `dst` cover `slice.len()` rows and every
            // pair indexes a token row of its chunk's `fcur_n`.
            unsafe {
                inkwell_prefill_gather(
                    ch.set(chunk).fcur_n.as_f32(),
                    table_dst.as_const_ptr().cast::<i32>().add(start),
                    dst.as_f32().add(start * EMB),
                    i32_of(rows)?, i32_of(EMB)?, self.stream.raw(),
                );
            }
            start += rows;
        }
        Ok(())
    }

    /// Run one expert pooled across all `M` chunks using `exl3::gemm_pf`
    /// (`dp4a` INT8 `bm128`/`bm64`) and accumulate directly into VRAM slabs.
    #[expect(clippy::too_many_arguments, reason = "pooled expert dispatch across VRAM slabs")]
    pub(super) fn run_dp4a_expert_to_slabs(
        &mut self,
        ch: &ChunkScratch,
        layer_ix: usize,
        expert: usize,
        base_e: usize,
        states: &[MacroChunkState],
        all_groups: &[Vec<Vec<usize>>],
        slab_ptrs: &[u64],
        up_used: &mut usize,
        vram_act: Option<&MacroVramAct>,
    ) -> Result<()> {
        let g = self.pool.geom[layer_ix][expert];
        let n_mid = g.gate.n;
        if g.gate.k != EMB || g.up.k != EMB || g.down.n != EMB || g.up.n != n_mid || g.down.k != n_mid {
            return Err(Error::Invalid("unexpected expert shape for pooled dp4a MoE".into()));
        }
        let pairs = build_pooled_pairs(expert, states, all_groups);
        if pairs.is_empty() {
            return Ok(());
        }
        // SAFETY: `base_e` points to a live VRAM slot (hot pool or ch.stage) covering `g.bytes`.
        let mk = |off_ix: usize, len: usize| unsafe {
            DeviceSlice::from_raw((base_e as *mut u8).add(g.off[off_ix]), len)
        };
        let (g_trel, g_suh) = (mk(0, g.gate.trel_bytes()), mk(1, ExpertGeom::suh_bytes(&g.gate)));
        let (u_trel, u_suh) = (mk(3, g.up.trel_bytes()), mk(4, ExpertGeom::suh_bytes(&g.up)));
        let (d_trel, d_svh) = (mk(6, g.down.trel_bytes()), mk(8, ExpertGeom::svh_bytes(&g.down)));
        let m_cap = ch.c.min(256);
        let mut off = 0usize;
        while off < pairs.len() {
            let m = next_dp4a_slice(pairs.len() - off, m_cap);
            let slice = &pairs[off..off + m];
            let x_s = slab(&ch.x_batch, 0, m * EMB);
            if vram_sets(states.len()) {
                self.gather_expert_x_sets(ch, up_used, &x_s, slice)?;
            } else if let Some(act) = vram_act.filter(|a| a.any_fcur_n_pinned()) {
                self.gather_expert_x_vram(ch, up_used, &x_s, states, slice, act)?;
            } else {
                gather_expert_x_h2d(&mut self.up, &self.stream, up_used, &x_s, states, slice)?;
            }
            let (meta_blob, offs) = build_dp4a_meta(base_e, &g, slab_ptrs, slice)?;
            if meta_blob.len() > ch.meta.len() {
                return Err(Error::Invalid("pooled dp4a meta exceeds chunk scratch".into()));
            }
            let meta_dst = ch.meta.range(0, meta_blob.len());
            h2d_bytes_ring(&mut self.up, &self.stream, up_used, &meta_dst, &meta_blob)?;

            let xh_gu_had = slab(&ch.xh_rows, 0, m * EMB);
            let xh_gu_gemm = ch.xh_rows.range(0, dp4a_xh_elems(m, EMB) * 4);
            let t_g = slab(&ch.t_rows, 0, m * n_mid);
            let t_u = slab(&ch.t_rows, m * n_mid, m * n_mid);
            for (suh, trel, t, rate) in [
                (&g_suh, &g_trel, &t_g, g.gate.rate),
                (&u_suh, &u_trel, &t_u, g.up.rate),
            ] {
                // One kernel for Hadamard + Q8 quantization; `false` enqueues nothing.
                let src = exl3::PfInput::Had(&x_s, suh);
                if exl3::try_pf_fused(src, trel, &xh_gu_gemm, t, None, m, EMB, n_mid, rate, &self.stream)? {
                    FUSED_SEEN.store(true, Ordering::Relaxed);
                } else {
                    exl3::had_in_pf(&x_s, suh, &xh_gu_had, m, EMB, &self.stream)?;
                    exl3::gemm_pf(trel, &xh_gu_gemm, t, m, EMB, n_mid, rate, &self.stream)?;
                }
            }

            let xh_dn_had = slab(&ch.xh_rows, 0, m * n_mid);
            let xh_dn_gemm = ch.xh_rows.range(0, dp4a_xh_elems(m, n_mid) * 4);
            let t_dn = slab(&ch.t_rows, 0, m * EMB);
            let dn_out = slab(&ch.dn_all, 0, m * EMB);
            let meta_ptr = ch.meta.as_const_ptr();
            let m_i = i32_of(m)?;
            // SAFETY: metadata tables cover `m` rows and `slab_ptrs.len()` pointers;
            // all device buffers stay strictly within `ChunkScratch`.
            unsafe {
                let p_u64 = |o: usize| meta_ptr.add(o).cast::<u64>();
                inkwell_prefill_epilogue_gu_had_in(
                    t_g.as_f32(), t_u.as_f32(), xh_dn_had.as_f32(),
                    p_u64(offs[0]), p_u64(offs[1]), p_u64(offs[2]),
                    m_i, i32_of(n_mid)?, self.cfg.situ_beta, self.cfg.situ_linear_beta,
                    self.stream.raw(),
                );
            }
            exl3::gemm_pf(&d_trel, &xh_dn_gemm, &t_dn, m, n_mid, EMB, g.down.rate, &self.stream)?;
            exl3::had_out_pf(&t_dn, &d_svh, &dn_out, m, EMB, &self.stream)?;
            // SAFETY: unique `(chunk, tok)` pairs within this expert make scatter race-free.
            unsafe {
                inkwell_prefill_scatter_wadd_slabs(
                    dn_out.as_f32(),
                    meta_ptr.add(offs[3]).cast::<u64>(),
                    meta_ptr.add(offs[4]).cast::<i32>(),
                    meta_ptr.add(offs[5]).cast::<i32>(),
                    meta_ptr.add(offs[6]).cast::<f32>(),
                    m_i,
                    i32_of(EMB)?,
                    self.stream.raw(),
                );
            }
            off += m;
        }
        Ok(())
    }

    /// Run experts the pooled `dp4a` paths cannot take with the exact FP32
    /// grouped-GEMV kernel and accumulate directly into VRAM `moe_out` slabs.
    #[expect(clippy::too_many_arguments, reason = "FP32 fallback wave accumulating into VRAM slabs")]
    pub(super) fn run_fp32_wave_to_slabs(
        &mut self,
        ch: &mut ChunkScratch,
        layer_ix: usize,
        wave: &[usize],
        bases: &[usize; 128],
        states: &[MacroChunkState],
        all_groups: &[Vec<Vec<usize>>],
        vram_slabs: &[DeviceSlice],
        up_used: &mut usize,
        vram_act: Option<&MacroVramAct>,
    ) -> Result<()> {
        for (m, (st, groups)) in states.iter().zip(all_groups.iter()).enumerate() {
            let wave_m: Vec<usize> = wave.iter().copied().filter(|&e| !groups[e].is_empty()).collect();
            if wave_m.is_empty() { continue; }
            let c = st.c;
            if vram_sets(states.len()) {
                ch.select_set(m);
            } else if let Some(src) = vram_act.and_then(|a| a.fcur_n_slice(m)) {
                let dst = ch.fcur_n;
                self.d2d(&dst, &src, c * EMB)?;
            } else {
                // SAFETY: host f32 slices cover `len * 4` bytes on little-endian targets.
                let fcur_b = unsafe { std::slice::from_raw_parts(st.fcur_n.as_ptr().cast::<u8>(), st.fcur_n.len() * 4) };
                h2d_bytes_ring(&mut self.up, &self.stream, up_used, &ch.fcur_n, fcur_b)?;
            }
            ensure_up_ring(&mut self.up, &self.stream, up_used, ch.meta.len())?;
            self.launch_moe_wave(ch, layer_ix, &wave_m, bases, groups, moe_nc(c))?;
            *up_used = up_used.saturating_add(ch.meta.len());
            let mut mask = vec![0u8; c * 8];
            for &e in &wave_m {
                for &p in &groups[e] { mask[p] = 1; }
            }
            // SAFETY: host f32 slice covers `len * 4` bytes.
            let route_b = unsafe { std::slice::from_raw_parts(st.route_out.as_ptr().cast::<u8>(), st.route_out.len() * 4) };
            h2d_bytes_ring(&mut self.up, &self.stream, up_used, &ch.route_out, route_b)?;
            let mask_dst = ch.logits.range(0, mask.len());
            h2d_bytes_ring(&mut self.up, &self.stream, up_used, &mask_dst, &mask)?;
            // SAFETY: ch.dn_all holds wave_m rows, ch.route_out c*16 f32,
            // ch.logits c*8 mask bytes, and vram_slabs[m] c*EMB f32.
            unsafe {
                inkwell_prefill_wsum_pairs(
                    ch.dn_all.as_f32(), ch.route_out.as_f32(), ch.logits.as_const_ptr(),
                    vram_slabs[m].as_f32(), i32_of(c)?, i32_of(EMB)?, self.stream.raw(),
                );
            }
        }
        Ok(())
    }
}
