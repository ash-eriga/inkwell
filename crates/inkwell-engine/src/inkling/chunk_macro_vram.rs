//! VRAM activation residency glue for Inkling macro-block prefill
//! (`INKWELL_INK_MACRO_VRAM_ACT`).
//!
//! Borrows dead `ChunkScratch::alt` slots first (`0` extra VRAM, `0` expert
//! cache impact) and optionally allocates additional `fcur_n`/`cur` planes
//! strictly above `max(configured_reserve, 1024 MiB) + 64 MiB`.

use inkwell_core::{Error, Result};
use inkwell_cuda::{sys, DeviceSlice};

use super::chunk::{i32_of, slab, ChunkScratch, BANK_SLOTS, EMB};
use super::chunk_macro_dp4a::{gather_expert_x_h2d, h2d_bytes_ring, PooledPair};
use super::chunk_macro_io::{h2d_f32_chunked, vram_sets, MacroChunkState};
use super::chunk_macro_vram_plan::{
    encode_gather_meta, pack_gather_batch, plan_vram_act_residency, token_row_offset_bytes,
    ActPinTier, VramActPlan, ALT_BORROW_SLOTS, DESKTOP_VRAM_RESERVE_BYTES,
    MACRO_ACT_ROW_BYTES, MACRO_VRAM_ACT_MARGIN_BYTES,
};
use super::ffi::inkwell_prefill_gather_u32;
use super::scratch::OwnedAllocs;
use super::InklingEngine;

/// Whether `INKWELL_INK_MACRO_VRAM_ACT` is enabled in `RuntimeConfig`.
pub(super) fn macro_vram_act_enabled() -> bool {
    inkwell_core::runtime_config::RuntimeConfig::global()
        .is_ok_and(|cfg| cfg.inkling().macro_vram_act)
}

/// Borrow the 13 strictly disjoint `ch.c * EMB` FP32 slots inside
/// `ChunkScratch::alt`. Safe whenever `n_chunks > 2` (when `vram_sets` is
/// inactive and `select_set` is never called).
pub(super) fn alt_borrow_slices(ch: &ChunkScratch) -> Vec<DeviceSlice> {
    let stride = ch.c * EMB;
    let mut out = Vec::with_capacity(ALT_BORROW_SLOTS);
    for i in 0..BANK_SLOTS {
        out.push(slab(&ch.alt.bank, i * stride, stride));
    }
    for i in 0..2 {
        out.push(slab(&ch.alt.bank_outs, i * stride, stride));
    }
    out.push(slab(&ch.alt.cur, 0, stride));
    out.push(slab(&ch.alt.fcur_n, 0, stride));
    out.push(slab(&ch.alt.prelude, 0, stride));
    out
}

/// Per-macro-block VRAM residency state for `fcur_n` and `cur` FP32 planes.
pub(super) struct MacroVramAct {
    pub(super) plan: VramActPlan,
    fcur_n: Vec<Option<DeviceSlice>>,
    cur: Vec<Option<DeviceSlice>>,
    fcur_n_ptrs: Vec<u64>,
    _extra: OwnedAllocs,
}

impl MacroVramAct {
    /// Plan and acquire VRAM activation slots for one macro-block.
    /// Never shrinks the expert pool or dips below the 1024 MiB desktop reserve.
    pub(super) fn allocate(ch: &ChunkScratch, chunk_lens: &[usize], enabled: bool) -> Self {
        let free_vram = if enabled && !vram_sets(chunk_lens.len()) {
            sys::device_info(0).map_or(0, |info| info.free_mem)
        } else {
            0
        };
        let configured_reserve = inkwell_core::runtime_config::RuntimeConfig::global()
            .ok()
            .and_then(|cfg| cfg.resources().pool_reserve_mib)
            .map_or(DESKTOP_VRAM_RESERVE_BYTES, |mib| mib.saturating_mul(1 << 20));
        let mut plan = plan_vram_act_residency(
            chunk_lens,
            ch.c,
            ALT_BORROW_SLOTS,
            free_vram,
            configured_reserve,
            MACRO_VRAM_ACT_MARGIN_BYTES,
            enabled,
        );
        let n = chunk_lens.len();
        let mut fcur_n = vec![None; n];
        let mut cur = vec![None; n];
        let mut extra = OwnedAllocs::new();

        if plan.any_fcur_n_pinned() {
            let mut alt = alt_borrow_slices(ch).into_iter();
            let mut got_fcur_n = 0usize;
            let mut got_borrowed = 0usize;
            let mut got_extra_fcur_n = 0usize;
            let mut got_extra_cur = 0usize;
            let mut got_extra_bytes = 0usize;
            for (ix, &c) in chunk_lens.iter().enumerate().take(plan.fcur_n_pinned) {
                let (slot, used_extra) = if let Some(s) = alt.next() {
                    (Some(s.range(0, c * MACRO_ACT_ROW_BYTES)), false)
                } else {
                    (extra.alloc_f32(c * EMB).ok(), true)
                };
                if slot.is_none() {
                    break;
                }
                if used_extra {
                    got_extra_fcur_n += 1;
                    got_extra_bytes = got_extra_bytes.saturating_add(c * MACRO_ACT_ROW_BYTES);
                } else {
                    got_borrowed += 1;
                }
                fcur_n[ix] = slot;
                got_fcur_n += 1;
            }
            let mut got_cur = 0usize;
            if got_fcur_n == n {
                for (ix, &c) in chunk_lens.iter().enumerate().take(plan.cur_pinned) {
                    let (slot, used_extra) = if let Some(s) = alt.next() {
                        (Some(s.range(0, c * MACRO_ACT_ROW_BYTES)), false)
                    } else {
                        (extra.alloc_f32(c * EMB).ok(), true)
                    };
                    if slot.is_none() {
                        break;
                    }
                    if used_extra {
                        got_extra_cur += 1;
                        got_extra_bytes = got_extra_bytes.saturating_add(c * MACRO_ACT_ROW_BYTES);
                    } else {
                        got_borrowed += 1;
                    }
                    cur[ix] = slot;
                    got_cur += 1;
                }
            }
            plan.fcur_n_pinned = got_fcur_n;
            plan.cur_pinned = got_cur;
            plan.borrowed_slots = got_borrowed;
            plan.extra_fcur_n_slots = got_extra_fcur_n;
            plan.extra_cur_slots = got_extra_cur;
            plan.extra_vram_bytes = got_extra_bytes;
            plan.tier = match (got_fcur_n, got_cur) {
                (0, _) => ActPinTier::HostOnly,
                (f, _) if f < n => ActPinTier::PartialFcurN,
                (_, 0) => ActPinTier::FullFcurN,
                (_, k) if k < n => ActPinTier::FullFcurNPartialCur,
                _ => ActPinTier::FullFcurNAndCur,
            };
        }

        if inkwell_core::runtime_config::RuntimeConfig::global()
            .is_ok_and(|cfg| cfg.inkling().profiler_policy.host_prof)
        {
            eprintln!(
                "macro_vram_act enabled={} tier={:?} n_chunks={} fcur_n_pinned={} cur_pinned={} borrowed_alt={} extra_fcur_n={} extra_cur={} extra_mib={:.2} usable_mib={:.2} free_mib={:.2}",
                enabled,
                plan.tier,
                plan.n_chunks,
                plan.fcur_n_pinned,
                plan.cur_pinned,
                plan.borrowed_slots,
                plan.extra_fcur_n_slots,
                plan.extra_cur_slots,
                plan.extra_vram_bytes as f64 / (1024.0 * 1024.0),
                plan.usable_extra_bytes as f64 / (1024.0 * 1024.0),
                free_vram as f64 / (1024.0 * 1024.0),
            );
        }

        let fcur_n_ptrs = fcur_n
            .iter()
            .map(|s| s.map_or(0u64, |d| d.as_const_ptr() as u64))
            .collect();

        Self { plan, fcur_n, cur, fcur_n_ptrs, _extra: extra }
    }

    pub(super) fn fcur_n_slice(&self, ix: usize) -> Option<DeviceSlice> {
        self.fcur_n.get(ix).copied().flatten()
    }

    pub(super) fn cur_slice(&self, ix: usize) -> Option<DeviceSlice> {
        self.cur.get(ix).copied().flatten()
    }

    pub(super) fn all_fcur_n_pinned(&self) -> bool {
        self.plan.all_fcur_n_pinned()
    }

    pub(super) fn any_fcur_n_pinned(&self) -> bool {
        self.plan.any_fcur_n_pinned()
    }
}

impl InklingEngine {
    /// Upload initial `cur` embeddings once for chunks whose `cur` is pinned in
    /// VRAM, then drop the host copy for the rest of the macro-block.
    pub(super) fn init_macro_vram_cur(
        &mut self,
        states: &mut [MacroChunkState],
        vram_act: &MacroVramAct,
    ) -> Result<()> {
        if vram_act.plan.cur_pinned_count() == 0 {
            return Ok(());
        }
        for (ix, st) in states.iter_mut().enumerate() {
            if let Some(dst) = vram_act.cur_slice(ix) {
                h2d_f32_chunked(&mut self.up, &self.stream, &dst, &st.cur)?;
                st.cur = Vec::new();
            }
        }
        self.stream.synchronize()?;
        self.up.ring.reset();
        self.down.reset();
        Ok(())
    }

    /// Gather routed activations for `slice` into `dst`, using the compact
    /// `u32` indexed `float4` device gather kernel for VRAM-pinned chunks and
    /// falling back to H2D only for unpinned tail chunks (empty when full).
    #[expect(clippy::too_many_arguments, reason = "dispatches device gather and optional host tail upload")]
    pub(super) fn gather_expert_x_vram(
        &mut self,
        ch: &ChunkScratch,
        up_used: &mut usize,
        dst: &DeviceSlice,
        states: &[MacroChunkState],
        slice: &[PooledPair],
        vram_act: &MacroVramAct,
    ) -> Result<()> {
        // `build_pooled_pairs` emits pairs sorted by ascending `chunk`, so
        // pinned chunks form a contiguous prefix `[0..split)`.
        let pinned_chunks = vram_act.plan.fcur_n_pinned;
        let split = slice.partition_point(|p| p.chunk < pinned_chunks);
        if split > 0 {
            let chunk_lens: Vec<usize> = states.iter().map(|s| s.c).collect();
            let pairs: Vec<(usize, usize)> = slice[..split].iter().map(|p| (p.chunk, p.tok)).collect();
            let (idx, _) = pack_gather_batch(&pairs, &chunk_lens, pinned_chunks)
                .map_err(|msg| Error::Invalid(msg.into()))?;
            let meta_bytes = encode_gather_meta(&vram_act.fcur_n_ptrs, &idx);
            if meta_bytes.len() > ch.meta.len() {
                return Err(Error::Invalid("vram gather index table exceeds chunk scratch".into()));
            }
            let meta_dst = ch.meta.range(0, meta_bytes.len());
            h2d_bytes_ring(&mut self.up, &self.stream, up_used, &meta_dst, &meta_bytes)?;
            let idx_off = vram_act.fcur_n_ptrs.len() * 8;
            // SAFETY: `meta_dst` holds `n_chunks` u64 plane pointers followed by
            // `split` packed u32 indices validated against `chunk_lens`; `dst`
            // covers `slice.len() * EMB` f32s.
            unsafe {
                inkwell_prefill_gather_u32(
                    meta_dst.as_const_ptr().cast::<u64>(),
                    meta_dst.as_const_ptr().add(idx_off).cast::<u32>(),
                    dst.as_f32(),
                    i32_of(split)?,
                    i32_of(EMB)?,
                    self.stream.raw(),
                );
            }
        }
        if split < slice.len() {
            let tail_dst = dst.range(split * MACRO_ACT_ROW_BYTES, (slice.len() - split) * MACRO_ACT_ROW_BYTES);
            gather_expert_x_h2d(&mut self.up, &self.stream, up_used, &tail_dst, states, &slice[split..])?;
        }
        Ok(())
    }

    /// Resolve distinct token activation pointers for a row-table wave:
    /// VRAM-pinned chunks point directly at their resident `fcur_n` plane
    /// (zero H2D copy, zero gather launch); unpinned chunks upload only their
    /// subset into `ch.x_batch`.
    pub(super) fn resolve_row_x_ptrs(
        &mut self,
        ch: &ChunkScratch,
        up_used: &mut usize,
        states: &[MacroChunkState],
        tokens: &[PooledPair],
        vram_act: &MacroVramAct,
    ) -> Result<Vec<u64>> {
        let mut x_ptrs = Vec::with_capacity(tokens.len());
        if vram_act.all_fcur_n_pinned() {
            for p in tokens {
                let off = token_row_offset_bytes(p.tok, states[p.chunk].c)
                    .map_err(|msg| Error::Invalid(msg.into()))?;
                x_ptrs.push(vram_act.fcur_n_ptrs[p.chunk] + off as u64);
            }
            return Ok(x_ptrs);
        }
        let mut host_tokens = Vec::new();
        let mut host_slots = Vec::with_capacity(tokens.len());
        for p in tokens {
            if p.chunk < vram_act.plan.fcur_n_pinned {
                host_slots.push(None);
            } else {
                host_slots.push(Some(host_tokens.len()));
                host_tokens.push(*p);
            }
        }
        if !host_tokens.is_empty() {
            let x_s = ch.x_batch.range(0, host_tokens.len() * MACRO_ACT_ROW_BYTES);
            gather_expert_x_h2d(&mut self.up, &self.stream, up_used, &x_s, states, &host_tokens)?;
        }
        let host_base = ch.x_batch.as_const_ptr() as u64;
        for (p, hslot) in tokens.iter().zip(host_slots) {
            if let Some(slot) = hslot {
                x_ptrs.push(host_base + (slot * MACRO_ACT_ROW_BYTES) as u64);
            } else {
                let off = token_row_offset_bytes(p.tok, states[p.chunk].c)
                    .map_err(|msg| Error::Invalid(msg.into()))?;
                x_ptrs.push(vram_act.fcur_n_ptrs[p.chunk] + off as u64);
            }
        }
        Ok(x_ptrs)
    }
}
