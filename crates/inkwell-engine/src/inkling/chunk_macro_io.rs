//! Host-RAM budgeting and chunked H2D/D2H helpers for macro-block prefill.

use inkwell_core::Result;
use inkwell_cuda::{sys, CudaStream, DeviceSlice, PinnedRing};

use super::chunk::{slab, ChunkScratch, BANK_SLOTS, EMB};
use super::chunk_macro_vram::MacroVramAct;
use super::chunk_visit::VisitPlan;
use super::weights::Up;
use super::InklingEngine;

/// Whether a macro-block of `n_chunks` keeps its inter-visit state in the two
/// VRAM `ChunkSet`s (chunk `i` owns set `i`) instead of host buffers.
pub(super) const fn vram_sets(n_chunks: usize) -> bool {
    n_chunks == 2
}

/// Total host macro buffer cap (`512 MiB` comfortably holds `M = 16` at `c = 256`).
pub(super) const MACRO_HOST_BUDGET_CAP_BYTES: usize = 512 << 20;
/// Safety margin retained above the host RAM reserve when sizing macro-blocks.
pub(super) const MACRO_RESERVE_MARGIN_BYTES: usize = 256 << 20;

/// Conservative worst-case host RAM per chunk inside a macro-block.
/// Keeps only `moe_out` (`2.25 MiB` at `c = 256`) rather than `dn_all` (`18 MiB`).
pub(super) fn macro_chunk_host_bytes(chunk_c: usize, hidden_loopcd: bool, has_mtp: bool) -> usize {
    let emb_bytes = chunk_c.saturating_mul(EMB).saturating_mul(4);
    // cur + prelude + bank[8] + bank_outs[2] + fcur_n + moe_out
    let mut total = emb_bytes.saturating_mul(1 + 1 + BANK_SLOTS + 2 + 1 + 1);
    total = total.saturating_add(chunk_c.saturating_mul(16 * 4)); // route_out
    if hidden_loopcd {
        total = total.saturating_add(emb_bytes);
    }
    if has_mtp {
        total = total.saturating_add(emb_bytes.saturating_mul(3));
    }
    total
}

/// Choose macro-block size `M` in chunks (`1..=min(ceil(n/c), macro_cap)`),
/// counting evictable `SmartMemory` slab bytes alongside `MemAvailable` and
/// capping total host macro buffer spend at [`MACRO_HOST_BUDGET_CAP_BYTES`].
#[expect(clippy::too_many_arguments, reason = "pure sizing formula with explicit test inputs")]
pub(super) fn choose_macro_chunks(
    n_tokens: usize,
    chunk_c: usize,
    macro_cap: usize,
    available_bytes: usize,
    smart_reclaimable_bytes: usize,
    reserve_bytes: usize,
    hidden_loopcd: bool,
    has_mtp: bool,
) -> usize {
    if chunk_c == 0 || macro_cap <= 1 || n_tokens <= chunk_c {
        return 1;
    }
    let max_chunks = n_tokens.div_ceil(chunk_c).min(macro_cap);
    let per_chunk = macro_chunk_host_bytes(chunk_c, hidden_loopcd, has_mtp);
    if per_chunk == 0 {
        return 1;
    }
    let effective_avail = available_bytes.saturating_add(smart_reclaimable_bytes);
    let floor = reserve_bytes.saturating_add(MACRO_RESERVE_MARGIN_BYTES);
    let headroom = effective_avail.saturating_sub(floor).min(MACRO_HOST_BUDGET_CAP_BYTES);
    (headroom / per_chunk).clamp(1, max_chunks)
}

/// Per-chunk host FP32 inter-visit state kept across the 48 visits of a macro-block.
pub(super) struct MacroChunkState {
    pub(super) c: usize,
    pub(super) pos0: usize,
    pub(super) cur: Vec<f32>,
    pub(super) prelude: Vec<f32>,
    pub(super) bank: [Vec<f32>; BANK_SLOTS],
    pub(super) bank_outs: [Vec<f32>; 2],
    pub(super) taus: Vec<f32>,
    pub(super) fcur_n: Vec<f32>,
    pub(super) route_out: Vec<f32>,
    pub(super) moe_out: Vec<f32>,
    pub(super) moe_init: bool,
    pub(super) loopcd_snap: Vec<f32>,
    pub(super) taps: [Vec<f32>; 3],
}

/// Which `bank` slots a visit's Phase A needs uploaded before `visit_pre_moe`.
pub(super) fn needed_bank_slots(layer_ix: usize, msgs: bool, plan: &VisitPlan) -> [bool; BANK_SLOTS] {
    let mut need = [false; BANK_SLOTS];
    if msgs {
        for &s in &plan.bank_slots {
            if s < BANK_SLOTS { need[s] = true; }
        }
    }
    if layer_ix >= 1 {
        for &s in &plan.attn_slots {
            if s < BANK_SLOTS { need[s] = true; }
        }
    }
    for &s in &plan.ffn_slots {
        if s < BANK_SLOTS && plan.push_slot != Some(s) {
            need[s] = true;
        }
    }
    need
}

impl InklingEngine {
    pub(super) fn init_macro_states(
        &self,
        ch_c: usize,
        ids: &[u32],
        pos_start: u32,
        skip_fcur_n_pinned: usize,
    ) -> Result<Vec<MacroChunkState>> {
        let n_chunks = ids.len().div_ceil(ch_c);
        let mut states = Vec::with_capacity(n_chunks);
        let mut off = 0usize;
        for (ix, part) in ids.chunks(ch_c).enumerate() {
            let c = part.len();
            let pos0 = pos_start + u32::try_from(off).map_err(|_| inkwell_core::Error::Invalid("macro offset overflow".into()))?;
            let skip_fn = vram_sets(n_chunks) || ix < skip_fcur_n_pinned;
            states.push(MacroChunkState {
                c,
                pos0: pos0 as usize,
                cur: self.build_chunk_emb(part)?,
                prelude: Vec::new(),
                bank: std::array::from_fn(|_| Vec::new()),
                bank_outs: std::array::from_fn(|_| Vec::new()),
                taus: Self::build_chunk_taus(pos0, c),
                fcur_n: if skip_fn { Vec::new() } else { vec![0.0f32; c * EMB] },
                route_out: vec![0.0f32; c * 16],
                moe_out: Vec::new(),
                moe_init: false,
                loopcd_snap: Vec::new(),
                taps: std::array::from_fn(|_| Vec::new()),
            });
            off += c;
        }
        Ok(states)
    }

    /// Upload the host state one visit's Phase A reads (host-backed blocks only).
    #[expect(clippy::too_many_arguments, reason = "per-chunk visit input upload")]
    pub(super) fn upload_visit_state(
        &mut self,
        ch: &ChunkScratch,
        st: &MacroChunkState,
        ix: usize,
        vram_act: Option<&MacroVramAct>,
        need_bank: &[bool; BANK_SLOTS],
        plan: &VisitPlan,
        msgs: bool,
        is_swa: bool,
    ) -> Result<()> {
        let emb = st.c * EMB;
        if !is_swa {
            h2d_f32_chunked(&mut self.up, &self.stream, &ch.tau, &st.taus)?;
        }
        if let Some(src) = vram_act.and_then(|a| a.cur_slice(ix)) {
            let dst = ch.cur;
            self.d2d(&dst, &src, emb)?;
        } else {
            h2d_f32_chunked(&mut self.up, &self.stream, &ch.cur, &st.cur)?;
        }
        if plan.pass2_reset.is_some() && !st.prelude.is_empty() {
            h2d_f32_chunked(&mut self.up, &self.stream, &ch.prelude, &st.prelude)?;
        }
        if msgs {
            if let Some(k) = plan.bank_out_active {
                if plan.pass2_reset != Some(k) && !st.bank_outs[k].is_empty() {
                    let dst = slab(&ch.bank_outs, k * emb, emb);
                    h2d_f32_chunked(&mut self.up, &self.stream, &dst, &st.bank_outs[k])?;
                }
            }
        }
        for (s, &need) in need_bank.iter().enumerate() {
            if need && !st.bank[s].is_empty() {
                let dst = slab(&ch.bank, s * emb, emb);
                h2d_f32_chunked(&mut self.up, &self.stream, &dst, &st.bank[s])?;
            }
        }
        Ok(())
    }

    /// Save the state one visit's Phase A produced (host-backed blocks only).
    pub(super) fn download_visit_state(
        &mut self,
        ch: &ChunkScratch,
        st: &mut MacroChunkState,
        ix: usize,
        vram_act: Option<&MacroVramAct>,
        plan: &VisitPlan,
    ) -> Result<()> {
        let emb = st.c * EMB;
        if plan.loop_enter {
            st.prelude.resize(emb, 0.0);
            d2h_f32_chunked(&mut self.down, &self.stream, &ch.prelude, &mut st.prelude)?;
        }
        if let Some(k) = plan.pass2_reset {
            st.bank_outs[k].resize(emb, 0.0);
            let src = slab(&ch.bank_outs, k * emb, emb);
            d2h_f32_chunked(&mut self.down, &self.stream, &src, &mut st.bank_outs[k])?;
        }
        if let Some(slot) = plan.push_slot {
            st.bank[slot].resize(emb, 0.0);
            let src = slab(&ch.bank, slot * emb, emb);
            d2h_f32_chunked(&mut self.down, &self.stream, &src, &mut st.bank[slot])?;
        }
        if let Some(dst) = vram_act.and_then(|a| a.cur_slice(ix)) {
            let src = ch.cur;
            self.d2d(&dst, &src, emb)?;
        } else {
            d2h_f32_chunked(&mut self.down, &self.stream, &ch.cur, &mut st.cur)?;
        }
        if let Some(dst) = vram_act.and_then(|a| a.fcur_n_slice(ix)) {
            let src = ch.fcur_n;
            self.d2d(&dst, &src, emb)
        } else {
            d2h_f32_chunked(&mut self.down, &self.stream, &ch.fcur_n, &mut st.fcur_n)
        }
    }

    /// One pinned block for the router outputs of all `n_chunks` chunks of a
    /// visit, so Phase A drains the stream once instead of after every chunk.
    /// `None` (not `wanted`, or no room in `down`) means one drain per chunk.
    /// Phase A must start with `down` rewound.
    pub(super) fn route_batch(&mut self, wanted: bool, n_chunks: usize, chunk_c: usize) -> Option<inkwell_cuda::PinnedBlock> {
        if !wanted {
            return None;
        }
        self.down.alloc(n_chunks * chunk_c * ROUTE_ROW_BYTES).ok()
    }

    /// Bring chunk `ix`'s router output back: queued into its slice of `batch`,
    /// or synchronously without one. The host groups pairs by expert, so Phase B
    /// always needs it.
    pub(super) fn fetch_route_out(
        &mut self,
        ch: &ChunkScratch,
        st: &mut MacroChunkState,
        ix: usize,
        batch: Option<&inkwell_cuda::PinnedBlock>,
    ) -> Result<()> {
        let Some(pin) = batch else {
            // This drains the stream, which makes the ring resets safe.
            d2h_f32_chunked(&mut self.down, &self.stream, &ch.route_out, &mut st.route_out)?;
            self.up.ring.reset();
            self.down.reset();
            return Ok(());
        };
        // SAFETY: slice `ix` of `ch.c` rows lies inside `pin` and `st.c <= ch.c`.
        // The copy is stream-ordered before the next chunk rewrites `route_out`.
        let dst = unsafe { pin.ptr().add(ix * ch.c * ROUTE_ROW_BYTES) };
        sys::memcpy_async(dst.cast(), ch.route_out.as_const_ptr().cast(), st.c * ROUTE_ROW_BYTES, sys::MEMCPY_D2H, self.stream.raw())
    }

    /// Drain the stream once and hand every chunk its queued router output.
    pub(super) fn finish_route_out(
        &mut self,
        batch: Option<&inkwell_cuda::PinnedBlock>,
        states: &mut [MacroChunkState],
        chunk_c: usize,
    ) -> Result<()> {
        let Some(pin) = batch else {
            return Ok(());
        };
        self.stream.synchronize()?;
        for (ix, st) in states.iter_mut().enumerate() {
            // SAFETY: the queued copies are complete; `route_out` holds `st.c` rows.
            unsafe {
                let src = pin.ptr().add(ix * chunk_c * ROUTE_ROW_BYTES);
                std::ptr::copy_nonoverlapping(src, st.route_out.as_mut_ptr().cast::<u8>(), st.c * ROUTE_ROW_BYTES);
            }
        }
        self.up.ring.reset();
        self.down.reset();
        Ok(())
    }
}

/// Router output bytes per token: 8 weights and 8 expert ids.
const ROUTE_ROW_BYTES: usize = 16 * 4;

/// Upload an `f32` slice to `dst` via `up.ring` in `<= 4 MiB` chunks.
pub(super) fn h2d_f32_chunked(up: &mut Up, stream: &CudaStream, dst: &DeviceSlice, data: &[f32]) -> Result<()> {
    const MAX_BYTES: usize = 4 << 20;
    let total = data.len() * 4;
    let mut off = 0usize;
    while off < total {
        let take = (total - off).min(MAX_BYTES);
        let pin = match up.ring.alloc(take) {
            Ok(p) => p,
            Err(_) => {
                stream.synchronize()?;
                up.ring.reset();
                up.ring.alloc(take)?
            }
        };
        // SAFETY: `data` covers `total` bytes in host memory; `pin` covers `take`.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>().add(off), pin.ptr(), take);
            sys::memcpy_async(dst.as_ptr().add(off).cast(), pin.ptr().cast(), take, sys::MEMCPY_H2D, stream.raw())?;
        }
        off += take;
    }
    Ok(())
}

/// Download `src` into an `f32` slice via `down` in `<= 4 MiB` chunks.
pub(super) fn d2h_f32_chunked(down: &mut PinnedRing, stream: &CudaStream, src: &DeviceSlice, dst: &mut [f32]) -> Result<()> {
    const MAX_BYTES: usize = 4 << 20;
    let total = dst.len() * 4;
    let mut off = 0usize;
    while off < total {
        let take = (total - off).min(MAX_BYTES);
        let pin = match down.alloc(take) {
            Ok(p) => p,
            Err(_) => {
                stream.synchronize()?;
                down.reset();
                down.alloc(take)?
            }
        };
        // SAFETY: `src` covers `total` bytes on device; `pin` covers `take`.
        unsafe {
            sys::memcpy_async(pin.ptr().cast(), src.as_const_ptr().add(off).cast(), take, sys::MEMCPY_D2H, stream.raw())?;
        }
        stream.synchronize()?;
        // SAFETY: stream drained above; `dst` covers `total` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(pin.ptr(), dst.as_mut_ptr().cast::<u8>().add(off), take);
        }
        down.reset();
        off += take;
    }
    Ok(())
}
