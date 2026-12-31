use super::{Weights, VramArena, PinnedRing, GpuContext, Result, Plan, nlen, k, MAX_DRAFTS, state, MAX_ROWS, kv_ram, MTP_KV_POS, ple, mtp, weights, step, Error, DeviceSlice, StreamPool, Engine};

/// Build the device state plan after the weights are resident.
#[expect(clippy::fn_params_excessive_bools, reason = "KV format flag is propagated through the CUDA plan allocation")]
pub(super) fn build_plan(
    w: &Weights,
    perm: &mut VramArena,
    ring: &mut PinnedRing,
    gpu: &GpuContext,
    cap: usize,
    nvfp4: bool,
    prefill_rows: usize,
) -> Result<Plan> {
    let cfg_seats = inkwell_core::runtime_config::RuntimeConfig::global()?.qwen4().kv_seats.max(kv_ram::MIN_SEATS);
    // Keep <=18K contexts 100% identity-mapped in VRAM; when context overflows
    // into wave mode (e.g. 64K) without an explicit seat override, cap seats at
    // 12,288 (6x sparse window) to reclaim ~37 MiB (~48 MoE VRAM bank slots).
    let seats = if cap > cfg_seats && inkwell_core::runtime_config::startup_var_os("INKWELL_Q4_KV_SEATS").is_none() {
        cfg_seats.min(12_288)
    } else {
        cap.min(cfg_seats)
    };
    let cfg = &w.config;
    let mut rec = Vec::with_capacity(cfg.n_layer as usize);
    let mut attn = Vec::with_capacity(cfg.n_layer as usize);
    let state_len = nlen(cfg.ssm_state_len()) * 4;
    let conv_len = (k::SSM_CONV_K - 1) * k::SSM_CONV_CHANNELS * 4;
    let pending_len = MAX_DRAFTS * k::DELTANET_PENDING * 4;
    let kv_cell = 2 * k::N_HEAD_KV * k::HEAD_DIM * 2;
    let qsa_max = cap / state::QSA_POOL + 1;
    for l in 0..cfg.n_layer {
        if cfg.is_recurrent(l) {
            let state = perm.alloc(state_len)?;
            let conv = perm.alloc(conv_len)?;
            let pending = perm.alloc(pending_len * 2)?;
            let snaps = (0..MAX_ROWS - 1)
                .map(|_| perm.alloc(conv_len))
                .collect::<Result<Vec<_>>>()?;
            rec.push(Some(state::RecState {
                state,
                conv,
                pending,
                pending_bank: 0,
                pending_slots: 0,
                snaps,
            }));
            attn.push(None);
        } else {
            let kv = perm.alloc(if nvfp4 { seats * k::KV_NVFP4_CELL_BYTES } else { cap * kv_cell })?;
            let qsa = perm.alloc(qsa_max * state::QSA_ROW)?;
            attn.push(Some(state::AttnState {
                kv,
                kv_ram: if nvfp4 { Some(kv_ram::Layer::new(cap, seats)?) } else { None },
                qsa,
                cells: 0,
                acc: vec![0.0; k::IDX_DIM],
                acc_dev: perm.alloc(k::IDX_DIM * 4)?,
                acc_snaps: (0..MAX_ROWS)
                    .map(|_| perm.alloc(k::IDX_DIM * 4))
                    .collect::<Result<Vec<_>>>()?,
                acc_on_device: false,
                acc_n: 0,
                pools: 0,
            }));
            rec.push(None);
        }
    }
    let attn_scr = perm.alloc(state::attn_scratch_bytes(state::QSA_DENSE_CELLS))?;
    let freq = upload_f64_freq(cfg, perm, ring, gpu)?;
    let bt = perm.alloc(4)?;
    // A 4-byte live device buffer.
    inkwell_cuda::sys::memset_async(bt.as_ptr().cast(), 0, 4, gpu.streams.compute.raw())?;
    let ids_identity = perm.alloc(cap * 4)?;
    upload_identity(&ids_identity, cap, ring, gpu)?;
    let qsa_scores = perm.alloc(qsa_max * 4)?;
    let qsa_top = perm.alloc(state::QSA_TOP_POOLS * 4)?;
    let one = perm.alloc(k::HC_MULT * 4)?;
    upload_one(&one, ring, gpu)?;
    let mtp_bt = perm.alloc(MTP_KV_POS * 4)?;
    upload_identity(&mtp_bt, MTP_KV_POS, ring, gpu)?;
    let ple = if w.global.ple.is_some() {
        Some(ple::PleDev::new(perm)?)
    } else {
        None
    };
    let ple_snaps = if w.global.ple.is_some() {
        (0..MAX_ROWS)
            .map(|_| perm.alloc(9 * 8192 * 4))
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    // The drafter's compacted head prefix: allocated before the expert banks
    // so a smaller bank (more streamed misses) absorbs its bytes, not an
    // engine failure.
    let vocab = w.config.vocab as usize;
    let dv = mtp::draft_vocab_rows(vocab);
    let draft_head = if dv < vocab {
        Some(weights::draft_head(perm, &w.global.lm_head, dv, &gpu.streams.h2d)?)
    } else {
        None
    };
    Ok(Plan {
        kv_ram_work: if nvfp4 { Some(kv_ram::Work::new(perm, prefill_rows.max(MAX_ROWS), seats)?) } else { None },
        kv_ram_rows: if nvfp4 && cap <= kv_ram::HOST_TILE_ROWS { cap } else { 0 },
        ctx_cap: cap,
        rec,
        attn,
        bank: empty(),
        slot_bytes: 0,
        mtp_bank: empty(),
        mtp_slot_bytes: 0,
        mtp_kv: empty(),
        attn_scr,
        freq,
        bt,
        ids_identity,
        qsa_scores,
        qsa_top,
        one,
        mtp_bt,
        ple,
        ple_snaps,
        draft_head,
        shared_bank: None,
        graphs: step::GraphCache::from_env(),
        pred_ev: inkwell_cuda::stream::CudaEvent::dependency()?,
        dfly_sel: [empty(); 5],
        dfly_capture_abs: None,
        dfly_capture_all: false,
        dfly_sel_mask: std::cell::Cell::new(0),
        dfly_compact: super::dfly2::CompactTap::empty(),
    })
}

impl Plan {
    /// Allocate the persistent per-QSA-layer selection rows used by the
    /// DFly2 tap when the context is past the dense boundary.
    pub(super) fn alloc_dfly_sel(&mut self, perm: &mut VramArena) -> Result<()> {
        let rows = MAX_ROWS + 1;
        for slot in &mut self.dfly_sel {
            *slot = perm.alloc(rows * 2056 * 4)?;
        }
        Ok(())
    }

    /// Allocate the immutable per-row compact NVFP4 tap buffer when `kv_ram`
    /// can enter non-identity/wave mode (`seats < ctx_cap` or cache off).
    pub(super) fn alloc_dfly_compact(&mut self, perm: &mut VramArena) -> Result<()> {
        let Some(work) = self.kv_ram_work.as_ref() else {
            return Ok(());
        };
        let seats = self.attn.iter().flatten()
            .find_map(|a| a.kv_ram.as_ref().map(kv_ram::Layer::seats_len))
            .unwrap_or(self.ctx_cap);
        if seats < self.ctx_cap || !work.cache_enabled() {
            self.dfly_compact.alloc(perm)?;
        }
        Ok(())
    }

    pub(super) fn flush_deltanet_pending(&mut self, stream: &inkwell_cuda::stream::CudaStream) -> Result<()> {
        let mut by_slots: [Vec<(DeviceSlice, DeviceSlice)>; MAX_DRAFTS] = Default::default();
        for st in self.rec.iter_mut().flatten() {
            if st.pending_slots > 0 {
                let slot = st.pending_slots - 1;
                by_slots[slot].push((st.state, st.pending_prev()));
                st.pending_slots = 0;
            }
        }
        for (i, batch) in by_slots.iter().enumerate() {
            if !batch.is_empty() {
                let refs: Vec<_> = batch.iter().map(|(s, p)| (s, p)).collect();
                k::deltanet_fold_layers(&refs, i + 1, stream)?;
            }
        }
        Ok(())
    }

    /// Host KV bytes the context can still commit; zero for KV held in VRAM.
    pub(super) fn pending_host_kv(&self) -> usize {
        if self.kv_ram_work.is_none() { return 0; }
        let layers = self.attn.iter().flatten().count();
        self.ctx_cap.saturating_sub(self.kv_ram_rows) * layers * k::KV_NVFP4_CELL_BYTES
    }

    pub(super) fn ensure_host_kv(
        &mut self, end: usize, sources: &super::ExpertSources,
        stash: &mut Option<super::stash::SessionStash>,
    ) -> Result<()> {
        if self.kv_ram_work.is_none() || end <= self.kv_ram_rows { return Ok(()); }
        let end = kv_ram::host_tile_end(end, self.ctx_cap);
        let layers = self.attn.iter().flatten().count();
        let growth = (end - self.kv_ram_rows) * layers * k::KV_NVFP4_CELL_BYTES;
        sources.make_room_for_kv(growth, stash)?;
        for ram in self.attn.iter_mut().flatten().filter_map(|at| at.kv_ram.as_mut()) {
            ram.bytes.commit(self.kv_ram_rows, end);
        }
        self.kv_ram_rows = end;
        // The committed tile now shows in MemAvailable; stop holding it back.
        sources.set_pending_kv_bytes(self.pending_host_kv());
        sources.sample_memory(crate::smart_mem::Sample::Immediate);
        if inkwell_core::runtime_config::RuntimeConfig::global()?.qwen4().telemetry_policy.memdbg {
            let bytes = end * layers * k::KV_NVFP4_CELL_BYTES;
            eprintln!("host_kv: committed_rows={end} bytes={bytes}");
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    pub(super) fn release_host_kv(&mut self) {
        if self.ctx_cap <= kv_ram::HOST_TILE_ROWS || self.kv_ram_rows == 0 { return; }
        for ram in self.attn.iter_mut().flatten().filter_map(|at| at.kv_ram.as_mut()) {
            ram.bytes.release();
        }
        self.kv_ram_rows = 0;
    }
}

pub(super) fn context_fits(cap: usize, pos: usize, rows: usize) -> bool {
    pos <= cap && rows <= cap - pos
}

pub(super) fn check_context(cap: usize, pos: usize, rows: usize) -> Result<()> {
    if context_fits(cap, pos, rows) {
        Ok(())
    } else {
        Err(Error::Invalid("context exhausted".into()))
    }
}

#[test]
pub(super) fn context_checks_tentative_rows() {
    assert!(context_fits(8, 4, 4));
    assert!(!context_fits(8, 5, 4));
    assert!(context_fits(8, 7, 1));
    assert!(!context_fits(8, 8, 1));
    assert!(!context_fits(8, usize::MAX, 1));
}

/// Upload `[1.0f32; HC_MULT]` for the drafter's entry residual add.
pub(super) fn upload_one(one: &DeviceSlice, ring: &mut PinnedRing, gpu: &GpuContext) -> Result<()> {
    let bytes = k::HC_MULT * 4;
    let mut block = ring.alloc(bytes)?;
    for slot in block.as_mut_slice()[..bytes].as_chunks_mut::<4>().0.iter_mut() {
        *slot = 1.0f32.to_le_bytes();
    }
    // `one` is a live HC_MULT * 4-byte device allocation.
    inkwell_cuda::sys::memcpy_async(
        one.as_ptr().cast(),
        block.ptr().cast(),
        bytes,
        inkwell_cuda::sys::MEMCPY_H2D,
        gpu.streams.h2d.raw(),
    )?;
    gpu.streams.h2d.synchronize()?;
    ring.reset();
    Ok(())
}

/// A zero-length placeholder slice, replaced by the engine's own allocations.
pub(super) fn empty() -> DeviceSlice {
    // SAFETY: a null/zero slice is never dereferenced; `open` replaces it.
    unsafe { DeviceSlice::from_raw(std::ptr::null_mut(), 0) }
}

/// Upload the `RoPE` inverse frequencies.
pub(super) fn upload_f64_freq(
    cfg: &inkwell_core::Qwen4Config,
    perm: &mut VramArena,
    ring: &mut PinnedRing,
    gpu: &GpuContext,
) -> Result<DeviceSlice> {
    let mut bytes = Vec::new();
    for p in 0..(cfg.n_rot as usize / 2) {
        let f = f64::from(cfg.freq_base).powf(
            -2.0 * f64::from(u32::try_from(p).unwrap_or(0)) / f64::from(cfg.n_rot),
        );
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    let freq = perm.alloc(bytes.len())?;
    let mut block = ring.alloc(bytes.len())?;
    block.as_mut_slice()[..bytes.len()].copy_from_slice(&bytes);
    // `freq` is a live device allocation of bytes.len(); the pinned block
    // outlives the copy, which the sync below bounds.
    inkwell_cuda::sys::memcpy_async(
        freq.as_ptr().cast(),
        block.ptr().cast(),
        bytes.len(),
        inkwell_cuda::sys::MEMCPY_H2D,
        gpu.streams.h2d.raw(),
    )?;
    gpu.streams.h2d.synchronize()?;
    ring.reset();
    Ok(freq)
}

/// Upload the identity cell list (position i -> page i).
pub(super) fn upload_identity(
    ids: &DeviceSlice,
    cap: usize,
    ring: &mut PinnedRing,
    gpu: &GpuContext,
) -> Result<()> {
    let mut block = ring.alloc(cap * 4)?;
    let host = block.as_mut_slice();
    for (i, cell) in host.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *cell = i32::try_from(i).unwrap_or(0).to_le_bytes();
    }
    // `ids` is a live device allocation of cap i32.
    inkwell_cuda::sys::memcpy_async(
        ids.as_ptr().cast(),
        block.ptr().cast(),
        cap * 4,
        inkwell_cuda::sys::MEMCPY_H2D,
        gpu.streams.h2d.raw(),
    )?;
    gpu.streams.h2d.synchronize()?;
    ring.reset();
    Ok(())
}

/// Validate a config against the engine's compiled-in geometry.
///
/// # Errors
/// [`Error::Unsupported`] when a shape does not match the kernels.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the compiled kernel geometry constants are far below u32::MAX"
)]
pub fn check_geometry(cfg: &inkwell_core::Qwen4Config) -> Result<()> {
    if cfg.n_embd != k::N_EMBD as u32
        || cfg.n_head != k::N_HEAD as u32
        || cfg.n_head_kv != k::N_HEAD_KV as u32
        || cfg.head_dim != k::HEAD_DIM as u32
        || cfg.hc_mult != k::HC_MULT as u32
        || cfg.ssm_d_state != k::SSM_D_STATE as u32
        || cfg.n_expert != k::N_EXPERT as u32
    {
        return Err(Error::Unsupported(
            "checkpoint geometry differs from the compiled kernel shapes".to_owned(),
        ));
    }
    Ok(())
}

/// The stream pool type re-exported for the engine's callers.
pub type Streams = StreamPool;

/// The sequence capacity the plan sizes its KV and cell lists for
/// (`INKWELL_QWEN4_CTX`, default 32768).
#[must_use]
pub fn ctx_capacity() -> usize {
    inkwell_core::runtime_config::startup_var("INKWELL_QWEN4_CTX")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(32_768)
}

/// Exact `bf16` bits -> `f32`.
#[must_use]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

impl Engine {
    pub(crate) fn runtime_summary(&self) -> crate::RuntimeSummary {
        if inkwell_core::runtime_config::RuntimeConfig::global()
            .is_ok_and(|cfg| cfg.qwen4().telemetry_policy.memdbg)
        {
            self.sources.log_residency(&self.pager);
        }
        let (resident, total) = self.sources.residency();
        crate::RuntimeSummary {
            mtp_drafts: self.drafts, graphs_enabled: self.plan.graphs.on(),
            kv_mode: if self.plan.kv_ram_work.is_some() { "nvfp4_ram" } else { "fp16_vram" },
            experts_resident: resident,
            experts_total: total,
            ssd_expert_reads: self.sources.ssd_expert_reads.load(std::sync::atomic::Ordering::Relaxed),
            host_ram_mode: inkwell_core::runtime_config::startup_var("INKWELL_Q4_HOST_RAM_MB").unwrap_or_else(|_| "off".into()),
        }
    }
}
