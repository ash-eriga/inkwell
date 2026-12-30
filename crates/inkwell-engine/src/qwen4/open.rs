use std::path::{Path, PathBuf};

use super::{Engine, ModelConfig, Result, Error, check_geometry, GpuContext, prefill, vram_ceiling, SCRATCH_CAP, VRAM_RESERVE_MB, perm_budget, mib, PinnedRing, VramArena, Weights, ctx_capacity, build_plan, ExpertSources, MTP_KV_POS, MTP_CELL, MAX_DRAFTS, dp, kv_ram, k, mtp, Pager, moe, Scratch, MAX_ROWS, Sess, Sampler, Penalties, Rng, SamplerScratch, CudaEvent, dfly2};

/// Resolve the DFly2 drafter weights: explicit `INKWELL_Q4_DFLY2_PATH`
/// (file or directory), else auto-discovery beside the target checkpoint.
/// Weights outside the selected model tree require an explicit path.
fn resolve_dfly_path(dir: &std::ffi::OsStr) -> Result<Option<PathBuf>> {
    let disabled = inkwell_core::runtime_config::startup_var("INKWELL_Q4_DFLY2")
        .is_ok_and(|v| matches!(v.as_str(), "0" | "off" | "none" | "false"));
    let env_path = inkwell_core::runtime_config::startup_var("INKWELL_Q4_DFLY2_PATH").ok();
    Ok(resolve_dfly_path_from(disabled, env_path.as_deref(), Path::new(dir)))
}

fn resolve_dfly_path_from(disabled: bool, explicit: Option<&str>, model: &Path) -> Option<PathBuf> {
    if disabled {
        return None;
    }
    if let Some(v) = explicit {
        if matches!(v, "0" | "off" | "none" | "") {
            return None;
        }
        let p = PathBuf::from(v);
        if p.is_dir() {
            return Some(p.join("dfly2_qsa_q4.safetensors"));
        }
        return Some(p);
    }
    adjacent_dfly_path(model)
}

/// Auto-discovered drafter weights must live in the selected model tree: the
/// checkpoint directory itself, or a sibling `qwen4-dfly2-qsa` directory.
fn adjacent_dfly_path(model: &Path) -> Option<PathBuf> {
    let mut candidates = vec![model.join("dfly2_qsa_q4.safetensors")];
    if let Some(parent) = model.parent() {
        candidates.push(parent.join("qwen4-dfly2-qsa").join("dfly2_qsa_q4.safetensors"));
    }
    candidates.into_iter().find(|p| p.is_file())
}


impl Engine {
    /// Open the Qwen4 checkpoint named by `INKWELL_MODEL` (a directory).
    ///
    /// # Errors
    /// Missing env, [`Error::Format`] on a checkpoint mismatch, or any CUDA
    /// failure.
    pub fn new(config: &ModelConfig) -> Result<Self> {
        let dir = inkwell_core::runtime_config::startup_var_os("INKWELL_MODEL").ok_or_else(|| {
            Error::Invalid("INKWELL_MODEL must name the checkpoint directory".to_owned())
        })?;
        Self::open(config, dir.as_os_str())
    }

    /// Open `dir` as a Qwen4-35B-A3B EXL3 checkpoint.
    ///
    /// # Errors
    /// [`Error::Unsupported`] for a non-Qwen4 config; loader errors below.
    #[expect(
        clippy::too_many_lines,
        reason = "one load-allocate-prime sequence over the checkpoint's subsystems"
    )]
    pub fn open(config: &ModelConfig, dir: &std::ffi::OsStr) -> Result<Self> {
        let runtime = inkwell_core::runtime_config::RuntimeConfig::global()?;
        let ModelConfig::Qwen4(cfg) = config else {
            return Err(Error::Unsupported(
                "the qwen4 engine only serves Qwen4-35B-A3B checkpoints".to_owned(),
            ));
        };
        check_geometry(cfg)?;
        let drafts = runtime.qwen4().mtp_drafts;
        let adaptive_mtp = runtime.qwen4().adaptive_mtp && drafts > 0;
        let policy_reclaim = inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.qwen4().mtp_policy.reclaim_mtp);
        let dfly_path = resolve_dfly_path(dir)?;
        let reclaim_mtp = policy_reclaim || dfly_path.is_some();
        if policy_reclaim && dfly_path.is_none() && drafts > 0 {
            return Err(Error::Invalid(
                "INKWELL_Q4_RECLAIM_MTP requires INKWELL_MTP_DRAFTS=0".to_owned(),
            ));
        }
        let gpu = GpuContext::open(0)?;
        // Load the Qwen4 nvcc module once the context exists (fail-closed:
        // the launchers fall back to the runtime-linked kernels when the
        // module is unavailable or disabled via INKWELL_NO_Q4_CUBIN).
        let _q4c = inkwell_cuda::q4cubin::init();
        let (free, total) = inkwell_cuda::sys::mem_info()?;
        let prefill_rows = prefill::pf_rows();
        let resources = runtime.resources();
        let ceiling = vram_ceiling(total, resources.vram_cap_mib, resources.vram_reserve_mib);
        let nvfp4 = resources.kv_mode == inkwell_core::runtime_config::KvMode::Nvfp4Ram;
        // CUDA free memory falls after opening the context as modules and
        // host mappings are used. Do not spend that headroom on the bank.
        let driver_headroom = if nvfp4 && prefill_rows > MAX_ROWS {
            if resources.vram_cap_mib.is_none()
                && resources.vram_reserve_mib.unwrap_or(VRAM_RESERVE_MB) == VRAM_RESERVE_MB
            {
                mib(64)
            } else if resources.vram_cap_mib.is_none() {
                mib(160)
            } else {
                mib(384)
            }
        } else {
            0
        };
        let prefill_bytes = prefill::scratch_budget(prefill_rows);
        let fixed_scratch = SCRATCH_CAP + prefill_bytes + driver_headroom;
        let perm_cap = perm_budget(free, total, ceiling, fixed_scratch);
        if perm_cap == 0 {
            let used_mib = total.saturating_sub(free) / mib(1);
            let free_mib = free / mib(1);
            let total_mib = total / mib(1);
            let ceiling_mib = ceiling / mib(1);
            return Err(Error::Invalid(format!(
                "not enough free GPU memory for Qwen4 ({free_mib} MiB free of {total_mib} MiB; {used_mib} MiB already in use, ceiling {ceiling_mib} MiB). Close another Inkwell instance or GPU-heavy app, or adjust the reserve with `inkwell profile`."
            )));
        }
        let mut ring = PinnedRing::standard()?;
        // one group's worst case: 4 draft nodes x (32 KiB embedding + ids +
        // token slot) plus the batched verdict readback, and the accepted
        // re-appends stay on `ring`
        let chain_ring = PinnedRing::new(512 * 1024, 512 * 1024)?;
        // The device pager owns its own slot map and cannot use this tail.
        let host_pager = drafts == MAX_DRAFTS
            || inkwell_core::runtime_config::startup_var_os("INKWELL_Q4_HOST_RAM_MB").is_some();
        let shared_bytes = if nvfp4 && host_pager && prefill_bytes != 0 {
            prefill_bytes + inkwell_cuda::arena::ARENA_ALIGN - 1
        } else {
            0
        };
        let mut perm = VramArena::with_capacity(gpu.device, perm_cap + shared_bytes)?;
        let mut scratch_a = VramArena::with_capacity(gpu.device, SCRATCH_CAP)?;
        let w = Weights::load(
            std::path::Path::new(dir),
            &mut ring,
            &mut perm,
            &gpu.streams.h2d,
        )?;
        let cap = ctx_capacity();
        let mut plan = build_plan(&w, &mut perm, &mut ring, &gpu, cap, nvfp4, prefill_rows)?;
        let dfly = if let Some(path) = dfly_path {
            let d = dfly2::Dfly2::load(&path, &w, &mut perm, &mut ring, &gpu)?;
            plan.alloc_dfly_sel(&mut perm)?;
            Some(d)
        } else {
            None
        };
        let mut sources = ExpertSources::build(&w.dir, w.config.n_layer, w.config.n_expert as usize)?;
        let mtp_sources = ExpertSources::build_mtp(&w.dir, w.config.n_expert as usize)?;
        let mtp_geom = w.mtp_expert_geom.clone();
        // All MTP experts resident: the drafter's node routes 8 of 256 per
        // call, and a single-layer pager cannot evict (every slot protects
        // layer 0), so the bank holds the whole node's expert set. It is
        // placed first; the trunk bank takes what remains.
        let mtp_pool = mtp_geom.total * w.config.n_expert as usize;
        plan.mtp_slot_bytes = mtp_geom.total;
        if !reclaim_mtp {
            plan.mtp_bank = perm.alloc(mtp_pool)?;
        }
        plan.mtp_kv = if reclaim_mtp {
            super::plan::empty()
        } else {
            perm.alloc(MTP_KV_POS * MTP_CELL)?
        };
        // The trunk device pager: its device tables come out of `perm`
        // first (the bank takes what remains), then the pinned expert pool
        // is filled so every miss fills in-stream from pinned memory.
        let bank_budget = if nvfp4 {
            perm.free().saturating_sub(shared_bytes + perm.used().next_multiple_of(256) - perm.used()
                + inkwell_cuda::arena::ARENA_ALIGN)
        } else {
            perm.free()
                .saturating_sub(inkwell_cuda::arena::ARENA_ALIGN)
                .min(1960 * 1024 * 1024 + if reclaim_mtp { mtp_pool } else { 0 })
        };
        // Five verify rows use the host pager's NP4 + NP1 split.
        // Do not switch pager owners between groups as context trims drafts.
        let (dp, bank_budget) = if host_pager {
            (None, bank_budget)
        } else { dp::Dp::build(
            &mut perm,
            w.config.n_layer as usize,
            w.config.n_expert as usize,
            w.pager_layout().slot_bytes(),
            bank_budget,
        ) };
        if let Some(d) = &dp {
            d.fill_pool(&w, &sources)?;
            if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.qwen4().telemetry_policy.memdbg) {
                eprintln!("dpdbg: after fill_pool free {}", perm.free());
            }
            d.upload_tables()?;
            if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.qwen4().telemetry_policy.memdbg) {
                eprintln!("dpdbg: after upload free {}, pool {}", perm.free(), bank_budget);
            }
        }
        if dp.is_none() {
            sources.preload_host_ram(&w)?;
        }
        let pool = bank_budget;
        plan.slot_bytes = w.pager_layout().slot_bytes();
        if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.qwen4().telemetry_policy.memdbg) {
            eprintln!("dpdbg: pre-bank free {} need {}", perm.free(), pool);
        }
        let bank = perm.alloc(pool + shared_bytes)?;
        plan.bank = bank.range(0, pool);
        if shared_bytes != 0 {
            let permanent = pool / plan.slot_bytes * plan.slot_bytes;
            plan.shared_bank = Some(bank.range(0, permanent + shared_bytes));
        }
        if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.qwen4().telemetry_policy.memdbg) {
            let layers = plan.attn.iter().flatten().count();
            let slab_bytes: usize = plan.attn.iter().flatten().map(|a| a.kv.len()).sum();
            let work_bytes = plan.kv_ram_work.as_ref().map_or(0, kv_ram::Work::bytes);
            let ram = layers * plan.kv_ram_rows * k::KV_NVFP4_CELL_BYTES;
            let ram_virtual = if nvfp4 { layers * cap * k::KV_NVFP4_CELL_BYTES } else { 0 };
            let mode = if nvfp4 { "nvfp4_ram" } else { "fp16_vram" };
            #[expect(clippy::cast_precision_loss, reason = "byte counters are rounded for informational MiB output")]
            let mib_display = |bytes: usize| bytes as f64 / 1_048_576.0;
            eprintln!("kv_mode={mode} kv_vram_mib={:.6} kv_ram_mib={:.6} bank_slots={}",
                mib_display(slab_bytes + work_bytes), mib_display(ram),
                plan.bank.len() / plan.slot_bytes);
            eprintln!("kv_ram_virtual_mib={:.6}", mib_display(ram_virtual));
            eprintln!("vram_ceiling_mib={:.3} vram_used_now_mib={:.3} perm_cap_mib={:.3} bank_slots={}",
                mib_display(ceiling),
                mib_display(total.saturating_sub(free)), mib_display(perm_cap),
                plan.bank.len() / plan.slot_bytes);
        }
        let layers = w.config.n_layer as usize;
        let rolling = w.config.n_expert as usize * 2;
        let fixed_per_layer = if dp.is_none() && sources.smart_enabled()
            && inkwell_core::runtime_config::startup_var("INKWELL_Q4_HOST_RAM_PRELOAD").as_deref() != Ok("1")
        {
            (plan.bank.len() / plan.slot_bytes).saturating_sub(rolling) / layers
        } else {
            0
        };
        sources.exclusive_slots = fixed_per_layer * layers;
        let pager = Pager::partitioned(
            w.pager_layout(),
            layers,
            plan.bank.len(),
            fixed_per_layer,
        );
        let mut mtp_pager = Pager::new(
            inkwell_pager::ExpertLayout {
                bytes_per_expert: vec![mtp_geom.total; 1],
                n_expert: w.config.n_expert as usize,
                n_expert_used: w.config.n_expert_used as usize,
            },
            1,
            if reclaim_mtp { mtp_geom.total } else { plan.mtp_bank.len() },
        );
        // Prime the MTP pager: resolve every expert once (all hits after
        // this), stage each into its slot, and clear the fill plan.
        if !reclaim_mtp {
            let n_exp = w.config.n_expert as usize;
            let ids: Vec<u32> = (0..w.config.n_expert).collect();
            let mut slots = Vec::with_capacity(n_exp);
            mtp_pager.resolve_into(0, &ids, &mut slots);
            assert!(
                slots.iter().enumerate().all(|(i, &slot)| i == slot as usize),
                "MTP bank must map slot == expert for device-side mtp_route"
            );
            let mut pending = 0usize;
            for (&e, &slot) in ids.iter().zip(&slots) {
                moe::stage_expert_pub(
                    &w,
                    &mtp_sources,
                    &plan.mtp_bank,
                    plan.mtp_slot_bytes,
                    &mtp_geom,
                    0,
                    e,
                    slot,
                    &mut ring,
                    &gpu.streams.h2d,
                )?;
                pending += mtp_geom.total;
                if pending >= 160 * 1024 * 1024 {
                    gpu.streams.h2d.synchronize()?;
                    ring.reset();
                    pending = 0;
                }
            }
            mtp_pager.drain_fills(&mut Vec::new());
            gpu.streams.h2d.synchronize()?;
            ring.reset();
            w.dir.advise_dontneed_tensors(w.dir.tensors().iter()
                .filter(|t| t.name.starts_with("mtp.layers.") && t.name.contains(".mlp.experts.")));
        }
        #[cfg(target_os = "linux")]
        sources.configure_demand_reads(&w);
        let scratch = Scratch::new(&mut scratch_a, MAX_ROWS)?;
        if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.qwen4().telemetry_policy.memdbg) {
            let (free, total) = inkwell_cuda::sys::mem_info()?;
            eprintln!(
                "memdbg: perm cap {} MiB used {} free {}, bank {} MiB ({} slots x {} KiB), \
                 mtp_bank {} MiB, dfly2 {} MiB, scratch {} MiB, device free {} of {} MiB",
                perm_cap / mib(1),
                perm.used() / mib(1),
                perm.free() / mib(1),
                plan.bank.len() / mib(1),
                plan.bank.len() / plan.slot_bytes.max(1),
                plan.slot_bytes / 1024,
                plan.mtp_bank.len() / mib(1),
                dfly.as_ref().map_or(0, dfly2::Dfly2::bytes) / mib(1),
                SCRATCH_CAP / mib(1),
                free / mib(1),
                total / mib(1),
            );
        }
        let fill_draws_per_row = if dp.is_some() {
            0
        } else {
            w.config.n_layer as usize * w.config.n_expert_used as usize
        };
        let use_nonlinear = runtime.qwen4().mtp_policy.nonlinear_depth;
        let depth_ctrl = (adaptive_mtp && use_nonlinear).then(|| {
            let kind = if dfly.is_some() {
                crate::depth_ctrl::DrafterKind::Block
            } else {
                crate::depth_ctrl::DrafterKind::Sequential
            };
            crate::depth_ctrl::DepthController::new(kind, drafts, fill_draws_per_row)
        });
        // Opt-out (`INKWELL_Q4_NONLINEAR_DEPTH=0`) restores legacy linear MTP
        // adaptive depth and fixed DFly2 depth 3 for apples-to-apples A/B.
        let legacy_adaptive = adaptive_mtp && !use_nonlinear && dfly.is_none();
        let mut engine = Self {
            w,
            gpu,
            perm,
            scratch_a,
            scratch,
            ring,
            chain_ring,
            logit_scratch: Vec::new(),
            plan,
            pager,
            sources,
            dp,
            mtp_pager,
            mtp_sources,
            sess: Sess::default(),
            prefix: None,
            sampler: Sampler::default(),
            penalties: Penalties::default(),
            rng: Rng::new(0x5154_4f4b_454e_3535),
            mtp_embed_cache: vec![None; 8192],
            samp_scratch: SamplerScratch::new(64),
            drafts,
            mtp_adaptive: legacy_adaptive.then(|| mtp::Adaptive::new(drafts, fill_draws_per_row)),
            depth_ctrl,
            min_draft_prob: runtime.qwen4().mtp_policy.min_draft_prob,
            reclaim_mtp,
            prefill_rows,
            force_reject: inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.qwen4().mtp_policy.force_reject),
            h2d_ev: CudaEvent::dependency()?,
            h2d_evs: (0..moe::MAX_FILL_CHUNKS)
                .map(|_| CudaEvent::dependency())
                .collect::<Result<Vec<_>>>()?,
            dfly2: dfly,
            group_fills: std::sync::atomic::AtomicU64::new(0),
        };
        // The staging stream must be quiet before the event sees first use.
        engine.gpu.streams.h2d.synchronize()?;
        engine.clear_recurrent_state()?;
        Ok(engine)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_without_adjacent_dfly2_keeps_native_mtp() {
        let root = std::env::temp_dir().join(format!(
            "inkwell-dfly2-discovery-{}",
            std::process::id()
        ));
        let model = root.join("checkpoint");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&model).expect("create temp model dir");

        // Neither the checkpoint directory nor its parent has drafter weights:
        // auto-discovery yields none, so open() leaves DFly2 unloaded and the
        // engine keeps its native MTP drafter.
        let discovered = resolve_dfly_path_from(false, None, &model);
        assert_eq!(discovered, None);

        // An explicit path is still honored for weights outside the model tree.
        let external = root.join("elsewhere.safetensors");
        std::fs::write(&external, b"").expect("create dummy weights file");
        assert_eq!(
            resolve_dfly_path_from(false, external.to_str(), &model),
            Some(external.clone())
        );
        // Explicit disable wins over any discovery.
        assert_eq!(resolve_dfly_path_from(true, external.to_str(), &model), None);

        // Adjacent weights inside the checkpoint directory are discovered.
        let adjacent = model.join("dfly2_qsa_q4.safetensors");
        std::fs::write(&adjacent, b"").expect("create adjacent dummy weights");
        assert_eq!(resolve_dfly_path_from(false, None, &model), Some(adjacent));

        let _ = std::fs::remove_dir_all(&root);
    }
}
