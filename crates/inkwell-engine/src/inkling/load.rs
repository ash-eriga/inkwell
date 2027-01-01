use std::path::Path;
use inkwell_core::runtime_config::InklingKvMode;
use inkwell_core::{Error, InklingConfig, Result};
use inkwell_cuda::{inkling as ink, sys, CudaEvent, CudaStream, DeviceSlice, PinnedRing};
use inkwell_st::ModelDir;
use super::{InklingEngine, LoopCd};
use super::ffi::{inkwell_moe_ch2_init, inkwell_aux_init, inkwell_attn_v8_init};
use super::profile::{PROF, PROF_GPU};
use super::weights::{bf16_to_f32, f32_bytes, Exl3W, drop_shard_cache, Up, LayerGlue, Ws, GLUE_TAIL, rd_bf16, rd_f32, rd_packed, transpose_taps};
use super::tokenizer::load_tokenizer;
use super::staging::{ST_TOTSIZE, Stage};
use super::scratch::{build_kv, select_kv_format};
use super::owned::OwnedAllocs;
use super::residency::ExpertPool;
use super::paged_host::required_host_bytes;
use super::expert_copy::CacheDrop;
use super::chunk::ChunkScratch;
use super::helpers::{fused_dev_pager, FUSED_MOE, CH2_MOE};
use crate::expert_fill::{
    select_host_mode, should_drop_shard_cache, should_stream_drop_shard_cache, HostModeRequest,
    InklingHostMode,
};

impl InklingEngine {
    /// Load the checkpoint at `dir` (rexl3 safetensors + sidecar GGUF
    /// tokenizer + optional mtp.safetensors) and prepare the device.
    ///
    /// # Errors
    /// Missing tensors, unsupported shapes, CUDA failures, or a configured
    /// `LoRA` adapter that is invalid or matches no projection.
    ///
    /// # Panics
    /// Panics if a fixed-size controller/glue table arrives with an
    /// unexpected element count (guarded by `expect` with a reason).
    #[expect(clippy::too_many_lines, reason = "one long, linear loader is easier to audit than a dozen helpers")]
    pub fn load(dir: &Path, max_ctx: usize) -> Result<Self> {
        let runtime = inkwell_core::runtime_config::RuntimeConfig::global()?;
        let mut lora = crate::lora::LoraAttach::from_policy(runtime.lora())?;
        let cfg = InklingConfig::inkling2_mini();
        cfg.validate()?;
        let contrast = crate::loopcd::Config::from_env(if cfg.loop_start < cfg.loop_end { cfg.n_loop } else { 0 })?;
        // The expert pool below claims nearly all free VRAM. With lazy module
        // loading the kernels page in lazily AFTER that, and the first big
        // launch OOMs on a full card; load everything up front so the pool
        // sizing sees the real headroom.
        if inkwell_core::runtime_config::startup_var_os("CUDA_MODULE_LOADING").is_none() {
            std::env::set_var("CUDA_MODULE_LOADING", "EAGER");
        }
        PROF.store(
            inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().profiler_policy.host_prof),
            std::sync::atomic::Ordering::Relaxed,
        );
        PROF_GPU.store(
            inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().profiler_policy.gpu_prof),
            std::sync::atomic::Ordering::Relaxed,
        );
        FUSED_MOE.store(
            inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().expert_policy.fused),
            std::sync::atomic::Ordering::Relaxed,
        );
        sys::init(0)?;
        let mut mem = OwnedAllocs::new();
        let stream = CudaStream::new()?;
        // Eagerly load CH2, aux, and speculative verify NVCC modules before
        // expert pool sizing and CUDA graph capture.
        CH2_MOE.store(unsafe { inkwell_moe_ch2_init() } == 1, std::sync::atomic::Ordering::Relaxed);
        unsafe { inkwell_aux_init() };
        unsafe { inkwell_attn_v8_init() };
        let spec_cubin = inkwell_cuda::inkling::spec::spec_cubin_init();
        let mut up = Up::new(CudaStream::new()?)?;
        let md = ModelDir::open(dir)?;
        if md.experts.is_empty() {
            return Err(Error::Format("no EXL3 experts classified in model dir".into()));
        }

        // ---- dense EXL3 weights
        let mut exl3 = Vec::with_capacity(cfg.n_layer as usize);
        for il in 0..cfg.n_layer {
            let lp = format!("model.llm.layers.{il}.attn.");
            let wq = Exl3W::load(&md, &format!("{lp}wq_du"), &mut up, &mut lora)?;
            let wk = Exl3W::load(&md, &format!("{lp}wk_dv"), &mut up, &mut lora)?;
            let wv = Exl3W::load(&md, &format!("{lp}wv_dv"), &mut up, &mut lora)?;
            let rel = Exl3W::load(&md, &format!("{lp}wr_du"), &mut up, &mut lora)?;
            let wo = Exl3W::load(&md, &format!("{lp}wo_ud"), &mut up, &mut lora)?;
            let gate = Exl3W::load(&md, &format!("{lp}gate_attn"), &mut up, &mut lora)?;
            exl3.push([wq, wk, wv, rel, wo, gate]);
        }
        let unembed = Exl3W::load(&md, "model.llm.unembed", &mut up, &mut lora)?;
        lora.finish("inkling")?;

        // ---- packed bf16 glue weights

        // controllers: layers 6..17, ctrl q/k/v/ffn = controllers.{attn,k,v,mlp}
        let mut ctrl_down = Vec::new();
        let mut ctrl_gf = Vec::new();
        for il in 6..18usize {
            let mut down = Vec::new();
            let mut gf = Vec::new();
            for cn in ["attn", "k", "v", "mlp"] {
                let p = format!("model.llm.layers.{il}.controllers.{cn}.");
                down.push(rd_packed(&md, &format!("{p}down_weight"), &mut up, 64, 2304)?);
                let gain = rd_packed(&md, &format!("{p}gain_weight"), &mut up, 2304, 32)?;
                let forget = rd_packed(&md, &format!("{p}forget_weight"), &mut up, 2304, 32)?;
                gf.push((gain, forget));
            }
            ctrl_down.push(down.try_into().expect("4 ctrls"));
            ctrl_gf.push(gf.try_into().expect("4 ctrls"));
        }

        // dynamic-tap projections (conv layers only)
        let mut kconv_proj = Vec::new();
        let mut vconv_proj = Vec::new();
        for il in 0..cfg.n_layer {
            if cfg.is_full_attn(il) {
                let p = format!("model.llm.layers.{il}.attn.");
                kconv_proj.push(Some(rd_packed(&md, &format!("{p}k_sconv.weight_proj"), &mut up, 32, 1152)?));
                vconv_proj.push(Some(rd_packed(&md, &format!("{p}v_sconv.weight_proj"), &mut up, 32, 1152)?));
            } else {
                kconv_proj.push(None);
                vconv_proj.push(None);
            }
        }

        // ---- host glue weights
        let mut glue = Vec::with_capacity(cfg.n_layer as usize);
        for il in 0..cfg.n_layer {
            let lp = format!("model.llm.layers.{il}.");
            let ap = format!("{lp}attn.");
            let full = cfg.is_full_attn(il);
            let attn_norm = if full { Vec::new() } else { rd_bf16(&md, &format!("{lp}attn_norm.weight"))? };
            let (q_inp, k_inp, v_inp) = if full {
                (
                    rd_bf16(&md, &format!("{lp}q_input_norm.weight"))?,
                    rd_bf16(&md, &format!("{lp}k_input_norm.weight"))?,
                    rd_bf16(&md, &format!("{lp}v_input_norm.weight"))?,
                )
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            };
            // attn_queries indexed by il-1; layer 0 has none
            let attn_query = if il >= 1 {
                let name = format!("model.llm.attn_res.attn_queries.{}", il - 1);
                let v = rd_f32(&md, &name)?;
                if !full && v.len() == 2304 * 3 {
                    v[..2304].to_vec() // SWA uses column 0 only
                } else {
                    v
                }
            } else {
                Vec::new()
            };
            let ffn_query = rd_f32(&md, &format!("model.llm.attn_res.mlp_queries.{il}"))?;
            let q_clip = rd_bf16(&md, &format!("{ap}q_l2_clip.scale"))?; // [24][128]
            let rel_clip = rd_bf16(&md, &format!("{ap}rel_l2_clip.scale"))?; // [24][16]
            // static conv weights, tap-fastest [ch][4]
            let (k_conv, v_conv) = if full {
                // HF static_w is [4, ch] tap-major; transpose to [ch][4]
                (
                    transpose_taps(&bf16_to_f32(md.data_by_name(&format!("{ap}k_sconv.static_w"))?), 1024),
                    transpose_taps(&bf16_to_f32(md.data_by_name(&format!("{ap}v_sconv.static_w"))?), 1024),
                )
            } else {
                // [1024, 1, 4] is already [ch][4] tap-fastest
                (
                    bf16_to_f32(md.data_by_name(&format!("{ap}k_sconv.weight"))?),
                    bf16_to_f32(md.data_by_name(&format!("{ap}v_sconv.weight"))?),
                )
            };
            let attn_post = bf16_to_f32(md.data_by_name(&format!("{lp}attn_sconv.weight"))?);
            // rel-bias projection and sink projection are PER LAYER (the donor
            // loads them per layer; sharing layer 0's broke every later layer)
            let ap2 = format!("model.llm.layers.{il}.attn.");
            let gate_inp = rd_packed(&md, &format!("{lp}mlp.gate.weight"), &mut up, 128, 1152)?;
            let ffn_post = bf16_to_f32(md.data_by_name(&format!("{lp}mlp_sconv.weight"))?);
            let gate_bias_dev = up.upload(&f32_bytes(&rd_f32(
                &md,
                &format!("{lp}mlp.gate.bias"),
            )?))?;
            // fused-prep device tensors (taps [ch][4], clip scales, raw bf16
            // sink weights and the dist-major rel table)
            let k_conv_dev = up.upload(&f32_bytes(&k_conv))?;
            let v_conv_dev = up.upload(&f32_bytes(&v_conv))?;
            let q_clip_dev = up.upload(&f32_bytes(&q_clip))?;
            let rel_clip_dev = up.upload(&f32_bytes(&rel_clip))?;
            let sink_bf16 = up.upload(md.data_by_name(&format!("{ap2}attn_sink_proj.weight"))?)?;
            // transpose the [16][1024] rel table to the kernel's [dist][16]
            // and append a sentinel row: the fused prep clamps ring rows to
            // `rel_extent` and reads that row, so the table must carry
            // rel_extent + 1 rows (the kernel contract). The sentinel
            // duplicates the max-distance row; it is only read at
            // distance > rel_extent, which the 512-token golden gate and
            // donor parity never reach.
            let rel_bf16 = {
                let raw = md.data_by_name(&format!("{ap2}rel_logits_proj.proj"))?;
                let mut tr = vec![0u8; raw.len() + 32];
                for i in 0..16usize {
                    for d in 0..1024usize {
                        let src = (i * 1024 + d) * 2;
                        let dst = (d * 16 + i) * 2;
                        tr[dst] = raw[src];
                        tr[dst + 1] = raw[src + 1];
                    }
                }
                let sent = 1024 * 16 * 2;
                let last = 1023 * 16 * 2;
                let (last_row, _) = tr.split_at(sent);
                let tail = last_row[last..last + 32].to_vec();
                tr[sent..sent + 32].copy_from_slice(&tail);
                up.upload(&tr)?
            };
            glue.push(LayerGlue {
                attn_norm,
                q_inp_norm: q_inp,
                k_inp_norm: k_inp,
                v_inp_norm: v_inp,
                ffn_norm: rd_bf16(&md, &format!("{lp}mlp_norm.weight"))?,
                attn_query,
                ffn_query,
                gate_inp,
                attn_post,
                ffn_post,
                gate_bias_dev,
                k_conv_dev,
                v_conv_dev,
                q_clip_dev,
                rel_clip_dev,
                sink_bf16,
                rel_bf16,
            });
        }

        let tok_norm = rd_bf16(&md, "model.llm.embed_norm.weight")?;
        let out_norm = rd_bf16(&md, "model.llm.norm.weight")?;
        let output_query = rd_f32(&md, "model.llm.attn_res.output_query")?;
        // msg_query: per loop layer i, four consecutive 2304-wide query rows
        // in donor column order [q(2i), kv(2i), kv(2i+1), q(2i+1)]
        let cq = rd_f32(&md, "model.llm.middle_cycle_cross_pass_queries")?; // [24][2304]
        let kvq = rd_f32(&md, "model.llm.middle_cycle_cross_pass_kv_queries")?;
        let mut msg_query = vec![0f32; 2304 * 48];
        for i in 0..12usize {
            for d in 0..2304usize {
                msg_query[(4 * i) * 2304 + d] = cq[(2 * i) * 2304 + d];
                msg_query[(4 * i + 1) * 2304 + d] = kvq[(2 * i) * 2304 + d];
                msg_query[(4 * i + 2) * 2304 + d] = kvq[(2 * i + 1) * 2304 + d];
                msg_query[(4 * i + 3) * 2304 + d] = cq[(2 * i + 1) * 2304 + d];
            }
        }

        let embed_file = std::fs::File::open(dir.join("rexl3-00001.safetensors"))
            .or_else(|_| std::fs::File::open(dir.join("model-00001-of-00002.safetensors")))?;
        let embed = unsafe { memmap2::Mmap::map(&embed_file) }?;
        // safetensors: u64 header length, then the data block
        let hdr_len = usize::try_from(u64::from_le_bytes(
            embed[..8].try_into().map_err(|_| Error::Format("embed header".into()))?,
        ))
        .map_err(|_| Error::Format("embed header len".into()))?;
        let emb_t = md
            .tensor("model.llm.embed.weight")
            .ok_or_else(|| Error::Format("missing model.llm.embed.weight".into()))?;
        let embed_off = 8 + hdr_len
            + usize::try_from(emb_t.offset).map_err(|_| Error::Format("embed tensor offset".into()))?;

        // ---- KV caches (FP16 or K8V4 auto/forced): one slot per visit
        let rc = inkwell_core::runtime_config::RuntimeConfig::global().ok();
        let prefill_chunk = rc.map_or(0, |cfg| cfg.inkling().prefill_chunk);
        let kv_mode = rc.map_or(InklingKvMode::Auto, |cfg| cfg.inkling().kv_mode);
        let pool_reserve_mib = rc.and_then(|cfg| cfg.resources().pool_reserve_mib).unwrap_or(1504);
        let free_vram = sys::device_info(0).map_or(0, |i| i.free_mem);
        let fp16_bytes = inkwell_core::inkling_kv_bytes(&cfg, max_ctx, prefill_chunk);
        let post_kv = super::vram_plan::post_kv_bytes(&cfg, dir, &md, max_ctx, prefill_chunk, contrast, spec_cubin)?;
        let kv_fmt = select_kv_format(kv_mode, fp16_bytes, free_vram, pool_reserve_mib << 20, post_kv);
        if kv_mode == InklingKvMode::Auto && kv_fmt == ink::KvFormat::K8V4 {
            let k8v4_bytes = inkwell_core::inkling_kv_bytes_k8v4(&cfg, max_ctx, prefill_chunk);
            eprintln!(
                "inkwell: Inkling auto-selected K8V4 KV cache (FP16 {} MiB -> K8V4 {} MiB, free VRAM {} MiB)",
                fp16_bytes / (1 << 20),
                k8v4_bytes / (1 << 20),
                free_vram / (1 << 20),
            );
        }
        let kv_q = rc.map(|cfg| cfg.inkling().kv_quality_policy).unwrap_or_default();
        let (kv_hk_rot, kv_hv_rot, kv_pkv) = if kv_fmt == ink::KvFormat::K8V4 {
            (kv_q.kv_hk_rot, kv_q.kv_hv_rot, kv_q.kv_pkv)
        } else {
            (false, false, false)
        };
        let kv = build_kv(&cfg, max_ctx, prefill_chunk, kv_fmt, kv_pkv, &mut mem)?;
        let kv_bytes = kv.total_bytes;
        let kv_conv = (0..kv.kv_k.len())
            .map(|_| mem.alloc_f32(6 * 1024))
            .collect::<Result<Vec<_>>>()?;

        let ws = Ws {
            exl3,
            glue,
            ctrl_down,
            ctrl_gf,
            tok_norm,
            out_norm,
            unembed,
            embed,
            embed_off,
            output_query,
            msg_query,
            kconv_proj,
            vconv_proj,
            glue_dev: unsafe { DeviceSlice::from_raw(std::ptr::null_mut(), 0) },
        };
        // pack the decode-chain glue weights into one device blob (every
        // field padded to its documented slot, empty host vecs included)
        let mut blob = Vec::<f32>::with_capacity(GLUE_TAIL + 3 * 2304 + 48 * 4 * 2304);
        for g in &ws.glue {
            for (v, slot) in [
                (&g.attn_post, 4 * 2304),
                (&g.ffn_post, 4 * 2304),
                (&g.ffn_norm, 2304),
                (&g.q_inp_norm, 2304),
                (&g.k_inp_norm, 2304),
                (&g.v_inp_norm, 2304),
                (&g.attn_norm, 2304),
                (&g.attn_query, 3 * 2304),
                (&g.ffn_query, 2304),
            ] {
                debug_assert!(v.len() <= slot, "glue field exceeds its blob slot");
                blob.extend_from_slice(v);
                blob.resize(blob.len() + slot - v.len(), 0.0);
            }
        }
        blob.extend_from_slice(&ws.out_norm);
        blob.extend_from_slice(&ws.output_query);
        blob.extend_from_slice(&ws.tok_norm);
        blob.extend_from_slice(&ws.msg_query);
        let glue_dev = up.upload(&f32_bytes(&blob))?;
        let ws = Box::new(Ws { glue_dev, ..ws });
        let sc = Self::alloc_scratch(max_ctx.max(cfg.swa as usize), &mut mem)?;
        let scratch_bytes = sc.1;
        let sc = sc.0;
        let sc = Box::new(sc);
        let tokenizer = load_tokenizer(dir)?;
        let eos = tokenizer.eos_id().unwrap_or(200_006);
        let loopcd = if contrast.mode == crate::loopcd::Mode::Off {
            None
        } else {
            let mask = if contrast.protect && contrast.mode != crate::loopcd::Mode::Hidden {
                let mut bits = tokenizer.control_token_mask(200_058);
                if eos < 200_058 {
                    bits[eos as usize / 32] |= 1 << (eos % 32);
                }
                let bytes: Vec<_> = bits.into_iter().flat_map(u32::to_le_bytes).collect();
                Some(up.upload(&bytes)?)
            } else {
                None
            };
            Some(LoopCd {
                cfg: contrast, rows: 0, snapshot: mem.alloc_f32(33 * 2304)?,
                logits: mem.alloc_f32(201_088)?, weight: mem.alloc_f32(1)?, mask,
            })
        };
        let loopcd_bytes = loopcd.as_ref().map_or(0, |s| {
            s.snapshot.len() + s.logits.len() + s.weight.len() + s.mask.as_ref().map_or(0, DeviceSlice::len)
        });
        // ---- expert pool: pinned host blobs + VRAM LFU slots. Queried after
        // every fixed allocation so the pool takes exactly the free VRAM that
        // is left. Pinned blobs replace the per-projection zero-copy reads:
        // misses stage through one bulk H2D per projection instead of the
        // gemv streaming its weights over PCIe.
        let conv_a = (0..cfg.n_visits() as usize)
            .map(|_| mem.alloc_f32(3 * 2304))
            .collect::<Result<Vec<_>>>()?;
        let conv_f = (0..cfg.n_visits() as usize)
            .map(|_| mem.alloc_f32(3 * 2304))
            .collect::<Result<Vec<_>>>()?;
        let prefix_bytes = kv_conv.iter().chain(&conv_a).chain(&conv_f).map(DeviceSlice::len).sum();
        let prefix = super::prefix::Checkpoint::new(prefix_bytes)?;
        let prefix_bytes = prefix.bytes();
        let hidden_loopcd = loopcd.as_ref().is_some_and(|s| s.cfg.mode == crate::loopcd::Mode::Hidden);
        let prefill_chunk = match inkwell_core::runtime_config::RuntimeConfig::global() {
            Ok(cfg) => cfg.inkling().prefill_chunk,
            Err(_) => 0,
        };
        // Reserved before the pool is sized. ChunkScratch frees its buffers in
        // its own Drop, so they are deliberately not tracked in `mem`.
        let spec_shape = super::spec::SpecShape {
            max_ctx,
            n_visits: cfg.n_visits() as usize,
            has_loopcd: loopcd.is_some(),
            has_ref_logits: loopcd.is_some() && !hidden_loopcd,
        };
        let super::spec::SpecReserve { cfg: spec_cfg, mtp, spec, bytes: spec_bytes } =
            super::spec::reserve_spec(dir, spec_shape, spec_cubin, &mut up)?;
        let chunk = if prefill_chunk > 0 { super::chunk_reserve::reserve(&md, prefill_chunk, hidden_loopcd)? } else { None };
        let required_host = required_host_bytes(&md)?;
        let shard_bytes = md.shard_bytes();
        let runtime = inkwell_core::runtime_config::RuntimeConfig::global()?;
        let resources = runtime.resources();
        let host_ram_preload = matches!(runtime.setting("INKWELL_Q4_HOST_RAM_PRELOAD"), Some(inkwell_core::runtime_config::RuntimeSetting::Switch(true)));
        let available = crate::smart_mem::available_bytes();
        let host_reserve = resources.host_ram_reserve_mib.saturating_mul(1 << 20);
        let host_mode = select_host_mode(required_host, available, resources, HostModeRequest { preload: host_ram_preload, dev_pager: fused_dev_pager() });
        let stream_drop_cache = should_stream_drop_shard_cache(available, required_host, shard_bytes, host_reserve);
        // Drop dense weight shard pages before loading experts so the 1.65 GiB
        // dense page cache never stacks on top of expert buffers.
        if host_mode == InklingHostMode::Paged || stream_drop_cache {
            for i in 0..md.shard_count() {
                let _ = md.drop_shard_pages(i);
            }
            drop_shard_cache(dir);
        }
        let cache_drop = if stream_drop_cache { CacheDrop::Stream } else { CacheDrop::Keep };
        let pool = ExpertPool::load(md, &mut mem, host_mode, cache_drop)?;
        let chunk_bytes = chunk.as_ref().map_or(0, ChunkScratch::bytes);
        // `ExpertPool::load` closes `md` in Pinned mode before returning, and
        // retains it with `Advice::Random` in Paged mode. Release any leftover
        // clean shard page-cache pages unless ample spare RAM remains.
        if host_mode == InklingHostMode::Paged
            || stream_drop_cache
            || should_drop_shard_cache(crate::smart_mem::available_bytes(), host_reserve)
        {
            drop_shard_cache(dir);
        }
        let pool_cache_bytes = pool.cache.len();
        let pool_host_bytes = pool.total_host_bytes();
        let visits_vec: Vec<(u32, u32)> = cfg.visits().collect();
        let eng = Self {
            cfg,
            loopcd,
            stream,
            up,
            down: PinnedRing::new(64 << 20, 8 << 20)?,
            ws,
            pool,
            stage: unsafe { Stage::new(mem.pin_host(ST_TOTSIZE)?.as_ptr().cast::<u8>()) },
            segs: std::collections::HashMap::new(),
            nkv_dev: mem.alloc_i32(1)?,
            kvoff_dev: mem.alloc_i32(1)?,
            mix_dev: mem.alloc_bytes(48 * 168)?,
            tok_dev: mem.alloc_f32(48 * 4)?,
            max_ctx,
            kv_fmt,
            kv_hk_rot,
            kv_hv_rot,
            kv_pkv,
            kv_cap: kv.kv_cap,
            kv_k: kv.kv_k,
            kv_v: kv.kv_v,
            kv_m: kv.kv_m,
            kv_pkv_pat: kv.kv_pkv_pat,
            kv_pkv_idx: kv.kv_pkv_idx,
            kv_pkv_npat: kv.kv_pkv_npat,
            kv_conv,
            sc,
            chunk,
            spec,
            spec_cfg,
            block_verify: runtime.resources().block_verify,
            ngram: super::ngram::NgramDrafter::new(),
            mtp,
            model_dir: dir.to_path_buf(),
            conv_a,
            conv_f,
            tokenizer: std::sync::Arc::new(tokenizer),
            eos,
            pos: 0,
            prefix: Some(prefix),
            greedy_id: 0,
            route_pin: mem.pin_host(128 * 64)?,
            route_ev: (0..128).map(|_| CudaEvent::dependency()).collect::<Result<Vec<_>>>()?,
            route_q: std::collections::VecDeque::new(),
            capturing_visit: false,
            token_exec: [None; 3],
            token_mode: false,
            token_slots: Vec::new(),
            block_slots: Vec::new(),
            prelude_slots: Vec::new(),
            bank_slots: Vec::new(),
            bank_out_ix: 0,
            bank_out_active: None,
            bank_next: 0,
            visits: visits_vec,
            vram_bytes: kv_bytes + scratch_bytes + pool_cache_bytes + loopcd_bytes + prefix_bytes + chunk_bytes + spec_bytes,
            pinned_bytes: pool_host_bytes,
            ev_t0: CudaEvent::timing()?,
            ev_t1: CudaEvent::timing()?,
            ev_t2: CudaEvent::timing()?,
            ev_t3: CudaEvent::timing()?,
            ev_a0: CudaEvent::timing()?,
            ev_a1: CudaEvent::timing()?,
            ev_r0: CudaEvent::timing()?,
            ev_r1: CudaEvent::timing()?,
            ev_c0: CudaEvent::timing()?,
            ev_c1: CudaEvent::timing()?,
            ev_c2: CudaEvent::timing()?,
            ev_c3: CudaEvent::timing()?,
            chunk_ev_copy: [CudaEvent::dependency()?, CudaEvent::dependency()?],
            chunk_ev_done: [CudaEvent::dependency()?, CudaEvent::dependency()?],
            _allocs: mem,
        };
        Ok(eng)
    }
}
