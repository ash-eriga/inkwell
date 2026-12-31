//! Direct-CUDA engine for Inkling-2-Mini.

mod ffi;
mod ffi_rows;
mod profile;
mod weights;
mod tokenizer;
mod staging;
mod scratch;
mod owned;
mod load;
mod residency;
mod residency_suh;
mod residency_tiers;
mod paged_host;
mod paged_wave;
mod cold_pool;
mod expert_copy;
mod graphs;
mod attention;
mod visit;
mod visit_body;
mod moe;
mod moe_forward;
mod moe_paged;
mod chunk;
mod chunk_pool;
mod chunk_reserve;
mod chunk_sets;
mod chunk_moe;
mod chunk_visit;
mod chunk_macro;
mod chunk_macro_dp4a;
mod chunk_macro_io;
mod chunk_macro_rows;
mod chunk_macro_vram;
mod chunk_macro_vram_plan;
mod decode;
mod spec;
mod ngram;
mod mtp;
mod dflash;
mod prefix;
mod swa;
#[cfg(test)]
mod tests;
mod helpers;

pub use weights::bf16_to_f32;

use std::sync::Arc;

use inkwell_core::{Error, InklingConfig, Result};
use inkwell_cuda::{inkling as ink, sys, CudaEvent, CudaStream, DeviceSlice, PinnedRing};
use inkwell_tokenizer::Tokenizer;
use profile::{PROF, T_MIX, T_CTRL, T_ATTN, T_WO, T_FFN, T_ROUTE, T_MOE, T_HEAD, PROF_GPU, G_CTRL, G_ATTN, G_ROUTE, G_MOE, G_MOE_GU, G_MOE_DN, G_MOE_WS, G_FUSED_VISITS, G_CHAIN_VISITS};
use weights::{Up, Ws};
use staging::Stage;
use owned::OwnedAllocs;
use scratch::Scratch;
use residency::{ExpertPool, HostBacking};

/// The Inkling-2-Mini engine: one session, host-resident residual state,
/// device-resident weights, zero ggml.
pub struct InklingEngine {
    cfg: InklingConfig,
    stream: CudaStream,
    up: Up,
    down: PinnedRing,
    ws: Box<Ws>,
    /// VRAM LFU expert pool (pager + pinned host blobs + staging stream)
    pool: ExpertPool,
    /// fixed pinned staging for the segment graphs
    stage: Stage,
    /// captured segment graphs: `visit*4 + kind`, head = `u32::MAX`
    segs: std::collections::HashMap<u32, sys::cudaGraphExec_t>,
    /// live `n_kv` scalar the attention/prep kernels read through
    nkv_dev: DeviceSlice,
    /// SWA window base row, staged per visit (device scalar for the split
    /// kernel so the attention stays graph-capturable)
    kvoff_dev: DeviceSlice,
    /// mix row tables the visit body reads from device memory (2 x 9
    /// pointers + counts), refreshed per visit outside any graph capture
    mix_dev: DeviceSlice,
    max_ctx: usize,
    kv_fmt: ink::KvFormat,
    kv_hk_rot: bool,
    kv_hv_rot: bool,
    kv_pkv: bool,
    /// rows per sliding-window arena: `max_ctx`, or fewer when bounded
    /// absolute position of sliding-window row 0, always a multiple of 32;
    /// stays 0 unless a bounded arena has been compacted
    swa_base: usize,
    kv_cap: Vec<usize>,
    kv_k: Vec<DeviceSlice>,
    kv_v: Vec<DeviceSlice>,
    /// Per-visit K8V4 metadata buffers (`[8][cap][6]` fp16); empty in FP16 mode.
    kv_m: Vec<DeviceSlice>,
    /// Per-visit `PatternKV-V4` centroids (`[8][16][128]` f32); empty unless K8V4 + PKV.
    kv_pkv_pat: Vec<DeviceSlice>,
    /// Per-visit `PatternKV-V4` pattern ids (`[8][cap]` u8); empty unless K8V4 + PKV.
    kv_pkv_idx: Vec<DeviceSlice>,
    /// Per-visit `PatternKV-V4` pattern counts (`[8]` i32); empty unless K8V4 + PKV.
    kv_pkv_npat: Vec<DeviceSlice>,
    /// per-slot device conv state for the fused prep: K triplets at 0,
    /// V triplets at 3*1024 (channel-major oldest/mid/newest)
    kv_conv: Vec<DeviceSlice>,
    sc: Box<Scratch>,
    /// chunked prefill scratch (None when disabled or serial fallback)
    chunk: Option<chunk::ChunkScratch>,
    /// speculative verifier scratch (None when spec is disabled; 0 VRAM)
    spec: Option<Box<spec::SpecState>>,
    /// Speculative decoding runtime configuration (`INKWELL_INK_SPEC*`).
    spec_cfg: mtp::InkSpecConfig,
    /// Use exact block verification (Sun et al., Algorithm 2) for sampled spec decoding.
    block_verify: bool,
    /// Host-side prompt-lookup n-gram drafter (`0 MiB` VRAM).
    ngram: ngram::NgramDrafter,
    /// Optional model drafter: DSpark MTP for `INKWELL_INK_SPEC=mtp|hybrid`,
    /// or unset with `mtp.safetensors` in the checkpoint directory; `DFlash` 2
    /// for `INKWELL_INK_SPEC=dflash2`.
    mtp: Option<Box<mtp::Drafter>>,
    /// Checkpoint directory (used for lazy MTP loading).
    #[allow(dead_code, reason = "used by lazy MTP load in tests and runtime")]
    model_dir: std::path::PathBuf,
    loopcd: Option<LoopCd>,
    /// per-slot device conv triplets for the attn-post / ffn-post regions
    conv_a: Vec<DeviceSlice>,
    conv_f: Vec<DeviceSlice>,
    tokenizer: Arc<Tokenizer>,
    eos: u32,
    pos: u32,
    prefix: Option<prefix::Checkpoint>,
    /// device argmax of the last greedy step
    greedy_id: u32,
    /// token-mode scalar array: per visit tau | nkv | kvoff | SWA append row,
    /// uploaded once per token; the graph's kernels dereference their visit's slice
    tok_dev: DeviceSlice,
    /// route-id readback ring: 128 pinned 64 B slots + events, indexed by
    /// a global visit counter so a slot is never reused while its readback
    /// is still pending (a token holds at most ~49 pending entries); the
    /// pump consumes them so the pipeline never blocks on the router
    route_pin: DeviceSlice,
    route_ev: Vec<CudaEvent>,
    /// (visit layer, ring slot) pairs awaiting the pump
    route_q: std::collections::VecDeque<(u32, usize)>,
    /// a full-visit graph capture is in progress: sub-segments inline
    capturing_visit: bool,
    /// Whole-token graph executables, indexed as [no head, greedy head, logits head].
    token_exec: [Option<sys::cudaGraphExec_t>; 3],
    /// a whole-token capture is in progress: per-visit scalars come from
    /// the visit's staging slice, the pump and event records stay outside
    token_mode: bool,
    /// block-ring slot set at the end of a token: the visit sequence is
    /// deterministic, so a replay token restores it for the head's mix
    /// rows instead of re-running the loop's bookkeeping
    token_slots: Vec<usize>,
    /// device block-ring slot per pushed block (host-side bookkeeping only)
    block_slots: Vec<usize>,
    prelude_slots: Vec<usize>,
    bank_slots: Vec<usize>,
    bank_out_ix: usize,
    bank_out_active: Option<usize>,
    bank_next: usize,
    visits: Vec<(u32, u32)>,
    /// bytes allocated on the device (weights + scratch + KV)
    pub vram_bytes: usize,
    /// bytes pinned on the host for zero-copy expert weights
    pub pinned_bytes: usize,
    /// reusable GPU-timeline timing events (`INKWELL_GPU_PROF=1`)
    ev_t0: CudaEvent,
    ev_t1: CudaEvent,
    ev_t2: CudaEvent,
    ev_t3: CudaEvent,
    ev_a0: CudaEvent,
    ev_a1: CudaEvent,
    ev_r0: CudaEvent,
    ev_r1: CudaEvent,
    ev_c0: CudaEvent,
    ev_c1: CudaEvent,
    ev_c2: CudaEvent,
    ev_c3: CudaEvent,
    chunk_ev_copy: [CudaEvent; 2],
    chunk_ev_done: [CudaEvent; 2],
    /// Every one-shot device and pinned-host allocation of the engine,
    /// freed last on drop (after streams drain) and on load-error unwind.
    _allocs: OwnedAllocs,
}

// SAFETY: the engine owns every raw resource it touches (CUDA stream, device
// slices, captured graph execs, pinned host rings) and is driven from a single
// thread at a time; nothing is shared across threads, so moving it between
// threads is sound.
unsafe impl Send for InklingEngine {}

impl std::fmt::Debug for InklingEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InklingEngine")
            .field("pos", &self.pos)
            .field("vram_bytes", &self.vram_bytes)
            .field("pinned_bytes", &self.pinned_bytes)
            .finish_non_exhaustive()
    }
}

impl Drop for InklingEngine {
    fn drop(&mut self) {
        // Drain every stream that may still reference owned buffers before
        // field destructors release them.
        let _ = self.stream.synchronize();
        let _ = self.up.stream.synchronize();
        let _ = self.pool.h2d.synchronize();
        // SAFETY: each exec handle is owned by this engine and dropped once.
        for exec in self.segs.values() {
            unsafe {
                sys::graph_exec_destroy(*exec);
            }
        }
        for exec in self.token_exec.into_iter().flatten() {
            // SAFETY: owned by this engine, dropped once.
            unsafe {
                sys::graph_exec_destroy(exec);
            }
        }
        if let Some(sp) = self.spec.as_mut() {
            sp.destroy_execs();
        }
    }
}

/// Whether `feed` also runs the output head (unembedding).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Head {
    /// Skip the head (prefill and non-final visits).
    No,
    /// Run the head and return the full logits.
    Yes,
    /// Run the head and keep only the device argmax (greedy decode).
    Greedy,
}

struct LoopCd {
    cfg: crate::loopcd::Config,
    snapshot: DeviceSlice,
    rows: usize,
    logits: DeviceSlice,
    weight: DeviceSlice,
    mask: Option<DeviceSlice>,
}

impl InklingEngine {

    /// Prefill prompt tokens (state only, no head) starting at the current pos.
    ///
    /// # Errors
    /// Any forward or CUDA failure.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<()> {
        self.prefill_interruptible(ids, &|| false)
    }

    /// Prefill prompt tokens (state only, no head), polling `cancelled`
    /// between macro-blocks and visits so disconnects abort promptly while
    /// keeping the full prompt available to layer-major macro-blocking.
    pub(super) fn prefill_interruptible(&mut self, ids: &[u32], cancelled: &dyn Fn() -> bool) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        self.ngram.extend(ids);
        if self.chunk_active() {
            return self.prefill_chunked_interruptible(ids, cancelled);
        }
        for &id in ids {
            self.check_prefill_cancelled(cancelled)?;
            self.feed(id, Head::No)?;
        }
        Ok(())
    }

    /// One greedy step: feed `id` at the current position, return the argmax
    /// token (device `argmax_f32`: ties to the lowest index).
    ///
    /// # Errors
    /// Any forward or CUDA failure.
    pub fn step_greedy(&mut self, id: u32) -> Result<u32> {
        self.ngram.push(id);
        self.feed(id, Head::Greedy)?;
        Ok(self.greedy_id)
    }

    /// Full-precision logits for one step (for the CPU sampler).
    ///
    /// # Errors
    /// Any forward or CUDA failure.
    pub fn step_logits(&mut self, id: u32) -> Result<Vec<f32>> {
        self.ngram.push(id);
        Ok(self.feed(id, Head::Yes)?.unwrap_or_default())
    }

    /// Greedy generation over an encoded prompt (last prompt token seeds
    /// decode, matching the donor harness). Uses speculative decoding when
    /// `INKWELL_INK_SPEC` is enabled.
    ///
    /// # Errors
    /// Any forward or CUDA failure.
    pub fn generate_greedy(&mut self, prompt: &[u32], n_gen: usize) -> Result<Vec<u32>> {
        if prompt.is_empty() {
            return Err(Error::Invalid("empty prompt".into()));
        }
        self.reset();
        self.prefill(&prompt[..prompt.len() - 1])?;
        let mut id = prompt[prompt.len() - 1];
        let mut out = Vec::with_capacity(n_gen);
        while out.len() < n_gen {
            let rem = n_gen - out.len();
            let step = if self.spec_cfg.mode == mtp::SpecMode::Off {
                vec![self.step_greedy(id)?]
            } else {
                self.step_speculative_greedy(id, rem)?
            };
            for tok in step {
                out.push(tok);
                id = tok;
                if out.len() == n_gen {
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Reset session state (positions, residual stack, conv histories).
    ///
    /// # Panics
    /// On a CUDA failure while zeroing the device conv states.
    pub fn reset(&mut self) {
        if let Some(prefix) = &mut self.prefix {
            prefix.invalidate();
        }
        self.ngram.clear();
        if let Some(m) = &mut self.mtp {
            m.reset();
        }
        if let Some(sp) = &mut self.spec {
            sp.reset_adaptive();
        }
        self.pos = 0;
        self.swa_base = 0;
        // Session boundary: age the expert LFU state so a previous prompt's
        // hot set cannot dominate eviction forever (matches the serial
        // pager's `decay_uses`). Residency itself is preserved.
        self.pool.pager.decay_uses();
        if self.pool.uses_dev_pager() {
            self.pool
                .decay_lfu(&self.stream)
                .expect("LFU counter decay memset");
        } else if let HostBacking::Paged(ph) = &mut self.pool.host {
            ph.pager.decay();
        }
        self.block_slots.clear();
        self.prelude_slots.clear();
        self.bank_slots.clear();
        self.bank_out_ix = 0;
        self.bank_out_active = None;
        self.bank_next = 0;
        for d in self.conv_a.iter().chain(&self.conv_f).chain(&self.kv_conv) {
            sys::memset_async(d.as_ptr().cast(), 0, d.len(), self.stream.raw())
                .expect("conv state memset");
        }
        for d in &self.kv_pkv_npat {
            sys::memset_async(d.as_ptr().cast(), 0, d.len(), self.stream.raw())
                .expect("pkv npat memset");
        }
        for d in &self.kv_pkv_idx {
            sys::memset_async(d.as_ptr().cast(), 255, d.len(), self.stream.raw())
                .expect("pkv idx memset");
        }
        self.stream.synchronize().expect("conv state memset sync");
    }

    /// The tokenizer (GGUF tables, no BOS for this model).
    #[must_use]
    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    /// EOS token id.
    #[must_use]
    pub fn eos_id(&self) -> u32 {
        self.eos
    }

    /// Current position (tokens fed so far).
    #[must_use]
    pub fn pos(&self) -> u32 {
        self.pos
    }

    /// Expert-pool diagnostics: `(slots, slot_stride bytes, hits, misses,
    /// H2D bytes staged since load)`. The device pager keeps hits/misses and
    /// fill bytes in device counters, read synchronously here.
    #[must_use]
    pub fn pool_stats(&self) -> (usize, usize, u64, u64, u64) {
        if self.pool.uses_dev_pager() {
            let mut hm = [0u8; 16];
            let mut fb = [0u8; 8];
            // The counters are written by pager kernels on the non-blocking
            // compute stream; sync it so the synchronous D2H copies below
            // cannot read stale or torn values.
            let _ = self.stream.synchronize();
            let _ = sys::memcpy(
                hm.as_mut_ptr().cast(),
                self.pool.hm.as_ptr().cast(),
                16,
                sys::MEMCPY_D2H,
            );
            let _ = sys::memcpy(
                fb.as_mut_ptr().cast(),
                self.pool.fill_bytes.as_ptr().cast(),
                8,
                sys::MEMCPY_D2H,
            );
            let rd = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap_or([0; 8]));
            return (
                self.pool.n_slots,
                self.pool.slot_stride,
                rd(&hm[..8]),
                rd(&hm[8..]),
                rd(&fb),
            );
        }
        if let HostBacking::Paged(ph) = &self.pool.host {
            return (
                self.pool.n_slots,
                self.pool.slot_stride,
                ph.pager.hits,
                ph.pager.misses,
                ph.pager.fill_bytes,
            );
        }
        (
            self.pool.n_slots,
            self.pool.slot_stride,
            self.pool.pager.hits,
            self.pool.pager.misses,
            self.pool.staged_bytes,
        )
    }

    /// Print the host-side profile counters (`INKWELL_HOST_PROF=1`), in
    /// milliseconds accumulated since process start.
    #[expect(clippy::cast_precision_loss, reason = "microsecond counters, exact well below 2^53")]
    pub fn prof_report() {
        if !PROF.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let g = |c: &std::sync::atomic::AtomicU64| c.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0;
        eprintln!(
            "prof ms: mix {:.1} ctrl {:.1} attn {:.1} wo {:.1} ffn {:.1} route {:.1} moe {:.1} head {:.1}",
            g(&T_MIX), g(&T_CTRL), g(&T_ATTN), g(&T_WO), g(&T_FFN), g(&T_ROUTE), g(&T_MOE), g(&T_HEAD)
        );
        if PROF_GPU.load(std::sync::atomic::Ordering::Relaxed) {
            eprintln!(
                "  moe visits: fused {} chain {}",
                G_FUSED_VISITS.load(std::sync::atomic::Ordering::Relaxed),
                G_CHAIN_VISITS.load(std::sync::atomic::Ordering::Relaxed),
            );
            eprintln!(
                "gpu ms: ctrl {:.1} attn {:.1} route {:.1} moe {:.1} (gu {:.1} dn {:.1} ws {:.1})",
                g(&G_CTRL), g(&G_ATTN), g(&G_ROUTE), g(&G_MOE),
                g(&G_MOE_GU), g(&G_MOE_DN), g(&G_MOE_WS)
            );
        }
    }
}
impl InklingEngine {
    pub(crate) fn runtime_summary(&self) -> crate::RuntimeSummary {
        let (host_ram_mode, experts_resident, ssd_expert_reads) = match &self.pool.host {
            HostBacking::Pinned(blobs) => (
                "pinned",
                blobs
                    .iter()
                    .zip(&self.pool.geom)
                    .filter(|(host, _)| !host.is_empty())
                    .map(|(_, geom)| geom.len())
                    .sum(),
                0,
            ),
            HostBacking::Paged(ph) => ph.telemetry(),
        };
        crate::RuntimeSummary {
            mtp_drafts: if self.spec_cfg.mode == mtp::SpecMode::Off { 0 } else { self.spec_cfg.max_k },
            graphs_enabled: self.token_graph_ok(),
            kv_mode: if self.kv_fmt == ink::KvFormat::K8V4 { "swa_ring_k8v4" } else { "swa_ring" },
            experts_resident,
            ssd_expert_reads,
            experts_total: self.pool.geom.iter().map(|geom| geom.len()).sum(),
            host_ram_mode: host_ram_mode.into(),
        }
    }
}
