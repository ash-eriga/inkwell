//! The Qwen4-35B-A3B EXL3 engine: load, prefill, decode, and M=2..4 `MTP-3`
//! speculative verify with prefix-closed rollback.
//!
//! Layout: [`weights`] loads the checkpoint onto the device; [`state`] holds
//! everything that survives between tokens; [`step`] is the layer-stack
//! pass; [`moe`] dispatches routed experts through the pager banks; [`ple`]
//! runs the Engram layer; [`prefill`] is the chunked exact pass; [`mtp`] is
//! the drafter and the verify group; [`glue`] holds the fused-glue call
//! sites.

pub mod glue;
pub mod moe;
pub mod mtp;
pub mod ple;
pub mod prefill;
pub mod profile;
pub mod state;
pub mod step;
pub mod weights;

mod dp;

use inkwell_core::{Error, Result};
use inkwell_cuda::arena::{mib, DeviceSlice, PinnedRing, VramArena};
use inkwell_cuda::qwen4 as k;
use inkwell_cuda::stream::CudaEvent;
use inkwell_cuda::{GpuContext, StreamPool};
use inkwell_pager::Pager;
use inkwell_sampler::{Penalties, Rng, Sampler, SamplerScratch};

use crate::ModelConfig;

pub use moe::ExpertSources;
pub use state::{MTP_CELL, MTP_KV_POS, QSA_ROW, Scratch};
pub use weights::Weights;
use weights::nlen;

/// Safety margin subtracted from the device's free memory when sizing the
/// arenas (display overhead, fragmentation, CUDA context growth).
const VRAM_MARGIN: usize = 384 * 1024 * 1024;

/// Per-step scratch arena budget. The planes need ~20 MB at `MAX_ROWS=4`;
/// the arena reserves its cap eagerly, so the cap itself is VRAM.
const SCRATCH_CAP: usize = 40 * 1024 * 1024;

/// Headroom carved off the persistent arena: it reserves its whole cap
/// eagerly and the trunk bank takes only what it caps at, so the unspent
/// remainder would otherwise sit reserved past the VRAM gate.
const PERM_TRIM: usize = 384 * 1024 * 1024;

/// The engine's row count for batched passes (`MTP-3` verify = 4 rows).
pub const MAX_ROWS: usize = 4;

/// The loaded Qwen4 engine.
pub struct Engine {
    /// checkpoint weights (owns the directory mmap)
    pub w: Weights,
    /// device + the three streams
    pub gpu: GpuContext,
    /// persistent arena: weights, states, KV, banks
    pub perm: VramArena,
    /// per-step scratch arena (recycled between passes)
    pub scratch_a: VramArena,
    /// scratch planes
    pub scratch: Scratch,
    /// pinned staging ring
    pub ring: PinnedRing,
    /// pinned staging for the MTP draft chain: slot-based H2D uploads and
    /// spin-read token readbacks that never drain the compute stream
    /// mid-chain. Reset once per verify group, after its verdict sync.
    pub chain_ring: PinnedRing,
    /// device state slices
    pub plan: Plan,
    /// routed-expert pager (trunk)
    pub pager: Pager,
    /// trunk experts' cached tensor entries
    pub sources: ExpertSources,
    /// the trunk device pager (pinned expert pool + device tables);
    /// `None` keeps the host pager everywhere
    pub(crate) dp: Option<dp::Dp>,
    /// MTP drafter's pager
    pub mtp_pager: Pager,
    /// MTP node experts' cached tensor entries
    pub mtp_sources: ExpertSources,
    /// session state
    pub sess: Sess,
    /// the token sampler
    pub sampler: Sampler,
    /// repetition and presence penalties applied before sampling
    pub penalties: Penalties,
    /// the sampler's random source
    pub rng: Rng,
    /// the sampler's scratch buffers
    pub samp_scratch: SamplerScratch,
    /// speculative drafts per group (1..=3)
    pub drafts: usize,
    /// force every draft to be rejected (the exactness gate)
    pub force_reject: bool,
    /// the h2d-completion event the `MoE` miss copies are ordered by
    pub h2d_ev: CudaEvent,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The arenas, ring and streams own raw handles: report the shape only.
        f.debug_struct("Engine")
            .field("n_layer", &self.w.config.n_layer)
            .field("weight_bytes", &self.w.weight_bytes)
            .field("drafts", &self.drafts)
            .field("force_reject", &self.force_reject)
            .finish_non_exhaustive()
    }
}

/// Device state slices, all permanent.
#[derive(Debug)]
pub struct Plan {
    /// recurrent layers' `DeltaNet` state / conv ring / pending / snapshots
    pub rec: Vec<Option<state::RecState>>,
    /// full-attention layers' KV + QSA store
    pub attn: Vec<Option<state::AttnState>>,
    /// trunk expert bank
    pub bank: DeviceSlice,
    /// byte stride of one trunk expert's bank slot
    pub slot_bytes: usize,
    /// MTP expert bank
    pub mtp_bank: DeviceSlice,
    /// byte stride of one MTP expert's bank slot
    pub mtp_slot_bytes: usize,
    /// MTP drafter KV ring (`MTP_KV_POS` cells of `MTP_CELL` bytes)
    pub mtp_kv: DeviceSlice,
    /// attention split scratch
    pub attn_scr: DeviceSlice,
    /// `RoPE` inverse frequencies (`n_rot / 2` f64)
    pub freq: DeviceSlice,
    /// the flat KV's block table (one page at 0)
    pub bt: DeviceSlice,
    /// identity cell list (`cap` i32) for dense attends
    pub ids_identity: DeviceSlice,
    /// QSA score plane (`max_pools` f32)
    pub qsa_scores: DeviceSlice,
    /// QSA top-pool ids
    pub qsa_top: DeviceSlice,
    /// a 1.0 f32 (the drafter's entry combine's pass-through weight)
    pub one: DeviceSlice,
    /// the drafter's ring block table (identity: page id = slot)
    pub mtp_bt: DeviceSlice,
    /// PLE device state
    pub ple: Option<ple::PleDev>,
    /// per-row Engram history snapshots (the MTP rollback points)
    pub ple_snaps: Vec<DeviceSlice>,
    /// the drafter's compacted head prefix (`None` scores the whole head)
    pub draft_head: Option<weights::Exl3W>,
    /// the per-layer static segments' CUDA graph cache
    pub graphs: step::GraphCache,
}

/// Session state.
#[derive(Debug, Default)]
pub struct Sess {
    /// committed tokens
    pub tokens: Vec<u32>,
    /// the last committed residual (host copy, for tooling)
    pub last_res: Vec<f32>,
    /// the drafter's ring: oldest retained slot, retained entries, and the
    /// absolute position of the oldest entry
    pub mtp_head: usize,
    /// retained drafter ring entries
    pub mtp_len: usize,
    /// absolute position of the oldest retained entry
    pub mtp_base: usize,
}

impl Engine {
    /// Open the Qwen4 checkpoint named by `INKWELL_MODEL` (a directory).
    ///
    /// # Errors
    /// Missing env, [`Error::Format`] on a checkpoint mismatch, or any CUDA
    /// failure.
    pub fn new(config: &ModelConfig) -> Result<Self> {
        let dir = std::env::var_os("INKWELL_MODEL").ok_or_else(|| {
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
        let ModelConfig::Qwen4(cfg) = config else {
            return Err(Error::Unsupported(
                "the qwen4 engine only serves Qwen4-35B-A3B checkpoints".to_owned(),
            ));
        };
        check_geometry(cfg)?;
        let gpu = GpuContext::open(0)?;
        // Load the Qwen4 nvcc module once the context exists (fail-closed:
        // the launchers fall back to the runtime-linked kernels when the
        // module is unavailable or disabled via INKWELL_NO_Q4_CUBIN).
        let _q4c = inkwell_cuda::q4cubin::init();
        let free = gpu.info.free_mem.saturating_sub(VRAM_MARGIN);
        let perm_cap = free
            .saturating_sub(SCRATCH_CAP)
            .saturating_sub(PERM_TRIM)
            .min(5 * 1024 * 1024 * 1024);
        let mut ring = PinnedRing::standard()?;
        // one group's worst case: 3 draft nodes x (32 KiB embedding + ids +
        // token slot) plus the batched verdict readback, and the accepted
        // re-appends stay on `ring`
        let chain_ring = PinnedRing::new(512 * 1024, 512 * 1024)?;
        let mut perm = VramArena::with_capacity(gpu.device, perm_cap)?;
        let mut scratch_a = VramArena::with_capacity(gpu.device, SCRATCH_CAP)?;
        let w = Weights::load(
            std::path::Path::new(dir),
            &mut ring,
            &mut perm,
            &gpu.streams.h2d,
        )?;
        let cap = ctx_capacity();
        let mut plan = build_plan(&w, &mut perm, &mut ring, &gpu, cap)?;
        let sources = ExpertSources::build(&w.dir, w.config.n_layer, w.config.n_expert as usize)?;
        let mtp_sources = ExpertSources::build_mtp(&w.dir, w.config.n_expert as usize)?;
        let mtp_geom = w.mtp_expert_geom.clone();
        // All MTP experts resident: the drafter's node routes 8 of 256 per
        // call, and a single-layer pager cannot evict (every slot protects
        // layer 0), so the bank holds the whole node's expert set. It is
        // placed first; the trunk bank takes what remains.
        let mtp_pool = mtp_geom.total * w.config.n_expert as usize;
        plan.mtp_slot_bytes = mtp_geom.total;
        plan.mtp_bank = perm.alloc(mtp_pool)?;
        plan.mtp_kv = perm.alloc(MTP_KV_POS * MTP_CELL)?;
        // The trunk device pager: its device tables come out of `perm`
        // first (the bank takes what remains), then the pinned expert pool
        // is filled so every miss fills in-stream from pinned memory.
        let bank_budget = perm.free().min(1960 * 1024 * 1024);
        let (dp, bank_budget) = dp::Dp::build(
            &mut perm,
            w.config.n_layer as usize,
            w.config.n_expert as usize,
            w.pager_layout().slot_bytes(),
            bank_budget,
        )?;
        if let Some(d) = &dp {
            d.fill_pool(&w, &sources)?;
            if std::env::var_os("INKWELL_Q4_MEMDBG").is_some() {
                eprintln!("dpdbg: after fill_pool free {}", perm.free());
            }
            d.upload_tables()?;
            if std::env::var_os("INKWELL_Q4_MEMDBG").is_some() {
                eprintln!("dpdbg: after upload free {}, pool {}", perm.free(), bank_budget);
            }
        }
        let pool = bank_budget;
        plan.slot_bytes = w.pager_layout().slot_bytes();
        if std::env::var_os("INKWELL_Q4_MEMDBG").is_some() {
            eprintln!("dpdbg: pre-bank free {} need {}", perm.free(), pool);
        }
        plan.bank = perm.alloc(pool)?;
        let pager = Pager::new(
            w.pager_layout(),
            w.config.n_layer as usize,
            plan.bank.len(),
        );
        let mut mtp_pager = Pager::new(
            inkwell_pager::ExpertLayout {
                bytes_per_expert: vec![mtp_geom.total; 1],
                n_expert: w.config.n_expert as usize,
                n_expert_used: w.config.n_expert_used as usize,
            },
            1,
            plan.mtp_bank.len(),
        );
        // Prime the MTP pager: resolve every expert once (all hits after
        // this), stage each into its slot, and clear the fill plan.
        {
            let n_exp = w.config.n_expert as usize;
            let ids: Vec<u32> = (0..w.config.n_expert).collect();
            let mut slots = Vec::with_capacity(n_exp);
            mtp_pager.resolve_into(0, &ids, &mut slots);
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
        }
        let scratch = Scratch::new(&mut scratch_a, MAX_ROWS)?;
        if std::env::var_os("INKWELL_Q4_MEMDBG").is_some() {
            let (free, total) = inkwell_cuda::sys::mem_info()?;
            eprintln!(
                "memdbg: perm cap {} MiB used {} free {}, bank {} MiB ({} slots x {} KiB), \
                 mtp_bank {} MiB, scratch {} MiB, device free {} of {} MiB",
                perm_cap / mib(1),
                perm.used() / mib(1),
                perm.free() / mib(1),
                plan.bank.len() / mib(1),
                plan.bank.len() / plan.slot_bytes.max(1),
                plan.slot_bytes / 1024,
                plan.mtp_bank.len() / mib(1),
                SCRATCH_CAP / mib(1),
                free / mib(1),
                total / mib(1),
            );
        }
        let drafts = std::env::var("INKWELL_MTP_DRAFTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(3)
            .clamp(0, 3);
        let engine = Self {
            w,
            gpu,
            perm,
            scratch_a,
            scratch,
            ring,
            chain_ring,
            plan,
            pager,
            sources,
            dp,
            mtp_pager,
            mtp_sources,
            sess: Sess::default(),
            sampler: Sampler::default(),
            penalties: Penalties::default(),
            rng: Rng::new(0x5154_4f4b_454e_3535),
            samp_scratch: SamplerScratch::new(64),
            drafts,
            force_reject: std::env::var_os("INKWELL_FORCE_REJECT").is_some(),
            h2d_ev: CudaEvent::dependency()?,
        };
        // The staging stream must be quiet before the event sees first use.
        engine.gpu.streams.h2d.synchronize()?;
        Ok(engine)
    }

    /// Reset to an empty sequence: every piece of recurrent state returns to
    /// zero, on the device and in the session.
    pub fn reset_sequence(&mut self) {
        let s = self.gpu.streams.compute.raw();
        for st in self.plan.rec.iter_mut().flatten() {
            // Zeroing live device buffers on an idle stream.
            let _ = inkwell_cuda::sys::memset_async(
                st.state.as_ptr().cast(),
                0,
                st.state.len(),
                s,
            );
            let _ = inkwell_cuda::sys::memset_async(st.conv.as_ptr().cast(), 0, st.conv.len(), s);
        }
        for at in self.plan.attn.iter_mut().flatten() {
            at.cells = 0;
            at.acc.iter_mut().for_each(|v| *v = 0.0);
            at.acc_n = 0;
            at.pools = 0;
        }
        self.pager = Pager::new(
            self.w.pager_layout(),
            self.w.config.n_layer as usize,
            self.plan.bank.len(),
        );
        self.sess = Sess::default();
    }

    /// One greedy decode token at the session's next position; returns its
    /// logits.
    ///
    /// # Errors
    /// Any kernel failure.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        let pos = self.sess.tokens.len();
        self.step_forward(&[token], pos)?;
        self.sess.tokens.push(token);
        self.sess.last_res = self.read_res(0)?;
        self.read_logits(0)
    }

    /// Prefill a prompt; returns the last token's logits.
    ///
    /// # Errors
    /// Any kernel failure.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        prefill::run(self, tokens)
    }

    /// Greedy MTP generation of `n_gen` tokens.
    ///
    /// # Errors
    /// Any kernel failure.
    pub fn generate(&mut self, prompt: &[u32], n_gen: usize) -> Result<Vec<u32>> {
        let mut out = Vec::with_capacity(n_gen);
        let logits = self.prefill(prompt)?;
        profile::start();
        let mut next = u32::try_from(argmax(&logits)).unwrap_or(0);
        while out.len() < n_gen {
            let group = mtp::group(self, next)?;
            out.extend_from_slice(&group.emitted);
            next = group.next;
        }
        profile::tokens(out.len() as u64);
        profile::dump();
        out.truncate(n_gen);
        Ok(out)
    }

    /// Sample one token from host logits with the configured sampler.
    #[must_use]
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        let mut l = logits.to_vec();
        inkwell_sampler::apply_penalties(&mut l, &self.sess.tokens, &self.penalties);
        self.sampler
            .sample_into(&l, &mut self.rng, &mut self.samp_scratch)
    }

    /// Copy row `r`'s residual plane to the host (the drafter's entry).
    ///
    /// # Errors
    /// [`Error::Cuda`] on the copy.
    pub fn read_res(&mut self, r: usize) -> Result<Vec<f32>> {
        let n = self.scratch.width("res");
        let plane = self.scratch.row("res", r);
        self.copy_to_host(&plane, n * 4)
    }

    /// Copy row `r`'s logits plane to the host.
    ///
    /// # Errors
    /// [`Error::Cuda`] on the copy.
    pub fn read_logits(&mut self, r: usize) -> Result<Vec<f32>> {
        let n = self.scratch.width("logits");
        let plane = self.scratch.row("logits", r);
        self.copy_to_host(&plane, n * 4)
    }

    /// D2H `bytes` from a device plane through the ring (one sync).
    fn copy_to_host(&mut self, plane: &DeviceSlice, bytes: usize) -> Result<Vec<f32>> {
        let block = self.ring.alloc(bytes)?;
        // `plane` is a live device buffer of at least `bytes`; the sync below
        // bounds the copy before the bytes are read.
        inkwell_cuda::sys::memcpy_async(
            block.ptr().cast(),
            plane.as_const_ptr().cast(),
            bytes,
            inkwell_cuda::sys::MEMCPY_D2H,
            self.gpu.streams.compute.raw(),
        )?;
        self.gpu.streams.compute.synchronize()?;
        let v = block.as_slice()[..bytes]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        self.ring.reset();
        Ok(v)
    }

    /// Run the layer stack (and head) for `tokens` at `pos0`, embeddings
    /// already placed. `ple_snaps` receives each row's Engram history when
    /// the caller wants rollback points.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "`with_head` is the decode/verify split, one call site each"
    )]
    pub(crate) fn pass(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        with_head: bool,
    ) -> Result<()> {
        let mut marks = state::RowMarks::new(tokens.len());
        self.pass_marked(tokens, pos0, &mut marks, with_head)
    }

    /// The pass with explicit row marks (the verify group collects them).
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "`with_head` is the decode/verify split, one call site each"
    )]
    pub(crate) fn pass_marked(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        marks: &mut state::RowMarks,
        with_head: bool,
    ) -> Result<()> {
        let rows = tokens.len();
        self.place_embeddings(tokens)?;
        let snaps = self.plan.ple_snaps.clone();
        let mut ctx = step::Ctx {
            w: &self.w,
            scratch: &self.scratch,
            ring: &mut self.ring,
            compute: &self.gpu.streams.compute,
            h2d: &self.gpu.streams.h2d,
            h2d_ev: &self.h2d_ev,
        };
        step::run_layers(
            &mut ctx,
            &mut self.plan,
            &mut self.pager,
            &self.sources,
            self.dp.as_ref(),
            rows,
            pos0,
            &self.sess.tokens,
            tokens,
            Some(&snaps),
            Some(marks),
            with_head,
        )
    }

    /// The pass without row marks and without the head (prefill's
    /// sub-batches).
    pub(crate) fn pass_no_head(&mut self, tokens: &[u32], pos0: usize) -> Result<()> {
        let rows = tokens.len();
        self.place_embeddings(tokens)?;
        let snaps = self.plan.ple_snaps.clone();
        let mut ctx = step::Ctx {
            w: &self.w,
            scratch: &self.scratch,
            ring: &mut self.ring,
            compute: &self.gpu.streams.compute,
            h2d: &self.gpu.streams.h2d,
            h2d_ev: &self.h2d_ev,
        };
        step::run_layers(
            &mut ctx,
            &mut self.plan,
            &mut self.pager,
            &self.sources,
            self.dp.as_ref(),
            rows,
            pos0,
            &self.sess.tokens,
            tokens,
            Some(&snaps),
            None,
            false,
        )
    }

    /// Write `tokens`' embedding rows (broadcast over the four streams) into
    /// the `res` plane through the pinned ring.
    fn place_embeddings(&mut self, tokens: &[u32]) -> Result<()> {
        if tokens.len() > MAX_ROWS {
            return Err(Error::Invalid(format!(
                "pass of {} rows exceeds the engine's {MAX_ROWS}",
                tokens.len()
            )));
        }
        let res = self.scratch.all("res");
        self.place_embeddings_into(tokens, &res)
    }

    /// [`Self::place_embeddings`] into an arbitrary residual plane (the
    /// tiled prefill's wide scratch).
    fn place_embeddings_into(&mut self, tokens: &[u32], res: &DeviceSlice) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let emb = &self.w.global.embed;
        let data = self.w.dir.data(emb)?;
        let row_b = self.w.config.n_embd as usize * 2;
        let mut block = self.ring.alloc(tokens.len() * 8192 * 4)?;
        let host = block.as_mut_slice();
        for (r, t) in tokens.iter().enumerate() {
            let at = *t as usize * row_b;
            if at + row_b > data.len() {
                return Err(Error::Format(format!("token {t} past the embedding table")));
            }
            for s in 0..k::HC_MULT {
                let dst = &mut host
                    [(r * 8192 + s * 2048) * 4..(r * 8192 + (s + 1) * 2048) * 4];
                for (i, c) in data[at..at + row_b].as_chunks::<2>().0.iter().enumerate() {
                    let v = bf16_to_f32(u16::from_le_bytes(*c));
                    dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        // The res plane holds the batch's rows. The sync below bounds the
        // copy before the ring rewinds: a later refill of the same pinned
        // bytes must not race the transfer still in flight.
        inkwell_cuda::sys::memcpy_async(
            res.as_ptr().cast(),
            block.ptr().cast(),
            tokens.len() * 8192 * 4,
            inkwell_cuda::sys::MEMCPY_H2D,
            self.gpu.streams.compute.raw(),
        )?;
        self.gpu.streams.compute.synchronize()?;
        self.ring.reset();
        Ok(())
    }

    /// One decode/verify pass over `tokens` at `pos0` (the MTP group's
    /// entry point); every recurrent row but the first withholds its
    /// rank-1 update, so the caller folds what it accepts.
    pub(crate) fn step_forward(&mut self, tokens: &[u32], pos0: usize) -> Result<()> {
        self.pass(tokens, pos0, true)
    }
}

/// Greedy argmax (first index on ties), matching the sampler's greedy arm.
#[must_use]
pub fn argmax(x: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, v) in x.iter().enumerate() {
        if *v > x[best] {
            best = i;
        }
    }
    best
}

/// Build the device state plan after the weights are resident.
fn build_plan(
    w: &Weights,
    perm: &mut VramArena,
    ring: &mut PinnedRing,
    gpu: &GpuContext,
    cap: usize,
) -> Result<Plan> {
    let cfg = &w.config;
    let mut rec = Vec::with_capacity(cfg.n_layer as usize);
    let mut attn = Vec::with_capacity(cfg.n_layer as usize);
    let state_len = nlen(cfg.ssm_state_len()) * 4;
    let conv_len = (k::SSM_CONV_K - 1) * k::SSM_CONV_CHANNELS * 4;
    let pending_len = 4 * k::DELTANET_PENDING * 4;
    let kv_cell = 2 * k::N_HEAD_KV * k::HEAD_DIM * 2;
    let qsa_max = cap / state::QSA_POOL + 1;
    for l in 0..cfg.n_layer {
        if cfg.is_recurrent(l) {
            let state = perm.alloc(state_len)?;
            let conv = perm.alloc(conv_len)?;
            let pending = perm.alloc(pending_len)?;
            let snaps = (0..MAX_ROWS - 1)
                .map(|_| perm.alloc(conv_len))
                .collect::<Result<Vec<_>>>()?;
            rec.push(Some(state::RecState {
                state,
                conv,
                pending,
                snaps,
            }));
            attn.push(None);
        } else {
            let kv = perm.alloc(cap * kv_cell)?;
            let qsa = perm.alloc(qsa_max * state::QSA_ROW)?;
            attn.push(Some(state::AttnState {
                kv,
                qsa,
                cells: 0,
                acc: vec![0.0; k::IDX_DIM],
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
    let one = perm.alloc(4)?;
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
        graphs: step::GraphCache::from_env(),
    })
}

/// Upload the 1.0 f32 the drafter's entry combine reads.
fn upload_one(one: &DeviceSlice, ring: &mut PinnedRing, gpu: &GpuContext) -> Result<()> {
    let mut block = ring.alloc(4)?;
    block.as_mut_slice()[..4].copy_from_slice(&1.0f32.to_le_bytes());
    // `one` is a live 4-byte device allocation.
    inkwell_cuda::sys::memcpy_async(
        one.as_ptr().cast(),
        block.ptr().cast(),
        4,
        inkwell_cuda::sys::MEMCPY_H2D,
        gpu.streams.h2d.raw(),
    )?;
    gpu.streams.h2d.synchronize()?;
    ring.reset();
    Ok(())
}

/// A zero-length placeholder slice, replaced by the engine's own allocations.
fn empty() -> DeviceSlice {
    // SAFETY: a null/zero slice is never dereferenced; `open` replaces it.
    unsafe { DeviceSlice::from_raw(std::ptr::null_mut(), 0) }
}

/// Upload the `RoPE` inverse frequencies.
fn upload_f64_freq(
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
fn upload_identity(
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
    std::env::var("INKWELL_QWEN4_CTX")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(32_768)
}

/// Exact `bf16` bits -> `f32`.
#[must_use]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}
