//! Weight loading and static geometry for the Qwen4-35B-A3B EXL3 checkpoint.
//!
//! The loader walks the checkpoint's tensor map once (the `inkwell-st`
//! classification already grouped it), uploads every device-resident weight
//! through the pinned ring, dequantizes the small F16/BF16 vectors to F32 on
//! the host, and derives the routed-expert slot geometry the `MoE` pager
//! banks are sized from. Routed experts are *not* resident: the loader only
//! records their byte geometry; the pager fills VRAM slots on demand.

use std::path::Path;

use inkwell_core::{Error, Exl3K, Qwen4Config, Result};
use inkwell_cuda::arena::{DeviceSlice, PinnedRing, VramArena};
use inkwell_cuda::exl3::Rate;
use inkwell_cuda::stream::CudaStream;
use inkwell_cuda::sys;
use inkwell_st::{Exl3Tensor, ModelDir, StDType, TensorEntry};

/// `model.language_model.layers.{L}.{rest}`
fn lname(l: u32, rest: &str) -> String {
    format!("model.language_model.layers.{l}.{rest}")
}

/// One EXL3 weight resident in VRAM: trellis plus its F16 scale vectors.
#[derive(Debug, Clone, Copy)]
pub struct Exl3W {
    /// trellis words, `u32` payload, `[k/16][n/16][words]`
    pub trel: DeviceSlice,
    /// input scales, `k` u16 values
    pub suh: DeviceSlice,
    /// output scales, `n` u16 values
    pub svh: DeviceSlice,
    /// bit rate
    pub rate: Rate,
    /// input width
    pub k: usize,
    /// output width
    pub n: usize,
}

impl Exl3W {
    /// trellis bytes.
    #[must_use]
    pub fn trel_bytes(&self) -> usize {
        (self.k / 16) * (self.n / 16) * self.rate.words() * 4
    }
}

/// A plain F16 matrix kept in its stored format (served by the `gemv_f16`
/// glue kernel). `src` keeps the checkpoint entry the host fallback reads.
#[derive(Debug, Clone)]
pub struct F16W {
    /// `n * k` u16 weights, row-major `[n][k]`
    pub w: DeviceSlice,
    /// output width
    pub n: usize,
    /// input width
    pub k: usize,
    /// the checkpoint entry backing `w` (the host fallback reads it)
    pub src: TensorEntry,
    /// raw bytes when `w` is not one checkpoint tensor (a concatenation);
    /// the host fallback prefers these
    pub concat: Option<Vec<u8>>,
}

/// An F32 vector or small matrix (norm weights and biases, converted at
/// load).
#[derive(Debug, Clone, Copy)]
pub struct F32W {
    /// element payload
    pub w: DeviceSlice,
    /// element count
    pub n: usize,
}

/// Every weight one trunk layer touches. The two hyper-connection halves are
/// indexed `[0]` = attention half, `[1]` = FFN half.
#[derive(Debug)]
pub struct LayerW {
    /// per-half mixer down `[256, 8192]` F16
    pub hc_down: [F16W; 2],
    /// per-half mixer up `[8192, 256]` F16
    pub hc_up: [F16W; 2],
    /// per-half mixer norm, `8192` F32 (grouped as 4 streams of 2048)
    pub hc_norm: [F32W; 2],
    /// per-half inject rows `[4, 8192]` F16
    pub inject: [F16W; 2],
    // recurrent branch (present when `is_recurrent(layer)`)
    /// `linear_attn.in_proj_qkv` `[8192, 2048]` EXL3
    pub in_qkv: Option<Exl3W>,
    /// `linear_attn.in_proj_z` `[4096, 2048]` EXL3
    pub in_z: Option<Exl3W>,
    /// `linear_attn.in_proj_a`/`in_proj_b` concatenated `[64, 2048]` F16
    /// (beta rows first, then alpha rows: the `ba` plane's layout)
    pub in_ab: Option<F16W>,
    /// `-exp(A_log)`, `32` F32
    pub a_vec: Option<F32W>,
    /// `dt_bias`, `32` F32
    pub dt_bias: Option<F32W>,
    /// depthwise conv taps `[8192][4]` F32 (stored layout is already `w[c][j]`)
    pub conv_w: Option<F32W>,
    /// delta-rule output norm `[128]` F32
    pub ssm_norm: Option<F32W>,
    /// `linear_attn.out_proj` `[2048, 4096]` EXL3
    pub out_proj: Option<Exl3W>,
    // full-attention branch (present when `!is_recurrent(layer)`)
    /// `self_attn.q_proj` `[8192, 2048]` EXL3 (per head: q | gate)
    pub q_proj: Option<Exl3W>,
    /// `self_attn.k_proj` `[512, 2048]` EXL3
    pub k_proj: Option<Exl3W>,
    /// `self_attn.v_proj` `[512, 2048]` EXL3
    pub v_proj: Option<Exl3W>,
    /// `self_attn.o_proj` `[2048, 4096]` EXL3
    pub o_proj: Option<Exl3W>,
    /// `self_attn.q_norm` `[256]` F32
    pub q_norm: Option<F32W>,
    /// `self_attn.k_norm` `[256]` F32
    pub k_norm: Option<F32W>,
    /// `indexer.index_qk_proj` `[640, 2048]` EXL3 (q 512 | k 128)
    pub idx_qk: Option<Exl3W>,
    /// `indexer.q_layernorm` `[128]` F32
    pub idx_q_norm: Option<F32W>,
    /// `indexer.k_layernorm` `[128]` F32
    pub idx_k_norm: Option<F32W>,
    /// host twin of `idx_q_norm` (the pooled keys are quantized on the host)
    pub idx_qn_host: Option<Vec<f32>>,
    /// host twin of `idx_k_norm`
    pub idx_kn_host: Option<Vec<f32>>,
    // MoE
    /// router gate `[256, 2048]` F16
    pub router: F16W,
    /// shared expert gate `[1, 2048]` F16
    pub shexp_gate: F16W,
    /// shared expert `gate_proj` `[512, 2048]` EXL3
    pub sh_g: Exl3W,
    /// shared expert `up_proj` `[512, 2048]` EXL3
    pub sh_u: Exl3W,
    /// shared expert `down_proj` `[2048, 512]` EXL3
    pub sh_d: Exl3W,
}

/// The Engram (PLE) layer's projections and norms.
#[derive(Debug)]
pub struct PleW {
    /// `key_proj` `[8192, 2048]` F16
    pub key: F16W,
    /// `value_proj` `[2048, 2048]` F16
    pub value: F16W,
    /// depthwise conv taps `[8192][4]` F32 (stored layout `w[c][j]`)
    pub conv: F32W,
    /// `norm_key` `[8192]` F32 (4 streams of 2048)
    pub norm_key: F32W,
    /// `norm_query` `[8192]` F32
    pub norm_query: F32W,
    /// `norm_conv` `[8192]` F32
    pub norm_conv: F32W,
    /// `head_bias` `[16][128]` as F32
    pub head_bias: Vec<f32>,
    /// `head_offsets` `[16]`
    pub head_offsets: Vec<u64>,
    /// `head_vocab_sizes` `[16]`
    pub head_vocab_sizes: Vec<u64>,
    /// `layer_multipliers` `[3]`
    pub layer_multipliers: Vec<u64>,
    /// the EOS token the window fills missing predecessors with
    pub eos: u32,
}

/// Global weights: the head mixer, the K6 `lm_head`, and the host-side
/// embedding table.
#[derive(Debug)]
pub struct GlobalW {
    /// `embed_tokens` tensor entry (BF16 `[vocab, 2048]`, stays on the host
    /// mmap)
    pub embed: TensorEntry,
    /// head mixer down `[256, 8192]` F16
    pub head_down: F16W,
    /// head mixer up `[8192, 256]` F16
    pub head_up: F16W,
    /// head mixer norm `[8192]` F32
    pub head_norm: F32W,
    /// `lm_head` `[vocab, 2048]` EXL3 K6
    pub lm_head: Exl3W,
    /// the Engram layer's weights, when the checkpoint ships one
    pub ple: Option<PleW>,
}

/// The MTP node's weights: one full-attention block plus its entry/head
/// projections.
#[derive(Debug)]
pub struct MtpW {
    /// the node's block weights (self-attention + HC + `MoE` + indexer)
    pub layer: LayerW,
    /// `mtp.fc_hidden` `[2048, 2048]` EXL3 K4
    pub fc_hidden: Exl3W,
    /// `mtp.fc_embedding` `[2048, 2048]` EXL3 K4
    pub fc_embedding: Exl3W,
    /// `mtp.pre_fc_norm_hidden` `[8192]` F32
    pub norm_hidden: F32W,
    /// `mtp.pre_fc_norm_embedding` `[2048]` F32
    pub norm_embed: F32W,
    /// head-mixer norm `[8192]` F32
    pub head_norm: F32W,
    /// head mixer down `[256, 8192]` F16
    pub head_down: F16W,
    /// head mixer up `[8192, 256]` F16
    pub head_up: F16W,
}

/// One expert projection's slot geometry.
#[derive(Debug, Clone, Copy)]
pub struct ProjGeom {
    /// input width
    pub k: usize,
    /// output width
    pub n: usize,
    /// bit rate
    pub rate: Rate,
    /// slot-relative byte offset of the trellis
    pub trel_off: usize,
    /// slot-relative byte offset of `suh`
    pub suh_off: usize,
    /// slot-relative byte offset of `svh`
    pub svh_off: usize,
    /// trellis bytes
    pub trel_b: usize,
}

/// Byte geometry of one expert inside a pager slot: three projections, each
/// `[trel | suh | svh]` with 256-byte-aligned pieces.
#[derive(Debug, Clone)]
pub struct ExpertGeom {
    /// gate projection
    pub gate: ProjGeom,
    /// up projection
    pub up: ProjGeom,
    /// down projection
    pub down: ProjGeom,
    /// total slot bytes (256-aligned)
    pub total: usize,
}

impl ExpertGeom {
    /// Geometry for a `gate`/`up` `[ff, k_in]` and `down` `[k_in, ff]` triple
    /// at one shared bit rate.
    #[must_use]
    #[expect(
        clippy::similar_names,
        reason = "`suh`/`svh` are the checkpoint's own scale-vector names"
    )]
    pub fn build(k_in: usize, ff: usize, rate: Rate) -> Self {
        let proj = |k: usize, n: usize, base: usize| {
            let trel_b = (k / 16) * (n / 16) * rate.words() * 4;
            let suh_off = base + align256(trel_b);
            let svh_off = align256(suh_off + k * 2);
            ProjGeom {
                k,
                n,
                rate,
                trel_off: base,
                suh_off,
                svh_off,
                trel_b,
            }
        };
        // The slot is three sequential projection blocks:
        // `[gate trel|suh|svh][up ...][down ...]`.
        let g = proj(k_in, ff, 0);
        let u = proj(k_in, ff, align256(g.svh_off + ff * 2));
        let d = proj(ff, k_in, align256(u.svh_off + ff * 2));
        Self {
            gate: g,
            up: u,
            down: d,
            total: align256(d.svh_off + k_in * 2),
        }
    }
}

/// Round up to 256.
#[must_use]
pub fn align256(v: usize) -> usize {
    v.div_ceil(256) * 256
}

/// The drafter's compacted head: the first `dv` output tiles of every input
/// row gathered into one contiguous trellis. The EXL3 trellis is input-major
/// (`[k/16][n/16][words]`), so an output prefix is strided in the parent
/// tensor and cannot be served by a slice; the gather runs once at load.
/// The input scales are shared with the parent head and the output scales
/// are a contiguous prefix (`svh` is one `u16` per output row).
///
/// # Errors
/// [`Error::Invalid`] when the arena is full; [`Error::Cuda`] on the copies.
pub fn draft_head(
    perm: &mut VramArena,
    head: &Exl3W,
    dv: usize,
    stream: &CudaStream,
) -> Result<Exl3W> {
    let tk = head.k / 16;
    let tn = head.n / 16;
    let tn_d = dv / 16;
    let words = head.rate.words();
    debug_assert_eq!(head.trel_bytes(), tk * tn * words * 4, "trellis byte length");
    let trel = perm.alloc(tk * tn_d * words * 4)?;
    let src_row = tn * words * 4;
    let dst_row = tn_d * words * 4;
    for r in 0..tk {
        // SAFETY: both offsets stay inside their live allocations; the
        // parent trellis holds `tk` source rows and `trel` holds `tk`
        // destination rows of `words * 16` u32 words each.
        unsafe {
            sys::memcpy_async(
                trel.as_ptr().add(r * dst_row).cast(),
                head.trel.as_const_ptr().add(r * src_row).cast(),
                dst_row,
                sys::MEMCPY_D2D,
                stream.raw(),
            )?;
        }
    }
    stream.synchronize()?;
    Ok(Exl3W {
        trel,
        suh: head.suh,
        svh: head.svh.range(0, dv * 2),
        rate: head.rate,
        k: head.k,
        n: dv,
    })
}

/// `Exl3K` -> kernel `Rate`.
#[must_use]
pub fn rate_of(k: Exl3K) -> Rate {
    match k {
        Exl3K::K1_5 => Rate {
            ka: 1,
            halfk: true,
        },
        Exl3K::K2 => Rate {
            ka: 2,
            halfk: false,
        },
        Exl3K::K2_5 => Rate {
            ka: 2,
            halfk: true,
        },
        Exl3K::K3 => Rate {
            ka: 3,
            halfk: false,
        },
        Exl3K::K3_5 => Rate {
            ka: 3,
            halfk: true,
        },
        Exl3K::K4 => Rate {
            ka: 4,
            halfk: false,
        },
        Exl3K::K5 => Rate {
            ka: 5,
            halfk: false,
        },
    }
}

/// Everything the engine keeps from the checkpoint: device weights, the
/// opened directory (embedding + ngram reads stay zero-copy on its mmaps),
/// and the expert geometry.
#[derive(Debug)]
pub struct Weights {
    /// opened checkpoint directory
    pub dir: ModelDir,
    /// resolved config (vocab filled from the checkpoint)
    pub config: Qwen4Config,
    /// per-trunk-layer weights
    pub layers: Vec<LayerW>,
    /// global weights
    pub global: GlobalW,
    /// the MTP node
    pub mtp: MtpW,
    /// per-trunk-layer expert geometry
    pub expert_geom: Vec<ExpertGeom>,
    /// MTP expert geometry (uniform across its 256 experts)
    pub mtp_expert_geom: ExpertGeom,
    /// device bytes the resident weights occupy (the VRAM plan's floor)
    pub weight_bytes: usize,
}

/// Narrow to `i32` for kernel ABIs after a range check at the call site.
#[must_use]
pub fn n32(v: usize) -> i32 {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "callers validate shapes well below i32::MAX before calling"
    )]
    {
        v as i32
    }
}

/// Narrow a stored byte or element count to `usize`.
#[must_use]
pub fn nlen(v: u64) -> usize {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a mapped checkpoint tensor cannot exceed the process address space"
    )]
    {
        v as usize
    }
}

/// Narrow to `u32` for ring-position style ABIs.
#[must_use]
pub fn u32n(v: usize) -> u32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "callers validate positions well below u32::MAX before calling"
    )]
    {
        v as u32
    }
}

/// Exact `f16` bits -> `f32`.
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (u32::from(bits) >> 10) & 0x1f;
    let man = u32::from(bits) & 0x3ff;
    match exp {
        0 if man != 0 => {
            // Subnormal: value = man * 2^-24, normalized as
            // 1.frac * 2^(bl-1-24) with `bl` the bit length of `man`.
            let bl = 32 - man.leading_zeros(); // 1..=10
            let bl = bl.cast_signed();
            let frac = man - (1 << (bl - 1));
            let m = frac << (11 - bl);
            let biased = 102 + bl; // 127 - 24 + bl - 1
            #[expect(clippy::cast_sign_loss, reason = "biased is 103..=112")]
            let biased = biased as u32;
            f32::from_bits(sign | (biased << 23) | m)
        }
        0 => f32::from_bits(sign), // zero
        0x1f => f32::from_bits(sign | 0x7f80_0000 | (man << 13)),
        e => {
            let e = e.cast_signed();
            #[expect(clippy::cast_sign_loss, reason = "result exponent is >= 112 > 0")]
            let biased = (e + 112) as u32;
            f32::from_bits(sign | (biased << 23) | (man << 13))
        }
    }
}

impl Weights {
    /// Open `dir`, resolve the config, and upload every resident weight.
    ///
    /// # Errors
    /// [`Error::Format`] when the checkpoint does not match the Qwen4
    /// layout; [`Error::Cuda`] on transfer failure.
    pub fn load(
        dir: &Path,
        ring: &mut PinnedRing,
        arena: &mut VramArena,
        h2d: &CudaStream,
    ) -> Result<Self> {
        let md = ModelDir::open(dir)?;
        // The Engram table is read ~500 B/token at random offsets; random
        // advice stops readahead from caching unused neighbourhoods of a
        // 10 GB sparse table (its touched pages are dropped after each
        // lookup, see `ple::embed`).
        if let Some(ng) = md.ngram.as_ref() {
            for &t in &ng.shards {
                // ng.shards holds tensor-table ids of the shard headers,
                // not shard-file indices.
                let shard = md.tensors()[t as usize].shard as usize;
                md.advise_shard(shard, memmap2::Advice::Random)?;
            }
        }
        let mut config = Qwen4Config::qwen4_35b_a3b();
        let svh = md
            .tensor("lm_head.svh")
            .ok_or_else(|| Error::Format("lm_head.svh missing".to_owned()))?;
        config.vocab = svh.shape[0];
        config.validate()?;

        let mut up = Uploader {
            md: &md,
            ring,
            arena,
            h2d,
            pending: 0,
        };
        let n_layer = config.n_layer;
        let layers = (0..n_layer)
            .map(|l| up.load_layer(l, config.is_recurrent(l)))
            .collect::<Result<Vec<_>>>()?;
        let global = up.load_global()?;
        let mtp = up.load_mtp()?;
        let expert_geom = (0..n_layer)
            .map(|l| up.expert_geom(l, false))
            .collect::<Result<Vec<_>>>()?;
        let mtp_expert_geom = up.expert_geom(0, true)?;
        up.finish()?;
        // Host pages of device-resident weights are dead weight against the
        // process's memory cap: after load only the routed-expert tier, the
        // MTP expert tier (pager fills) and the embedding table (per-token
        // gathers) are re-read from the mmaps; drop the rest so the expert
        // tier keeps the page cache.
        for t in md.tensors() {
            let keep = t.name.contains(".mlp.experts.") || t.name.contains("embed_tokens");
            if !keep {
                md.drop_tensor_pages(t)?;
            }
        }
        // (A WILLNEED prefault of the expert tier was tried here and
        // reverted: under the 9 GiB cgroup cap the kernel evicts the pages
        // again before they are read, so the 6 GB pass is pure wasted IO.)
        let weight_bytes = arena.used();
        Ok(Self {
            dir: md,
            config,
            layers,
            global,
            mtp,
            expert_geom,
            mtp_expert_geom,
            weight_bytes,
        })
    }

    /// Per-layer expert byte geometry for the pager.
    #[must_use]
    pub fn pager_layout(&self) -> inkwell_pager::ExpertLayout {
        inkwell_pager::ExpertLayout {
            bytes_per_expert: self.expert_geom.iter().map(ExpertGeom::total_slot).collect(),
            n_expert: self.config.n_expert as usize,
            n_expert_used: self.config.n_expert_used as usize,
        }
    }
}

impl ExpertGeom {
    /// Total slot bytes.
    #[must_use]
    pub fn total_slot(&self) -> usize {
        self.total
    }
}

/// Pinned budget recycled per flush: the ring is capped at 256 MiB, so the
/// loader syncs + rewinds it once this many staged bytes are in flight.
const FLUSH_BYTES: usize = 160 * 1024 * 1024;

struct Uploader<'a> {
    md: &'a ModelDir,
    ring: &'a mut PinnedRing,
    arena: &'a mut VramArena,
    h2d: &'a CudaStream,
    /// unflushed H2D bytes; the ring is recycled past a budget
    pending: usize,
}

impl Uploader<'_> {
    /// Copy `src` into the device slice, through pinned staging, recycling
    /// the ring when the in-flight budget is hit.
    fn upload(&mut self, src: &[u8], dst: &DeviceSlice) -> Result<()> {
        const CHUNK: usize = 16 * 1024 * 1024;
        debug_assert_eq!(src.len(), dst.len(), "upload length mismatch");
        let mut at = 0;
        while at < src.len() {
            let n = (src.len() - at).min(CHUNK);
            let mut block = self.ring.alloc(n)?;
            block.as_mut_slice()[..n].copy_from_slice(&src[at..at + n]);
            // SAFETY: `dst` is a live device allocation of at least src.len()
            // bytes; the pinned block outlives the async copy until the next
            // flush syncs the stream and rewinds the ring.
            unsafe {
                sys::memcpy_async(
                    dst.as_ptr().add(at).cast(),
                    block.ptr().cast(),
                    n,
                    sys::MEMCPY_H2D,
                    self.h2d.raw(),
                )?;
            }
            at += n;
            self.pending += n;
            if self.pending >= FLUSH_BYTES {
                self.flush()?;
            }
        }
        Ok(())
    }

    /// Sync the staging stream and rewind the ring.
    fn flush(&mut self) -> Result<()> {
        self.h2d.synchronize()?;
        self.ring.reset();
        self.pending = 0;
        Ok(())
    }

    /// Final flush: everything the engine touches afterwards must be resident.
    fn finish(&mut self) -> Result<()> {
        self.flush()
    }

    fn tensor(&self, name: &str) -> Result<TensorEntry> {
        self.md
            .tensor(name)
            .cloned()
            .ok_or_else(|| Error::Format(format!("missing tensor {name}")))
    }

    /// Upload an EXL3 group (trellis + scales).
    fn exl3(&mut self, t: &Exl3Tensor) -> Result<Exl3W> {
        let md = self.md;
        let tre = &md.tensors()[t.trellis as usize];
        let tre = tre.clone();
        let trel = self.arena.alloc(nlen(tre.len))?;
        self.upload(md.data(&tre)?, &trel)?;
        let suh = match t.suh {
            Some(id) => {
                let e = md.tensors()[id as usize].clone();
                let s = self.arena.alloc(nlen(e.len))?;
                self.upload(md.data(&e)?, &s)?;
                s
            }
            None => {
                // SAFETY: the empty scale pair is never dereferenced (k or n
                // is 0 for a suh-less tensor, and every caller guards).
                unsafe { DeviceSlice::from_raw(std::ptr::null_mut(), 0) }
            }
        };
        let svh = match t.svh {
            Some(id) => {
                let e = self.md.tensors()[id as usize].clone();
                let s = self.arena.alloc(nlen(e.len))?;
                self.upload(self.md.data(&e)?, &s)?;
                s
            }
            None => {
                // SAFETY: as above; never dereferenced.
                unsafe { DeviceSlice::from_raw(std::ptr::null_mut(), 0) }
            }
        };
        Ok(Exl3W {
            trel,
            suh,
            svh,
            rate: rate_of(t.k),
            k: t.rows as usize,
            n: t.cols as usize,
        })
    }

    /// One EXL3 tensor outside the classified rate set (K6), assembled by
    /// raw tensor names: `{base}.trellis` / `.suh` / `.svh`. The rate comes
    /// from the trellis's tile word count (`16 * ka`, `+8` for half-K).
    fn exl3_raw(&mut self, base: &str) -> Result<Exl3W> {
        let tre = self.tensor(&format!("{base}.trellis"))?.clone();
        let su = self.tensor(&format!("{base}.suh"))?.clone();
        let sv = self.tensor(&format!("{base}.svh"))?.clone();
        let md = self.md;
        let k = usize::try_from(su.shape[0]).unwrap_or(0);
        let n = usize::try_from(sv.shape[0]).unwrap_or(0);
        let tk = k / 16;
        let tn = n / 16;
        let tile_bytes = tk * tn * 4;
        if tk == 0 || tn == 0 || tre.len % u64::try_from(tile_bytes).unwrap_or(1) != 0 {
            return Err(Error::Format(format!("{base}: trellis does not tile")));
        }
        // Device u32 words per tile: `8 * ka`, `+4` for a half-K rate.
        let words = usize::try_from(tre.len / u64::try_from(tile_bytes).unwrap_or(1))
            .unwrap_or(0);
        let (ka, halfk) = match words {
            w if w % 8 == 0 && w / 8 >= 1 => (w / 8, false),
            w if w % 8 == 4 && (w - 4) / 8 >= 1 => ((w - 4) / 8, true),
            _ => return Err(Error::Format(format!("{base}: trellis words {words}"))),
        };
        let rate = Rate {
            ka: u8::try_from(ka).unwrap_or(0),
            halfk,
        };
        if !rate.valid() {
            return Err(Error::Format(format!(
                "{base}: trellis words {words} is no shipped rate"
            )));
        }
        let trel = self.arena.alloc(nlen(tre.len))?;
        self.upload(md.data(&tre)?, &trel)?;
        let suh = self.arena.alloc(nlen(su.len))?;
        self.upload(md.data(&su)?, &suh)?;
        let svh = self.arena.alloc(nlen(sv.len))?;
        self.upload(md.data(&sv)?, &svh)?;
        Ok(Exl3W {
            trel,
            suh,
            svh,
            rate,
            k,
            n,
        })
    }

    /// Upload an F16 matrix as-is.
    fn f16(&mut self, name: &str, n: usize, k: usize) -> Result<F16W> {
        let e = self.tensor(name)?;
        let expect = n * k * 2;
        if nlen(e.len) != expect {
            return Err(Error::Format(format!(
                "{name}: stored {} bytes, expected {expect}",
                e.len
            )));
        }
        let w = self.arena.alloc(expect)?;
        let md = self.md;
        let bytes = md.data(&e)?.to_vec();
        self.upload(&bytes, &w)?;
        Ok(F16W {
            w,
            n,
            k,
            src: e,
            concat: None,
        })
    }

    /// Host-side F32 conversion of a stored vector (used where the engine
    /// needs the values, e.g. `A_log`).
    fn norm_host(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let e = self.tensor(name)?;
        let src = self.md.data(&e)?;
        let expect = n * nlen(e.dtype.size());
        if src.len() != expect {
            return Err(Error::Format(format!(
                "{name}: stored {} bytes, expected {expect}",
                src.len()
            )));
        }
        match e.dtype {
            StDType::F16 => Ok(src
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                .collect()),
            StDType::Bf16 => Ok(src
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
                .collect()),
            StDType::F32 => Ok(src
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()),
            other => Err(Error::Format(format!(
                "{name}: unsupported norm dtype {other:?}"
            ))),
        }
    }

    /// Upload a host F32 vector.
    fn f32_up(&mut self, vals: &[f32]) -> Result<F32W> {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let w = self.arena.alloc(bytes.len())?;
        self.upload(&bytes, &w)?;
        Ok(F32W {
            w,
            n: vals.len(),
        })
    }

    /// Convert + upload a stored vector to F32.
    fn norm(&mut self, name: &str, n: usize) -> Result<F32W> {
        let vals = self.norm_host(name, n)?;
        self.f32_up(&vals)
    }

    /// Convert + upload a stored gamma, restoring the `(1 + w)` fold: the
    /// GGUF converter stores `1 + w` while the safetensors keep the raw
    /// learned value (bit-exact against `output_hc_norm` and the layer gammas).
    fn norm_folded(&mut self, name: &str, n: usize) -> Result<F32W> {
        let vals = self.norm_host_folded(name, n)?;
        self.f32_up(&vals)
    }

    /// Host twin of [`Self::norm_folded`].
    fn norm_host_folded(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let mut vals = self.norm_host(name, n)?;
        for v in &mut vals {
            *v += 1.0;
        }
        Ok(vals)
    }

    /// Read a small integer vector as `u64`s.
    fn i64s(&self, name: &str, n: usize) -> Result<Vec<u64>> {
        let e = self.tensor(name)?;
        let src = self.md.data(&e)?;
        if src.len() != n * 8 {
            return Err(Error::Format(format!("{name}: expected {n} i64 values")));
        }
        Ok(src
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect())
    }

    /// Read a small F16 vector as `u16` bits.
    fn f16_bits(&self, name: &str, n: usize) -> Result<Vec<u16>> {
        let e = self.tensor(name)?;
        let src = self.md.data(&e)?;
        if src.len() != n * 2 {
            return Err(Error::Format(format!("{name}: expected {n} f16 values")));
        }
        Ok(src
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect())
    }

    fn exl3_by_name(&self, base: &str) -> Result<Exl3Tensor> {
        self.md
            .exl3
            .iter()
            .find(|t| t.base.as_ref() == base)
            .cloned()
            .ok_or_else(|| Error::Format(format!("missing EXL3 group {base}")))
    }

    /// The three hyper-connection mixer tensors of one half: down, up, norm.
    fn hc(&mut self, prefix: &str) -> Result<(F16W, F16W, F32W)> {
        Ok((
            self.f16(&format!("{prefix}.input_mix_weight_down.weight"), 256, 8192)?,
            self.f16(&format!("{prefix}.input_mix_weight_up.weight"), 8192, 256)?,
            self.norm_folded(&format!("{prefix}.hc_norm.weight"), 8192)?,
        ))
    }

    /// One routed-expert geometry from the checkpoint's stored shapes.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "`mtp` selects the node's own expert prefix, one call site each"
    )]
    fn expert_geom(&mut self, layer: u32, mtp: bool) -> Result<ExpertGeom> {
        let desc = self
            .md
            .experts
            .iter()
            .find(|d| d.layer == layer && d.gate.base.starts_with(if mtp { "mtp." } else { "model." }))
            .ok_or_else(|| {
                Error::Format(format!("no routed experts for layer {layer} (mtp {mtp})"))
            })?;
        let (g, u) = (&desc.gate, &desc.up);
        // All experts of a layer share one rate; take it from the gate.
        let rate = rate_of(g.k);
        debug_assert!(g.rows == u.rows && g.cols == u.cols, "gate/up disagree");
        Ok(ExpertGeom::build(g.rows as usize, g.cols as usize, rate))
    }

    /// One trunk layer.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "`recurrent` picks the linear-attention branch over self-attention"
    )]
    #[expect(
        clippy::many_single_char_names,
        reason = "`l`/`p` are the layer id and its tensor-name prefix"
    )]
    #[expect(
        clippy::similar_names,
        reason = "the names are the checkpoint's q/k/v/o projection names"
    )]
    #[expect(clippy::too_many_lines, reason = "one flat list of one layer's tensors")]
    fn load_layer(&mut self, l: u32, recurrent: bool) -> Result<LayerW> {
        let p = |rest: &str| lname(l, rest);
        let (a_down, a_up, a_norm) = self.hc(&p("attn_hyper_connection"))?;
        let (m_down, m_up, m_norm) = self.hc(&p("mlp_hyper_connection"))?;
        let inject_a =
            self.f16(&p("attn_hyper_connection.block_inject_weight.weight"), 4, 8192)?;
        let inject_m =
            self.f16(&p("mlp_hyper_connection.block_inject_weight.weight"), 4, 8192)?;
        let router = self.f16(&p("mlp.gate.weight"), 256, 2048)?;
        let shexp_gate = self.f16(&p("mlp.shared_expert_gate.weight"), 1, 2048)?;
        let sh_g = self.exl3(&self.exl3_by_name(&p("mlp.shared_expert.gate_proj"))?)?;
        let sh_u = self.exl3(&self.exl3_by_name(&p("mlp.shared_expert.up_proj"))?)?;
        let sh_d = self.exl3(&self.exl3_by_name(&p("mlp.shared_expert.down_proj"))?)?;

        let (in_qkv, in_z, in_ab, a_vec, dt_bias, conv_w, ssm_norm, out_proj);
        let (q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, idx_qk, idx_q_norm, idx_k_norm);
        let (idx_qn_host, idx_kn_host);
        if recurrent {
            let pre = "linear_attn";
            in_qkv = Some(self.exl3(&self.exl3_by_name(&p(&format!("{pre}.in_proj_qkv")))? )?);
            in_z = Some(self.exl3(&self.exl3_by_name(&p(&format!("{pre}.in_proj_z")))? )?);
            // beta rows first, then alpha rows: the ba plane's layout
            let b = self.tensor(&p(&format!("{pre}.in_proj_b.weight")))?;
            let a = self.tensor(&p(&format!("{pre}.in_proj_a.weight")))?;
            let md = self.md;
            let mut ab = md.data(&b)?.to_vec();
            ab.extend_from_slice(md.data(&a)?);
            in_ab = Some(F16W {
                w: {
                    let w = self.arena.alloc(ab.len())?;
                    self.upload(&ab, &w)?;
                    w
                },
                n: 64,
                k: 2048,
                src: b.clone(),
                concat: Some(ab),
            });
            // gate = softplus(alpha + dt_bias) * a, with a = -exp(A_log).
            let alog = self.norm_host(&p(&format!("{pre}.A_log")), 32)?;
            a_vec = Some(self.f32_up(&alog.iter().map(|v| -v.exp()).collect::<Vec<_>>())?);
            dt_bias = Some(self.norm(&p(&format!("{pre}.dt_bias")), 32)?);
            conv_w = Some(self.norm(&p(&format!("{pre}.conv1d.weight")), 8192 * 4)?);
            ssm_norm = Some(self.norm(&p(&format!("{pre}.norm.weight")), 128)?);
            out_proj = Some(self.exl3(&self.exl3_by_name(&p(&format!("{pre}.out_proj")))? )?);
            q_proj = None;
            k_proj = None;
            v_proj = None;
            o_proj = None;
            q_norm = None;
            k_norm = None;
            idx_qk = None;
            idx_q_norm = None;
            idx_k_norm = None;
            idx_qn_host = None;
            idx_kn_host = None;
        } else {
            let pre = "self_attn";
            in_qkv = None;
            in_z = None;
            in_ab = None;
            a_vec = None;
            dt_bias = None;
            conv_w = None;
            ssm_norm = None;
            out_proj = None;
            q_proj = Some(self.exl3(&self.exl3_by_name(&p(&format!("{pre}.q_proj")))? )?);
            k_proj = Some(self.exl3(&self.exl3_by_name(&p(&format!("{pre}.k_proj")))? )?);
            v_proj = Some(self.exl3(&self.exl3_by_name(&p(&format!("{pre}.v_proj")))? )?);
            o_proj = Some(self.exl3(&self.exl3_by_name(&p(&format!("{pre}.o_proj")))? )?);
            q_norm = Some(self.norm_folded(&p(&format!("{pre}.q_norm.weight")), 256)?);
            k_norm = Some(self.norm_folded(&p(&format!("{pre}.k_norm.weight")), 256)?);
            // The indexer projection is K6 in this checkpoint: outside the
            // classified rate set, so the group lookup misses and the raw
            // name path loads it.
            let idx_base = p("self_attn.indexer.index_qk_proj");
            idx_qk = Some(match self.exl3_by_name(&idx_base) {
                Ok(t) => self.exl3(&t)?,
                Err(_) => self.exl3_raw(&idx_base)?,
            });
            idx_q_norm = Some(self.norm_folded(&p("self_attn.indexer.q_layernorm.weight"), 128)?);
            idx_k_norm = Some(self.norm_folded(&p("self_attn.indexer.k_layernorm.weight"), 128)?);
            idx_qn_host = Some(self.norm_host_folded(&p("self_attn.indexer.q_layernorm.weight"), 128)?);
            idx_kn_host = Some(self.norm_host_folded(&p("self_attn.indexer.k_layernorm.weight"), 128)?);
        }
        Ok(LayerW {
            hc_down: [a_down, m_down],
            hc_up: [a_up, m_up],
            hc_norm: [a_norm, m_norm],
            inject: [inject_a, inject_m],
            in_qkv,
            in_z,
            in_ab,
            a_vec,
            dt_bias,
            conv_w,
            ssm_norm,
            out_proj,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            idx_qk,
            idx_q_norm,
            idx_k_norm,
            idx_qn_host,
            idx_kn_host,
            router,
            shexp_gate,
            sh_g,
            sh_u,
            sh_d,
        })
    }

    /// Global weights: head mixer, K6 `lm_head`, host embedding, PLE.
    fn load_global(&mut self) -> Result<GlobalW> {
        let g = "model.language_model.hyper_connection_mixer";
        let head_down = self.f16(&format!("{g}.input_mix_weight_down.weight"), 256, 8192)?;
        let head_up = self.f16(&format!("{g}.input_mix_weight_up.weight"), 8192, 256)?;
        let head_norm = self.norm_folded(&format!("{g}.hc_norm.weight"), 8192)?;
        // `lm_head` is K6: `exl3_k(96)` is outside the classified rate set, so
        // the group must be assembled by name.
        let md = self.md;
        let ltrel = self.tensor("lm_head.trellis")?;
        let trel = self.arena.alloc(nlen(ltrel.len))?;
        self.upload(md.data(&ltrel)?, &trel)?;
        let suh = {
            let e = self.tensor("lm_head.suh")?;
            let s = self.arena.alloc(nlen(e.len))?;
            self.upload(md.data(&e)?, &s)?;
            s
        };
        let svh = {
            let e = self.tensor("lm_head.svh")?;
            let s = self.arena.alloc(nlen(e.len))?;
            self.upload(md.data(&e)?, &s)?;
            s
        };
        let lm_head = Exl3W {
            trel,
            suh,
            svh,
            rate: Rate {
                ka: 6,
                halfk: false,
            },
            k: 2048,
            n: svh.len() / 2,
        };
        let embed = self.tensor("model.language_model.embed_tokens.weight")?.clone();
        let ple = self.load_ple()?;
        Ok(GlobalW {
            embed,
            head_down,
            head_up,
            head_norm,
            lm_head,
            ple,
        })
    }

    /// The Engram layer (`layers.1.ple.*`), when present.
    fn load_ple(&mut self) -> Result<Option<PleW>> {
        let base = "model.language_model.layers.1.ple";
        if self.md.tensor(&format!("{base}.key_proj.weight")).is_none() {
            return Ok(None);
        }
        let ng = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
        let bias_bits = self.f16_bits(&format!("{ng}.head_bias"), 16 * 128)?;
        let eos = inkwell_core::runtime_config::startup_var("INKWELL_QWEN4_PLE_EOS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(248_044); // <|endoftext|>; matches GGUF metadata qwen4exp.ple.eos_token_id
        Ok(Some(PleW {
            key: self.f16(&format!("{base}.key_proj.weight"), 8192, 2048)?,
            value: self.f16(&format!("{base}.value_proj.weight"), 2048, 2048)?,
            conv: self.norm(&format!("{base}.conv1d.weight"), 8192 * 4)?,
            norm_key: self.norm_folded(&format!("{base}.norm_key.weight"), 8192)?,
            norm_query: self.norm_folded(&format!("{base}.norm_query.weight"), 8192)?,
            norm_conv: self.norm_folded(&format!("{base}.norm_conv.weight"), 8192)?,
            head_bias: bias_bits.iter().map(|b| f16_to_f32(*b)).collect(),
            head_offsets: self.i64s(&format!("{ng}.head_offsets"), 16)?,
            head_vocab_sizes: self.i64s(&format!("{ng}.head_vocab_sizes"), 16)?,
            layer_multipliers: self.i64s(&format!("{ng}.layer_multipliers"), 3)?,
            eos,
        }))
    }

    /// The MTP node.
    #[expect(
        clippy::similar_names,
        reason = "the names are the checkpoint's q/k projection names"
    )]
    fn load_mtp(&mut self) -> Result<MtpW> {
        let l = "mtp.layers.0";
        let (a_down, a_up, a_norm) = self.hc(&format!("{l}.attn_hyper_connection"))?;
        let (m_down, m_up, m_norm) = self.hc(&format!("{l}.mlp_hyper_connection"))?;
        let inject_a = self.f16(&format!("{l}.attn_hyper_connection.block_inject_weight.weight"), 4, 8192)?;
        let inject_m = self.f16(&format!("{l}.mlp_hyper_connection.block_inject_weight.weight"), 4, 8192)?;
        let router = self.f16(&format!("{l}.mlp.gate.weight"), 256, 2048)?;
        let shexp_gate = self.f16(&format!("{l}.mlp.shared_expert_gate.weight"), 1, 2048)?;
        let sh_g = self.exl3(&self.exl3_by_name(&format!("{l}.mlp.shared_expert.gate_proj"))?)?;
        let sh_u = self.exl3(&self.exl3_by_name(&format!("{l}.mlp.shared_expert.up_proj"))?)?;
        let sh_d = self.exl3(&self.exl3_by_name(&format!("{l}.mlp.shared_expert.down_proj"))?)?;
        let pre = format!("{l}.self_attn");
        let q_proj = self.exl3(&self.exl3_by_name(&format!("{pre}.q_proj"))?)?;
        let k_proj = self.exl3(&self.exl3_by_name(&format!("{pre}.k_proj"))?)?;
        let v_proj = self.exl3(&self.exl3_by_name(&format!("{pre}.v_proj"))?)?;
        let o_proj = self.exl3(&self.exl3_by_name(&format!("{pre}.o_proj"))?)?;
        let q_norm = self.norm_folded(&format!("{pre}.q_norm.weight"), 256)?;
        let k_norm = self.norm_folded(&format!("{pre}.k_norm.weight"), 256)?;
        let idx_qk = self.exl3(&self.exl3_by_name(&format!("{pre}.indexer.index_qk_proj"))?)?;
        let idx_q_norm = self.norm_folded(&format!("{pre}.indexer.q_layernorm.weight"), 128)?;
        let idx_k_norm = self.norm_folded(&format!("{pre}.indexer.k_layernorm.weight"), 128)?;
        let idx_qn_host = self.norm_host_folded(&format!("{pre}.indexer.q_layernorm.weight"), 128)?;
        let idx_kn_host = self.norm_host_folded(&format!("{pre}.indexer.k_layernorm.weight"), 128)?;
        let layer = LayerW {
            hc_down: [a_down, m_down],
            hc_up: [a_up, m_up],
            hc_norm: [a_norm, m_norm],
            inject: [inject_a, inject_m],
            in_qkv: None,
            in_z: None,
            in_ab: None,
            a_vec: None,
            dt_bias: None,
            conv_w: None,
            ssm_norm: None,
            out_proj: None,
            q_proj: Some(q_proj),
            k_proj: Some(k_proj),
            v_proj: Some(v_proj),
            o_proj: Some(o_proj),
            q_norm: Some(q_norm),
            k_norm: Some(k_norm),
            idx_qk: Some(idx_qk),
            idx_q_norm: Some(idx_q_norm),
            idx_k_norm: Some(idx_k_norm),
            idx_qn_host: Some(idx_qn_host),
            idx_kn_host: Some(idx_kn_host),
            router,
            shexp_gate,
            sh_g,
            sh_u,
            sh_d,
        };
        Ok(MtpW {
            layer,
            fc_hidden: self.exl3(&self.exl3_by_name("mtp.fc_hidden")?)?,
            fc_embedding: self.exl3(&self.exl3_by_name("mtp.fc_embedding")?)?,
            norm_hidden: self.norm_folded("mtp.pre_fc_norm_hidden.weight", 8192)?,
            norm_embed: self.norm_folded("mtp.pre_fc_norm_embedding.weight", 2048)?,
            head_norm: self.norm_folded("mtp.hyper_connection_mixer.hc_norm.weight", 8192)?,
            head_down: self.f16(
                "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
                256,
                8192,
            )?,
            head_up: self.f16(
                "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
                8192,
                256,
            )?,
        })
    }
}
