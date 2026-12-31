use super::{DeviceSlice, Rate, TensorEntry, VramArena, CudaStream, Result, sys, Exl3K};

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
    /// unmerged adapter delta added to every output of this projection
    pub lora: Option<crate::lora::LoraW>,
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
/// are a contiguous prefix (`svh` is one `u16` per output row), as are the
/// up rows of an attached adapter.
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
        lora: head.lora.map(|lora| lora.output_prefix(dv)),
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
