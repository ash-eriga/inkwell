//! Inkling-2-Mini direct-CUDA engine (V0.2 P2).
//!
//! Zero ggml: the engine owns the CUDA context and launches kernels straight
//! from the `inkwell-cuda` launch tables. The forward pass follows Inkwell
//! HEAD's `inkwell-run` math exactly (visit schedule, residual-stack mix,
//! loop controllers, short convs, rel-bias attention, sigmoid router, SITU
//! experts). The ops the V0.2 kernel tree does not fuse yet (mix, ctrl,
//! qkvr prep, rel-bias build) are composed from existing primitives plus a
//! bounded number of host round-trips per visit, each encapsulated in one
//! function (`mix`, `ctrl_gate`, `conv_step`, `relbias`) so the fused
//! kernels can replace them mechanically later.

use std::path::Path;

use inkwell_core::{Error, InklingConfig, Result};
use inkwell_cuda::{exl3, inkling as ink, sys, CudaStream, DeviceSlice, PinnedBlock, PinnedRing};
use inkwell_st::ModelDir;
use inkwell_tokenizer::{PreTok, Tokenizer};

/// Greedy decode attention scale: 1/sqrt(128).
const ATTN_SCALE: f32 = 0.088_388_35;

// ---------------------------------------------------------------------------
// bf16 helpers
// ---------------------------------------------------------------------------

/// bf16 2-byte slice to f32 (exact widening).
#[must_use]
pub fn bf16_to_f32(src: &[u8]) -> Vec<f32> {
    src.as_chunks::<2>().0.iter()
        .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
        .collect()
}
/// Pack a bf16 byte stream (element pairs) into the `u32` word layout that
/// `inkwell_kv_sconv` reads: element `2i` in the low half, `2i+1` in the high.
fn pack_bf16_words(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() / 2);
    for w in src.as_chunks::<4>().0 {
        out.extend_from_slice(&[w[0], w[1], w[2], w[3]]);
    }
    if src.len() % 4 == 2 {
        out.extend_from_slice(&src[src.len() - 2..]);
        out.extend_from_slice(&[0, 0]);
    }
    out
}

static DUMP_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn dbg_file(name: &str, v: &[f32]) {
    use std::sync::atomic::Ordering;
    // gated by visit(): first layer-0 visit only (later visits carry conv
    // history the f64 checker can't reproduce)
    if std::env::var_os("INKWELL_DUMP_FILES").is_some() && DUMP_ACTIVE.load(Ordering::Relaxed) {
        let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        let _ = std::fs::write(format!("/tmp/p2-mine/{name}.f32"), bytes);
    }
}

fn set_dump_active(on: bool) {
    DUMP_ACTIVE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Element-based sub-range (`DeviceSlice::range` takes bytes).
fn erng(d: &DeviceSlice, elem_off: usize, elems: usize) -> DeviceSlice {
    d.range(elem_off * 4, elems * 4)
}

fn dbg(name: &str, v: &[f32]) {

    if std::env::var_os("INKWELL_DUMP").is_some() {
        eprintln!(
            "DBG {name} ne={} sum={:.6} first3={:?}",
            v.len(),
            v.iter().sum::<f32>(),
            &v[..v.len().min(8)]
        );
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

// ---------------------------------------------------------------------------
// EXL3 weight handle
// ---------------------------------------------------------------------------

/// Map an `Exl3K` to the kernel rate plus the gemv k-split for its tile rows.
fn rate_of(k: inkwell_core::Exl3K) -> exl3::Rate {
    let (ka, halfk) = match k {
        inkwell_core::Exl3K::K1_5 => (1u8, true),
        inkwell_core::Exl3K::K2 => (2, false),
        inkwell_core::Exl3K::K2_5 => (2, true),
        inkwell_core::Exl3K::K3 => (3, false),
        inkwell_core::Exl3K::K3_5 => (3, true),
        inkwell_core::Exl3K::K4 => (4, false),
        inkwell_core::Exl3K::K5 => (5, false),
    };
    exl3::Rate { ka, halfk }
}

/// gemv k-split for a tensor with `k` input columns: the kernel covers at
/// most 128 k-tiles per pass, so `tk = k / 16 >= 128` needs two.
fn nky_of(k: usize) -> usize {
    usize::from(k / 16 >= 128) + 1
}

/// One uploaded EXL3 weight: device trellis + fp16 scales + geometry.
#[derive(Debug)]
struct Exl3W {
    trel: DeviceSlice,
    suh: DeviceSlice,
    svh: DeviceSlice,
    k: usize,
    n: usize,
    rate: exl3::Rate,
    nky: usize,
}

impl Exl3W {
    fn load(md: &ModelDir, base: &str, up: &mut Up) -> Result<Self> {
        let t = md
            .tensor(&format!("{base}.trellis"))
            .ok_or_else(|| Error::Format(format!("missing tensor {base}.trellis")))?;
        let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
        if shape.len() != 3 {
            return Err(Error::Format(format!("{base}: trellis rank {}", shape.len())));
        }
        let (k, n, k16) = (shape[0] * 16, shape[1] * 16, shape[2]);
        let k16u = u32::try_from(k16).map_err(|_| Error::Format(format!("{base}: bad rate {k16}")))?;
        let ek = inkwell_st::exl3_k(k16u)
            .ok_or_else(|| Error::Format(format!("{base}: unsupported EXL3 rate {k16}")))?;
        let rate = rate_of(ek);
        let nky = nky_of(k);
        let suh_t = md
            .tensor(&format!("{base}.suh"))
            .ok_or_else(|| Error::Format(format!("missing tensor {base}.suh")))?;
        let svh_t = md
            .tensor(&format!("{base}.svh"))
            .ok_or_else(|| Error::Format(format!("missing tensor {base}.svh")))?;
        let b = md.data(t)?;
        let trel = up.upload(b)?;
        let b = md.data(suh_t)?;
        let suh = up.upload(b)?;
        let b = md.data(svh_t)?;
        let svh = up.upload(b)?;
        Ok(Self { trel, suh, svh, k, n, rate, nky })
    }

    /// `had_in` -> gemv -> `had_out` for one row. `xh`/`t` are shared scratch
    /// (`t` sized for the largest `nky * n` in the model).
    fn forward(
        &self,
        x: &DeviceSlice,
        xh: &DeviceSlice,
        t: &DeviceSlice,
        y: &DeviceSlice,
        s: &CudaStream,
    ) -> Result<()> {
        exl3::had_in(x, &self.suh, xh, self.k, s)?;
        exl3::gemv_m1(&self.trel, xh, t, self.k, self.n, self.rate, self.nky, s)?;
        exl3::had_out(t, &self.svh, y, self.n, self.nky, self.n, s)
    }
}

// ---------------------------------------------------------------------------
// pinned transfer helpers
// ---------------------------------------------------------------------------

/// Free the page-cache pages of the checkpoint shards immediately. The
/// checkpoint is read through mmaps; under a tight cgroup `memory.high` the
/// mapped shards fill the cap, the reclaimer swaps out the loader's own heap,
/// and the run livelocks in swap-in/reclaim storms (kernel time ~1.4 cores,
/// disk reads ~2 MB/min). `madvise(DONTNEED)` only zaps our PTEs — the pages
/// stay charged until the reclaimer runs, which never happens fast enough.
/// `POSIX_FADV_DONTNEED` on a fresh fd drops the clean pages right away, so
/// the mapped footprint stays near zero throughout the load.
fn drop_shard_cache(dir: &Path) {
    const POSIX_FADV_DONTNEED: i32 = 4;
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32;
    }
    use std::os::unix::io::AsRawFd;
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.extension().is_some_and(|x| x == "safetensors") {
            if let Ok(f) = std::fs::File::open(&p) {
                unsafe { posix_fadvise(f.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) };
            }
        }
    }
}

/// Pinned-ring upload / synchronized-download helper.
struct Up {
    ring: PinnedRing,
    stream: CudaStream,
}

impl Up {
    fn new(stream: CudaStream) -> Result<Self> {
        Ok(Self { ring: PinnedRing::new(32 << 20, 8 << 20)?, stream })
    }

    /// Allocate device memory and copy `bytes` into it (stream-ordered,
    /// synchronized before return so the slice is safe to hand to kernels).
    fn upload(&mut self, bytes: &[u8]) -> Result<DeviceSlice> {
        let ptr = sys::malloc(bytes.len().max(256))?;
        let mut off = 0usize;
        while off < bytes.len() {
            let n = (bytes.len() - off).min(8 << 20);
            let mut pin = self.ring.alloc(n)?;
            pin.as_mut_slice()[..n].copy_from_slice(&bytes[off..off + n]);
            unsafe {
                sys::memcpy_async(
                    ptr.cast::<u8>().add(off).cast(),
                    pin.ptr().cast(),
                    n,
                    sys::MEMCPY_H2D,
                    self.stream.raw(),
                )?;
            }
            // per-piece sync so the ring can be rewound for the next piece
            self.stream.synchronize()?;
            self.ring.reset();
            off += n;
        }
        Ok(unsafe { DeviceSlice::from_raw(ptr.cast(), bytes.len().max(256)) })
    }
}

// ---------------------------------------------------------------------------
// GGUF metadata (tokenizer sidecar)
// ---------------------------------------------------------------------------

/// Minimal GGUF metadata reader: enough to pull the tokenizer string arrays
/// out of the sidecar GGUF without any ggml code.
struct GgufMeta {
    map: std::collections::HashMap<String, MetaVal>,
}

#[allow(dead_code, reason = "full GGUF metadata surface kept for diagnostics")]
enum MetaVal {
    Str(String),
    Num(u64),
    Bool(bool),
    F32(f32),
    StrArr(Vec<String>),
}

struct Rd<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Rd<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.b.len() {
            return Err(Error::Format("gguf: truncated".into()));
        }
        let s = &self.b[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u32v(&mut self) -> Result<u32> {
        let v = self.take(4)?;
        Ok(u32::from_le_bytes([v[0], v[1], v[2], v[3]]))
    }
    fn u64v(&mut self) -> Result<u64> {
        let v = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(v);
        Ok(u64::from_le_bytes(a))
    }
    fn strv(&mut self) -> Result<String> {
        let n = usize::try_from(self.u64v()?).map_err(|_| Error::Format("gguf: bad string length".into()))?;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
}

impl GgufMeta {
    fn parse(data: &[u8]) -> Result<Self> {
        let mut r = Rd::new(data);
        if r.take(4)? != b"GGUF" {
            return Err(Error::Format("gguf: bad magic".into()));
        }
        let ver = r.u32v()?;
        if ver != 3 && ver != 2 {
            return Err(Error::Format(format!("gguf: version {ver} unsupported")));
        }
        let _n_tensors = r.u64v()?;
        let n_kv = r.u64v()?;
        let mut map = std::collections::HashMap::new();
        for _ in 0..n_kv.min(1 << 20) {
            let key = r.strv()?;
            let ty = r.u32v()?;
            let val = match ty {
                0 | 4 | 5 => MetaVal::Num(u64::from(r.u32v()?)),
                6 => {
                    let v = r.take(4)?;
                    MetaVal::F32(f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
                }
                7 => MetaVal::Bool(r.take(1)?[0] != 0),
                8 => MetaVal::Str(r.strv()?),
                10 | 11 => MetaVal::Num(r.u64v()?),
                9 => {
                    let elem = r.u32v()?;
                    let count = r.u64v()?;
                    if elem == 8 {
                        let mut v = Vec::new();
                        for _ in 0..count {
                            v.push(r.strv()?);
                        }
                        MetaVal::StrArr(v)
                    } else {
                        let sz: usize = match elem {
                            0 | 1 | 7 => 1,
                            2 | 3 => 2,
                            4..=6 => 4,
                            10..=12 => 8,
                            _ => return Err(Error::Format(format!("gguf: elem type {elem}"))),
                        };
                        let count = usize::try_from(count).map_err(|_| Error::Format("gguf: bad count".into()))?;
                        r.take(count * sz)?;
                        continue;
                    }
                }
                _ => return Err(Error::Format(format!("gguf: kv type {ty}"))),
            };
            map.insert(key, val);
        }
        Ok(Self { map })
    }

    fn str_arr(&self, key: &str) -> Option<&[String]> {
        match self.map.get(key) {
            Some(MetaVal::StrArr(v)) => Some(v),
            _ => None,
        }
    }
    fn num(&self, key: &str) -> Option<u32> {
        match self.map.get(key) {
            Some(MetaVal::Num(v)) => u32::try_from(*v).ok(),
            _ => None,
        }
    }
}

/// Load the Inkling tokenizer from the sidecar GGUF (`tokenizer.ggml.*`).
fn load_tokenizer(dir: &Path) -> Result<Tokenizer> {
    let gguf_path = dir.join("Inkling-2-Mini-UD-IQ2_XXS.gguf");
    let file =
        std::fs::File::open(&gguf_path).map_err(|e| Error::Format(format!("tokenizer gguf: {e}")))?;
    let mm = unsafe { memmap2::Mmap::map(&file) }?;
    let meta = GgufMeta::parse(&mm)?;
    let tokens = meta
        .str_arr("tokenizer.ggml.tokens")
        .ok_or_else(|| Error::Format("gguf: no tokenizer.ggml.tokens".into()))?;
    let merges = meta
        .str_arr("tokenizer.ggml.merges")
        .ok_or_else(|| Error::Format("gguf: no tokenizer.ggml.merges".into()))?;
    let tok_ref: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let merge_ref: Vec<&str> = merges.iter().map(String::as_str).collect();
    let eos = meta.num("tokenizer.ggml.eos_token_id");
    Tokenizer::from_tables(&tok_ref, &merge_ref, PreTok::Gpt4o, eos)
        .map_err(|e| Error::Format(format!("tokenizer: {e}")))
}

// ---------------------------------------------------------------------------
// weights
// ---------------------------------------------------------------------------

/// Pointers to one expert projection's blob (device or host-mapped pinned).
#[derive(Debug, Clone, Copy)]
struct ExpProj {
    trel: DeviceSlice,
    suh: DeviceSlice,
    svh: DeviceSlice,
    k: usize,
    n: usize,
    rate: exl3::Rate,
    nky: usize,
}

impl ExpProj {
    fn forward(
        &self,
        x: &DeviceSlice,
        xh: &DeviceSlice,
        t: &DeviceSlice,
        y: &DeviceSlice,
        s: &CudaStream,
    ) -> Result<()> {
        exl3::had_in(x, &self.suh, xh, self.k, s)?;
        exl3::gemv_m1(&self.trel, xh, t, self.k, self.n, self.rate, self.nky, s)?;
        exl3::had_out(t, &self.svh, y, self.n, self.nky, self.n, s)
    }
}

#[derive(Debug, Clone, Copy)]
struct Expert {
    gate: ExpProj,
    up: ExpProj,
    down: ExpProj,
}

/// A bf16 weight kept in the packed-pair layout `kv_sconv` reads.
#[derive(Debug)]
struct PackedW {
    dev: DeviceSlice,
    #[allow(dead_code, reason = "layout documentation")]
    rows: usize,
    #[allow(dead_code, reason = "layout documentation")]
    cols2: usize,
}


/// Host-side per-layer glue weights.
#[derive(Debug)]
struct LayerGlue {
    attn_norm: Vec<f32>,
    q_inp_norm: Vec<f32>,
    k_inp_norm: Vec<f32>,
    v_inp_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    /// `attn_queries.{il-1}`: [2304] (SWA) or [3*2304] (full-attn layers).
    attn_query: Vec<f32>,
    /// `attn_res.mlp_queries.{il}`.
    ffn_query: Vec<f32>,
    q_clip: Vec<f32>,
    rel_clip: Vec<f32>,
    /// per-layer `attn.rel_logits_proj.proj` as f32 [16 lanes][1024 dists]
    rel_proj: Vec<f32>,
    /// per-layer negated `attn.attn_sink_proj.weight` as f32 [24][2304]
    sink_neg: Vec<f32>,
    /// per-layer router gate, packed [128][1152 pairs]
    gate_inp: PackedW,
    /// static conv weights [tap][ch]: 0 = K region, 1 = V region.
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    attn_post: Vec<f32>,
    ffn_post: Vec<f32>,
    gate_bias: Vec<f32>,
}

/// All model weights.
struct Ws {
    exl3: Vec<[Exl3W; 6]>, // per layer: wq wk wv rel wo gate
    experts: Vec<[Expert; 128]>,
    glue: Vec<LayerGlue>,
    ctrl_down: Vec<[PackedW; 4]>,           // loop layer (0..12), ctrl q/k/v/ffn
    ctrl_gf: Vec<[(PackedW, PackedW); 4]>,  // (gain, forget) packed [2304][32 pairs] each
    tok_norm: Vec<f32>,
    out_norm: Vec<f32>,
    unembed: Exl3W,
    embed: memmap2::Mmap,
    embed_off: usize,
    output_query: Vec<f32>,
    msg_query: Vec<f32>, // [2304][48]: col j of col j
    kconv_proj: Vec<Option<PackedW>>, // conv layers only, [32][1152 pairs] ×2
    vconv_proj: Vec<Option<PackedW>>,
}

fn rd_bf16(md: &ModelDir, name: &str) -> Result<Vec<f32>> {
    let t = md
        .tensor(name)
        .ok_or_else(|| Error::Format(format!("missing tensor {name}")))?;
    Ok(bf16_to_f32(md.data(t)?))
}

fn rd_f32(md: &ModelDir, name: &str) -> Result<Vec<f32>> {
    let t = md
        .tensor(name)
        .ok_or_else(|| Error::Format(format!("missing tensor {name}")))?;
    let d = md.data(t)?;
    Ok(d.as_chunks::<4>().0.iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn rd_packed(md: &ModelDir, name: &str, up: &mut Up, rows: usize, cols2: usize) -> Result<PackedW> {
    let t = md
        .tensor(name)
        .ok_or_else(|| Error::Format(format!("missing tensor {name}")))?;
    let d = md.data(t)?;
    let packed = pack_bf16_words(d);
    Ok(PackedW { dev: up.upload(&packed)?, rows, cols2 })
}


// ---------------------------------------------------------------------------
// conv state (host)
// ---------------------------------------------------------------------------

/// 4-tap short-conv history for one visit slot: four regions (K, V,
/// attn-post, ffn-post), three rolling planes each, independent rotations.
struct ConvState {
    k: Box<[f32]>, // [3][1024]
    v: Box<[f32]>, // [3][1024]
    a: Box<[f32]>, // [3][2304]
    f: Box<[f32]>, // [3][2304]
    rot: [usize; 4],
}

impl ConvState {
    fn new() -> Self {
        Self {
            k: vec![0.0; 3072].into_boxed_slice(),
            v: vec![0.0; 3072].into_boxed_slice(),
            a: vec![0.0; 6912].into_boxed_slice(),
            f: vec![0.0; 6912].into_boxed_slice(),
            rot: [0; 4],
        }
    }

    fn reset(&mut self) {
        self.k.fill(0.0);
        self.v.fill(0.0);
        self.a.fill(0.0);
        self.f.fill(0.0);
        self.rot = [0; 4];
    }
}

/// One conv step over one region. `w` is tap-fastest `[ch][4]`; taps come
/// from the three rolling planes, `x3 = x` becomes the newest.
#[allow(clippy::too_many_arguments)]
fn conv_step(
    hist: &mut [f32],
    rot: &mut usize,
    w: &[f32],
    x: &[f32],
    dyn4: Option<(&[f32], usize)>, // (dyn taps [4*n_heads], channels per head)
    scale: f32,
    residual: Option<&[f32]>,
    out: &mut [f32],
) {
    let ch = x.len();
    let (r0, r1, r2) = (*rot, (*rot + 1) % 3, (*rot + 2) % 3);
    for c in 0..ch {
        let x0 = hist[r0 * ch + c];
        let x1 = hist[r1 * ch + c];
        let x2 = hist[r2 * ch + c];
        let x3 = x[c];
        let mut acc = w[c * 4] * x0 + w[c * 4 + 1] * x1 + w[c * 4 + 2] * x2 + w[c * 4 + 3] * x3;
        if let Some((dynv, chph)) = dyn4 {
            let h = c / chph;
            acc += dynv[4 * h] * x3 + dynv[4 * h + 1] * x2 + dynv[4 * h + 2] * x1 + dynv[4 * h + 3] * x0;
        }
        let mut v = (x3 + acc) * scale;
        if let Some(res) = residual {
            v += res[c];
        }
        out[c] = v;
        hist[r0 * ch + c] = x3;
    }
    *rot = r1;
}

// ---------------------------------------------------------------------------
// engine
// ---------------------------------------------------------------------------

/// Device scratch buffers shared by every visit (allocated once).
struct Scratch {
    in0: DeviceSlice,
    in1: DeviceSlice,
    in2: DeviceSlice,
    xh: DeviceSlice, // max k (5120 for the MTP rnn later; 3072 here)
    t: DeviceSlice,  // max nky*n (unembed 2*201088)
    q_out: DeviceSlice,
    k_out: DeviceSlice,
    v_out: DeviceSlice,
    r_out: DeviceSlice,
    gate_lin: DeviceSlice,
    wo_out: DeviceSlice,
    dynkv: DeviceSlice, // [64]
    kq_b: DeviceSlice,
    k_ready: DeviceSlice,
    v_ready: DeviceSlice,
    q_ready: DeviceSlice,
    pos_dev: DeviceSlice,
    zeros: DeviceSlice, // max_ctx+1 f32, all zero (mask)
    attn_out: DeviceSlice,
    fcur_n: DeviceSlice,
    rlogits: DeviceSlice,
    ctrl_pack: DeviceSlice, // [3][4608] rms concat + [6912] g3 scratch
    gu: DeviceSlice,        // [8][2304]
    hid: DeviceSlice,       // [8][1152]
    dn: DeviceSlice,        // [8][2304]
    ids8: DeviceSlice,
    w8: DeviceSlice,
    moe_out: DeviceSlice,
    part: DeviceSlice, // split-attention partials
    cur_h: DeviceSlice,
    logits: DeviceSlice,
    gate_all: DeviceSlice, // [192] ctrl gates
    g3: DeviceSlice,       // [6912] gain/forget raw
}

/// The Inkling-2-Mini engine: one session, host-resident residual state,
/// device-resident weights, zero ggml.
pub struct InklingEngine {
    cfg: InklingConfig,
    stream: CudaStream,
    up: Up,
    down: PinnedRing,
    ws: Box<Ws>,
    kv: Vec<ink::InkKvSlot>,
    kv_cap: Vec<usize>,
    kv_k: Vec<DeviceSlice>,
    kv_v: Vec<DeviceSlice>,
    sc: Box<Scratch>,
    conv: Vec<ConvState>,
    tokenizer: Tokenizer,
    eos: u32,
    pos: u32,
    cur: Vec<f32>,
    blocks: Vec<Vec<f32>>,
    prelude: Vec<f32>,
    prelude_blocks: Vec<Vec<f32>>,
    bank: Vec<Vec<f32>>,
    bank_out: Vec<f32>,
    mix_xn: Vec<f32>,
    visits: Vec<(u32, u32)>,
    dumped: usize,
    /// bytes allocated on the device (weights + scratch + KV)
    pub vram_bytes: usize,
    /// bytes pinned on the host for zero-copy expert weights
    pub pinned_bytes: usize,
}

impl std::fmt::Debug for InklingEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InklingEngine")
            .field("pos", &self.pos)
            .field("vram_bytes", &self.vram_bytes)
            .field("pinned_bytes", &self.pinned_bytes)
            .finish_non_exhaustive()
    }
}

/// Whether `feed` also runs the output head (unembedding).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Head {
    /// Skip the head (prefill and non-final visits).
    No,
    /// Run the head and return the logits.
    Yes,
}

impl InklingEngine {
    /// Load the checkpoint at `dir` (rexl3 safetensors + sidecar GGUF
    /// tokenizer + optional mtp.safetensors) and prepare the device.
    ///
    /// # Errors
    /// Missing tensors, unsupported shapes, or CUDA failures.
    ///
    /// # Panics
    /// Panics if a fixed-size controller/glue table arrives with an
    /// unexpected element count (guarded by `expect` with a reason).
    #[expect(clippy::too_many_lines, reason = "one long, linear loader is easier to audit than a dozen helpers")]
    pub fn load(dir: &Path, max_ctx: usize) -> Result<Self> {
        let cfg = InklingConfig::inkling2_mini();
        cfg.validate()?;
        sys::init(0)?;
        let stream = CudaStream::new()?;
        let mut up = Up::new(CudaStream::new()?)?;
        let md = ModelDir::open(dir)?;
        eprintln!("[load] dir parsed, {} experts", md.experts.len());
        if md.experts.is_empty() {
            return Err(Error::Format("no EXL3 experts classified in model dir".into()));
        }

        // ---- dense EXL3 weights
        let mut exl3 = Vec::with_capacity(cfg.n_layer as usize);
        for il in 0..cfg.n_layer {
            eprintln!("[load] dense exl3 {il}/24");
            drop_shard_cache(dir);
            let lp = format!("model.llm.layers.{il}.attn.");
            let wq = Exl3W::load(&md, &format!("{lp}wq_du"), &mut up)?;
            let wk = Exl3W::load(&md, &format!("{lp}wk_dv"), &mut up)?;
            let wv = Exl3W::load(&md, &format!("{lp}wv_dv"), &mut up)?;
            let rel = Exl3W::load(&md, &format!("{lp}wr_du"), &mut up)?;
            let wo = Exl3W::load(&md, &format!("{lp}wo_ud"), &mut up)?;
            let gate = Exl3W::load(&md, &format!("{lp}gate_attn"), &mut up)?;
            exl3.push([wq, wk, wv, rel, wo, gate]);
        }
        let unembed = Exl3W::load(&md, "model.llm.unembed", &mut up)?;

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
            let rel_proj = {
                let ap2 = format!("model.llm.layers.{il}.attn.");
                bf16_to_f32(md.data_by_name(&format!("{ap2}rel_logits_proj.proj"))?)
            };
            let gate_inp = rd_packed(&md, &format!("{lp}mlp.gate.weight"), &mut up, 128, 1152)?;
            let sink_neg: Vec<f32> = {
                let ap2 = format!("model.llm.layers.{il}.attn.");
                bf16_to_f32(md.data_by_name(&format!("{ap2}attn_sink_proj.weight"))?)
                    .into_iter()
                    .map(|v| -v)
                    .collect()
            };
            let ffn_post = bf16_to_f32(md.data_by_name(&format!("{lp}mlp_sconv.weight"))?);
            let gate_bias = rd_f32(&md, &format!("{lp}mlp.gate.bias"))?;
            glue.push(LayerGlue {
                attn_norm,
                q_inp_norm: q_inp,
                k_inp_norm: k_inp,
                v_inp_norm: v_inp,
                ffn_norm: rd_bf16(&md, &format!("{lp}mlp_norm.weight"))?,
                attn_query,
                ffn_query,
                q_clip,
                rel_clip,
                rel_proj,
                sink_neg,
                gate_inp,
                k_conv,
                v_conv,
                attn_post,
                ffn_post,
                gate_bias,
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

        // ---- experts: resident layers on device, the rest host-mapped pinned
        let resident = resident_layers(max_ctx);
        let experts = load_experts(&md, dir, &mut up, resident)?;

        // ---- KV caches (F16): one slot per visit
        let (kv, kv_k, kv_v, kv_cap, kv_bytes) = build_kv(&cfg, max_ctx)?;

        let ws = Ws {
            exl3,
            experts,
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
        };

        let sc = Self::alloc_scratch(max_ctx)?;
        let scratch_bytes = sc.1;
        let sc = sc.0;
        let sc = Box::new(sc);
        let conv = (0..cfg.n_visits() as usize).map(|_| ConvState::new()).collect();
        let visits_vec: Vec<(u32, u32)> = cfg.visits().collect();

        let tokenizer = load_tokenizer(dir)?;
        let eos = tokenizer.eos_id().unwrap_or(200_006);
        let pinned: usize = ws.experts.iter().flat_map(|l| l.iter()).map(|e| {
            [e.gate.trel.len(), e.gate.suh.len(), e.gate.svh.len(), e.up.trel.len(), e.up.suh.len(), e.up.svh.len(), e.down.trel.len(), e.down.suh.len(), e.down.svh.len()].iter().sum::<usize>()
        }).sum();

        let eng = Self {
            cfg,
            stream,
            up,
            down: PinnedRing::new(64 << 20, 8 << 20)?,
            ws: Box::new(ws),
            kv,
            kv_cap,
            kv_k,
            kv_v,
            sc,
            conv,
            tokenizer,
            eos,
            pos: 0,
            cur: Vec::new(),
            blocks: Vec::new(),
            prelude: Vec::new(),
            prelude_blocks: Vec::new(),
            bank: Vec::new(),
            bank_out: Vec::new(),
            mix_xn: Vec::new(),
            visits: visits_vec,
            dumped: 0,
            vram_bytes: kv_bytes + scratch_bytes,
            pinned_bytes: pinned,
        };
        Ok(eng)
    }
}

// ---------------------------------------------------------------------------
// loader helpers
// ---------------------------------------------------------------------------

/// `[4][ch]` tap-major to `[ch][4]` tap-fastest.
fn transpose_taps(v: &[f32], ch: usize) -> Vec<f32> {
    let mut out = vec![0f32; ch * 4];
    for t in 0..4 {
        for c in 0..ch {
            out[c * 4 + t] = v[t * ch + c];
        }
    }
    out
}

/// How many layers' experts live in VRAM (env override, else free-VRAM fit).
fn resident_layers(max_ctx: usize) -> usize {
    if let Ok(v) = std::env::var("INKWELL_RESIDENT_LAYERS") {
        if let Ok(n) = v.parse::<usize>() {
            return n.min(24);
        }
    }
    let free = sys::device_info(0).map_or(0, |i| i.free_mem);
    let kv = 8 * max_ctx * 4096 + 40 * 1024 * 4096;
    let fixed = 700 << 20; // dense + unembed + scratch + margin
    let layer_bytes = 128 * 2_004_480;
    (free.saturating_sub(kv).saturating_sub(fixed) / layer_bytes).min(24)
}

/// Load all 24×128 experts. Layers `< resident` go to VRAM; the rest are
/// copied into pinned host memory (zero-copy reads from the kernels).
fn load_experts(md: &ModelDir, dir: &Path, up: &mut Up, resident: usize) -> Result<Vec<[Expert; 128]>> {
    let mut out: Vec<Vec<Expert>> = (0..24).map(|_| Vec::with_capacity(128)).collect();
    let mut last_layer = 0u32;
    for e in &md.experts {
        if e.layer != last_layer {
            eprintln!("[load] experts layer {}/24", e.layer);
            // one page-cache drop per layer keeps the mapped footprint at
            // ~one layer of weights without an fadvise walk per tensor
            drop_shard_cache(dir);
            last_layer = e.layer;
        }
        let mut proj = |t: &inkwell_st::Exl3Tensor| -> Result<ExpProj> {
            let base = &*t.base;
            let k = t.rows as usize;
            let n = t.cols as usize;
            let rate = rate_of(t.k);
            let nky = nky_of(k);
            let ten_trel = md
                .tensor(&format!("{base}.trellis"))
                .ok_or_else(|| Error::Format(format!("missing {base}.trellis")))?;
            let ten_hin = md
                .tensor(&format!("{base}.suh"))
                .ok_or_else(|| Error::Format(format!("missing {base}.suh")))?;
            let ten_hout = md
                .tensor(&format!("{base}.svh"))
                .ok_or_else(|| Error::Format(format!("missing {base}.svh")))?;
            let resident_here = usize::try_from(e.layer).unwrap_or(24) < resident;
            let (trel, hin, hout) = if resident_here {
                let b = md.data(ten_trel)?;
                let t = up.upload(b)?;
                let b = md.data(ten_hin)?;
                let h = up.upload(b)?;
                let b = md.data(ten_hout)?;
                let o = up.upload(b)?;
                (t, h, o)
            } else {
                let b = md.data(ten_trel)?;
                let t = pin_host(b)?;
                let b = md.data(ten_hin)?;
                let h = pin_host(b)?;
                let b = md.data(ten_hout)?;
                let o = pin_host(b)?;
                (t, h, o)
            };
            Ok(ExpProj { trel, suh: hin, svh: hout, k, n, rate, nky })
        };
        let gate = proj(&e.gate)?;
        let up_w = proj(&e.up)?;
        let down = proj(&e.down)?;
        out[e.layer as usize].push(Expert { gate, up: up_w, down });
    }
    out.into_iter()
        .map(|l| l.try_into().map_err(|_| Error::Format("expert count != 128".into())))
        .collect()
}

/// Copy bytes into freshly pinned host memory, device-accessible via UVA.
fn pin_host(bytes: &[u8]) -> Result<DeviceSlice> {
    let ptr = sys::malloc_host(bytes.len().max(256))?;
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast(), bytes.len());
        Ok(DeviceSlice::from_raw(ptr.cast(), bytes.len().max(256)))
    }
}

/// KV arenas per visit slot: F16, head-major `[8][cap][128]`.
/// The per-visit KV arenas: slot handles, K/V device buffers, per-slot caps,
/// total allocated bytes.
type KvArenas = (Vec<ink::InkKvSlot>, Vec<DeviceSlice>, Vec<DeviceSlice>, Vec<usize>, usize);

fn build_kv(cfg: &InklingConfig, max_ctx: usize) -> Result<KvArenas> {
    let mut slots = Vec::new();
    let mut ks = Vec::new();
    let mut vs = Vec::new();
    let mut caps = Vec::new();
    let mut total = 0usize;
    for (layer, _pass) in cfg.visits() {
        let swa = !cfg.is_full_attn(layer);
        let cap = if swa { cfg.swa as usize } else { max_ctx };
        let floats = cap * 8 * 128;
        let k = alloc_f32(floats)?;
        let v = alloc_f32(floats)?;
        // the attention sink reads the row just past n_kv; cudaMalloc memory is
        // uninitialized, so zero the arenas or the sink logit/vec are garbage
        let null_stream: sys::cudaStream_t = std::ptr::null_mut();
        sys::memset_async(k.as_ptr().cast(), 0, floats * 4, null_stream)?;
        sys::memset_async(v.as_ptr().cast(), 0, floats * 4, null_stream)?;
        let ring = if swa { ink::KvRing::Wrap } else { ink::KvRing::Compact };
        slots.push(ink::InkKvSlot::f16_ring(&k, &v, cap, 8, ring)?);
        ks.push(k);
        vs.push(v);
        caps.push(cap);
        total += 2 * floats * 2;
    }
    let null_stream: sys::cudaStream_t = std::ptr::null_mut();
    sys::stream_sync(null_stream)?;
    Ok((slots, ks, vs, caps, total))
}

/// Device allocation zeroed once (for the all-zero additive mask).
fn alloc_f32(n: usize) -> Result<DeviceSlice> {
    let ptr = sys::malloc(n.max(1) * 4)?;
    Ok(unsafe { DeviceSlice::from_raw(ptr.cast(), n.max(1) * 4) })
}

fn alloc_i32(n: usize) -> Result<DeviceSlice> {
    alloc_f32(n)
}

impl InklingEngine {
    fn alloc_scratch(max_ctx: usize) -> Result<(Scratch, usize)> {
        let nchunks = max_ctx.div_ceil(512).max(1);
        let zeros = alloc_f32(max_ctx + 2)?;
        let null_stream: sys::cudaStream_t = std::ptr::null_mut();
        sys::memset_async(zeros.as_ptr().cast(), 0, (max_ctx + 2) * 4, null_stream)?;
        sys::stream_sync(null_stream)?;
        let sc = Scratch {
            in0: alloc_f32(2304)?,
            in1: alloc_f32(2304)?,
            in2: alloc_f32(2304)?,
            xh: alloc_f32(8192)?,
            t: alloc_f32(2 * 201_088)?,
            q_out: alloc_f32(3072)?,
            k_out: alloc_f32(1024)?,
            v_out: alloc_f32(1024)?,
            r_out: alloc_f32(384)?,
            gate_lin: alloc_f32(3072)?,
            wo_out: alloc_f32(2304)?,
            dynkv: alloc_f32(64)?,
            kq_b: alloc_f32((max_ctx + 1) * 24)?,
            k_ready: alloc_f32(1024)?,
            v_ready: alloc_f32(1024)?,
            q_ready: alloc_f32(3072)?,
            pos_dev: alloc_i32(1)?,
            zeros,
            attn_out: alloc_f32(3072)?,
            fcur_n: alloc_f32(2304)?,
            rlogits: alloc_f32(128)?,
            ctrl_pack: alloc_f32(4 * 4608)?,
            gu: alloc_f32(8 * 2304)?,
            hid: alloc_f32(8 * 1152)?,
            dn: alloc_f32(8 * 2304)?,
            ids8: alloc_i32(8)?,
            w8: alloc_f32(8)?,
            moe_out: alloc_f32(2304)?,
            part: alloc_f32(24 * nchunks * 130)?,
            cur_h: alloc_f32(2304)?,
            logits: alloc_f32(201_088)?,
            gate_all: alloc_f32(256)?,
            g3: alloc_f32(4 * 4608)?,
        };
        let bytes = Self::sc_total(&sc);
        Ok((sc, bytes))
    }

    /// Sum of the scratch slices' byte lengths (VRAM accounting).
    fn sc_total(sc: &Scratch) -> usize {
        [
            sc.in0.len(), sc.in1.len(), sc.in2.len(), sc.xh.len(), sc.t.len(), sc.q_out.len(),
            sc.k_out.len(), sc.v_out.len(), sc.r_out.len(), sc.gate_lin.len(), sc.wo_out.len(),
            sc.dynkv.len(),
            sc.kq_b.len(), sc.k_ready.len(),
            sc.v_ready.len(), sc.q_ready.len(), sc.pos_dev.len(),
            sc.zeros.len(), sc.attn_out.len(), sc.fcur_n.len(), sc.rlogits.len(),
            sc.ctrl_pack.len(), sc.gu.len(), sc.hid.len(), sc.dn.len(), sc.ids8.len(),
            sc.w8.len(), sc.moe_out.len(), sc.part.len(), sc.cur_h.len(), sc.logits.len(),
            sc.gate_all.len(), sc.g3.len(),
        ]
        .iter()
        .sum()
    }

    // -- transfer helpers ---------------------------------------------------

    /// One synchronized D2H of several device slices into a pinned block.
    fn d2h(down: &mut PinnedRing, stream: &CudaStream, parts: &[(&DeviceSlice, usize)]) -> Result<PinnedBlock> {
        let total: usize = parts.iter().map(|(_, n)| n * 4).sum();
        let pin = down.alloc(total)?;
        let mut off = 0usize;
        for (d, n) in parts {
            unsafe {
                sys::memcpy_async(
                    pin.ptr().add(off).cast(),
                    d.as_const_ptr().cast(),
                    n * 4,
                    sys::MEMCPY_D2H,
                    stream.raw(),
                )?;
            }
            off += n * 4;
        }
        stream.synchronize()?;
        Ok(pin)
    }

    /// Stream-ordered H2D of several host buffers into device slices.
    fn h2d(up: &mut Up, stream: &CudaStream, parts: &[(DeviceSlice, Vec<u8>)]) -> Result<()> {
        let total: usize = parts.iter().map(|(_, b)| b.len()).sum();
        let mut pin = up.ring.alloc(total)?;
        let mut off = 0usize;
        for (d, b) in parts {
            pin.as_mut_slice()[off..off + b.len()].copy_from_slice(b);
            unsafe {
                sys::memcpy_async(
                    d.as_ptr().cast(),
                    pin.ptr().add(off).cast(),
                    b.len(),
                    sys::MEMCPY_H2D,
                    stream.raw(),
                )?;
            }
            off += b.len();
        }
        Ok(())
    }

    // -- per-visit forward ---------------------------------------------------

    /// One layer visit. `msgs` is present on loop passes > 0.
    ///
    /// # Errors
    /// CUDA failures or a corrupted scratch layout.
    #[expect(clippy::too_many_lines, reason = "one linear per-visit pipeline; splitting it would hide the data flow")]
    fn visit(&mut self, layer: u32, kv_slot: usize, conv_slot: usize, msgs: Option<&[Vec<f32>; 4]>) -> Result<()> {
        let layer_ix = usize::try_from(layer).unwrap_or(0);
        let is_swa = !self.cfg.is_full_attn(layer);
        let pos = self.pos;
        let dim = 2304usize;
        let stream = &self.stream;

        let inp_sa = self.cur.clone();
        let dbg_layer =
            layer_ix == 0 || layer_ix == 1 || layer_ix == 5 || (layer_ix == 6 && kv_slot == 18);
        if dbg_layer {
            dbg(&format!("ENTER_L{layer_ix}_pos{}", self.pos), &self.cur);
        }
        if layer_ix == 6 && kv_slot == 18 && std::env::var_os("INKWELL_TRACE_LOOP").is_some() {
            eprintln!(
                "VISIT6p2 inp_sa_sum={:.4} blocks={} b0={:.4} b1={:.4}",
                inp_sa.iter().sum::<f32>(),
                self.blocks.len(),
                self.blocks.first().map_or(0.0, |b| b.iter().sum::<f32>()),
                self.blocks.get(1).map_or(0.0, |b| b.iter().sum::<f32>())
            );
        }
        let dump_this = dbg_layer
            && (self.dumped <= layer_ix || (kv_slot == 18 && self.pos == 0))
            && std::env::var_os("INKWELL_DUMP_FILES").is_some();
        set_dump_active(dump_this);

        // 1. attention input mix (layers >= 1 mix the residual stack)
        let mut inputs = [vec![0f32; dim], vec![0f32; dim], vec![0f32; dim]];
        if layer_ix >= 1 {
            let states: Vec<&[f32]> = self
                .blocks
                .iter()
                .map(Vec::as_slice)
                .chain(std::iter::once(self.cur.as_slice()))
                .collect();
            let mut scratch = std::mem::take(&mut self.mix_xn);
            if is_swa {
                let mut m = vec![vec![0f32; dim]];
                mix(&mut scratch, &states, &[&self.ws.glue[layer_ix].attn_query], &mut m);
                inputs = [m[0].clone(), m[0].clone(), m[0].clone()];
                if dump_this {
                    let mut flat: Vec<f32> = Vec::new();
                    for st in &states { flat.extend_from_slice(st); }
                    dbg_file(&format!("states_L{layer_ix}"), &flat);
                    dbg_file(&format!("amix_L{layer_ix}"), &m[0]);
                }
            } else {
                let gq = &self.ws.glue[layer_ix].attn_query;
                let qs: Vec<&[f32]> = (0..3).map(|j| &gq[j * dim..(j + 1) * dim]).collect();
                mix(&mut scratch, &states, &qs, &mut inputs);
                if dump_this {
                    let mut flat: Vec<f32> = Vec::new();
                    for st in &states { flat.extend_from_slice(st); }
                    dbg_file(&format!("states_L{layer_ix}"), &flat);
                    for (j, inp) in inputs.iter().enumerate() {
                        dbg_file(&format!("amix{j}_L{layer_ix}"), inp);
                    }
                }
            }
            self.mix_xn = scratch;
        } else {
            for inp in &mut inputs {
                inp.clone_from(&self.cur);
            }
        }

        // 2. loop controllers q/k/v (device gemvs + host tail)
        if let Some(m) = msgs {
            let li = layer_ix - 6;
            let mut pack = vec![0f32; 3 * 4608];
            for j in 0..3 {
                rms_ng(&inputs[j], &mut pack[j * 4608..j * 4608 + 2304]);
                rms_ng(&m[j], &mut pack[j * 4608 + 2304..(j + 1) * 4608]);
            }
            let pb = self.sc.ctrl_pack;
            Self::h2d(&mut self.up, stream, &[(pb, f32_bytes(&pack))])?;
            let d0 = self.ws.ctrl_down[li][0].dev;
            let d1 = self.ws.ctrl_down[li][1].dev;
            let d2 = self.ws.ctrl_down[li][2].dev;
            let p0 = pb;
            let p1 = erng(&pb, 4608, 4608);
            let p2 = erng(&pb, 2 * 4608, 4608);
            let gq = erng(&self.sc.gate_all, 0, 64);
            let gk = erng(&self.sc.gate_all, 64, 64);
            let gv = erng(&self.sc.gate_all, 128, 64);
            ink::kv_sconv(&d0, &d1, &p0, &p1, &gq, &gk, 64, 2304, stream)?;
            ink::kv_sconv(&d2, &d2, &p2, &p2, &gv, &gv, 64, 2304, stream)?;
            for j in 0..3 {
                let (gain, forget) = (&self.ws.ctrl_gf[li][j].0.dev, &self.ws.ctrl_gf[li][j].1.dev);
                let gate = erng(&self.sc.gate_all, j * 64, 64);
                let out = erng(&self.sc.g3, j * 4608, 4608);
                ink::kv_sconv(gain, forget, &gate, &gate, &erng(&out, 0, 2304), &erng(&out, 2304, 2304), 2304, 32, stream)?;
            }
            ink::softcap(&erng(&self.sc.g3, 0, 3 * 4608), 3 * 4608, 1.0, stream)?;
            let pin = Self::d2h(&mut self.down, stream, &[(&erng(&self.sc.g3, 0, 3 * 4608), 3 * 4608)])?;
            let g3: Vec<f32> = pin.as_slice()[..3 * 4608 * 4]
                .as_chunks::<4>().0.iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            for j in 0..3 {
                let gn = &g3[j * 4608..j * 4608 + 2304];
                let fg = &g3[j * 4608 + 2304..(j + 1) * 4608];
                for i in 0..dim {
                    let cur = inputs[j][i];
                    inputs[j][i] = (cur - fg[i] * cur) + gn[i] * m[j][i];
                }
            }
        }

        // 3. input norms
        let g = &self.ws.glue[layer_ix];
        if is_swa {
            if msgs.is_some() {
                for inp in &mut inputs {
                    *inp = rms_w(inp, &g.attn_norm);
                }
            } else {
                let t = rms_w(&inputs[0], &g.attn_norm);
                inputs[1].clone_from(&t);
                inputs[2].clone_from(&t);
                inputs[0] = t;
            }
        } else {
            for (j, wgt) in [&g.q_inp_norm, &g.k_inp_norm, &g.v_inp_norm].into_iter().enumerate() {
                inputs[j] = rms_w(&inputs[j], wgt);
            }
        }

        if dbg_layer {
            dbg(&format!("inputs{layer_ix}"), &inputs[0]);
            if dump_this {
                dbg_file(&format!("inpn_L{layer_ix}"), &inputs[0]);
                if layer_ix >= 1 {
                    dbg_file(&format!("inpn1_L{layer_ix}"), &inputs[1]);
                    dbg_file(&format!("inpn2_L{layer_ix}"), &inputs[2]);
                }
            }
        }
        // 4. upload the (at most three distinct) normed inputs; with loop msgs
        // even SWA layers carry three distinct ctrl-corrected columns
        let in0b = f32_bytes(&inputs[0]);
        let in1b = if is_swa && msgs.is_none() { in0b.clone() } else { f32_bytes(&inputs[1]) };
        let in2b = if is_swa && msgs.is_none() { in0b.clone() } else { f32_bytes(&inputs[2]) };
        Self::h2d(&mut self.up, stream, &[
            (self.sc.in0, in0b),
            (self.sc.in1, in1b),
            (self.sc.in2, in2b),
        ])?;

        // 5. the five projections (wq/wk/wv/rel/gate); K/V always consume the
        // k/v input columns (== in0 on SWA layers without loop msgs)
        let wq = &self.ws.exl3[layer_ix][0];
        let wk = &self.ws.exl3[layer_ix][1];
        let wv = &self.ws.exl3[layer_ix][2];
        let wr = &self.ws.exl3[layer_ix][3];
        let wg = &self.ws.exl3[layer_ix][5];
        wq.forward(&self.sc.in0, &self.sc.xh, &self.sc.t, &self.sc.q_out, stream)?;
        wk.forward(&self.sc.in1, &self.sc.xh, &self.sc.t, &self.sc.k_out, stream)?;
        wv.forward(&self.sc.in2, &self.sc.xh, &self.sc.t, &self.sc.v_out, stream)?;
        wr.forward(&self.sc.in0, &self.sc.xh, &self.sc.t, &self.sc.r_out, stream)?;
        wg.forward(&self.sc.in0, &self.sc.xh, &self.sc.t, &self.sc.gate_lin, stream)?;

        // 6. dynamic taps (sinks are folded into the host-built bias)
        if let (Some(kp), Some(vp)) = (&self.ws.kconv_proj[layer_ix], &self.ws.vconv_proj[layer_ix]) {
            ink::kv_sconv(&kp.dev, &vp.dev, &self.sc.in1, &self.sc.in2, &erng(&self.sc.dynkv, 0, 32), &erng(&self.sc.dynkv, 32, 32), 32, 1152, stream)?;
        }

        // 7. packet 1: qkvr outputs + dyn taps -> host
        let pin = Self::d2h(&mut self.down, stream, &[
            (&self.sc.k_out, 1024),
            (&self.sc.v_out, 1024),
            (&self.sc.q_out, 3072),
            (&self.sc.r_out, 384),
            (&self.sc.dynkv, 64),
        ])?;
        let rd = pin.as_slice();
        let kh: Vec<f32> = f32s(&rd[0..4096]);
        let vh: Vec<f32> = f32s(&rd[4096..8192]);
        let qh: Vec<f32> = f32s(&rd[8192..20480]);
        let rh: Vec<f32> = f32s(&rd[20480..22016]);
        let dynh: Vec<f32> = f32s(&rd[22016..22272]);
        if dbg_layer {
            dbg(&format!("Qcur-{layer_ix}"), &qh);
            dbg(&format!("Kcur-{layer_ix}"), &kh);
            dbg(&format!("Vcur-{layer_ix}"), &vh);
            if dump_this {
                dbg_file(&format!("qraw_L{layer_ix}"), &qh);
                dbg_file(&format!("kraw_L{layer_ix}"), &kh);
                dbg_file(&format!("vraw_L{layer_ix}"), &vh);
                dbg_file(&format!("rraw_L{layer_ix}"), &rh);
                dbg_file(&format!("dynkv_L{layer_ix}"), &dynh);
            }
            dbg("Rcur-0", &rh);
        }

        // 8. host: convs, clips, tau, rel-pos
        let tau = if is_swa {
            1.0
        } else {
            #[expect(clippy::cast_precision_loss, reason = "positions stay below 2^24, exact in f32")]
            let p = pos.max(8192) as f32;
            1.0 + 0.1 * (p / 8192.0).ln()
        };
        let cs = &mut self.conv[conv_slot];
        let full = !is_swa;
        // k/v convs are dynamic sites at full layers: scale = 1/sqrt((2*4+1)) = 1/3;
        // the post-attention and post-ffn convs are always static (1/sqrt(5)).
        let kv_scale = if full { 1.0 / 3.0 } else { 1.0 / 5.0f32.sqrt() };
        let post_scale = 1.0 / 5.0f32.sqrt();
        let mut kpost = vec![0f32; 1024];
        let mut vpost = vec![0f32; 1024];
        if dump_this {
            dbg_file(&format!("kring_L{layer_ix}"), &cs.k);
            dbg_file(&format!("vring_L{layer_ix}"), &cs.v);
            dbg_file(
                &format!("krot_L{layer_ix}"),
                &[cs.rot[0] as f32, cs.rot[1] as f32],
            );
        }
        {
            let dyn_k = if full { Some((&dynh[..32], 128)) } else { None };
            let dyn_v = if full { Some((&dynh[32..], 128)) } else { None };
            conv_step(&mut cs.k, &mut cs.rot[0], &g.k_conv, &kh, dyn_k, kv_scale, None, &mut kpost);
            conv_step(&mut cs.v, &mut cs.rot[1], &g.v_conv, &vh, dyn_v, kv_scale, None, &mut vpost);
        }
        let mut k_ready = vec![0f32; 1024];
        for h in 0..8 {
            let n2: f32 = kpost[h * 128..(h + 1) * 128].iter().map(|v| v * v).sum();
            let f = (self.cfg.qk_clip / (n2.sqrt() + 1e-6)).min(1.0);
            for d in 0..128 {
                k_ready[h * 128 + d] = kpost[h * 128 + d] * f;
            }
        }
        let mut v_ready = vec![0f32; 1024];
        for h in 0..8 {
            let n2: f32 = vpost[h * 128..(h + 1) * 128].iter().map(|v| v * v).sum();
            let inv = 1.0 / (n2 / 128.0 + 1e-6).sqrt();
            for d in 0..128 {
                v_ready[h * 128 + d] = vpost[h * 128 + d] * inv;
            }
        }
        let mut q_ready = vec![0f32; 3072];
        clip_tau(24, 128, &qh, &g.q_clip, self.cfg.qk_clip, tau, &mut q_ready);
        let mut r_ready = vec![0f32; 384];
        clip_tau(24, 16, &rh, &g.rel_clip, self.cfg.rel_clip, tau, &mut r_ready);

        let n_kv: usize = if is_swa {
            ((pos as usize) + 1).min(self.cfg.swa as usize)
        } else {
            pos as usize + 1
        };
        let relpos: Vec<i32> = (0..n_kv)
            .map(|j| {
                let jj = i64::try_from(j).unwrap_or(0);
                let p = i64::from(pos);
                let ext = i64::from(self.cfg.rel_extent);
                if is_swa {
                    let d = (p - jj).rem_euclid(i64::from(self.cfg.swa));
                    i32::try_from(d.min(ext)).unwrap_or(0)
                } else {
                    i32::try_from((p - jj).clamp(0, ext)).unwrap_or(0)
                }
            })
            .collect();
        if dbg_layer {
            dbg(&format!("Qclip-{layer_ix}"), &q_ready);
            dbg(&format!("Kclip-{layer_ix}"), &k_ready);
            dbg(&format!("Vclip-{layer_ix}"), &v_ready);
            if dump_this {
                dbg_file(&format!("qclip_L{layer_ix}"), &q_ready);
                dbg_file(&format!("kclip_L{layer_ix}"), &k_ready);
                dbg_file(&format!("vclip_L{layer_ix}"), &v_ready);
            }
        }
        Self::h2d(&mut self.up, stream, &[
            (self.sc.k_ready, f32_bytes(&k_ready)),
            (self.sc.v_ready, f32_bytes(&v_ready)),
            (self.sc.q_ready, f32_bytes(&q_ready)),
        ])?;

        // 9. device: KV append, rel-bias build, attention, wo
        ink::kv_append(&self.kv[kv_slot], &self.sc.k_ready, &self.sc.v_ready, &self.sc.pos_dev, None, stream)?;
        // bias is head-major [h][j] (the kernel reads bias[j + h*b_s2]):
        // element (h, j) = table_l[dist_j][h] - sinks_l[h], with
        // table_l[dist][h] = sum_i proj_l[i][dist] * r_ready[h*16+i] and
        // sinks_l[h] = dot(sink_proj_l[h], in0). All per-layer tensors are
        // tiny ([16][1024] and [24][2304] bf16), so this runs on the host.
        let nb = n_kv * 24;
        let in0f = &inputs[0];
        let mut kqb = vec![0f32; nb];
        for h in 0..24usize {
            let srow = &g.sink_neg[h * 2304..(h + 1) * 2304];
            let mut sn = 0f32;
            for (c, &sv) in srow.iter().enumerate() {
                sn += sv * in0f[c];
            }
            let rr = &r_ready[h * 16..(h + 1) * 16];
            for (j, rowj) in kqb[h * n_kv..(h + 1) * n_kv].iter_mut().enumerate() {
                let d = usize::try_from(relpos[j]).unwrap_or(0);
                let mut acc = sn;
                for (i, &rv) in rr.iter().enumerate() {
                    acc += g.rel_proj[i * 1024 + d] * rv;
                }
                *rowj = acc;
            }
        }
        Self::h2d(&mut self.up, stream, &[(self.sc.kq_b, f32_bytes(&kqb))])?;
        let kq_host: Vec<f32> = (0..24).map(|h| kqb[h * n_kv]).collect();
        if dbg_layer {
            dbg(&format!("kqb-{layer_ix}"), &kqb);
            if dump_this { dbg_file(&format!("kqb_L{layer_ix}"), &kqb); }
        }

        let cap = self.kv_cap[kv_slot];
        let st = ink::AttnStrides {
            k_s1: 256,
            k_s2: cap * 256,
            v_s1: 256,
            v_s2: cap * 256,
            q_s2: 128,
            b_s2: n_kv,
        };
        if n_kv <= ink::EXACT_MAX_NKV {
            ink::attn_decode_exact(&self.kv_k[kv_slot], &self.kv_v[kv_slot], &self.sc.q_ready, &self.sc.kq_b, &self.sc.zeros, &self.sc.attn_out, 8, n_kv, None, st, ATTN_SCALE, stream)?;
        } else {
            let chunk = 512usize;
            ink::attn_decode_split(&self.kv_k[kv_slot], &self.kv_v[kv_slot], &self.sc.q_ready, &self.sc.kq_b, &self.sc.zeros, &self.sc.part, &self.sc.attn_out, 24, 8, n_kv, None, st, ink::KvFormat::F16, chunk, ATTN_SCALE, stream)?;
        }

        let wo = &self.ws.exl3[layer_ix][4];
        if dbg_layer {
            let pino = Self::d2h(&mut self.down, stream, &[(&self.sc.attn_out, 3072), (&self.sc.gate_lin, 3072)])?;
            let ao = f32s(&pino.as_slice()[..3072 * 4]);
            dbg(&format!("kqv_out-{layer_ix}"), &ao);
            if dump_this {
                dbg_file(&format!("kqv_L{layer_ix}"), &ao);
                dbg_file(&format!("gate_L{layer_ix}"), &f32s(&pino.as_slice()[3072 * 4..6144 * 4]));
            }
            dbg("gate_lin-0", &f32s(&pino.as_slice()[3072 * 4..6144 * 4]));
            // f64 self-check: out[h][d] = v[hk][d] * sigmoid(score + bias)
            let nh = 24usize;
            let mut worst = 0f64;
            for h in 0..nh {
                let hk = h / 3;
                let mut dot = 0f64;
                for d in 0..128 {
                    dot += f64::from(q_ready[h * 128 + d]) * f64::from(k_ready[hk * 128 + d]);
                }
                let s = 0.088_388_35 * dot + f64::from(kq_host[h]); // kq_b[h][j=0]
                let p = 1.0 / (1.0 + (-s).exp());
                for d in 0..128 {
                    let want = f64::from(v_ready[hk * 128 + d]) * p;
                    worst = worst.max((f64::from(ao[h * 128 + d]) - want).abs());
                }
            }
            if std::env::var_os("INKWELL_DUMP").is_some() {
                eprintln!("DBG attn-selfcheck maxdiff={worst:.3e}");
            }
        }
        exl3::had_in_gated(&self.sc.attn_out, &self.sc.gate_lin, &wo.suh, &self.sc.xh, 3072, stream)?;
        exl3::gemv_m1(&wo.trel, &self.sc.xh, &self.sc.t, wo.k, wo.n, wo.rate, wo.nky, stream)?;
        exl3::had_out(&self.sc.t, &wo.svh, &self.sc.wo_out, wo.n, wo.nky, wo.n, stream)?;

        // 10. packet 2: wo output -> host post-conv (+ residual / block push)
        let pin2 = Self::d2h(&mut self.down, stream, &[(&self.sc.wo_out, 2304)])?;
        let woh = f32s(&pin2.as_slice()[..9216]);
        if dbg_layer {
            dbg_file(&format!("wo_L{layer_ix}"), &woh);
            dbg_file("attn_out_host", &{
                let pino = Self::d2h(&mut self.down, stream, &[(&self.sc.attn_out, 3072), (&self.sc.gate_lin, 3072)])?;
                let mut v = f32s(&pino.as_slice()[..3072 * 4]);
                v.extend_from_slice(&f32s(&pino.as_slice()[3072 * 4..6144 * 4]));
                v
            });
        }
        let boundary = layer_ix.is_multiple_of(self.cfg.attn_res_block_size as usize);
        let mut cur_new = vec![0f32; dim];
        {
            let cs = &mut self.conv[conv_slot];
            let res = if boundary { None } else { Some(&inp_sa[..]) };
            if dump_this {
                dbg_file(&format!("csa_before_L{layer_ix}"), &cs.a);
                dbg_file(&format!("csrot_L{layer_ix}"), &[cs.rot[0] as f32, cs.rot[1] as f32, cs.rot[2] as f32, cs.rot[3] as f32]);
                dbg_file(&format!("ataps_L{layer_ix}"), &g.attn_post);
                dbg_file(&format!("inpsa_L{layer_ix}"), &inp_sa);
            }
            conv_step(&mut cs.a, &mut cs.rot[2], &g.attn_post, &woh, None, post_scale, res, &mut cur_new);
            if dump_this {
                dbg_file(&format!("csa_after_L{layer_ix}"), &cs.a);
            }
        }
        if boundary {
            self.blocks.push(inp_sa);
        }
        if layer_ix == 0 && std::env::var_os("INKWELL_DUMP_FILES").is_some() {
            dbg_file("attn_taps", &g.attn_post);
            dbg_file("kv_scale_probe", &[kv_scale]);
        }
        let _ = dump_this;
        let ffn_inp = cur_new.clone();
        self.cur = cur_new;

        // 11. FFN: mix, ctrl, norm, router, experts, post-conv
        let states: Vec<&[f32]> = self
            .blocks
            .iter()
            .map(Vec::as_slice)
            .chain(std::iter::once(self.cur.as_slice()))
            .collect();
        let mut fcur = vec![0f32; dim];
        {
            let mut scratch = std::mem::take(&mut self.mix_xn);
            mix(&mut scratch, &states, &[&g.ffn_query], std::slice::from_mut(&mut fcur));
            self.mix_xn = scratch;
        }
        if dbg_layer {
            dbg(&format!("moe_in-{layer_ix}"), &fcur);
            if dump_this {
                let mut fst: Vec<f32> = Vec::new();
                for st in &states { fst.extend_from_slice(st); }
                dbg_file(&format!("fstates_L{layer_ix}"), &fst);
                dbg_file(&format!("fmix_L{layer_ix}"), &fcur);
            }
        }

        if let Some(m) = msgs {
            let li = layer_ix - 6;
            let mut pack = vec![0f32; 4608];
            rms_ng(&fcur, &mut pack[..2304]);
            rms_ng(&m[3], &mut pack[2304..]);
            let pb = erng(&self.sc.ctrl_pack, 3 * 4608, 4608);
            Self::h2d(&mut self.up, stream, &[(pb, f32_bytes(&pack))])?;
            let d = &self.ws.ctrl_down[li][3].dev;
            let gf = &self.ws.ctrl_gf[li][3];
            let gate = erng(&self.sc.gate_all, 192, 64);
            ink::kv_sconv(d, d, &pb, &pb, &gate, &gate, 64, 2304, stream)?;
            let out = erng(&self.sc.g3, 3 * 4608, 4608);
            ink::kv_sconv(&gf.0.dev, &gf.1.dev, &gate, &gate, &erng(&out, 0, 2304), &erng(&out, 2304, 2304), 2304, 32, stream)?;
            ink::softcap(&out, 4608, 1.0, stream)?;
            let pin3 = Self::d2h(&mut self.down, stream, &[(&out, 4608)])?;
            let g3 = f32s(&pin3.as_slice()[..4608 * 4]);
            for i in 0..dim {
                let cur = fcur[i];
                fcur[i] = (cur - g3[2304 + i] * cur) + g3[i] * m[3][i];
            }
        }
        let fcur_n = rms_w(&fcur, &g.ffn_norm);
        if dbg_layer {
            dbg_file(&format!("ffn_inp_L{layer_ix}"), &ffn_inp);
            dbg_file(&format!("fcur_n_L{layer_ix}"), &fcur_n);
        }
        Self::h2d(&mut self.up, stream, &[(self.sc.fcur_n, f32_bytes(&fcur_n))])?;

        let gi = &g.gate_inp.dev;
        ink::kv_sconv(gi, gi, &self.sc.fcur_n, &self.sc.fcur_n, &self.sc.rlogits, &self.sc.rlogits, 128, 1152, stream)?;
        let pin4 = Self::d2h(&mut self.down, stream, &[(&self.sc.rlogits, 128)])?;
        let logits = f32s(&pin4.as_slice()[..512]);
        let (ids, wts) = route(&logits, &g.gate_bias, self.cfg.n_expert_used as usize, self.cfg.expert_weights_scale);
        if dbg_layer {
            let idf: Vec<f32> = ids.iter().map(|i| f32::from_bits(u32::from_ne_bytes(i.to_ne_bytes()))).collect();
            dbg(&format!("moe_ids-{layer_ix}"), &idf);
            dbg(&format!("moe_w-{layer_ix}"), &wts);
            dbg_file(&format!("moe_ids_L{layer_ix}"), &idf);
        }
        Self::h2d(&mut self.up, stream, &[(self.sc.ids8, i32_bytes(&ids)), (self.sc.w8, f32_bytes(&wts))])?;

        for (sl, eid) in ids.iter().enumerate() {
            let e = &self.ws.experts[layer_ix][usize::try_from(*eid).unwrap_or(0)];
            let gu_g = erng(&self.sc.gu, sl * 2304, 1152);
            e.gate.forward(&self.sc.fcur_n, &self.sc.xh, &self.sc.t, &gu_g, stream)?;
            let gu_u = erng(&self.sc.gu, sl * 2304 + 1152, 1152);
            e.up.forward(&self.sc.fcur_n, &self.sc.xh, &self.sc.t, &gu_u, stream)?;
        }
        // hidden = situ(gate, up) for all 8 slots, then the down projections
        exl3::situ_pair(&self.sc.gu, None, &self.sc.hid, self.cfg.situ_beta, self.cfg.situ_linear_beta, 1152, 8, stream)?;
        if layer_ix == 0 && std::env::var_os("INKWELL_DUMP_FILES").is_some() {
            let pinx = Self::d2h(&mut self.down, stream, &[(&self.sc.gu, 8 * 2304), (&self.sc.hid, 8 * 1152), (&self.sc.dn, 8 * 2304)])?;
            let guh = f32s(&pinx.as_slice()[..8 * 2304 * 4]);
            let hidh = f32s(&pinx.as_slice()[8 * 2304 * 4..8 * 2304 * 4 + 8 * 1152 * 4]);
            let dnh = f32s(&pinx.as_slice()[8 * 2304 * 4 + 8 * 1152 * 4..]);
            dbg_file("gu", &guh);
            dbg_file("hid", &hidh);
            dbg_file("dn", &dnh);
        }
        for (sl, eid) in ids.iter().enumerate() {
            let e = &self.ws.experts[layer_ix][usize::try_from(*eid).unwrap_or(0)];
            let hid_s = erng(&self.sc.hid, sl * 1152, 1152);
            exl3::had_in(&hid_s, &e.down.suh, &self.sc.xh, 1152, stream)?;
            exl3::gemv_m1(&e.down.trel, &self.sc.xh, &self.sc.t, 1152, 2304, e.down.rate, e.down.nky, stream)?;
            exl3::had_out(&self.sc.t, &e.down.svh, &erng(&self.sc.dn, sl * 2304, 2304), 2304, e.down.nky, 2304, stream)?;
        }
        exl3::expert_wsum(&self.sc.dn, &self.sc.w8, None, &self.sc.moe_out, 2304, 8, stream)?;
        let pin5 = Self::d2h(&mut self.down, stream, &[(&self.sc.moe_out, 2304)])?;
        let moeh = f32s(&pin5.as_slice()[..9216]);
        if dbg_layer {
            dbg_file(&format!("moe_L{layer_ix}"), &moeh);
            let (ids_f, wts_f) = (ids.clone(), wts.clone());
            let mut rec = Vec::new();
            for i in &ids_f {
                rec.extend_from_slice(&i.to_le_bytes());
            }
            for w in &wts_f {
                rec.extend_from_slice(&w.to_le_bytes());
            }
            let _ = std::fs::write("/tmp/p2-mine/route.bin", rec);
        }
        let mut cur_new = vec![0f32; dim];
        {
            let cs = &mut self.conv[conv_slot];
            conv_step(&mut cs.f, &mut cs.rot[3], &g.ffn_post, &moeh, None, post_scale, Some(&ffn_inp), &mut cur_new);
        }
        self.cur = cur_new;
        if dbg_layer {
            dbg_file(&format!("lout_L{layer_ix}"), &self.cur);
            if self.dumped <= layer_ix {
                self.dumped = layer_ix + 1;
            }
            set_dump_active(false);
        }
        dbg(&format!("s_lout{kv_slot}"), &self.cur);
        if std::env::var_os("INKWELL_LAYER_SUMS").is_some() && pos == 0 {
            eprintln!("LSUM L{layer_ix} sum={:.6} first3={:?}", self.cur.iter().sum::<f32>(), &self.cur[..3]);
        }
        Ok(())
    }

    // -- token stepping -------------------------------------------------------

    /// Process one token (embedding -> 48 visits, optional head).
    /// Returns the softcapped logits when `head` is [`Head::Yes`].
    ///
    /// # Errors
    /// CUDA failures or context exhaustion.
    fn feed(&mut self, id: u32, head: Head) -> Result<Option<Vec<f32>>> {
        if self.pos as usize + 1 > self.cfg.ctx_train as usize {
            return Err(Error::Invalid("context exhausted".into()));
        }
        // embedding row -> f32 -> rms x tok_norm
        let off = self.ws.embed_off + id as usize * 4608;
        let row = self
            .ws
            .embed
            .get(off..off + 4608)
            .ok_or_else(|| Error::Invalid(format!("embed row {id} out of range")))?;
        let mut cur = bf16_to_f32(row);
        {
            let mut normed = vec![0f32; 2304];
            rms_ng(&cur, &mut normed);
            for i in 0..2304 {
                cur[i] = normed[i] * self.ws.tok_norm[i];
            }
        }
        self.cur = cur;
        dbg("embd0", &self.cur);
        self.blocks.clear();

        // position scalar for the KV appends
        let ipos = self.pos.to_le_bytes().to_vec();
        Self::h2d(&mut self.up, &self.stream, &[(self.sc.pos_dev, ipos)])?;

        let mut loop_entered = false;
        for (v, (layer, pass)) in self.visits.clone().into_iter().enumerate() {
            if pass >= 1 && layer == self.cfg.loop_start {
                if std::env::var_os("INKWELL_TRACE_LOOP").is_some() {
                    eprintln!(
                        "TRACE v={v} layer={layer} pass={pass} cur_sum={:.4} prelude={:.4} blocks={}",
                        self.cur.iter().sum::<f32>(),
                        self.prelude.iter().sum::<f32>(),
                        self.blocks.len()
                    );
                }
                if !loop_entered {
                    // snapshot taken after the pre-loop layers, before loop pass 1
                    self.prelude = self.cur.clone();
                    self.prelude_blocks = self.blocks.clone();
                    loop_entered = true;
                }
                if pass >= 2 {
                    // later loop passes restart from the prelude and mix in the
                    // blocks the previous pass pushed past this layer
                    self.bank = self.blocks[self.prelude_blocks.len() + 1..].to_vec();
                    self.bank_out = std::mem::take(&mut self.cur);
                    self.cur = self.prelude.clone();
                    self.blocks = self.prelude_blocks.clone();
                }
            }
            let msgs = if pass >= 2 {
                let i = (layer - self.cfg.loop_start) as usize;
                let mq = &self.ws.msg_query;
                // packed layout: layer i owns columns [4i, 4i+4)
                let base = 4 * i * 2304;
                let cols = [
                    &mq[base..base + 2304],
                    &mq[base + 2304..base + 2 * 2304],
                    &mq[base + 2 * 2304..base + 3 * 2304],
                    &mq[base + 3 * 2304..base + 4 * 2304],
                ];
                let states: Vec<&[f32]> = self
                    .bank
                    .iter()
                    .map(Vec::as_slice)
                    .chain(std::iter::once(self.bank_out.as_slice()))
                    .collect();
                let mut m = [vec![0f32; 2304], vec![0f32; 2304], vec![0f32; 2304], vec![0f32; 2304]];
                let mut scratch = std::mem::take(&mut self.mix_xn);
                mix(&mut scratch, &states, &cols, &mut m);
                self.mix_xn = scratch;
                if layer == 6 && v == 18 && self.pos == 0 {
                    if std::env::var_os("INKWELL_DUMP_FILES").is_some() {
                        let _ = std::fs::write(
                            "/tmp/p2-mine/msgs_L6.f32",
                            m.iter().flatten().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>(),
                        );
                    }
                }
                Some(m)
            } else {
                None
            };
            self.visit(layer, v, v, msgs.as_ref())?;
        }

        let logits = if head == Head::Yes {
            Some(self.head()?)
        } else {
            None
        };
        self.pos += 1;
        self.up.ring.reset();
        self.down.reset();
        Ok(logits)
    }

    /// Output head: output mix, final norm, unembed gemv, softcap, D2H.
    fn head(&mut self) -> Result<Vec<f32>> {
        let n = 2304usize;
        let states: Vec<&[f32]> = self
            .blocks
            .iter()
            .map(Vec::as_slice)
            .chain(std::iter::once(self.cur.as_slice()))
            .collect();
        let mut out = vec![0f32; n];
        {
            let oq = self.ws.output_query.clone();
            let mut scratch = std::mem::take(&mut self.mix_xn);
            mix(&mut scratch, &states, &[&oq], std::slice::from_mut(&mut out));
            self.mix_xn = scratch;
        }
        let out = rms_w(&out, &self.ws.out_norm);
        dbg("result_norm", &out);
        Self::h2d(&mut self.up, &self.stream, &[(self.sc.cur_h, f32_bytes(&out))])?;
        self.ws
            .unembed
            .forward(&self.sc.cur_h, &self.sc.xh, &self.sc.t, &self.sc.logits, &self.stream)?;
        ink::softcap(&self.sc.logits, 201_088, self.cfg.softcap, &self.stream)?;
        let pin = Self::d2h(&mut self.down, &self.stream, &[(&self.sc.logits, 200_058)])?;
        Ok(f32s(&pin.as_slice()[..200_058 * 4]))
    }

    /// Prefill prompt tokens (state only, no head) starting at the current pos.
    ///
    /// # Errors
    /// Any forward or CUDA failure.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<()> {
        for &id in ids {
            self.feed(id, Head::No)?;
        }
        Ok(())
    }

    /// One greedy step: feed `id` at the current position, return the argmax
    /// token (ties to the highest index, matching the donor's device argmax).
    ///
    /// # Errors
    /// Any forward or CUDA failure.
    pub fn step_greedy(&mut self, id: u32) -> Result<u32> {
        let logits = self.feed(id, Head::Yes)?.unwrap_or_default();
        Ok(argmax_last(&logits))
    }

    /// Full-precision logits for one step (for the CPU sampler).
    ///
    /// # Errors
    /// Any forward or CUDA failure.
    pub fn step_logits(&mut self, id: u32) -> Result<Vec<f32>> {
        Ok(self.feed(id, Head::Yes)?.unwrap_or_default())
    }

    /// Greedy generation over an encoded prompt (last prompt token seeds
    /// decode, matching the donor harness).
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
        for _ in 0..n_gen {
            let next = self.step_greedy(id)?;
            out.push(next);
            id = next;
        }
        Ok(out)
    }

    /// Reset session state (positions, residual stack, conv histories).
    pub fn reset(&mut self) {
        self.pos = 0;
        self.cur.clear();
        self.blocks.clear();
        for c in &mut self.conv {
            c.reset();
        }
    }

    /// The tokenizer (GGUF tables, no BOS for this model).
    #[must_use]
    pub fn tokenizer(&self) -> &Tokenizer {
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
}

// ---------------------------------------------------------------------------
// free helper fns
// ---------------------------------------------------------------------------

/// Decode a little-endian f32 slice.
fn f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>().0.iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// rms norm without gamma: `x * rsqrt(mean(x^2) + eps)`.
#[expect(clippy::cast_precision_loss, reason = "vector lengths stay below 2^24, exact in f32")]
fn rms_ng(x: &[f32], out: &mut [f32]) {
    let n = x.len();
    let sum: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (sum / n as f32 + 1e-6).sqrt();
    for (o, v) in out.iter_mut().zip(x.iter()) {
        *o = v * inv;
    }
}

/// rms norm with weight: `rms_ng(x) * w`, returned fresh.
#[expect(clippy::cast_precision_loss, reason = "vector lengths stay below 2^24, exact in f32")]
fn rms_w(x: &[f32], w: &[f32]) -> Vec<f32> {
    let n = x.len();
    let sum: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (sum / n as f32 + 1e-6).sqrt();
    x.iter().zip(w.iter()).map(|(v, wi)| v * inv * wi).collect()
}

/// Free-function mix (engine method delegates; scratch passed explicitly).
#[expect(clippy::cast_precision_loss, reason = "vector lengths stay below 2^24, exact in f32")]
fn mix(scratch: &mut Vec<f32>, states: &[&[f32]], queries: &[&[f32]], outs: &mut [Vec<f32>]) {
    let dim = states[0].len();
    let scale = 1.0 / (dim as f32).sqrt();
    scratch.clear();
    let mut inv = [0f32; 8];
    for (si, st) in states.iter().enumerate() {
        let sum: f32 = st.iter().map(|v| v * v).sum();
        inv[si] = 1.0 / (sum / dim as f32 + 1e-6).sqrt();
        scratch.extend(st.iter().map(|v| v * inv[si]));
    }
    let n_states = states.len();
    let mut dp = [0f32; 8];
    for (qi, query) in queries.iter().enumerate() {
        for si in 0..n_states {
            let dot: f32 = scratch[si * dim..(si + 1) * dim]
                .iter()
                .zip(query.iter())
                .map(|(a, b)| a * b)
                .sum();
            dp[si] = dot * scale;
        }
        let mx = dp[..n_states].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut z = 0f32;
        for dp_si in &mut dp[..n_states] {
            *dp_si = (*dp_si - mx).exp();
            z += *dp_si;
        }
        let out = &mut outs[qi];
        out.fill(0.0);
        for (si, dp_si) in dp[..n_states].iter().enumerate() {
            let w = dp_si / z;
            for (i, oi) in out.iter_mut().enumerate() {
                *oi += scratch[si * dim + i] * w;
            }
        }
    }
}

/// Per-head L2 clip with a per-(head,dim) scale and a post-clip scalar.
fn clip_tau(rows: usize, dim: usize, x: &[f32], scale: &[f32], thr: f32, tau: f32, out: &mut [f32]) {
    for h in 0..rows {
        let n2: f32 = (0..dim)
            .map(|d| x[h * dim + d] * scale[h * dim + d])
            .map(|v| v * v)
            .sum();
        let f = (thr / (n2.sqrt() + 1e-6)).min(1.0) * tau;
        for d in 0..dim {
            out[h * dim + d] = x[h * dim + d] * scale[h * dim + d] * f;
        }
    }
}

/// Inkling router: sigmoid probs + bias select, top-8, weights
/// `p * wscale / clamp(sum, 2^-14, inf)`.
fn route(logits: &[f32], bias: &[f32], k: usize, wscale: f32) -> (Vec<i32>, Vec<f32>) {
    let n = logits.len();
    let mut p = vec![0f32; n];
    for (i, l) in logits.iter().enumerate() {
        p[i] = 1.0 / (1.0 + (-l).exp());
    }
    let mut used = vec![false; n];
    let mut sel = vec![0f32; n];
    for (i, s) in sel.iter_mut().enumerate() {
        *s = p[i] + bias[i];
    }
    let mut picks: Vec<usize> = Vec::with_capacity(k);
    for _ in 0..k {
        let mut best = usize::MAX;
        let mut bv = f32::NEG_INFINITY;
        for (i, s) in sel.iter().enumerate() {
            if !used[i] && *s > bv {
                bv = *s;
                best = i;
            }
        }
        used[best] = true;
        picks.push(best);
    }
    let wsum: f32 = picks.iter().map(|b| p[*b]).sum();
    let inv = wscale / wsum.max(6.103_515_6e-5);
    let wts: Vec<f32> = picks.iter().map(|b| p[*b] * inv).collect();
    let ids = picks
        .iter()
        .map(|b| i32::try_from(*b).unwrap_or(0))
        .collect();
    (ids, wts)
}

/// Greedy argmax, ties to the highest index (donor `max_by(total_cmp)`).
fn argmax_last(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, v) in logits.iter().enumerate() {
        if *v >= bv {
            bv = *v;
            best = i;
        }
    }
    u32::try_from(best).unwrap_or(0)
}
